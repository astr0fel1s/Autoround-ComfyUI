import torch
import torch.nn.functional as F


def is_anima_model(dm) -> bool:
    blocks = getattr(dm, "blocks", None)
    if not blocks or len(blocks) == 0:
        return False
    b0 = blocks[0]
    return hasattr(b0, "self_attn") and hasattr(b0, "cross_attn")


def _slice_rope(rope, active_idx: torch.Tensor, seq_len: int):
    if rope is None:
        return None
    if rope.ndim >= 2 and rope.shape[0] == 1 and rope.shape[1] == seq_len:
        return rope[:, active_idx]
    if rope.shape[0] == seq_len:
        return rope[active_idx]
    for dim in range(rope.ndim):
        if rope.shape[dim] == seq_len:
            return rope.index_select(dim, active_idx)
    return rope


def apply_anima_spatial_cache(
    model_patcher,
    threshold: float = 0.85,
    min_ratio: float = 0.30,
    max_ratio: float = 0.85,
    warmup_steps: int = 2,
    skip_first_blocks: int = 2,
    skip_last_blocks: int = 2,
    final_step_full: bool = True,
) -> bool:
    dm = model_patcher.model.diffusion_model
    if not is_anima_model(dm):
        return False

    num_blocks = len(dm.blocks)
    start_block = max(0, min(skip_first_blocks, num_blocks))
    end_block = max(start_block, num_blocks - max(0, skip_last_blocks))
    if start_block >= end_block or min_ratio >= 1.0:
        return False

    state = {
        "step_idx": -1,
        "last_sigma": None,
        "last_shape": None,
        "is_final_step": False,
        "prev_h": None,
        "err_acc": None,
        "active_idx": None,
        "select_pending": False,
        "delta_cache": {},
    }

    def _reset_run():
        state["step_idx"] = -1
        state["is_final_step"] = False
        state["prev_h"] = None
        state["err_acc"] = None
        state["active_idx"] = None
        state["select_pending"] = False
        state["delta_cache"].clear()

    def _unet_wrapper(model_function, params):
        x = params["input"]
        t = params["timestep"]
        c = params["c"]

        cur_sigma = float(t[0].item()) if t.numel() > 0 else 0.0
        cur_shape = tuple(x.shape)

        # Reset automatically on a new KSampler pass (Pass 1 -> Pass 2 or new seed)
        if (
            state["last_shape"] != cur_shape
            or state["last_sigma"] is None
            or cur_sigma > state["last_sigma"] + 1e-6
        ):
            _reset_run()

        # Only advance step_idx when sigma actually progresses (safe for 2nd-order samplers)
        if state["last_sigma"] is None or cur_sigma < state["last_sigma"] - 1e-6:
            state["step_idx"] += 1
            state["select_pending"] = True

        # Detect final denoising step from sample_sigmas (sigmas[-1] is usually 0.0)
        is_final = False
        sample_sigmas = c.get("transformer_options", {}).get("sample_sigmas")
        if sample_sigmas is not None and sample_sigmas.numel() >= 1:
            if sample_sigmas.numel() >= 2 and float(sample_sigmas[-1].item()) == 0.0:
                last_sigma = float(sample_sigmas[-2].item())
            else:
                last_sigma = float(sample_sigmas[-1].item())
            is_final = abs(cur_sigma - last_sigma) <= max(1e-6, abs(last_sigma) * 1e-4)

        state["is_final_step"] = is_final
        state["last_shape"] = cur_shape
        state["last_sigma"] = cur_sigma

        return model_function(x, t, **c)

    model_patcher.set_model_unet_function_wrapper(_unet_wrapper)

    for idx in range(start_block, end_block):
        block = dm.blocks[idx]
        orig_forward = getattr(block.forward, "_autoround_cache_orig", block.forward)

        def _make_patched_block(block_idx: int, orig_fn):
            def _patched_forward(*args, **kwargs):
                if len(args) > 0:
                    x = args[0]
                    rest_args = args[1:]
                    x_in_kwargs = False
                else:
                    x = kwargs["x_B_T_H_W_D"]
                    rest_args = ()
                    x_in_kwargs = True

                # Only handle standard 5D image tensors (T == 1)
                if x.ndim != 5 or x.shape[1] != 1:
                    return orig_fn(*args, **kwargs)

                B, _, H, W, D = x.shape
                L = H * W
                x_flat = x.reshape(B, L, D)

                if block_idx == start_block and state["select_pending"]:
                    state["select_pending"] = False
                    step = state["step_idx"]

                    if (
                        state["err_acc"] is None
                        or state["err_acc"].numel() != L
                        or state["err_acc"].device != x.device
                    ):
                        state["err_acc"] = torch.zeros(L, device=x.device, dtype=torch.float32)

                    if (
                        step < warmup_steps
                        or (final_step_full and state["is_final_step"])
                        or state["prev_h"] is None
                        or state["prev_h"].shape != x_flat.shape
                    ):
                        state["active_idx"] = None
                        state["err_acc"].zero_()
                    else:
                        # Normalized velocity (mean = 1.0), smoothed 3x3 on the 2D latent grid
                        vel = (x_flat - state["prev_h"]).abs().mean(dim=(0, -1)).float()
                        vel_norm = vel / vel.mean().clamp(min=1e-6)
                        vel_smooth = F.avg_pool2d(
                            vel_norm.view(1, 1, H, W), kernel_size=3, stride=1, padding=1
                        ).view(L)

                        err_acc = state["err_acc"] + vel_smooth
                        n_hot = int((err_acc >= threshold).sum().item())

                        # Clamp to [min_ratio, max_ratio] and align to 32 for HipW8A8Linear (_int_mm)
                        min_act = max(32, min(L, ((int(L * min_ratio) + 31) // 32) * 32))
                        max_act = max(min_act, min(L, ((int(L * max_ratio) + 31) // 32) * 32))
                        target_act = ((n_hot + 31) // 32) * 32
                        m_act = max(min_act, min(max_act, target_act))

                        if m_act >= L:
                            state["active_idx"] = None
                            err_acc.zero_()
                        else:
                            idx_unsorted = torch.topk(err_acc, m_act, largest=True, sorted=False).indices
                            active_idx = idx_unsorted.sort().values
                            err_acc[active_idx] = 0.0
                            state["active_idx"] = active_idx

                        state["err_acc"] = err_acc

                    state["prev_h"] = x_flat.detach()

                active_idx = state["active_idx"]
                cached_delta = state["delta_cache"].get(block_idx)

                if active_idx is None or cached_delta is None or cached_delta.shape != x_flat.shape:
                    out = orig_fn(*args, **kwargs)
                    delta = (out.reshape(B, L, D) - x_flat).to(torch.bfloat16).detach()
                    state["delta_cache"][block_idx] = delta
                    return out

                m_act = active_idx.numel()
                x_act = x_flat[:, active_idx, :]
                x_act_5d = x_act.reshape(B, 1, m_act, 1, D)

                new_kwargs = dict(kwargs)
                if "rope_emb_L_1_1_D" in new_kwargs and new_kwargs["rope_emb_L_1_1_D"] is not None:
                    new_kwargs["rope_emb_L_1_1_D"] = _slice_rope(new_kwargs["rope_emb_L_1_1_D"], active_idx, L)
                if "extra_per_block_pos_emb" in new_kwargs and new_kwargs["extra_per_block_pos_emb"] is not None:
                    ep = new_kwargs["extra_per_block_pos_emb"]
                    if ep.shape[:4] == (B, 1, H, W):
                        new_kwargs["extra_per_block_pos_emb"] = ep.reshape(B, L, -1)[:, active_idx, :].reshape(
                            B, 1, m_act, 1, -1
                        )

                if x_in_kwargs:
                    new_kwargs["x_B_T_H_W_D"] = x_act_5d
                    out_act = orig_fn(*rest_args, **new_kwargs)
                else:
                    out_act = orig_fn(x_act_5d, *rest_args, **new_kwargs)

                delta_act = (out_act.reshape(B, m_act, D) - x_act).to(torch.bfloat16).detach()
                cached_delta[:, active_idx, :] = delta_act
                return (x_flat + cached_delta.to(x_flat.dtype)).reshape(B, 1, H, W, D)

            _patched_forward._autoround_cache_orig = orig_fn
            return _patched_forward

        model_patcher.add_object_patch(
            f"diffusion_model.blocks.{idx}.forward",
            _make_patched_block(idx, orig_forward),
        )

    return True
