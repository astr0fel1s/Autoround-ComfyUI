import torch
import torch.nn.functional as F
import comfy.patcher_extension


def _gaussian_blur_2d(x: torch.Tensor) -> torch.Tensor:
    """Separable 5-tap binomial Gaussian blur over spatial H, W dims in fp32."""
    if x.ndim not in (4, 5):
        return x
    h, w = x.shape[-2], x.shape[-1]
    if h <= 1 and w <= 1:
        return x
    orig_shape = x.shape
    x_f = x.float().reshape(-1, 1, h, w)
    k1d = x_f.new_tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    if h >= 2:
        mode_h = "reflect" if h >= 3 else "replicate"
        x_f = F.pad(x_f, (0, 0, 2, 2), mode=mode_h)
        x_f = F.conv2d(x_f, k1d.view(1, 1, 5, 1))
    if w >= 2:
        mode_w = "reflect" if w >= 3 else "replicate"
        x_f = F.pad(x_f, (2, 2, 0, 0), mode=mode_w)
        x_f = F.conv2d(x_f, k1d.view(1, 1, 1, 5))
    return x_f.reshape(orig_shape)


def _normalize_spatial_energy(energy: torch.Tensor, blur_passes: int = 2) -> torch.Tensor:
    """Smooth spatial energy and normalize per-sample to [0, 1] via 95th percentile."""
    e = energy.float()
    for _ in range(max(1, int(blur_passes))):
        e = _gaussian_blur_2d(e)

    b = e.shape[0]
    flat = e.reshape(b, -1)
    lo = flat.amin(dim=1, keepdim=True)
    n_elem = flat.shape[1]
    if n_elem > 1:
        if n_elem <= 1_000_000:
            hi = torch.quantile(flat, 0.95, dim=1, keepdim=True)
        else:
            k = max(1, min(n_elem, int(0.95 * (n_elem - 1)) + 1))
            hi = flat.kthvalue(k, dim=1, keepdim=True).values
    else:
        hi = flat.amax(dim=1, keepdim=True)

    span = hi - lo
    view_shape = (b, 1) + (1,) * (e.ndim - 2)
    lo_v = lo.view(view_shape)
    span_v = span.clamp(min=1e-8).view(view_shape)
    m = ((e - lo_v) / span_v).clamp(0.0, 1.0)
    valid = (span > 1e-8).to(e.dtype).view(view_shape)
    return m * valid


def discover_attn_saliency_target(dm) -> dict | None:
    """Locate a single mid-block attention output module for zero-NFE saliency capture."""
    if dm is None:
        return None

    blocks = getattr(dm, "blocks", None)
    if blocks is not None and len(blocks) > 0:
        mid = blocks[len(blocks) // 2]
        # Krea2 MMDiT (check before Anima since both expose .blocks)
        if (
            hasattr(dm, "txtfusion")
            and hasattr(dm, "txtmlp")
            and hasattr(dm, "_unpack_context")
            and hasattr(dm, "pe_embedder")
        ):
            attn = getattr(mid, "attn", None)
            wo = getattr(attn, "wo", None) if attn is not None else None
            if wo is not None and hasattr(wo, "register_forward_hook"):
                return {
                    "arch": "krea2",
                    "module": wo,
                    "patch_spatial": max(1, int(getattr(dm, "patch", 2))),
                    "patch_temporal": 1,
                }

        # Anima / Cosmos DiT
        ca = getattr(mid, "cross_attn", None)
        sa = getattr(mid, "self_attn", None)
        if ca is not None and sa is not None and hasattr(ca, "register_forward_hook"):
            return {
                "arch": "anima",
                "module": ca,
                "patch_spatial": max(1, int(getattr(dm, "patch_spatial", 2))),
                "patch_temporal": max(1, int(getattr(dm, "patch_temporal", 1))),
            }

    # MOSS Image DiT
    layers = getattr(dm, "layers", None)
    if (
        layers is not None
        and len(layers) > 0
        and hasattr(dm, "text_embedder")
        and hasattr(dm, "rope")
        and hasattr(dm, "shared_block_modulation")
    ):
        mid = layers[len(layers) // 2]
        proj = getattr(mid, "proj", None)
        o_mod = proj["o"] if (proj is not None and "o" in proj) else None
        if o_mod is not None and hasattr(o_mod, "register_forward_hook"):
            return {
                "arch": "moss",
                "module": o_mod,
                "patch_spatial": max(1, int(getattr(dm, "patch_size", 1))),
                "patch_temporal": 1,
            }

    return None


def _resolve_diffusion_model(obj):
    """Safely unwrap ComfyUI model/guider/patcher wrappers to find a supported diffusion_model."""
    seen = set()
    queue = [obj]
    for _ in range(16):
        if not queue:
            break
        cur = queue.pop(0)
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        if discover_attn_saliency_target(cur) is not None:
            return cur
        for attr in ("diffusion_model", "inner_model", "model_patcher", "model"):
            nxt = getattr(cur, attr, None)
            if nxt is not None and id(nxt) not in seen:
                queue.append(nxt)
    return None


class AttnSaliencyScope:
    """Scoped, leak-free mid-block attention output norm hook (0 extra NFE, cond-only)."""

    def __init__(
        self,
        dm,
        target_info: dict | None,
        fixed_cond_or_uncond=None,
        fixed_latent_shape=None,
        fixed_txt_len: int | None = None,
    ):
        self.dm = dm
        self.target_info = target_info
        self._fixed_cou = list(fixed_cond_or_uncond) if fixed_cond_or_uncond is not None else None
        self._fixed_shape = tuple(fixed_latent_shape) if fixed_latent_shape is not None else None
        self._fixed_txt_len = fixed_txt_len
        self._pre_handle = None
        self._attn_handle = None
        self._latest = None
        self._step_state = {
            "latent_shape": self._fixed_shape,
            "txt_len": 0 if fixed_txt_len is None else int(fixed_txt_len),
            "cond_or_uncond": [0] if self._fixed_cou is None else self._fixed_cou,
        }

    @classmethod
    def from_model(cls, model):
        dm = _resolve_diffusion_model(model)
        if dm is None:
            return None
        target = discover_attn_saliency_target(dm)
        if target is None:
            return None
        return cls(dm, target)

    def begin_step(self):
        self._latest = None
        if self._fixed_shape is None:
            self._step_state["latent_shape"] = None
            self._step_state["txt_len"] = 0
            self._step_state["cond_or_uncond"] = [0]

    def pop_saliency(self, expected_shape=None) -> torch.Tensor | None:
        sal = self._latest
        self._latest = None
        if sal is None:
            return None
        if expected_shape is not None:
            exp_spatial = tuple(expected_shape[2:])
            if sal.shape[0] != expected_shape[0] or tuple(sal.shape[2:]) != exp_spatial:
                return None
        return sal

    def attach(self):
        if self.dm is None or self.target_info is None:
            return self
        if self._fixed_shape is None and hasattr(self.dm, "register_forward_pre_hook"):
            def _pre_hook(_mod, args, kwargs):
                x = kwargs.get("x", args[0] if len(args) > 0 else None)
                if isinstance(x, torch.Tensor) and x.ndim in (4, 5):
                    self._step_state["latent_shape"] = tuple(x.shape)
                ctx = kwargs.get("context", kwargs.get("c_crossattn", None))
                if ctx is None and len(args) > 2:
                    ctx = args[2]
                if isinstance(ctx, torch.Tensor) and ctx.ndim >= 2:
                    self._step_state["txt_len"] = int(ctx.shape[1])
                to = kwargs.get("transformer_options", None)
                if isinstance(to, dict) and "cond_or_uncond" in to:
                    self._step_state["cond_or_uncond"] = list(to["cond_or_uncond"])
                else:
                    self._step_state["cond_or_uncond"] = [0]
                return None

            self._pre_handle = self.dm.register_forward_pre_hook(_pre_hook, with_kwargs=True)

        def _attn_hook(_mod, _inp, output):
            cou = self._step_state["cond_or_uncond"]
            if 0 not in cou:
                return
            lshape = self._step_state["latent_shape"]
            if lshape is None or len(lshape) not in (4, 5):
                return
            out = output[0] if isinstance(output, (tuple, list)) else output
            if not isinstance(out, torch.Tensor) or out.ndim not in (3, 5):
                return

            p_s = self.target_info["patch_spatial"]
            p_t = self.target_info["patch_temporal"]
            is_5d = len(lshape) == 5
            t_in = lshape[2] if is_5d else 1
            h_in, w_in = lshape[-2], lshape[-1]
            t_g = (t_in + p_t - 1) // p_t if is_5d else 1
            h_g = (h_in + p_s - 1) // p_s
            w_g = (w_in + p_s - 1) // p_s
            img_len = t_g * h_g * w_g
            if img_len <= 0:
                return

            if out.ndim == 5:
                out_seq = out.reshape(out.shape[0], -1, out.shape[-1])
            else:
                out_seq = out

            arch = self.target_info["arch"]
            txt_len = self._step_state["txt_len"]
            seq_len = out_seq.shape[1]
            if arch == "anima":
                if seq_len != img_len:
                    return
                img_tokens = out_seq
            elif arch == "moss":
                if seq_len < img_len + txt_len:
                    return
                img_tokens = out_seq[:, :img_len, :]
            elif arch == "krea2":
                if txt_len + img_len > seq_len:
                    return
                img_tokens = out_seq[:, txt_len : txt_len + img_len, :]
            else:
                return

            # Extract only the conditional chunk when CFG batches [uncond, cond] together
            if len(cou) > 1 and img_tokens.shape[0] % len(cou) == 0:
                chunk = img_tokens.shape[0] // len(cou)
                c_idx = cou.index(0)
                img_tokens = img_tokens[c_idx * chunk : (c_idx + 1) * chunk]

            norms = torch.linalg.vector_norm(img_tokens.detach().float(), dim=-1)
            b_cond = norms.shape[0]
            if is_5d:
                grid = norms.view(b_cond, 1, t_g, h_g, w_g)
                if t_g == t_in:
                    flat = grid.permute(0, 2, 1, 3, 4).reshape(b_cond * t_in, 1, h_g, w_g)
                    if (h_g, w_g) != (h_in, w_in):
                        flat = F.interpolate(flat, size=(h_in, w_in), mode="bilinear", align_corners=False)
                    sal = flat.reshape(b_cond, t_in, 1, h_in, w_in).permute(0, 2, 1, 3, 4)
                else:
                    sal = F.interpolate(grid, size=(t_in, h_in, w_in), mode="trilinear", align_corners=False)
            else:
                grid = norms.view(b_cond, 1, h_g, w_g)
                sal = (
                    F.interpolate(grid, size=(h_in, w_in), mode="bilinear", align_corners=False)
                    if (h_g, w_g) != (h_in, w_in)
                    else grid
                )
            self._latest = sal.detach()

        self._attn_handle = self.target_info["module"].register_forward_hook(_attn_hook)
        return self

    def detach(self):
        if self._attn_handle is not None:
            self._attn_handle.remove()
            self._attn_handle = None
        if self._pre_handle is not None:
            self._pre_handle.remove()
            self._pre_handle = None

    def __enter__(self):
        return self.attach()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.detach()
        return False


def _prepare_semantic_fovea_mask(
    mask: torch.Tensor | None,
    expected_spatial: tuple[int, ...],
    device: torch.device,
    blur_passes: int = 2,
) -> torch.Tensor | None:
    """Resize and smooth a ComfyUI MASK into ``expected_spatial`` ``(B, 1, [T,] H, W)`` in ``[0, 1]``."""
    if not isinstance(mask, torch.Tensor):
        return None
    m = mask.to(device=device, dtype=torch.float32)
    if m.ndim == 2:
        m = m.unsqueeze(0).unsqueeze(0)
    elif m.ndim == 3:
        m = m.unsqueeze(1)
    elif m.ndim == 4:
        m = m[:, :1]
    elif m.ndim == 5:
        m = m[:, :1].mean(dim=2)
    else:
        return None

    h_lat, w_lat = expected_spatial[-2], expected_spatial[-1]
    if m.shape[-2] != h_lat or m.shape[-1] != w_lat:
        m = F.interpolate(m, size=(h_lat, w_lat), mode="bilinear", align_corners=False)
    m = m.clamp(0.0, 1.0)
    for _ in range(max(0, int(blur_passes))):
        m = _gaussian_blur_2d(m)
    m = m.clamp(0.0, 1.0)

    if len(expected_spatial) == 5:
        m = m.unsqueeze(2).expand(-1, 1, expected_spatial[2], -1, -1)
    b_exp = expected_spatial[0]
    if m.shape[0] != b_exp:
        if m.shape[0] == 1:
            m = m.expand(b_exp, *([-1] * (m.ndim - 1)))
        elif b_exp % m.shape[0] == 0:
            m = m.repeat(b_exp // m.shape[0], *([1] * (m.ndim - 1)))
        else:
            m = m[:1].expand(b_exp, *([-1] * (m.ndim - 1)))
    return m


def compute_fovea_mask(
    denoised: torch.Tensor,
    prev_denoised: torch.Tensor | None = None,
    blur_passes: int = 2,
    spatial_weight: float = 0.25,
    attn_saliency: torch.Tensor | None = None,
    attn_weight: float = 0.0,
    semantic_mask: torch.Tensor | None = None,
    semantic_weight: float = 0.0,
) -> torch.Tensor:
    """Build smooth hybrid spatial focus mask M in [0, 1] from raw denoised latents (4D/5D)."""
    d_f32 = denoised.float()
    sw = max(0.0, min(1.0, float(spatial_weight)))
    aw = max(0.0, min(1.0, float(attn_weight)))
    sem_w = max(0.0, min(1.0, float(semantic_weight)))

    m_spatial = None
    if sw > 0.0:
        d_hp = d_f32 - _gaussian_blur_2d(d_f32)
        m_spatial = _normalize_spatial_energy(d_hp.abs().mean(dim=1, keepdim=True), blur_passes=blur_passes)

    m_attn = None
    expected_spatial = (d_f32.shape[0], 1) + tuple(d_f32.shape[2:])
    if aw > 0.0 and isinstance(attn_saliency, torch.Tensor) and tuple(attn_saliency.shape) == expected_spatial:
        m_attn = _normalize_spatial_energy(
            attn_saliency.to(device=d_f32.device, dtype=torch.float32),
            blur_passes=blur_passes,
        )
    else:
        aw = 0.0

    m_sem = (
        _prepare_semantic_fovea_mask(semantic_mask, expected_spatial, d_f32.device, blur_passes=blur_passes)
        if sem_w > 0.0
        else None
    )
    if m_sem is None:
        sem_w = 0.0

    if prev_denoised is None:
        w_aux = (sw if m_spatial is not None else 0.0) + (aw if m_attn is not None else 0.0)
        if w_aux <= 0.0:
            m_dyn = torch.zeros(expected_spatial, device=d_f32.device, dtype=torch.float32)
        else:
            aux = 0.0
            if m_spatial is not None:
                aux = aux + sw * m_spatial
            if m_attn is not None:
                aux = aux + aw * m_attn
            # Damp step-0 spatial/attn mask so noisy initial latents are never over-boosted
            m_dyn = min(w_aux, 0.35) * (aux / w_aux)
        if sem_w <= 0.0:
            if w_aux <= 0.0:
                return m_dyn
            return m_dyn * m_dyn * (3.0 - 2.0 * m_dyn)
        m = (1.0 - sem_w) * m_dyn + sem_w * m_sem
        return m * m * (3.0 - 2.0 * m)

    vel = (d_f32 - prev_denoised.float()).pow(2).mean(dim=1, keepdim=True).sqrt()
    m_vel = _normalize_spatial_energy(vel, blur_passes=blur_passes)
    w_aux = (sw if m_spatial is not None else 0.0) + (aw if m_attn is not None else 0.0)
    if w_aux <= 0.0:
        m_dyn = m_vel
    else:
        aux = 0.0
        if m_spatial is not None:
            aux = aux + sw * m_spatial
        if m_attn is not None:
            aux = aux + aw * m_attn
        if w_aux <= 1.0:
            m_dyn = (1.0 - w_aux) * m_vel + aux
        else:
            m_dyn = aux / w_aux
    m = m_dyn if sem_w <= 0.0 else ((1.0 - sem_w) * m_dyn + sem_w * m_sem)
    return m * m * (3.0 - 2.0 * m)


def apply_higs(
    model_patcher,
    w_higs: float = 0.35,
    ema_alpha: float = 0.75,
    eta: float = 0.50,
    start_percent: float = 0.0,
    end_percent: float = 0.85,
    w_low_mult: float = 1.0,
    w_high_mult: float = 1.0,
    max_norm_ratio: float = 0.0,
    fovea_strength: float = 0.0,
    fovea_spatial_weight: float = 0.25,
    fovea_blur_passes: int = 2,
    fovea_attn_weight: float = 0.0,
    fovea_mask: torch.Tensor | None = None,
    fovea_mask_weight: float = 0.50,
) -> None:
    ms = model_patcher.get_model_object("model_sampling")
    sigma_max = max(float(ms.sigma_max), 1e-6)
    start_sigma = float(ms.percent_to_sigma(start_percent))
    end_sigma = float(ms.percent_to_sigma(end_percent))

    state = {
        "ema": None,
        "last_sigma": None,
        "prev_denoised": None,
        "fovea_ema": None,
        "step_attn_saliency": None,
        "stop_attn": False,
    }

    dm = getattr(getattr(model_patcher, "model", None), "diffusion_model", None)
    attn_target = (
        discover_attn_saliency_target(dm)
        if (fovea_strength > 0.0 and fovea_attn_weight > 0.0)
        else None
    )

    if attn_target is not None and hasattr(model_patcher, "add_wrapper_with_key"):
        def _apply_model_attn_wrapper(
            executor, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options=None, **kwargs
        ):
            to = transformer_options if isinstance(transformer_options, dict) else {}
            cou = list(to.get("cond_or_uncond", [0]))
            if 0 not in cou or state["stop_attn"]:
                return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)

            txt_len = (
                int(c_crossattn.shape[1])
                if isinstance(c_crossattn, torch.Tensor) and c_crossattn.ndim >= 2
                else 0
            )
            with AttnSaliencyScope(
                dm,
                attn_target,
                fixed_cond_or_uncond=cou,
                fixed_latent_shape=tuple(x.shape),
                fixed_txt_len=txt_len,
            ) as scope:
                res = executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
                state["step_attn_saliency"] = scope.pop_saliency(x.shape)
                return res

        model_patcher.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.APPLY_MODEL,
            "autoround_higs_attn",
            _apply_model_attn_wrapper,
        )

    def _post_cfg(args):
        denoised = args["denoised"]
        sigma = args["sigma"]
        cur_sigma = float(sigma.reshape(-1)[0].item())
        attn_sal = state["step_attn_saliency"]
        state["step_attn_saliency"] = None

        # Reset automatically on new Pass / resolution change / higher sigma
        is_new_run = (
            state["ema"] is None
            or state["ema"].shape != denoised.shape
            or state["ema"].device != denoised.device
            or (state["last_sigma"] is not None and cur_sigma > state["last_sigma"] + 1e-6)
        )
        if is_new_run:
            raw_f32 = denoised.detach().float().clone()
            state["ema"] = raw_f32
            state["prev_denoised"] = raw_f32
            state["last_sigma"] = cur_sigma
            state["stop_attn"] = cur_sigma < end_sigma - 1e-5
            state["fovea_ema"] = (
                compute_fovea_mask(
                    denoised,
                    None,
                    blur_passes=fovea_blur_passes,
                    spatial_weight=fovea_spatial_weight,
                    attn_saliency=attn_sal,
                    attn_weight=fovea_attn_weight,
                    semantic_mask=fovea_mask,
                    semantic_weight=fovea_mask_weight,
                )
                if fovea_strength > 0.0
                else None
            )
            return denoised

        prev_ema = state["ema"]
        out = denoised
        state["stop_attn"] = cur_sigma < end_sigma - 1e-5

        if fovea_strength > 0.0 and cur_sigma < state["last_sigma"] - 1e-6 and cur_sigma >= end_sigma - 1e-5:
            m_cur = compute_fovea_mask(
                denoised,
                state["prev_denoised"],
                blur_passes=fovea_blur_passes,
                spatial_weight=fovea_spatial_weight,
                attn_saliency=attn_sal,
                attn_weight=fovea_attn_weight,
                semantic_mask=fovea_mask,
                semantic_weight=fovea_mask_weight,
            )
            state["fovea_ema"] = m_cur if state["fovea_ema"] is None else (0.65 * m_cur + 0.35 * state["fovea_ema"])

        # Apply guidance inside [end_sigma, start_sigma]
        if w_higs != 0.0 and (end_sigma - 1e-5 <= cur_sigma <= start_sigma + 1e-5):
            d_f32 = denoised.float()
            delta = d_f32 - prev_ema

            # Orthogonal projection (downweights parallel color/brightness boost via eta)
            if eta < 1.0:
                d_flat = delta.flatten(1)
                x_flat = d_f32.flatten(1)
                denom = (x_flat * x_flat).sum(dim=1, keepdim=True).clamp(min=1e-8)
                proj = ((d_flat * x_flat).sum(dim=1, keepdim=True) / denom) * x_flat
                delta_par = proj.view_as(delta)
                delta = delta + (eta - 1.0) * delta_par

            fovea_active = fovea_strength > 0.0 and state["fovea_ema"] is not None
            if w_low_mult != 1.0 or w_high_mult != 1.0 or fovea_active:
                delta_low = _gaussian_blur_2d(delta)
                delta_high = delta - delta_low
                if fovea_active:
                    fs = max(0.0, min(1.0, float(fovea_strength)))
                    fovea_gain = (1.0 - 0.75 * fs) + fs * state["fovea_ema"]
                    delta_high = delta_high * fovea_gain
                delta = w_low_mult * delta_low + w_high_mult * delta_high

            update = w_higs * delta
            if max_norm_ratio > 0.0:
                u_norm = torch.linalg.vector_norm(update.flatten(1), dim=1, keepdim=True)
                d_norm = torch.linalg.vector_norm(d_f32.flatten(1), dim=1, keepdim=True)
                limit = max_norm_ratio * d_norm
                scale = (limit / u_norm.clamp(min=1e-8)).clamp(max=1.0)
                update = update * scale.view(-1, *([1] * (update.ndim - 1)))

            out = (d_f32 + update).to(denoised.dtype)

        # Advance EMA and raw prev_denoised with step-size-invariant decay when sigma moves forward
        if cur_sigma < state["last_sigma"] - 1e-6:
            dt_norm = (state["last_sigma"] - cur_sigma) / sigma_max
            alpha_eff = 1.0 - (1.0 - ema_alpha) ** (dt_norm / 0.125)
            raw_f32 = denoised.detach().float()
            state["ema"] = alpha_eff * raw_f32 + (1.0 - alpha_eff) * prev_ema
            state["prev_denoised"] = raw_f32
            state["last_sigma"] = cur_sigma

        return out

    def _clear_state(*_args):
        state["ema"] = None
        state["last_sigma"] = None
        state["prev_denoised"] = None
        state["fovea_ema"] = None
        state["step_attn_saliency"] = None
        state["stop_attn"] = False

    # disable_cfg1_optimization=False keeps cfg=1.0 fast (no uncond pass!)
    model_patcher.set_model_sampler_post_cfg_function(_post_cfg, disable_cfg1_optimization=False)
    model_patcher.add_callback_with_key(
        comfy.patcher_extension.CallbacksMP.ON_CLEANUP, "autoround_higs", _clear_state
    )
    model_patcher.add_callback_with_key(
        comfy.patcher_extension.CallbacksMP.ON_DETACH, "autoround_higs", _clear_state
    )


class AutoRoundHiGS:
    DESCRIPTION = "History-Guided Sampling (Ortho-HiGS): steers each step away from a step-size-invariant EMA of past predictions for sharper detail and LoRA/style adherence, with optional frequency band scaling and APG norm clamping."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "w_higs": (
                    "FLOAT",
                    {
                        "default": 0.35,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "Detail crispness and LoRA/style adherence (steers away from past-step EMA). Sweet spot: 0.20–0.45 for 4–8 steps, 0.50–1.0 for 20+ steps. Values too high can cause ringing or over-sharpening."
                    },
                ),
                "eta": (
                    "FLOAT",
                    {
                        "default": 0.50,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Controls how much global contrast, brightness, and saturation punch rides along (0 = pure detail, 1 = unfiltered). Try 0.35–0.50; high eta paired with high w_higs can oversaturate or burn highlights."
                    },
                ),
                "start_percent": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Sampling progress (0.0-1.0) where HiGS starts applying.",
                    },
                ),
                "end_percent": (
                    "FLOAT",
                    {
                        "default": 0.85,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Sampling progress (0.0-1.0) where HiGS stops. Stopping around 0.80-0.85 keeps final textures clean.",
                    },
                ),
            },
            "optional": {
                "w_low_mult": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 3.0,
                        "step": 0.05,
                        "tooltip": "Low-frequency (global lighting/structure) multiplier on the HiGS update (1.0 = neutral). Lower (0.3-0.8) to avoid color/contrast shifts while boosting fine detail.",
                    },
                ),
                "w_high_mult": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 3.0,
                        "step": 0.05,
                        "tooltip": "High-frequency (edges/fine textures) multiplier on the HiGS update (1.0 = neutral). Try 1.1-1.5 for extra crispness; pair with max_norm_ratio if artifacts appear.",
                    },
                ),
                "max_norm_ratio": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "APG-style L2 norm clamp on the HiGS update relative to the denoised latent (0.0 = off). Try 0.15-0.35 when pushing w_higs or w_high_mult high to prevent blown-out norms.",
                    },
                ),
                "fovea_strength": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Foveated HiGS: weights high-frequency detail guidance toward active focal regions while keeping smooth backgrounds calmer (0.0 = uniform HiGS).",
                    },
                ),
                "fovea_spatial_weight": (
                    "FLOAT",
                    {
                        "default": 0.25,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Blend of local spatial detail energy vs step-to-step velocity in the Foveated HiGS mask.",
                    },
                ),
                "fovea_attn_weight": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Optional 0-NFE mid-block attention-saliency blend for Anima/MOSS/Krea2 (0.0 = off; try 0.20-0.30 with fovea_strength > 0).",
                    },
                ),
                "fovea_mask": (
                    "MASK",
                    {
                        "tooltip": "Optional semantic focus mask (e.g. from AutoRound SAMTok-v2 Regions) blended into the Foveated HiGS mask.",
                    },
                ),
                "fovea_mask_weight": (
                    "FLOAT",
                    {
                        "default": 0.50,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Blend weight of semantic fovea_mask vs dynamic fovea mask (0.0 = ignore mask, 1.0 = pure mask).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "AutoRound"

    def patch(
        self,
        model,
        w_higs,
        eta,
        start_percent,
        end_percent,
        w_low_mult=1.0,
        w_high_mult=1.0,
        max_norm_ratio=0.0,
        fovea_strength=0.0,
        fovea_spatial_weight=0.25,
        fovea_attn_weight=0.0,
        fovea_mask=None,
        fovea_mask_weight=0.50,
    ):
        if w_higs == 0.0 or start_percent >= end_percent or (w_low_mult == 0.0 and w_high_mult == 0.0):
            return (model,)
        m = model.clone()
        apply_higs(
            m,
            w_higs=w_higs,
            ema_alpha=0.75,
            eta=eta,
            start_percent=start_percent,
            end_percent=end_percent,
            w_low_mult=w_low_mult,
            w_high_mult=w_high_mult,
            max_norm_ratio=max_norm_ratio,
            fovea_strength=fovea_strength,
            fovea_spatial_weight=fovea_spatial_weight,
            fovea_attn_weight=fovea_attn_weight,
            fovea_mask=fovea_mask,
            fovea_mask_weight=fovea_mask_weight,
        )
        return (m,)

NODE_CLASS_MAPPINGS = {
    "AutoRoundHiGS": AutoRoundHiGS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AutoRoundHiGS": "AutoRound HiGS (History-Guided Sampling)",
}
