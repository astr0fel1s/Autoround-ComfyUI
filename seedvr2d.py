import copy
import types
import torch
import torch.nn.functional as F
import comfy.ops


def _conv3d_via_conv2d(x, weight, bias=None, stride=(1, 1, 1), padding=(0, 0, 0), dilation=(1, 1, 1), groups=1):
    b, c_in, _, h, w = x.shape
    c_out, _, kt, _, _ = weight.shape
    st, sh, sw = stride
    pt, ph, pw = padding
    dt, dh, dw = dilation

    if pt > 0:
        x = F.pad(x, (0, 0, 0, 0, pt, pt))

    t_out = (x.size(2) - ((kt - 1) * dt + 1)) // st + 1
    if t_out <= 0:
        return F.conv3d(x, weight, bias, stride=stride, padding=(0, ph, pw), dilation=dilation, groups=groups)

    if weight.dtype != x.dtype:
        weight = weight.to(dtype=x.dtype)
    if bias is not None and bias.dtype != x.dtype:
        bias = bias.to(dtype=x.dtype)

    out = None
    for idx in range(kt):
        if t_out == 1:
            x_2d = x[:, :, idx * dt]
        else:
            xs = x[:, :, idx * dt : idx * dt + t_out * st : st]  # (B, C_in, T_out, H, W)
            x_2d = xs.permute(0, 2, 1, 3, 4).reshape(b * t_out, c_in, h, w)
        w_2d = weight[:, :, idx]
        if not w_2d.is_contiguous():
            w_2d = w_2d.contiguous()
        y_2d = F.conv2d(
            x_2d,
            w_2d,
            bias=(bias if idx == 0 else None),
            stride=(sh, sw),
            padding=(ph, pw),
            dilation=(dh, dw),
            groups=groups,
        )
        if out is None:
            out = y_2d
        else:
            out.add_(y_2d)

    if t_out == 1:
        return out.unsqueeze(2)
    _, _, h_out, w_out = out.shape
    return out.reshape(b, t_out, c_out, h_out, w_out).permute(0, 2, 1, 3, 4)


def _can_use_2d_conv(conv, x) -> bool:
    return (
        torch.is_tensor(x)
        and x.ndim == 5
        and x.size(2) == 1
        and conv.padding_mode == "zeros"
        and isinstance(conv.padding, tuple)
        and conv.dilation[0] == 1
        and conv.kernel_size[0] == (conv.temporal_padding * 2 + 1)
    )


def _patch_seedvr2_vae_module(fsm) -> int:
    from comfy.ldm.seedvr.vae import (
        Downsample3D,
        InflatedCausalConv3d,
        MemoryState,
        Upsample3D,
    )

    if getattr(fsm, "_seedvr2d_hooked", False):
        return 0

    patched = 0

    def _hook_conv_forward(conv_mod):
        orig_conv_forward = conv_mod._conv_forward

        def _conv2d_fallback(self, input, weight, bias, _orig=orig_conv_forward, **kwargs):
            if (
                not kwargs.get("autopad", False)
                and getattr(fsm, "_seedvr2d_enabled", True)
                and torch.is_tensor(input)
                and input.ndim == 5
                and isinstance(self.padding, tuple)
                and self.padding_mode == "zeros"
            ):
                return _conv3d_via_conv2d(
                    input,
                    weight,
                    bias,
                    stride=self.stride,
                    padding=self.padding,
                    dilation=self.dilation,
                    groups=self.groups,
                )
            return _orig(input, weight, bias, **kwargs)

        conv_mod._conv_forward = types.MethodType(_conv2d_fallback, conv_mod)

    for mod in fsm.modules():
        if isinstance(mod, InflatedCausalConv3d):
            orig_forward = mod.forward
            orig_ck_applies = mod._ck_applies

            def _no_ck_when_enabled(self, x, _orig=orig_ck_applies):
                if getattr(fsm, "_seedvr2d_enabled", True) and _can_use_2d_conv(self, x):
                    return False
                return _orig(x)

            mod._ck_applies = types.MethodType(_no_ck_when_enabled, mod)
            _hook_conv_forward(mod)

            def _conv2d_forward(
                self,
                input,
                memory_state: MemoryState = MemoryState.UNSET,
                memory_cache=None,
                _orig=orig_forward,
            ):
                if (
                    getattr(fsm, "_seedvr2d_enabled", True)
                    and memory_state == MemoryState.DISABLED
                    and _can_use_2d_conv(self, input)
                ):
                    if memory_cache is not None:
                        memory_cache.pop(self, None)
                    x_2d = input.squeeze(2)
                    weight, bias, offload_stream = comfy.ops.cast_bias_weight(self, x_2d, offloadable=True)
                    try:
                        w_2d = weight.sum(dim=2) if weight.size(2) > 1 else weight.squeeze(2)
                        if x_2d.is_contiguous(memory_format=torch.channels_last):
                            w_2d = w_2d.contiguous(memory_format=torch.channels_last)
                        out = F.conv2d(
                            x_2d,
                            w_2d,
                            bias,
                            stride=self.stride[1:],
                            padding=self.padding[1:],
                            dilation=self.dilation[1:],
                            groups=self.groups,
                        )
                        return out.unsqueeze(2)
                    finally:
                        comfy.ops.uncast_bias_weight(self, weight, bias, offload_stream)
                return _orig(input, memory_state, memory_cache)

            mod.forward = types.MethodType(_conv2d_forward, mod)

            if hasattr(mod, "fused_norm_conv"):
                orig_fused = mod.fused_norm_conv

                def _fused_skip(
                    self,
                    source,
                    norm,
                    memory_state,
                    memory_cache,
                    residual=None,
                    _orig=orig_fused,
                ):
                    if (
                        getattr(fsm, "_seedvr2d_enabled", True)
                        and memory_state == MemoryState.DISABLED
                        and source
                        and _can_use_2d_conv(self, source[0])
                    ):
                        return None
                    return _orig(source, norm, memory_state, memory_cache, residual=residual)

                mod.fused_norm_conv = types.MethodType(_fused_skip, mod)

            patched += 1

        elif isinstance(mod, Upsample3D):
            _hook_conv_forward(mod.upscale_conv)
            orig_run = mod.run

            def _upsample_2d_run(self, source, memory_state, memory_cache, _orig=orig_run):
                if (
                    getattr(fsm, "_seedvr2d_enabled", True)
                    and memory_state == MemoryState.DISABLED
                    and tuple(self.upscale_conv.kernel_size) == (1, 1, 1)
                    and source
                    and source[0].ndim == 5
                    and source[0].size(2) == 1
                ):
                    x = source.pop()
                    b, c, _, h, w = x.shape
                    sr, tr = self.spatial_ratio, self.temporal_ratio
                    x_2d = x.squeeze(2)
                    del x

                    weight, bias, offload_stream = comfy.ops.cast_bias_weight(
                        self.upscale_conv, x_2d, offloadable=True
                    )
                    try:
                        w_t0 = (
                            weight.reshape(sr, sr, tr, c, -1)[:, :, 0, :, :]
                            .reshape(sr * sr * c, -1, 1, 1)
                        )
                        b_t0 = None if bias is None else bias.reshape(sr, sr, tr, c)[:, :, 0, :].reshape(-1)
                        if x_2d.is_contiguous(memory_format=torch.channels_last):
                            w_t0 = w_t0.contiguous(memory_format=torch.channels_last)
                        y = F.conv2d(x_2d, w_t0, b_t0)
                    finally:
                        comfy.ops.uncast_bias_weight(self.upscale_conv, weight, bias, offload_stream)
                    del x_2d

                    hidden_states = (
                        y.reshape(b, sr, sr, c, h, w)
                        .permute(0, 3, 4, 1, 5, 2)
                        .reshape(b, c, 1, h * sr, w * sr)
                    )
                    del y
                    return self.conv(hidden_states, memory_state=memory_state, memory_cache=memory_cache)
                return _orig(source, memory_state, memory_cache)

            mod.run = types.MethodType(_upsample_2d_run, mod)
            patched += 1

        elif isinstance(mod, Downsample3D):
            orig_run = mod.run

            def _downsample_2d_run(self, source, memory_state, memory_cache, _orig=orig_run):
                if (
                    getattr(fsm, "_seedvr2d_enabled", True)
                    and memory_state == MemoryState.DISABLED
                    and source
                    and _can_use_2d_conv(self.conv, source[0])
                    and tuple(self.conv.kernel_size[1:]) == (3, 3)
                    and tuple(self.conv.stride[1:]) == (2, 2)
                    and tuple(self.conv.padding[1:]) == (0, 0)
                    and tuple(self.conv.dilation[1:]) == (1, 1)
                ):
                    if memory_cache is not None:
                        memory_cache.pop(self.conv, None)
                    x = source.pop()
                    b, _, _, h, w = x.shape
                    x_2d = x.squeeze(2)
                    del x

                    weight, bias, offload_stream = comfy.ops.cast_bias_weight(self.conv, x_2d, offloadable=True)
                    try:
                        w_2d = weight.sum(dim=2) if weight.size(2) > 1 else weight.squeeze(2)
                        if x_2d.is_contiguous(memory_format=torch.channels_last):
                            w_2d = w_2d.contiguous(memory_format=torch.channels_last)
                        grp = self.conv.groups

                        if h >= 64 and w >= 64:
                            h_out, w_out = h // 2, w // 2
                            interior = F.conv2d(x_2d, w_2d, bias, stride=(2, 2), padding=(0, 0), groups=grp)
                            h_int, w_int = interior.shape[2], interior.shape[3]
                            if h_int == h_out and w_int == w_out:
                                out = interior
                            else:
                                mem_fmt = (
                                    torch.channels_last
                                    if interior.is_contiguous(memory_format=torch.channels_last)
                                    else torch.contiguous_format
                                )
                                out = torch.empty(
                                    (b, w_2d.size(0), h_out, w_out),
                                    device=interior.device,
                                    dtype=interior.dtype,
                                    memory_format=mem_fmt,
                                )
                                out[:, :, :h_int, :w_int] = interior
                                del interior
                                if h_int < h_out:
                                    bot = F.pad(x_2d[:, :, 2 * h_int :, :], (0, 1, 0, 1), mode="constant", value=0)
                                    out[:, :, h_int:, :] = F.conv2d(bot, w_2d, bias, stride=(2, 2), padding=(0, 0), groups=grp)
                                if w_int < w_out and h_int > 0:
                                    right = F.pad(x_2d[:, :, : 2 * h_int + 1, 2 * w_int :], (0, 1, 0, 0), mode="constant", value=0)
                                    out[:, :, :h_int, w_int:] = F.conv2d(right, w_2d, bias, stride=(2, 2), padding=(0, 0), groups=grp)
                            del x_2d
                            return out.unsqueeze(2)

                        x_pad = F.pad(x_2d, (0, 1, 0, 1), mode="constant", value=0)
                        del x_2d
                        out = F.conv2d(x_pad, w_2d, bias, stride=(2, 2), padding=(0, 0), groups=grp)
                        return out.unsqueeze(2)
                    finally:
                        comfy.ops.uncast_bias_weight(self.conv, weight, bias, offload_stream)
                return _orig(source, memory_state, memory_cache)

            mod.run = types.MethodType(_downsample_2d_run, mod)
            patched += 1

    fsm._seedvr2d_hooked = True
    return patched


def _patch_ace_music_decoder(fsm, enabled_attr: str = "_autoround_vae_fused_enabled") -> int:
    if getattr(fsm, "_ace_music_decoder_hooked", False):
        return 0

    try:
        from comfy.ldm.ace.music_flash_decoder import (
            AceMusicFlashDecoder,
            FoldedSnake,
            SpectralBlock,
        )
    except ImportError:
        return 0

    if not isinstance(fsm, AceMusicFlashDecoder):
        return 0

    from .backends.fused_ops import fused_conv2d_small_cout, fused_folded_snake

    patched = 0

    for mod in fsm.modules():
        if isinstance(mod, FoldedSnake):
            orig_fwd = mod.forward
            channelwise = len(mod.shape) == 3

            def _snake_fwd(self, x, _orig=orig_fwd, _cw=channelwise):
                if getattr(fsm, enabled_attr, False) and x.is_cuda:
                    alpha = comfy.ops.cast_to_input(self.alpha, x, copy=False)
                    inv_beta = comfy.ops.cast_to_input(self.inverse_beta, x, copy=False)
                    return fused_folded_snake(x, alpha, inv_beta, channelwise=_cw)
                return _orig(x)

            mod.forward = types.MethodType(_snake_fwd, mod)
            patched += 1

        elif isinstance(mod, SpectralBlock):
            orig_fwd = mod.forward

            def _spectral_fwd(self, x, _orig=orig_fwd):
                if getattr(fsm, enabled_attr, False) and x.is_cuda:
                    x_in = x.contiguous() if x.is_contiguous(memory_format=torch.channels_last) else x
                    h = self.act(x_in)
                    h = self.conv1(h)
                    h = self.act(h)
                    out = self.transposed_conv(h)
                    del h
                    sc = self.projection(x_in)
                    if self.stride != (1, 1):
                        sc = F.interpolate(sc, scale_factor=self.stride, mode="nearest")
                    out.add_(sc)
                    del sc
                    return out
                return _orig(x)

            mod.forward = types.MethodType(_spectral_fwd, mod)
            patched += 1

    out_conv = getattr(fsm, "output_conv", None)
    if out_conv is not None and hasattr(out_conv, "_conv_forward"):
        orig_conv_fwd = out_conv._conv_forward

        def _out_conv_fwd(self, input, weight, bias, _orig=orig_conv_fwd):
            if (
                getattr(fsm, enabled_attr, False)
                and input.is_cuda
                and tuple(self.stride) == (1, 1)
                and tuple(self.dilation) == (1, 1)
                and self.groups == 1
                and weight.shape[0] <= 8
            ):
                return fused_conv2d_small_cout(input, weight, bias, padding=tuple(self.padding))
            return _orig(input, weight, bias)

        out_conv._conv_forward = types.MethodType(_out_conv_fwd, out_conv)
        patched += 1

    orig_decode_chunk = fsm.decode_chunk

    def _fast_decode_chunk(self, z, window, _orig=orig_decode_chunk):
        if not (getattr(fsm, enabled_attr, False) and z.is_cuda):
            return _orig(z, window)
        b, _, frames = z.shape
        h = self.bottleneck_block(z).reshape(b, 1024, 8, frames).transpose(2, 3).contiguous()
        pre = self.pre_split_block(h)
        del h
        audio = []
        for channel in pre.chunk(2, dim=1):
            ch = channel.contiguous()
            stream_out = self.decoder_stream(ch)
            del ch
            real, imag = self.output_conv(stream_out).float().unbind(1)
            del stream_out
            spec = F.pad(torch.complex(real, imag).transpose(1, 2), (0, 0, 0, 1))
            audio.append(torch.istft(spec, 4096, 480, window=window, length=frames * 1920 + 240)[:, :frames * 1920])
        del pre
        return torch.stack(audio, dim=1)

    fsm.decode_chunk = types.MethodType(_fast_decode_chunk, fsm)
    patched += 1

    fsm._ace_music_decoder_hooked = True
    return patched


class SeedVR2DVAE:
    DESCRIPTION = (
        "Applies fused Triton Norm+SiLU across SeedVR2, Wan/Qwen2D (Anima), and SD/Flux VAEs, "
        "3D->Conv2d fast-path patching for SeedVR2 VideoAutoencoderKLWrapper, and fused NCHW "
        "FoldedSnake + zero-workspace output Conv2d for ACE Music Flash Audio VAE."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "enabled": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Enable SeedVR2 2D Conv2d fast path, fused Triton GroupNorm/RMSNorm + SiLU across supported VAEs, and ACE Music Flash Audio VAE fast path.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("VAE",)
    FUNCTION = "patch_vae"
    CATEGORY = "AutoRound"

    def patch_vae(self, vae, enabled: bool = True):
        from .backends.fused_ops import patch_vae_fused_norms

        fsm = getattr(vae, "first_stage_model", None)
        if fsm is None:
            return (vae,)

        is_seedvr2 = False
        try:
            from comfy.ldm.seedvr.vae import VideoAutoencoderKLWrapper
            is_seedvr2 = isinstance(fsm, VideoAutoencoderKLWrapper)
        except ImportError:
            pass

        if is_seedvr2:
            if not hasattr(fsm, "_seedvr2d_enabled"):
                fsm._seedvr2d_enabled = False
            count = _patch_seedvr2_vae_module(fsm)
            norm_count = patch_vae_fused_norms(fsm, enabled_attr="_seedvr2d_enabled")
            if count or norm_count:
                print(
                    f"[AutoRoundFusedVAE] Hooked {count} 3D layers -> Conv2d fast path, "
                    f"{norm_count} fused Norm+SiLU blocks"
                )
            attr_name = "_seedvr2d_enabled"
        else:
            attr_name = "_autoround_vae_fused_enabled"
            if not hasattr(fsm, attr_name):
                setattr(fsm, attr_name, False)
            ace_count = _patch_ace_music_decoder(fsm, enabled_attr=attr_name)
            norm_count = patch_vae_fused_norms(fsm, enabled_attr=attr_name)
            if ace_count > 0:
                fsm._autoround_vae_norm_hooked = True
                print(f"[AutoRoundFusedVAE] Hooked {ace_count} fast-path modules on {type(fsm).__name__}")
            elif norm_count > 0:
                fsm._autoround_vae_norm_hooked = True
                print(f"[AutoRoundFusedVAE] Hooked {norm_count} fused Norm+SiLU layers on {type(fsm).__name__}")
            elif not getattr(fsm, "_autoround_vae_norm_hooked", False):
                print(f"[AutoRoundFusedVAE] No supported VAE norm blocks found ({type(fsm).__name__}); bypassing.")
                return (vae,)

        if hasattr(vae, "clone"):
            try:
                cloned = vae.clone()
            except TypeError:
                cloned = copy.copy(vae)
        else:
            cloned = copy.copy(vae)
        flag = bool(enabled)
        for method_name in ("decode", "decode_tiled", "encode", "encode_tiled"):
            orig_method = getattr(cloned, method_name, None)
            if orig_method is not None:
                def _scoped_call(*args, _orig=orig_method, _fsm=fsm, _flag=flag, _attr=attr_name, **kwargs):
                    prev = getattr(_fsm, _attr, False)
                    setattr(_fsm, _attr, _flag)
                    try:
                        return _orig(*args, **kwargs)
                    finally:
                        setattr(_fsm, _attr, prev)

                setattr(cloned, method_name, _scoped_call)
        return (cloned,)


NODE_CLASS_MAPPINGS = {
    "SeedVR2DVAE": SeedVR2DVAE,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SeedVR2DVAE": "AutoRound Fused VAE (Fast Path)",
}
