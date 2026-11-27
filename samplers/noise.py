import math
import torch
import torch.nn.functional as F
import comfy.sample


def _normalize_channels(x: torch.Tensor) -> torch.Tensor:
    mean = x.mean(dim=(-2, -1), keepdim=True)
    std = x.std(dim=(-2, -1), keepdim=True, unbiased=False).clamp_min(1e-6)
    return (x - mean) / std


def _spectral_tilt(x: torch.Tensor, alpha: float) -> torch.Tensor:
    """
    Tilt the 2D spatial power spectrum of noise:
      alpha < 0 : pink/brown bias (softer, moodier low-frequency structure)
      alpha > 0 : blue/violet bias (crisper high-frequency line/texture detail)
    """
    h, w = x.shape[-2], x.shape[-1]
    fy = torch.fft.fftfreq(h, device=x.device, dtype=torch.float32)
    fx = torch.fft.rfftfreq(w, device=x.device, dtype=torch.float32)
    fy, fx = torch.meshgrid(fy, fx, indexing="ij")
    freq = torch.sqrt(fy * fy + fx * fx)

    weight = torch.zeros_like(freq)
    nonzero = freq > 0
    weight[nonzero] = freq[nonzero].pow(alpha)

    spec = torch.fft.rfft2(x, dim=(-2, -1))
    tilted = torch.fft.irfft2(spec * weight, s=(h, w), dim=(-2, -1))
    return _normalize_channels(tilted)


def _pyramid_noise(
    shape: torch.Size,
    device: torch.device,
    seed: int,
    levels: int = 3,
    discount: float = 0.8,
    batch_inds=None,
) -> torch.Tensor:
    """Multi-scale bilinearly upsampled Gaussian noise (handles 4D and 5D latents)."""
    h, w = shape[-2], shape[-1]
    batch_size = shape[0]
    per_item_rest = math.prod(shape[1:-2])

    if batch_inds is None:
        flat_batch = batch_size * per_item_rest
        gen = torch.Generator(device="cpu").manual_seed((int(seed) + 1337) & 0x7FFFFFFFFFFFFFFF)
        acc = torch.zeros((flat_batch, 1, h, w), device=device, dtype=torch.float32)
        for lvl in range(1, levels + 1):
            scale = 2 ** lvl
            lh = max(1, h // scale)
            lw = max(1, w // scale)
            if lh == h and lw == w:
                break
            n = torch.randn((flat_batch, 1, lh, lw), generator=gen, dtype=torch.float32).to(device)
            up = F.interpolate(n, size=(h, w), mode="bilinear", align_corners=False)
            acc = acc + (discount ** lvl) * up
        return _normalize_channels(acc.view(shape))

    acc_items = []
    for b_idx in batch_inds:
        b_seed = (int(seed) + 1337 + int(b_idx)) & 0x7FFFFFFFFFFFFFFF
        gen = torch.Generator(device="cpu").manual_seed(b_seed)
        item_acc = torch.zeros((per_item_rest, 1, h, w), device=device, dtype=torch.float32)
        for lvl in range(1, levels + 1):
            scale = 2 ** lvl
            lh = max(1, h // scale)
            lw = max(1, w // scale)
            if lh == h and lw == w:
                break
            n = torch.randn((per_item_rest, 1, lh, lw), generator=gen, dtype=torch.float32).to(device)
            up = F.interpolate(n, size=(h, w), mode="bilinear", align_corners=False)
            item_acc = item_acc + (discount ** lvl) * up
        acc_items.append(item_acc)
    acc = torch.cat(acc_items, dim=0)
    return _normalize_channels(acc.view(shape))


class _SpectralPyramidNoiseGen:
    def __init__(
        self,
        seed: int,
        spectral_alpha: float,
        pyramid_weight: float,
        pyramid_discount: float,
        pyramid_levels: int,
    ):
        self.seed = seed
        self.spectral_alpha = spectral_alpha
        self.pyramid_weight = pyramid_weight
        self.pyramid_discount = pyramid_discount
        self.pyramid_levels = pyramid_levels

    def generate_noise(self, input_latent):
        latent_image = input_latent["samples"]
        batch_inds = input_latent["batch_index"] if "batch_index" in input_latent else None
        base = comfy.sample.prepare_noise(latent_image, self.seed, batch_inds)

        if self.spectral_alpha == 0.0 and self.pyramid_weight <= 0.0:
            return base

        orig_dtype = base.dtype
        out = base.to(torch.float32)

        if self.spectral_alpha != 0.0:
            out = _spectral_tilt(out, self.spectral_alpha)

        if self.pyramid_weight > 0.0:
            w = min(1.0, max(0.0, self.pyramid_weight))
            pyr = _pyramid_noise(
                out.shape,
                out.device,
                self.seed,
                levels=self.pyramid_levels,
                discount=self.pyramid_discount,
                batch_inds=batch_inds,
            )
            out = math.sqrt(max(0.0, 1.0 - w * w)) * out + w * pyr
            out = _normalize_channels(out)

        return out.to(orig_dtype)


class SpectralPyramidNoise:
    DESCRIPTION = "Custom initial noise generator combining 2D FFT spectral tilting (pink/blue noise) and multi-scale pyramid noise."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "noise_seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "control_after_generate": True,
                        "tooltip": "Random seed for the base Gaussian and pyramid noise tensors.",
                    },
                ),
                "spectral_alpha": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": -1.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Negative = pink/moodier lighting; Positive = blue/crisper fine detail.",
                    },
                ),
                "pyramid_weight": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Multi-scale low-frequency blend. Keep around 0.05-0.20 for DMD2.",
                    },
                ),
                "pyramid_discount": (
                    "FLOAT",
                    {
                        "default": 0.8,
                        "min": 0.1,
                        "max": 0.95,
                        "step": 0.05,
                        "tooltip": "Amplitude decay factor per coarser pyramid octave (0.1-0.95). Higher values emphasize broader low-frequency structure.",
                    },
                ),
                "pyramid_levels": (
                    "INT",
                    {
                        "default": 3,
                        "min": 1,
                        "max": 5,
                        "step": 1,
                        "tooltip": "Number of downsampled spatial octaves blended into the pyramid noise (1-5). 3 is a good default.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("NOISE",)
    CATEGORY = "sampling/custom_sampling/noise"
    FUNCTION = "get_noise"

    def get_noise(
        self,
        noise_seed: int,
        spectral_alpha: float,
        pyramid_weight: float,
        pyramid_discount: float,
        pyramid_levels: int,
    ):
        return (
            _SpectralPyramidNoiseGen(
                seed=noise_seed,
                spectral_alpha=spectral_alpha,
                pyramid_weight=pyramid_weight,
                pyramid_discount=pyramid_discount,
                pyramid_levels=pyramid_levels,
            ),
        )


NODE_CLASS_MAPPINGS = {
    "SpectralPyramidNoise": SpectralPyramidNoise,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SpectralPyramidNoise": "Spectral / Pyramid Noise",
}
