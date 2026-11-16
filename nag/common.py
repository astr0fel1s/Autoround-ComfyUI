import torch


def apply_nag_blend(
    z_pos: torch.Tensor,
    z_neg: torch.Tensor,
    scale: float,
    tau: float,
    alpha: float,
) -> torch.Tensor:
    z_p = z_pos.float()
    z_n = z_neg.float()
    z_hat = z_p * scale - z_n * (scale - 1.0)

    norm_p = torch.linalg.vector_norm(z_p, ord=1, dim=-1, keepdim=True).clamp(min=1e-6)
    norm_h = torch.linalg.vector_norm(z_hat, ord=1, dim=-1, keepdim=True).clamp(min=1e-6)
    clamp_factor = torch.minimum(torch.ones_like(norm_h), (tau * norm_p) / norm_h)
    z_hat = z_hat * clamp_factor

    return (alpha * z_hat + (1.0 - alpha) * z_p).to(z_pos.dtype)


def extract_cur_sigma(t) -> float:
    if isinstance(t, torch.Tensor):
        return float(t.reshape(-1)[0])
    if hasattr(t, "__len__"):
        return float(t[0])
    return float(t)
