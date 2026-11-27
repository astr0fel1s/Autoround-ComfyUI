import torch

QKV_SPECS = (
    ("qkv", ("q", "k", "v")),
    ("to_qkv", ("to_q", "to_k", "to_v")),
    ("qkv_proj", ("q_proj", "k_proj", "v_proj")),
)
_QKV_SPECS = QKV_SPECS


def expose_virtual_weight_keys(module, state_dict, prefix, local_metadata):
    """Expose virtual .weight keys (including fused QKV) for LoraLoader."""
    from .patcher import AutoRoundLinear  # local import avoids cycle with patcher.py

    qkv_groups = {}
    for name, mod in module.named_modules():
        if not isinstance(mod, AutoRoundLinear):
            continue

        ql = mod.qlinear
        weight_key = f"{prefix}{name}.weight"
        if weight_key not in state_dict:
            state_dict[weight_key] = torch.empty(
                (ql.out_features, ql.in_features),
                device="meta",
                dtype=torch.bfloat16,
            )

        base, sep, branch = name.rpartition(".")
        if sep:
            for fused_name, branches in QKV_SPECS:
                if branch in branches:
                    qkv_groups.setdefault((base, fused_name, branches), {})[branch] = ql

    for (base, fused_name, branches), found in qkv_groups.items():
        if all(b in found for b in branches):
            qkv_key = f"{prefix}{base}.{fused_name}.weight"
            if qkv_key not in state_dict:
                tot_out = sum(found[b].out_features for b in branches)
                state_dict[qkv_key] = torch.empty(
                    (tot_out, found[branches[0]].in_features),
                    device="meta",
                    dtype=torch.bfloat16,
                )
