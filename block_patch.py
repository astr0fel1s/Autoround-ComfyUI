"""Order-independent block forward patch composer for SpatialCache (outer), RegionalXAttn (middle), and NAG (inner)."""


def _unpack_slots(slots):
    if len(slots) == 3:
        base_fn, cache_fn, nag_fn = slots
        return base_fn, cache_fn, None, nag_fn
    return slots


def get_base_block_forward(model_patcher, key: str, default_orig):
    """Return the underlying unpatched block forward for a ModelPatcher object_patch key."""
    existing = getattr(model_patcher, "object_patches", {}).get(key)
    if existing is not None:
        slots = getattr(existing, "_autoround_slots", None)
        if slots is not None:
            return slots[0]
        return existing
    return getattr(default_orig, "_autoround_base_orig", default_orig)


def install_block_patch(model_patcher, key: str, default_orig, slot: str, fn):
    """Install a 'cache' (outer), 'regional' (middle), or 'nag' (inner) block wrapper without clobbering others."""
    if slot not in ("cache", "regional", "nag"):
        raise ValueError(f"Unknown block patch slot: {slot!r}")

    existing = getattr(model_patcher, "object_patches", {}).get(key)
    slots = getattr(existing, "_autoround_slots", None) if existing is not None else None
    if slots is not None:
        base_fn, cache_fn, regional_fn, nag_fn = _unpack_slots(slots)
    else:
        base_fn = existing if existing is not None else getattr(default_orig, "_autoround_base_orig", default_orig)
        cache_fn = None
        regional_fn = None
        nag_fn = None

    if slot == "cache":
        cache_fn = fn
    elif slot == "regional":
        regional_fn = fn
    else:
        nag_fn = fn

    composed = base_fn
    if nag_fn is not None:
        prev_nag = composed
        n_fn = nag_fn

        def _nag_wrap(*args, **kwargs):
            return n_fn(prev_nag, *args, **kwargs)

        composed = _nag_wrap

    if regional_fn is not None:
        prev_reg = composed
        r_fn = regional_fn

        def _reg_wrap(*args, **kwargs):
            return r_fn(prev_reg, *args, **kwargs)

        composed = _reg_wrap

    if cache_fn is not None:
        prev_cache = composed
        c_fn = cache_fn

        def _cache_wrap(*args, **kwargs):
            return c_fn(prev_cache, *args, **kwargs)

        composed = _cache_wrap

    composed._autoround_slots = (base_fn, cache_fn, regional_fn, nag_fn)
    composed._autoround_base_orig = base_fn
    model_patcher.add_object_patch(key, composed)
