"""Order-independent block forward patch composer for SpatialCache (outer) + NAG (inner)."""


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
    """Install a 'cache' (outer) or 'nag' (inner) block wrapper without clobbering the other."""
    if slot not in ("cache", "nag"):
        raise ValueError(f"Unknown block patch slot: {slot!r}")

    existing = getattr(model_patcher, "object_patches", {}).get(key)
    slots = getattr(existing, "_autoround_slots", None) if existing is not None else None
    if slots is not None:
        base_fn, cache_fn, nag_fn = slots
    else:
        base_fn = existing if existing is not None else getattr(default_orig, "_autoround_base_orig", default_orig)
        cache_fn = None
        nag_fn = None

    if slot == "cache":
        cache_fn = fn
    else:
        nag_fn = fn

    if cache_fn is not None and nag_fn is not None:
        def _inner(*args, **kwargs):
            return nag_fn(base_fn, *args, **kwargs)

        def _dispatch(*args, **kwargs):
            return cache_fn(_inner, *args, **kwargs)
    elif cache_fn is not None:
        def _dispatch(*args, **kwargs):
            return cache_fn(base_fn, *args, **kwargs)
    elif nag_fn is not None:
        def _dispatch(*args, **kwargs):
            return nag_fn(base_fn, *args, **kwargs)
    else:
        _dispatch = base_fn

    _dispatch._autoround_slots = (base_fn, cache_fn, nag_fn)
    _dispatch._autoround_base_orig = base_fn
    model_patcher.add_object_patch(key, _dispatch)
