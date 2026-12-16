import folder_paths
import comfy.model_management
from .loader import load_autoround_base_model
from .patcher import AutoRoundModelPatcher
from .nag import (
    NODE_CLASS_MAPPINGS as NAG_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as NAG_NODE_DISPLAY_NAME_MAPPINGS,
)
from .encoder import (
    NODE_CLASS_MAPPINGS as CLIP_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as CLIP_NODE_DISPLAY_NAME_MAPPINGS,
)
from .seedvr2d import (
    NODE_CLASS_MAPPINGS as SEEDVR2D_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as SEEDVR2D_NODE_DISPLAY_NAME_MAPPINGS,
)
from .jxl import (
    NODE_CLASS_MAPPINGS as JXL_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as JXL_NODE_DISPLAY_NAME_MAPPINGS,
)
from .spatial_cache import (
    NODE_CLASS_MAPPINGS as SPATIAL_CACHE_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as SPATIAL_CACHE_NODE_DISPLAY_NAME_MAPPINGS,
)
from .guidance import (
    NODE_CLASS_MAPPINGS as HIGS_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as HIGS_NODE_DISPLAY_NAME_MAPPINGS,
)
from .samplers import (
    register_dmd2_samplers,
    register_foveated_samplers,
    register_detail_schedulers,
    NODE_CLASS_MAPPINGS as SAMPLER_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as SAMPLER_NODE_DISPLAY_NAME_MAPPINGS,
)
register_dmd2_samplers()
register_foveated_samplers()
register_detail_schedulers()
from .nim_chat import (
    NODE_CLASS_MAPPINGS as NIM_NODES,
    NODE_DISPLAY_NAME_MAPPINGS as NIM_NAMES,
)
from .samtok import (
    NODE_CLASS_MAPPINGS as SAMTOK_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as SAMTOK_NODE_DISPLAY_NAME_MAPPINGS,
)

try:
    from .backends.fused_ops import install_seedvr2_dit_hooks
    install_seedvr2_dit_hooks()
except Exception:
    pass

try:
    from .backends.qwen35_triton import install_qwen35_triton_hooks
    install_qwen35_triton_hooks()
except Exception:
    pass

try:
    from .backends.rocm_compat import install_rocm_compat_hooks
    install_rocm_compat_hooks()
except Exception:
    pass

class AutoRoundDiTLoader:
    DESCRIPTION = "Loads AutoRound/GPTQ W4A16 or W8A8 diffusion transformer checkpoints with Triton/HIP kernels and LoRA/DoRA patching."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "unet_name": (
                    folder_paths.get_filename_list("diffusion_models"),
                    {"tooltip": "AutoRound W4A16 or W8A8 diffusion model checkpoint in models/diffusion_models/."},
                ),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_unet"
    CATEGORY = "loaders/AutoRound"

    def load_unet(self, unet_name: str):
        model_path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        base_model = load_autoround_base_model(model_path, unet_name)
        patcher = AutoRoundModelPatcher(
            base_model,
            load_device=comfy.model_management.get_torch_device(),
            offload_device=comfy.model_management.unet_offload_device(),
        )
        return (patcher,)


NODE_CLASS_MAPPINGS = {
    "AutoRoundDiTLoader": AutoRoundDiTLoader,
    **NAG_NODE_CLASS_MAPPINGS,
    **CLIP_NODE_CLASS_MAPPINGS,
    **SEEDVR2D_NODE_CLASS_MAPPINGS,
    **JXL_NODE_CLASS_MAPPINGS,
    **SPATIAL_CACHE_NODE_CLASS_MAPPINGS,
    **HIGS_NODE_CLASS_MAPPINGS,
    **SAMPLER_NODE_CLASS_MAPPINGS,
    **NIM_NODES,
    **SAMTOK_NODE_CLASS_MAPPINGS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AutoRoundDiTLoader": "AutoRound DiT Loader (W4A16 / W8A8)",
    **NAG_NODE_DISPLAY_NAME_MAPPINGS,
    **CLIP_NODE_DISPLAY_NAME_MAPPINGS,
    **SEEDVR2D_NODE_DISPLAY_NAME_MAPPINGS,
    **JXL_NODE_DISPLAY_NAME_MAPPINGS,
    **SPATIAL_CACHE_NODE_DISPLAY_NAME_MAPPINGS,
    **HIGS_NODE_DISPLAY_NAME_MAPPINGS,
    **SAMPLER_NODE_DISPLAY_NAME_MAPPINGS,
    **NIM_NAMES,
    **SAMTOK_NODE_DISPLAY_NAME_MAPPINGS,
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
