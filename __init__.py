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
from .samplers.dmd2 import (
    register_dmd2_samplers,
    NODE_CLASS_MAPPINGS as DMD2_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as DMD2_NODE_DISPLAY_NAME_MAPPINGS,
)
register_dmd2_samplers()
from .samplers.noise import (
    NODE_CLASS_MAPPINGS as NOISE_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as NOISE_NODE_DISPLAY_NAME_MAPPINGS,
)

class AutoRoundDiTLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "unet_name": (folder_paths.get_filename_list("diffusion_models"),),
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
    **DMD2_NODE_CLASS_MAPPINGS,
    **NOISE_NODE_CLASS_MAPPINGS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AutoRoundDiTLoader": "AutoRound DiT Loader (W4A16 / W8A8)",
    **NAG_NODE_DISPLAY_NAME_MAPPINGS,
    **CLIP_NODE_DISPLAY_NAME_MAPPINGS,
    **SEEDVR2D_NODE_DISPLAY_NAME_MAPPINGS,
    **JXL_NODE_DISPLAY_NAME_MAPPINGS,
    **SPATIAL_CACHE_NODE_DISPLAY_NAME_MAPPINGS,
    **HIGS_NODE_DISPLAY_NAME_MAPPINGS,
    **DMD2_NODE_DISPLAY_NAME_MAPPINGS,
    **NOISE_NODE_DISPLAY_NAME_MAPPINGS,
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
