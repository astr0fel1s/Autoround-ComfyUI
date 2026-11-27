import json
import mimetypes
import os
import hashlib

import numpy as np
import torch
from PIL import Image, ImageOps

import comfy.cli_args
import folder_paths

mimetypes.add_type("image/jxl", ".jxl")

try:
    import pillow_jxl  # noqa: F401 - registers JXL format with Pillow
    _HAS_JXL = True
except ImportError:
    _HAS_JXL = False


class SaveImageJXL:
    DESCRIPTION = "Saves images in JPEG XL (.jxl) format with optional ComfyUI workflow EXIF metadata."

    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
        self.type = "output"
        self.prefix_append = ""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": (
                    "STRING",
                    {
                        "default": "ComfyUI",
                        "tooltip": "Output filename prefix (supports ComfyUI %batch_num% and subfolder paths).",
                    },
                ),
                "lossless": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Bit-exact lossless JPEG XL compression (overrides quality to 100).",
                    },
                ),
                "quality": (
                    "INT",
                    {
                        "default": 92,
                        "min": 1,
                        "max": 100,
                        "step": 1,
                        "tooltip": "Lossy quality when lossless is disabled (1-100; 88-95 is visually near-lossless).",
                    },
                ),
                "effort": (
                    "INT",
                    {
                        "default": 7,
                        "min": 1,
                        "max": 9,
                        "step": 1,
                        "tooltip": "Encoder compression effort (1 = fastest, 9 = smallest file / slowest). 7 is a good default.",
                    },
                ),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "save_images"
    OUTPUT_NODE = True
    CATEGORY = "image"

    def save_images(
        self,
        images,
        filename_prefix="ComfyUI",
        lossless=True,
        quality=92,
        effort=7,
        prompt=None,
        extra_pnginfo=None,
    ):
        if not _HAS_JXL:
            raise RuntimeError("pillow-jxl-plugin is not installed in ComfyUI's Python env.")
        if len(images) == 0:
            return {"ui": {"images": []}}

        filename_prefix += self.prefix_append
        full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(
            filename_prefix, self.output_dir, images[0].shape[1], images[0].shape[0]
        )

        exif_bytes = None
        if not comfy.cli_args.args.disable_metadata and (prompt is not None or extra_pnginfo is not None):
            exif = Image.Exif()
            if prompt is not None:
                exif[0x010F] = f"prompt:{json.dumps(prompt)}"
            if extra_pnginfo is not None and "workflow" in extra_pnginfo:
                exif[0x010E] = f"workflow:{json.dumps(extra_pnginfo['workflow'])}"
            raw_exif = exif.tobytes()
            if raw_exif:
                exif_bytes = raw_exif

        results = []
        for batch_number, image in enumerate(images):
            arr = np.clip(255.0 * image.cpu().numpy(), 0, 255).astype(np.uint8)
            img = Image.fromarray(arr)

            save_kwargs = {
                "format": "JXL",
                "lossless": bool(lossless),
                "quality": 100 if lossless else int(quality),
                "effort": int(effort),
            }
            if exif_bytes is not None:
                save_kwargs["exif"] = exif_bytes

            filename_with_batch = filename.replace("%batch_num%", str(batch_number))
            file = f"{filename_with_batch}_{counter:05}_.jxl"
            img.save(os.path.join(full_output_folder, file), **save_kwargs)

            results.append({"filename": file, "subfolder": subfolder, "type": self.type})
            counter += 1

        return {"ui": {"images": results}}


class LoadImageJXL:
    DESCRIPTION = "Loads JPEG XL (.jxl) and standard image formats with EXIF orientation handling and alpha mask extraction."

    @classmethod
    def INPUT_TYPES(cls):
        input_dir = folder_paths.get_input_directory()
        files = []
        if os.path.isdir(input_dir):
            files = [
                f for f in os.listdir(input_dir)
                if os.path.isfile(os.path.join(input_dir, f)) and f.lower().endswith((".jxl", ".png", ".jpg", ".jpeg", ".webp"))
            ]
        return {
            "required": {
                "image": (
                    sorted(files),
                    {
                        "image_upload": True,
                        "tooltip": "Image file (.jxl, .png, .jpg, .webp) from ComfyUI's input directory.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    FUNCTION = "load_image"
    CATEGORY = "image"

    def load_image(self, image):
        image_path = folder_paths.get_annotated_filepath(image)
        if not _HAS_JXL and image_path.lower().endswith(".jxl"):
            raise RuntimeError("pillow-jxl-plugin is not installed in ComfyUI's Python env.")
        with Image.open(image_path) as raw_img:
            img = ImageOps.exif_transpose(raw_img)
            if img.mode == "P" and "transparency" in img.info:
                img = img.convert("RGBA")

            if "A" in img.getbands():
                alpha = np.array(img.getchannel("A")).astype(np.float32) / 255.0
                mask = 1.0 - torch.from_numpy(alpha)
            else:
                mask = torch.zeros((img.height, img.width), dtype=torch.float32)

            rgb = img.convert("RGB")
            arr = np.array(rgb).astype(np.float32) / 255.0
        tensor = torch.from_numpy(arr)[None, ...]
        return (tensor, mask.unsqueeze(0))

    @classmethod
    def IS_CHANGED(cls, image):
        image_path = folder_paths.get_annotated_filepath(image)
        m = hashlib.sha256()
        with open(image_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                m.update(chunk)
        return m.digest().hex()

    @classmethod
    def VALIDATE_INPUTS(cls, image):
        if not folder_paths.exists_annotated_filepath(image):
            return f"Invalid image file: {image}"
        return True


NODE_CLASS_MAPPINGS = {
    "SaveImageJXL": SaveImageJXL,
    "LoadImageJXL": LoadImageJXL,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SaveImageJXL": "Save Image (JXL)",
    "LoadImageJXL": "Load Image (JXL)",
}
