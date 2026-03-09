try:
    # Optional API endpoint registration for model dropdown refresh in the UI.
    from . import api_server as _api_server
except Exception as exc:
    print(f"[ComfyUI-DrViJ] API route setup skipped: {exc}")
    _api_server = None
from .audio_nodes import DrViJElevenLabsModelsList, DrViJElevenLabsTextToSpeech
from .image_nodes import DrViJImageMaskColorLerp
from .mask_nodes import DrViJMaskOr


NODE_CLASS_MAPPINGS = {
    "DrViJMaskOr": DrViJMaskOr,
    "DrViJImageMaskColorLerp": DrViJImageMaskColorLerp,
    "DrViJElevenLabsTextToSpeech": DrViJElevenLabsTextToSpeech,
    "DrViJElevenLabsModelsList": DrViJElevenLabsModelsList,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DrViJMaskOr": "DrViJ Mask OR",
    "DrViJImageMaskColorLerp": "DrViJ Image Mask Color Lerp",
    "DrViJElevenLabsTextToSpeech": "DrViJ ElevenLabs Text To Speech",
    "DrViJElevenLabsModelsList": "DrViJ ElevenLabs Model Selector",
}

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
