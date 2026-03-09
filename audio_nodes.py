import json
import os
from pathlib import Path
from typing import Iterable

import folder_paths
import requests
import torch

try:
    from elevenlabs.client import ElevenLabs
except ImportError:
    ElevenLabs = None


_DEFAULT_MODEL_IDS = [
    "eleven_multilingual_v2",
    "eleven_turbo_v2_5",
    "eleven_flash_v2_5",
]
_MODELS_CACHE_FILE = Path(__file__).with_name("elevenlabs_models_cache.json")


def _extract_model_ids(payload) -> list[str]:
    if isinstance(payload, dict) and isinstance(payload.get("models"), list):
        models = payload["models"]
    elif isinstance(payload, list):
        models = payload
    else:
        raise RuntimeError("Unexpected response from ElevenLabs models endpoint")

    model_ids = []
    for item in models:
        if isinstance(item, dict):
            model_id = item.get("model_id")
            if isinstance(model_id, str) and model_id.strip():
                model_ids.append(model_id.strip())

    # Keep stable order, remove duplicates.
    return list(dict.fromkeys(model_ids))


def _load_cached_model_ids() -> list[str]:
    if _MODELS_CACHE_FILE.exists():
        try:
            with _MODELS_CACHE_FILE.open("r", encoding="utf-8") as f:
                payload = json.load(f)
            ids = payload.get("model_ids", [])
            if isinstance(ids, list):
                cleaned = [
                    model_id.strip()
                    for model_id in ids
                    if isinstance(model_id, str) and model_id.strip()
                ]
                if cleaned:
                    return cleaned
        except Exception:
            pass
    return list(_DEFAULT_MODEL_IDS)


def _save_model_ids_to_cache(model_ids: list[str]) -> None:
    if not model_ids:
        return
    with _MODELS_CACHE_FILE.open("w", encoding="utf-8") as f:
        json.dump({"model_ids": model_ids}, f, ensure_ascii=False, indent=2)


def _fetch_model_ids(api_key: str) -> list[str]:
    response = requests.get(
        "https://api.elevenlabs.io/v1/models",
        headers={"xi-api-key": api_key},
        timeout=30,
    )
    response.raise_for_status()
    return _extract_model_ids(response.json())


def _collect_audio_bytes(audio_data) -> bytes:
    if isinstance(audio_data, (bytes, bytearray)):
        return bytes(audio_data)

    if isinstance(audio_data, Iterable):
        chunks = []
        for chunk in audio_data:
            if isinstance(chunk, (bytes, bytearray)):
                chunks.append(bytes(chunk))
        return b"".join(chunks)

    raise ValueError("Unsupported ElevenLabs audio response type")


def _output_format_sample_rate(output_format: str) -> int | None:
    parts = output_format.split("_")
    for part in parts[1:]:
        if part.isdigit():
            return int(part)
    return None


def _to_comfy_audio(waveform: torch.Tensor, sample_rate: int) -> dict:
    waveform = waveform.detach().to(torch.float32).cpu().contiguous()
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0).unsqueeze(0)
    elif waveform.ndim == 2:
        waveform = waveform.unsqueeze(0)
    elif waveform.ndim != 3:
        raise RuntimeError(f"Unsupported waveform tensor shape: {tuple(waveform.shape)}")
    return {"waveform": waveform, "sample_rate": int(sample_rate)}


def _decode_pcm_audio(audio_bytes: bytes, sample_rate: int) -> dict:
    if len(audio_bytes) < 2:
        raise RuntimeError("PCM audio content is empty")

    # 16-bit signed little-endian mono PCM from ElevenLabs.
    payload = audio_bytes if len(audio_bytes) % 2 == 0 else audio_bytes[:-1]
    pcm = torch.frombuffer(bytearray(payload), dtype=torch.int16).to(torch.float32)
    pcm = pcm / 32768.0
    return _to_comfy_audio(pcm, sample_rate)


def _decode_ulaw_audio(audio_bytes: bytes, sample_rate: int) -> dict:
    if len(audio_bytes) < 1:
        raise RuntimeError("uLaw audio content is empty")
    try:
        import audioop
    except ImportError as exc:
        raise RuntimeError(f"Failed to import audioop for uLaw decoding: {exc}") from exc

    pcm_bytes = audioop.ulaw2lin(audio_bytes, 2)
    return _decode_pcm_audio(pcm_bytes, sample_rate)


def _decode_audio_to_comfy(audio_bytes: bytes, output_format: str, file_path: str) -> dict:
    fmt = (output_format.split("_", 1)[0] if output_format else "").lower()
    sample_rate = _output_format_sample_rate(output_format) or 44100

    if fmt == "pcm":
        return _decode_pcm_audio(audio_bytes, sample_rate)

    if fmt == "ulaw":
        return _decode_ulaw_audio(audio_bytes, sample_rate)

    try:
        import torchaudio
    except ImportError as exc:
        raise RuntimeError(
            f"Failed to import torchaudio to decode {fmt or 'audio'} output: {exc}"
        ) from exc

    waveform, decoded_sample_rate = torchaudio.load(file_path)
    return _to_comfy_audio(waveform, decoded_sample_rate)


class DrViJElevenLabsTextToSpeech:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": (
                    "STRING",
                    {
                        "default": "",
                        "placeholder": "ELEVENLABS_API_KEY",
                        "multiline": False,
                    },
                ),
                "prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                    },
                ),
                "model_id": (
                    "STRING",
                    {
                        "default": "eleven_multilingual_v2",
                        "multiline": False,
                    },
                ),
            },
            "optional": {
                "voice_id": (
                    "STRING",
                    {
                        "default": "JBFqnCBsd6RMkjVDRZzb",
                        "multiline": False,
                    },
                ),
                "output_format": (
                    [
                        "mp3_44100_128",
                        "mp3_44100_64",
                        "mp3_22050_32",
                        "pcm_44100",
                        "pcm_22050",
                        "ulaw_8000",
                    ],
                    {"default": "mp3_44100_128"},
                ),
                "filename_prefix": (
                    "STRING",
                    {
                        "default": "audio/DrViJ_ElevenLabs",
                        "multiline": False,
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "AUDIO")
    RETURN_NAMES = ("audio_path", "status", "audio")
    FUNCTION = "generate"
    CATEGORY = "DrViJ/audio"
    OUTPUT_NODE = True
    DESCRIPTION = "Generates audio with ElevenLabs from a text prompt and returns ComfyUI AUDIO."

    def generate(
        self,
        api_key,
        prompt,
        model_id,
        voice_id="JBFqnCBsd6RMkjVDRZzb",
        output_format="mp3_44100_128",
        filename_prefix="audio/DrViJ_ElevenLabs",
    ):
        api_key = (api_key or "").strip()
        prompt = (prompt or "").strip()
        model_id = (model_id or "").strip()
        voice_id = (voice_id or "").strip()

        if not api_key:
            raise ValueError("ElevenLabs API key is required")
        if not prompt:
            raise ValueError("Prompt cannot be empty")
        if not model_id:
            raise ValueError("Model ID is required")
        if not voice_id:
            raise ValueError("Voice ID is required")
        if ElevenLabs is None:
            raise RuntimeError(
                "Package 'elevenlabs' is not installed. Install dependencies from ComfyUI-DrViJ/requirements.txt"
            )

        client = ElevenLabs(api_key=api_key)
        audio_stream = client.text_to_speech.convert(
            text=prompt,
            voice_id=voice_id,
            model_id=model_id,
            output_format=output_format,
        )
        audio_bytes = _collect_audio_bytes(audio_stream)
        if not audio_bytes:
            raise RuntimeError("ElevenLabs returned empty audio content")

        output_dir = folder_paths.get_output_directory()
        full_output_folder, filename, counter, _, _ = folder_paths.get_save_image_path(
            filename_prefix, output_dir
        )
        os.makedirs(full_output_folder, exist_ok=True)

        extension = output_format.split("_", 1)[0] if "_" in output_format else "mp3"
        file_name = f"{filename}_{counter:05}.{extension}"
        full_path = os.path.join(full_output_folder, file_name)

        with open(full_path, "wb") as f:
            f.write(audio_bytes)

        comfy_audio = _decode_audio_to_comfy(audio_bytes, output_format, full_path)
        status = f"Saved {len(audio_bytes)} bytes to {full_path}"
        return (full_path, status, comfy_audio)


class DrViJElevenLabsModelsList:
    @classmethod
    def INPUT_TYPES(cls):
        model_ids = _load_cached_model_ids()
        return {
            "required": {
                "api_key": (
                    "STRING",
                    {
                        "default": "",
                        "placeholder": "ELEVENLABS_API_KEY",
                        "multiline": False,
                    },
                ),
                "model_id": (model_ids,),
                "refresh_models": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("model_id", "status")
    FUNCTION = "select_model"
    CATEGORY = "DrViJ/audio"
    DESCRIPTION = "Model selector for ElevenLabs with dropdown list and optional refresh."

    def select_model(self, api_key, model_id, refresh_models=False):
        api_key = (api_key or "").strip()
        if not api_key:
            raise ValueError("ElevenLabs API key is required")

        available_model_ids = _load_cached_model_ids()

        if refresh_models:
            fetched_model_ids = _fetch_model_ids(api_key)
            if not fetched_model_ids:
                raise RuntimeError("ElevenLabs returned an empty model list")
            _save_model_ids_to_cache(fetched_model_ids)
            available_model_ids = fetched_model_ids

        if model_id not in available_model_ids:
            model_id = available_model_ids[0]

        status = (
            f"Selected model: {model_id}. "
            f"Available in dropdown cache: {len(available_model_ids)}"
        )
        return (model_id, status)
