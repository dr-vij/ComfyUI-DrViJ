import traceback

import server
from aiohttp import web

from .audio_nodes import _fetch_model_ids, _save_model_ids_to_cache


@server.PromptServer.instance.routes.post("/drvij/elevenlabs/models")
async def drvij_elevenlabs_models(request):
    try:
        payload = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON payload"}, status=400)

    api_key = (payload.get("api_key") or "").strip()
    if not api_key:
        return web.json_response({"error": "api_key is required"}, status=400)

    try:
        model_ids = _fetch_model_ids(api_key)
        if not model_ids:
            return web.json_response(
                {"error": "ElevenLabs returned an empty model list"},
                status=502,
            )
        _save_model_ids_to_cache(model_ids)
        return web.json_response({"model_ids": model_ids})
    except Exception as exc:
        traceback.print_exc()
        return web.json_response(
            {"error": f"Failed to load ElevenLabs models: {exc}"},
            status=502,
        )
