"""
FastAPI server for real-time speech-to-text transcription.

STT modes:
  - Deepgram cloud  (DEEPGRAM_ENABLED=true, DEEPGRAM_API_KEY set)
  - OpenAI Whisper API (fallback when Deepgram not configured)
"""
import asyncio
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, HTTPException
import numpy as np

from socket_client import SocketClient
from keyboard_handler import KeyboardHandler
from always_on_listener import AlwaysOnListener

import telemetry
from config import (
    SAMPLE_RATE, API_HOST, API_PORT, LOG_LEVEL,
    KEYBOARD_ENABLED,
    DEEPGRAM_ENABLED, DEEPGRAM_API_KEY,
    get_telemetry_cfg, _app_cfg,
)

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format='%(asctime)s %(levelname)s %(name)s — %(message)s'
)
logger = logging.getLogger(__name__)

_DEEPGRAM_ENABLED = DEEPGRAM_ENABLED
_DEEPGRAM_API_KEY = DEEPGRAM_API_KEY
if _DEEPGRAM_ENABLED and _DEEPGRAM_API_KEY:
    try:
        from deepgram_listener import DeepgramListener
    except ImportError as _e:
        logger.warning("deepgram_listener import failed (%s) — falling back to AlwaysOnListener", _e)
        _DEEPGRAM_ENABLED = False


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    global transcriber, socket_client, keyboard_handler, always_on_listener

    logger.info("=" * 60)
    logger.info("[STARTUP] Initializing STT system")
    logger.info("=" * 60)

    _start_time = time.monotonic()

    try:
        socket_client = SocketClient()
        try:
            socket_client.connect()
            logger.info("[STARTUP] Socket.IO connecting to Node backend")
        except Exception as e:
            logger.warning("[STARTUP] Socket.IO connect failed (background retry active): %s", e)

        if _DEEPGRAM_ENABLED and _DEEPGRAM_API_KEY:
            always_on_listener = DeepgramListener(socket_client, _DEEPGRAM_API_KEY)
            logger.info("[STARTUP] DeepgramListener ready — nova-2 cloud STT")
            logger.info("[STARTUP] Press Cmd+Shift+X or click Listen to start")
        else:
            from transcriber import Transcriber
            transcriber = Transcriber()
            logger.info("[STARTUP] Transcriber ready — OpenAI Whisper API (whisper-1)")
            always_on_listener = AlwaysOnListener(transcriber, socket_client)
            logger.info("[STARTUP] AlwaysOnListener ready — press Cmd+Shift+X to start")

        if KEYBOARD_ENABLED:
            try:
                def toggle_always_on_keyboard():
                    if always_on_listener is None:
                        return
                    if always_on_listener._running:
                        always_on_listener.stop()
                        if socket_client and socket_client.is_connected():
                            socket_client.send_listen_state(False)
                    else:
                        always_on_listener.start()
                        if socket_client and socket_client.is_connected():
                            socket_client.send_listen_state(True)

                keyboard_handler = KeyboardHandler(
                    on_key_press=toggle_always_on_keyboard,
                    on_key_release=lambda: None,
                )
                keyboard_handler.start()
                logger.info("[STARTUP] Keyboard handler started (toggle: Cmd+Shift+X)")
            except Exception as e:
                logger.warning("[STARTUP] Keyboard handler failed: %s", e)
                keyboard_handler = None

        telemetry.GAUGE_LISTENER_ACTIVE.set(0)
        logger.info("[STARTUP] STT system ready")
        logger.info("=" * 60)

    except Exception as e:
        logger.error("[STARTUP] Failed to initialize: %s", e)
        raise

    yield

    # Shutdown
    logger.info("─" * 60)
    logger.info("[SHUTDOWN] Stopping STT system")

    if always_on_listener:
        always_on_listener.stop()
    if keyboard_handler:
        keyboard_handler.stop()
    if socket_client:
        socket_client.disconnect()

    logger.info("[SHUTDOWN] Done (uptime=%ds)", round(time.monotonic() - _start_time))
    logger.info("─" * 60)


# ---------------------------------------------------------------------------
# App & global state
# ---------------------------------------------------------------------------
app = FastAPI(title="SolveWatch STT Server", lifespan=lifespan)

transcriber        = None
socket_client      = None
keyboard_handler   = None
always_on_listener = None


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "stt_mode": "deepgram" if (_DEEPGRAM_ENABLED and _DEEPGRAM_API_KEY) else "openai_api",
        "socket_connected": socket_client.is_connected() if socket_client else False,
        "always_on_active": (always_on_listener is not None
                             and always_on_listener._running
                             and not always_on_listener._paused),
    }


@app.post("/reload-stt-config")
async def reload_stt_config():
    """Re-read .env and hot-swap the STT listener if Deepgram settings changed."""
    global always_on_listener, _DEEPGRAM_ENABLED, _DEEPGRAM_API_KEY
    import importlib
    import pathlib as _pathlib
    try:
        from dotenv import load_dotenv as _load_dotenv
        _load_dotenv(_pathlib.Path(__file__).parent.parent / '.env', override=True)
        import config as _config_module
        importlib.reload(_config_module)
        new_dg_enabled = _config_module.DEEPGRAM_ENABLED
        new_dg_key = _config_module.DEEPGRAM_API_KEY
    except Exception as e:
        logger.error("reload-stt-config: could not reload config: %s", e)
        raise HTTPException(status_code=500, detail=str(e))

    was_running = always_on_listener is not None and always_on_listener._running
    changed = (new_dg_enabled != _DEEPGRAM_ENABLED or new_dg_key != _DEEPGRAM_API_KEY)

    _DEEPGRAM_ENABLED = new_dg_enabled
    _DEEPGRAM_API_KEY = new_dg_key

    if changed and was_running:
        always_on_listener.stop()
        try:
            if _DEEPGRAM_ENABLED and _DEEPGRAM_API_KEY:
                import importlib as _il
                import deepgram_listener as _dg_mod
                _il.reload(_dg_mod)
                always_on_listener = _dg_mod.DeepgramListener(socket_client, _DEEPGRAM_API_KEY)
            else:
                from transcriber import Transcriber
                t = Transcriber()
                always_on_listener = AlwaysOnListener(t, socket_client)
            always_on_listener.start()
            logger.info("[STT] Listener recreated (deepgram=%s)", _DEEPGRAM_ENABLED)
        except Exception as e:
            logger.error("reload-stt-config: failed to recreate listener: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    return {"status": "ok", "deepgram_enabled": new_dg_enabled, "changed": changed}


@app.post("/always-on-mode")
async def set_always_on_mode(body: dict):
    global always_on_listener
    enabled = body.get("enabled", True)
    if enabled:
        if always_on_listener is None or not always_on_listener._running:
            try:
                if _DEEPGRAM_ENABLED and _DEEPGRAM_API_KEY:
                    always_on_listener = DeepgramListener(socket_client, _DEEPGRAM_API_KEY)
                else:
                    from transcriber import Transcriber
                    t = Transcriber()
                    always_on_listener = AlwaysOnListener(t, socket_client)
                telemetry.GAUGE_LISTENER_ACTIVE.set(0)
            except Exception as e:
                logger.error("Failed to initialize always-on listener: %s", e)
                raise HTTPException(status_code=500, detail=str(e))
        if not always_on_listener._running:
            try:
                always_on_listener.start()
                logger.info("[LISTEN] Always-on listener started")
            except Exception as e:
                logger.error("Failed to start always-on listener: %s", e)
                raise HTTPException(status_code=500, detail=str(e))
    else:
        if always_on_listener and always_on_listener._running:
            always_on_listener.stop()
            logger.info("[LISTEN] Always-on listener stopped")
    return {"status": "ok", "enabled": enabled, "deepgram": _DEEPGRAM_ENABLED and bool(_DEEPGRAM_API_KEY)}


@app.post("/reload-telemetry")
async def reload_telemetry():
    """No-op — telemetry removed. Kept for backwards compat with settings save."""
    return {"success": True, "enabled": False}


@app.post("/enroll-deepgram-speaker")
async def enroll_deepgram_speaker(body: dict):
    if not _DEEPGRAM_ENABLED:
        raise HTTPException(status_code=400, detail="Deepgram not enabled in config")
    if always_on_listener is None or not hasattr(always_on_listener, 'start_enrollment'):
        raise HTTPException(status_code=503, detail="DeepgramListener not initialized — start listener first")

    action = (body or {}).get("action", "")
    if action == "start":
        always_on_listener.start_enrollment()
        return {"status": "ok", "action": "start", "message": "Speak now — your voice is being registered"}
    elif action == "finish":
        always_on_listener.finish_enrollment()
        speaker_id = always_on_listener._user_speaker_id
        if speaker_id is None:
            return {"status": "warning", "user_speaker_id": None, "message": "No speech detected during enrollment"}
        return {"status": "ok", "user_speaker_id": speaker_id, "message": f"Enrolled — you are speaker {speaker_id}"}
    else:
        raise HTTPException(status_code=400, detail="action must be 'start' or 'finish'")


@app.delete("/enroll-deepgram-speaker")
async def clear_deepgram_enrollment():
    from deepgram_listener import _ENROLLMENT_PATH

    if always_on_listener is not None and hasattr(always_on_listener, 'clear_enrollment'):
        always_on_listener.clear_enrollment()
        cleared = True
    else:
        if _ENROLLMENT_PATH.exists():
            _ENROLLMENT_PATH.unlink()
            cleared = True
            logger.info("[ENROLL] Deepgram enrollment audio cleared")
        else:
            cleared = False

    return {"status": "ok", "cleared": cleared}


@app.get("/enrollment-status")
async def get_enrollment_status():
    dg_saved = False
    if _DEEPGRAM_ENABLED:
        try:
            from deepgram_listener import _ENROLLMENT_PATH
            dg_saved = _ENROLLMENT_PATH.exists()
        except Exception:
            pass

    return {
        "model_loaded": False,
        "enrolled": False,
        "threshold": None,
        "deepgram_enrollment_saved": dg_saved,
    }


@app.get("/enrollment-audio")
async def get_enrollment_audio():
    from fastapi.responses import Response as FastAPIResponse
    from pathlib import Path
    import wave, io

    _ENROLL_PATH = Path(__file__).parent.parent / 'config' / 'deepgram_enrollment.pcm'
    if not _ENROLL_PATH.exists():
        raise HTTPException(status_code=404, detail="No enrollment audio saved")

    audio = np.frombuffer(_ENROLL_PATH.read_bytes(), dtype=np.float32)
    pcm_int16 = (audio * 32767).clip(-32768, 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm_int16.tobytes())

    return FastAPIResponse(content=buf.getvalue(), media_type='audio/wav')


@app.post("/validate-deepgram-enrollment")
async def validate_deepgram_enrollment():
    from deepgram_listener import _ENROLLMENT_PATH, validate_enrollment_audio

    if not _DEEPGRAM_ENABLED or not _DEEPGRAM_API_KEY:
        raise HTTPException(status_code=400, detail="Deepgram not enabled in config")

    from config import DEEPGRAM_DIARIZE
    if not DEEPGRAM_DIARIZE:
        return {"valid": True, "message": "Diarization disabled — filter not in use"}

    if not _ENROLLMENT_PATH.exists():
        raise HTTPException(status_code=404, detail="No enrollment audio saved — enroll first")

    logger.info("[ENROLL] Validating Deepgram enrollment audio...")
    loop = asyncio.get_event_loop()
    valid = await loop.run_in_executor(
        None, lambda: validate_enrollment_audio(_DEEPGRAM_API_KEY, _ENROLLMENT_PATH)
    )

    if valid:
        logger.info("[ENROLL] Deepgram enrollment validation: PASS")
        return {"valid": True, "message": "Voice validated — filter is active."}
    else:
        logger.warning("[ENROLL] Deepgram enrollment validation: FAIL — clearing enrollment file")
        try:
            _ENROLLMENT_PATH.unlink(missing_ok=True)
        except Exception:
            pass
        if always_on_listener is not None and hasattr(always_on_listener, '_user_speaker_id'):
            always_on_listener._user_speaker_id = None
        return {
            "valid": False,
            "message": "Deepgram could not detect your voice — speak more clearly and re-enroll",
        }


@app.post("/enroll-deepgram-voice")
async def enroll_deepgram_voice(body: dict = None):
    """Record user's voice and save to config/deepgram_enrollment.pcm."""
    duration = max(5, min(int((body or {}).get('duration', 12)), 30))

    listener_was_running = (
        always_on_listener is not None
        and getattr(always_on_listener, '_running', False)
    )
    if listener_was_running:
        always_on_listener.pause()
        await asyncio.sleep(0.3)

    try:
        import sounddevice as sd
        from pathlib import Path as _Path

        _SAMPLE_RATE_INT = 16000
        _ENROLL_PATH = _Path(__file__).parent.parent / 'config' / 'deepgram_enrollment.pcm'

        logger.info("[ENROLL] Recording %ds for Deepgram voice enrollment...", duration)

        loop = asyncio.get_event_loop()
        audio = await loop.run_in_executor(
            None,
            lambda: sd.rec(
                int(duration * _SAMPLE_RATE_INT),
                samplerate=_SAMPLE_RATE_INT,
                channels=1,
                dtype='float32',
                blocking=True,
            )
        )
        audio_flat = audio.flatten()

        _ENROLL_PATH.parent.mkdir(parents=True, exist_ok=True)
        _ENROLL_PATH.write_bytes(audio_flat.astype(np.float32).tobytes())

        if always_on_listener is not None and hasattr(always_on_listener, '_user_speaker_id'):
            always_on_listener._user_speaker_id = None

        logger.info("[ENROLL] Deepgram enrollment audio saved (%d samples)", len(audio_flat))
        return {"status": "ok", "samples": int(len(audio_flat)), "duration": duration}

    except Exception as e:
        logger.error("[ENROLL] Deepgram enrollment failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if listener_was_running and always_on_listener is not None:
            always_on_listener.resume()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=API_HOST, port=API_PORT)
