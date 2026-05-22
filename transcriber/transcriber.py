"""
Speech-to-text transcriber — OpenAI Whisper API backend only.
"""
import io
import logging
import numpy as np
import wave
from typing import Optional
from config import WHISPER_MODEL, LANGUAGE, SAMPLE_RATE, VAD_ENGINE, VAD_ENERGY_GATE_THRESHOLD, VAD_SPEECH_FRAME_RATIO

from vad import create_vad

logger = logging.getLogger(__name__)

API_MODEL = "whisper-1"


class Transcriber:
    """Real-time speech-to-text transcriber using the OpenAI Whisper cloud API."""

    def __init__(self,
                 model_size: str = API_MODEL,
                 language: Optional[str] = LANGUAGE):
        self.model_size = API_MODEL
        self.language = language
        self.use_api = True
        self.backend = "api"
        self.model_path = None
        self._local_model = None

        logger.info("Using OpenAI Whisper API (whisper-1)")
        try:
            import openai as _openai_check  # noqa: F401
        except ImportError:
            logger.warning("openai package not installed — API transcription will fail. Run: pip install openai")

        try:
            from openai import OpenAI
            self._openai_client = OpenAI()
        except Exception as e:
            logger.error(f"Failed to initialize OpenAI client: {e}")
            self._openai_client = None

        self.vad = create_vad(VAD_ENGINE, {
            "energy_gate_threshold": VAD_ENERGY_GATE_THRESHOLD,
            "speech_frame_ratio":    VAD_SPEECH_FRAME_RATIO,
        })

    def _validate_audio(self, audio: np.ndarray) -> bool:
        if audio is None or len(audio) == 0:
            return False
        if len(audio) < SAMPLE_RATE * 0.1:
            return False
        if not self.vad.is_speech(audio):
            logger.debug("Audio rejected by VAD (no speech detected)")
            return False
        return True

    def _audio_to_wav_bytes(self, audio: np.ndarray) -> bytes:
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(pcm.tobytes())
        buf.seek(0)
        return buf.read()

    def _transcribe_api(self, audio: np.ndarray) -> str:
        if self._openai_client is None:
            raise RuntimeError("OpenAI client not initialized")
        wav_bytes = self._audio_to_wav_bytes(audio)
        audio_file = io.BytesIO(wav_bytes)
        audio_file.name = "audio.wav"
        response = self._openai_client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            language=self.language,
        )
        return response.text.strip()

    def transcribe_audio(self, audio: np.ndarray) -> str:
        if not self._validate_audio(audio):
            return ""
        try:
            return self._transcribe_api(audio)
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            raise
