"""
Always-on microphone listener for continuous speech detection.

Runs a separate audio stream (100ms chunks) with a VAD state machine.
Feeds detected utterances through StreamingSTT → OpenAI Whisper API → Node.
"""
import logging
import random
import threading
import time
import uuid
import numpy as np
import sounddevice as sd
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from config import (
    SAMPLE_RATE,
    ALWAYS_ON_SILENCE_THRESHOLD,
    ALWAYS_ON_MIN_SPEECH_DURATION,
    ALWAYS_ON_MAX_UTTERANCE_DURATION,
    VAD_MIN_WORD_COUNT,
)
from vad.metrics import VADMetrics
from streaming_stt import StreamingSTT
import telemetry

logger = logging.getLogger(__name__)

_BLOCK_DURATION = 0.1
_BLOCK_SIZE = int(SAMPLE_RATE * _BLOCK_DURATION)
_CHUNK_LOG_SAMPLE_RATE = 0.1

_QUESTION_FIRST_WORDS = {
    'what', 'how', 'why', 'when', 'where', 'who', 'which', 'whose', 'whom',
    'can', 'could', 'would', 'should', 'is', 'are', 'was', 'were',
    'do', 'does', 'did', 'will', 'have', 'has', 'had',
    'tell', 'explain', 'describe', 'implement', 'write', 'code', 'solve',
    'build', 'design', 'define', 'compare', 'differentiate', 'discuss',
    'walk', 'show', 'demonstrate', 'list', 'name', 'find', 'calculate',
    'analyze', 'optimize', 'refactor', 'debug', 'fix', 'create', 'develop',
    'think', 'suppose', 'imagine', 'assume',
}

_GREETING_PREFIXES = (
    'hello', 'hi ', 'hey ', 'good morning', 'good afternoon', 'good evening',
    'nice to meet', 'pleasure to meet', 'thanks', 'thank you',
)


class AlwaysOnListener:
    """Continuously listens to the microphone and emits detected utterances."""

    def __init__(self, transcriber, socket_client):
        self._transcriber   = transcriber
        self._socket_client = socket_client

        self._paused  = False
        self._running = False
        self._stream  = None
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="aol-transcribe")

        # VAD state
        self._state              = 'silence'
        self._speech_buffer      = []
        self._speech_samples     = 0
        self._silent_frames      = 0

        self._min_word_count            = VAD_MIN_WORD_COUNT
        self._silence_frames_threshold  = int(ALWAYS_ON_SILENCE_THRESHOLD / _BLOCK_DURATION)
        self._min_speech_samples        = int(ALWAYS_ON_MIN_SPEECH_DURATION * SAMPLE_RATE)
        self._max_speech_samples        = int(ALWAYS_ON_MAX_UTTERANCE_DURATION * SAMPLE_RATE)

        self.metrics = VADMetrics()

        self._streaming_stt = StreamingSTT(
            transcriber=self._transcriber,
            on_partial=self._on_stt_partial,
            on_final=self._on_stt_final,
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self):
        if self._running:
            return
        if self._executor._shutdown:
            self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="aol-transcribe")
        self._running = True

        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype='float32',
            blocksize=_BLOCK_SIZE,
            callback=self._audio_callback,
        )
        self._stream.start()
        self._streaming_stt.start()
        telemetry.GAUGE_LISTENER_ACTIVE.set(1)
        logger.info(
            "AlwaysOnListener started (silence_threshold=%ss, min_speech=%ss)",
            ALWAYS_ON_SILENCE_THRESHOLD,
            ALWAYS_ON_MIN_SPEECH_DURATION,
        )
        telemetry.log('listen_started', mode='openai_whisper_api')

    def stop(self):
        self._running = False
        telemetry.GAUGE_LISTENER_ACTIVE.set(0)
        self._streaming_stt.stop()
        if self._stream:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as e:
                logger.warning("Error stopping always-on stream: %s", e)
            self._stream = None
        self._executor.shutdown(wait=False)
        logger.info("AlwaysOnListener stopped")
        telemetry.log('listen_stopped', mode='openai_whisper_api')

    def pause(self):
        self._paused = True
        logger.info("AlwaysOnListener paused")

    def resume(self):
        self._paused = False
        logger.info("AlwaysOnListener resumed")

    def update_config(self, config: dict):
        self._transcriber.vad.update_config(config)
        if 'silence_threshold' in config:
            self._silence_frames_threshold = int(float(config['silence_threshold']) / _BLOCK_DURATION)
        if 'min_speech_duration' in config:
            self._min_speech_samples = int(float(config['min_speech_duration']) * SAMPLE_RATE)
        if 'max_utterance_duration' in config:
            self._max_speech_samples = int(float(config['max_utterance_duration']) * SAMPLE_RATE)
        if 'min_word_count' in config:
            self._min_word_count = int(config['min_word_count'])
        logger.info("VAD config updated: %s", config)

    # ------------------------------------------------------------------
    # Audio callback (runs in audio thread — must be fast)
    # ------------------------------------------------------------------

    def _audio_callback(self, indata, frames, time_info, status):
        if not self._running or self._paused:
            return

        chunk = indata[:, 0].copy()

        vad = self._transcriber.vad
        prob = vad.speech_probability(chunk, SAMPLE_RATE)
        is_speech = prob >= self._get_threshold()

        if is_speech:
            if self._state != 'speech':
                uid = str(uuid.uuid4())
                self._current_utterance_id = uid
                self._streaming_stt.begin_utterance(uid)

            self._state = 'speech'
            self._silent_frames = 0
            self._speech_buffer.append(chunk)
            self._speech_samples += len(chunk)

            if self._speech_samples >= self._max_speech_samples:
                self._flush_utterance()
        else:
            if self._state == 'speech':
                self._silent_frames += 1
                self._speech_buffer.append(chunk)
                self._speech_samples += len(chunk)

                if self._silent_frames >= self._silence_frames_threshold:
                    self._flush_utterance()

        self._streaming_stt.feed(chunk)
        self._streaming_stt.set_vad_silent(not is_speech)

    def _get_threshold(self) -> float:
        vad = self._transcriber.vad
        if vad.engine_name == 'silero':
            return getattr(vad, '_threshold', 0.5)
        return getattr(vad, '_speech_frame_ratio', 0.7)

    # ------------------------------------------------------------------
    # Utterance flushing
    # ------------------------------------------------------------------

    def _flush_utterance(self):
        self._reset_vad()

    def _reset_vad(self):
        self._state              = 'silence'
        self._speech_buffer      = []
        self._speech_samples     = 0
        self._silent_frames      = 0
        self._transcriber.vad.reset_state()

    _HALLUCINATIONS = {
        "you", "yeah", "hmm", "uh", "um", "hm", "oh", "ah", "okay", "ok", "bye",
        "thank you", "thanks", "thank you for watching", "thanks for watching",
        "thank you for listening", "thanks for listening",
        "please subscribe", "like and subscribe",
        "subtitles by", "subtitles made by",
        "the end", "the end.", "...",
        "so", "and", "but", "right", "yes", "no", "hey", "hi", "hello",
        "good", "good bye", "goodbye", "see you", "see you next time",
    }

    @staticmethod
    def _is_gibberish(text: str) -> bool:
        words = text.strip().split()
        if len(words) < 4:
            return False
        from collections import Counter
        counts = Counter(w.lower() for w in words)
        most_common_count = counts.most_common(1)[0][1]
        if most_common_count / len(words) >= 0.6:
            return True
        bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)]
        if bigrams:
            bigram_counts = Counter(bigrams)
            if bigram_counts.most_common(1)[0][1] >= 3:
                return True
        return False

    @staticmethod
    def _is_answerable(text: str) -> tuple:
        stripped = text.strip()
        lowered  = stripped.lower()
        if any(lowered.startswith(p) for p in _GREETING_PREFIXES):
            return False, "greeting"
        words_lower = lowered.rstrip('.!?, ').split()
        if words_lower and words_lower[-1] in ('bye', 'goodbye'):
            return False, "goodbye"
        if stripped.rstrip().endswith('?'):
            return True, None
        if words_lower and words_lower[0] in _QUESTION_FIRST_WORDS:
            return True, None
        return True, None

    # ── StreamingSTT callbacks ────────────────────────────────────────────────

    def _on_stt_partial(self, committed: str, tentative: str):
        if self._socket_client and self._socket_client.is_connected():
            self._socket_client.send_stt_partial(committed, tentative)

    def _on_stt_final(self, text: str, audio: np.ndarray,
                      utterance_id: Optional[str] = None,
                      silence_started_at: Optional[float] = None):
        words = text.strip().split()

        answerable, skip_reason = self._is_answerable(text)
        if not answerable:
            logger.debug("STT final skipped (%s): %r", skip_reason, text)
            return

        if len(words) < self._min_word_count:
            logger.debug("STT final too short (%d words), skipping: %r", len(words), text)
            return
        if text.strip().lower().rstrip('.!?,') in self._HALLUCINATIONS:
            logger.debug("STT final matched hallucination list, skipping: %r", text)
            return
        if self._is_gibberish(text):
            logger.debug("STT final is gibberish, skipping: %r", text)
            return

        logger.info("─" * 50)
        logger.info("[INTERVIEWER] %s", text)
        logger.info("─" * 50)
        telemetry.log('stt_final_emitted', text=text[:80], word_count=len(words))

        if self._socket_client and self._socket_client.is_connected():
            self._socket_client.send_stt_final(text, uid=utterance_id,
                                               silence_started_at=silence_started_at)
