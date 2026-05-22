"""
Simple structured terminal logger — replaces the OpenTelemetry/Grafana module.

All events are written to stdout in a human-readable format with visual dividers.
"""
import logging
import time

logger = logging.getLogger("solvewatch")

# ── No-op stubs for all OTel gauges/metrics that callers reference ────────────

class _NoopGauge:
    def set(self, value, attrs=None): pass

class _NoopCounter:
    def add(self, value, attrs=None): pass

GAUGE_LISTENER_ACTIVE         = _NoopGauge()
GAUGE_WHISPER_MODEL_LOADED    = _NoopGauge()
GAUGE_SPEAKER_ID_MODEL_STATUS = _NoopGauge()
GAUGE_DEEPGRAM_CONNECTED      = _NoopGauge()

COUNTER_DEEPGRAM_EVENTS        = _NoopCounter()
COUNTER_DEEPGRAM_AUDIO_SECONDS = _NoopCounter()


def init_telemetry(cfg): pass
def shutdown_telemetry(): pass
def start_system_metrics_sampler(interval_seconds=10): pass
def stop_system_metrics_sampler(): pass
def is_enabled(): return False
def get_host_labels(): return {}


def log(event: str, level: str = "INFO", **fields):
    """Print a structured event line to the terminal."""
    ts = time.strftime("%H:%M:%S")
    field_str = "  ".join(f"{k}={v}" for k, v in fields.items() if v is not None and v != "")
    line = f"[{ts}] [{event.upper()}]"
    if field_str:
        line += f"  {field_str}"
    logging.getLogger("solvewatch.events").info(line)
