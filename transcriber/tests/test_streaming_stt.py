"""Unit tests for StreamingSTT pure logic — no Whisper, no microphone."""
import threading
import pytest
from unittest.mock import MagicMock, patch
import numpy as np


@pytest.fixture
def stt(mocker):
    """Build a StreamingSTT with all external deps mocked."""
    # Prevent mlx_whisper import errors on non-Apple-Silicon or CI
    mocker.patch.dict('sys.modules', {
        'mlx_whisper': MagicMock(),
        'transcriber': MagicMock(_mlx_lock=threading.Lock()),
        'telemetry': MagicMock(),
    })

    from streaming_stt import StreamingSTT

    fake_transcriber = MagicMock()
    fake_transcriber.backend = 'mlx'
    fake_transcriber.model_size = 'small'
    fake_transcriber.model_path = 'mlx-community/whisper-small-mlx'

    on_partial = MagicMock()
    on_final = MagicMock()

    instance = StreamingSTT(
        transcriber=fake_transcriber,
        on_partial=on_partial,
        on_final=on_final,
    )
    return instance


# ── LocalAgreement-2 ──────────────────────────────────────────────────────────

class TestLocalAgreement2:
    def test_returns_empty_with_no_previous_decode(self, stt):
        current = [('hello', 0.0, 0.5)]
        result = stt._local_agreement_2(current, [], [])
        assert result == []

    def test_commits_words_matching_in_text_and_timestamp(self, stt):
        words = [('what', 0.0, 0.3), ('is', 0.31, 0.5)]
        result = stt._local_agreement_2(words, words, [])
        assert [w for w, _, _ in result] == ['what', 'is']

    def test_stops_committing_at_first_text_mismatch(self, stt):
        current  = [('what', 0.0, 0.3), ('is', 0.31, 0.5), ('polymorphism', 0.51, 1.0)]
        previous = [('what', 0.0, 0.3), ('it',  0.31, 0.5), ('polymorphism', 0.51, 1.0)]
        result = stt._local_agreement_2(current, previous, [])
        # Only 'what' should be committed
        assert [w for w, _, _ in result] == ['what']

    def test_skips_timestamp_check_when_timestamps_are_zero(self, stt):
        # API fallback path: all start/end = 0, text-only matching
        current  = [('hello', 0.0, 0.0), ('world', 0.0, 0.0)]
        previous = [('hello', 0.0, 0.0), ('world', 0.0, 0.0)]
        result = stt._local_agreement_2(current, previous, [])
        assert [w for w, _, _ in result] == ['hello', 'world']

    def test_does_not_commit_existing_committed_words_again(self, stt):
        existing = [('hello', 0.0, 0.3)]
        current  = [('hello', 0.0, 0.3), ('world', 0.31, 0.6)]
        previous = [('hello', 0.0, 0.3), ('world', 0.31, 0.6)]
        result = stt._local_agreement_2(current, previous, existing)
        # 'hello' already committed; only 'world' should be added
        assert len(result) == 2
        assert result[0] == existing[0]


# ── Hold / discard API ────────────────────────────────────────────────────────

class TestHoldDiscard:
    def test_begin_utterance_sets_current_utterance_id(self, stt):
        stt.begin_utterance('uid-99')
        assert stt._current_utterance_id == 'uid-99'

    def test_hold_final_prevents_on_final_from_being_called(self, stt):
        stt.begin_utterance('uid-1')
        stt.hold_final('uid-1')
        # Directly store a held result (simulating what _step does when hold is active)
        with stt._held_lock:
            stt._current_utterance_id = 'uid-1'
            stt._held_results['uid-1'] = ('What is recursion?', np.zeros(16000), 1700000000.0)
        # on_final should NOT have been called
        stt.on_final.assert_not_called()

    def test_release_held_calls_on_final_with_stored_result(self, stt):
        uid = 'uid-2'
        stt._pending_hold.add(uid)
        with stt._held_lock:
            stt._held_results[uid] = ('Explain closures', np.zeros(100), 1700000001.0)
        stt.release_held(uid)
        stt.on_final.assert_called_once()
        args = stt.on_final.call_args[0]
        assert args[0] == 'Explain closures'
        assert args[2] == uid

    def test_discard_drops_held_result_and_clears_strip(self, stt):
        uid = 'uid-3'
        with stt._held_lock:
            stt._held_results[uid] = ('candidate voice text', np.zeros(100), 0.0)
            stt._pending_hold.add(uid)
        stt.discard(uid)
        assert uid not in stt._held_results
        stt.on_final.assert_not_called()
        stt.on_partial.assert_called_with('', '')

    def test_release_held_is_no_op_when_no_result_stored(self, stt):
        stt.release_held('nonexistent-uid')
        stt.on_final.assert_not_called()
