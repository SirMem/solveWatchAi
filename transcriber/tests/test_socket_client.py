"""Unit tests for socket_client.SocketClient emitter methods."""
import pytest
from unittest.mock import MagicMock, patch


@pytest.fixture
def client(mocker):
    """Create a SocketClient with the socketio.Client mocked out."""
    mock_sio = MagicMock()
    mock_sio.connected = False

    # Patch socketio.Client so no real socket is created
    mocker.patch('socket_client.socketio.Client', return_value=mock_sio)

    from socket_client import SocketClient
    c = SocketClient(url='http://localhost:4000', endpoint='/data-updates')
    c.sio = mock_sio  # replace with the mock instance directly
    return c


class TestSendSttPartial:
    def test_no_op_when_not_connected(self, client):
        client.connected = False
        client.send_stt_partial('committed', 'tentative')
        client.sio.emit.assert_not_called()

    def test_emits_correct_payload_when_connected(self, client):
        client.connected = True
        client.send_stt_partial('Hello', 'world')
        client.sio.emit.assert_called_once()
        call_args = client.sio.emit.call_args
        assert call_args[0][0] == 'stt_partial'
        payload = call_args[0][1]
        assert payload['committed'] == 'Hello'
        assert payload['tentative'] == 'world'
        assert 'timestamp' in payload


class TestSendSttFinal:
    def test_skips_empty_text(self, client):
        client.connected = True
        client.send_stt_final('   ')
        client.sio.emit.assert_not_called()

    def test_skips_when_not_connected(self, client):
        client.connected = False
        client.send_stt_final('What is recursion?')
        client.sio.emit.assert_not_called()

    def test_emits_with_uid_and_silence_started_at(self, client):
        client.connected = True
        client.send_stt_final('What is recursion?', uid='abc123', silence_started_at=1700000000.0)
        client.sio.emit.assert_called_once()
        payload = client.sio.emit.call_args[0][1]
        assert payload['text'] == 'What is recursion?'
        assert payload['uid'] == 'abc123'
        assert payload['silence_started_at'] == 1700000000.0

    def test_omits_uid_when_not_provided(self, client):
        client.connected = True
        client.send_stt_final('Tell me about closures.')
        payload = client.sio.emit.call_args[0][1]
        assert 'uid' not in payload
        assert 'silence_started_at' not in payload


class TestSendSpeakerIdStatus:
    def test_ignores_invalid_status_values(self, client):
        client.connected = True
        client.send_speaker_id_status('unknown_reason')
        client.sio.emit.assert_not_called()

    def test_emits_for_load_failed(self, client):
        client.connected = True
        client.send_speaker_id_status('load_failed')
        client.sio.emit.assert_called_once()
        args = client.sio.emit.call_args[0]
        assert args[0] == 'speaker_id_unavailable'
        assert args[1]['reason'] == 'load_failed'

    def test_emits_for_not_enrolled(self, client):
        client.connected = True
        client.send_speaker_id_status('not_enrolled')
        client.sio.emit.assert_called_once()
        assert client.sio.emit.call_args[0][1]['reason'] == 'not_enrolled'

    def test_no_op_when_not_connected_even_for_valid_status(self, client):
        client.connected = False
        client.send_speaker_id_status('load_failed')
        client.sio.emit.assert_not_called()
