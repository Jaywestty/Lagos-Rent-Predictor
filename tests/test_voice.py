from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from entrypoints.rate_limit import UsageLimiter
from voice import transcription as voice

AUDIO = b"\x1aE\xdf\xa3" + b"\x00" * 4_000  # a few KB that look like a WebM file


def _client():
    from fastapi.testclient import TestClient

    from entrypoints.api import app
    return TestClient(app, raise_server_exceptions=False)


def _post(audio=AUDIO, content_type="audio/webm;codecs=opus", headers=None):
    return _client().post("/api/transcribe", files={"audio": ("voice.webm", audio, content_type)},
                          headers={"X-Client-Id": "dev-voice", **(headers or {})})


def _limiter(**kw):
    limits = {"device_minute": 4, "device_day": 40, "ip_minute": 10, "ip_day": 200, "global_day": 1000, **kw}
    return UsageLimiter(**limits)


# -- transcript cleaning ------------------------------------------------------------------------

def test_segments_marked_as_silence_are_dropped():
    result = {"text": "2 bedroom in Yaba Thank you for watching", "segments": [
        {"text": " 2 bedroom in Yaba", "no_speech_prob": 0.02},
        {"text": " Thank you for watching", "no_speech_prob": 0.91},
    ]}
    assert voice.clean_transcript(result) == "2 bedroom in Yaba"


@pytest.mark.parametrize("text", ["Thank you for watching!", " you ", "Thanks.", "", "Bye."])
def test_phantom_only_transcripts_count_as_nothing_said(text):
    assert voice.clean_transcript({"text": text}) == ""


def test_spacing_is_tidied_without_segments():
    assert voice.clean_transcript({"text": "  How much be   self contain for Lekki? "}) == \
        "How much be self contain for Lekki?"


@pytest.mark.parametrize("content_type, ext", [
    ("audio/webm;codecs=opus", "webm"), ("audio/mp4", "mp4"), ("AUDIO/OGG; codecs=opus", "ogg"), ("audio/wav", "wav"),
])
def test_allowed_audio_types(content_type, ext):
    assert voice.audio_extension(content_type) == ext


@pytest.mark.parametrize("content_type", [None, "", "text/plain", "video/mp4", "application/octet-stream"])
def test_other_types_are_refused(content_type):
    assert voice.audio_extension(content_type) is None


def test_vocabulary_prompt_names_areas_and_fits_whisper():
    prompt = voice.vocabulary_prompt(["Yaba", "Surulere", "Ogudu"])
    assert "Yaba, Surulere, Ogudu" in prompt and "self contain" in prompt and "How much be" in prompt
    # Whisper reads ~224 tokens; with every known area the prompt must stay comfortably inside that.
    assert len(voice.vocabulary_prompt()) < 850


def test_transcribe_sends_lagos_prompt_and_reads_verbose_json():
    client = MagicMock()
    client.audio.transcriptions.create.return_value = SimpleNamespace(model_dump=lambda: {
        "text": "2 bedroom for Yaba", "duration": 2.43,
        "segments": [{"text": "2 bedroom for Yaba", "no_speech_prob": 0.01}],
    })
    with patch.object(voice, "_client", return_value=client):
        out = voice.transcribe(AUDIO, "webm")
    assert out == {"text": "2 bedroom for Yaba", "duration_s": 2.4}
    kwargs = client.audio.transcriptions.create.call_args.kwargs
    assert kwargs["file"] == ("voice.webm", AUDIO)
    assert kwargs["language"] == "en" and kwargs["response_format"] == "verbose_json"
    assert "Yaba" in kwargs["prompt"]


def test_groq_failure_becomes_voice_unavailable():
    client = MagicMock()
    client.audio.transcriptions.create.side_effect = RuntimeError("rate limited")
    with patch.object(voice, "_client", return_value=client), pytest.raises(voice.VoiceUnavailable):
        voice.transcribe(AUDIO, "webm")


def test_no_key_means_voice_is_off():
    with patch.object(voice, "GROQ_STT_API_KEY", None):
        assert voice.is_enabled() is False
        with pytest.raises(voice.VoiceUnavailable):
            voice._client()


# -- the route ----------------------------------------------------------------------------------

def test_status_tells_the_app_whether_to_show_the_mic():
    with patch.object(voice, "is_enabled", return_value=False):
        assert _client().get("/api/transcribe").json() == {"enabled": False, "max_seconds": 60}


def test_route_refuses_when_voice_is_not_configured():
    with patch.object(voice, "is_enabled", return_value=False), patch.object(voice, "transcribe") as t:
        r = _post()
    assert r.status_code == 503
    t.assert_not_called()


def test_route_returns_the_transcript():
    with patch.object(voice, "is_enabled", return_value=True), \
         patch("entrypoints.api.voice_limiter", _limiter()), \
         patch.object(voice, "transcribe", return_value={"text": "2 bedroom in Yaba", "duration_s": 2.1}) as t:
        r = _post()
    assert r.status_code == 200
    assert r.json() == {"text": "2 bedroom in Yaba", "duration_s": 2.1}
    t.assert_called_once_with(AUDIO, "webm")


def test_unsupported_format_is_refused_before_groq():
    with patch.object(voice, "is_enabled", return_value=True), patch.object(voice, "transcribe") as t:
        r = _post(content_type="text/plain")
    assert r.status_code == 415
    t.assert_not_called()


def test_oversized_voice_note_is_refused_before_groq():
    with patch.object(voice, "is_enabled", return_value=True), patch.object(voice, "transcribe") as t:
        r = _post(audio=b"\x00" * (voice.MAX_AUDIO_BYTES + 50_000))
    assert r.status_code == 413
    t.assert_not_called()


def test_missing_file_is_a_bad_request():
    with patch.object(voice, "is_enabled", return_value=True):
        r = _client().post("/api/transcribe", data={"other": "x"})
    assert r.status_code == 400


def test_tiny_clip_returns_nothing_and_is_not_counted():
    lim = _limiter()
    with patch.object(voice, "is_enabled", return_value=True), patch("entrypoints.api.voice_limiter", lim), \
         patch.object(voice, "transcribe") as t:
        r = _post(audio=b"\x00" * 100)
    assert r.json() == {"text": "", "duration_s": None}
    t.assert_not_called()
    assert lim.usage()["questions_today"] == 0


def test_voice_limit_returns_429_and_suggests_typing():
    with patch.object(voice, "is_enabled", return_value=True), \
         patch("entrypoints.api.voice_limiter", _limiter(device_minute=1)), \
         patch.object(voice, "transcribe", return_value={"text": "rent in Ikeja", "duration_s": 1.0}):
        assert _post().status_code == 200
        r = _post()
    assert r.status_code == 429
    assert "type your question" in r.json()["detail"]
    assert int(r.headers["Retry-After"]) >= 1


def test_voice_notes_do_not_use_the_chat_allowance():
    chat = _limiter()
    with patch.object(voice, "is_enabled", return_value=True), \
         patch("entrypoints.api.voice_limiter", _limiter()), patch("entrypoints.api.limiter", chat), \
         patch.object(voice, "transcribe", return_value={"text": "rent in Ikeja", "duration_s": 1.0}):
        _post()
    assert chat.usage()["questions_today"] == 0


def test_groq_trouble_asks_the_user_to_type():
    with patch.object(voice, "is_enabled", return_value=True), patch("entrypoints.api.voice_limiter", _limiter()), \
         patch.object(voice, "transcribe", side_effect=voice.VoiceUnavailable("429")):
        r = _post()
    assert r.status_code == 503
    assert "type your question" in r.json()["detail"]
