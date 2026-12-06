"""Voice notes to text with Groq Whisper.

The transcript goes through the normal chat pipeline, so voice is only another way to type.
Audio is transcribed in memory and never stored.

Whisper needs help with Lagos: the vocabulary prompt names the covered areas and common
housing and Pidgin words, so "Yaba" doesn't come back as "Yabba". Whisper also invents text
on silence ("Thank you for watching"), so segments it marks as probably not speech are
dropped, and a transcript that is only a known phantom phrase counts as empty.
"""
import re

from groq import Groq
from loguru import logger

from config import GROQ_STT_API_KEY, GROQ_STT_MODEL
from observability.events import groq_transcribe
from scraping.location_normalizer import KNOWN_AREAS

MAX_AUDIO_BYTES = 1_000_000  # about 4 minutes of Opus at 32 kbps; the app stops recording at 60 seconds
MIN_AUDIO_BYTES = 1_000  # shorter than about half a second of speech
MAX_SECONDS = 60
GROQ_TIMEOUT_SECONDS = 20

# MIME type (without parameters) -> the file extension Groq uses to read the format.
AUDIO_TYPES = {
    "audio/webm": "webm",  # Chrome, Edge, Firefox, Android
    "audio/ogg": "ogg",  # Firefox, WhatsApp voice notes
    "audio/mp4": "mp4",  # iOS Safari
    "audio/x-m4a": "m4a",
    "audio/m4a": "m4a",
    "audio/aac": "m4a",
    "audio/mpeg": "mp3",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
}

# Whisper only reads the last ~224 tokens of a prompt, so areas come first (by listing count)
# and the list is capped.
_HOUSING_TERMS = ("self contain, mini flat, room and parlour, 1 bedroom, 2 bedroom flat, 3 bedroom duplex, "
                  "terrace, serviced apartment, ₦1.5 million a year, ₦800k")
_PIDGIN_TERMS = "How much be 2 bedroom for Yaba? Wetin be the rent? Abeg, e dey cheap? How far"
NO_SPEECH_THRESHOLD = 0.6

# Whole transcripts Whisper commonly produces from silence or noise (compared without end punctuation).
_PHANTOM = {
    "", "you", "thank you", "thanks", "thanks for watching", "thank you for watching", "please subscribe",
    "subscribe", "bye", "okay", "ok", "uh", "um", "hmm",
}


class VoiceUnavailable(Exception):
    """Voice input is not configured, or Groq could not transcribe right now."""


def is_enabled() -> bool:
    return bool(GROQ_STT_API_KEY)


def audio_extension(content_type: str | None) -> str | None:
    """The file extension for an allowed audio type, or None. Ignores parameters like ;codecs=opus."""
    if not content_type:
        return None
    return AUDIO_TYPES.get(content_type.split(";")[0].strip().lower())


def vocabulary_prompt(areas: list[str] | None = None, max_areas: int = 40) -> str:
    names = (KNOWN_AREAS if areas is None else areas)[:max_areas]
    return (f"Questions about renting in Lagos, in English or Nigerian Pidgin. Areas: {', '.join(names)}. "
            f"{_HOUSING_TERMS}. {_PIDGIN_TERMS}")


def clean_transcript(result: dict) -> str:
    """Join the segments that are probably speech, tidy spacing, and drop phantom-only text."""
    segments = result.get("segments")
    if segments:
        text = " ".join(
            (s.get("text") or "").strip() for s in segments
            if (s.get("no_speech_prob") or 0.0) < NO_SPEECH_THRESHOLD
        )
    else:
        text = result.get("text") or ""
    text = re.sub(r"\s+", " ", text).strip()
    if text.lower().strip(" .!?") in _PHANTOM:
        return ""
    return text


def _client() -> Groq:
    if not GROQ_STT_API_KEY:
        raise VoiceUnavailable("voice input is not configured")
    return Groq(api_key=GROQ_STT_API_KEY, timeout=GROQ_TIMEOUT_SECONDS, max_retries=1)


def transcribe(audio: bytes, extension: str) -> dict:
    """Transcribe one voice note. Returns {"text": ..., "duration_s": ...}; text is "" if nothing was said."""
    client = _client()
    try:
        response = groq_transcribe(
            client,
            "transcription",
            model=GROQ_STT_MODEL,
            file=(f"voice.{extension}", audio),
            prompt=vocabulary_prompt(),
            language="en",  # Pidgin is English-based; auto-detect sometimes picks Yoruba and translates
            response_format="verbose_json",
            temperature=0,
        )
    except Exception as exc:
        logger.warning("voice transcription failed: {}", exc)
        raise VoiceUnavailable(str(exc)) from exc
    result = response.model_dump() if hasattr(response, "model_dump") else dict(response)
    duration = result.get("duration")
    return {"text": clean_transcript(result), "duration_s": round(float(duration), 1) if duration else None}
