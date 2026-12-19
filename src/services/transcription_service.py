import logging
import os
import time

from groq import Groq

from src.services.llm_router import active_key_manager

logger = logging.getLogger(__name__)

PROMPT_ECHO_MARKERS = (
    "avoid hallucinations and noise",
    "candidate answer to interview question",
)
MIN_AUDIO_BYTES = 1200


# Groq's speech models, best first. Transcription only runs on Groq: NVIDIA's keys can't be used here.
TRANSCRIPTION_MODELS = tuple(
    name.strip() for name in os.getenv("TRANSCRIPTION_MODELS", "whisper-large-v3,whisper-large-v3-turbo").split(",")
    if name.strip()
)
TRANSCRIPTION_TIMEOUT_SECONDS = float(os.getenv("TRANSCRIPTION_TIMEOUT", "60"))


def _client(api_key: str) -> Groq:
    return Groq(api_key=api_key, timeout=TRANSCRIPTION_TIMEOUT_SECONDS, max_retries=0)


def _metadata_from_response(response, processing_time_ms: int, model: str, file_path: str) -> dict:
    if isinstance(response, dict):
        transcript = str(response.get("text") or "").strip()
        duration = response.get("duration")
        language = response.get("language")
        segments = response.get("segments") or []
    else:
        transcript = (getattr(response, "text", None) or str(response) or "").strip()
        duration = getattr(response, "duration", None)
        language = getattr(response, "language", None)
        segments = getattr(response, "segments", None) or []
    no_speech_probs = []
    for segment in segments:
        value = getattr(segment, "no_speech_prob", None)
        if value is None and isinstance(segment, dict):
            value = segment.get("no_speech_prob")
        if isinstance(value, (int, float)):
            no_speech_probs.append(float(value))
    confidence = None
    if no_speech_probs:
        confidence = round(max(0.0, min(1.0, 1.0 - (sum(no_speech_probs) / len(no_speech_probs)))), 3)

    return {
        "transcript": transcript,
        "confidence": confidence,
        "duration": duration,
        "processing_time_ms": processing_time_ms,
        "model": model,
        "language": language,
        "file_size_bytes": os.path.getsize(file_path) if os.path.exists(file_path) else None,
    }


def _validate_transcript(metadata: dict, raw_response: str, mime_type: str | None = None, client_duration_seconds: float | None = None) -> dict:
    transcript = str(metadata.get("transcript") or "").strip()
    normalized = transcript.lower()
    if any(marker in normalized for marker in PROMPT_ECHO_MARKERS):
        logger.error(
            "transcription_rejected reason=prompt_echo model=%s file_size_bytes=%s mime_type=%s duration_seconds=%s transcript_chars=%s",
            metadata.get("model"),
            metadata.get("file_size_bytes"),
            mime_type,
            metadata.get("duration") or client_duration_seconds,
            len(transcript),
        )
        raise RuntimeError("Transcription returned prompt text instead of speech. Please re-record with audible speech.")
    return metadata


def transcribe_audio_metadata(
    file_path: str,
    mime_type: str | None = None,
    client_duration_seconds: float | None = None,
    request_cache_key: str | None = None,
) -> dict:
    """Transcribe with Groq Whisper, trying each Groq key on rate limits and then the next speech model.

    Logs sizes, timings and lengths, never the transcript itself: it is the candidate's own words.
    """
    key_manager = active_key_manager()
    keys = list(key_manager.keys_by_provider.get("groq", []))
    if not keys:
        raise RuntimeError("Transcription needs a Groq key (GROQ_API_KEY).")
    file_size = os.path.getsize(file_path) if os.path.exists(file_path) else 0
    cache_key = request_cache_key or f"{file_size}:{int(os.path.getmtime(file_path)) if os.path.exists(file_path) else 0}"
    if file_size < MIN_AUDIO_BYTES:
        logger.warning("transcription_small_file cache_key=%s file_size_bytes=%s", cache_key, file_size)

    last_error: Exception | None = None
    for model in TRANSCRIPTION_MODELS:
        for _ in range(len(keys)):
            api_key = key_manager.get_healthy_key("groq")
            started = time.perf_counter()
            try:
                with open(file_path, "rb") as f:
                    transcription = _client(api_key).audio.transcriptions.create(
                        model=model, file=f, response_format="verbose_json", temperature=0.0,
                    )
                metadata = _metadata_from_response(transcription, int((time.perf_counter() - started) * 1000), model, file_path)
                metadata = _validate_transcript(metadata, "", mime_type, client_duration_seconds)
                logger.info(
                    "transcription_completed model=%s language=%s duration=%s confidence=%s processing_time_ms=%s "
                    "file_size_bytes=%s transcript_chars=%s cache_key=%s",
                    model, metadata["language"], metadata["duration"], metadata["confidence"],
                    metadata["processing_time_ms"], metadata["file_size_bytes"], len(metadata["transcript"]), cache_key,
                )
                return metadata
            except Exception as exc:  # noqa: BLE001 - classified below
                last_error = exc
                text = f"{type(exc).__name__} {exc}".lower()
                logger.warning("transcription_attempt_failed model=%s cache_key=%s error=%s after_ms=%s", model,
                               cache_key, type(exc).__name__, int((time.perf_counter() - started) * 1000))
                if "prompt text instead of speech" in text:
                    raise
                if "429" in text or "rate limit" in text or "ratelimit" in text:
                    key_manager.mark_unhealthy(api_key, cooldown_seconds=60.0)
                    continue
                if "401" in text or "authentication" in text or "invalid api key" in text:
                    key_manager.mark_unhealthy(api_key, cooldown_seconds=3600.0)
                    continue
                break  # the model failed: try the next one
    raise RuntimeError("Transcription failed. Please try recording again.") from last_error


def transcribe_audio(file_path: str) -> str:
    return transcribe_audio_metadata(file_path)["transcript"]
