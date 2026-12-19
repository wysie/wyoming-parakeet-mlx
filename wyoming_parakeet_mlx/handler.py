"""Event handler for clients of the Wyoming Parakeet MLX server.

Audio is fed to Parakeet's streaming API while it is still arriving, so that
most of the work is done by the time the client sends AudioStop.  If streaming
fails for any reason, the handler falls back to the original behaviour:
write the whole utterance to a WAV file and transcribe it in one go.
"""
import argparse
import logging
import tempfile
import time
import wave
from typing import Any, Optional

import numpy as np
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioChunkConverter, AudioStop
from wyoming.event import Event
from wyoming.info import Describe, Info
from wyoming.server import AsyncEventHandler

_LOGGER = logging.getLogger(__name__)

SAMPLE_RATE = 16000
SAMPLE_WIDTH = 2  # 16-bit PCM

# Streaming defaults (overridable from the command line, see __main__.py)
DEFAULT_STREAM_CONTEXT = 256  # frames of left and right context
DEFAULT_STREAM_STEP_MS = 250  # how much audio to batch per add_audio() call


def _to_mlx_array(samples: np.ndarray) -> Any:
    """Convert float32 samples to an MLX array (imported lazily)."""
    import mlx.core as mx

    return mx.array(samples)


def pcm16_to_float32(pcm: bytes) -> np.ndarray:
    """Convert little-endian 16-bit PCM bytes to float32 samples in [-1, 1)."""
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def warm_up_model(model, cli_args: argparse.Namespace) -> None:
    """Run one throwaway transcription so the first real request is not slow.

    Failures are logged and otherwise ignored.
    """
    start = time.monotonic()
    silence = np.zeros(SAMPLE_RATE, dtype=np.float32)  # 1 second
    try:
        if getattr(cli_args, "streaming", True):
            ctx = getattr(cli_args, "stream_context", DEFAULT_STREAM_CONTEXT)
            with model.transcribe_stream(context_size=(ctx, ctx)) as stream:
                stream.add_audio(_to_mlx_array(silence))
                _ = stream.result
        else:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
                _write_wav(tmp, (silence * 32767).astype(np.int16).tobytes())
                tmp.flush()
                model.transcribe(tmp.name)
        _LOGGER.info("Warm-up finished in %.2f seconds", time.monotonic() - start)
    except Exception:
        _LOGGER.warning("Warm-up failed (continuing anyway)", exc_info=True)


def _write_wav(fileobj, pcm: bytes) -> None:
    with wave.open(fileobj, "wb") as wavfile:
        wavfile.setnchannels(1)
        wavfile.setsampwidth(SAMPLE_WIDTH)
        wavfile.setframerate(SAMPLE_RATE)
        wavfile.writeframes(pcm)


class ParakeetEventHandler(AsyncEventHandler):
    """Event handler for Wyoming protocol clients.

    Receives audio chunks and feeds them to Parakeet MLX as they arrive.
    When audio stops, the remaining audio is flushed and the final text sent.
    """

    def __init__(
        self,
        wyoming_info: Info,
        cli_args: argparse.Namespace,
        model,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        self.cli_args = cli_args
        self.wyoming_info_event = wyoming_info.event()
        self._model = model
        self.audio = bytes()  # whole utterance, kept for the fallback path
        self.audio_converter = AudioChunkConverter(
            rate=SAMPLE_RATE,
            width=SAMPLE_WIDTH,
            channels=1,
        )

        # Streaming state
        self._streaming = bool(getattr(cli_args, "streaming", True))
        ctx = int(getattr(cli_args, "stream_context", DEFAULT_STREAM_CONTEXT))
        self._stream_context = (ctx, ctx)
        step_ms = int(getattr(cli_args, "stream_step_ms", DEFAULT_STREAM_STEP_MS))
        self._step_samples = max(1, SAMPLE_RATE * step_ms // 1000)
        self._stream_cm: Optional[Any] = None
        self._stream: Optional[Any] = None
        self._stream_failed = False
        self._pending = bytes()  # PCM not yet passed to the model
        self._stream_compute = 0.0  # seconds spent inside add_audio()

    # ------------------------------------------------------------------ events

    async def handle_event(self, event: Event) -> bool:
        """Handle incoming Wyoming protocol events."""

        if AudioChunk.is_type(event.type):
            if not self.audio:
                _LOGGER.debug("Receiving audio")

            chunk = AudioChunk.from_event(event)
            chunk = self.audio_converter.convert(chunk)
            self.audio += chunk.audio

            if self._streaming and not self._stream_failed:
                self._pending += chunk.audio
                if len(self._pending) >= self._step_samples * SAMPLE_WIDTH:
                    self._feed_stream()

            return True

        if AudioStop.is_type(event.type):
            audio_seconds = len(self.audio) / (SAMPLE_RATE * SAMPLE_WIDTH)
            _LOGGER.debug(
                "Audio stopped. Received %d bytes (%.1f seconds)",
                len(self.audio),
                audio_seconds,
            )

            text = ""
            stop_time = time.monotonic()
            try:
                text = self._finish_transcription()
            except Exception:
                _LOGGER.exception("Error during transcription")
            finally:
                self._close_stream()
                # Always reset buffers
                self.audio = bytes()
                self._pending = bytes()

            _LOGGER.debug(
                "Final result %.3f seconds after AudioStop "
                "(%.3f seconds spent in streaming add_audio during the utterance)",
                time.monotonic() - stop_time,
                self._stream_compute,
            )
            _LOGGER.info("Transcription: %s", text)

            await self.write_event(Transcript(text=text).event())
            _LOGGER.debug("Completed request")

            return False

        if Transcribe.is_type(event.type):
            _LOGGER.debug("Transcribe event received")
            return True

        if Describe.is_type(event.type):
            await self.write_event(self.wyoming_info_event)
            _LOGGER.debug("Sent info")
            return True

        return True

    async def disconnect(self) -> None:
        """Client went away: make sure a half-finished stream is released."""
        self._close_stream()

    # --------------------------------------------------------------- streaming

    def _open_stream(self) -> None:
        self._stream_cm = self._model.transcribe_stream(
            context_size=self._stream_context
        )
        self._stream = self._stream_cm.__enter__()
        _LOGGER.debug("Opened streaming session (context=%s)", self._stream_context)

    def _close_stream(self) -> None:
        cm, self._stream_cm, self._stream = self._stream_cm, None, None
        if cm is not None:
            try:
                cm.__exit__(None, None, None)
            except Exception:
                _LOGGER.debug("Error closing stream", exc_info=True)

    def _feed_stream(self) -> None:
        """Send pending PCM to the streaming model.

        Runs synchronously on the event loop thread on purpose: MLX streams
        are per-thread, so running model calls in another thread can fail.
        """
        pcm, self._pending = self._pending, bytes()
        if not pcm:
            return
        try:
            if self._stream is None:
                self._open_stream()
            start = time.monotonic()
            self._stream.add_audio(_to_mlx_array(pcm16_to_float32(pcm)))
            self._stream_compute += time.monotonic() - start
        except Exception:
            _LOGGER.warning(
                "Streaming failed, falling back to whole-utterance transcription",
                exc_info=True,
            )
            self._stream_failed = True
            self._close_stream()

    # ----------------------------------------------------------- final result

    def _finish_transcription(self) -> str:
        if not self.audio:
            return ""

        if self._streaming and not self._stream_failed:
            self._feed_stream()  # flush the tail
            if self._stream is not None and not self._stream_failed:
                start = time.monotonic()
                text = self._stream.result.text.strip()
                _LOGGER.debug(
                    "Streaming result read in %.3f seconds", time.monotonic() - start
                )
                return text

        return self._transcribe_whole_file()

    def _transcribe_whole_file(self) -> str:
        """Original behaviour: write a temporary WAV file and transcribe it."""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmpfile:
            _write_wav(tmpfile, self.audio)
            tmpfile.flush()

            start_time = time.monotonic()
            result = self._model.transcribe(tmpfile.name)
            end_time = time.monotonic()

            _LOGGER.debug(
                "Whole-file transcription took %.3f seconds", end_time - start_time
            )

            return result.text.strip()
