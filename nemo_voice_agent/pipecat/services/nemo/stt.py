# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import base64
import contextlib
import io
import os
import wave
from datetime import datetime
from typing import AsyncGenerator, List, Optional

from loguru import logger
from omegaconf import DictConfig, OmegaConf
from openai import AsyncOpenAI
from pipecat.frames.frames import (
    AudioRawFrame,
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InterimTranscriptionFrame,
    StartFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.nvidia.stt import NvidiaSTTService
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import SegmentedSTTService, STTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601
from pydantic import BaseModel

from nemo_voice_agent.pipecat.frames.frames import ResetStreamingDecoderFrame, STTSegmentDoneFrame
from nemo_voice_agent.pipecat.services.nemo.audio_logger import AudioLogger
from nemo_voice_agent.pipecat.services.nemo.streaming_asr import NemoStreamingASRService


ASR_EOU_MODELS = ["nvidia/parakeet_realtime_eou_120m-v1"]

try:
    # disable nemo logging
    from nemo.utils import logging

    level = logging.getEffectiveLevel()
    logging.setLevel(logging.CRITICAL)


except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error("In order to use NVIDIA NeMo STT, install the pinned NeMo build with `bash install.sh` or `uv sync`.")
    raise Exception(f"Missing module: {e}")


class NeMoSTTInputParams(BaseModel):
    """Input parameters for NeMo STT service."""

    language: Optional[Language] = Language.EN_US
    att_context_size: Optional[List] = [70, 1]
    frame_len_in_secs: Optional[float] = 0.08  # 80ms for FastConformer model
    config_path: Optional[str] = None  # path to the Niva ASR config file
    raw_audio_frame_len_in_secs: Optional[float] = 0.016  # 16ms for websocket transport
    buffer_size: int = 5  # number of raw audio frames to buffer, 1 frame is 16ms


class NemoSTTService(STTService):
    """NeMo Speech-to-Text service for Pipecat integration."""

    def __init__(
        self,
        *,
        model: Optional[str] = "nvidia/parakeet_realtime_eou_120m-v1",
        device: Optional[str] = "cuda",
        sample_rate: Optional[int] = 16000,
        params: Optional[NeMoSTTInputParams] = None,
        has_turn_taking: Optional[bool] = None,  # if None, it will be set by the model name
        backend: Optional[str] = "legacy",
        decoder_type: Optional[str] = "rnnt",
        audio_logger: Optional[AudioLogger] = None,
        ignore_eou_eob: Optional[bool] = False,
        ttfs_p99_latency: Optional[float] = None,
        capture_speaker_timing: bool = False,
        defer_vad_reset: bool = False,
        **kwargs,
    ):
        """Initialize the NeMo STT service.

        Args:
            ttfs_p99_latency: P99 seconds from end of speech to final transcript,
                broadcast to downstream turn-stop strategies. Leave as None to
                take pipecat's conservative fallback; set a value measured for
                your deployment (model, device, VAD ``stop_secs``) to tighten
                end-of-turn timing. We ship no default because the figure is
                hardware-dependent and guessing it low would cut users off.
                See https://github.com/pipecat-ai/stt-benchmark
            (other args documented on the attributes they set)
        """
        # Resolve params before super().__init__ so the settings object can be
        # fully populated. Pipecat >=1.0 validates at start() that every
        # STTSettings field was initialized here and logs an error per field
        # left as NOT_GIVEN.
        params = params or NeMoSTTInputParams()
        super().__init__(
            settings=STTSettings(model=model, language=params.language),
            ttfs_p99_latency=ttfs_p99_latency,
            **kwargs,
        )
        self._queue = asyncio.Queue()
        self._sample_rate = sample_rate
        self._params = params
        self._model_name = model
        self._ignore_eou_eob = ignore_eou_eob
        self._defer_vad_reset = defer_vad_reset
        self._vad_segment_id = None
        self._input_sample_rate = None
        if has_turn_taking is None:
            has_turn_taking = True if model in ASR_EOU_MODELS else False
            logger.info(f"Setting has_turn_taking to `{has_turn_taking}` based on model name: `{model}`")
        self._has_turn_taking = has_turn_taking and not self._ignore_eou_eob
        self._backend = backend
        self._decoder_type = decoder_type
        self._audio_logger = audio_logger
        self._is_vad_active = False
        logger.info(f"NeMoSTTInputParams: {self._params}")

        self._device = device

        self._load_model()

        self._received_samples = 0
        self._bytes_per_buffer = int(params.buffer_size * params.raw_audio_frame_len_in_secs * sample_rate * 2)
        # In this configuration one decode step covers one 80 ms encoder frame with one frame of look-ahead.
        self._speaker_timing_enabled = (
            capture_speaker_timing
            and sample_rate == 16000
            and self._bytes_per_buffer == 2 * round(sample_rate * 0.08)
            and params.att_context_size == [70, 1]
            and decoder_type == "rnnt"
        )
        self._audio_buffer = bytearray()
        self.user_is_speaking = False
        self._has_logged_audio_chunk = False
        self._audio_timestamps = []
        self._has_generated_metrics = False
        logger.info(f"Initialized NeMo STT service with model `{model}` and params `{self._params}`")

    def _load_model(self):
        if self._backend == "legacy":
            self._model = NemoStreamingASRService(
                self._model_name,
                self._params.att_context_size,
                device=self._device,
                decoder_type=self._decoder_type,
                frame_len_in_secs=self._params.frame_len_in_secs,
                ignore_eou_eob=self._ignore_eou_eob,
            )
        else:
            raise ValueError(f"Invalid ASR backend: {self._backend}")

    def can_generate_metrics(self) -> bool:
        """
        Only report initial metrics, no need to spam metrics every 80ms
        """
        return True and not self._has_generated_metrics

    def _reset_stt_state(self):
        """Reset the state of the STT service."""
        if isinstance(self._model, NemoStreamingASRService):
            logger.debug("Resetting state of the model")
            self._model.reset_state()
        self._received_samples = 0
        self._audio_buffer = []
        self._audio_timestamps = []
        self.user_is_speaking = False
        self._has_logged_audio_chunk = False
        self._is_vad_active = False

    async def start(self, frame: StartFrame):
        """Handle service start.

        Args:
            frame: StartFrame containing initial configuration
        """
        await super().start(frame)

        # Initialize the model if not already done
        if not hasattr(self, "_model"):
            self._load_model()

        # Reset the state of the STT service
        self._reset_stt_state()

    async def stop(self, frame: EndFrame):
        """Handle service stop.

        Args:
            frame: EndFrame that triggered this method
        """
        await super().stop(frame)
        # Clear any internal state if needed
        await self._queue.put(None)  # Signal to stop processing
        # Reset the state of the STT service
        self._reset_stt_state()

    async def cancel(self, frame: CancelFrame):
        """Handle service cancellation.

        Args:
            frame: CancelFrame that triggered this method
        """
        await super().cancel(frame)
        # Clear any internal state
        await self._queue.put(None)  # Signal to stop processing
        self._queue = asyncio.Queue()  # Reset the queue
        # Reset the state of the STT service
        self._reset_stt_state()

    def reset(self):
        """Reset the state of the STT service."""
        self._reset_stt_state()
        logger.debug("STT service reset complete")

    async def process_audio_frame(self, frame: AudioRawFrame, direction: FrameDirection):
        """Process an audio frame for speech recognition.

        If the service is muted, this method does nothing. Otherwise, it
        processes the audio frame and runs speech-to-text on it, yielding
        transcription results. If the frame has a user_id, it is stored
        for later use in transcription.

        Args:
            frame: The audio frame to process.
            direction: The direction of frame processing.
        """
        if self._muted:
            return

        # UserAudioRawFrame contains a user_id (e.g. Daily, Livekit)
        if hasattr(frame, "user_id"):
            self._user_id = frame.user_id
        # AudioRawFrame does not have a user_id (e.g. SmallWebRTCTransport, websockets)
        else:
            self._user_id = ""

        if not frame.audio:
            # Ignoring in case we don't have audio to transcribe.
            logger.warning(f"Empty audio frame received for STT service: {self.name} {frame.num_frames}")
            return

        await self.process_generator(self.run_stt(frame.audio, frame))

    async def run_stt(self, audio: bytes, audio_frame: Optional[AudioRawFrame] = None) -> AsyncGenerator[Frame, None]:
        """Process audio data and generate transcription frames.

        Args:
            audio: Raw audio bytes to transcribe

        Yields:
            Frame: Transcription frames containing the results
        """
        timestamp_now = datetime.now()
        await self.start_ttfb_metrics()
        await self.start_processing_metrics()
        if self._audio_logger is not None and self._audio_logger.first_audio_timestamp is None:
            self._audio_logger.first_audio_timestamp = timestamp_now

        try:
            is_final = False
            user_has_finished = False
            transcription = None
            timed = self._speaker_timing_enabled and (
                self._model_name.rsplit("/", 1)[-1].removesuffix(".nemo") == "nemotron-speech-streaming-en-0.6b"
            )
            if timed:
                if audio_frame is not None and audio_frame.sample_rate == 16000 and audio_frame.num_channels == 1:
                    audio_frame.metadata["nemo_audio_start_sample"] = self._received_samples
                self._received_samples += len(audio) // 2
            self._audio_buffer.extend(audio)
            if audio_frame and hasattr(audio_frame, "timestamp"):
                self._audio_timestamps.append(audio_frame.timestamp)
            else:
                self._audio_timestamps.append(asyncio.get_event_loop().time())

            if not self._has_logged_audio_chunk:
                # convert bytes to seconds
                import numpy as np

                audio_array = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
                audio_seconds = len(audio_array) / self._sample_rate
                logger.debug(f"Received audio chunk length: {len(audio)} bytes, seconds: {audio_seconds}")
                self._has_logged_audio_chunk = True

            if len(self._audio_buffer) >= self._bytes_per_buffer:
                audio_chunk_bytes = bytes(self._audio_buffer[: self._bytes_per_buffer])
                self._audio_buffer = self._audio_buffer[self._bytes_per_buffer :]

                last_audio_timestamp = self._audio_timestamps[: self._params.buffer_size][-1]
                self._audio_timestamps = self._audio_timestamps[self._params.buffer_size :]

                # Append to continuous user audio buffer for stereo conversation recording
                if self._audio_logger is not None:
                    self._audio_logger.append_continuous_user_audio(audio_chunk_bytes)

                # Run ASR inference in thread pool to avoid blocking event loop
                start_time = asyncio.get_event_loop().time()
                # asr_result = await asyncio.to_thread(self._model.transcribe, audio_chunk_bytes)
                asr_result = self._model.transcribe(audio_chunk_bytes)
                end_time = asyncio.get_event_loop().time()
                transcription = asr_result.text
                is_final = asr_result.is_final
                delay = asyncio.get_event_loop().time() - last_audio_timestamp

                if transcription:
                    logger.debug(
                        f"ASR inference time: {end_time - start_time} seconds, "
                        f"delay: {delay}, transcription: `{transcription}`"
                    )

                if self._audio_logger is not None:
                    if self._is_vad_active:
                        is_first_frame = False
                        self._audio_logger.turn_audio_buffer.append(audio_chunk_bytes)
                        # Accumulate transcriptions for turn-based logging
                        if transcription:
                            self._audio_logger.turn_transcription_buffer.append(transcription)
                            self._audio_logger.stage_turn_audio_and_transcription(
                                timestamp_now=timestamp_now,
                                is_first_frame=is_first_frame,
                                additional_metadata={
                                    "model": self._model_name,
                                    "backend": self._backend,
                                },
                            )
                eou_latency = asr_result.eou_latency
                eob_latency = asr_result.eob_latency
                eou_prob = asr_result.eou_prob
                eob_prob = asr_result.eob_prob
                if eou_latency is not None:
                    logger.debug(
                        f"EOU latency: {eou_latency: .4f} seconds. EOU probability: {eou_prob: .2f}."
                        f"Processing time: {asr_result.processing_time: .4f} seconds."
                    )
                    user_has_finished = True
                if eob_latency is not None:
                    logger.debug(
                        f"EOB latency: {eob_latency: .4f} seconds. EOB probability: {eob_prob: .2f}."
                        f"Processing time: {asr_result.processing_time: .4f} seconds."
                    )
                    user_has_finished = True
                await self.stop_ttfb_metrics()
                await self.stop_processing_metrics()
                self._has_generated_metrics = True  # prevent future metrics generation

            if transcription:
                logger.debug(f"Transcription (is_final={is_final}): `{transcription}`")
                self.user_is_speaking = True if not user_has_finished else False

                # Get the language from params or default to EN_US
                language = self._params.language if self._params else Language.EN_US

                # Create and yield the transcription frame
                if self._has_turn_taking:
                    # if turn taking is enabled, we push interim transcription frames
                    # and let the turn taking service handle the final transcription
                    frame_type = InterimTranscriptionFrame
                else:
                    # otherwise, we use the is_final flag to determine the frame type
                    frame_type = TranscriptionFrame if is_final else InterimTranscriptionFrame

                # ``finalized`` is pipecat's "STT has nothing more to send for this
                # utterance" signal -- a stronger claim than the frame class, which only
                # says the text will not be revised. ``SpeechTimeoutUserTurnStopStrategy``
                # uses it to cancel its stt_timeout safety net, and ``STTService.push_frame``
                # uses it to report TTFB immediately instead of on a timeout.
                #
                # Only ``TranscriptionFrame`` carries the field -- ``InterimTranscriptionFrame``
                # has no such attribute, so passing it there is a TypeError.
                #
                # Safe to derive from ``is_final`` because this service emits exactly one
                # ``is_final=True`` per utterance: ``NemoStreamingASRService`` sets it only
                # when an EOU/EOB token appears in the decoded text, then resets stream state
                # (streaming_asr.py). Under ``ignore_eou_eob`` those tokens are stripped
                # before that check, so ``is_final`` stays False and this branch never runs.
                extra = {"finalized": is_final} if frame_type is TranscriptionFrame else {}

                # Yield the frame instead of pushing it to avoid blocking
                frame = frame_type(
                    transcription,
                    self._user_id,
                    time_now_iso8601(),
                    language,
                    result={"text": transcription},
                    **extra,
                )
                if timed:
                    # Midpoint of the encoder frame after removing the single right-context frame.
                    chunk_end = self._received_samples - len(self._audio_buffer) // 2
                    chunk_samples = self._bytes_per_buffer // 2
                    frame.metadata["nemo_emission_sample"] = chunk_end - chunk_samples - chunk_samples // 2
                yield frame

        except Exception as e:
            logger.error(f"Error in NeMo STT processing: {e}")
            yield ErrorFrame(
                str(e),
                time_now_iso8601(),
            )

    async def set_language(self, language: Language):
        """Update the service's recognition language.

        Args:
            language: New language for recognition
        """
        if self._params:
            self._params.language = language
        else:
            self._params = NeMoSTTInputParams(language=language)

        logger.info(f"Switching STT language to: {language}")

    async def set_model(self, model: str):
        """Update the service's model.

        Args:
            model: New model name/path to use
        """
        await super().set_model(model)
        self._model_name = model
        self._load_model()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming frames and handle VAD events."""
        if isinstance(frame, VADUserStoppedSpeakingFrame) and isinstance(self._model, NemoStreamingASRService):
            if self.user_is_speaking and not self._defer_vad_reset:
                logger.debug(
                    "[EOU missing] STT failed to detect end of utterance before VAD detected user stopped speaking"
                )
            if not self._defer_vad_reset:
                self._model.reset_state()
            self._is_vad_active = False
        elif isinstance(frame, ResetStreamingDecoderFrame):
            if self._defer_vad_reset and self._vad_segment_id == frame.segment_id:
                self._model.reset_state()
            return
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            self._vad_segment_id = frame.id
            self._is_vad_active = True

        await super().process_frame(frame, direction)


class NemoSpeechLMSTTService(SegmentedSTTService):
    """NeMo Offline Speech-to-Text service for Pipecat integration."""

    #: Floor for the duration-derived budget, so a sub-second "yes" is never clipped.
    #: Does not raise an explicitly configured ``max_tokens`` below this value — the
    #: effective budget is always ``min(configured, max(MIN_TOKEN_BUDGET, derived))``.
    MIN_TOKEN_BUDGET = 16

    DEFAULT_USER_PROMPT = """Produce a verbatim transcript of the audio. Preserve named entities, abbreviations, 
numbers, dates, measurements, acronyms, and technical terms as clearly as possible. Keep the same language as 
spoken and do not translate. Omit accidental repetitions."""

    def __init__(
        self,
        *,
        model: str,
        language: Optional[str] = "en-US",
        api_key: Optional[str] = None,
        api_key_env_var: Optional[str] = None,
        base_url: str = "http://localhost:8000/v1",
        sample_rate: int = 16000,
        generation_kwargs: Optional[dict] = None,
        max_tokens_per_sec: Optional[float] = None,
        system_prompt: Optional[str] = "You are a helpful assistant. /no_think",
        user_prompt: Optional[str] = None,
        ttfs_p99_latency: Optional[float] = None,
        **kwargs,
    ):
        """
        Args:
            model: The model to use for speech-to-text.
            language: The language to use for the service.
            api_key: The API key to use for the service.
            api_key_env_var: The environment variable to use for the API key.
            base_url: The base URL to use for the service.
            sample_rate: The sample rate to use for the service.
            generation_kwargs: The generation kwargs to use for the service. For example, {max_tokens: 256, temperature: 0.0, top_p: 1.0, chat_template_kwargs: {"enable_thinking": false}}.
            max_tokens_per_sec: Duration-proportional ceiling on the decode budget. When set,
                each request sends ``min(generation_kwargs["max_tokens"], duration * rate)``
                instead of the flat configured value, floored at
                :attr:`MIN_TOKEN_BUDGET` so short utterances keep a usable budget.
                ``None`` (default) keeps the flat value and changes nothing.

                Note the qualifier: this is a ceiling *relative to a configured*
                ``max_tokens``. When ``generation_kwargs`` omits ``max_tokens``, the
                derived bound is sent on its own, which replaces — and may exceed — the
                server's own default budget.

                This guards the repetition-hallucination failure mode: a SpeechLM can
                decode thousands of tokens of fabricated prose from a few seconds of
                audio, and a flat ``max_tokens`` cannot tell that apart from a genuinely
                long utterance. A duration-proportional bound can. Observed in practice:
                two 40-word utterances that decoded into 9,370 and 9,252 words.

                Sizing: English runs roughly 2.5 words/s, and tokens outnumber words by
                about 1.3x, so real speech needs ~3-4 tokens/s. A value of 20-25 leaves a
                5-8x margin over natural speech while cutting a 10s hallucination from
                thousands of tokens to a few hundred.
            system_prompt: The system prompt to use for the service. Either the prompt text
                itself or a path to a file containing it, following the same path-or-literal
                rule as ``llm.system_prompt``.
            user_prompt: The user prompt to use for the service. Path-or-literal, as above.
            ttfs_p99_latency: ttfs_p99_latency: P99 seconds from end of speech to final transcript,
                broadcast to downstream turn-stop strategies. Leave as None to
                take pipecat's conservative fallback; set a value measured for
                your deployment (model, device, VAD ``stop_secs``) to tighten
                end-of-turn timing. We ship no default because the figure is
                hardware-dependent and guessing it low would cut users off.
                See https://github.com/pipecat-ai/stt-benchmark
            (other args documented on the attributes they set)
        """
        super().__init__(
            settings=STTSettings(
                model=model,
                language=language,
            ),
            sample_rate=sample_rate,
            language=language,
            ttfs_p99_latency=ttfs_p99_latency,
            **kwargs,
        )
        self._api_key = api_key
        self._base_url = base_url
        if api_key_env_var is not None and api_key is None:
            self._api_key = os.getenv(api_key_env_var)
        # The model reasons by default and answers the prompt as a chatbot instead of
        # transcribing. The "/no_think" in the system prompt does not suppress that; only
        # this chat template flag does. Callers passing their own chat_template_kwargs
        # replace it wholesale and take responsibility for the flag themselves.
        self._generation_kwargs = {
            "chat_template_kwargs": {"enable_thinking": False},
            **(generation_kwargs or {}),
        }
        self._max_tokens_per_sec = max_tokens_per_sec
        # Resolve here rather than in the config factory so programmatic callers get the
        # same path-or-literal behaviour, and so ``reset_user_prompt`` restores the resolved
        # text rather than the path.
        #
        # Imported inside the constructor, not at module scope: ``nemo_voice_agent.utils``
        # eagerly imports ``ConfigManager``, which imports ``NeMoSTTInputParams`` from this
        # module. A top-level import would close that cycle. Deferring keeps one shared
        # implementation of the path-or-literal rule instead of forking a second copy here.
        from nemo_voice_agent.utils.misc import resolve_prompt

        system_prompt = resolve_prompt(system_prompt)
        user_prompt = resolve_prompt(user_prompt)
        self._original_user_prompt = user_prompt
        self._system_prompt = system_prompt
        self._user_prompt = user_prompt if user_prompt else self.DEFAULT_USER_PROMPT
        self._model_name = model
        self._client = AsyncOpenAI(api_key=self._api_key or "None", base_url=self._base_url)

    def can_generate_metrics(self) -> bool:
        """
        Set to True to enable metrics generation.
        """
        return True

    def set_user_prompt(self, user_prompt: str, append_to_original: bool = False):
        """Update the user prompt.
        Args:
            user_prompt: The user prompt to set.
            append_to_original: Whether to append the new user prompt to the original user prompt.
              If False, the new user prompt will replace the original user prompt.
        """
        if append_to_original:
            self._user_prompt = self._original_user_prompt + "\n" + user_prompt
        else:
            self._user_prompt = user_prompt
        logger.info(f"Updating user prompt to: `{self._user_prompt}`")

    def reset_user_prompt(self):
        """Reset the user prompt to the original."""
        self._user_prompt = self._original_user_prompt
        logger.info(f"Resetting user prompt to the original: `{self._original_user_prompt}`")

    def reset(self):
        """Reset the service."""
        self.reset_user_prompt()
        logger.info("Resetting NemoSpeechLMSTTService")

    @staticmethod
    def _audio_duration_seconds(audio: bytes) -> Optional[float]:
        """Seconds of speech in a WAV segment, or ``None`` if it cannot be parsed.

        ``SegmentedSTTService`` hands us a complete WAV (16-bit mono at the service
        sample rate), so the frame count is authoritative — more so than deriving it
        from ``len(audio)``, which would have to assume the header size.
        """
        try:
            with contextlib.closing(wave.open(io.BytesIO(audio), "rb")) as wav:
                rate = wav.getframerate()
                return wav.getnframes() / float(rate) if rate else None
        except (wave.Error, EOFError, ValueError):
            return None

    def _generation_kwargs_for(self, audio: bytes) -> dict:
        """Per-request generation kwargs, with the duration-proportional cap applied.

        Returns the shared dict unchanged when ``max_tokens_per_sec`` is unset or the
        cap does not bite, so the common path allocates nothing. Never mutates
        ``self._generation_kwargs`` — it is shared across concurrent requests.
        """
        if self._max_tokens_per_sec is None:
            return self._generation_kwargs
        duration = self._audio_duration_seconds(audio)
        if duration is None:
            # Unparseable segment: fall back to the flat budget rather than guess a
            # cap from a length we cannot trust.
            return self._generation_kwargs
        derived = max(self.MIN_TOKEN_BUDGET, int(duration * self._max_tokens_per_sec))
        configured = self._generation_kwargs.get("max_tokens")
        capped = derived if configured is None else min(configured, derived)
        if capped == configured:
            return self._generation_kwargs
        logger.debug(
            f"max_tokens {configured if configured is not None else '<server default>'} -> {capped} "
            f"for {duration:.2f}s of audio (max_tokens_per_sec={self._max_tokens_per_sec})"
        )
        return {**self._generation_kwargs, "max_tokens": capped}

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        """Process audio data and generate transcription frames."""
        try:
            await self.start_processing_metrics()
            t0 = asyncio.get_event_loop().time()

            # `wants_wav_segments` is left at its default, so the segment already carries a
            # WAV header and can go inline as a data URL. The server also accepts file://
            # URLs, but those require the audio to exist on the server's filesystem.
            audio_url = f"data:audio/wav;base64,{base64.b64encode(audio).decode('ascii')}"
            messages = []
            if self._system_prompt:
                messages.append({"role": "system", "content": self._system_prompt})
            messages.append(
                {
                    "role": "user",
                    # The audio part must come before the text prompt.
                    "content": [
                        {"type": "audio_url", "audio_url": {"url": audio_url}},
                        {"type": "text", "text": self._user_prompt},
                    ],
                }
            )

            # Everything goes through extra_body so vLLM-only keys such as
            # chat_template_kwargs reach the server untouched alongside the sampling params.
            response = await self._client.chat.completions.create(
                model=self._model_name,
                messages=messages,
                extra_body=self._generation_kwargs_for(audio),
            )
            t1 = asyncio.get_event_loop().time()
            logger.debug(f"SALM inference time: {t1 - t0} seconds")
            await self.stop_processing_metrics()

            text = (response.choices[0].message.content or "").strip()
            if text:
                logger.debug(f"Transcription: [{text}]")
                yield TranscriptionFrame(
                    text,
                    self._user_id,
                    time_now_iso8601(),
                    result=response,
                )
            else:
                logger.warning("Received empty transcription from SALM server")

        except Exception as e:
            logger.error(f"Error in NeMo offline SALM STT processing: {e}")
            yield ErrorFrame(error=str(e), exception=e)

        # Sent for every segment, including an empty or failed one, so the user-turn stop strategy can tell when
        # the turn's last segment is done instead of waiting for a transcript that will never come.
        yield STTSegmentDoneFrame()


def get_stt_service_from_config(
    config: DictConfig,
    audio_logger: Optional[AudioLogger] = None,
    *,
    capture_speaker_timing: bool = False,
    defer_vad_reset: bool = False,
) -> STTService:
    """Get the STT service from the config."""
    backend = config.type
    available_backends = ["nemo", "nemo_speechlm", "nvidia"]
    assert backend in available_backends, f"Invalid STT backend: {backend}, only {available_backends} are supported"

    if backend == "nemo":
        audio_chunk_size_in_secs = config.get("audio_chunk_size_in_secs", 0.08)
        raw_audio_frame_len_in_secs = config.get("raw_audio_frame_len_in_secs", 0.016)
        att_context_size = config.get("att_context_size", [70, 1])
        frame_len_in_secs = config.get("frame_len_in_secs", 0.08)
        buffer_size = config.get("buffer_size", audio_chunk_size_in_secs // raw_audio_frame_len_in_secs)
        stt_params = NeMoSTTInputParams(
            att_context_size=att_context_size,
            frame_len_in_secs=frame_len_in_secs,
            raw_audio_frame_len_in_secs=raw_audio_frame_len_in_secs,
            buffer_size=buffer_size,
        )
        return NemoSTTService(
            model=config.model,
            device=config.device,
            params=stt_params,
            capture_speaker_timing=capture_speaker_timing,
            defer_vad_reset=defer_vad_reset,
            sample_rate=config.get("sample_rate", 16000),
            audio_passthrough=True,
            backend="legacy",
            decoder_type="rnnt",
            audio_logger=audio_logger,
            ignore_eou_eob=config.get("ignore_eou_eob", False),
            ttfs_p99_latency=config.get("ttfs_p99_latency", None),
        )
    elif backend == "nemo_speechlm":
        # Served by an external vLLM SpeechLM endpoint, so there is no local model to load
        # and no device to pick. `model` must match the server's --served-model-name.
        kwargs = {}
        for key in (
            "api_key",
            "api_key_env_var",
            "generation_kwargs",
            "max_tokens_per_sec",
            "system_prompt",
            "user_prompt",
        ):
            if key in config:
                kwargs[key] = config[key]
        if "generation_kwargs" in kwargs:
            kwargs["generation_kwargs"] = OmegaConf.to_container(kwargs["generation_kwargs"], resolve=True)
        return NemoSpeechLMSTTService(
            model=config.model,
            base_url=config.get("base_url", "http://localhost:8000/v1"),
            sample_rate=config.get("sample_rate", 16000),
            audio_passthrough=True,
            **kwargs,
        )
    elif backend == "nvidia":
        api_key = os.getenv("NVIDIA_API_KEY", config.get("api_key", "None"))
        # `model` and `function_id` are a matched pair — the function id addresses one
        # specific NVCF deployment of that model, so overriding one without the other
        # in YAML yields a mismatched request. Keep them in sync when changing either.
        model_name = config.get("model", "nemotron-asr-streaming")
        function_id = config.get("function_id", "bb0837de-8c7b-481f-9ec8-ef5663e9c1fa")
        language = config.get("language", "en-US")
        # Upstream NvidiaSTTService handles transient gRPC stream drops itself
        # since pipecat 1.0 (``_handle_stream_drop`` -> ``_request_reconnect``),
        # including the Triton "must specify START flag" sequence-state error
        # that used to need a local retry subclass. Its reconnect is also
        # turn-aware: it defers until the user stops speaking.
        return NvidiaSTTService(
            api_key=api_key,
            server=config.get("server", "grpc.nvcf.nvidia.com:443"),
            model_function_map={"function_id": function_id, "model_name": model_name},
            language=language,
            sample_rate=config.get("sample_rate", 16000),
        )
    else:
        raise ValueError(f"Invalid ASR backend: {backend}")
