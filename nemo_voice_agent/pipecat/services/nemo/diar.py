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
from typing import AsyncGenerator, NamedTuple, Optional

import numpy as np
from loguru import logger
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    StartFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import STTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt
from pydantic import BaseModel

from nemo_voice_agent.pipecat.frames.frames import DiarResultFrame
from nemo_voice_agent.pipecat.services.nemo.streaming_diar import (
    DiarizationConfig,
    NeMoChunkedStreamingDiarService,
    NeMoStreamingDiarService,
)


class NeMoDiarInputParams(BaseModel):
    """Streaming diarization parameters for the NeMo diarization service."""

    # threshold value used to determine if a speaker exists or not;
    # a lower value increases the sensitivity of the diarization model
    threshold: Optional[float] = 0.4
    language: Optional[Language] = Language.EN_US
    frame_len_in_secs: Optional[float] = 0.08  # 80ms for FastConformer model
    config_path: Optional[str] = None  # path to the Niva ASR config file
    raw_audio_frame_len_in_secs: Optional[float] = 0.016  # 16ms for websocket transport
    # number of audio frames to buffer; 1 frame is 16ms,
    # streaming Sortformer was trained with 6*0.08=0.48s chunks
    buffer_size: Optional[int] = 30
    # Streaming speaker cache and FIFO, in 80 ms model frames; None keeps the `DiarizationConfig` default.
    spkcache_len: Optional[int] = None
    fifo_len: Optional[int] = None
    spkcache_update_period: Optional[int] = None
    # Setting chunk_len (80 ms frames) runs NeMo's non-overlapping chunked streaming instead of the sliding window.
    chunk_len: Optional[int] = None
    chunk_right_context: Optional[int] = None


_STREAMING_PARAMS = ("spkcache_len", "fifo_len", "spkcache_update_period", "chunk_len", "chunk_right_context")


class _DiarJob(NamedTuple):
    """One chunk of VAD-active audio, tagged with the VAD segment it was captured in."""

    segment_id: Optional[int]
    audio: bytes


class _DiarResult(NamedTuple):
    """Model output for one ``_DiarJob``. ``error`` is set instead of ``preds`` when inference failed."""

    segment_id: Optional[int]
    preds: Optional[np.ndarray] = None
    error: Optional[Exception] = None


class NemoDiarService(STTService):
    """Pipecat STT service wrapping NeMo's streaming diarization model."""

    def __init__(
        self,
        *,
        model: Optional[str] = "",
        device: Optional[str] = "cuda",
        sample_rate: Optional[int] = 16000,
        params: Optional[NeMoDiarInputParams] = None,
        use_vad: bool = True,
        audio_passthrough: bool = True,
        backend: Optional[str] = "legacy",
        enabled: bool = True,
        **kwargs,
    ):
        if not params:
            raise ValueError("params is required")
        # Populate the settings object here: pipecat >=1.0 validates at start()
        # that every STTSettings field was initialized in __init__ and logs an
        # error per field left as NOT_GIVEN.
        super().__init__(
            audio_passthrough=audio_passthrough,
            settings=STTSettings(model=model, language=params.language),
            **kwargs,
        )

        self._enabled = enabled
        self._queue = asyncio.Queue()
        self._response_queue = asyncio.Queue()  # Add response queue
        self._processing_task = None  # Add processing task
        self._response_task = None  # Add response task
        self._device = device
        self._sample_rate = sample_rate
        self._audio_passthrough = audio_passthrough
        params.buffer_size = params.frame_len_in_secs // params.raw_audio_frame_len_in_secs
        self._params = params
        self._model_name = model
        self._use_vad = use_vad
        self._backend = backend

        self._load_model()

        self._vad_user_speaking = False
        self._audio_buffer = []
        self._next_row_sample = None
        self._next_input_sample = None
        self._segment_has_audio = False
        self._current_speaker_id = None
        # ``id`` of the VADUserStartedSpeakingFrame that opened the current VAD segment. Every chunk and every
        # DiarResultFrame carries it, so a result is never applied outside the segment its audio came from.
        self._segment_id = None
        self._worker_segment_id = None  # segment of the last chunk the model ran on; worker thread only
        self._model_reset_pending = False
        self._processing_running = False
        self._has_generated_metrics = False
        if not self._use_vad:
            self._vad_user_speaking = True

    def _load_model(self):
        if not self._enabled or not self._model_name:
            self._model = None
            self._enabled = False
            return

        if self._backend == "legacy":
            cfg = DiarizationConfig()
            cfg.device = self._device
            for key in _STREAMING_PARAMS:
                if getattr(self._params, key, None) is not None:
                    setattr(cfg, key, getattr(self._params, key))
            chunked = getattr(self._params, "chunk_len", None) is not None
            model_cls = NeMoChunkedStreamingDiarService if chunked else NeMoStreamingDiarService
            self._model = model_cls(
                cfg,
                self._model_name,
                frame_len_in_secs=self._params.frame_len_in_secs,
                sample_rate=self.sample_rate,
            )
            if not chunked and getattr(self._model.diarizer, "high_resolution", False):
                logger.warning(
                    f"Diarization model `{self._model_name}` is a high-resolution checkpoint running in the sliding-"
                    "window path, which tends to merge speakers. Set diar.chunk_len and diar.chunk_right_context "
                    "(or use its diar_configs entry) to run chunked streaming."
                )
            self._model.warmup()
        else:
            raise ValueError(f"Invalid backend: {self._backend}")
        logger.info(
            f"Diarization service initialized on device: {self._device} ({type(self._model).__name__}, "
            f"{self._model.max_num_speakers} speakers)"
        )

    def can_generate_metrics(self) -> bool:
        """
        Only report initial metrics, no need to spam metrics every 80ms
        """
        return True and not self._has_generated_metrics

    def service_metadata_frame(self):
        """Broadcast nothing: this service diarizes, it does not transcribe.

        ``STTService`` would otherwise publish an ``STTMetadataFrame`` carrying a
        time-to-final-transcript figure, which is meaningless here. It would also
        be actively harmful: ``SpeechTimeoutUserTurnStopStrategy`` keeps the last
        value it sees, and this service sits *downstream* of the real STT in the
        pipeline, so its placeholder would override the STT's measured latency
        and skew end-of-turn timing.
        """
        return None

    async def start(self, frame: StartFrame):
        """Handle service start."""
        await super().start(frame)

        # Initialize the model if not already done
        if not hasattr(self, "_model"):
            self._load_model()

        # Start background processing task
        if not self._processing_task:
            self._processing_task = self.create_task(self._processing_task_handler())

        # Start response handling task
        if not self._response_task:
            self._response_task = self.create_task(self._response_task_handler())

    async def stop(self, frame: EndFrame):
        """Handle service stop."""
        await super().stop(frame)
        await self._stop_tasks()

    async def cancel(self, frame: CancelFrame):
        """Handle service cancellation."""
        await super().cancel(frame)
        await self._stop_tasks()

    async def _stop_tasks(self):
        """Stop background processing tasks."""
        await self._queue.put(None)  # Signal to stop processing
        if self._processing_task:
            await self.cancel_task(self._processing_task)
            self._processing_task = None

        if self._response_task:
            await self.cancel_task(self._response_task)
            self._response_task = None

    def _is_current_segment(self, segment_id: Optional[int]) -> bool:
        """Whether audio or a result from ``segment_id`` still belongs to the open VAD segment."""
        return self._vad_user_speaking and segment_id == self._segment_id

    def _diarization_processor(self):
        """Background processor that handles diarization calls."""
        try:
            while self._processing_running:
                job = None
                try:
                    # Get audio from queue - blocking call that will be interrupted by cancellation
                    future = asyncio.run_coroutine_threadsafe(self._queue.get(), self.get_event_loop())
                    job = future.result()

                    if job is None:  # Stop signal
                        logger.debug("Received stop signal in background processor")
                        break

                    if self._model_reset_pending:
                        # reset() runs on the event loop; resetting here means it never lands mid-diarize().
                        self._model_reset_pending = False
                        self._model.reset_state()
                        self._worker_segment_id = None

                    if not self._is_current_segment(job.segment_id):
                        # The segment has ended, so its result would be dropped anyway. Skipping the chunk keeps a
                        # model slower than real time from carrying a backlog of old audio into the next turn.
                        continue

                    if job.segment_id != self._worker_segment_id:
                        # First chunk of a new segment: keep the previous segment's audio out of this segment's
                        # output window. The speaker cache is kept, so speaker ids stay stable across turns.
                        self._model.reset_audio_context()
                        self._worker_segment_id = job.segment_id

                    # Process diarization
                    diar_result = self._model.diarize(job.audio)
                    # Send result back to async loop
                    asyncio.run_coroutine_threadsafe(
                        self._response_queue.put(_DiarResult(job.segment_id, preds=diar_result)),
                        self.get_event_loop(),
                    )

                except Exception as e:
                    logger.error(f"Error in background diarization processor: {e}")
                    # Send error back to async loop
                    segment_id = job.segment_id if job is not None else None
                    asyncio.run_coroutine_threadsafe(
                        self._response_queue.put(_DiarResult(segment_id, error=e)), self.get_event_loop()
                    )

        except Exception as e:
            logger.error(f"Background diarization processor fatal error: {e}")
        finally:
            logger.debug("Background diarization processor stopped")

    async def _processing_task_handler(self):
        """Handler for background processing task."""
        try:
            self._processing_running = True
            logger.debug("Starting background processing task")
            await asyncio.to_thread(self._diarization_processor)
        except asyncio.CancelledError:
            logger.debug("Background processing task cancelled")
            self._processing_running = False
            raise
        finally:
            self._processing_running = False

    async def _handle_diarization_result(self, diar_result, segment_id: Optional[int] = None):
        """Handle diarization result from background processing.

        Every 80 ms frame of new audio with a detected speaker becomes one ``DiarResultFrame``: turn-taking counts
        them as votes for the utterance it is buffering, so a single late or noisy frame cannot relabel a whole
        utterance.
        """
        try:
            if diar_result is None:
                return
            if not self._is_current_segment(segment_id):
                # Checked before anything else: the VAD segment this audio came from has ended, and its speaker
                # must not be applied to whatever the user says next.
                logger.debug(f"Dropping diarization result from ended VAD segment {segment_id}")
                return
            windows = [diar_result]
            if getattr(self._model, "returns_new_rows_only", False):
                # Chunked streaming returns one row per frame that no earlier result reported: each row is a vote.
                windows = [row[None] for row in np.asarray(diar_result)]
            for window in windows:
                if not self._is_current_segment(segment_id):
                    return  # a VAD boundary can arrive while pushing the preceding row
                sample = None
                if self._next_row_sample is not None:
                    sample = self._next_row_sample + self._model.samples_per_frame // 2
                    self._next_row_sample += self._model.samples_per_frame
                speaker_id = self._get_speaker_evidence(window)
                if speaker_id is None:
                    continue
                if speaker_id != self._current_speaker_id:
                    self._current_speaker_id = speaker_id
                    logger.debug(f"Diarization speaker changed to {speaker_id} in VAD segment {segment_id}")
                await self.push_frame(
                    DiarResultFrame(speaker_id, stream_id="default", segment_id=segment_id, audio_sample=sample)
                )
        except Exception as e:
            logger.error(f"Error handling diarization result: {e}")
            await self.push_frame(
                ErrorFrame(
                    str(e),
                    time_now_iso8601(),
                )
            )

    async def _response_task_handler(self):
        """Handler for processing diarization results."""
        logger.debug("Response task handler started")
        try:
            while True:
                try:
                    result = await self._response_queue.get()
                    await self.stop_ttfb_metrics()
                    await self.stop_processing_metrics()
                    self._has_generated_metrics = True  # prevent future metrics generation

                    if result.error is not None:
                        if self._is_current_segment(result.segment_id):
                            self._next_row_sample = None
                        # Handle error from background processing
                        logger.error(f"Error in NeMo Diarization processing: {result.error}")
                        await self.push_frame(
                            ErrorFrame(
                                str(result.error),
                                time_now_iso8601(),
                            )
                        )
                    else:
                        # Handle successful diarization result
                        await self._handle_diarization_result(result.preds, result.segment_id)

                except Exception as e:
                    logger.error(f"Error in response task handler: {e}")
        except asyncio.CancelledError:
            logger.debug("Response task handler cancelled")
            raise

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        """Process audio data and generate transcription frames.

        Args:
            audio: Raw audio bytes to transcribe

        Yields:
            Frame: Transcription frames containing the results
        """
        if self._vad_user_speaking and self._enabled:
            self._audio_buffer.append(audio)
            if len(self._audio_buffer) >= self._params.buffer_size:
                await self.start_ttfb_metrics()
                await self.start_processing_metrics()
                audio = b"".join(self._audio_buffer)
                self._audio_buffer = []
                # Queue audio for background processing
                await self._queue.put(_DiarJob(self._segment_id, audio))
        yield None

    @traced_stt
    async def _handle_transcription(self, transcript: str, is_final: bool, language: Optional[str] = None):
        """Handle a transcription result.

        Args:
            transcript: The transcribed text
            is_final: Whether this is a final transcription
            language: The language of the transcription
        """
        pass  # Base implementation - can be extended for specific handling needs

    async def set_language(self, language: Language):
        """Update the service's recognition language.

        Args:
            language: New language for recognition
        """
        if self._params:
            self._params.language = language
        else:
            self._params = NeMoDiarInputParams(language=language)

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
        """Process audio data and generate transcription frames.

        Args:
            audio: Raw audio bytes to transcribe

        Yields:
            Frame: Transcription frames containing the results
        """
        if not self._enabled:
            # if diarization is disabled, just pass the frame through
            await self.push_frame(frame, direction)
            return

        # Update the segment state before the VAD frame is forwarded, so that no result from the previous segment
        # can be pushed downstream after it.
        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._segment_has_audio = False
            self._next_row_sample = None
            self._segment_id = frame.id
            self._vad_user_speaking = True
            self._audio_buffer = []
            self._current_speaker_id = None
            logger.debug(f"VADUserStartedSpeakingFrame received, VAD segment {self._segment_id} started")
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._vad_user_speaking = False
            self._audio_buffer = []
            self._current_speaker_id = None
            logger.debug(f"VADUserStoppedSpeakingFrame received, VAD segment {self._segment_id} ended")
        elif isinstance(frame, InputAudioRawFrame) and self._vad_user_speaking and self._model.returns_new_rows_only:
            start = frame.metadata.get("nemo_audio_start_sample")
            if not self._segment_has_audio:
                self._next_row_sample = start
                self._segment_has_audio = True
            elif start != self._next_input_sample:
                # A dropped packet breaks the relation between model rows and the ASR input clock.
                self._next_row_sample = None
            self._next_input_sample = None if start is None else start + frame.num_frames
        await super().process_frame(frame, direction)

    def reset(self):
        """Reset the diarization service.

        When VAD frames scope the audio, results still in flight are dropped. The model state is reset by the worker
        thread before it runs the next chunk, so the reset never races a ``diarize()`` call that is already running.
        """
        self._segment_id = None
        self._current_speaker_id = None
        self._audio_buffer = []
        self._vad_user_speaking = not self._use_vad
        self._next_row_sample = None
        self._segment_has_audio = False
        self._model_reset_pending = True
        logger.debug("Diarization service reset complete")

    def _get_speaker_evidence(self, spk_pred: np.ndarray) -> Optional[int]:
        """Return the speaker heard in the newest frame of the model's output window, or ``None`` for silence.

        In the sliding-window path each result describes roughly the last 400 ms of audio, and consecutive results
        overlap by about 320 ms. A majority over the whole window would count the same audio several times and keep
        voting into the silence after speech. The newest frame covers audio that no earlier result reported, so
        each stretch of audio is counted once.
        """
        spk_pred = np.asarray(spk_pred)
        if spk_pred.size == 0:  # the model step failed and returned no frames
            return None
        newest = spk_pred[-1]
        active = newest > self._params.threshold
        if not active.any():
            return None
        return int(np.argmax(np.where(active, newest, -np.inf)))
