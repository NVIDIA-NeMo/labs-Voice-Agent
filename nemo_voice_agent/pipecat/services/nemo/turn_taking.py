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

import re
import time
from bisect import bisect_left, bisect_right
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional, Union

import yaml
from loguru import logger
from omegaconf import ListConfig
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601

from nemo_voice_agent.pipecat.frames.frames import DiarResultFrame
from nemo_voice_agent.pipecat.services.nemo.audio_logger import AudioLogger


class NeMoTurnTakingService(FrameProcessor):
    """Service for handling turn-taking in voice conversations with backchannel detection."""

    def __init__(
        self,
        backchannel_phrases: Union[str, List[str]] = None,
        eou_string: str = "<EOU>",
        eob_string: str = "<EOB>",
        language: Language = Language.EN_US,
        use_vad: bool = True,
        use_diar: bool = False,
        max_buffer_size: int = 2,
        bot_stop_delay: Optional[float] = 0.5,
        audio_logger: Optional[AudioLogger] = None,
        can_create_user_frames: bool = True,
        multi_speaker_turns: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.eou_string = eou_string
        self.eob_string = eob_string
        self.language = language
        self.use_vad = use_vad
        self.use_diar = use_diar
        self.multi_speaker_turns = multi_speaker_turns and use_diar
        self._text_samples: list[tuple[int, int | None]] = []
        self._diar_samples: list[tuple[int, int]] = []
        self.max_buffer_size = max_buffer_size
        self.can_create_user_frames = can_create_user_frames

        self.backchannel_phrases = self._load_backchannel_phrases(backchannel_phrases)
        self.backchannel_phrases_nopc = set([self.clean_text(phrase) for phrase in self.backchannel_phrases])
        # None means no delay, like 0: the bot counts as stopped as soon as BotStoppedSpeakingFrame arrives
        self.bot_stop_delay = 0.0 if bot_stop_delay is None else bot_stop_delay
        self.can_create_user_frames = can_create_user_frames
        # internal data
        # Diarization state. The speaker tag is picked when an utterance is emitted, from evidence for that
        # utterance only, and is never stored in the text buffer.
        self._segment_id = None  # id of the VADUserStartedSpeakingFrame that opened the current VAD segment
        self._speaker_votes = []  # DiarResultFrame speakers since the last emitted utterance, oldest first
        self._segment_speaker_id = None  # latest speaker heard in the current VAD segment
        self._bot_stop_time = None
        self._bot_speaking = False
        self._vad_user_speaking = False
        self._have_sent_user_started_speaking = False
        self._user_speaking_buffer = ""
        self._audio_logger = audio_logger
        if not self.use_vad:
            # if vad is not used, we assume the user is always speaking
            self._vad_user_speaking = True

    def _load_backchannel_phrases(self, backchannel_phrases: Any = None):
        """Load backchannel phrases from a YAML file path or an inline list.

        Args:
            backchannel_phrases: Path to a YAML file containing a list of
                phrases, an inline list of phrases, or a falsy value to disable
                backchanneling (any speech then interrupts the bot). Typed as
                ``Any`` because it arrives straight from user YAML and may be
                any type at all; this method is where that gets validated.

        Raises:
            FileNotFoundError: A path was given but no file exists there.
            ValueError: The value is neither a path nor a list, or the YAML file
                does not contain a list.
        """
        if not backchannel_phrases:
            return []

        # Validate the type up front. Previously this was an `else` on the
        # dispatch below, and the string branch also required `is_file()` — so a
        # *missing file* fell through to it and was reported as "Invalid
        # backchannel phrases of type <class 'str'>", blaming the type and
        # hiding the real problem.
        if not isinstance(backchannel_phrases, (str, list, ListConfig)):
            raise ValueError(f"Invalid backchannel phrases of type {type(backchannel_phrases)}: {backchannel_phrases}")

        if isinstance(backchannel_phrases, (list, ListConfig)):
            backchannel_phrases = list(backchannel_phrases)
            logger.info(f"Using backchannel phrases from list: {backchannel_phrases}")
            return backchannel_phrases

        if not Path(backchannel_phrases).is_file():
            raise FileNotFoundError(
                f"Backchannel phrases file not found: {backchannel_phrases}. Set "
                "turn_taking.backchannel_phrases_path to an existing YAML file, to an "
                "inline list of phrases, or to null to let any speech interrupt the bot."
            )
        logger.info(f"Loading backchannel phrases from file: {backchannel_phrases}")
        with open(backchannel_phrases, "r") as f:
            backchannel_phrases = yaml.safe_load(f)
        if not isinstance(backchannel_phrases, list):
            raise ValueError(f"Backchannel phrases must be a list, got {type(backchannel_phrases)}")
        logger.info(f"Loaded {len(backchannel_phrases)} backchannel phrases from file: {backchannel_phrases}")
        return backchannel_phrases

    def reset(self):
        """
        Reset the turn-taking service.
        """
        self._segment_id = None
        self._clear_speaker_state()
        self._bot_stop_time = None
        self._bot_speaking = False
        self._vad_user_speaking = False
        self._have_sent_user_started_speaking = False
        self._user_speaking_buffer = ""
        if not self.use_vad:
            # if vad is not used, we assume the user is always speaking
            self._vad_user_speaking = True
        logger.debug("TurnTaking service reset complete")

    def clean_text(self, text: str) -> str:
        """
        Clean the text so that it can be used for backchannel detection.
        """
        if self.language != Language.EN_US:
            raise ValueError(f"Language {self.language} not supported, currently only English is supported.")
        for eou_string in [self.eou_string, self.eob_string]:
            if text.endswith(eou_string):
                text = text[: -len(eou_string)].strip()
        text = text.lower()
        valid_chars = "abcdefghijklmnopqrstuvwxyz'"
        text = "".join([c for c in text if c in valid_chars or c.isspace() or c == "'"])
        return " ".join(text.split()).strip()

    def is_backchannel(self, text: str) -> bool:
        """
        Check if the text is a backchannel phrase.
        """
        if not self.backchannel_phrases:
            return False
        if text.startswith("<speaker_"):
            # if the text starts with a speaker tag, we remove it
            text = text[len("<speaker_0>") :]
        text = self.clean_text(text)
        return text in self.backchannel_phrases_nopc

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming frames and handle turn-taking logic."""
        await super().process_frame(frame, direction)

        if self._bot_stop_time is not None:
            # check if the bot has stopped speaking for more than the delay
            if time.time() - self._bot_stop_time > self.bot_stop_delay:
                # set the _bot_speaking flag to False to actually consider the bot as stopped speaking
                logger.debug(
                    f"Bot stopped speaking for more than {self.bot_stop_delay} seconds, setting _bot_speaking to False"
                )
                self._bot_stop_time = None
                self._bot_speaking = False

        if isinstance(frame, (TranscriptionFrame, InterimTranscriptionFrame)):
            await self._handle_transcription(frame, direction)
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            await self._handle_vad_user_started_speaking(frame, direction)
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            await self._handle_vad_user_stopped_speaking(frame, direction)
        elif isinstance(frame, BotStartedSpeakingFrame):
            logger.debug("BotStartedSpeakingFrame received")
            self._bot_speaking = True
            self._bot_stop_time = None  # a new sentence started; cancel the pending stop
            # Capture the actual start time when audio starts playing
            # This is more accurate than capturing during TTS generation
            if self._audio_logger:
                self._audio_logger.set_agent_turn_start_time()
        elif isinstance(frame, BotStoppedSpeakingFrame):
            logger.debug("BotStoppedSpeakingFrame received")
            self._bot_stop_time = time.time()
            if self.bot_stop_delay <= 0:
                # no delay: consider the bot stopped right away
                self._bot_speaking = False
                logger.debug("Setting _bot_speaking to False")
        elif isinstance(frame, DiarResultFrame):
            await self._handle_diar_result(frame, direction)
        else:
            await self.push_frame(frame, direction)

    async def _handle_backchannel_text(self, text: str):
        # ignore the backchannel string while bot is speaking
        # push the backchannel string upstream, not downstream
        await self.push_frame(
            TranscriptionFrame(
                text=f"({text})",
                user_id="",
                timestamp=time_now_iso8601(),
                language=self.language if self.language else Language.EN_US,
                result={"text": f"Backchannel detected: {text}"},
            ),
            direction=FrameDirection.UPSTREAM,
        )

    async def _handle_transcription(
        self,
        frame: TranscriptionFrame | InterimTranscriptionFrame,
        direction: FrameDirection,
    ):
        text_segment = frame.text
        if self._vad_user_speaking:
            if self.multi_speaker_turns and text_segment:
                self._text_samples.append(
                    (len(self._user_speaking_buffer), frame.metadata.get("nemo_emission_sample"))
                )
            self._user_speaking_buffer += text_segment
            logger.debug(f"Appending `{text_segment}` to user speaking buffer: `{self._user_speaking_buffer}`")
            has_eou = self._user_speaking_buffer.endswith(self.eou_string)
            has_eob = self._user_speaking_buffer.endswith(self.eob_string)
            if has_eou:
                # EOU detected, user is done speaking - push completed text and interrupt bot
                logger.debug(f"<EOU> Detected: `{self._user_speaking_buffer}`")
                completed_text = self._user_speaking_buffer[: -len(self.eou_string)].strip()
                if self._bot_speaking and self.is_backchannel(completed_text):
                    logger.debug(f"<EOU> detected for a backchannel phrase while bot is speaking: `{completed_text}`")
                    await self._handle_backchannel_text(completed_text)
                    if self._audio_logger:
                        if self._audio_logger.staged_metadata is None:
                            self._audio_logger.staged_metadata = {
                                "is_backchannel": True,
                                "start_time": datetime.now(),
                            }
                        else:
                            self._audio_logger.staged_metadata["is_backchannel"] = True

                else:
                    await self._handle_completed_text(completed_text, direction)
                    await self._handle_user_interruption(UserStoppedSpeakingFrame())
                self._clear_utterance()
                self._have_sent_user_started_speaking = False  # user is done speaking, so we reset the flag
            elif has_eob and self._bot_speaking:
                logger.debug(f"<EOB> detected while bot is speaking: `{self._user_speaking_buffer}`")
                await self._handle_backchannel_text(str(self._user_speaking_buffer))
                if self._audio_logger:
                    if self._audio_logger.staged_metadata is None:
                        self._audio_logger.staged_metadata = {
                            "is_backchannel": True,
                            "start_time": datetime.now(),
                        }
                    else:
                        self._audio_logger.staged_metadata["is_backchannel"] = True
                self._clear_utterance()
                self._have_sent_user_started_speaking = False  # user is done speaking, so we reset the flag
            else:
                # if bot is not speaking, the backchannel string is not considered a backchannel phrase
                # user is still speaking, so we append the text segment to the buffer
                logger.debug(f"User is speaking: `{self._user_speaking_buffer}`")
                if has_eob:
                    logger.debug(
                        f"{self.eob_string} detected but ignored (bot NOT speaking): `{self._user_speaking_buffer}`"
                    )
                    self._user_speaking_buffer = self._user_speaking_buffer[: -len(self.eob_string)].strip()
                    self._text_samples.clear()  # stripping the buffer invalidates its character offsets
                # assume the last word is not completed
                completed_words = self._user_speaking_buffer.strip().split()[:-1]
                if len(completed_words) >= self.max_buffer_size:
                    completed_text = " ".join(completed_words)
                    # Send the partial text as an interim transcription frame, while the full utterance is
                    # accumulated in the user speaking buffer until EOU or EOB is detected.
                    await self._handle_completed_text(completed_text, direction, is_final=False)
        else:
            # if vad is not detecting user speaking
            logger.debug(
                f"VAD is not detecting user speaking, but still received text segment from STT: `{text_segment}`"
            )
            is_backchannel = self.is_backchannel(text_segment)
            if text_segment.endswith(self.eob_string):
                is_backchannel = True
                logger.debug(f"Dropping EOB token: `{text_segment}`")
                text_segment = text_segment[: -len(self.eob_string)].strip()
            elif text_segment.endswith(self.eou_string):
                logger.debug(f"Dropping EOU token: `{text_segment}`")
                text_segment = text_segment[: -len(self.eou_string)].strip()

            if not text_segment.strip():
                return
            if is_backchannel and self._bot_speaking:
                logger.debug(f"Backchannel detected while bot is speaking: `{text_segment}`")
                # push the backchannel string upstream, not downstream
                curr_text = str(self._user_speaking_buffer + text_segment)
                self._clear_utterance()
                if self._audio_logger:
                    if self._audio_logger.staged_metadata is None:
                        self._audio_logger.staged_metadata = {
                            "is_backchannel": True,
                            "start_time": datetime.now(),
                        }
                    else:
                        self._audio_logger.staged_metadata["is_backchannel"] = True
                await self.push_frame(
                    TranscriptionFrame(
                        text=f"({curr_text})",
                        user_id="",
                        timestamp=time_now_iso8601(),
                        language=self.language if self.language else Language.EN_US,
                        result={"text": f"Backchannel detected: {self._user_speaking_buffer + text_segment}"},
                    ),
                    direction=FrameDirection.UPSTREAM,
                )

            else:
                # if the text segment is not empty and have non-space characters, we append it to the buffer
                self._user_speaking_buffer += text_segment
                if self.is_backchannel(self._user_speaking_buffer):
                    logger.debug(f"Backchannel detected: `{self._user_speaking_buffer}`")
                    self._clear_utterance()
                    self._have_sent_user_started_speaking = False
                    return
                logger.debug(f"Appending `{text_segment}` to user speaking buffer: `{self._user_speaking_buffer}`")

    async def _handle_completed_text(self, completed_text: str, direction: FrameDirection, is_final: bool = True):
        # Pick the tag before any await, while the evidence still matches the text being emitted.
        speaker_id = self._utterance_speaker_id() if self.use_diar else None
        if self.use_diar and is_final:
            logger.debug(f"Speaker tag {speaker_id} from votes {dict(Counter(self._speaker_votes))}")

        spans = self._format_speaker_spans(completed_text) if is_final and self.multi_speaker_turns else None

        if not self._have_sent_user_started_speaking:
            # if we haven't sent the user started speaking frame, we send it now
            # so that the bot can be interrupted and be ready to respond to the new user turn
            await self._handle_user_interruption(UserStartedSpeakingFrame())
            self._have_sent_user_started_speaking = True

        completed_text = completed_text.strip()
        completed_text = completed_text.replace(self.eou_string, "").replace(self.eob_string, "")

        if spans is not None:
            completed_text = spans
        elif speaker_id is not None:
            completed_text = f"<speaker_{speaker_id}> {completed_text}"

        frame_type = TranscriptionFrame if is_final else InterimTranscriptionFrame
        text_frame = frame_type(
            text=completed_text,
            user_id="",  # No speaker ID in this implementation
            timestamp=time_now_iso8601(),
            language=self.language if self.language else Language.EN_US,
            result={"text": completed_text},
        )
        logger.debug(f"Pushing text frame: {text_frame}")
        await self.push_frame(text_frame, direction)

    def _format_speaker_spans(self, text: str) -> str | None:
        """Label words by the audio frame that emitted their first piece. Preserve ASR whitespace and punctuation."""
        if not self._text_samples or len({speaker for _, speaker in self._diar_samples}) < 2:
            return None
        raw = self._user_speaking_buffer
        start = len(raw) - len(raw.lstrip())
        text = text.strip().removesuffix(self.eou_string).removesuffix(self.eob_string).rstrip()
        if not raw.startswith(text, start):
            return None

        parts = []
        previous_speaker = None
        last = 0
        for word in re.finditer(r"\S+", text):
            piece = bisect_right(self._text_samples, start + word.start(), key=lambda entry: entry[0]) - 1
            sample = self._text_samples[piece][1] if piece >= 0 else None
            if sample is None:
                return None
            # Take the three closest active 80 ms rows within 320 ms. A single noisy frame cannot create a switch
            # when its two neighbors agree. A gap without nearby speech falls back to the utterance vote.
            i = bisect_left(self._diar_samples, sample, key=lambda entry: entry[0])
            nearby = sorted(self._diar_samples[max(0, i - 3) : i + 3], key=lambda entry: abs(entry[0] - sample))
            votes = [speaker for pos, speaker in nearby[:3] if abs(pos - sample) <= 5120]
            if not votes:
                return None
            speaker = Counter(votes).most_common(1)[0][0]
            if speaker != previous_speaker:
                parts.extend([text[last : word.start()], f"<speaker_{speaker}> "])
                last = word.start()
                previous_speaker = speaker
        parts.append(text[last:])
        return "".join(parts)

    def _clear_utterance(self):
        """Drop the buffered text together with the speaker evidence collected for it."""
        self._user_speaking_buffer = ""
        self._speaker_votes = []
        self._text_samples.clear()
        self._diar_samples.clear()

    def _clear_speaker_state(self):
        """Forget all speaker evidence. Called when a VAD segment starts or ends, and on reset."""
        self._speaker_votes = []
        self._text_samples.clear()
        self._diar_samples.clear()
        self._segment_speaker_id = None

    def _utterance_speaker_id(self) -> Optional[int]:
        """Return the speaker tag for the utterance in the buffer, or ``None`` to leave it untagged.

        The tag is the speaker with the most votes since the last emitted utterance, so the few votes of a barge-in
        heard before the previous speaker's ``<EOU>`` arrives do not relabel that speaker's text. Ties go to the most
        recent vote. With no votes (for example a same-speaker continuation after an ``<EOU>``, which the
        diarization service has already reported), the tag is the latest speaker heard in this VAD segment.
        A speaker from an earlier VAD segment is never used.
        """
        if not self._speaker_votes:
            return self._segment_speaker_id
        counts = Counter(self._speaker_votes)
        top = max(counts.values())
        for speaker_id in reversed(self._speaker_votes):
            if counts[speaker_id] == top:
                return speaker_id

    async def _handle_vad_user_started_speaking(self, frame: VADUserStartedSpeakingFrame, direction: FrameDirection):
        """
        Handle the user started speaking frame.

        If there are no backchannel phrases and we haven't sent the user started speaking frame, we send it now
        so that the bot can be interrupted and be ready to respond to the new user turn
        """
        self._vad_user_speaking = True
        # A new VAD segment starts with no speaker evidence. Text already buffered (STT can transcribe the start of
        # an utterance before VAD fires) stays, and is tagged from this segment's evidence.
        self._segment_id = frame.id
        self._clear_speaker_state()
        logger.debug("NeMoTurnTakingService: VADUserStartedSpeakingFrame")
        await self.push_frame(frame, direction)
        if not self.backchannel_phrases and not self._have_sent_user_started_speaking:
            await self._handle_user_interruption(UserStartedSpeakingFrame())
            self._have_sent_user_started_speaking = True

    async def _handle_vad_user_stopped_speaking(self, frame: VADUserStoppedSpeakingFrame, direction: FrameDirection):
        """
        Handle the user stopped speaking frame.

        If the buffer is not empty:
            - If bot is not speaking: push completed text regardless of backchannel
            - If bot is speaking: ignore backchannel strings
        If the buffer is empty, do nothing.
        """
        if self.use_vad:
            self._vad_user_speaking = False
        logger.debug("NeMoTurnTakingService: VADUserStoppedSpeakingFrame")
        await self.push_frame(frame, direction)

        try:
            is_backchannel = self.is_backchannel(self._user_speaking_buffer)
            if not self._user_speaking_buffer:
                return
            if not self._bot_speaking or not is_backchannel:
                logger.debug(f"Bot talking: {self._bot_speaking}, backchannel: {is_backchannel}")
                logger.debug(
                    f"Pushing completed text frame for VAD user stopped speaking: {self._user_speaking_buffer}"
                )
                await self._handle_completed_text(self._user_speaking_buffer, direction)
                self._clear_utterance()
                if self._have_sent_user_started_speaking:
                    await self._handle_user_interruption(UserStoppedSpeakingFrame())
                    self._have_sent_user_started_speaking = False
            elif is_backchannel:
                logger.debug(f"Backchannel detected: `{self._user_speaking_buffer}`")
                if self._audio_logger:
                    self._audio_logger.save_user_audio(is_backchannel=True)
                    logger.debug(
                        f"[TurnTakingService] Saved backchannel audio (VAD stopped): {self._user_speaking_buffer}"
                    )

                await self.push_frame(
                    TranscriptionFrame(
                        text=f"({self._user_speaking_buffer})",
                        user_id="",
                        timestamp=time_now_iso8601(),
                        language=self.language if self.language else Language.EN_US,
                        result={"text": f"Backchannel detected: {self._user_speaking_buffer}"},
                    ),
                    direction=FrameDirection.UPSTREAM,
                )
                self._clear_utterance()
                self._have_sent_user_started_speaking = False
        finally:
            # The VAD segment is over: its speaker evidence must not tag anything the user says next.
            self._clear_speaker_state()

    async def _handle_user_interruption(self, frame: Frame):
        # Adapted from BaseInputTransport._handle_user_interruption
        if isinstance(frame, UserStartedSpeakingFrame):
            logger.debug("User started speaking")
            if self.can_create_user_frames:
                logger.debug("Pushing UserStartedSpeakingFrame and InterruptionFrame")
                await self.push_frame(frame)
                await self.push_frame(InterruptionFrame(), direction=FrameDirection.DOWNSTREAM)
            # Record cutoff time for agent audio when TTS is interrupted
            if self._audio_logger and self._bot_speaking:
                self._audio_logger.set_agent_cutoff_time()
            # Increment turn index when user starts speaking (only if speaker changed)
            if self._audio_logger:
                self._audio_logger.increment_turn_index(speaker="user")
        elif isinstance(frame, UserStoppedSpeakingFrame):
            logger.debug("User stopped speaking")
            if self.can_create_user_frames:
                logger.debug("Pushing UserStoppedSpeakingFrame")
                await self.push_frame(frame)
            else:
                logger.debug("Skipping UserStoppedSpeakingFrame because can_create_user_frames is False")
        else:
            logger.debug(f"Unknown frame type for _handle_user_interruption: {type(frame)}")

    def _is_stale_diar_result(self, frame: DiarResultFrame) -> bool:
        """Whether ``frame`` describes audio from a VAD segment that has already ended.

        VAD frames are SystemFrames, so pipecat can process a VAD stop or start here before a ``DiarResultFrame``
        that the diarization service pushed earlier. Comparing segment ids keeps that evidence away from the next
        utterance. Frames without a ``segment_id`` are not VAD-scoped and always apply.
        """
        if frame.segment_id is None:
            return False
        return not self._vad_user_speaking or frame.segment_id != self._segment_id

    async def _handle_diar_result(self, frame: DiarResultFrame, direction: FrameDirection):
        if not self.use_diar:
            return
        if self._is_stale_diar_result(frame):
            logger.debug(
                f"Dropping DiarResultFrame for speaker {frame.diar_result} from ended VAD segment {frame.segment_id}"
            )
            return

        speaker_id = frame.diar_result
        if speaker_id != self._segment_speaker_id:
            logger.debug(f"Speaker changed from {self._segment_speaker_id} to {speaker_id}")
        if self.multi_speaker_turns and frame.audio_sample is not None:
            self._diar_samples.append((frame.audio_sample, speaker_id))
        self._speaker_votes.append(speaker_id)
        self._segment_speaker_id = speaker_id
