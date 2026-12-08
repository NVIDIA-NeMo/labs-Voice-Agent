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


from dataclasses import dataclass
from typing import Optional

import numpy as np
from pipecat.frames.frames import DataFrame, SystemFrame, UninterruptibleFrame


@dataclass
class ResetStreamingDecoderFrame(SystemFrame):
    """Reset the decoder after a confirmed endpoint in this VAD segment."""

    segment_id: int


@dataclass
class DiarResultFrame(DataFrame):
    """Speaker evidence for one chunk of user audio.

    ``NemoDiarService`` pushes one for every 80 ms chunk in which it hears a speaker. ``diar_result`` is that
    speaker's id.

    ``segment_id`` is the ``id`` of the ``VADUserStartedSpeakingFrame`` that opened the VAD segment the audio came
    from. pipecat hands that frame object unchanged down the pipeline, so ``NeMoTurnTakingService`` sees the same
    ``id`` and drops evidence from a segment that has already ended. This matters because VAD frames are
    SystemFrames and can overtake a ``DiarResultFrame`` that was pushed earlier. ``None`` means the producer is not
    VAD-scoped, and the frame applies to the current utterance.
    """

    diar_result: np.ndarray | int
    stream_id: str = "default"
    segment_id: Optional[int] = None
    audio_sample: Optional[int] = None  # center of a chunked prediction, on the streaming ASR input clock


@dataclass
class STTSegmentDoneFrame(DataFrame, UninterruptibleFrame):
    """A segmented STT service has finished transcribing one VAD segment, whatever the result.

    ``NemoSpeechLMSTTService`` pushes one after every segment: behind the segment's ``TranscriptionFrame`` when the
    transcription has text, and on its own when it comes back empty or fails. Both are data frames, so this one
    reaches downstream processors after the transcript. ``SegmentedSTTUserTurnStopStrategy`` counts these to know
    when every segment of a user turn has been transcribed. It is uninterruptible because an interruption flushes
    queued data frames, and a lost one would leave the count waiting for a segment that already finished.
    """
