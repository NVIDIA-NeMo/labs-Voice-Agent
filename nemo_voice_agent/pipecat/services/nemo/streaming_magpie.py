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

"""Incremental PCM for the first native text chunk of a Magpie opening."""

from collections.abc import Callable
from contextvars import ContextVar
from threading import Event

import numpy as np
import torch
from nemo.collections.tts.models import MagpieTTSModel


# The EOS hook is synchronous. Bind its consumer only for this inference call,
# leaving ordinary do_tts() and checkpoint serialization untouched.
_on_frames: ContextVar[Callable[[int, torch.Tensor], None] | None] = ContextVar("magpie_stream_frames", default=None)


class StreamingMagpieTTSModel(MagpieTTSModel):
    """Expose partial PCM while preserving NeMo's text preparation and sampling."""

    def _check_eos_and_update_state(
        self,
        chunk_state,
        audio_codes_next,
        all_codes_next_argmax,
        chunk_end_dict,
        chunk_end_frame_lens,
        finished_texts_counter,
        end_of_text,
        eos_detection_method,
        current_step,
        batch_size,
    ):
        super()._check_eos_and_update_state(
            chunk_state,
            audio_codes_next,
            all_codes_next_argmax,
            chunk_end_dict,
            chunk_end_frame_lens,
            finished_texts_counter,
            end_of_text,
            eos_detection_method,
            current_step,
            batch_size,
        )
        consume = _on_frames.get()
        if consume is not None:
            start = current_step * self.frame_stacking_factor
            stop = chunk_end_frame_lens.get(0, start + audio_codes_next.shape[-1])
            consume(current_step, audio_codes_next[..., : max(0, stop - start)])

    def stream_tts(self, text: str, emit: Callable[[np.ndarray], None], cancelled: Event, **kwargs) -> None:
        """Deliver PCM blocks on the caller's worker thread. One utterance per call."""
        # Keep neighboring codes on both sides of each emitted block because
        # the offline waveform decoder can use future as well as past context.
        block, left, lookahead = 8, 12, 4  # codec frames
        pieces = []
        received = emitted = window_start = 0
        first_chunk = True
        hop = self.codec_model_samples_per_frame

        def consume(step, codes):
            nonlocal received, emitted, window_start, first_chunk, pieces
            if cancelled.is_set():
                raise InterruptedError("Magpie request cancelled")
            if step == 0 and received:
                first_chunk = False
            if not first_chunk or codes.shape[-1] == 0:
                return
            pieces.append(codes)
            received += codes.shape[-1]
            if received - emitted < block + lookahead:
                return
            window = torch.cat(pieces, dim=-1)
            lengths = window.new_tensor([window.shape[-1]])
            audio, _, _ = self._codec_helper.codes_to_audio(window, lengths)
            start = (emitted - window_start) * hop
            stop = start + block * hop
            emit(audio[0, start:stop].detach().cpu().numpy())
            emitted += block
            keep_from = max(0, emitted - left)
            pieces = [window[..., keep_from - window_start :]]
            window_start = keep_from

        token = _on_frames.set(consume)
        try:
            audio, lengths = self.do_tts(text, **kwargs)
            # The ordinary full decode supplies the withheld right edge, a
            # short final block, and any subsequent native text chunks.
            tail = audio[0, emitted * hop : int(lengths[0])]
            if tail.numel() and not cancelled.is_set():
                emit(tail.detach().cpu().numpy())
        finally:
            _on_frames.reset(token)
