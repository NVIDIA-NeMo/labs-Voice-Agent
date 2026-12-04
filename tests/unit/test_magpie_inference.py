# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Magpie inference settings must apply to warmup and background generation."""

import asyncio
import importlib.util
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from nemo.collections.tts.models import MagpieTTSModel

from nemo_voice_agent.pipecat.services.nemo.tts import MagpieTTSService, get_tts_service_from_config


_spec = importlib.util.spec_from_file_location(
    "benchmark_magpie_tts", Path(__file__).resolve().parents[2] / "scripts" / "benchmark_magpie_tts.py"
)
_benchmark = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_benchmark)
split_text = _benchmark.split_text
summarize = _benchmark.summarize


@pytest.mark.parametrize(
    "checkpoint,override,expected",
    [(False, None, False), (True, None, True), (False, True, True), (True, False, False)],
)
def test_cache_setting_is_applied_before_warmup(monkeypatch, checkpoint, override, expected):
    calls = []
    model = SimpleNamespace(use_kv_cache_for_inference=checkpoint, eval=lambda: None)

    def synthesize(text, **kwargs):
        calls.append((model.use_kv_cache_for_inference, kwargs))
        return torch.tensor([[0.25, -0.25, 0.9]]), torch.tensor([2])

    model.do_tts = synthesize
    monkeypatch.setattr(MagpieTTSModel, "from_pretrained", lambda *args, **kwargs: model)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    service = MagpieTTSService(device="cpu", use_kv_cache=override, language="es", speaker="Aria", apply_TN=True)
    audio = list(service._generate_audio("Hola"))
    assert [cache for cache, _ in calls] == [expected, expected]
    assert all(kwargs == {"language": "es", "speaker_index": 0, "apply_TN": True} for _, kwargs in calls)
    np.testing.assert_array_equal(audio[0], np.array([0.25, -0.25], dtype=np.float32))


@pytest.mark.parametrize("has_local_transformer", [False, True])
def test_compiled_modules_are_warmed_and_used_in_the_worker_thread(monkeypatch, has_local_transformer):
    calls = []
    model = SimpleNamespace(use_kv_cache_for_inference=False, eval=lambda: None)
    model.decoder = SimpleNamespace(forward=lambda: None)
    if has_local_transformer:
        model.local_transformer = SimpleNamespace(forward=lambda: None)

    def compile_forward(function, **kwargs):
        assert kwargs == {"dynamic": True, "options": {"triton.cudagraphs": False}}

        def compiled():
            calls.append("compiled")
            return function()

        return compiled

    def synthesize(text, **kwargs):
        model.decoder.forward()
        if has_local_transformer:
            model.local_transformer.forward()
        return torch.tensor([[0.25]]), torch.tensor([1])

    model.do_tts = synthesize
    monkeypatch.setattr(torch, "compile", compile_forward)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(MagpieTTSModel, "restore_from", lambda *args, **kwargs: model)
    service = MagpieTTSService(model="test.nemo", compile_model=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        audio = pool.submit(lambda: list(service._generate_audio("Hello"))).result()
    assert calls == ["compiled"] * (4 if has_local_transformer else 2)
    assert audio[0].dtype == np.float32


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"stream_opening": "false"}, "stream_opening"),
        ({"compile_model": "false"}, "compile_model"),
        ({"compile_model": True, "device": "cpu"}, "CUDA"),
        ({"use_kv_cache": "false"}, "use_kv_cache"),
    ],
)
def test_invalid_inference_settings_fail_before_loading(kwargs, message):
    with pytest.raises(ValueError, match=message):
        MagpieTTSService(**kwargs)


def test_factory_forwards_magpie_inference_settings(monkeypatch):
    monkeypatch.setattr("nemo_voice_agent.pipecat.services.nemo.tts.MagpieTTSService", lambda **kwargs: kwargs)
    config = {"type": "nemo", "model": "magpie", "use_kv_cache": True, "compile_model": True, "stream_opening": True}
    result = get_tts_service_from_config(config)
    assert result["use_kv_cache"] is True
    assert result["compile_model"] is True
    assert result["stream_opening"] is True


def test_benchmark_segmentation_preserves_text_and_numeric_punctuation():
    text = "The total is 3.14 dollars, including tax, and delivery is free. Thank you!"
    whole = asyncio.run(split_text(text, "whole"))
    clause = asyncio.run(split_text(text, "clause"))
    sentence = asyncio.run(split_text(text, "sentence"))
    first_clause = asyncio.run(split_text(text, "first-clause"))
    assert whole == [text]
    assert len(clause) > len(first_clause) > len(sentence)
    for segments in [clause, sentence, first_clause]:
        assert "".join(segments) == text
        assert "3.14" in segments[0]


def test_benchmark_real_time_factor_is_weighted_by_audio_duration():
    rows = [
        {"first_chunk_ms": 100, "total_ms": 200, "audio_ms": 1000, "peak_allocated_mib": 10},
        {"first_chunk_ms": 300, "total_ms": 600, "audio_ms": 1000, "peak_allocated_mib": 20},
    ]
    summary = summarize(rows)
    assert summary["real_time_factor"] == 0.4
    assert summary["first_chunk_ms_p50"] == 200
    assert summary["peak_allocated_mib"] == 20


def test_synchronous_benchmark_uses_constructor_rate_before_pipeline_start():
    service = SimpleNamespace(
        _device="cpu",
        _init_sample_rate=16000,
        sample_rate=0,
        _generate_audio=lambda text: iter([np.zeros(1600, dtype=np.float32)]),
    )
    row, audio = _benchmark.measure(service, ["Hello"], seed=1)
    assert row["audio_ms"] == 100
    assert audio.size == 1600


def test_only_first_spoken_segment_of_each_turn_uses_streaming():
    service = MagpieTTSService.__new__(MagpieTTSService)
    service._stream_opening = True
    service._last_stream_context = None
    service._turn_context_id = "turn1"
    assert service._select_synthesizer("sentence1") == service._synthesize_opening
    assert service._select_synthesizer("sentence2") == service._synthesize
    service._turn_context_id = "turn2"
    assert service._select_synthesizer("sentence3") == service._synthesize_opening


def test_streaming_codec_windows_preserve_samples_eos_and_native_chunk_tail():
    from threading import Event

    from nemo_voice_agent.pipecat.services.nemo.streaming_magpie import StreamingMagpieTTSModel

    # Codec assigns one distinct sample to each frame. Exercise sliding windows,
    # an EOS inside a stacked step, and final full decode after a native text split.
    model = StreamingMagpieTTSModel.__new__(StreamingMagpieTTSModel)
    torch.nn.Module.__init__(model)
    model.codec_model_samples_per_frame = 1
    model.frame_stacking_factor = 2
    model.detect_eos = lambda codes, *_: 1 if codes[0, -1].item() == 41 else float("inf")
    model.inference_parameters = SimpleNamespace(forceful_chunk_end_threshold=10)
    sizes = []

    def decode(codes, lens):
        sizes.append(int(lens[0]))
        return codes[:, 0].float(), lens, codes

    model._codec_helper = SimpleNamespace(codes_to_audio=decode)

    def synthesize(text, **kwargs):
        for base, steps in [(0, 21), (41, 4)]:
            state = SimpleNamespace(end_indices={}, overall_idx=0)
            ends, lengths = {}, {}
            for step in range(steps):
                codes = torch.arange(base + step * 2, base + step * 2 + 2).reshape(1, 1, 2)
                model._check_eos_and_update_state(state, codes, codes, ends, lengths, {}, [base > 0], None, step, 1)
        return torch.arange(49).float()[None, :], torch.tensor([49])

    model.do_tts = synthesize
    actual = []
    model.stream_tts("sample", actual.append, Event())
    assert len(actual) > 2
    assert max(sizes) <= 24
    np.testing.assert_array_equal(np.concatenate(actual), np.arange(49))
    cancelled = Event()
    cancelled.set()
    with pytest.raises(InterruptedError):
        model.stream_tts("cancelled", actual.append, cancelled)
    # A normal synthesis after cancellation does not invoke the former callback.
    model.do_tts("ordinary")


def test_benchmark_streaming_measures_first_pcm_and_only_streams_the_opening():
    calls = []

    def opening(text, emit, cancelled):
        calls.append(text)
        emit(np.ones(80, dtype=np.float32))
        emit(np.zeros(80, dtype=np.float32))

    service = SimpleNamespace(
        _device="cpu",
        _init_sample_rate=16000,
        _synthesize_opening=opening,
        _generate_audio=lambda text: iter([np.zeros(160, dtype=np.float32)]),
    )
    row, audio = _benchmark.measure(service, ["First.", "Second."], seed=1, stream_opening=True)
    assert calls == ["First."]
    assert row["first_chunk_ms"] <= row["total_ms"]
    assert row["estimated_playback_gap_ms"] >= 0
    assert row["audio_ms"] == 20
    assert audio.size == 320
