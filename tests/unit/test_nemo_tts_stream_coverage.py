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

"""Unit coverage for BaseNemoTTSService request and audio streaming."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from pipecat.frames.frames import ErrorFrame, TTSAudioRawFrame, TTSStartedFrame, TTSStoppedFrame

from nemo_voice_agent.pipecat.processors.frameworks.rtvi_actions import TaskRef, create_reset_context_action
from nemo_voice_agent.pipecat.services.nemo.tts import BaseNemoTTSService
from nemo_voice_agent.pipecat.utils.text.markdown import strip_markdown_for_tts


async def _collect(generator):
    return [frame async for frame in generator]


class _Queue:
    def __init__(self, error=None):
        self.error = error

    async def put(self, request):
        if self.error:
            raise self.error
        await asyncio.to_thread(request)


def _service(outcome, **kwargs):
    service = BaseNemoTTSService.__new__(BaseNemoTTSService)
    service._name = "test-tts"
    service._think_tokens = kwargs.get("think_tokens")
    service._have_seen_think_tokens = False
    service._ignore_strings = kwargs.get("ignore_strings")
    service._audio_logger = kwargs.get("audio_logger")
    service._model_name = "fake"
    service._sample_rate = 16000
    service._chunk_size = 4
    service._tts_queue = _Queue(kwargs.get("queue_error"))

    def generate(text):
        status, data = outcome
        if status == "error":
            raise data
        if data is None:
            raise ValueError("no audio returned")
        if isinstance(data, list):
            yield from data
        else:
            yield data

    service._generate_audio = generate

    async def noop(*args, **kw):
        return None

    service.start_ttfb_metrics = service.stop_ttfb_metrics = service.start_tts_usage_metrics = noop
    return service


def test_run_tts_streams_list_chunks_and_logs_audio():
    logger = SimpleNamespace(first_audio_timestamp=None, turns=[], logs=[])
    logger.increment_turn_index = lambda speaker: logger.turns.append(speaker)
    logger.get_time_from_start_of_session = lambda: 0.5
    logger.log_agent_audio = lambda **kwargs: logger.logs.append(kwargs)
    chunks = [np.array([0.5, -0.5], dtype=np.float32), b"\x01\x00" * 3, None]
    service = _service(("success", chunks), audio_logger=logger)
    frames = asyncio.run(_collect(service.run_tts("hello", "ctx")))
    assert isinstance(frames[0], TTSStartedFrame)
    assert isinstance(frames[-1], TTSStoppedFrame)
    assert sum(isinstance(frame, TTSAudioRawFrame) for frame in frames) >= 2
    assert logger.turns == ["agent"] and logger.logs[0]["text"] == "hello"


@pytest.mark.parametrize(
    ("source", "spoken"),
    [
        ("## Choices\n- **Soup**\n- _Salad_", "Choices\nSoup\nSalad"),
        ("1. See [the **menu**](https://example.com).\n2. ![Logo](logo.png)", "1. See the menu.\n2. Logo"),
        ("> Run `order_id`.\n\n```python\nprint(3 * 4)\n```", "Run order_id.\nprint(3 * 4)"),
        ("July 4th, 1776. It cost $1,234.56.", "July 4th, 1776. It cost $1,234.56."),
        ("1776.", "1776."),
        ("C# and order_id: 2 * 3 < 7.", "C# and order_id: 2 * 3 < 7."),
    ],
)
def test_strip_markdown_for_tts(source, spoken):
    assert strip_markdown_for_tts(source) == spoken


def test_run_tts_cleans_model_input_and_skips_formatting_only_segments():
    service = _service(None, think_tokens=["<think>", "</think>"], ignore_strings={"<unk>"})
    service._generate_audio = Mock(return_value=[b"\x01\x00"])
    assert asyncio.run(_collect(service.run_tts("---", "ctx"))) == [None]
    text = "<think>private</think>Read **this** <unk>[`file_name`](doc.md)."
    frames = asyncio.run(_collect(service.run_tts(text, "ctx")))
    service._generate_audio.assert_called_once_with("Read this file_name.")
    assert any(isinstance(frame, TTSAudioRawFrame) for frame in frames)


def test_run_tts_single_audio_errors_and_empty_results():
    single = _service(("success", np.array([1, 2], dtype=np.int32)))
    frames = asyncio.run(_collect(single.run_tts("single", "ctx")))
    assert any(isinstance(frame, TTSAudioRawFrame) for frame in frames)
    failed = _service(("error", RuntimeError("generation failed")))
    assert any(isinstance(frame, ErrorFrame) for frame in asyncio.run(_collect(failed.run_tts("bad", "ctx"))))
    empty = _service(("success", None))
    assert any(isinstance(frame, ErrorFrame) for frame in asyncio.run(_collect(empty.run_tts("empty", "ctx"))))
    broken = _service(None, queue_error=RuntimeError("queue failed"))
    assert any(isinstance(frame, ErrorFrame) for frame in asyncio.run(_collect(broken.run_tts("broken", "ctx"))))


def test_think_tokens_special_strings_and_byte_conversion():
    service = _service(("success", b"\x00\x00"), think_tokens=["<think>", "</think>"], ignore_strings={"DROP"})
    assert service._handle_think_tokens("before<think>secret") == "before"
    assert service._handle_think_tokens("still thinking") is None
    assert service._handle_think_tokens("done</think>answer") == "answer"
    assert service._handle_think_tokens("<think>x</think>visible") == "visible"
    assert service._handle_think_tokens("plain") == "plain"
    assert service._drop_special_tokens("aDROPb") == "ab"
    assert service._convert_to_bytes(bytearray(b"x")) == b"x"
    assert service._convert_to_bytes(np.array([1.0, -1.0]))
    assert service._convert_to_bytes(np.array([1, 2], dtype=np.int32))
    assert service._convert_to_bytes(memoryview(b"z")) == b"z"
    frames = asyncio.run(_collect(service.run_tts("<think>hidden", "ctx")))
    assert frames == [None]


def test_first_pcm_arrives_while_worker_is_active_and_close_cancels_request():
    async def run():
        service = _service(None)
        jobs = service._tts_queue = asyncio.Queue()
        stopped = asyncio.Event()
        loop = asyncio.get_running_loop()

        def synthesize(text, emit, cancelled):
            emit(b"\x01\x00")
            assert cancelled.wait(timeout=5)
            loop.call_soon_threadsafe(stopped.set)

        service._synthesize = synthesize
        stream = service.run_tts("hello", "ctx")
        assert isinstance(await anext(stream), TTSStartedFrame)
        first = asyncio.create_task(anext(stream))
        job = await asyncio.wait_for(jobs.get(), timeout=2)
        worker = asyncio.create_task(asyncio.to_thread(job))
        frame = await asyncio.wait_for(first, timeout=2)
        assert frame.audio == b"\x01\x00" and frame.context_id == "ctx"
        assert not worker.done()
        await stream.aclose()
        await asyncio.wait_for(worker, timeout=2)
        assert stopped.is_set()

    asyncio.run(run())


def test_context_reset_while_tts_worker_is_idle_allows_next_response():
    async def run():
        waiting = asyncio.Event()

        class WorkerQueue(asyncio.Queue):
            async def get(self):
                waiting.set()
                return await super().get()

        audio = b"\x01\x00"
        service = _service(("success", audio))
        jobs = service._tts_queue = WorkerQueue()
        service._text_aggregator = SimpleNamespace(reset=AsyncMock())
        loop = asyncio.get_running_loop()
        service.get_event_loop = lambda: loop
        aggregator = SimpleNamespace(reset=AsyncMock(), set_messages=Mock())
        _, reset = create_reset_context_action(TaskRef(), aggregator, aggregator, [], [service])
        worker = asyncio.create_task(service._processing_task_handler())
        try:
            await asyncio.wait_for(waiting.wait(), timeout=2)
            assert await reset(None, {})
            frames = await asyncio.wait_for(_collect(service.run_tts("Hello again", "new-turn")), timeout=2)
            assert [frame.audio for frame in frames if isinstance(frame, TTSAudioRawFrame)] == [audio]
            assert isinstance(frames[-1], TTSStoppedFrame)
            service._text_aggregator.reset.assert_awaited_once()
        finally:
            await jobs.put(None)
            await asyncio.wait_for(worker, timeout=2)

    asyncio.run(run())
