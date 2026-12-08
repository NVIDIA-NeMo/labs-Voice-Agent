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

"""``_bot_speaking`` must stay True across the sentence boundaries of one bot reply.

pipecat emits ``BotStoppedSpeakingFrame`` followed right away by ``BotStartedSpeakingFrame`` between TTS sentences.
The stop starts the ``bot_stop_delay`` timer; the next start has to cancel it, otherwise the flag drops to False
while the bot is still talking and backchannels from then on interrupt the bot.
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pipecat.audio.turn.base_turn_analyzer import EndOfTurnState
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    TextFrame,
    TranscriptionFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.transcriptions.language import Language

from nemo_voice_agent.pipecat.services.nemo import turn_taking as turn_taking_module
from nemo_voice_agent.pipecat.services.nemo.turn_taking import NeMoTurnTakingService


DOWN = FrameDirection.DOWNSTREAM


def _service(monkeypatch, **kwargs):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(turn_taking_module, "time", SimpleNamespace(time=lambda: clock.now))
    kwargs.setdefault("backchannel_phrases", ["mmhmm"])
    kwargs.setdefault("max_buffer_size", 100)  # no interim frames
    kwargs.setdefault("bot_stop_delay", 0.5)
    service = NeMoTurnTakingService(**kwargs)
    service.pushed = []

    async def push(frame, direction=None):
        service.pushed.append((frame, direction))

    service.push_frame = push
    return service, clock


def _process(service, frame):
    asyncio.run(service.process_frame(frame, DOWN))


@pytest.mark.parametrize("decision", [EndOfTurnState.COMPLETE, EndOfTurnState.INCOMPLETE])
def test_smart_turn_endpoint(monkeypatch, decision):
    async def run():
        metrics = SimpleNamespace(e2e_processing_time_ms=17.5)
        analyzer = Mock(analyze_end_of_turn=AsyncMock(return_value=(decision, metrics)))
        service, _ = _service(monkeypatch, turn_analyzer=analyzer, user_speech_timeout=0.03)
        logs = Mock()
        monkeypatch.setattr(turn_taking_module.logger, "info", logs)
        monkeypatch.setattr(turn_taking_module, "monotonic", iter([1, 1.2, 1.25]).__next__)
        pending = asyncio.Queue()
        service.queue_frame = lambda frame, direction: pending.put(frame)
        await service.process_frame(VADUserStartedSpeakingFrame(), DOWN)
        await service.process_frame(InterimTranscriptionFrame("hello", "", "now"), DOWN)
        start = asyncio.get_running_loop().time()
        await service.process_frame(VADUserStoppedSpeakingFrame(), DOWN)
        assert not any(isinstance(f, UserStoppedSpeakingFrame) for f, _ in service.pushed)
        endpoint = await asyncio.wait_for(pending.get(), 1)
        if decision == EndOfTurnState.INCOMPLETE:
            assert asyncio.get_running_loop().time() - start >= 0.03
        await service.process_frame(endpoint, DOWN)
        assert [f.text for f, _ in service.pushed if isinstance(f, TranscriptionFrame)] == ["hello"]
        assert sum(isinstance(f, UserStoppedSpeakingFrame) for f, _ in service.pushed) == 1
        logs.assert_called_once()
        assert json.loads(logs.call_args.args[1]) == {
            "source": "smart_turn_v3" if decision == EndOfTurnState.COMPLETE else "silence_timeout",
            "inference_ms": 17.5,
            "vad_stop_to_decision_ms": 50,
            "last_asr_text_to_decision_ms": 250,
        }

    asyncio.run(run())


def test_smart_turn_resume_and_eou_invalidate_old_endpoint(monkeypatch):
    async def run():
        analyzer = Mock(analyze_end_of_turn=AsyncMock(return_value=(EndOfTurnState.COMPLETE, None)))
        service, _ = _service(monkeypatch, turn_analyzer=analyzer)
        logs = Mock()
        monkeypatch.setattr(turn_taking_module.logger, "info", logs)
        monkeypatch.setattr(turn_taking_module, "monotonic", iter([1, 2, 3, 4, 5, 6, 7]).__next__)
        pending = asyncio.Queue()
        service.queue_frame = lambda frame, direction: pending.put(frame)
        for word in ["hello", " again"]:
            await service.process_frame(VADUserStartedSpeakingFrame(), DOWN)
            await service.process_frame(InterimTranscriptionFrame(word, "", "now"), DOWN)
            await service.process_frame(VADUserStoppedSpeakingFrame(), DOWN)
            endpoint = await asyncio.wait_for(pending.get(), 1)
            if word == "hello":
                first_endpoint = endpoint
        await service.process_frame(first_endpoint, DOWN)
        await service.process_frame(InterimTranscriptionFrame("<EOU>", "", "now"), DOWN)
        await service.process_frame(endpoint, DOWN)
        assert [f.text for f, _ in service.pushed if isinstance(f, TranscriptionFrame)] == ["hello again"]
        logs.assert_called_once()
        assert json.loads(logs.call_args.args[1]) == {
            "source": "asr_eou",
            "inference_ms": None,
            "vad_stop_to_decision_ms": 2000,
            "last_asr_text_to_decision_ms": 3000,
        }
        assert sum(isinstance(f, UserStoppedSpeakingFrame) for f, _ in service.pushed) == 1

    asyncio.run(run())


def _sentence_boundary(service):
    _process(service, BotStoppedSpeakingFrame())
    _process(service, BotStartedSpeakingFrame())


def test_asr_endpoint_before_vad_stop_excludes_backchannel_and_marker(monkeypatch):
    service, _ = _service(monkeypatch, turn_analyzer=Mock(), bot_stop_delay=0)
    logs = Mock()
    monkeypatch.setattr(turn_taking_module.logger, "info", logs)
    monkeypatch.setattr(turn_taking_module, "monotonic", iter([1.0, 1.5, 1.75]).__next__)
    _process(service, BotStartedSpeakingFrame())
    _process(service, VADUserStartedSpeakingFrame())
    _process(service, InterimTranscriptionFrame("mmhmm<EOU>", "", "now"))
    logs.assert_not_called()
    _process(service, BotStoppedSpeakingFrame())
    _process(service, InterimTranscriptionFrame("hello", "", "now"))
    _process(service, InterimTranscriptionFrame("<EOU>", "", "now"))
    logs.assert_called_once()
    assert json.loads(logs.call_args.args[1]) == {
        "source": "asr_eou",
        "inference_ms": None,
        "vad_stop_to_decision_ms": None,
        "last_asr_text_to_decision_ms": 250.0,
    }


def test_bot_speaking_survives_sentence_boundary(monkeypatch):
    service, clock = _service(monkeypatch)
    _process(service, BotStartedSpeakingFrame())
    clock.now += 1.2
    _sentence_boundary(service)
    clock.now += 0.6  # longer than bot_stop_delay, still inside the second sentence
    _process(service, TextFrame("any frame"))

    assert service._bot_speaking is True


def test_bot_speaking_turns_false_after_real_stop(monkeypatch):
    service, clock = _service(monkeypatch)
    _process(service, BotStartedSpeakingFrame())
    clock.now += 1.2
    _process(service, BotStoppedSpeakingFrame())
    clock.now += 0.6
    _process(service, TextFrame("any frame"))

    assert service._bot_speaking is False


def test_backchannel_in_second_sentence_does_not_interrupt(monkeypatch):
    service, clock = _service(monkeypatch)
    _process(service, BotStartedSpeakingFrame())
    clock.now += 1.2
    _sentence_boundary(service)
    clock.now += 0.6
    asyncio.run(service._handle_vad_user_started_speaking(VADUserStartedSpeakingFrame(), DOWN))
    service.pushed.clear()
    for text in [" mmhmm", "<EOU>"]:
        frame = InterimTranscriptionFrame(text, "", "now", Language.EN_US, result={"text": text})
        _process(service, frame)

    frames = [frame for frame, _ in service.pushed]
    assert not any(isinstance(frame, InterruptionFrame) for frame in frames)
    transcripts = [
        (frame.text, direction) for frame, direction in service.pushed if isinstance(frame, TranscriptionFrame)
    ]
    assert transcripts == [("(mmhmm)", FrameDirection.UPSTREAM)]


@pytest.mark.parametrize("bot_stop_delay", [None, 0.0])
def test_no_bot_stop_delay_stops_bot_right_away(monkeypatch, bot_stop_delay):
    """``bot_stop_delay: null`` means no delay, like ``0``. It used to raise ``TypeError`` on every later frame."""
    service, clock = _service(monkeypatch, bot_stop_delay=bot_stop_delay)
    _process(service, BotStartedSpeakingFrame())
    clock.now += 1.2
    _process(service, BotStoppedSpeakingFrame())

    assert service._bot_speaking is False

    clock.now += 0.1
    _process(service, TextFrame("next frame"))

    assert service._bot_speaking is False
    assert [frame.text for frame, _ in service.pushed] == ["next frame"]


@pytest.mark.parametrize("bot_stop_delay", [None, 0.0])
def test_no_bot_stop_delay_keeps_bot_speaking_across_sentence_boundary(monkeypatch, bot_stop_delay):
    service, clock = _service(monkeypatch, bot_stop_delay=bot_stop_delay)
    _process(service, BotStartedSpeakingFrame())
    clock.now += 1.2
    _sentence_boundary(service)
    clock.now += 0.6
    _process(service, TextFrame("any frame"))

    assert service._bot_speaking is True
