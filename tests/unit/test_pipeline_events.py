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

"""Pipeline events for the client inspector: what the observer and the turn-taking service report."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from pipecat.audio.turn.base_turn_analyzer import EndOfTurnState
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    FunctionCallCancelFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.frameworks.rtvi import RTVIProcessor

from nemo_voice_agent.pipecat.processors.frameworks import pipeline_events
from nemo_voice_agent.pipecat.processors.frameworks.pipeline_events import (
    PipelineEventObserver,
    create_pipeline_info_action,
    registered_tool_names,
)
from nemo_voice_agent.pipecat.services.nemo.turn_taking import NeMoTurnTakingService


DOWN = FrameDirection.DOWNSTREAM


class _Rtvi(RTVIProcessor):
    """A real RTVI processor that records server messages and sends nothing else."""

    def __init__(self):
        super().__init__()
        self.sent = []
        self.push_transport_message = AsyncMock()

    async def send_server_message(self, payload):
        self.sent.append(payload)

    def events(self):
        return [message["event"] for message in self.sent]


def _observer(monkeypatch, **kwargs):
    """An observer with a clock that the test moves by hand."""
    clock = SimpleNamespace(now=10.0)
    monkeypatch.setattr(pipeline_events, "monotonic", lambda: clock.now)
    rtvi = _Rtvi()
    return PipelineEventObserver(rtvi, **kwargs), rtvi, clock


async def _push(observer, frame, clock=None, advance=1.0, direction=DOWN):
    if clock is not None:
        clock.now += advance
    await observer.on_push_frame(
        FramePushed(source=None, destination=None, frame=frame, direction=direction, timestamp=0)
    )


def test_a_user_turn_and_the_agent_reply_become_events(monkeypatch):
    async def run():
        observer, rtvi, clock = _observer(monkeypatch)
        observer.on_turn_taking_event({"event": "eot.check", "complete": True, "inference_ms": 12.0})
        observer.on_turn_taking_event({"event": "eot.endpoint", "source": "smart_turn_v3", "inference_ms": 12.0})
        await asyncio.sleep(0)  # the check is sent in a task
        for frame in [
            VADUserStartedSpeakingFrame(),
            UserStartedSpeakingFrame(),
            VADUserStoppedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
            BotStartedSpeakingFrame(),
            BotStoppedSpeakingFrame(),
        ]:
            await _push(observer, frame, clock)
        assert rtvi.events() == ["eot.check", "vad.start", "vad.stop", "eot.decision", "bot.start", "bot.stop"]
        assert all(message["type"] == "pipeline-event" for message in rtvi.sent)
        decision = rtvi.sent[3]
        assert decision["source"] == "smart_turn_v3"
        assert decision["inference_ms"] == 12.0
        assert decision["vad_stop_to_decision_ms"] == 1000  # one second after the VAD stop
        assert decision["t"] == 14.0  # the server clock, so that the client can place the event

    asyncio.run(run())


def test_a_decision_without_a_turn_taking_report_still_ends_the_turn(monkeypatch):
    """With ``turn_taking.type: speech_timeout`` no service reports where the decision came from."""

    async def run():
        observer, rtvi, clock = _observer(monkeypatch)
        await _push(observer, UserStartedSpeakingFrame(), clock)
        await _push(observer, UserStoppedSpeakingFrame(), clock)
        assert rtvi.events() == ["eot.decision"]
        assert rtvi.sent[0]["source"] == "end_of_turn"
        assert rtvi.sent[0]["vad_stop_to_decision_ms"] is None

    asyncio.run(run())


def test_a_turn_that_ends_before_its_vad_stop_reports_no_wait(monkeypatch):
    """The VAD stop of the previous turn must not count as the wait of this one."""

    async def run():
        observer, rtvi, clock = _observer(monkeypatch)
        for frame in [
            VADUserStartedSpeakingFrame(),
            UserStartedSpeakingFrame(),
            VADUserStoppedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
        ]:
            await _push(observer, frame, clock)
        clock.now += 25  # a long pause between the turns
        observer.on_turn_taking_event({"event": "eot.endpoint", "source": "asr_eou"})
        for frame in [VADUserStartedSpeakingFrame(), UserStartedSpeakingFrame(), UserStoppedSpeakingFrame()]:
            await _push(observer, frame, clock)
        first, second = [message for message in rtvi.sent if message["event"] == "eot.decision"]
        assert first["vad_stop_to_decision_ms"] == 1000
        assert second["source"] == "asr_eou"
        assert second["vad_stop_to_decision_ms"] is None

    asyncio.run(run())


def test_each_frame_is_reported_once(monkeypatch):
    async def run():
        observer, rtvi, clock = _observer(monkeypatch)
        frame = VADUserStartedSpeakingFrame()
        await _push(observer, frame, clock)
        await _push(observer, frame, clock)  # the next processor pushes the same frame
        await _push(observer, BotStartedSpeakingFrame(), clock)
        # The copies that travel upstream can arrive much later; they are not reported again.
        await _push(observer, BotStartedSpeakingFrame(), clock, advance=30, direction=FrameDirection.UPSTREAM)
        await _push(
            observer, FunctionCallInProgressFrame("tool_a", "call-1", {}), clock, direction=FrameDirection.UPSTREAM
        )
        await _push(observer, UserStoppedSpeakingFrame(), clock)  # no user turn is open
        assert rtvi.events() == ["vad.start", "bot.start"]

    asyncio.run(run())


def test_user_speech_over_the_agent_is_a_barge_in(monkeypatch):
    async def run():
        observer, rtvi, clock = _observer(monkeypatch)
        await _push(observer, UserStartedSpeakingFrame(), clock)
        await _push(observer, BotStartedSpeakingFrame(), clock)
        await _push(observer, UserStartedSpeakingFrame(), clock)
        await _push(observer, BotStoppedSpeakingFrame(), clock)
        await _push(observer, UserStartedSpeakingFrame(), clock)
        assert rtvi.events() == ["bot.start", "barge_in", "bot.stop"]

    asyncio.run(run())


def test_tool_calls_are_timed_and_shortened(monkeypatch):
    async def run():
        observer, rtvi, clock = _observer(monkeypatch, tool_details=lambda: {"browser": "headless"})
        arguments = {"action": "type", "target": "e3", "text": "x" * 5000, "count": 2}
        started = FunctionCallInProgressFrame("tool_browser", "call-1", arguments)
        await _push(observer, started, clock)
        await _push(observer, started, clock)  # the next processor pushes the same frame
        clock.now += 0.25
        await _push(
            observer, FunctionCallResultFrame("tool_browser", "call-1", arguments, {"page": "y" * 9000}), clock, 0
        )
        await _push(observer, FunctionCallInProgressFrame("tool_search", "call-2", "not a mapping"), clock)
        await _push(observer, FunctionCallResultFrame("tool_search", "call-2", {}, {"error": "z" * 900}), clock)
        await _push(observer, FunctionCallResultFrame("tool_search", "never-started", {}, "text"), clock)

        assert rtvi.events() == ["tool.start", "tool.end", "tool.start", "tool.end"]
        start, end, second_start, failed = rtvi.sent
        assert start["name"] == "tool_browser"
        assert start["arguments"]["action"] == "type"
        assert start["arguments"]["count"] == 2
        assert len(start["arguments"]["text"]) == 160  # a long value is cut, not sent whole
        assert end == {
            "type": "pipeline-event",
            "t": end["t"],
            "event": "tool.end",
            "id": "call-1",
            "name": "tool_browser",
            "ms": 1250,
            "ok": True,
            "browser": "headless",
        }  # no part of the result is sent
        assert second_start["arguments"] == {}
        assert failed["ok"] is False
        assert len(failed["error"]) == 160

    asyncio.run(run())


def test_a_failed_or_missing_result_is_not_a_success(monkeypatch):
    async def run():
        observer, rtvi, clock = _observer(monkeypatch)
        results = [
            {"success": False, "message": "Speed remains unchanged"},  # a tool that reports failure this way
            {"success": False},
            None,  # Pipecat sends no result when a call times out
            {"success": True, "message": "Speed set"},
            "plain text",
        ]
        for index, result in enumerate(results):
            await _push(observer, FunctionCallInProgressFrame("tool_a", f"call-{index}", {}), clock)
            await _push(observer, FunctionCallResultFrame("tool_a", f"call-{index}", {}, result), clock)
        ends = [message for message in rtvi.sent if message["event"] == "tool.end"]
        assert [end["ok"] for end in ends] == [False, False, False, True, True]
        assert ends[0]["error"] == "Speed remains unchanged"
        assert ends[1]["error"] == "the tool reported a failure"
        assert "timed out" in ends[2]["error"]
        assert "error" not in ends[3]

    asyncio.run(run())


def test_tool_names_cover_every_registered_tool():
    """Tools that a component such as the TTS service registers are part of the list."""

    def tool_get_city_weather():
        pass

    def tool_tts_set_speed():
        pass

    schema = SimpleNamespace(
        standard_tools=[tool_tts_set_speed, tool_get_city_weather, SimpleNamespace(name="tool_x")]
    )
    names = registered_tool_names(SimpleNamespace(tools=schema))
    assert names == ["tool_tts_set_speed", "tool_get_city_weather", "tool_x"]
    assert registered_tool_names(SimpleNamespace(tools=object())) == []  # no tools were set
    assert registered_tool_names(None) == []


def test_a_cancelled_tool_call_ends(monkeypatch):
    """An interruption cancels a running call; without an end, the client would show it running forever."""

    async def run():
        observer, rtvi, clock = _observer(monkeypatch)
        await _push(observer, FunctionCallInProgressFrame("tool_browser", "call-1", {"action": "back"}), clock)
        await _push(observer, FunctionCallCancelFrame("tool_browser", "call-1"), clock, advance=0.5)
        await _push(observer, FunctionCallCancelFrame("tool_browser", "unknown"), clock)
        assert rtvi.events() == ["tool.start", "tool.end"]
        assert rtvi.sent[1]["cancelled"] is True
        assert rtvi.sent[1]["ok"] is False
        assert rtvi.sent[1]["ms"] == 500

    asyncio.run(run())


def test_a_failing_send_or_detail_does_not_reach_the_pipeline(monkeypatch):
    async def run():
        observer, rtvi, clock = _observer(monkeypatch, tool_details=Mock(side_effect=RuntimeError("no browser")))
        await _push(observer, FunctionCallInProgressFrame("tool_a", "call-1", {}), clock)
        await _push(observer, FunctionCallResultFrame("tool_a", "call-1", {}, "done"), clock)
        assert rtvi.events() == ["tool.start", "tool.end"]
        rtvi.send_server_message = AsyncMock(side_effect=RuntimeError("client is gone"))
        await _push(observer, BotStartedSpeakingFrame(), clock)

    asyncio.run(run())


def test_reset_forgets_the_conversation(monkeypatch):
    async def run():
        observer, rtvi, clock = _observer(monkeypatch)
        observer.on_turn_taking_event({"event": "eot.endpoint", "source": "asr_eou"})
        await _push(observer, BotStartedSpeakingFrame(), clock)
        await _push(observer, FunctionCallInProgressFrame("tool_a", "call-1", {}), clock)
        observer.reset()
        await _push(observer, FunctionCallResultFrame("tool_a", "call-1", {}, "late"), clock)
        await _push(observer, UserStartedSpeakingFrame(), clock)
        await _push(observer, UserStoppedSpeakingFrame(), clock)
        assert rtvi.events() == ["bot.start", "tool.start", "eot.decision"]  # no tool.end and no barge-in
        assert rtvi.sent[-1]["source"] == "end_of_turn"

    asyncio.run(run())


def test_pipeline_info_tells_the_client_whether_to_show_the_inspector(monkeypatch):
    async def run():
        observer, _, clock = _observer(monkeypatch, info={"asr": "asr-model", "tools": ["tool_a"]})
        name, handler = create_pipeline_info_action(observer)
        assert name == "pipeline-info"
        assert await handler(None, {}) == {"enabled": True, "t": clock.now, "asr": "asr-model", "tools": ["tool_a"]}
        _, disabled = create_pipeline_info_action(None)
        assert await disabled(None, {}) == {"enabled": False}

    asyncio.run(run())


def _turn_taking(**kwargs):
    kwargs.setdefault("backchannel_phrases", ["mmhmm"])
    kwargs.setdefault("max_buffer_size", 100)
    kwargs.setdefault("bot_stop_delay", 0)
    service = NeMoTurnTakingService(**kwargs)
    service.pushed = []

    async def push(frame, direction=None):
        service.pushed.append(frame)

    service.push_frame = push
    return service


def test_turn_taking_reports_an_ignored_backchannel():
    async def run():
        events = []

        service = _turn_taking(event_callback=events.append)
        await service.process_frame(BotStartedSpeakingFrame(), DOWN)
        await service.process_frame(VADUserStartedSpeakingFrame(), DOWN)
        await service.process_frame(InterimTranscriptionFrame("Mm-hmm.", "", "now"), DOWN)
        await service.process_frame(VADUserStoppedSpeakingFrame(), DOWN)
        assert events == [{"event": "backchannel.ignored", "text": "mmhmm"}]

    asyncio.run(run())


def test_turn_taking_reports_the_end_of_turn_check_and_its_source():
    async def run():
        events = []

        metrics = SimpleNamespace(e2e_processing_time_ms=17.5)
        analyzer = Mock(analyze_end_of_turn=AsyncMock(return_value=(EndOfTurnState.COMPLETE, metrics)))
        service = _turn_taking(turn_analyzer=analyzer, user_speech_timeout=0.03, event_callback=events.append)
        pending = asyncio.Queue()
        service.queue_frame = lambda frame, direction: pending.put(frame)
        await service.process_frame(VADUserStartedSpeakingFrame(), DOWN)
        await service.process_frame(InterimTranscriptionFrame("hello", "", "now"), DOWN)
        await service.process_frame(VADUserStoppedSpeakingFrame(), DOWN)
        await service.process_frame(await asyncio.wait_for(pending.get(), 1), DOWN)
        assert events == [
            {"event": "eot.check", "complete": True, "inference_ms": 17.5},
            {"event": "eot.endpoint", "source": "smart_turn_v3", "inference_ms": 17.5},
        ]

    asyncio.run(run())


def test_turn_taking_without_a_listener_and_with_a_failing_one():
    async def run():
        quiet = _turn_taking()
        quiet._emit("eot.check", complete=True)  # no listener: nothing to do

        service = _turn_taking(event_callback=Mock(side_effect=RuntimeError("listener failed")))
        await service.process_frame(BotStartedSpeakingFrame(), DOWN)
        await service.process_frame(VADUserStartedSpeakingFrame(), DOWN)
        await service.process_frame(InterimTranscriptionFrame("mmhmm", "", "now"), DOWN)
        await service.process_frame(VADUserStoppedSpeakingFrame(), DOWN)
        service.event_callback.assert_called_once()
        assert [frame.text for frame in service.pushed if isinstance(frame, TranscriptionFrame)] == ["(mmhmm)"]

    asyncio.run(run())


def test_the_observer_listener_outside_a_running_loop(monkeypatch):
    observer, rtvi, _ = _observer(monkeypatch)
    observer.on_turn_taking_event({"event": "eot.check", "complete": True})
    assert rtvi.sent == []
