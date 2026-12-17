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

"""Report what the pipeline is doing to the client, so that a page can draw it.

Every event is one RTVI ``server-message``::

    {"type": "pipeline-event", "event": "<name>", "t": <server monotonic seconds>, ...}

The observer watches frames and never changes them. Decisions of ``NeMoTurnTakingService``
that are not visible as frames (end-of-turn checks, ignored backchannels) arrive through its
``event_callback``, which is bound to :meth:`PipelineEventObserver.on_turn_taking_event`.
"""

import asyncio
import json
from collections import OrderedDict
from time import monotonic
from typing import Any, Callable

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    FunctionCallCancelFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.frameworks.rtvi import RTVIProcessor


PIPELINE_EVENT_TYPE = "pipeline-event"
PIPELINE_INFO_REQUEST = "pipeline-info"

# A tool result can hold a whole web page; events carry only this many characters of it.
_TEXT_LIMIT = 160


def _short(value: Any, limit: int = _TEXT_LIMIT) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _short_arguments(arguments: Any) -> dict:
    if not isinstance(arguments, dict):
        return {}
    return {
        str(key): value if isinstance(value, (int, float, bool)) else _short(value) for key, value in arguments.items()
    }


class PipelineEventObserver(BaseObserver):
    """Send VAD, end-of-turn, tool call, and agent audio events to the client.

    Args:
        rtvi: Processor that sends the events.
        info: Description of the pipeline, returned to the client by the ``pipeline-info``
            request (refer to :func:`create_pipeline_info_action`).
        tool_details: Optional callable that returns extra fields for every ``tool.end`` event,
            for example which browser the tools drive.
    """

    def __init__(
        self,
        rtvi: RTVIProcessor,
        *,
        info: dict | None = None,
        tool_details: Callable[[], dict] | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._rtvi = rtvi
        self._info = info or {}
        self._tool_details = tool_details
        self._seen: OrderedDict[int, None] = OrderedDict()
        self._tools: dict[str, float] = {}
        self._bot_speaking = False
        self._user_turn_open = False
        self._vad_stop_at: float | None = None
        self._endpoint: dict = {}
        self._tasks: set[asyncio.Task] = set()

    @property
    def info(self) -> dict:
        """Description of the pipeline, with the server clock that the events use."""
        return {"enabled": True, "t": monotonic(), **self._info}

    def reset(self) -> None:
        """Forget the conversation. Called with the other services on a context reset."""
        self._seen.clear()
        self._tools.clear()
        self._bot_speaking = False
        self._user_turn_open = False
        self._vad_stop_at = None
        self._endpoint = {}

    async def emit(self, event: dict) -> None:
        """Send one event. A failure is logged and never reaches the pipeline."""
        payload = {"type": PIPELINE_EVENT_TYPE, "t": monotonic(), **event}
        try:
            await self._rtvi.send_server_message(payload)
        except Exception as exc:
            logger.debug(f"Pipeline event not sent: {exc}")

    def on_turn_taking_event(self, event: dict) -> None:
        """``event_callback`` of ``NeMoTurnTakingService``. Returns at once; sending happens in a task."""
        if event.get("event") == "eot.endpoint":
            # Where the end-of-turn decision came from. The decision itself is reported when the
            # UserStoppedSpeakingFrame that follows is seen.
            self._endpoint = {key: value for key, value in event.items() if key != "event"}
            return
        try:
            task = asyncio.get_running_loop().create_task(self.emit(event))
        except RuntimeError:
            return  # no running loop
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _first_time(self, frame_id: int) -> bool:
        """An observer sees a frame once for every processor that pushes it; report it once."""
        if frame_id in self._seen:
            return False
        self._seen[frame_id] = None
        if len(self._seen) > 4096:
            self._seen.popitem(last=False)
        return True

    async def on_push_frame(self, data: FramePushed):
        # Speaking and function call frames are broadcast in both directions as separate frames.
        # Only the downstream copy counts: the upstream copy can wait in a processor queue and
        # arrive seconds later.
        if data.direction != FrameDirection.DOWNSTREAM:
            return
        frame = data.frame
        if isinstance(frame, VADUserStartedSpeakingFrame):
            if self._first_time(frame.id):
                await self.emit({"event": "vad.start"})
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            if self._first_time(frame.id):
                self._vad_stop_at = monotonic()
                await self.emit({"event": "vad.stop"})
        elif isinstance(frame, UserStartedSpeakingFrame):
            if self._first_time(frame.id):
                self._user_turn_open = True
                if self._bot_speaking:
                    await self.emit({"event": "barge_in"})
        elif isinstance(frame, UserStoppedSpeakingFrame):
            if self._first_time(frame.id) and self._user_turn_open:
                self._user_turn_open = False
                now = monotonic()
                waited = round((now - self._vad_stop_at) * 1000) if self._vad_stop_at is not None else None
                endpoint, self._endpoint = self._endpoint, {}
                await self.emit(
                    {
                        "event": "eot.decision",
                        "source": endpoint.get("source", "end_of_turn"),
                        "inference_ms": endpoint.get("inference_ms"),
                        "vad_stop_to_decision_ms": waited,
                    }
                )
        elif isinstance(frame, BotStartedSpeakingFrame):
            if self._first_time(frame.id):
                self._bot_speaking = True
                await self.emit({"event": "bot.start"})
        elif isinstance(frame, BotStoppedSpeakingFrame):
            if self._first_time(frame.id):
                self._bot_speaking = False
                await self.emit({"event": "bot.stop"})
        elif isinstance(frame, FunctionCallInProgressFrame):
            if self._first_time(frame.id) and frame.tool_call_id not in self._tools:
                self._tools[frame.tool_call_id] = monotonic()
                await self.emit(
                    {
                        "event": "tool.start",
                        "id": frame.tool_call_id,
                        "name": frame.function_name,
                        "arguments": _short_arguments(frame.arguments),
                    }
                )
        elif isinstance(frame, FunctionCallCancelFrame):
            # An interruption cancelled the call, so no result follows.
            started = self._tools.pop(frame.tool_call_id, None)
            if started is not None:
                await self.emit(
                    {
                        "event": "tool.end",
                        "id": frame.tool_call_id,
                        "name": frame.function_name,
                        "ms": round((monotonic() - started) * 1000),
                        "ok": False,
                        "cancelled": True,
                    }
                )
        elif isinstance(frame, FunctionCallResultFrame):
            started = self._tools.pop(frame.tool_call_id, None)
            if started is None:
                return
            result = frame.result
            error = result.get("error") if isinstance(result, dict) else None
            event = {
                "event": "tool.end",
                "id": frame.tool_call_id,
                "name": frame.function_name,
                "ms": round((monotonic() - started) * 1000),
                "ok": not error,
            }
            if error:
                event["error"] = _short(error)
            if self._tool_details is not None:
                try:
                    event.update(self._tool_details() or {})
                except Exception as exc:
                    logger.debug(f"Tool details not available: {exc}")
            await self.emit(event)


def create_pipeline_info_action(observer: PipelineEventObserver | None):
    """Build the ``pipeline-info`` client-message handler.

    The client asks once after it connects. With an observer, the reply describes the
    pipeline and the client shows the inspector. Without one, the reply is
    ``{"enabled": false}`` and the client keeps its plain layout.
    """

    async def handler(rtvi_processor: RTVIProcessor, arguments: dict[str, Any]) -> dict:
        return observer.info if observer is not None else {"enabled": False}

    return (PIPELINE_INFO_REQUEST, handler)
