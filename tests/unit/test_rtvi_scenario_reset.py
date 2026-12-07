# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from pipecat.frames.frames import BotStartedSpeakingFrame, TTSTextFrame
from pipecat.processors.frameworks.rtvi import RTVIProcessor

from nemo_voice_agent.pipecat.processors.frameworks.rtvi import RTVIObserver
from nemo_voice_agent.pipecat.processors.frameworks.rtvi_actions import (
    TaskRef,
    create_reset_context_action,
    create_update_system_prompt_action,
)


@pytest.mark.parametrize("action_name", ["reset", "update_system_prompt"])
def test_scenario_boundary_drops_pending_tts_transcript(action_name):
    async def run():
        rtvi = RTVIProcessor()
        observer = RTVIObserver(rtvi)
        observer.send_rtvi_message = AsyncMock()
        user, assistant = MagicMock(), MagicMock()
        user.reset, assistant.reset = AsyncMock(), AsyncMock()
        args = (TaskRef(), user, assistant, [], [observer])
        if action_name == "reset":
            _, handler = create_reset_context_action(*args)
            payload = {}
        else:
            _, handler = create_update_system_prompt_action(*args, system_role="system", system_prompt_suffix="")
            payload = {"prompt": "Next scenario"}

        await observer._handle_aggregated_llm_text(TTSTextFrame("Old scenario", "sentence"))
        observer.send_rtvi_message.assert_not_called()
        assert await handler(rtvi, payload)

        await observer._handle_aggregated_llm_text(TTSTextFrame("New scenario", "sentence"))
        observer.send_rtvi_message.assert_not_called()
        await observer._handle_bot_speaking(BotStartedSpeakingFrame())
        texts = [
            message.data.text
            for (message,), _ in observer.send_rtvi_message.call_args_list
            if message.type == "bot-tts-text"
        ]
        assert texts == ["New scenario"]

    asyncio.run(run())


def test_reset_does_not_inherit_speaking_state():
    async def run():
        observer = RTVIObserver(RTVIProcessor())
        observer.send_rtvi_message = AsyncMock()
        await observer._handle_bot_speaking(BotStartedSpeakingFrame())
        observer.send_rtvi_message.reset_mock()
        observer.reset()
        await observer._handle_aggregated_llm_text(TTSTextFrame("Wait for new audio", "sentence"))
        observer.send_rtvi_message.assert_not_called()

    asyncio.run(run())
