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
import os

from dotenv import load_dotenv
from loguru import logger
from omegaconf import OmegaConf
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frameworks.rtvi import (
    RTVIObserverParams,
    RTVIProcessor,
)

from nemo_voice_agent.pipecat.bot_server import (
    create_fastapi_app,
    run_bot_websocket_server,
    run_bot_with_fastapi,
)
from nemo_voice_agent.pipecat.processors.frameworks.pipeline_events import (
    PipelineEventObserver,
    create_pipeline_info_action,
    registered_tool_names,
)
from nemo_voice_agent.pipecat.processors.frameworks.rtvi import RTVIObserver
from nemo_voice_agent.pipecat.processors.frameworks.rtvi_actions import (
    TaskRef,
    create_reset_context_action,
    register_client_message_handlers,
)
from nemo_voice_agent.pipecat.services.common import UserAudioBuffer
from nemo_voice_agent.pipecat.services.nemo.audio_logger import RTVIAudioLoggerObserver
from nemo_voice_agent.pipecat.services.nemo.builders import (
    build_audio_logger,
    build_context_and_aggregators,
    build_diar,
    build_llm,
    build_llm_text_processor,
    build_stt,
    build_tts,
    build_turn_taking,
    build_vad_analyzer,
    build_vad_processor,
    build_ws_transport,
)
from nemo_voice_agent.utils import ConfigManager, setup_logging
from nemo_voice_agent.utils.misc import redact_secrets
from nemo_voice_agent.utils.tool_calling.basic_tools import tool_get_city_weather
from nemo_voice_agent.utils.tool_calling.mixins import register_direct_tools_to_llm
from nemo_voice_agent.utils.tool_calling.web_tools import build_browser_tools


load_dotenv(override=True)

SERVER_HOST = os.getenv("SERVER_HOST", "0.0.0.0")
WEBSOCKET_PORT = int(os.getenv("WEBSOCKET_PORT", 8765))
FASTAPI_PORT = int(os.getenv("FASTAPI_PORT", 7860))
SERVER_CONFIG_PATH = os.getenv("SERVER_CONFIG_PATH", None)
SERVER_PUBLIC_HOST = os.getenv("SERVER_PUBLIC_HOST", "127.0.0.1")
WEBSOCKET_SCHEME = os.getenv("WEBSOCKET_SCHEME", "ws")


async def run_bot_websocket(host: str, port: int):
    """Start the production bot websocket server; runs until Ctrl+C."""
    logger.info(f"Starting websocket server on {host}:{port}")
    logger.info("Server configured to run indefinitely with no timeouts, use Ctrl+C to quit.")

    setup_logging()

    config_manager = ConfigManager(
        server_base_path=os.path.dirname(__file__),
        server_config_path=SERVER_CONFIG_PATH,
    )
    server_config = config_manager.get_server_config()
    logger.info(f"Server config: {redact_secrets(OmegaConf.to_container(server_config, resolve=True))}")

    audio_logger = build_audio_logger(config_manager)
    vad_analyzer = build_vad_analyzer(config_manager)
    ws_transport = build_ws_transport(config_manager, vad_analyzer, host, port)
    # Pipecat 1.0 moved VAD out of the input transport; run it here instead so
    # NeMoTurnTakingService still sees VADUserStarted/StoppedSpeakingFrame.
    vad_processor = build_vad_processor(vad_analyzer)
    stt = build_stt(config_manager, audio_logger)
    diar = build_diar(config_manager, audio_logger)
    turn_taking = build_turn_taking(config_manager, audio_logger)
    tts = build_tts(config_manager, audio_logger)
    # Pipecat 1.0 moved text aggregation out of TTSService into a pipeline
    # processor placed just before it.
    llm_text_processor = build_llm_text_processor(config_manager)

    setup_logging()

    llm = build_llm(config_manager)
    context, user_agg, assistant_agg, original_messages = build_context_and_aggregators(
        llm, config_manager, turn_taking
    )

    if server_config.llm.get("is_omni_model", False):
        user_audio_buffer = UserAudioBuffer(
            context=context,
            user_context_aggregator=user_agg,
            pre_cache_duration_secs=server_config.llm.get("pre_cache_duration_secs", 0.3),
            use_transcript=server_config.llm.get("use_stt_transcript", False),
            keep_only_last_audio_turn=server_config.llm.get("keep_only_last_audio_turn", False),
            text_prompt_for_audio=server_config.llm.get("text_prompt_for_audio", None),
            text_prompt_for_transcript=server_config.llm.get("text_prompt_for_transcript", None),
        )
    else:
        user_audio_buffer = None

    rtvi = RTVIProcessor()
    pipeline_list = [ws_transport.input()]
    if vad_processor is not None:
        pipeline_list.append(vad_processor)
    pipeline_list.extend([rtvi, stt])
    if diar is not None:
        pipeline_list.append(diar)
    if turn_taking is not None:
        pipeline_list.append(turn_taking)
    if user_audio_buffer is not None:
        pipeline_list.append(user_audio_buffer)
    pipeline_list.extend([user_agg, llm])
    if llm_text_processor is not None:
        pipeline_list.append(llm_text_processor)
    pipeline_list.extend([tts, ws_transport.output(), assistant_agg])
    pipeline = Pipeline(pipeline_list)

    resettable = [stt, tts, turn_taking, diar, user_audio_buffer]

    # Optional ``browser:`` block. It yields no tools unless ``browser.enabled`` is true.
    browser_options = server_config.get("browser")
    browser_tools = build_browser_tools(
        OmegaConf.to_container(browser_options, resolve=True) if browser_options is not None else None,
        context=context,
    )
    if server_config.llm.get("enable_tool_calling", False):
        logger.info("Tool calling enabled; registering initial tools...")
        register_direct_tools_to_llm(
            llm=llm,
            context=context,
            tool_mixins=[tts],
            tools=[tool_get_city_weather, *browser_tools.tools],
        )
        resettable.append(browser_tools)
        # With ``browser.warm_start``, launch the browser in the background so that startup
        # and the first browser action do not wait for it.
        browser_start = asyncio.create_task(browser_tools.start())
        browser_start.add_done_callback(lambda done: done.cancelled() or done.exception())
    else:
        logger.info("Tool calling disabled; skipping initial tool registration.")
        if browser_tools.tools:
            logger.warning(
                "browser.enabled is true but llm.enable_tool_calling is false; browser tools are not registered."
            )

    # Optional ``inspector:`` block. When enabled, the server reports pipeline events and the
    # web client draws them: transcript, turn timeline, response times, and tool calls.
    event_observer = None
    if (server_config.get("inspector") or {}).get("enabled", False):
        turn_config = server_config.get("turn_taking") or {}
        nemo_turn_taking = turn_config.get("type", "nemo") == "nemo"
        event_observer = PipelineEventObserver(
            rtvi,
            params=RTVIObserverParams(),
            info={
                "asr": server_config.stt.get("model"),
                "diar": server_config.diar.get("model") if diar is not None else None,
                "end_of_turn": turn_config.get("end_of_turn", "vad") if nemo_turn_taking else "speech_timeout",
                "llm": server_config.llm.get("model"),
                "tts": server_config.tts.get("model"),
                "tools": registered_tool_names(context),
            },
            tool_details=lambda: (
                {"browser": browser_tools.session.mode} if getattr(browser_tools.session, "mode", "") else {}
            ),
        )
        if turn_taking is not None:
            turn_taking.event_callback = event_observer.on_turn_taking_event
        resettable.append(event_observer)

    task_ref = TaskRef()
    register_client_message_handlers(
        rtvi,
        [
            create_reset_context_action(
                task_ref, user_agg, assistant_agg, original_messages, resettable, start_new_turn=True
            ),
            create_pipeline_info_action(event_observer),
        ],
    )

    task = PipelineWorker(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
            idle_timeout=None,
        ),
        observers=[
            # The event observer is an RTVIObserver with the pipeline events added.
            event_observer or RTVIObserver(rtvi, params=RTVIObserverParams()),
            RTVIAudioLoggerObserver(audio_logger=audio_logger),
        ],
        idle_timeout_secs=None,
        cancel_on_idle_timeout=False,
    )

    setup_logging()

    try:
        await run_bot_websocket_server(
            task=task,
            ws_transport=ws_transport,
            rtvi=rtvi,
            task_ref=task_ref,
            audio_logger=audio_logger,
            talk_first=True,
            initial_frame_factory=LLMRunFrame,
            on_disconnect_reset_services=None,
        )
    finally:
        await browser_tools.close()


app = create_fastapi_app(WEBSOCKET_PORT, SERVER_PUBLIC_HOST, WEBSOCKET_SCHEME)


async def main():
    logger.info(f"Starting servers - WebSocket on port {WEBSOCKET_PORT}, FastAPI on port {FASTAPI_PORT}")
    await run_bot_with_fastapi(
        ws_coro=run_bot_websocket(host=SERVER_HOST, port=WEBSOCKET_PORT),
        app=app,
        host=SERVER_HOST,
        fastapi_port=FASTAPI_PORT,
    )


if __name__ == "__main__":
    asyncio.run(main())
