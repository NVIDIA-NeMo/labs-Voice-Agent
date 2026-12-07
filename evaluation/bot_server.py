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
from pipecat.observers.user_bot_latency_observer import (
    UserBotLatencyObserver,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frameworks.rtvi import RTVIProcessor

from nemo_voice_agent.evaluation.tools import get_schema_tool_for_eval
from nemo_voice_agent.evaluation.tools.basic_tools import GetCityWeatherTool
from nemo_voice_agent.pipecat.bot_server import (
    create_fastapi_app,
    run_bot_websocket_server,
    run_bot_with_fastapi,
)
from nemo_voice_agent.pipecat.processors.frameworks.rtvi import RTVIObserver
from nemo_voice_agent.pipecat.processors.frameworks.rtvi_actions import (
    SharedStateRef,
    TaskRef,
    create_apply_initialization_action,
    create_apply_sync_delta_action,
    create_get_context_history_action,
    create_get_scenario_summary_action,
    create_reset_context_action,
    create_update_system_prompt_action,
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
from nemo_voice_agent.utils import ConfigManager, setup_rotating_log
from nemo_voice_agent.utils.misc import redact_secrets
from nemo_voice_agent.utils.tool_calling import register_schema_tools_to_llm


load_dotenv(override=True)
SERVER_HOST = os.getenv("SERVER_HOST", "0.0.0.0")
WEBSOCKET_PORT = int(os.getenv("WEBSOCKET_PORT", 8765))
FASTAPI_PORT = int(os.getenv("FASTAPI_PORT", 7860))
SERVER_CONFIG_PATH = os.getenv("SERVER_CONFIG_PATH", "server_configs/agent.yaml")
SERVER_PUBLIC_HOST = os.getenv("SERVER_PUBLIC_HOST", "127.0.0.1")
WEBSOCKET_SCHEME = os.getenv("WEBSOCKET_SCHEME", "ws")


async def run_bot_websocket(
    server_base_path: str = os.path.dirname(__file__),
    server_config_path: str = "server_configs/agent.yaml",
    host: str = "0.0.0.0",
    port: int = 8765,
):
    """Start the evaluation bot websocket server (agent or user role, selected by SERVER_CONFIG_PATH); runs until Ctrl+C."""
    logger.info(f"Starting websocket server on {host}:{port} with server config path: {server_config_path}")

    config_manager = ConfigManager(server_base_path=server_base_path, server_config_path=server_config_path)
    server_config = config_manager.get_server_config()
    logger.info(f"Server config: {redact_secrets(OmegaConf.to_container(server_config, resolve=True))}")

    log_file = server_config.server.get("log_file", "bot_server.log")
    log_level = server_config.server.get("log_level", "DEBUG")
    setup_rotating_log(
        log_file=log_file,
        log_level=log_level,
        create_new_log=server_config.server.get("create_new_log", False),
        overwrite_existing=server_config.server.get("overwrite_existing_log", False),
    )

    talk_first = server_config.server.get("talk_first", True)
    logger.info(f"Server configured to {'TALK' if talk_first else 'LISTEN'} first")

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

    # Re-setup logging so the service initialization does not clobber loguru config.
    setup_rotating_log(log_file=log_file, log_level=log_level)

    llm = build_llm(config_manager)
    context, user_agg, assistant_agg, original_messages = build_context_and_aggregators(
        llm, config_manager, turn_taking
    )

    llm_enable_tool_calling = server_config.llm.get("enable_tool_calling", False)
    if llm_enable_tool_calling:
        logger.info("Tool calling enabled; registering initial tools...")
        register_schema_tools_to_llm(llm, context, [GetCityWeatherTool()])
    else:
        logger.info("Tool calling disabled; skipping initial tool registration.")

    if server_config.llm.get("is_omni_model", False):
        user_audio_buffer = UserAudioBuffer(
            context=context,
            user_context_aggregator=user_agg,
            pre_cache_duration_secs=server_config.llm.get("pre_cache_duration_secs", 0.3),
            use_transcript=server_config.llm.get("use_stt_transcript", False),
            keep_only_last_audio_turn=server_config.llm.get("keep_only_last_audio_turn", True),
            text_prompt_for_audio=server_config.llm.get("text_prompt_for_audio", None),
            text_prompt_for_transcript=server_config.llm.get("text_prompt_for_transcript", None),
        )
    else:
        user_audio_buffer = None

    rtvi = RTVIProcessor()
    rtvi_observer = RTVIObserver(rtvi)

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

    resettable = [stt, tts, turn_taking, diar, user_audio_buffer, rtvi_observer]
    task_ref = TaskRef()
    shared_state_ref = SharedStateRef()
    register_client_message_handlers(
        rtvi,
        [
            create_reset_context_action(task_ref, user_agg, assistant_agg, original_messages, resettable),
            create_update_system_prompt_action(
                task_ref,
                user_agg,
                assistant_agg,
                original_messages,
                resettable,
                system_role=config_manager.SYSTEM_ROLE,
                system_prompt_suffix=config_manager.SYSTEM_PROMPT_SUFFIX,
                enable_tool_calling=llm_enable_tool_calling,
                llm=llm,
                context=context,
                rtvi=rtvi,
                tool_factory=get_schema_tool_for_eval,
                register_schema_tools=register_schema_tools_to_llm,
                shared_state_ref=shared_state_ref,
            ),
            create_get_context_history_action(task_ref, assistant_agg),
            create_get_scenario_summary_action(task_ref, shared_state_ref),
            create_apply_initialization_action(shared_state_ref),
            create_apply_sync_delta_action(shared_state_ref),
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
            rtvi_observer,
            RTVIAudioLoggerObserver(audio_logger=audio_logger),
            UserBotLatencyObserver(),
        ],
        idle_timeout_secs=None,
        cancel_on_idle_timeout=False,
    )

    setup_rotating_log(log_file=log_file, log_level=log_level)

    await run_bot_websocket_server(
        task=task,
        ws_transport=ws_transport,
        rtvi=rtvi,
        task_ref=task_ref,
        audio_logger=audio_logger,
        talk_first=talk_first,
        initial_frame_factory=LLMRunFrame,
        on_disconnect_reset_services=resettable,
    )


app = create_fastapi_app(WEBSOCKET_PORT, SERVER_PUBLIC_HOST, WEBSOCKET_SCHEME)


async def main():
    logger.info(
        f"Starting servers with config path {SERVER_CONFIG_PATH}, "
        f"WebSocket on port {WEBSOCKET_PORT}, FastAPI on port {FASTAPI_PORT}"
    )
    await run_bot_with_fastapi(
        ws_coro=run_bot_websocket(
            server_config_path=SERVER_CONFIG_PATH,
            host=SERVER_HOST,
            port=WEBSOCKET_PORT,
        ),
        app=app,
        host=SERVER_HOST,
        fastapi_port=FASTAPI_PORT,
    )


if __name__ == "__main__":
    asyncio.run(main())
