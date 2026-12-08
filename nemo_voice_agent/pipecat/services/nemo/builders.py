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

"""Small composable builders for the pipecat services a voice-agent bot uses.

These are thin wrappers around the existing service constructors so bot scripts
can skip the repeated boilerplate of reading ``ConfigManager`` properties. Each
builder is independent: a bot imports only what it needs. Novel services that
aren't covered here can still be constructed inline.
"""

import copy
from datetime import datetime
from typing import Optional

from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.aggregators.llm_text_processor import LLMTextProcessor
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.serializers.protobuf import ProtobufFrameSerializer
from pipecat.services.llm_service import LLMService
from pipecat.services.openai.base_llm import BaseOpenAILLMService
from pipecat.services.stt_service import STTService
from pipecat.services.tts_service import TTSService
from pipecat.transports.websocket.server import (
    SingleClientWebsocketServerParams,
    SingleClientWebsocketServerTransport,
)
from pipecat.turns.user_start import VADUserTurnStartStrategy
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import (
    ExternalUserTurnStrategies,
    UserTurnStrategies,
)

from nemo_voice_agent.pipecat.services.nemo.audio_logger import AudioLogger
from nemo_voice_agent.pipecat.services.nemo.diar import NemoDiarService
from nemo_voice_agent.pipecat.services.nemo.llm import get_llm_service_from_config
from nemo_voice_agent.pipecat.services.nemo.stt import get_stt_service_from_config
from nemo_voice_agent.pipecat.services.nemo.tts import build_text_aggregator, get_tts_service_from_config
from nemo_voice_agent.pipecat.services.nemo.turn_taking import NeMoTurnTakingService
from nemo_voice_agent.pipecat.turns import SegmentedSTTUserTurnStopStrategy
from nemo_voice_agent.utils import ConfigManager


def build_audio_logger(config_manager: ConfigManager) -> Optional[AudioLogger]:
    """Build an AudioLogger if ``transport.record_audio_data`` is enabled."""
    server_config = config_manager.server_config
    if not server_config.transport.get("record_audio_data", False):
        return None
    log_dir = server_config.transport.get("audio_log_dir", "./audio_logs")
    session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    audio_logger = AudioLogger(log_dir=log_dir, session_id=session_id, enabled=True)
    logger.info(f"AudioLogger initialized for session: {session_id} at {log_dir}")
    return audio_logger


def build_vad_analyzer(config_manager: ConfigManager) -> SileroVADAnalyzer:
    """Build the Silero VAD analyzer at the transport's input sample rate."""
    server_config = config_manager.server_config
    sample_rate = server_config.transport.get("audio_in_sample_rate", config_manager.SAMPLE_RATE)
    return SileroVADAnalyzer(sample_rate=sample_rate, params=config_manager.get_vad_params())


def build_vad_processor(vad_analyzer: SileroVADAnalyzer | None) -> Optional[VADProcessor]:
    """Wrap ``vad_analyzer`` in the pipeline processor that emits VAD frames.

    Pipecat 1.0 removed ``vad_analyzer`` from ``TransportParams`` — VAD is no
    longer run by the input transport. Placing a ``VADProcessor`` immediately
    after ``transport.input()`` restores the old frame ordering, so
    ``NeMoTurnTakingService`` keeps receiving ``VADUserStartedSpeakingFrame`` /
    ``VADUserStoppedSpeakingFrame`` at exactly the point it used to.

    Returns ``None`` when there is no analyzer, so callers can drop it from the
    pipeline list with the same ``if x is not None`` pattern used elsewhere.
    """
    if vad_analyzer is None:
        return None
    return VADProcessor(vad_analyzer=vad_analyzer)


def build_ws_transport(
    config_manager: ConfigManager,
    vad_analyzer: SileroVADAnalyzer | None,  # noqa: ARG001 - kept for call-site compatibility
    host: str,
    port: int,
) -> SingleClientWebsocketServerTransport:
    """Build the no-timeout websocket server transport used by all bots.

    ``vad_analyzer`` is accepted but unused: since pipecat 1.0 the transport no
    longer runs VAD. Pass the analyzer to :func:`build_vad_processor` and insert
    the result right after ``transport.input()`` instead.
    """
    server_config = config_manager.server_config
    return SingleClientWebsocketServerTransport(
        params=SingleClientWebsocketServerParams(
            serializer=ProtobufFrameSerializer(),
            audio_in_enabled=True,
            audio_out_enabled=True,
            add_wav_header=False,
            session_timeout=None,
            audio_in_sample_rate=server_config.transport.get("audio_in_sample_rate", config_manager.SAMPLE_RATE),
            audio_out_sample_rate=server_config.transport.get("audio_out_sample_rate", None),
            audio_out_10ms_chunks=config_manager.TRANSPORT_AUDIO_OUT_10MS_CHUNKS,
        ),
        host=host,
        port=port,
    )


def build_stt(config_manager: ConfigManager, audio_logger: Optional[AudioLogger] = None) -> STTService:
    """Build the NeMo STT service from config."""
    return get_stt_service_from_config(
        config_manager.server_config.stt,
        audio_logger,
        capture_speaker_timing=config_manager.server_config.turn_taking.get("multi_speaker_turns", False),
        defer_vad_reset=config_manager.server_config.turn_taking.get("end_of_turn") == "smart_turn_v3",
    )


def build_diar(config_manager: ConfigManager, audio_logger: Optional[AudioLogger] = None) -> Optional[NemoDiarService]:
    """Build the diarization service, or return ``None`` if ``diar.enabled`` is False."""
    if not config_manager.server_config.diar.get("enabled", False):
        return None
    return NemoDiarService(
        model=config_manager.DIAR_MODEL,
        device=config_manager.STT_DEVICE,
        params=config_manager.get_diar_params(),
        sample_rate=config_manager.SAMPLE_RATE,
        backend="legacy",
        enabled=True,
    )


def build_turn_taking(
    config_manager: ConfigManager,
    audio_logger: Optional[AudioLogger] = None,
    *,
    use_diar: Optional[bool] = None,
    use_vad: bool = True,
) -> NeMoTurnTakingService:
    """Build the turn-taking service, or return ``None`` unless ``turn_taking.type`` is ``nemo``.

    ``use_diar`` defaults to ``config_manager.USE_DIAR``.
    """
    if use_diar is None:
        use_diar = config_manager.USE_DIAR
    if config_manager.TURN_TAKING_TYPE != "nemo":
        return None
    analyzer = None
    if config_manager.server_config.turn_taking.get("end_of_turn") == "smart_turn_v3":
        from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3

        if not use_vad:
            raise ValueError("smart_turn_v3 requires VAD")
        analyzer = LocalSmartTurnAnalyzerV3()
    return NeMoTurnTakingService(
        turn_analyzer=analyzer,
        user_speech_timeout=config_manager.TURN_TAKING_USER_SPEECH_TIMEOUT,
        multi_speaker_turns=config_manager.server_config.turn_taking.get("multi_speaker_turns", False),
        use_vad=use_vad,
        use_diar=use_diar,
        max_buffer_size=config_manager.TURN_TAKING_MAX_BUFFER_SIZE,
        bot_stop_delay=config_manager.TURN_TAKING_BOT_STOP_DELAY,
        backchannel_phrases=config_manager.TURN_TAKING_BACKCHANNEL_PHRASES_PATH,
        audio_logger=audio_logger,
    )


def build_tts(config_manager: ConfigManager, audio_logger: Optional[AudioLogger] = None) -> TTSService:
    """Build the TTS service via ``get_tts_service_from_config``."""
    return get_tts_service_from_config(config_manager.server_config.tts, audio_logger)


def build_llm_text_processor(config_manager: ConfigManager) -> Optional[LLMTextProcessor]:
    """Build the processor that segments LLM text into TTS-sized chunks.

    Pipecat 1.0 removed ``TTSService(text_aggregator=...)``; aggregation now
    belongs to an ``LLMTextProcessor`` sitting immediately upstream of the TTS
    service. Insert the result there — pipecat *silently ignores* unknown
    constructor kwargs, so passing the aggregator to the service instead would
    quietly fall back to plain sentence splitting with no error to notice.

    Returns ``None`` when ``tts.use_text_aggregator`` is False.
    """
    aggregator = build_text_aggregator(config_manager.server_config.tts)
    if aggregator is None:
        return None
    return LLMTextProcessor(text_aggregator=aggregator)


def build_llm(config_manager: ConfigManager) -> LLMService:
    """Build the LLM service via ``get_llm_service_from_config``."""
    return get_llm_service_from_config(config_manager.server_config.llm)


def build_context_and_aggregators(
    llm: BaseOpenAILLMService,
    config_manager: ConfigManager,
    turn_taking: Optional[NeMoTurnTakingService] = None,
):
    """Build the ``LLMContext`` and its user/assistant aggregators.

    Returns ``(context, user_aggregator, assistant_aggregator, original_messages)``.
    ``original_messages`` is a fresh deep-copy of the initial message list, safe
    to hand to the reset/update-prompt RTVI handler factories.

    ``turn_taking`` is the service from :func:`build_turn_taking` (or ``None``
    when turn-taking is disabled). **Pass it.** In pipecat 1.0+ the user
    aggregator owns turn detection, so exactly one component may emit
    ``UserStartedSpeakingFrame`` / ``UserStoppedSpeakingFrame``, and this
    argument is what decides which:

    - ``turn_taking`` given: ``NeMoTurnTakingService`` pushes those frames
      itself, so we select ``ExternalUserTurnStrategies`` — the supported way to
      tell the aggregator an upstream processor owns turn detection. It sets
      ``enable_user_speaking_frames=False`` on both the start and stop strategy,
      so the aggregator stays quiet and there is no double emission. This
      replaces the old ``transport.can_create_user_frames=False`` knob, which
      pipecat removed along with transport-side VAD.
    - ``turn_taking`` is ``None`` (the configs that set
      ``turn_taking.type: speech_timeout``): nothing upstream emits user-turn
      frames, so drive the turn from VAD directly and let the aggregator emit
      them. These configs used to rely on the transport's VAD for this, which is
      what their now-obsolete ``can_create_user_frames: true`` was for. Note we
      name the stop strategy explicitly rather than taking pipecat's default,
      which would pull in ``LocalSmartTurnAnalyzerV3``. Its
      ``turn_taking.user_speech_timeout`` is spent *after* the VAD has already
      waited ``vad.stop_secs``, so the two add up into the end-of-turn latency,
      which a slow first transcript can extend further.

    Either way the strategies read the ``VADUserStartedSpeakingFrame`` /
    ``VADUserStoppedSpeakingFrame`` that :func:`build_vad_processor` emits right
    after ``transport.input()`` — neither branch needs its own analyzer.

    Omitting ``turn_taking`` falls back to re-deriving the answer from
    ``turn_taking.type``, which is correct for the stock builders but silently
    wrong for a bot that constructs its turn-taking service inline.
    """
    messages = [
        {
            "role": config_manager.SYSTEM_ROLE,
            "content": config_manager.SYSTEM_PROMPT,
        }
    ]
    if config_manager.server_config.llm.get("inject_dummy_user_message", False):
        dummy_message = config_manager.server_config.llm.get("dummy_user_message", "Hello.")
        messages.append({"role": "user", "content": dummy_message})

    context = LLMContext(messages=messages)
    original_messages = copy.deepcopy(context.get_messages())

    # An omni LLM hears the audio itself, and UserAudioBuffer consumes every transcript before it reaches the
    # aggregator, so the stop strategy must not wait for one. Otherwise the turn only ends on the watchdog.
    wait_for_transcript = not config_manager.server_config.llm.get("is_omni_model", False)

    owns_turn_detection = turn_taking is not None or config_manager.TURN_TAKING_TYPE == "nemo"
    if owns_turn_detection:
        user_turn_strategies = ExternalUserTurnStrategies()
        for stop_strategy in user_turn_strategies.stop:
            stop_strategy.wait_for_transcript = wait_for_transcript
    else:
        # A SpeechLM STT transcribes each VAD segment after it ends, so a mid-utterance pause leaves the last
        # segment's transcript pending at the final VAD stop. Its stop strategy holds the turn until every segment is
        # transcribed. An omni LLM hears the audio itself and its transcripts never reach the aggregator, so its turn
        # does not wait for them.
        segmented_stt = getattr(config_manager.server_config.stt, "type", None) == "nemo_speechlm"
        stop_strategy_class = (
            SegmentedSTTUserTurnStopStrategy
            if segmented_stt and wait_for_transcript
            else SpeechTimeoutUserTurnStopStrategy
        )
        user_turn_strategies = UserTurnStrategies(
            start=[VADUserTurnStartStrategy()],
            stop=[
                stop_strategy_class(
                    user_speech_timeout=config_manager.TURN_TAKING_USER_SPEECH_TIMEOUT,
                    wait_for_transcript=wait_for_transcript,
                )
            ],
        )

    # None disables pipecat's 5 s user-turn watchdog (its wait_for then never times out), so a turn ends only
    # when its stop strategy fires; see ``turn_taking.user_turn_stop_timeout``.
    context_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            user_turn_strategies=user_turn_strategies,
            user_turn_stop_timeout=config_manager.TURN_TAKING_USER_TURN_STOP_TIMEOUT,
        ),
    )
    return (
        context,
        context_aggregator.user(),
        context_aggregator.assistant(),
        original_messages,
    )


def resolve_log_file_path(
    config_manager: ConfigManager, default_name: str = "bot_server.log"
) -> tuple[str, str, bool]:
    """Read the ``server.{log_file,log_level,create_new_log,overwrite_existing_log}`` block.

    Returns ``(log_file, log_level, create_new_log)``. Callers pair this with
    ``setup_rotating_log`` from ``nemo_voice_agent.utils.misc`` to handle
    the rename-existing-log dance.
    """
    server = config_manager.server_config.server
    return (
        server.get("log_file", default_name),
        server.get("log_level", "DEBUG"),
        server.get("create_new_log", False),
    )


def overwrite_existing_log(config_manager: ConfigManager) -> bool:
    """Whether to delete (True) or rename (False) a pre-existing log file on startup."""
    return bool(config_manager.server_config.server.get("overwrite_existing_log", False))


__all__ = [
    "build_audio_logger",
    "build_vad_analyzer",
    "build_vad_processor",
    "build_ws_transport",
    "build_stt",
    "build_diar",
    "build_turn_taking",
    "build_tts",
    "build_llm_text_processor",
    "build_llm",
    "build_context_and_aggregators",
    "resolve_log_file_path",
    "overwrite_existing_log",
]
