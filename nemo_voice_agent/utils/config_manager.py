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

import os
from typing import Any, Dict, Optional

from loguru import logger
from omegaconf import OmegaConf
from pipecat.audio.vad.silero import VADParams

from nemo_voice_agent.pipecat.services.nemo.diar import NeMoDiarInputParams
from nemo_voice_agent.pipecat.services.nemo.stt import NeMoSTTInputParams
from nemo_voice_agent.utils.misc import redact_secrets, redact_value, resolve_prompt


class ConfigManager:
    """
    Manages configuration for the voice agent server.
    Handles loading, merging, and providing access to all configuration parameters.
    """

    def __init__(self, server_base_path: str, server_config_path: Optional[str] = None):
        """
        Initialize the configuration manager.

        Args:
            server_base_path: Path to the server base directory containing the server_configs
                and model_registry.yaml files.
            server_config_path: Path to the main server configuration file.
                        If None, uses default path from environment variable.
        """
        if not os.path.exists(server_base_path):
            raise FileNotFoundError(f"Server base path not found at {server_base_path}")

        self._server_base_path = server_base_path
        if server_config_path is not None:
            self._server_config_path = server_config_path
        else:
            self._server_config_path = f"{os.path.abspath(self._server_base_path)}/server_configs/default.yaml"

        if not os.path.exists(self._server_config_path):
            raise FileNotFoundError(f"Server configuration file not found at {self._server_config_path}")

        # Load and process main configuration
        self.server_config = self._load_server_config()
        self.use_model_registry = self.server_config.server.get("use_model_registry", True)

        # Load model registry
        self.model_registry_path = f"{os.path.abspath(self._server_base_path)}/model_registry.yaml"
        self.model_registry = self._load_model_registry()

        # Initialize configuration parameters
        self._initialize_config_parameters()

        self._generic_hf_llm_model_id = "hf_llm_generic"

        logger.info(f"Configuration loaded from: {self._server_config_path}")

    def _load_model_registry(self) -> Dict[str, Any]:
        """Load model registry from YAML file."""
        model_registry = OmegaConf.create({})
        if not self.use_model_registry:
            logger.info("Model registry not loaded, using empty model registry.")
        else:
            logger.info(f"Loading model registry from: {self.model_registry_path}")
            try:
                model_registry = OmegaConf.load(self.model_registry_path)
            except Exception as e:
                logger.error(f"Failed to load model registry from {self.model_registry_path}: {e}")
        return model_registry

    def _load_server_config(self) -> OmegaConf:
        """Load and process the main server configuration."""
        server_config = OmegaConf.load(self._server_config_path)
        server_config = OmegaConf.to_container(server_config, resolve=True)
        server_config = OmegaConf.create(server_config)
        return server_config

    def _initialize_config_parameters(self):
        """Initialize all configuration parameters from the loaded config."""
        # Default constants
        self.SAMPLE_RATE = 16000
        # websocket has 16ms frame length by default
        self.RAW_AUDIO_FRAME_LEN_IN_SECS = self.server_config.transport.get("audio_in_frame_len_secs", 0.016)
        self.SYSTEM_PROMPT = " ".join(
            [
                "You are a helpful AI agent named Lisa.",
                "Begin by warmly greeting the user and introducing yourself in one sentence.",
                "Keep your answers concise and to the point.",
            ]
        )

        # Transport configuration
        self.TRANSPORT_AUDIO_OUT_10MS_CHUNKS = self.server_config.transport.audio_out_10ms_chunks

        # VAD configuration
        self.vad_params = VADParams(
            confidence=self.server_config.vad.confidence,
            start_secs=self.server_config.vad.start_secs,
            stop_secs=self.server_config.vad.stop_secs,
            min_volume=self.server_config.vad.min_volume,
        )
        # STT configuration
        self._configure_stt()

        # Diarization configuration
        self._configure_diarization()

        # Turn taking configuration
        self._configure_turn_taking()

        # LLM configuration
        self._configure_llm()

        # TTS configuration
        self._configure_tts()

    def _configure_stt(self):
        """Configure STT parameters."""
        self.STT_MODEL = self.server_config.stt.model
        self.STT_DEVICE = self.server_config.stt.get("device", "cuda")
        # Apply STT-specific configuration based on model type
        # Try to get STT config file name from server config first
        yaml_file_name = None
        if self.server_config.stt.get("model_config", None) is not None:
            yaml_file_name = os.path.basename(self.server_config.stt.model_config)
        elif self.use_model_registry:
            # Get STT configuration from registry
            if str(self.STT_MODEL).endswith(".nemo"):
                model_name = os.path.splitext(os.path.basename(self.STT_MODEL))[0]
            else:
                model_name = self.STT_MODEL
            if model_name in self.model_registry.stt_models:
                yaml_file_name = self.model_registry.stt_models[model_name].yaml_id
            else:
                message = (
                    f"STT model {model_name} is not in model registry: {self.model_registry.stt_models}, "
                    f"please make sure the server config ({self._server_config_path}) "
                    "contains all the necessary configurations."
                )
                logger.warning(message)

        if yaml_file_name is not None:
            stt_config_path = f"{os.path.abspath(self._server_base_path)}/server_configs/stt_configs/{yaml_file_name}"
            if not os.path.exists(stt_config_path):
                raise FileNotFoundError(f"STT config file not found at {stt_config_path}")
            stt_config = OmegaConf.load(stt_config_path)

            # merge stt config with server config
            for key in stt_config:
                if key in self.server_config.stt and self.server_config.stt[key] != stt_config[key]:
                    logger.info(
                        f"STT config field `{key}` is overridden from "
                        f"`{redact_value(key, self.server_config.stt[key])}` "
                        f"to `{redact_value(key, stt_config[key])}` by {stt_config_path}"
                    )
                self.server_config.stt[key] = stt_config[key]

        logger.info(f"Final STT config: {redact_secrets(self.server_config.stt)}")

        audio_chunk_size_in_secs = self.server_config.stt.get("audio_chunk_size_in_secs", 0.08)
        buffer_size = audio_chunk_size_in_secs // self.RAW_AUDIO_FRAME_LEN_IN_SECS
        self.stt_params = NeMoSTTInputParams(
            att_context_size=self.server_config.stt.get("att_context_size", [70, 1]),
            frame_len_in_secs=self.server_config.stt.get("frame_len_in_secs", 0.08),
            raw_audio_frame_len_in_secs=self.RAW_AUDIO_FRAME_LEN_IN_SECS,
            buffer_size=self.server_config.stt.get("buffer_size", buffer_size),  # FC has 80ms frame, which is 5 * 16ms
        )

    def _configure_diarization(self):
        """
        Configure diarization parameters.
        Currently only NeMo End-to-End Diarization is supported.
        """
        self.USE_DIAR = self.server_config.diar.enabled
        if self.USE_DIAR:
            self.DIAR_MODEL = self.server_config.diar.model
            self._merge_diar_model_config()
            self.diar_params = NeMoDiarInputParams(
                frame_len_in_secs=self.server_config.diar.frame_len_in_secs,
                threshold=self.server_config.diar.threshold,
                spkcache_len=self.server_config.diar.get("spkcache_len", None),
                fifo_len=self.server_config.diar.get("fifo_len", None),
                spkcache_update_period=self.server_config.diar.get("spkcache_update_period", None),
                chunk_len=self.server_config.diar.get("chunk_len", None),
                chunk_right_context=self.server_config.diar.get("chunk_right_context", None),
            )

    def _merge_diar_model_config(self):
        """Merge the model's ``diar_configs/`` YAML (its streaming settings) into the ``diar`` block.

        The file comes from ``diar.model_config`` or, failing that, the ``diar_models`` section of the model
        registry. As for the other components, keys in the model YAML override the top-level config.
        """
        yaml_file_name = None
        if self.server_config.diar.get("model_config", None) is not None:
            yaml_file_name = os.path.basename(self.server_config.diar.model_config)
        elif self.use_model_registry:
            diar_models = self.model_registry.get("diar_models", None) or {}
            model_name = str(self.DIAR_MODEL)
            if model_name.endswith(".nemo"):
                # A local checkpoint matches the registry entry whose repository name it carries.
                model_name = os.path.splitext(os.path.basename(model_name))[0]
            for registry_name, entry in diar_models.items():
                if model_name in (registry_name, registry_name.split("/")[-1]):
                    yaml_file_name = entry.yaml_id
                    break
            else:
                logger.warning(
                    f"Diarization model {model_name} is not in the model registry ({list(diar_models)}); using the "
                    "streaming settings in the diar block of the server config."
                )

        if yaml_file_name is None:
            return
        diar_config_path = f"{os.path.abspath(self._server_base_path)}/server_configs/diar_configs/{yaml_file_name}"
        if not os.path.exists(diar_config_path):
            raise FileNotFoundError(f"Diarization config file not found at {diar_config_path}")
        diar_config = OmegaConf.load(diar_config_path)
        for key in diar_config:
            if key in self.server_config.diar and self.server_config.diar[key] != diar_config[key]:
                logger.info(
                    f"Diarization config field `{key}` is overridden from "
                    f"`{redact_value(key, self.server_config.diar[key])}` "
                    f"to `{redact_value(key, diar_config[key])}` by {diar_config_path}"
                )
            self.server_config.diar[key] = diar_config[key]
        logger.info(f"Final diarization config: {redact_secrets(self.server_config.diar)}")

    def _resolve_backchannel_phrases(self, backchannel_phrases):
        """Resolve ``turn_taking.backchannel_phrases_path`` to something usable.

        The setting is either an inline list of phrases, ``None``/``""`` to
        disable backchanneling, or a path to a YAML file. Only the path form
        needs resolving; the others are passed through untouched.

        A relative path is tried against the current working directory first,
        then against the server base directory, so the shipped config works
        whether the server is launched from the repo root or from
        ``examples/generic_voice_agent/server``.

        Raises:
            FileNotFoundError: If a path was given but exists at neither
                location. Failing here, naming both paths tried, beats letting
                it reach ``NeMoTurnTakingService`` — which used to report a bad
                path as "Invalid backchannel phrases of type <class 'str'>".
        """
        # Not a path: an inline list, or None/"" meaning "no backchanneling".
        # Guard before touching os.path, which raises TypeError on a ListConfig.
        if not isinstance(backchannel_phrases, str) or not backchannel_phrases:
            return backchannel_phrases

        if os.path.exists(backchannel_phrases):
            return backchannel_phrases

        tried = [backchannel_phrases]
        if not os.path.isabs(backchannel_phrases):
            resolved = os.path.join(self._server_base_path, backchannel_phrases)
            if os.path.exists(resolved):
                logger.debug(
                    f"Backchannel phrases path {backchannel_phrases} not found relative to the working "
                    f"directory; resolved against the server base path to {resolved}"
                )
                return resolved
            tried.append(resolved)

        raise FileNotFoundError(
            f"Backchannel phrases file not found. Tried: {', '.join(tried)}. Set "
            "turn_taking.backchannel_phrases_path to an existing YAML file, to an inline "
            "list of phrases, or to null to let any speech interrupt the bot."
        )

    def _configure_turn_taking(self):
        """Configure turn taking parameters."""
        turn_taking = self.server_config.turn_taking
        if "enabled" in turn_taking:
            logger.warning(
                "turn_taking.enabled is ignored, it was replaced by turn_taking.type: use `type: nemo` in "
                "place of `enabled: true`, and `type: speech_timeout` in place of `enabled: false`."
            )

        self.TURN_TAKING_TYPE = turn_taking.get("type", "nemo")
        available_types = ["nemo", "speech_timeout"]
        assert self.TURN_TAKING_TYPE in available_types, (
            f"Invalid turn taking type: {self.TURN_TAKING_TYPE}, only {available_types} are supported"
        )

        self.TURN_TAKING_USER_SPEECH_TIMEOUT = turn_taking.get("user_speech_timeout", 0.6)
        endpoint = turn_taking.get("end_of_turn", "vad")
        if endpoint not in ("vad", "smart_turn_v3") or (
            endpoint == "smart_turn_v3" and self.TURN_TAKING_TYPE != "nemo"
        ):
            raise ValueError(f"Invalid turn_taking.end_of_turn {endpoint!r} for {self.TURN_TAKING_TYPE}")
        if endpoint == "smart_turn_v3" and not 0 <= self.TURN_TAKING_USER_SPEECH_TIMEOUT < float("inf"):
            raise ValueError("user_speech_timeout must be finite and nonnegative")

        # Pipecat's watchdog force-ends a user turn after this many seconds without speech or transcripts.
        # Off by default (null or 0): an STT reply slower than the timeout landed in the next user turn. 0 is
        # mapped to None because pipecat would busy-loop on it.
        user_turn_stop_timeout = turn_taking.get("user_turn_stop_timeout", None)
        assert user_turn_stop_timeout is None or (
            isinstance(user_turn_stop_timeout, (int, float))
            and not isinstance(user_turn_stop_timeout, bool)
            and user_turn_stop_timeout >= 0
        ), f"turn_taking.user_turn_stop_timeout must be null or a number >= 0, got {user_turn_stop_timeout!r}"
        self.TURN_TAKING_USER_TURN_STOP_TIMEOUT = float(user_turn_stop_timeout) if user_turn_stop_timeout else None

        if self.TURN_TAKING_TYPE == "nemo":
            self.TURN_TAKING_BACKCHANNEL_PHRASES_PATH = self._resolve_backchannel_phrases(
                turn_taking.backchannel_phrases_path
            )
            self.TURN_TAKING_MAX_BUFFER_SIZE = turn_taking.max_buffer_size
            self.TURN_TAKING_BOT_STOP_DELAY = turn_taking.bot_stop_delay
        else:
            self.TURN_TAKING_BACKCHANNEL_PHRASES_PATH = ""
            self.TURN_TAKING_MAX_BUFFER_SIZE = 0
            self.TURN_TAKING_BOT_STOP_DELAY = 0.0

    def _configure_llm(self):
        """Configure LLM parameters."""
        llm_model_id = self.server_config.llm.model
        is_registry_model = False
        yaml_file_name = None
        # Try to get LLM config file name from server config first
        if self.server_config.llm.get("model_config", None) is not None:
            yaml_file_name = os.path.basename(self.server_config.llm.model_config)
        elif self.use_model_registry:
            # Get LLM configuration from registry
            if llm_model_id in self.model_registry.llm_models:
                yaml_file_name = self.model_registry.llm_models[llm_model_id].yaml_id
                is_registry_model = True
            else:
                logger.warning(
                    f"LLM model {llm_model_id} is not included in the model registry. "
                    f"Please make sure the server config ({self._server_config_path}) "
                    "contains all the necessary configurations."
                )

        if yaml_file_name is not None:
            # Load and merge LLM configuration
            llm_config_path = f"{os.path.abspath(self._server_base_path)}/server_configs/llm_configs/{yaml_file_name}"

            if (
                is_registry_model
                and self.model_registry.llm_models[llm_model_id].get("reasoning_supported", False)
                and self.server_config.llm.get("enable_reasoning", False)
            ):
                llm_config_path = llm_config_path.replace(".yaml", "_think.yaml")

            if not os.path.exists(llm_config_path):
                raise FileNotFoundError(f"LLM config file not found at {llm_config_path}")
            logger.info(f"Loading LLM config from: {llm_config_path}")

            llm_config = OmegaConf.load(llm_config_path)
            # merge llm config with server config
            # print the override keys
            for key in llm_config:
                if key in self.server_config.llm and self.server_config.llm[key] != llm_config[key]:
                    logger.info(
                        f"LLM config field `{key}` is overridden from "
                        f"`{redact_value(key, self.server_config.llm[key])}` to "
                        f"`{redact_value(key, llm_config[key])}` by {llm_config_path}"
                    )
                self.server_config.llm[key] = llm_config[key]

        logger.info(f"Final LLM config: {redact_secrets(self.server_config.llm)}")

        # Configure system prompt
        self.SYSTEM_ROLE = self.server_config.llm.get("system_role", "system")
        if self.server_config.llm.get("system_prompt", None) is not None:
            self.SYSTEM_PROMPT = resolve_prompt(self.server_config.llm.system_prompt)
        else:
            logger.info(f"No system prompt provided, using default system prompt: {self.SYSTEM_PROMPT}")

        self.SYSTEM_PROMPT_SUFFIX = ""
        if self.server_config.llm.get("system_prompt_suffix", None) is not None:
            self.SYSTEM_PROMPT += "\n" + self.server_config.llm.system_prompt_suffix
            self.SYSTEM_PROMPT_SUFFIX = self.server_config.llm.system_prompt_suffix
            logger.info(f"Adding system prompt suffix: {self.server_config.llm.system_prompt_suffix}")

        logger.info(f"System prompt: {self.SYSTEM_PROMPT}")

    def _configure_tts(self):
        """Configure TTS parameters."""
        tts_model_id = self.server_config.tts.model
        yaml_file_name = None
        # Try to get TTS config file name from server config first
        if self.server_config.tts.get("model_config", None) is not None:
            yaml_file_name = os.path.basename(self.server_config.tts.model_config)
        elif self.use_model_registry:
            # Get TTS configuration from registry
            if tts_model_id in self.model_registry.tts_models:
                yaml_file_name = self.model_registry.tts_models[tts_model_id].yaml_id
            else:
                message = (
                    f"TTS model {tts_model_id} is not in model registry: {self.model_registry.tts_models}, "
                    f"please make sure the server config ({self._server_config_path}) "
                    "contains all the necessary configurations."
                )
                logger.warning(message)

        if yaml_file_name is not None:
            tts_config_path = f"{os.path.abspath(self._server_base_path)}/server_configs/tts_configs/{yaml_file_name}"
            if not os.path.exists(tts_config_path):
                raise FileNotFoundError(f"TTS config file not found at {tts_config_path}")
            tts_config = OmegaConf.load(tts_config_path)

            # merge tts config with server config
            for key in tts_config:
                if key in self.server_config.tts and self.server_config.tts[key] != tts_config[key]:
                    logger.info(
                        f"TTS config field `{key}` is overridden from "
                        f"`{redact_value(key, self.server_config.tts[key])}` to "
                        f"`{redact_value(key, tts_config[key])}` by {tts_config_path}"
                    )
                self.server_config.tts[key] = tts_config[key]

        logger.info(f"Final TTS config: {redact_secrets(self.server_config.tts)}")

        # Extract TTS parameters
        self.TTS_MAIN_MODEL_ID = self.server_config.tts.get("main_model_id", None)
        self.TTS_SUB_MODEL_ID = self.server_config.tts.get("sub_model_id", None)
        self.TTS_DEVICE = self.server_config.tts.get("device", None)

        # Handle optional TTS parameters
        self.TTS_THINK_TOKENS = self.server_config.tts.get("think_tokens", None)
        if self.TTS_THINK_TOKENS is not None:
            self.TTS_THINK_TOKENS = OmegaConf.to_container(self.TTS_THINK_TOKENS)

        self.TTS_EXTRA_SEPARATOR = self.server_config.tts.get("extra_separator", None)
        if self.TTS_EXTRA_SEPARATOR is not None:
            self.TTS_EXTRA_SEPARATOR = OmegaConf.to_container(self.TTS_EXTRA_SEPARATOR)

    def get_server_config(self) -> OmegaConf:
        """Get the complete server configuration."""
        return self.server_config

    def get_model_registry(self) -> Dict[str, Any]:
        """Get the model registry configuration."""
        return self.model_registry

    def get_vad_params(self) -> VADParams:
        """Get VAD parameters."""
        return self.vad_params

    def get_stt_params(self) -> NeMoSTTInputParams:
        """Get STT parameters."""
        return self.stt_params

    def get_diar_params(self) -> NeMoDiarInputParams:
        """Get diarization parameters."""
        return self.diar_params
