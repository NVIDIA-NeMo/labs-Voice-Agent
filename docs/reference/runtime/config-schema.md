{/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/}

# Server Config Schema

This reference lists every YAML server-configuration key that NeMo Labs Voice Agent reads, including its
type, default, and consumer. The content is derived from
`examples/generic_voice_agent/server/server_configs/default.yaml`,
`nemo_voice_agent/utils/config_manager.py`, `nemo_voice_agent/pipecat/services/nemo/builders.py`, and the
three service factories: `get_stt_service_from_config`, `get_llm_service_from_config`, and
`get_tts_service_from_config`.

For task-oriented editing instructions, refer to
[Server Configuration](../../build-voice-agents/configure/server-config.md).

**This reference is hand-maintained.** The configuration uses plain OmegaConf dictionaries that each call
site reads with `.get()`, so no schema class is available to generate the tables. Treat the named source
files as authoritative, and open an issue if you find drift.

## How a Config Resolves

The server resolves a configuration in the following order before any service builders consume it.

1. `ConfigManager` loads the top-level YAML (`SERVER_CONFIG_PATH`, else `server_configs/default.yaml`) and
   resolves all OmegaConf interpolation such as `${llm.temperature}`.
2. For each of `stt`, `llm`, `tts`, and `diar` (only when `diar.enabled` is true) it picks a sub-config: the
   **basename** of that block's `model_config` key, else the `yaml_id` from `model_registry.yaml` when
   `server.use_model_registry` is true. Only the basename is used — the file is always loaded from
   `<server_base_path>/server_configs/{stt,llm,tts,diar}_configs/`.
3. **The sub-config overwrites the top-level block**, key by key. Setting a key in `default.yaml` that the
   sub-config also sets has no effect. Overrides are logged at INFO.
4. The server logs the fully resolved configuration at startup as `Server config: ...`. Use that entry to
   confirm which values took effect. Any non-empty `api_key` or `*_api_key` value appears as `<redacted>`,
   and so does an `--api-key` value inside `llm.vllm_server_params`.

"Required" below means the code reads the key without a fallback, so the server raises if it is missing.

## server

The `server` block controls model-registry lookup and evaluation-server logging and startup behavior.

| Key | Type | Default | Consumed by |
| --- | --- | --- | --- |
| `use_model_registry` | bool | `true` | `ConfigManager` — gates loading `model_registry.yaml` |
| `log_file` | string | `"bot_server.log"` | `resolve_log_file_path` in `builders.py`; `evaluation/bot_server.py` |
| `log_level` | string | `"DEBUG"` | same |
| `create_new_log` | bool | `false` | same — roll the previous log aside on startup |
| `overwrite_existing_log` | bool | `false` | `overwrite_existing_log` in `builders.py` — delete (true) vs. rename (false) |
| `talk_first` | bool | `true` | `evaluation/bot_server.py` — queue the first LLM turn on client-ready |

The example server `examples/generic_voice_agent/server/server.py` calls `setup_logging()` with no arguments
and passes `talk_first=True` literally. The five logging and `talk_first` keys above therefore take effect
only in `evaluation/bot_server.py` or in your own bot script that wires them through the builders.

## transport

The `transport` block controls WebSocket audio framing, sample rates, and optional audio recording.

| Key | Type | Default | Consumed by |
| --- | --- | --- | --- |
| `audio_out_10ms_chunks` | int | required (shipped: `8`) | `build_ws_transport` — larger values reduce TTS glitches |
| `audio_in_sample_rate` | int | `16000` | `build_ws_transport`, `build_vad_analyzer` |
| `audio_out_sample_rate` | int or null | `null` | `build_ws_transport` |
| `audio_in_frame_len_secs` | float | `0.016` | `ConfigManager` — websocket frame length feeding STT buffering |
| `record_audio_data` | bool | `false` | `build_audio_logger` — returns `None` when false |
| `audio_log_dir` | string | `"./audio_logs"` | `build_audio_logger` |

Refer to [Audio Logging](../../build-voice-agents/configure/audio-logging.md) for the on-disk layout.

## vad

The code reads all four voice activity detection (VAD) keys without a fallback and passes them to Pipecat's
`VADParams`. VAD is not optional:
`build_vad_analyzer` always returns a `SileroVADAnalyzer`.

| Key | Type | Shipped value | Meaning |
| --- | --- | --- | --- |
| `confidence` | float | `0.6` | speech-vs-nonspeech threshold |
| `start_secs` | float | `0.1` | minimum speech before user-start |
| `stop_secs` | float | `1.2` | minimum silence before the VAD reports the user stopped speaking |
| `min_volume` | float | `0.2` | microphone volume gate |

`stop_secs` is not the whole end-of-turn latency, and what it leaves out depends on `turn_taking.type`:

- With `turn_taking.type: nemo`, ASR can end a turn with `<EOU>`. Otherwise the default `end_of_turn: vad`
  closes the turn at VAD stop. With `end_of_turn: smart_turn_v3`, VAD stop triggers a local model prediction.
  A complete prediction closes the turn early. Continued silence closes it after a further `user_speech_timeout`.
- With `turn_taking.type: speech_timeout`, Pipecat's `SpeechTimeoutUserTurnStopStrategy` starts two timers
  when that frame arrives and ends the turn only once both have elapsed and at least one transcript has
  arrived. The wait after the VAD frame is therefore
  `max(user_speech_timeout, max(0, stt.ttfs_p99_latency - vad.stop_secs))`, and the user turn ends
  `vad.stop_secs` plus that wait after the last speech. For `default_nvidia.yaml`, which pairs
  `stop_secs: 0.2` with `user_speech_timeout: 0.6` and an unset `ttfs_p99_latency` that Pipecat substitutes
  with 1.0, the wait is between 0.6 and 0.8 seconds, so the turn ends 0.8 to 1.0 seconds after the last
  speech. With `stt.type: nemo_speechlm` and a non-omni LLM, the builder uses the
  `SegmentedSTTUserTurnStopStrategy` subclass, which also waits until every VAD segment in the turn is
  transcribed. Refer to
  [Turn Taking](../../about/core-concepts/speech-pipeline/turn-taking.md) for the worked cases.

Tune `stop_secs` and `user_speech_timeout` together when you chase end-of-turn latency.

`vad.type` appears in the shipped configs but is not read by any code — Silero is always used.

## stt

The `stt` block selects and configures the local or hosted speech-to-text (STT) backend.

| Key | Type | Default | Consumed by |
| --- | --- | --- | --- |
| `type` | `nemo` \| `nemo_speechlm` \| `nvidia` | required | `get_stt_service_from_config` (asserted); `build_context_and_aggregators` — `nemo_speechlm` selects `SegmentedSTTUserTurnStopStrategy` under `turn_taking.type: speech_timeout` with a non-omni LLM |
| `model` | string | required | all three backends |
| `model_config` | path | none | `ConfigManager` — basename selects the file under `stt_configs/` |
| `device` | string | required for `nemo` | `NemoSTTService` |
| `sample_rate` | int | `16000` | all three backends |
| `att_context_size` | list | `[70, 1]` | `NeMoSTTInputParams` — left/right streaming context |
| `frame_len_in_secs` | float | `0.08` | `NeMoSTTInputParams` |
| `audio_chunk_size_in_secs` | float | `0.08` | derives `buffer_size` when it is unset |
| `buffer_size` | int | `audio_chunk_size_in_secs // transport.audio_in_frame_len_secs` | `NeMoSTTInputParams` |
| `ignore_eou_eob` | bool | `false` | `NemoSTTService` — ignore end-of-utterance/barge-in tokens |
| `ttfs_p99_latency` | float or null | `null` | `NemoSTTService` |
| `base_url` | string | `"http://localhost:8000/v1"` | `nemo_speechlm` backend — OpenAI-compatible SpeechLM endpoint |
| `generation_kwargs` | dict | `{"chat_template_kwargs": {"enable_thinking": false}}` | `nemo_speechlm` backend — merged over the default and forwarded as `extra_body` |
| `max_tokens_per_sec` | float or null | `null` | `NemoSpeechLMSTTService` — caps `max_tokens` at `audio_duration_seconds * max_tokens_per_sec`, floored at 16 tokens. Unset keeps the flat budget. With no configured `max_tokens`, the derived value is sent on its own |
| `system_prompt` | string | `"You are a helpful assistant. /no_think"` | `nemo_speechlm` backend — path-or-literal, resolved by `resolve_prompt` |
| `user_prompt` | string | `NemoSpeechLMSTTService.DEFAULT_USER_PROMPT` | `nemo_speechlm` backend — the verbatim-transcript instruction sent after the audio; path-or-literal, resolved by `resolve_prompt` |
| `api_key_env_var` | string | none | `nemo_speechlm` backend — environment variable holding the API key when `api_key` is unset |
| `server` | string | `"grpc.nvcf.nvidia.com:443"` | `nvidia` backend only |
| `function_id` | string | value in `default_nvidia.yaml` | `nvidia` backend — paired with `model`; change both together |
| `language` | string | `"en-US"` | `nvidia` backend |
| `api_key` | string | `"None"`, overridden by `NVIDIA_API_KEY` | `nvidia` backend; also read by `nemo_speechlm`, which falls back to `api_key_env_var` |

For more detail, refer to [ASR](../../about/core-concepts/speech-pipeline/asr.md).

## diar

The `diar` block enables speaker diarization and sets its model, detection, and streaming parameters. The
streaming keys are lengths in 80 ms model frames. `ConfigManager` reads each of them with a `null` fallback and
passes it to `NeMoDiarInputParams`, and a `null` value keeps the `DiarizationConfig` default that the table
lists.

| Key | Type | Default | Consumed by |
| --- | --- | --- | --- |
| `enabled` | bool | required | `ConfigManager`, `build_diar` — returns `None` when false |
| `model` | string | required when enabled (shipped: `nvidia/Nemotron-3-Diarization`) | `NemoDiarService`; also the registry lookup key under `diar_models` |
| `model_config` | path | none | `ConfigManager` — basename selects the file under `diar_configs/`; setting it short-circuits registry lookup |
| `threshold` | float | required when enabled (shipped: `0.5`) | `NeMoDiarInputParams` — lower is more sensitive |
| `frame_len_in_secs` | float | required when enabled (shipped: `0.08`) | `NeMoDiarInputParams`; must equal the model's encoder frame, or the service raises a `ValueError` at startup |
| `spkcache_len` | int or null | `null` (188) | speaker cache length |
| `fifo_len` | int or null | `null` (188) | first-in, first-out (FIFO) queue length |
| `spkcache_update_period` | int or null | `null` (the checkpoint's value) | frames moved from the FIFO queue into the speaker cache per update |
| `chunk_len` | int or null | `null` (sliding window) | `NemoDiarService` — a non-null value selects `NeMoChunkedStreamingDiarService` |
| `chunk_right_context` | int or null | `null` (7) | look-ahead frames per chunk; chunked streaming only |

The shipped `default.yaml` sets none of the streaming keys. With `server.use_model_registry: true`, the
`diar_models` registry section maps its `nvidia/Nemotron-3-Diarization` model to
`diar_configs/nemotron_3_diarization.yaml`, which sets `spkcache_len: 264`, `fifo_len: 264`,
`spkcache_update_period: 222`, `chunk_len: 3`, and `chunk_right_context: 1`. The shipped server therefore runs
chunked streaming. The registry maps `nvidia/diar_streaming_sortformer_4spk-v2.1` and
`nvidia/diar_streaming_sortformer_4spk-v2` to `diar_configs/diar_streaming_sortformer_4spk.yaml`, which sets
no keys, so those models use the defaults in this table. A diarization model that is missing from the registry
logs a warning and uses the `diar` block as it is.

`diar.type` and `diar.device` are present in the shipped configs but not read: `build_diar` reuses
`stt.device` for the diarizer. For more detail, refer to
[Diarization](../../about/core-concepts/speech-pipeline/diarization.md).

## turn_taking

The `turn_taking` block selects the turn-detection strategy, then tunes the one you select.

| Key | Type | Default | Consumed by |
| --- | --- | --- | --- |
| `type` | `nemo` \| `speech_timeout` | `nemo` | `ConfigManager` (asserted), `build_turn_taking` — returns `None` for `speech_timeout` |
| `backchannel_phrases_path` | path, list, or null | required for `nemo` | `NeMoTurnTakingService`; a relative path is tried against the CWD then the server base dir, and a missing file raises |
| `max_buffer_size` | int | required for `nemo` (shipped: `2`) | completed-word count at which an utterance interrupts the bot before `<EOU>`, regardless of backchannel matching; a speaker tag is not counted |
| `multi_speaker_turns` | bool | `false` | `NeMoTurnTakingService` uses timed ASR and diarization evidence to label successive speakers in a final transcript. Refer to [Multiple Speakers in One Turn](../../about/core-concepts/speech-pipeline/diarization.md#multiple-speakers-in-one-turn). |
| `bot_stop_delay` | float or null | required for `nemo` (shipped: `0.5`) | seconds of server and client audio slack before bot-stop is honored; `null` behaves like `0` (no slack) |
| `end_of_turn` | `vad` \| `smart_turn_v3` | `vad` | NeMo endpoint detector for a VAD pause |
| `user_speech_timeout` | float | `0.6` | Extra silence after VAD stop for `type: speech_timeout` or the fallback deadline for NeMo Smart Turn v3 |
| `user_turn_stop_timeout` | float or null | `null` (watchdog off) | `build_context_and_aggregators` — `LLMUserAggregatorParams.user_turn_stop_timeout`; `null` or `0` disables Pipecat's watchdog; applies to both types |

`type` also decides which component owns turn detection, because exactly one of them may emit the user-turn
frames:

- `nemo` — `build_turn_taking` returns a `NeMoTurnTakingService` that emits the frames, and
  `build_context_and_aggregators` gives the user aggregator `ExternalUserTurnStrategies` so it stays quiet.
- `speech_timeout` — the pipeline has no turn-taking stage, and the user aggregator derives the turn from VAD
  with `VADUserTurnStartStrategy` and `SpeechTimeoutUserTurnStopStrategy`. With `stt.type: nemo_speechlm` and a
  non-omni LLM, the stop strategy is the `SegmentedSTTUserTurnStopStrategy` subclass. It holds the turn until
  every VAD segment is transcribed, and it gives up on a transcription that has not returned 10 seconds after
  the latest VAD stop. No key in this block configures it. Refer to
  [Multi-Segment Turns](../../about/core-concepts/speech-pipeline/turn-taking.md#multi-segment-turns).

`user_turn_stop_timeout` applies under either type. Pipecat defaults its user-turn watchdog to 5.0 seconds.
`ConfigManager` instead resolves an absent key, `null`, or `0` to `None`, so the watchdog is off. A user turn
then ends only when its stop strategy fires. For the trade-off, refer to
[Turn Taking](../../about/core-concepts/speech-pipeline/turn-taking.md#user-turn-watchdog).

The boolean `enabled` key that this block used before is gone. `ConfigManager` ignores it and logs a warning
naming the mapping when a config still sets it, so a stale config silently falls back to the `nemo` default.
Replace `enabled: true` with `type: nemo`, and `enabled: false` with `type: speech_timeout`. For more detail, refer to
[Turn Taking](../../about/core-concepts/speech-pipeline/turn-taking.md).

## llm

The `llm` block selects and configures the large language model (LLM) backend. The following keys apply to
all backends:

| Key | Type | Default | Consumed by |
| --- | --- | --- | --- |
| `type` | `auto` \| `hf` \| `vllm` \| `nvidia` | required | `get_llm_service_from_config`; `auto` probes vLLM and falls back to HF |
| `model` | string | required | `ConfigManager`, all backends |
| `model_config` | path | none | `ConfigManager` — basename selects the file under `llm_configs/`; setting it short-circuits registry lookup |
| `dtype` | string | required for `hf` and `vllm` | HF service; prefixed onto `vllm_server_params` as `--dtype` when absent there |
| `device` | string | required for `hf` | HF service |
| `system_prompt` | string or path | built-in fallback | `ConfigManager` — read as a file if the value is an existing path, else used literally |
| `system_role` | string | `"system"` | `ConfigManager` — use `"user"` for models without a system role |
| `system_prompt_suffix` | string | none | `ConfigManager` — appended to the prompt on a new line |
| `enable_reasoning` | bool | `false` | `ConfigManager` — swaps to the sibling `*_think.yaml` only for registry-resolved models whose entry sets `reasoning_supported: true` |
| `enable_tool_calling` | bool | `false` | `server.py` — gates `register_direct_tools_to_llm` |
| `function_call_timeout_secs` | float or null | `10.0` | all backends; `null` restores Pipecat's unbounded wait |
| `inject_dummy_user_message` | bool | `false` | `build_context_and_aggregators` |
| `dummy_user_message` | string | `"Hello."` | `build_context_and_aggregators`, only when the above is true |

Hugging Face backend:

| Key | Type | Default |
| --- | --- | --- |
| `generation_kwargs` | dict | `{}` — passed to `model.generate()` |
| `apply_chat_template_kwargs` | dict | none — passed to `tokenizer.apply_chat_template()`; `tokenize` is forced off |
| `reasoning_budget` | int | `0` |

vLLM backend, described in [vLLM](../../build-voice-agents/model-serving/vllm.md):

| Key | Type | Default |
| --- | --- | --- |
| `api_key` | string | `"None"` |
| `base_url` | string | `"http://localhost:8000/v1"` |
| `organization` | string | `"None"` |
| `project` | string | `"None"` |
| `default_headers` | dict | none |
| `start_vllm_on_init` | bool | `false` |
| `vllm_server_params` | string | none — appended to `vllm serve <model>` |
| `vllm_generation_params` | dict | Pipecat defaults — cast to `OpenAILLMService.Settings`; put model-specific fields under its `extra` sub-key |

NVIDIA hosted backend, described in [NVIDIA NIM](../../build-voice-agents/model-serving/nvidia-nim.md):

| Key | Type | Default |
| --- | --- | --- |
| `base_url` | string | `"https://integrate.api.nvidia.com/v1"` |
| `api_key` | string | `"None"`; `NVIDIA_API_KEY` wins, or `NVIDIA_INFERENCE_API_KEY` when `base_url` is `https://inference-api.nvidia.com/v1`. Both endpoints raise if the key is unset |
| `default_headers` | dict | none |
| `nvidia_generation_params` | dict | Pipecat defaults — same `Settings` cast and `extra` sub-key as vLLM |

Omni and multimodal keys, read by `server.py` to insert a `UserAudioBuffer` and described in
[Multimodal](../../about/core-concepts/language-models/multimodal.md):

| Key | Type | Default |
| --- | --- | --- |
| `is_omni_model` | bool | `false` — the switch that inserts the buffer; `build_context_and_aggregators` also reads it to end user turns without waiting for a transcript |
| `pre_cache_duration_secs` | float | `0.3` |
| `use_stt_transcript` | bool | `false` |
| `keep_only_last_audio_turn` | bool | `false` |
| `text_prompt_for_audio` | string | none |
| `text_prompt_for_transcript` | string | none — used in the audio message when `use_stt_transcript` is true, and always in the `keep_only_last_audio_turn` stand-in |

## tts

The `tts` block selects the text-to-speech (TTS) backend and configures its model, voice, and retry behavior.

| Key | Type | Default | Consumed by |
| --- | --- | --- | --- |
| `type` | `nemo` \| `nvidia` \| `nemotron` | required | `get_tts_service_from_config` (asserted); only `nvidia` selects the hosted service, the others dispatch on `model` |
| `model` | string | required | local types must be `fastpitch-hifigan`, `magpie`, or `kokoro` — the value selects the service class; for `nvidia` it is the NVCF model name |
| `model_config` | path | none | `ConfigManager` — basename selects the file under `tts_configs/` |
| `device` | string | `"cuda"` | local services |
| `main_model_id` | string | per sub-config | primary checkpoint (FastPitch, Magpie, or Kokoro repository ID) |
| `sub_model_id` | string or null | per sub-config | HiFi-GAN checkpoint, or the Kokoro voice |
| `speed` | float | `1.0` | Kokoro only (shipped Kokoro config: `1.25`) |
| `language` | string | `"en"` | Magpie local; `"en-US"` for the `nvidia` service |
| `speaker` | string | `"Sofia"` | Magpie local |
| `apply_TN` | bool | `true` | Local Magpie text normalization. For installation on ARM64, refer to [Text Normalization](../../about/core-concepts/speech-pipeline/tts.md#text-normalization). |
| `use_kv_cache` | bool or null | `null` | Magpie local — preserve the checkpoint's decoder cache setting; `true` or `false` overrides it |
| `compile_model` | bool | `false` | Magpie local — compile transformer forward passes before warmup; requires CUDA and adds startup cost |
| `stream_opening` | bool | `false` | Local Magpie sub-configuration. Set to `true` to stream audio in codec blocks for the first spoken segment of each assistant reply (experimental). |
| `think_tokens` | list or null | `null` | skip synthesis between the tokens, such as the `<think>` span |
| `ignore_strings` | list or null | `null` | characters stripped before synthesis (shipped: `*` and `<unk>`) |
| `server` | string | `"grpc.nvcf.nvidia.com:443"` | `nvidia` service |
| `function_id` | string | value in `default_nvidia.yaml` | `nvidia` service — paired with `model` |
| `voice_id` | string | `"Magpie-Multilingual.EN-US.Aria"` | `nvidia` service |
| `api_key` | string | `"None"`, overridden by `NVIDIA_API_KEY` | `nvidia` service |
| `max_retries` | int | `2` | `nvidia` service — retry a stream that failed before emitting audio; `0` for single-shot |
| `retry_backoff_secs` | float | `0.25` | `nvidia` service |

Text segmentation keys, read by `build_text_aggregator` for the `LLMTextProcessor` placed upstream of TTS.
The aggregator splits on the punctuation in `extra_separator`. Set `first_segment_words` to emit the
opening segment after that many complete, whitespace-delimited words if punctuation has not split it
earlier. Later segments use ordinary segmentation. With both keys set to `null` and
`use_legacy_eos_detection: false`, the aggregator buffers text until the final flush.

| Key | Type | Default |
| --- | --- | --- |
| `use_text_aggregator` | bool | `true` — false drops the processor from the pipeline entirely |
| `extra_separator` | list or null | `null` in code, but every shipped `tts_configs/*.yaml` sets `[',', '\n', '.', '?', '!', ';']` — extra punctuation to split on for lower first-audio latency |
| `first_segment_words` | positive integer or null | `null` (word-count splitting disabled) |
| `min_sentence_length` | int | `5` |
| `use_legacy_eos_detection` | bool | `false` |

## browser

Optional browser tools for the LLM, read by `build_browser_tools` in
`nemo_voice_agent/utils/tool_calling/web_tools.py`. The block is optional, and an unknown key or a value of the wrong type
raises an error at startup. The tools register only when `llm.enable_tool_calling` is also true. For the design and
limitations, refer to [Browser Tools](../../build-voice-agents/tools/browser-tools.md).

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | bool | `false` | Register the browser tools |
| `tools` | list | `[read]` | Tool groups to register; `read` returns the text of one web page, `search` returns web search results, and `interact` is a persistent browser that can click, type, and navigate |
| `search_providers` | list | `[yahoo, bing]` | Search engines that `search` tries, in order |
| `allowed_origins` | list | `[]` | Origins that the browser can open although they are not public, such as `http://localhost:3000` |
| `executable_path` | string | `""` | Chromium or Chrome binary to launch instead of the Playwright build |
| `blocked_selectors` | list | `[]` | CSS selectors of controls that `interact` refuses to act on |
| `settle_ms` | int | `600` | Milliseconds that `interact` waits after an action before it observes the page |
| `concise_type_result` | bool | `false` | After a `type` action, return a short confirmation instead of a page snapshot |
| `warm_start` | bool | `false` | Start the interactive browser with the server and after each reset |
| `start_url` | string | `""` | Page that a warm-started browser opens |
| `cdp_url` | string | `""` | DevTools address of a running Chrome that `interact` works in, such as `http://127.0.0.1:9222` |
| `highlight` | bool | `false` | Outline the element that `interact` is about to use |
| `fast_actions` | bool | `false` | Resolve `css=` targets and click with one round trip to the browser |

## inspector

Optional pipeline events for the web client, read by `examples/generic_voice_agent/server/server.py`. Refer to
[Pipeline Inspector](../../build-voice-agents/extend/protocols/client-protocol.md#pipeline-inspector).

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | bool | `false` | Send model details, turn timing, and tool calls to the client. The live transcript works with either setting. |

## Related

Use these pages for task-oriented configuration guidance and related runtime references.

- [Server Configuration](../../build-voice-agents/configure/server-config.md) — editing workflow and precedence rules
- [Model Registry](../../build-voice-agents/configure/model-registry.md) — how `yaml_id` and `reasoning_supported` resolve
- [Prompts](../../build-voice-agents/configure/prompts.md) — `system_prompt` / `system_prompt_suffix` authoring
- [Environment Variables](environment.md) — `SERVER_CONFIG_PATH`, `NVIDIA_API_KEY`, ports
- [Tool Calling](../../build-voice-agents/tools/tool-calling.md) — what `llm.enable_tool_calling` turns on
- [Browser Tools](../../build-voice-agents/tools/browser-tools.md) — what the `browser` block turns on
- [Pipeline Inspector](../../build-voice-agents/extend/protocols/client-protocol.md#pipeline-inspector) — what the `inspector` block turns on
