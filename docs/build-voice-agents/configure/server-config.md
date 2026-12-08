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

# Server Config

The NeMo Labs Voice Agent server is driven entirely by one YAML file. This page walks through the
top-level blocks of `examples/generic_voice_agent/server/server_configs/default.yaml` and names the
builder that consumes each one.

## How the File Is Loaded

`ConfigManager` (`nemo_voice_agent/utils/config_manager.py`) loads the top-level YAML, then for the
`stt`, `llm`, and `tts` blocks, and for the `diar` block when diarization is enabled, merges in a
model-specific sub-config. `examples/generic_voice_agent/server/server.py` passes
`server_base_path=os.path.dirname(__file__)` and reads the config path from the `SERVER_CONFIG_PATH`
environment variable, defaulting to `<server dir>/server_configs/default.yaml`.

```bash
cd examples/generic_voice_agent/server
# Uses default server_configs/default.yaml if SERVER_CONFIG_PATH not specified: 
python server.py
# Or use a specific server cofnig pointed by SERVER_CONFIG_PATH:                                                   
# SERVER_CONFIG_PATH=./server_configs/default_nvidia.yaml python server.py
```

Three rules govern the merge:

- **The sub-config wins.** For every key present in the sub-YAML, `ConfigManager` assigns it over the
  top-level value and logs an `... is overridden from ... to ...` line. Editing a key in `default.yaml`
  that the sub-YAML also sets has no effect.
- **Only the basename of `model_config` matters.** The directory is fixed per component:
  `server_configs/stt_configs/`, `server_configs/llm_configs/`, `server_configs/tts_configs/`,
  `server_configs/diar_configs/`.
- **Interpolation in the top-level file is resolved eagerly at load** (`OmegaConf.to_container(..., resolve=True)`),
  while sub-config values are copied over unresolved and resolved lazily against the merged config. That is how
  `nemotron_3.5_lightning.yaml` can write `temperature: ${llm.temperature}` — it resolves to the `temperature: 1.0` the
  same sub-config contributed, since `default.yaml` defines no `llm.temperature` at all.

If a component omits `model_config` and `server.use_model_registry` is `true`, the model name is looked
up in `model_registry.yaml` instead. Refer to [Model Registry](model-registry.md).

## server

The `server` block controls model-registry resolution and the connection lifecycle.

| Key | Effect |
| --- | --- |
| `log_file`, `log_level` | Log destination and level. Consumed through `resolve_log_file_path` in `builders.py`; the example server calls `setup_logging()` with its own defaults (`bot_server.log`, `DEBUG`), which match the shipped values. The evaluation bot server honors them. |
| `create_new_log`, `overwrite_existing_log` | Whether a pre-existing log is rotated aside or deleted on startup. Read by `resolve_log_file_path` / `overwrite_existing_log`; used by `evaluation/bot_server.py`. |
| `use_model_registry` | Load `model_registry.yaml` and auto-resolve sub-configs for components that set no `model_config`. |
| `talk_first` | Whether the bot speaks first on client-ready. Read by `evaluation/bot_server.py`; the example `server.py` passes `talk_first=True` directly and ignores the YAML value. |

## transport

Consumed by `build_ws_transport` and `build_audio_logger`. The transport is
`SingleClientWebsocketServerTransport` from Pipecat: while a client is connected, a second connection is
closed with code `1013` and the incumbent is kept.

| Key | Effect |
| --- | --- |
| `audio_out_10ms_chunks` | Number of 10 ms chunks per outbound audio write. Larger values reduce TTS glitching at the cost of latency. Required — read as a direct attribute. |
| `record_audio_data` | Turns on the `AudioLogger`; when false, `build_audio_logger` returns `None`. |
| `audio_log_dir` | Directory for recorded WAV/metadata output. Refer to [Audio Logging](audio-logging.md). |
| `audio_in_sample_rate` | Optional. Input rate for both the transport and the VAD analyzer. Defaults to 16000. |
| `audio_out_sample_rate` | Optional. Output rate; defaults to `None`, which lets the TTS service decide. |
| `audio_in_frame_len_secs` | Optional. Inbound frame length used to derive the STT buffer size. Defaults to 0.016. |

## vad

Consumed by `build_vad_analyzer`, which always constructs a `SileroVADAnalyzer` — VAD cannot be turned
off on this pipeline, and `type: silero` is descriptive only. `build_vad_processor` wraps the analyzer in
the processor placed right after `transport.input()`.

| Key | Effect |
| --- | --- |
| `confidence` | Speech-probability threshold. |
| `start_secs` | Minimum speech duration before a user-started-speaking frame. |
| `stop_secs` | Minimum silence before a user-stopped-speaking frame. Lower it for faster turn ends, or raise it if the bot cuts you off. |
| `min_volume` | Microphone volume floor. |

All four are read as direct attributes and passed to Pipecat's `VADParams`, so all four must be present.

`stop_secs` is only part of the end-of-turn latency. With `turn_taking.type: speech_timeout`, the Pipecat stop
strategy starts its own timers when the VAD frame arrives, so the user turn ends at least
`vad.stop_secs + turn_taking.user_speech_timeout` after the last speech and can take longer while it waits
for a transcript. With `turn_taking.type: nemo`, only `stop_secs` applies. Change the two keys together, and
refer to [Turn Taking](../../about/core-concepts/speech-pipeline/turn-taking.md) for the exact expression.

## stt

Consumed by `build_stt` using `get_stt_service_from_config`. `type` accepts `nemo`, `nemo_speechlm`, or
`nvidia`. Any other
value raises. For details, refer to [ASR](../../about/core-concepts/speech-pipeline/asr.md).

| Key | Effect |
| --- | --- |
| `type` | `nemo` for a local NeMo streaming model, `nemo_speechlm` for an offline SpeechLM behind a vLLM endpoint, `nvidia` for a hosted Riva/NVCF endpoint. |
| `model` | Model identifier, for example `nvidia/parakeet_realtime_eou_120m-v1`. |
| `model_config` | Sub-config under `stt_configs/`, for example `nemo_cache_aware_streaming.yaml`, which supplies `att_context_size`, `frame_len_in_secs`, and `audio_chunk_size_in_secs`. |
| `device` | Torch device for the local model. Also used for diarization, as described below. |

For `type: nemo_speechlm`, the block instead points at a vLLM endpoint with `base_url`, `generation_kwargs`,
`system_prompt`, and `user_prompt`, as `server_configs/default_salm.yaml` shows. `max_tokens_per_sec` caps the
decode budget by audio duration, which contains the repetition hallucinations that a flat
`generation_kwargs.max_tokens` cannot. It is unset by default, and `default_salm.yaml` sets it to 20. Refer to
[ASR](../../about/core-concepts/speech-pipeline/asr.md#offline-speechlm-transcription).

For `type: nvidia`, the relevant keys are `language`, `model`, and `function_id` — the model name and
function id address one specific NVCF deployment and must be changed together. `NVIDIA_API_KEY` from the
environment takes precedence over any `api_key` in YAML.

## diar

Consumed by `build_diar`, which returns `None` when `enabled` is false, so the diarization stage drops
out of the pipeline entirely. Refer to
[Diarization](../../about/core-concepts/speech-pipeline/diarization.md).

| Key | Effect |
| --- | --- |
| `enabled` | Insert the Sortformer diarization stage. |
| `model` | Streaming diarization model. The shipped value is `nvidia/Nemotron-3-Diarization` (8 speakers). `nvidia/diar_streaming_sortformer_4spk-v2.1` (4 speakers) is the commented alternative. |
| `model_config` | Optional. Sub-config under `diar_configs/` that holds the model's streaming settings. When unset, the registry's `diar_models` section selects it. |
| `threshold` | Speaker-presence threshold; lower is more sensitive. |
| `frame_len_in_secs` | Frame length. It must equal the model's encoder frame (80 ms for both shipped models), or startup fails with a `ValueError`. |
| `spkcache_len`, `fifo_len`, `spkcache_update_period` | Optional. Speaker cache, FIFO queue, and cache update period, in 80 ms frames. |
| `chunk_len`, `chunk_right_context` | Optional. Setting `chunk_len` switches from sliding-window to chunked streaming with `chunk_right_context` look-ahead frames. |

The shipped `default.yaml` sets none of the optional keys. For its `nvidia/Nemotron-3-Diarization` model, the
registry merges `diar_configs/nemotron_3_diarization.yaml`, which sets all five streaming keys and overrides the
same keys in this block, so the shipped server runs chunked streaming.

Two keys in the shipped file are inert: `diar.device` is not read — `build_diar` runs the diarizer on
`stt.device` — and `diar.type` has no consumer.

## turn_taking

Consumed by `build_turn_taking`, which builds a `NeMoTurnTakingService` for `type: nemo` and returns `None`
for `type: speech_timeout`. The type also decides who emits user-turn frames. With `nemo`, the service emits
them and `build_context_and_aggregators` selects `ExternalUserTurnStrategies` for the aggregator. With
`speech_timeout`, the aggregator drives turns from VAD itself. With `stt.type: nemo_speechlm` and a non-omni
LLM, it also waits until every VAD segment of the turn is transcribed. Refer to
[Turn Taking](../../about/core-concepts/speech-pipeline/turn-taking.md) and
[Multi-Segment Turns](../../about/core-concepts/speech-pipeline/turn-taking.md#multi-segment-turns).

| Key | Effect |
| --- | --- |
| `type` | `nemo` for the `NeMoTurnTakingService`, or `speech_timeout` for Pipecat's VAD-driven strategies. Optional; omit to keep `nemo`. Any other value raises. |
| `backchannel_phrases_path` | For `nemo`. Path to a YAML list (the server ships `backchannel_phrases.yaml`), an inline list of phrases, or `null` to let any speech interrupt. A relative path is tried against the working directory, then the server directory, and raises `FileNotFoundError` naming both if neither exists. |
| `max_buffer_size` | For `nemo`. Word count above which speech interrupts the bot immediately, regardless of backchannel matching. |
| `multi_speaker_turns` | For `nemo`. Set to `true` to label successive speakers in one final transcript. Defaults to `false`. Refer to [Multiple Speakers in One Turn](../../about/core-concepts/speech-pipeline/diarization.md#multiple-speakers-in-one-turn). |
| `bot_stop_delay` | For `nemo`. Seconds of slack between server-side and client-side audio end. `0` or `null` treats the bot as stopped as soon as `BotStoppedSpeakingFrame` arrives. |
| `end_of_turn` | For `nemo`. The default `vad` ends the turn on VAD stop. Select `smart_turn_v3` to run the local Smart Turn v3 model at a pause. ASR can also end the turn with `<EOU>`. |
| `user_speech_timeout` | Seconds after VAD stop for `speech_timeout`, or the fallback wait for `smart_turn_v3`. Defaults to 0.6. |
| `user_turn_stop_timeout` | For both types. Seconds without speech or transcripts before Pipecat's watchdog ends an open user turn early. Defaults to `null`, which keeps the watchdog off, and `0` also turns it off. Refer to [User-Turn Watchdog](../../about/core-concepts/speech-pipeline/turn-taking.md#user-turn-watchdog). |

This block used a boolean `enabled` key before. A config that still sets it gets a startup warning naming the
mapping and falls back to the `nemo` default: use `type: nemo` in place of `enabled: true`, and
`type: speech_timeout` in place of `enabled: false`.

## llm

Consumed by `build_llm` using `get_llm_service_from_config`, and by `build_context_and_aggregators` for the
system message. Refer to [Large Language Model Backends](../../about/core-concepts/language-models/llm.md).

| Key | Effect |
| --- | --- |
| `type` | `auto`, `hf`, `vllm`, or `nvidia`. `auto` probes vLLM support for the model and falls back to Hugging Face. |
| `model` | Model ID. The shipped default is `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`. |
| `model_config` | Sub-config under `llm_configs/`. The default points at `nemotron_3.5_lightning.yaml`, which overrides `type` to `vllm` and turns on `enable_tool_calling`. |
| `device` | Torch device for the `hf` backend. |
| `enable_reasoning` | Swap to the sibling `*_think.yaml`, but only when the model was resolved through the registry and its entry sets `reasoning_supported: true`. An explicit `model_config` short-circuits the lookup — point `model_config` at the `_think.yaml` yourself. Refer to [Reasoning](../../about/core-concepts/language-models/reasoning.md). |
| `function_call_timeout_secs` | Seconds to wait for a tool call before giving up. Defaults to 10.0 here; set it to `null` for Pipecat's unbounded behavior. |
| `system_prompt` | Literal prompt text, or a path to a `.txt` file, which is read if the value names an existing file. Refer to [Prompts](prompts.md). |

Backend-specific keys arrive from the sub-config. `nemotron_3.5_lightning.yaml` adds `system_role`,
`system_prompt_suffix`, `enable_tool_calling`, `inject_dummy_user_message`, sampling knobs
(`temperature`, `top_k`, `top_p`, `min_p`, `max_new_tokens`), the vLLM endpoint (`api_key`, `base_url`),
`start_vllm_on_init`, `vllm_server_params`, and the `vllm_generation_params` block sent to the OpenAI
API. Because `start_vllm_on_init` is `false`, `python server.py` does not work by itself. Start vLLM first
with the flags from `vllm_server_params`:

```bash
vllm serve nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 \
  --trust-remote-code --tensor-parallel-size 1 --enable-prefix-caching \
  --max-num-seqs 1 --gpu-memory-utilization 0.8 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser nemotron_v3
```

Setting `llm.is_omni_model` inserts a `UserAudioBuffer` before the user aggregator, which reads the
`pre_cache_duration_secs`, `use_stt_transcript`, `keep_only_last_audio_turn`, `text_prompt_for_audio`,
and `text_prompt_for_transcript` keys. Because the buffer consumes every transcript, the user-turn stop
strategy then ends each turn without waiting for one. Refer to
[Multimodal](../../about/core-concepts/language-models/multimodal.md).

## tts

Consumed by `build_tts` (the synthesis service) and `build_llm_text_processor` (the upstream text
segmenter). `type` accepts `nemo`, `nvidia`, or `nemotron`. For `type: nemo`, the supported `model` values
are `kokoro`, `fastpitch-hifigan`, and `magpie`. Refer to
[TTS](../../about/core-concepts/speech-pipeline/tts.md).

| Key | Effect |
| --- | --- |
| `type`, `model`, `model_config`, `device` | Backend selection and the sub-config under `tts_configs/`. |
| `ignore_strings` | Tokens stripped before synthesis, for example `*` and `<unk>`. Also passed to the text aggregator. |
| `main_model_id`, `sub_model_id` | From the sub-config: the checkpoint and the voice, for example `hexgrad/Kokoro-82M` with `af_heart`. |
| `speed` | Speaking rate (Kokoro). |
| `use_kv_cache` | Local Magpie decoder cache override. `null` preserves the checkpoint setting; `true` or `false` overrides it. |
| `compile_model` | Local Magpie only. `false` by default; `true` compiles transformer forward passes on CUDA before warmup, increasing startup cost. |
| `stream_opening` | Set to `true` in the local Magpie sub-configuration to stream the first spoken segment of each assistant reply. This experimental option defaults to `false`. |
| `think_tokens` | Pair of markers whose enclosed span is skipped, so reasoning is never spoken. Set to `null` to think out loud. |
| `extra_separator` | Configured punctuation used to chunk LLM output into TTS segments. Omit `,` to disable comma splitting; the aggregator does not add omitted separators. |
| `first_segment_words` | Set a positive integer to send the opening segment to TTS after that many complete, whitespace-delimited words. Punctuation can split it earlier. Later segments follow ordinary segmentation. The default is `null`. |
| `use_text_aggregator` | Optional. Set false to drop the `LLMTextProcessor` and fall back to plain sentence splitting. `min_sentence_length` and `use_legacy_eos_detection` tune the aggregator. |

## The NIM Variant

`server_configs/default_nvidia.yaml` runs the same pipeline against hosted NVIDIA endpoints. The `stt.type`,
`llm.type`, and `tts.type` keys are all `nvidia`, and `NVIDIA_API_KEY` must be set. `diar.enabled` is
`false` and `turn_taking.type` is `speech_timeout`, so the pipeline has neither a diarization nor a
turn-taking stage and VAD alone drives turns. Its `vad.stop_secs: 0.2` and `user_speech_timeout: 0.6`
end a user turn 0.8 to 1.0 seconds after the last speech, the spread coming from the strategy's transcript
timer. Refer to [Turn Taking](../../about/core-concepts/speech-pipeline/turn-taking.md). The
`llm` block carries `base_url`, `system_role`, `system_prompt_suffix`, and a
`nvidia_generation_params` block instead of the vLLM ones. Because none of its models appear in
`model_registry.yaml` and none set `model_config`, `ConfigManager` logs a not-in-registry warning per
component and every key is taken from this one file. Refer to
[NVIDIA NIM](../model-serving/nvidia-nim.md).

## Next Steps

Continue with the guide for the component or behavior you need to refine:

- [Model Registry](model-registry.md) — how a model name resolves to a sub-config.
- [Prompts](prompts.md) — system prompt files and suffixes.
- [Config Schema](../../reference/runtime/config-schema.md) — full key reference.
- [Builders](../extend/pipelines/builders.md) — the functions that turn each block into a pipeline stage.
