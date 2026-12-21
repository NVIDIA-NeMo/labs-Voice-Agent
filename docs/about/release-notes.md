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

# Release Notes for NeMo Voice Agent

Dated feature updates for NeMo Labs Voice Agent appear newest first. This page is the documentation site's
canonical history of automatic speech recognition (ASR), large language model (LLM), text-to-speech (TTS),
and evaluation milestones.

There are no per-entry version tags: the package version is a single value declared in
`nemo_voice_agent/package_info.py` and exposed as `nemo_voice_agent.package_info.__version__`.
For changes after the most recent entry, refer to the repository commit history.

## Release History

The following table summarizes the dated project milestones documented on this page.

| Date | Highlights |
| --- | --- |
| 2026-12-18 | Pipeline inspector, optional browser tools, Smart Turn v3, streaming Magpie audio, and conversation reset fixes |
| 2026-12-03 | Dory support with vLLM 0.33, speaker handoffs and faster Magpie speech in the Nemotron demo, and fixes for turn-taking, evaluations, and weather reports |
| 2026-11-03 | Nemotron-3-Diarization is the new default diarization model (eight speakers); NeMo pinned to a NeMo Speech commit; utterance-scoped speaker tags |
| 2026-11-02 | Nemotron-3.5-Transcribe-30B-A4B offline speech recognition; named turn-taking modes; evaluation auto-retry and conversation-end policy |
| 2026-09-09 | `tau2_airline` scores NL assertions on 24 scenarios; task 39 gold-action correction |
| 2026-09-02 | Nemotron-3.5-Lightning-30B-A3B-NVFP4 is the new shipped default LLM; added Qwen3.6-35B-A3B and Qwen3.8-27B configs |
| 2026-08-06 | Graduated to a standalone repository |
| 2026-06-13 | Voice-agent evaluation harness with four benchmark domains |
| 2026-05-15 | Omni (multimodal) LLM support |
| 2026-01-26 | Nemotron-3-Nano-30B-A3B-BF16 LLM and Magpie multilingual TTS |
| 2025-12-31 | Tool-calling examples and diarization model upgrade |
| 2025-11-14 | Joint ASR and end-of-utterance detection |
| 2025-10-10 | Kokoro-82M TTS |
| 2025-10-03 | vLLM serving with automatic Hugging Face fallback |
| 2025-09-05 | First release |

## 2026-12-18 — Pipeline Inspector, Browser Tools, and Smart Turn v3

Set `inspector.enabled: true` in the example server config and reconnect the web client to open the
[Pipeline Inspector](../build-voice-agents/extend/protocols/client-protocol.md#pipeline-inspector).
Follow the live transcript by speaker and trace each reply on the timeline. You can check when the agent
detects the end of your turn, calls a tool, and sends the first audio. The inspector is off by default.
[Web client update (#82)](https://github.com/NVIDIA-NeMo/labs-Voice-Agent/pull/82)

The optional [browser tools](../build-voice-agents/tools/browser-tools.md) let the agent
[read webpages (#71)](https://github.com/NVIDIA-NeMo/labs-Voice-Agent/pull/71),
[search the web (#72)](https://github.com/NVIDIA-NeMo/labs-Voice-Agent/pull/72), and
[navigate, click, and type (#73)](https://github.com/NVIDIA-NeMo/labs-Voice-Agent/pull/73).
Browser tools are off by default. With tool calling enabled, set `browser.enabled: true` to enable
page reading. Add `search` or `interact` to `browser.tools` as needed. You can watch the agent
interact with a site in a [visible Chrome window (#74)](https://github.com/NVIDIA-NeMo/labs-Voice-Agent/pull/74).
The [example prompt (#75)](https://github.com/NVIDIA-NeMo/labs-Voice-Agent/pull/75) asks the agent to
wait for confirmation before submitting a form or making a purchase.

All four example server presets now use [Smart Turn v3 (#69)](https://github.com/NVIDIA-NeMo/labs-Voice-Agent/pull/69)
to decide whether a pause ends your turn. The local model checks after 200 ms of silence. If the
utterance sounds incomplete, the agent waits up to another 1.5 seconds for you to continue.
The [server logs](core-concepts/speech-pipeline/turn-taking.md#measuring-smart-turn-latency) show
what ended each turn and how long the decision took. NeMo configs that omit `turn_taking.end_of_turn`
keep voice activity detection (VAD) as the default.

The following changes also affect speech, conversation resets, and evaluations.

- **Example presets.** `default.yaml` now uses Nemotron Speech Streaming and labels speaker changes
  within a turn. `default_nemotron.yaml` switches from Magpie to Kokoro for speech synthesis.
- **Speech synthesis.** Magpie's example config sets `stream_opening: true` to enable experimental
  [streaming for the first segment (#63)](https://github.com/NVIDIA-NeMo/labs-Voice-Agent/pull/63)
  so playback can start before synthesis finishes. The optional `magpie-tn` dependency group supports
  [text normalization (#65)](https://github.com/NVIDIA-NeMo/labs-Voice-Agent/pull/65) for dates and amounts.
  The [setup guide](core-concepts/speech-pipeline/tts.md#text-normalization) covers Linux ARM64 on NVIDIA DGX Spark.
  Local TTS models also [strip Markdown (#67)](https://github.com/NVIDIA-NeMo/labs-Voice-Agent/pull/67)
  before speaking.
- **Group orders.** The [Fast Bites prompt (#64)](https://github.com/NVIDIA-NeMo/labs-Voice-Agent/pull/64)
  tells the agent to track each speaker's order and distinguish individual subtotals from the group total.
- **Conversation resets.** In the web client, [**Reset** (#66)](https://github.com/NVIDIA-NeMo/labs-Voice-Agent/pull/66)
  interrupts the reply, resets speech services, and triggers a fresh greeting on the same connection.
  [Evaluation bots (#68)](https://github.com/NVIDIA-NeMo/labs-Voice-Agent/pull/68) clear pending transcript
  text between scenarios so a previous reply cannot appear in the next transcript.

## 2026-12-03 — Dory Support, Faster Magpie TTS, Speaker Handoffs, and Turn-Taking Fixes

Nemotron Labs Dory 1.0 4B NVFP4 adds tool calling and an optional thinking mode. Select
`nemotron_labs_dory.yaml` for standard replies or `nemotron_labs_dory_think.yaml` for up to 2,048
reasoning tokens within a 4,096-token completion limit. Both configs use the same vLLM server.
[Dory serving guide](../build-voice-agents/model-serving/vllm.md#run-nemotron-labs-dory) ·
[Dory support (#62)](https://github.com/NVIDIA-NeMo/labs-Voice-Agent/pull/62)

Dory uses vLLM 0.33.0 and PyTorch 2.14.0. The project tracks NeMo Speech `main` and records its exact
commit in `uv.lock`. Run `uv sync --locked` to install the shared environment, including the Pillow
13.0.0 override for Pipecat 1.6.0. [Dependency update (#61)](https://github.com/NVIDIA-NeMo/labs-Voice-Agent/pull/61) ·
[Installation](../get-started/installation.md)

The `default_nemotron.yaml` demo combines Nemotron Speech Streaming, Nemotron-3-Diarization,
Nemotron-3.5-Lightning, and Magpie. It sets `turn_taking.multi_speaker_turns: true` so two people
can contribute to one turn and the final transcript labels the handoff.
[Nemotron demo (#60)](https://github.com/NVIDIA-NeMo/labs-Voice-Agent/pull/60) ·
[Speaker handoffs (#59)](https://github.com/NVIDIA-NeMo/labs-Voice-Agent/pull/59)

Magpie's example config sets `first_segment_words: 3` so synthesis can start before the first punctuation.
It also enables `compile_model` for faster synthesis after warmup and uses the checkpoint's speaker IDs
for all five named voices. [Magpie latency settings (#58)](https://github.com/NVIDIA-NeMo/labs-Voice-Agent/pull/58)

The following fixes affect live conversations and evaluation results.

- **Turn-taking.** During a multi-sentence reply, the agent continues to suppress configured
  backchannels such as “mmhmm” when speech resumes after a sentence boundary. Setting
  `turn_taking.bot_stop_delay: null` now selects zero delay.
  [Sentence boundaries (#50)](https://github.com/NVIDIA-NeMo/labs-Voice-Agent/pull/50) ·
  [Null delay (#51)](https://github.com/NVIDIA-NeMo/labs-Voice-Agent/pull/51)
- **Evaluation.** The `tau2_airline` tools store canonical identifiers when writing reservations, so
  differences in letter case no longer cause a database scoring mismatch. In `tau2_telecom`,
  customer lookup accepts US phone numbers with different separators or a leading country code of 1.
  [Airline writes (#54)](https://github.com/NVIDIA-NeMo/labs-Voice-Agent/pull/54) ·
  [Telecom lookups (#55)](https://github.com/NVIDIA-NeMo/labs-Voice-Agent/pull/55)
- **Weather.** The city weather tool can return conditions for haze and dust codes that previously
  caused requests to fail. [Weather tool fix (#52)](https://github.com/NVIDIA-NeMo/labs-Voice-Agent/pull/52)

## 2026-11-03 — Nemotron-3-Diarization Default Model and Utterance-Scoped Speaker Tags

The example server's default speaker diarization model changed from
`nvidia/diar_streaming_sortformer_4spk-v2.1` to `nvidia/Nemotron-3-Diarization`, which tells up to eight
speakers apart instead of four. `default.yaml` keeps `server.use_model_registry: true`, so the new
`diar_models` registry section merges `diar_configs/nemotron_3_diarization.yaml` into the `diar` block. That
file applies the ultra-low latency streaming settings from the model card, and the service runs chunked
streaming in `NeMoChunkedStreamingDiarService`. Speaker votes therefore arrive in bursts: the first after
320 ms of a voice activity detection (VAD) segment, and then every 240 ms. A vote can lag its audio by up to
320 ms plus inference time. The v2.1 model remains available as a commented alternative in `default.yaml` and
runs the sliding-window path as before.

No NeMo release on PyPI can load the new model, so `pyproject.toml` now installs `nemo-toolkit[asr,tts]` from
a pinned commit of the [NeMo Speech repository](https://github.com/NVIDIA-NeMo/Speech). Installation therefore
needs Git and access to `github.com`. An existing environment keeps NeMo 2.7.3 until you sync it, and the
server then fails at startup with `Error locating target 'nemo.collections.asr.modules.TransformerEncoder'`.
Run `bash install.sh` or `uv sync` again to update the environment, or set `diar.model` back to
`nvidia/diar_streaming_sortformer_4spk-v2.1` until you can.

This release also fixes speaker tags that bound to the wrong utterance, reported in
[GitHub issue 47](https://github.com/NVIDIA-NeMo/labs-Voice-Agent/issues/47). Before, a late diarization
result from an earlier turn could relabel the next utterance. Speaker evidence is now scoped to the VAD
segment that its audio came from, and results from an ended segment are dropped. The turn-taking service tags
each utterance with the speaker that holds most of its 80 ms speaker votes, so a brief interruption by
another speaker no longer relabels it.

Learn more: [Diarization](core-concepts/speech-pipeline/diarization.md) ·
[Turn taking](core-concepts/speech-pipeline/turn-taking.md) ·
[Model registry](../build-voice-agents/configure/model-registry.md) ·
[Installation](../get-started/installation.md) ·
[Troubleshooting](../troubleshooting/index.md)
## 2026-11-02 — Nemotron-3.5-Transcribe Offline Speech Recognition

NeMo Labs Voice Agent now supports
[NVIDIA-Nemotron-3.5-Transcribe-30B-A4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B)
for speech-to-text (STT). Nemotron-3.5-Transcribe is an open-weight, offline speech and audio model that
transcribes 40 languages. It is a Mamba-2 and Transformer hybrid mixture-of-experts (MoE) model with 34 billion
total parameters and about 4.3 billion active parameters, including its audio encoder.

The new `stt.type: nemo_speechlm` backend, `NemoSpeechLMSTTService`, sends each utterance to an
OpenAI-compatible vLLM endpoint that serves the model. Because the model is offline, the backend transcribes a
complete utterance after voice activity detection (VAD) reports the end of speech, instead of streaming partial
text.

To try it with the example server, complete the following steps:

1. Start the vLLM server for the agent LLM as
   [Start vLLM Yourself](../build-voice-agents/model-serving/vllm.md#start-vllm-yourself-shipped-default)
   describes. `default_salm.yaml` uses the same Nemotron-3.5-Lightning LLM at `http://localhost:8000/v1`.
2. Serve Nemotron-3.5-Transcribe with vLLM as the Quick Start on the model card describes, in an environment with
   the vLLM version and NeMo Speech plugin that the card lists. Add `--port 5002` to the Quick Start command.
   `default_salm.yaml` expects the server at `http://localhost:5002/v1` under the Quick Start's served model
   name, `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`, and the agent LLM already uses vLLM's default port
   8000. Alternatively, set `stt.model` and `stt.base_url` to match your server.
3. From `examples/generic_voice_agent/server/`, run
   `SERVER_CONFIG_PATH=./server_configs/default_salm.yaml python server.py`.

The Quick Start reserves 94 percent of GPU memory and the agent LLM reserves 80 percent, so run the two vLLM
servers on separate GPUs or lower their `--gpu-memory-utilization` values.

`default_salm.yaml` also sets the following values for offline transcription:

- `stt.max_tokens_per_sec: 20` caps the decode budget in proportion to the duration of the audio. On 10 seconds
  of audio, a repetition hallucination stops at 200 tokens instead of running to thousands.
- `stt.generation_kwargs.chat_template_kwargs.enable_thinking: false` keeps the model transcribing instead of
  answering the prompt as a chatbot would. The backend sends this flag by default, but a `chat_template_kwargs`
  block of your own replaces that default, so keep the flag in it.
- `vad.stop_secs: 1.2` with `turn_taking.type: speech_timeout` waits for a longer silence before transcribing,
  so each request usually carries a whole utterance rather than fragments.

This release also reworks turn taking, largely to support offline transcription:

- **Named turn-taking modes.** `turn_taking.type` replaces the boolean `turn_taking.enabled`. The `nemo` default
  runs the NeMo turn-taking service, and `speech_timeout` lets VAD end the user turn through Pipecat's
  `SpeechTimeoutUserTurnStopStrategy`. `ConfigManager` ignores a leftover `enabled` key and logs a warning, so a
  configuration with `enabled: false` now runs `nemo`. Replace it with `type: speech_timeout`.
- **Configurable speech timeout.** `turn_taking.user_speech_timeout`, 0.6 seconds by default, sets the extra
  silence that `speech_timeout` waits after `vad.stop_secs`. Pipecat already waited 0.6 seconds, so the key alone
  changes no timing. To shorten end-of-turn latency, the hosted `speech_timeout` configurations lower
  `vad.stop_secs`: `default_nvidia.yaml` from 1.0 to 0.2 seconds, `agent_nvidia.yaml` from 1.0 to 0.4,
  `agent_nvidia_omni.yaml` from 0.8 to 0.4, and `user_nvidia.yaml` from 1.5 to 0.9.
- **User-turn watchdog off by default.** Pipecat ends an open user turn after 5 seconds without activity, which
  sent a slow offline transcript to the next user turn. `turn_taking.user_turn_stop_timeout` now leaves that
  watchdog off in every configuration unless you set it to a positive number of seconds. As a trade-off, a
  non-omni turn whose transcription is empty or fails stays open until the user's next transcribed speech. Set
  the key to 5.0 to restore the previous behavior.
- **Multi-segment turns.** With `nemo_speechlm`, `speech_timeout`, and a non-omni LLM, a user turn no longer
  ends while one of its VAD segments is still being transcribed. The turn gives up on a segment 10 seconds after
  the latest VAD stop. A custom pipeline that uses `NemoSpeechLMSTTService` needs
  `SegmentedSTTUserTurnStopStrategy`, and a custom processor between the STT service and the user aggregator
  must forward `STTSegmentDoneFrame`.
- **Faster omni turns.** With an omni LLM under `speech_timeout`, the user turn now ends after `vad.stop_secs`
  plus `user_speech_timeout` instead of after the 5-second watchdog. The stop strategy no longer waits for a
  transcript that the omni pipeline consumes.

The evaluation harness has the following changes:

- `--conversation-end-policy` selects how the `clean_exit` signal is scored. The `tool-only` default still
  requires the agent to call the end-conversation tool. `valid-terminal-state` also accepts a successful end
  that the simulator reports, which then stops the scenario, or an inactivity timeout after a final user turn.
- `--inactivity-timeout`, 120 seconds by default, stops a scenario after that long without meaningful activity
  from either bot.
- The runner now re-runs a scenario that recorded zero conversation turns, once by default, instead of leaving
  it for a `--resume` run. `--no-auto-resume-on-stale` turns this off, `--max-auto-retries` caps the re-runs,
  and `--auto-retry-backoff-secs` sets the wait before each one. `--auto-resume-on-insufficient-turns` also
  re-runs scenarios below `--min-agent-turns`. The runner keeps each discarded attempt at
  `<scenario>.killed.autoretry<N>.<timestamp>/`, and `metrics.json` records `auto_retry_count`.
- `run_evaluation.py` now defaults `--min-agent-turns` to 2, down from 3. `check_resume.py` defaults to the same
  2 instead of 0, so it now flags stalled scenarios by default. It also lists scenarios that completed after an
  automatic retry.

The shipped model configurations have the following changes:

- The Nemotron-3.5-Lightning configurations, `nemotron_3.5_lightning.yaml` and its `_think.yaml` sibling, now
  sample with `temperature: 1.0` and no `top_k` limit, in place of 0.6 and 20.
- The hosted `default_nvidia.yaml` and `agent_nvidia.yaml` configurations, and the `llm.type: nvidia` fallback
  model, now use `nvidia/nemotron-3.5-lightning-30b-a3b` instead of `nvidia/nemotron-3-nano-30b-a3b`.
  `default_nvidia.yaml` passes `reasoning_budget` in place of `thinking_token_budget`.
- `default.yaml` lowers `vad.min_volume` from 0.4 to 0.2, so the default server detects quieter speech.

This release also includes the following fixes:

- A sentence that ends on a finished decimal, such as `It costs $3.14.`, now goes to text-to-speech (TTS) on
  its own instead of merging with the next sentence.
- The `reset` and `update_system_prompt` Real-Time Voice Interface (RTVI) actions now clear pending text from
  the user and assistant aggregators. Previously, the reset never ran, so an evaluation scenario could begin
  with text left over from the previous scenario.
- Logs and evaluation artifacts redact more API keys. `api_key` and `*_api_key` values in configuration log
  lines, `--api-key` in `llm.vllm_server_params` and in the captured vLLM output, and the judge key in
  `run_args.json` now appear as `<redacted>`. `Authorization` headers in `default_headers` are still logged.
  Services still receive the real keys.
- With `llm.start_vllm_on_init: true` and a vLLM API key, the readiness check now sends the key. Startup no
  longer waits the full hour for the server and then fails.

Learn more: [ASR](core-concepts/speech-pipeline/asr.md#offline-speechlm-transcription) ·
[Turn taking](core-concepts/speech-pipeline/turn-taking.md) ·
[Evaluation CLI](../reference/evaluation/eval-cli.md) ·
[Automatic in-run retry](../evaluate/run-evaluations/resume.md#automatic-in-run-retry) ·
[Scoring](../evaluate/understand-scoring/scoring.md) ·
[Security](../resources/contribute/security.md#handling-credentials) ·
[Serving with vLLM](../build-voice-agents/model-serving/vllm.md)

## 2026-09-09 — tau2_airline NL-Assertion Scoring and Task 39 Gold-Action Correction

The `tau2_airline` evaluation domain now scores an `NL_ASSERTION` signal on 24 of its 50 scenarios. Those
24 have no database-mutating reference action, so their expected database equals the seeded one and
`DB_STATE_MATCH` passed any agent that changed nothing — including one that greeted the caller and
immediately ended the call. Each now carries curated natural-language assertions, 84 in total and two to
nine per scenario, which the large language model (LLM) judge scores one verdict at a time. A scenario
passes only when the agent actually states the refusal or the fact under test. The remaining 26 scenarios
keep `(DB_STATE_MATCH, CLEAN_EXIT)` and are unaffected.

Unlike `tau2_retail`, which reads `evaluation_criteria.nl_assertions` from the upstream task file, airline
adopts a curated subset declared in `ADOPTED_NL_ASSERTIONS`. Upstream never scores its own airline
assertions, because all 50 tasks carry a `reward_basis` of `DB` and `COMMUNICATE` that excludes
`NL_ASSERTION`. An audit of all 123 upstream assertions found several that contradict the domain policy or
database, alongside many that only restate the reference actions.

Task 39's reference action `39_10` is also dropped before gold replay. It cancels a reservation that the
domain's own policy does not permit cancelling, which made the expected database reward a policy-violating
agent and penalize a correct one. That task's score is therefore intentionally no longer comparable to the
upstream published number; emptying the `GOLD_ACTION_DROPS` constant restores the previous behavior. Both
fixture files stay byte-identical to upstream, so the corrections live in code and re-imports cannot
overwrite them.

Learn more: [tau2_airline](../evaluate/domain-guides/tau2-airline.md) ·
[Scoring](../evaluate/understand-scoring/scoring.md) ·
[Benchmarks](../evaluate/understand-scoring/benchmarks.md)

## 2026-09-02 — Nemotron-3.5-Lightning Default LLM and New Qwen3.6-35B-A3B / Qwen3.8-27B Configs

The example server's shipped default LLM changed from `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4` to
`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`, a Mamba-2 and MoE hybrid with attention, 30 billion
total and 3 billion active parameters, NVFP4-quantized, with a context length of up to 1,000,000 tokens.
`default.yaml` now points `llm.model` and `llm.model_config` at
`llm_configs/nemotron_3.5_lightning.yaml` (and its `_think.yaml` reasoning sibling), which serve the model
through vLLM with the same `--tool-call-parser qwen3_coder` and `--reasoning-parser nemotron_v3` flags as
the previous default. The `nemotron_nano_v3.yaml` and `nemotron_nano_v3_think.yaml` configurations remain
available and supported; they are no longer the default.

This release also added two new Qwen LLM configs, both served through vLLM with
`--tool-call-parser qwen3_coder --reasoning-parser qwen3` and tool calling enabled:
`llm_configs/qwen3.6-35B-A3B.yaml` for `Qwen/Qwen3.6-35B-A3B` (a 35B-total/3B-active MoE model with a
262,144-token native context) and `llm_configs/qwen3.8-27B.yaml` for `Qwen/Qwen3.8-27B` (a 27B dense hybrid
Gated DeltaNet and Gated Attention model, also with a 262,144-token native context). Both ship `_think.yaml`
reasoning siblings and are registered in `model_registry.yaml` with `reasoning_supported: true`.

Learn more: [LLM backends](core-concepts/language-models/llm.md) · [Serving with vLLM](../build-voice-agents/model-serving/vllm.md)

## 2026-08-06 — Standalone Repository

NeMo Labs Voice Agent graduated out of
[NVIDIA-NeMo/Speech](https://github.com/NVIDIA-NeMo/Speech/tree/main/examples/voice_agent), where it had
lived as a sub-package. Development now occurs in its own repository. The Python package name
(`nemo_voice_agent`) and every import path are unchanged.

## 2026-06-13 — Evaluation Harness

This milestone shipped the two-bot evaluation harness. A simulated user bot talks to the agent under
test through a bridge that transfers audio between two WebSocket Pipecat servers and scores the outcome.

The release ported four benchmark domains:

| Domain | Scenarios | Upstream Source |
| --- | --- | --- |
| `eva_airline` | 50 | ServiceNow `eva` |
| `tau2_airline` | 50 | tau2-bench airline |
| `tau2_retail` | 114 | tau2-bench retail |
| `tau2_telecom` | 114 | tau2-bench telecom (dual-side: separate agent-side and user-side databases) |

`tau2_telecom` is registered twice — a second `tau2_telecom_workflow` family shares the same 114
upstream tasks and differs only in which policy file is rendered into the agent prompt.

Scoring is per-scenario: each scenario declares a `success_signals` whitelist over the six signals
`is_action_match`, `db_state_match`, `db_state_assertion`, `nl_assertion`, `judge_passed`, and
`clean_exit`.

Learn more: [Evaluation overview](../evaluate/index.md) ·
[Benchmarks](../evaluate/understand-scoring/benchmarks.md) · [Scoring](../evaluate/understand-scoring/scoring.md) ·
[eva_airline](../evaluate/domain-guides/eva-airline.md) ·
[tau2_airline](../evaluate/domain-guides/tau2-airline.md) ·
[tau2_retail](../evaluate/domain-guides/tau2-retail.md) ·
[tau2_telecom](../evaluate/domain-guides/tau2-telecom.md)

## 2026-05-15 — Omni and Multimodal LLM Support

Added support for `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4`, served through the
`llm_configs/nemotron_nano_v3_omni.yaml` model config (a `_think.yaml` sibling enables reasoning).
Omni models consume user audio directly, so the pipeline inserts a user audio buffer stage that
non-omni pipelines omit.

Learn more: [Multimodal models](core-concepts/language-models/multimodal.md) · [Reasoning](core-concepts/language-models/reasoning.md)

## 2026-01-26 — Nemotron-3-Nano-30B-A3B and Magpie TTS

This milestone added the following language and speech model support.

- Added support for the `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` LLM. The
  `llm_configs/nemotron_nano_v3.yaml` model configuration covers this family. The NVFP4 variant needs a
  GPU with FP4 support and was the shipped default until the 2026-09-02 change to Nemotron-3.5-Lightning.
- Added support for the `nvidia/magpie_tts_multilingual_357m` TTS model. Its configuration is
  `tts_configs/magpie_tts_multilingual_357m.yaml`.

Learn more: [LLM backends](core-concepts/language-models/llm.md) · [TTS](core-concepts/speech-pipeline/tts.md) ·
[Model registry](../build-voice-agents/configure/model-registry.md)

## 2025-12-31 — Tool-Calling Examples and Diarization Upgrade

This milestone expanded tool-calling examples and updated the default diarization model.

- Added tool-calling examples. The Kokoro TTS service lets the LLM change how the agent sounds
  mid-conversation. It registers `tool_tts_speak_faster`, `tool_tts_speak_slower`,
  `tool_tts_set_speed`, `tool_tts_reset_speed`, `tool_tts_set_voice` (American or British accent,
  male or female voice), and `tool_tts_reset_voice`. A standalone example function,
  `tool_get_city_weather`, looks up current weather with the `python_weather` package.
- Updated the diarization model to `nvidia/diar_streaming_sortformer_4spk-v2.1`, which handles up to
  four speakers across user turns. It was the shipped default until the 2026-11-03 change to
  Nemotron-3-Diarization.

Learn more: [Tool calling](../build-voice-agents/tools/tool-calling.md) · [Custom tools](../build-voice-agents/tools/custom-tools.md) ·
[Diarization](core-concepts/speech-pipeline/diarization.md)

## 2025-11-14 — Joint ASR and End-of-Utterance Detection

Added support for `nvidia/parakeet_realtime_eou_120m-v1`, which predicts end-of-utterance jointly
with transcription. It is the shipped default STT model and is optimized for lowest latency. It does
not emit punctuation or capitalization.

Learn more: [ASR](core-concepts/speech-pipeline/asr.md) · [Turn taking](core-concepts/speech-pipeline/turn-taking.md)

## 2025-10-10 — Kokoro-82M TTS

Added support for the `hexgrad/Kokoro-82M` TTS model, configured through
`tts_configs/kokoro_82M.yaml`.

Learn more: [TTS](core-concepts/speech-pipeline/tts.md)

## 2025-10-03 — vLLM Serving and Automatic Backend Selection

This milestone added the following serving and backend-selection capabilities.

- Added vLLM as an LLM serving backend alongside Hugging Face.
- Added automatic backend selection: with `llm.type: auto`, the server tries vLLM first and falls
  back to Hugging Face, so parameters for both backends must be valid.
- Made `nvidia/NVIDIA-Nemotron-Nano-9B-v2` the default LLM at the time. The current default is the
  Nemotron-3-Nano-30B-A3B family, as described in the 2026-01-26 entry.

Learn more: [vLLM backend](../build-voice-agents/model-serving/vllm.md) · [LLM backends](core-concepts/language-models/llm.md)

## 2025-09-05 — First Release

First release of NeMo Labs Voice Agent: a real-time speech-to-speech pipeline built on Pipecat, with
streaming ASR, speaker diarization, LLM, and TTS behind a WebSocket server, plus a browser client.
Shipped at the time as a sub-package of
[NVIDIA-NeMo/Speech](https://github.com/NVIDIA-NeMo/Speech/tree/main/examples/voice_agent). Refer to the
2026-08-06 entry for the move to a standalone repository.

Learn more: [Architecture](architecture.md) ·
[Quickstart](../get-started/quickstart.md)

## Upcoming Work

The repository `README.md` lists the following planned work:

- Accuracy and robustness improvements to the ASR models.
- Combined ASR and speaker diarization to handle overlapping speech.
- More evaluation domains and scenarios.

## Related Topics

Use these pages to begin with the current project, understand its architecture, or review its evaluation capabilities.

- [Quickstart](../get-started/quickstart.md) — run the current default configuration.
- [Architecture overview](architecture.md) — understand the runtime pipeline and services.
- [Evaluation overview](../evaluate/index.md) — understand the evaluation workflow and scoring signals.
