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

# Text to Speech

NeMo Labs Voice Agent synthesizes the bot's speech with a local text-to-speech (TTS) model that runs in the server
process. The service classes live in `nemo_voice_agent/pipecat/services/nemo/tts.py`. The factory
`get_tts_service_from_config` in that file dispatches on `tts.model` and is what
`build_tts` (in `nemo_voice_agent/pipecat/services/nemo/builders.py`) calls.

The example server keeps the local TTS model and its synthesis worker running across client reconnects.
You can select **Reset** to clear the conversation and continue receiving spoken replies on the same connection.

## Available Models

Three local models ship with configurations under
`examples/generic_voice_agent/server/server_configs/tts_configs/`. The `tts.model` value is the
dispatch key — it must be exactly one of the three strings below, or the factory raises `ValueError`.

| `tts.model` | Sub-Configuration | Weights | Output Sample Rate | Voices |
| --- | --- | --- | --- | --- |
| `kokoro` (default) | `kokoro_82M.yaml` | `hexgrad/Kokoro-82M` | 24,000 Hz | `sub_model_id`, such as `af_heart`, `af_bella`, `am_fenrir`, or `am_michael` |
| `fastpitch-hifigan` | `nemo_fastpitch-hifigan.yaml` | `nvidia/tts_en_fastpitch` + `nvidia/tts_hifigan` | 22,050 Hz | Single voice, English only |
| `magpie` | `magpie_tts_multilingual_357m.yaml` | `nvidia/magpie_tts_multilingual_357m` | 22,050 Hz | `speaker`: `Sofia`, `Aria`, `John`, `Jason`, or `Leo` |

Language support differs across the three.
[FastPitch-HiFiGAN](https://huggingface.co/nvidia/tts_en_fastpitch) only supports English output: its
checkpoint is English-only and its branch in `get_tts_service_from_config` never reads a `language` key.
[Magpie](https://huggingface.co/nvidia/magpie_tts_multilingual_357m) is multilingual and takes the
`language` code described in [Magpie-specific keys](#magpie-specific-keys).
[Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) preloads only its American and British English
pipelines, and the factory never passes a `lang_code`, so it stays English in practice.

A fourth option, `tts.type: nvidia`, routes to a hosted NVIDIA Riva/NIM endpoint instead of a local
model. For endpoint configuration, refer to
[NVIDIA NIM endpoints](../../../build-voice-agents/model-serving/nvidia-nim.md).

For local models, `main_model_id` is the primary checkpoint and `sub_model_id` is the secondary one:
the Kokoro voice, the HiFi-GAN vocoder for FastPitch, and `null` for Magpie. Both accept a
Hugging Face or NGC identifier or a local `.nemo` path (FastPitch, HiFi-GAN, and Magpie call
`restore_from` when the string ends in `.nemo`).

## Select a Model

`tts.model` and `tts.model_config` live in the top-level configuration
(`examples/generic_voice_agent/server/server_configs/default.yaml`). `ConfigManager` merges the sub-YAML
named by `model_config` after the top-level block, so any key in the sub-YAML takes precedence. For details,
refer to [Server configuration](../../../build-voice-agents/configure/server-config.md).

```yaml
# server_configs/default.yaml
tts:
  type: nemo
  model: "magpie"
  model_config: "./server_configs/tts_configs/magpie_tts_multilingual_357m.yaml"
  device: "cuda"
```

Then restart the server:

```bash
cd examples/generic_voice_agent/server
python server.py
```

`tts.model_config` short-circuits the registry: `_configure_tts` in
`nemo_voice_agent/utils/config_manager.py` only consults
`examples/generic_voice_agent/server/model_registry.yaml` when `model_config` is unset *and*
`server.use_model_registry` is true. The registry's `tts_models` section lists only
`fastpitch-hifigan` and `hexgrad/Kokoro-82M`. Setting `model_config` explicitly, as the shipped
default does, is the reliable path. For registry behavior, refer to
[Model registry](../../../build-voice-agents/configure/model-registry.md).

## Shared TTS Keys

The following keys apply to every local model:

| Key | Where It Is Read | Default | Effect |
| --- | --- | --- | --- |
| `type` | `get_tts_service_from_config` | `nemo` | One of `nemo`, `nvidia`, or `nemotron`. `nvidia` builds the hosted service. The other two use the local dispatch on `model`. |
| `device` | factory | `cuda` | Torch device for the model. |
| `think_tokens` | `BaseNemoTTSService` | `["<think>", "</think>"]` in all three sub-configs | Must be a list of exactly **two** strings (asserted at construction) or `null`. Text between them is never spoken. |
| `ignore_strings` | `BaseNemoTTSService` and the aggregator | `["*", "<unk>"]` in `default.yaml` | Substrings stripped from the text before synthesis. The aggregator strips them too, falling back to `*` alone when the key is unset. |
| `extra_separator` | `build_text_aggregator` | `[',', '\n', '.', '?', '!', ';']` in all three sub-configs | Punctuation that closes a chunk, so speech starts earlier. Set it to `null` to disable splitting on configured punctuation. |
| `first_segment_words` | `build_text_aggregator` | `null` | Optional positive integer that limits the opening segment by word count. |
| `use_text_aggregator` | `build_text_aggregator` | `true` | Set to `false` to drop the `LLMTextProcessor` stage entirely and let Pipecat's plain sentence splitting run. |
| `min_sentence_length` | `build_text_aggregator` | `5` | Chunks shorter than this are held back and merged with the next text. |
| `use_legacy_eos_detection` | `build_text_aggregator` | `false` | Fall back to Pipecat's `match_endofsentence` when this repository's punctuation search finds no chunk end. |

The last three have no entry in the shipped YAML files — add them under `tts:` if you need them.

### Markdown in Spoken Replies

Kokoro, FastPitch-HiFiGAN, and Magpie automatically strip Markdown from each text segment before synthesis.
For example, `**Open** the [menu](/menu).` becomes “Open the menu.” The models receive image alt text,
the contents of inline and fenced code, and the numbers in ordered lists. Markdown cleanup preserves
number punctuation for the model's text normalization.

When the text aggregator splits a Markdown expression across segments, some markup can reach the model.
Use plain spoken prose in your system prompt for consistent pronunciation.

### Chunking and Latency

Text aggregation is **not** part of the TTS service. Since Pipecat 1.0, it belongs to an
`LLMTextProcessor` that `build_llm_text_processor` inserts between the LLM and the TTS service, built
from `SimpleSegmentedTextAggregator` (`nemo_voice_agent/pipecat/utils/text/simple_text_aggregator.py`).
That aggregator is why `extra_separator` includes `,`. It emits a chunk at the last valid comma, so
audio starts before the sentence is finished. Its period and comma heuristics avoid splitting on decimals
(`3.14`), bullet numbering (`1.`), abbreviations (`e.g.`, `Dr.`), and times (`p.m.`).

For example, set `first_segment_words: 4` in `tts_configs/magpie_tts_multilingual_357m.yaml` to send
the opening segment to Magpie when whitespace follows the fourth word. If the segment is shorter than
`min_sentence_length`, the aggregator waits for a word boundary that meets that minimum. If configured punctuation
splits the text earlier, that split completes the opening segment. The rest of the response follows
ordinary segmentation. A shorter opening can reduce time to the first audio frame. If that audio
finishes playing before Magpie synthesizes the next segment, the listener hears a pause. Tune the
word count with representative replies and your deployment GPU. The default, `null`, disables the
word-count split.

The aggregator respects your configured `extra_separator` list. It no longer adds periods and commas
when you omit them. To disable comma splitting while retaining sentence punctuation, set the following
in the selected TTS sub-configuration:

```yaml
extra_separator: [".", "?", "!", ";", "\n"]
```

For example, Magpie can normalize the date in `July 4, 2026` as a single phrase when the comma stays
inside its input segment. Use the separator list above and keep `first_segment_words: null` to preserve
the date even at the start of a reply.
With `first_segment_words: null` and `use_legacy_eos_detection: false`, setting `extra_separator: null` disables punctuation-based
splitting and leaves buffered text for the final flush.

Pipecat silently ignores the aggregator when you pass it to the TTS service because it drops unknown
constructor keyword arguments. Segmentation then degrades without an error. In a custom pipeline,
keep the processor upstream of TTS. For the construction pattern, refer to
[Builders](../../../build-voice-agents/extend/pipelines/builders.md).

If TTS playback stutters on the client, raise `transport.audio_out_10ms_chunks` in
`default.yaml`. The shipped value is `8`, and Pipecat's WebSocket default is `4`.

### Reasoning Models

`think_tokens` keeps a reasoning model's reasoning text out of the audio. `_handle_think_tokens`
tracks the open/close markers across streamed chunks and returns only the text after the closing
token, so the user hears the answer and not the deliberation. Set it to `null` to think out loud.
When the LLM runs on vLLM with a reasoning parser, the parser strips the reasoning upstream. For details,
refer to [Reasoning mode](../language-models/reasoning.md).

## Kokoro-Specific Keys

The following settings control Kokoro voice selection, speed, and text normalization behavior.

| Key | Default | Effect |
| --- | --- | --- |
| `speed` | `1.25` in `kokoro_82M.yaml` (`1.0` in code) | Speaking rate multiplier. Must be greater than zero. |
| `sub_model_id` | `af_heart` | Voice id passed to the Kokoro pipeline. |

`KokoroTTSService` preloads both English pipelines (`a` = American, `b` = British) at startup so voice
switches at conversation time do not pay a download cost.

Kokoro is also the canonical component-owned tool provider. `setup_tool_calling` registers six direct
functions that the LLM can call mid-conversation:

- `tool_tts_speak_faster` and `tool_tts_speak_slower`, each applying a 15% relative change.
- `tool_tts_set_speed` and `tool_tts_reset_speed`.
- `tool_tts_set_voice` and `tool_tts_reset_voice`. The setter accepts `American English` or
  `British English` plus gender and maps to `af_heart`, `am_michael`, `bf_emma`, or `bm_george`.

The functions are only registered when
`llm.enable_tool_calling` is true. `server.py` passes the TTS service in the `tool_mixins` list. For registration
details, refer to [Tool calling](../../../build-voice-agents/tools/tool-calling.md). FastPitch-HiFiGAN and
Magpie register no tools.

An RTVI context reset also resets the service: Kokoro's `reset()` restores the original speed, voice,
accent, and pipeline, so a new session never inherits the previous caller's "speak faster".

## Magpie-Specific Keys

The following settings control local Magpie synthesis and inference behavior.

| Key | Default | Effect |
| --- | --- | --- |
| `language` | `en` | Language code passed to `do_tts`. |
| `speaker` | `Sofia` | One of `Sofia`, `Aria`, `John`, `Jason`, or `Leo`. An unknown name raises `ValueError` at construction. |
| `apply_TN` | `true` | Enable the model's text normalization before synthesis. Magpie needs the `nemo-text-processing` package in the server environment. |
| `use_kv_cache` | `null` | Preserve the checkpoint's decoder key-value (KV) cache setting. Set `true` or `false` to override it. |
| `compile_model` | `false` | Opt in to `torch.compile` for transformer forward passes. Requires a CUDA device. |
| `stream_opening` | `false` | Enable experimental audio streaming for the first spoken segment of each assistant reply. |

Set these keys in the selected Magpie sub-configuration; its values override the top-level `tts` block.

### Text Normalization

To normalize written dates, amounts, and other text, install the optional normalizer in the voice agent's environment.
If Pynini provides a wheel for your platform, run the following command from the repository root.

```bash
uv sync --locked --group magpie-tn
```

On Linux ARM64, uv builds Pynini from source. The build requires a C++17 compiler and OpenFst 1.8.3
headers and libraries with the grammar extensions enabled (`--enable-grm`).
For example, use Conda to install OpenFst into a dedicated directory. Leave the Conda environment inactive
and run uv from the repository root.

```bash
fst_prefix="$HOME/.local/share/voice-agent/openfst-1.8.3"
conda create --yes --override-channels -c conda-forge --prefix "$fst_prefix" 'openfst=1.8.3'
CPLUS_INCLUDE_PATH="$fst_prefix/include" LIBRARY_PATH="$fst_prefix/lib" \
    LDFLAGS="-Wl,-rpath,$fst_prefix/lib -L$fst_prefix/lib" \
    uv sync --locked --group magpie-tn
```

Keep the OpenFst directory in place so the compiled extension can load its shared libraries.
Include `--group magpie-tn` in subsequent `uv sync` commands to retain the normalizer.
Refer to the [Pynini build requirements](https://pypi.org/project/pynini/2.1.6.post1/#dependencies).

Set `apply_TN: true` and restart the server. During warmup, look for
`Initialized text normalizer for language: en` when using English. If NeMo cannot import the normalizer,
it logs `Skipping text normalization` and continues synthesizing the original text. The
`Generating TTS [...]` debug line shows the input segment before normalization, so digits there are expected.

### Inference Options

To keep checkpoint cache behavior and enable compilation, use the following settings.

```yaml
use_kv_cache: null
compile_model: true
```

Compilation wraps the decoder's `forward` method and the local transformer's `forward` method when
that transformer is present. It uses default Inductor optimizations with dynamic shapes. CUDA graph replay
is explicitly disabled through `options={"triton.cudagraphs": False}`. It does not select `max-autotune` or
`reduce-overhead`. CUDA graph replay can overwrite NeMo's mutable cache tensors.

Compilation is configured before the existing warmup, which synthesizes a fixed sentence during model
loading. Compilation adds startup cost, so it is disabled by default.

A checkpoint's cache setting is not a universal speed optimization. Benchmark cache overrides and
compilation separately on your GPU with representative text before selecting settings.

For reproducible synthesis timing, refer to
[Benchmark Local Magpie Synthesis](../../../resources/contribute/testing.md#benchmark-local-magpie-synthesis).

By default, local Magpie synthesizes each complete text segment before returning its audio. To try
experimental streaming, set `stream_opening: true` in `tts_configs/magpie_tts_multilingual_357m.yaml`.
For the first spoken segment of each assistant reply, Magpie decodes blocks of eight codec frames
during generation of the first native text chunk. It retains neighboring codec frames for waveform
context and uses the full decode for the tail. Playback can begin before Magpie finishes synthesizing that segment. Magpie uses ordinary
whole-segment synthesis for the rest of the reply.

In a local RTX PRO 6000 Blackwell test with compilation enabled and the ordinary punctuation
boundaries, two long English replies took about one second from the first simulated LLM word to the
first service PCM frame, compared with about three seconds with streaming disabled (three repetitions).
Total elapsed time increased by about 0.9 seconds. A short greeting saw little difference. In a separate
eager test with nine-word openings, the probe estimated playback gaps for both long replies. Measure first audio, gaps, and the sound at block boundaries on your
deployment. The windowed decode can produce different samples from whole-segment synthesis.

## Licensing Note for Kokoro

Kokoro's upstream grapheme-to-phoneme stack falls back to espeak-ng through `phonemizer`, both GPL-3.0,
which this repository excludes. `_espeak_gpl_shim.py` installs no-op substitutes so `kokoro` and `misaki` import
cleanly, and `_g2p_fallback.py` supplies an Apache-2.0 replacement built on `g2p_en` that maps ARPAbet
to misaki's phoneme inventory. Without that fallback, out-of-vocabulary words would be silently
dropped from the audio. Both modules are in `nemo_voice_agent/pipecat/services/nemo/`.

## Record Synthesized Audio

Audio logging captures synthesized output alongside the other session audio when recording is enabled.

`build_tts` accepts the audio logger built by `build_audio_logger`, so bot audio is captured when
recording is enabled. For recording configuration, refer to
[Audio logging](../../../build-voice-agents/configure/audio-logging.md).

## Related Topics

Use these pages to understand the upstream language-model stream and configure speech output behavior.

- [LLM Backends](../language-models/llm.md) — select and configure the upstream language model.
- [Reasoning Mode](../language-models/reasoning.md) — prevent reasoning text from reaching speech output.
- [Server Configuration](../../../build-voice-agents/configure/server-config.md) — understand configuration precedence.
- [Audio Logging](../../../build-voice-agents/configure/audio-logging.md) — capture synthesized output.
