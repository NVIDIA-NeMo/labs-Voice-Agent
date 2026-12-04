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

# Testing

NeMo Labs Voice Agent uses pytest for tests and the standalone `coverage` CLI for coverage. `pytest-cov` is
deliberately **not** a dependency. Wrapping pytest in `coverage run` enables continuous integration (CI) to
combine data files from several jobs.

## Test Layout

There are exactly two suites, and **no test modules live directly under `tests/`**. Every test file
belongs to one of these directories:

| Path | Contents |
| --- | --- |
| `tests/unit/` | In-process tests: config loading, builders, evaluation registries, tool contracts, scenario data, bridge/runner logic. No GPU, no network, no model downloads. |
| `tests/functional/runtime/` | Runtime integrations that perform real I/O, such as Real-Time Voice Interface (RTVI) action handlers and the audio logger, but need no model weights. |
| `tests/functional/models/` | Tests that load real speech or large language models (LLMs) from a warm cache. GPU required. |
| `tests/functional/vllm/` | The reasoning-budget logits processor running inside vLLM. GPU required. |
| `tests/unit/launch_scripts/`, `tests/functional/launch_scripts/h100/active/` | The exact shell scripts CI executes. Read these to reproduce a CI lane locally. |

`pyproject.toml` sets `testpaths = ["tests"]`, so a bare `pytest` collects both suites. It also sets
`addopts = "--verbose --strict-markers"`. An undeclared marker is a collection **error**, not a warning.

## Running Tests

The everyday loop is the unit suite:

```bash
uv run pytest tests/unit -m "not gpu"
```

Focus the run while iterating:

```bash
uv run pytest tests/unit/test_config_manager.py           # one module
uv run pytest tests/unit -k "telecom and sync"            # by name substring
uv run pytest tests/unit -x -q                            # stop at first failure, quiet
```

Functional tests that need no GPU:

```bash
uv run pytest tests/functional/runtime -m "functional and not gpu"
```

`pytest`, `coverage`, and `pytest-timeout` come from the `test` dependency group, which a plain `uv sync`
does not install. If `pytest` is missing, sync as the CI image does in `docker/Dockerfile.ci`:

```bash
uv sync --all-extras --group test
```

## Benchmark Local Magpie Synthesis

Run `scripts/benchmark_magpie_tts.py` from the repository root with your installed runtime environment.
The benchmark requires model weights and the dependencies used by `MagpieTTSService`.

Use a local `.nemo` file with `--model` to compare the same checkpoint revision across runs.
Record its upstream revision and file checksum alongside the results. Model IDs can resolve to different
upstream revisions as checkpoints change. The JSON captures NeMo source provenance separately from
installed distribution metadata, so you can identify an imported source checkout.

The following command measures the checkpoint's own cache setting without compilation and saves
JSON results and audio samples:

```bash
python scripts/benchmark_magpie_tts.py \
  --model /path/to/checkpoint.nemo \
  --kv-cache checkpoint \
  --segment-policy whole \
  --repeats 10 \
  --output /tmp/magpie-baseline.json \
  --audio-dir /tmp/magpie-baseline-audio
```

Keep the GPU, checkpoint, text, language, speaker, seed, and software versions fixed when comparing settings.
Use `CUDA_VISIBLE_DEVICES` to isolate a GPU. Listen to the saved WAV files when assessing output quality;
latency and finite audio samples alone do not establish speech quality.

Repeat the command with `--compile` and distinct output paths to compare warmed synthesis and startup
costs. Test `--kv-cache on` and `--kv-cache off` separately; enabling a cache does not guarantee lower
latency. The service logs the effective cache and compilation settings when loading the model.

The script accepts the following options:

| Option | Default | Purpose |
| --- | --- | --- |
| `--model` | `nvidia/magpie_tts_multilingual_357m` | Model ID or local `.nemo` path. Use a local file to fix the revision. |
| `--device` | `cuda` | Torch device. |
| `--language`, `--speaker` | `en`, `Sofia` | Synthesis language and voice. |
| `--apply-tn` | Disabled | Enable text normalization. |
| `--kv-cache` | `checkpoint` | Preserve the checkpoint setting, or override it with `on` or `off`. |
| `--compile` | Disabled | Opt in to transformer compilation on CUDA before model warmup. |
| `--stream-opening` | Disabled | Decode the opening segment incrementally and time its first PCM block. |
| `--segment-policy` | `whole` | Select `whole`, `sentence`, `clause`, or `first-clause`. |
| `--texts` | Three built-in utterances | UTF-8 file containing one utterance per nonempty line. |
| `--repeats` | `10` | Measured repetitions per utterance. |
| `--warmup-runs` | `1` | Extra warmup passes per utterance, outside the measured distribution. |
| `--seed` | `1234` | Initial random seed, incremented for each measured repetition. |
| `--output` | Required | JSON result path. |
| `--audio-dir` | Unset | Save each utterance's first measured repetition as a WAV file. |

The JSON records model and device information, dependency versions, effective cache setting, compilation setting,
input text, segments, individual timings, and aggregate statistics. Initialization, including constructor
warmup, and the first post-constructor request are reported separately from warmed measurements.
That first request is not cold-start inference because the constructor already synthesizes a warmup sentence.
Audio duration and WAV files use the constructor-configured sample rate because the synchronous benchmark
does not start the Pipecat pipeline.

The `nemo_source` object records the imported module's `module_path` and `module_version`, its
`git_revision` when available, and the installed package's `distribution_version`. A source checkout
imported through `PYTHONPATH` can differ from the installed distribution. Check these fields when
comparing runs; `git_revision` is `null` when the imported module has no detectable Git checkout.

Interpret the measurements as follows:

- `first_chunk_ms` measures time to the first waveform yielded by synchronous generation, including its CPU copy.
- `total_ms` measures synthesis of all segments for an utterance, including CPU waveform copies.
- Summary and per-text statistics include p50 and p95 timing, peak allocated CUDA memory, and real-time factor.
  Real-time factor is total synthesis time divided by generated audio duration; lower values indicate faster synthesis.

Segmentation policies replay character arrivals through the production text aggregator without delays.
`sentence` uses sentence punctuation, `clause` also splits on commas, and `first-clause` enables comma
splitting until the first emitted segment, then uses sentence punctuation. `whole` synthesizes each
utterance as one segment.

These measurements exclude language-model text arrival, the service worker queue, network transport,
and playback. By default, `first_chunk_ms` measures time to a complete segment. Add `--stream-opening` to measure
time to the first emitted PCM. Short segments can finish before the incremental decoder has enough
codec frames and lookahead to emit a block. The per-request `estimated_playback_gap_ms` sums the time that
immediate playback would run out of samples after the first block. For more about the
first spoken segment of a reply, refer to
[Magpie-Specific Keys](../../about/core-concepts/speech-pipeline/tts.md#magpie-specific-keys).

## Markers

Six markers are declared under `[tool.pytest.ini_options]` in `pyproject.toml`:

| Marker | Meaning |
| --- | --- |
| `unit` | In-process test that does not require GPU hardware, external services, or live model serving. |
| `functional` | Exercises runtime integrations, model serving, GPU execution, or end-to-end flows. |
| `gpu` | Requires GPU hardware. |
| `slow` | Too slow for the default unit lane. |
| `skipduringci` | Intentionally skipped in CI. |
| `pleasefixme` | Known failure that is excluded from every CI lane until fixed. |

Marker selection has two important behaviors:

- **The unit lane is selected by path, not by marker.** Only a few modules under `tests/unit/` carry
  `pytest.mark.unit`, so `-m unit` collects a small subset. Point pytest at `tests/unit` instead.
- **The functional lanes are selected by marker.** Every module under `tests/functional/` sets a
  module-level `pytestmark`, so `functional` and, where applicable, `gpu` are reliable there.

There are no `conftest.py` files and no automatic GPU detection, so a `gpu`-marked test run on a
machine without a GPU fails rather than skips. Always pass `-m "not gpu"` on a CPU-only system.

## Selecting With -m

`-m` takes a boolean expression over marker names:

```bash
uv run pytest tests -m "not gpu"                              # everything runnable on CPU
uv run pytest tests -m "functional and gpu"                   # GPU functional lanes only
uv run pytest tests -m "not slow and not pleasefixme"         # skip slow + known-broken
uv run pytest tests -m "not gpu and not skipduringci"         # what a CI-like CPU run covers
```

Combine `-m` with a path to intersect both filters. The launch scripts use this approach.

## Coverage

Wrap pytest in `coverage run`, as `tests/unit/launch_scripts/Launch_Unit_Tests.sh` does:

```bash
uv run coverage run -a --data-file=.coverage --source=nemo_voice_agent -m pytest \
    -vs tests/unit -m "not pleasefixme"
uv run coverage report -i --precision=2
uv run coverage html          # browsable report in htmlcov/
```

`[tool.coverage.run]` in `pyproject.toml` defines the coverage scope:

- `source = ["nemo_voice_agent"]`: Includes only the library, not `examples/` or `evaluation/`.
- `concurrency = ["thread", "multiprocessing"]`: Supports the threads and processes used by the bridge and bot servers.
- `omit`: Excludes `tests/*`, `.venv/*`, and the generated scenario shards
  (`nemo_voice_agent/evaluation/scenarios/data/*/group_*.py`) so machine-written scaffolding does not affect
  the results.

To merge several runs, give each one its own data file and combine:

```bash
COVERAGE_FILE=.coverage.unit uv run coverage run --source=nemo_voice_agent -m pytest tests/unit
COVERAGE_FILE=.coverage.func uv run coverage run --source=nemo_voice_agent -m pytest tests/functional/runtime
uv run coverage combine --keep .coverage.unit .coverage.func
uv run coverage report -i
```

## What CI Runs

`.github/workflows/cicd-main.yml` runs the launch scripts inside the CI image built from
`docker/Dockerfile.ci`:

| Job | Script | Path | Marker Expression |
| --- | --- | --- | --- |
| `unit-tests` | `Launch_Unit_Tests` | `tests/unit` | `not pleasefixme` |
| `functional-tests-h100` | `L0_Functional_Model_Free_Runtime` | `tests/functional/runtime` | `functional and not gpu and not pleasefixme` |
| `functional-tests-h100` | `L0_Functional_VLLM_Reasoning_Budget` | `tests/functional/vllm` | `functional and gpu and not pleasefixme` |
| `functional-tests-h100` | `L1_Functional_Cached_Model_Runtime` | `tests/functional/models` | `functional and gpu and not pleasefixme` |

A separate `coverage` job combines the uploaded data files. It enforces `--fail-under` per flag: 75 for the
unit lane, 0 for the end-to-end lane, and 80 for the combined `all` flag. Adding library code without unit
tests commonly causes the unit coverage threshold of 75 to fail.

## Adding a Test

To add a test that matches the repository layout and CI contracts, complete the following steps:

1. Put the module in `tests/unit/` by default or under the matching `tests/functional/<area>/`
   directory. Never put it at the top level of `tests/`.
2. Add the SPDX and Apache header. `copyright-check.yml` fails on any `*.py` without one in its
   first 10 lines.
3. Mark functional modules with a module-level `pytestmark`, adding `pytest.mark.gpu` when the test
   needs hardware. Only use markers from the table above. `--strict-markers` rejects the rest.
4. Format and lint before committing:

   ```bash
   uv run ruff format tests/unit/test_my_thing.py
   uv run ruff check --fix tests/unit/test_my_thing.py
   ```

5. If the test belongs to a new functional lane, add a launch script under
   `tests/functional/launch_scripts/h100/active/` and register it in the `functional-tests-h100`
   matrix. CI does not auto-discover scripts.

Unit tests also cover evaluation-harness behavior, including scenario registries, gold replay, database
hashing, and scoring aggregation. [Evaluation](../../evaluate/index.md) explains what those tests validate,
and [Contributing](index.md) describes the overall pull request workflow.
