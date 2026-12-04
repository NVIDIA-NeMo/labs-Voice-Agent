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

"""Benchmark local Magpie synthesis, excluding LLM, transport, and playback latency.

Run from the repository root with ``python scripts/benchmark_magpie_tts.py --help``.
Use a local .nemo checkpoint to hold the model revision fixed across comparisons.
"""

import argparse
import asyncio
import importlib.metadata
import json
import platform
import subprocess
import time
import wave
from pathlib import Path
from threading import Event

import nemo
import numpy as np
import torch

from nemo_voice_agent.pipecat.services.nemo.tts import MagpieTTSService
from nemo_voice_agent.pipecat.utils.text.simple_text_aggregator import SimpleSegmentedTextAggregator


DEFAULT_TEXTS = [
    "Hello! How can I help you today?",
    "Your reservation is confirmed for tomorrow evening at seven. Please arrive ten minutes early.",
    "I can help you compare the available flights, check your baggage allowance, and update your reservation. "
    "Let me know which destination and departure date you prefer.",
]


async def split_text(text: str, policy: str) -> list[str]:
    """Replay character arrivals through the production aggregator without delays."""
    if policy == "whole":
        return [text]
    punctuation = ".!?;\n" if policy == "sentence" else ".,!?;\n"
    aggregator = SimpleSegmentedTextAggregator(punctuation_marks=punctuation, min_sentence_length=5)
    segments = []
    for char in text:
        async for result in aggregator.aggregate(char):
            segments.append(result.text)
            if policy == "first-clause":
                aggregator._punctuation_marks = list(".!?;\n")
    residual = await aggregator.flush()
    if residual and residual.text.strip():
        segments.append(residual.text)
    return segments


def summarize(rows: list[dict]) -> dict:
    """Report latency distributions and duration-normalized synthesis cost."""
    return {
        "requests": len(rows),
        "first_chunk_ms_p50": float(np.percentile([row["first_chunk_ms"] for row in rows], 50)),
        "first_chunk_ms_p95": float(np.percentile([row["first_chunk_ms"] for row in rows], 95)),
        "total_ms_p50": float(np.percentile([row["total_ms"] for row in rows], 50)),
        "total_ms_p95": float(np.percentile([row["total_ms"] for row in rows], 95)),
        "real_time_factor": sum(row["total_ms"] for row in rows) / sum(row["audio_ms"] for row in rows),
        "peak_allocated_mib": max(row["peak_allocated_mib"] for row in rows),
    }


def measure(
    service: MagpieTTSService, segments: list[str], seed: int, stream_opening: bool = False
) -> tuple[dict, np.ndarray]:
    """Time synchronous generation through CPU waveform delivery, including copies."""
    torch.manual_seed(seed)
    device = torch.device(service._device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    first_chunk_ms = None
    chunks = []
    segment_ms = []
    playback_end = None
    playback_gap = 0.0

    def collect(chunk):
        nonlocal first_chunk_ms, playback_end, playback_gap
        if chunk is None or not chunk.size:
            return
        now = time.perf_counter()
        if first_chunk_ms is None:
            first_chunk_ms = (now - start) * 1000
            playback_end = now
        playback_gap += max(0.0, now - playback_end)
        playback_end = max(now, playback_end) + chunk.size / service._init_sample_rate
        chunks.append(chunk)

    for index, segment in enumerate(segments):
        segment_start = time.perf_counter()
        if index == 0 and stream_opening:
            service._synthesize_opening(segment, collect, Event())
        else:
            for chunk in service._generate_audio(segment):
                collect(chunk)
        segment_ms.append((time.perf_counter() - segment_start) * 1000)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000
    if not chunks:
        raise RuntimeError("Magpie generated no audio")
    audio = np.concatenate(chunks)
    if not np.isfinite(audio).all():
        raise RuntimeError("Magpie generated non-finite samples")
    return {
        "seed": seed,
        "first_chunk_ms": first_chunk_ms,
        "total_ms": elapsed_ms,
        # Pipecat sets sample_rate during start(); this synchronous benchmark
        # does not start the pipeline, so use the explicit constructor rate.
        "audio_ms": audio.size / service._init_sample_rate * 1000,
        "samples": audio.size,
        "estimated_playback_gap_ms": playback_gap * 1000,
        "segment_ms": segment_ms,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0,
    }, audio


def positive_int(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return result


def nemo_source() -> dict:
    """Distinguish source checkouts from separately installed distribution metadata."""
    root = Path(nemo.__file__).resolve().parent.parent
    revision = None
    if (root / ".git").exists():
        revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    return {
        "module_path": nemo.__file__,
        "module_version": nemo.__version__,
        "git_revision": revision,
        "distribution_version": importlib.metadata.version("nemo-toolkit"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="nvidia/magpie_tts_multilingual_357m", help="Model ID or local .nemo path")
    parser.add_argument("--device", default="cuda", help="Torch device; use CUDA_VISIBLE_DEVICES to isolate a GPU")
    parser.add_argument("--language", default="en")
    parser.add_argument("--speaker", default="Sofia", choices=list(MagpieTTSService.SPEAKER_MAP))
    parser.add_argument("--apply-tn", action="store_true", help="Enable text normalization")
    parser.add_argument("--kv-cache", choices=["checkpoint", "on", "off"], default="checkpoint")
    parser.add_argument(
        "--compile", dest="compile_model", action="store_true", help="Compile transformer forward passes"
    )
    parser.add_argument("--stream-opening", action="store_true", help="Decode the opening segment incrementally")
    parser.add_argument("--segment-policy", choices=["whole", "sentence", "clause", "first-clause"], default="whole")
    parser.add_argument("--texts", type=Path, help="UTF-8 file with one utterance per nonempty line")
    parser.add_argument("--repeats", type=positive_int, default=10)
    parser.add_argument("--warmup-runs", type=positive_int, default=1, help="Extra warmup passes per text")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output", type=Path, required=True, help="Write machine-readable JSON results")
    parser.add_argument("--audio-dir", type=Path, help="Save the first measured repetition as WAV for listening")
    args = parser.parse_args()
    texts = (
        [line.strip() for line in args.texts.read_text().splitlines() if line.strip()] if args.texts else DEFAULT_TEXTS
    )
    if not texts:
        parser.error("--texts must contain at least one nonempty line")

    start = time.perf_counter()
    service = MagpieTTSService(
        model=args.model,
        device=args.device,
        language=args.language,
        speaker=args.speaker,
        apply_TN=args.apply_tn,
        use_kv_cache={"checkpoint": None, "on": True, "off": False}[args.kv_cache],
        compile_model=args.compile_model,
        stream_opening=args.stream_opening,
    )
    initialization_ms = (time.perf_counter() - start) * 1000
    segmented = [asyncio.run(split_text(text, args.segment_policy)) for text in texts]
    # The constructor already warms up. Keep the first post-constructor request
    # separate from the warmed distributions; this is not cold-start inference.
    first_request, _ = measure(service, segmented[0], args.seed, args.stream_opening)
    for segments in segmented:
        for _ in range(args.warmup_runs):
            measure(service, segments, args.seed, args.stream_opening)

    rows = []
    for repeat in range(args.repeats):
        for text_index, segments in enumerate(segmented):
            row, audio = measure(service, segments, args.seed + repeat, args.stream_opening)
            row.update(text_index=text_index, repeat=repeat)
            rows.append(row)
            print(json.dumps(row), flush=True)
            if repeat == 0 and args.audio_dir:
                args.audio_dir.mkdir(parents=True, exist_ok=True)
                pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
                with wave.open(str(args.audio_dir / f"text-{text_index}.wav"), "wb") as output:
                    output.setnchannels(1)
                    output.setsampwidth(2)
                    output.setframerate(service._init_sample_rate)
                    output.writeframes(pcm.tobytes())

    report = {
        "scope": "Synchronous synthesis with CPU waveform copies; excludes LLM arrival, worker queue, transport, playback",
        "model": args.model,
        "device": args.device,
        "gpu": torch.cuda.get_device_name(args.device) if torch.device(args.device).type == "cuda" else None,
        "python": platform.python_version(),
        "versions": {
            package: importlib.metadata.version(package) for package in ["torch", "nemo-toolkit", "pipecat-ai"]
        },
        "nemo_source": nemo_source(),
        "torch_cpu_threads": torch.get_num_threads(),
        "compile_model": args.compile_model,
        "stream_opening": args.stream_opening,
        "use_kv_cache": service._model.use_kv_cache_for_inference,
        "language": args.language,
        "speaker": args.speaker,
        "apply_TN": args.apply_tn,
        "sample_rate": service._init_sample_rate,
        "segment_policy": args.segment_policy,
        "texts": texts,
        "segments": segmented,
        "initialization_including_warmup_ms": initialization_ms,
        "first_post_constructor_request": first_request,
        "warmup_runs_per_text": args.warmup_runs,
        "summary": summarize(rows),
        "per_text": {str(i): summarize([row for row in rows if row["text_index"] == i]) for i in range(len(texts))},
        "measurements": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
