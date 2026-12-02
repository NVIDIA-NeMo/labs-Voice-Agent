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

"""Replay Kokoro handoffs through the example server's input pipeline, without starting an LLM or microphone.

Run from the clone with python scripts/replay_speaker_turns.py OUTPUT_DIR. Add --baseline to run the majority vote.
The output directory contains the mono WAV inputs and events.json with turn boundaries and final transcripts.
"""

import argparse
import asyncio
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from omegaconf import OmegaConf
from pipecat.frames.frames import (
    InputAudioRawFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.frame_processor import FrameProcessor
from scipy.io.wavfile import read, write
from scipy.signal import resample_poly

from nemo_voice_agent.pipecat.services.nemo.builders import (
    build_diar,
    build_stt,
    build_turn_taking,
    build_vad_analyzer,
    build_vad_processor,
)
from nemo_voice_agent.utils.config_manager import ConfigManager


RATE = 16_000
PHRASES = {
    "meeting": ("af_heart", "Move the meeting to Thursday."),
    "friday": ("am_michael", "Friday works better."),
    "same_voice": ("af_heart", "Friday works better."),
    "invite": ("af_heart", "Please send the invitation."),
    "yes": ("am_michael", "Yes."),
}
CASES = {
    "warmup": ["meeting"],
    "handoff": ["meeting", "friday"],
    "return": ["meeting", "friday", "invite"],
    "single": ["meeting", "same_voice"],
    "interjection": ["meeting", "yes", "invite"],
    "shifted": ["meeting", "friday"],
    "overlap": ["meeting", "friday"],
}


def synthesize():
    from nemo_voice_agent.pipecat.services.nemo import _espeak_gpl_shim

    _espeak_gpl_shim.install()
    from kokoro import KPipeline

    tts = KPipeline(lang_code="a", device="cuda", repo_id="hexgrad/Kokoro-82M")
    clips = {}
    for name, (voice, text) in PHRASES.items():
        waveform = np.concatenate([result.audio.cpu().numpy() for result in tts(text, voice=voice)])
        samples = resample_poly(waveform, 2, 3)  # Kokoro produces 24 kHz
        active = np.flatnonzero(abs(samples) > 0.008)
        trimmed = samples[max(0, active[0] - 160) : active[-1] + 161]
        clips[name] = (trimmed.clip(-1, 1) * 32767).astype(np.int16)
    return clips


def mix(case, clips):
    cursor = 8320 if case == "shifted" else 7680
    reference = []
    for index, name in enumerate(CASES[case]):
        if case == "overlap" and index == 1:
            cursor -= 6400
        end = cursor + len(clips[name])
        voice, text = PHRASES[name]
        reference.append(dict(voice=voice, text=text, start_sample=cursor, end_sample=end))
        cursor = end
    signal = np.zeros(cursor + 33600, dtype=np.int32)
    for name, span in zip(CASES[case], reference, strict=True):
        signal[span["start_sample"] : span["end_sample"]] += clips[name]
    return signal.clip(-32768, 32767).astype(np.int16), reference


class TranscriptRecorder(FrameProcessor):
    def __init__(self):
        super().__init__()
        self.events = []
        self.started = time.monotonic()

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, (UserStartedSpeakingFrame, UserStoppedSpeakingFrame, TranscriptionFrame)):
            self.events.append(
                dict(
                    frame=type(frame).__name__,
                    seconds=time.monotonic() - self.started,
                    text=getattr(frame, "text", None),
                )
            )
        await self.push_frame(frame, direction)


async def run(args):
    if args.replay_from:
        recorded = json.loads((args.replay_from / "events.json").read_text())
    else:
        clips = synthesize()
    server = Path(__file__).resolve().parents[1] / "examples/generic_voice_agent/server"
    config = OmegaConf.load(server / "server_configs/default.yaml")
    config.stt.model = args.asr_model
    config.diar.model = args.diar_model
    config.diar.model_config = "nemotron_3_diarization.yaml"
    config.turn_taking.multi_speaker_turns = not args.baseline
    with TemporaryDirectory() as temp:
        path = Path(temp) / "config.yaml"
        OmegaConf.save(config, path)
        manager = ConfigManager(str(server), str(path))
    recorder = TranscriptRecorder()
    pipeline = Pipeline(
        [
            build_vad_processor(build_vad_analyzer(manager)),
            build_stt(manager),
            build_diar(manager),
            build_turn_taking(manager),
            recorder,
        ]
    )
    task = PipelineTask(pipeline, params=PipelineParams(audio_in_sample_rate=RATE))
    runner = asyncio.create_task(PipelineRunner(handle_sigint=False).run(task))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    try:
        for case in CASES:
            if args.replay_from:
                rate, signal = read(args.replay_from / f"{case}.wav")
                if rate != RATE or signal.dtype != np.int16 or signal.ndim != 1:
                    raise ValueError(f"{case} requires mono int16 PCM at {RATE} Hz")
                reference = recorded[case]["reference"]
            else:
                signal, reference = mix(case, clips)
            write(args.output_dir / f"{case}.wav", RATE, signal)
            recorder.events = []
            recorder.started = time.monotonic()
            for start in range(0, len(signal) - 255, 256):
                await task.queue_frame(InputAudioRawFrame(signal[start : start + 256].tobytes(), RATE, 1))
                await asyncio.sleep(max(0, recorder.started + (start + 256) / RATE - time.monotonic()))
            await asyncio.sleep(5 if case == "warmup" else 0.4)
            results[case] = dict(reference=reference, events=recorder.events)
            print(case, [e["text"] for e in recorder.events if e["text"]], flush=True)
    finally:
        await task.stop_when_done()
        await runner
    (args.output_dir / "events.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--replay-from", type=Path, help="Reuse exact waveforms and references from an earlier run")
    parser.add_argument("--asr-model", default="nvidia/nemotron-speech-streaming-en-0.6b")
    parser.add_argument("--diar-model", default="nvidia/Nemotron-3-Diarization")
    asyncio.run(run(parser.parse_args()))
