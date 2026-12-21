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

# Client Protocol

Connecting to NeMo Labs Voice Agent requires a two-step handshake. A client first calls `POST /connect` on
the FastAPI port to discover the media socket. It then opens that WebSocket and exchanges Protobuf-encoded
frames. The frames carry raw PCM audio in both directions and JSON control messages in the real-time voice
inference (RTVI) envelope.

The two servers are started together by `run_bot_with_fastapi` in `nemo_voice_agent/pipecat/bot_server.py`.

| Server | Default Port | Environment Variable | Carries |
| --- | --- | --- | --- |
| FastAPI | 7860 | `FASTAPI_PORT` | `POST /connect` discovery only |
| WebSocket | 8765 | `WEBSOCKET_PORT` | Audio frames and RTVI messages |

## Prerequisites

Before you connect a custom client, complete the following preparation:

1. Start the voice-agent server by following the [Quickstart](../../../get-started/quickstart.md).
2. Choose whether the client uses the `/connect` discovery endpoint or connects directly to the
   WebSocket port.
3. Use a client that can serialize and deserialize Pipecat Protobuf frames.

## Step 1: POST /connect

The endpoint takes no meaningful request body and returns one key:

```bash
curl -s -X POST http://127.0.0.1:7860/connect
# {"ws_url":"ws://127.0.0.1:8765"}
```

The URL is assembled by `build_websocket_url` in `nemo_voice_agent/utils/websocket_url.py` from three
server-side values — it never echoes anything the client sent:

| Environment Variable | Default | Notes |
| --- | --- | --- |
| `WEBSOCKET_SCHEME` | `ws` | Must be `ws` or `wss`; anything else raises `ValueError` at request time. |
| `SERVER_PUBLIC_HOST` | `127.0.0.1` | Must be reachable **from the client machine**. If you pass a full URL, only the host part is kept; IPv6 literals are bracketed. |
| `WEBSOCKET_PORT` | `8765` | Port the transport listens on. |

The app is created with permissive CORS (`allow_origins=["*"]`), so a browser on another origin can call
it directly. The `/ws` route on the FastAPI app is an unimplemented stub — ignore it. Full variable list
is in [Environment variables](../../../reference/runtime/environment.md).

## Step 2: The WebSocket

The transport is Pipecat's `SingleClientWebsocketServerTransport`, built by `build_ws_transport` in
`nemo_voice_agent/pipecat/services/nemo/builders.py` with a `ProtobufFrameSerializer`. Every WebSocket
message — in both directions — is a binary Protobuf `Frame` with a oneof:

| Oneof Field | Direction | Meaning |
| --- | --- | --- |
| `audio` | both | `AudioRawFrame`: `audio` bytes, `sample_rate`, `num_channels`, `pts`. |
| `message` | both | `MessageFrame`: `data` is a JSON **string** holding an RTVI message. |
| `text` | both | Plain `TextFrame`. |
| `transcription` | both | `TranscriptionFrame` with `text`, `user_id`, `timestamp`. |
| `interruption` | both | Interruption signal. |

Audio is 16-bit signed little-endian PCM, mono. Inbound audio is expected at
`transport.audio_in_sample_rate` (default 16000). Outbound audio follows the TTS service's rate unless
you set `transport.audio_out_sample_rate`. The JavaScript transport plays back at 24 kHz by default.

### RTVI Messages

Control traffic rides inside `MessageFrame.data` as a JSON object with `label`, `type`, `id`, and `data`
keys. Two exchanges matter to every client:

1. **`client-ready`** — the client must send it after connecting. The server replies with `bot-ready`,
   and, because the example server passes `talk_first=True`, queues an `LLMRunFrame` so the bot speaks
   first. A client that never sends `client-ready` remains silent.
2. **`client-message`** — a request/response call whose `data` is `{"t": "<type>", "d": {...}}`. The
   server answers with `server-response` (payload under `d`) or `error-response` on an unknown type or
   a raised exception. Dispatch is installed by `register_client_message_handlers` in
   `nemo_voice_agent/pipecat/processors/frameworks/rtvi_actions.py`.

The example server registers two custom types. `reset` restores the initial conversation context
and starts the opening turn on the same WebSocket connection. `pipeline-info` describes the pipeline for the
[Pipeline Inspector](#pipeline-inspector). The evaluation bots register five more types. Refer to
[RTVI Control Plane](rtvi-actions.md) and [RTVI Message Reference](../../../reference/runtime/rtvi-messages.md).

Server-to-client event messages (`user-transcription`, `bot-transcription`, `bot-llm-text`,
`bot-tts-text`, `bot-started-speaking`, `bot-stopped-speaking`, `metrics`, `server-message`, …) are
emitted by the `RTVIObserver` attached to the pipeline worker.

## Browser Client

`examples/generic_voice_agent/client/` is a vanilla-TypeScript Vite app built on
`@pipecat-ai/client-js` and `@pipecat-ai/websocket-transport`. The whole connection is three calls in
`src/app.ts`:

```ts
const transport = new WebSocketTransport();
const client = new PipecatClient({ transport, enableMic: true, enableCam: false, callbacks });
await client.initDevices();
await client.connect({ endpoint: "http://<host>:7860/connect" });
```

`connect()` issues the `POST`, reads `ws_url` out of the JSON response, and gives it to the transport. You do
not connect to the socket directly. The `reset` message goes through
`client.sendClientRequest("reset", {})`, which resolves with the handler's return value.

Run it with `npm install && npm run dev`. The dev server listens on port 5173 on all interfaces and
proxies `/connect` to `http://0.0.0.0:7860`. The demo page has a **Server** dropdown. Leave it on
"WebSocket Server", which points at port 7860. Startup details are in the
[Quickstart](../../../get-started/quickstart.md).

## Pipeline Inspector

The browser client uses a dark theme and always shows the session controls and **Live transcript**.
If the server sends speaker tags, the transcript labels each speaker's words, even within a turn.
Select **Debug Info** or press `l` to show or hide the log. The **Server** dropdown is available while disconnected.

The inspector is off by default. To enable it, set `inspector.enabled: true` in the server config,
restart the server, and reconnect. The inspector marks ignored backchannels and interruptions in
the transcript and adds three views.

- The **pipeline strip** lists the models and registered tools. Each stage lights up while it works.
- The **Turn timeline** shows speech, end-of-turn checks, tool calls, and agent audio on a shared time axis.
  Each row shows the response time for one turn. The header shows the median.
- The **Tool calls** panel shows each call's main arguments, duration, and outcome.

### How It Works

`PipelineEventObserver` in `nemo_voice_agent/pipecat/processors/frameworks/pipeline_events.py` watches the frames
of the pipeline and sends one RTVI `server-message` for each event. It never changes a frame. The decisions of
`NeMoTurnTakingService` that no frame shows reach the observer through the `event_callback` of the service.
Each message has this form:

```json
{ "type": "pipeline-event", "event": "tool.end", "t": 5123.42, "id": "call_1", "name": "tool_browser", "ms": 1307, "ok": true }
```

`t` is the monotonic clock of the server in seconds. The client places events by `t`, so network delay does
not distort the timeline.

| `event` | Other fields | Meaning |
| --- | --- | --- |
| `vad.start`, `vad.stop` | none | The voice activity detector opened or closed a speech segment |
| `eot.check` | `complete`, `inference_ms` | The end-of-turn model judged the speech so far |
| `eot.decision` | `source`, `inference_ms`, `vad_stop_to_decision_ms` | The user turn ended |
| `backchannel.ignored` | `text` | Speech during the agent reply matched a backchannel phrase and did not interrupt |
| `barge_in` | none | The user started a turn while the agent audio was playing |
| `tool.start` | `id`, `name`, `arguments` | A tool call started |
| `tool.end` | `id`, `name`, `ms`, `ok`, optional `error`, `cancelled`, `browser` | The call returned, failed, or was cancelled by an interruption. `ok` is false for a result with an `error` entry, for `success: false`, and for a missing result, which is what a timeout produces |
| `bot.start`, `bot.stop` | none | The agent audio started or stopped |

After `bot-ready`, the client sends the `pipeline-info` request. When the inspector is enabled, the reply
names the models and tools. If the server returns `{"enabled": false}` or does not support the request,
the client still displays the transcript from standard RTVI messages.

`PipelineEventObserver` extends the `RTVIObserver` of the project. To report events from your own server, pass
it to the `observers` of the pipeline worker in place of the `RTVIObserver`, not next to it,
bind `turn_taking.event_callback` to `observer.on_turn_taking_event`, and register
`create_pipeline_info_action(observer)` with the other client-message handlers. The example server shows the
wiring.

### Limitations

- The response time runs from the end of the user speech, as the voice activity detector reports it, to the
  first agent audio that leaves the server. It does not include the network or the audio buffer of the
  browser.
- `eot.check` and the `source` of `eot.decision` come from `NeMoTurnTakingService`. With
  `turn_taking.type: speech_timeout`, the timeline shows the end of each turn without them.
- Events carry the text of ignored backchannels and the arguments of tool calls. Every argument value is cut to
  160 characters, and tool results are not sent. Leave the inspector off when the client must not receive
  them.
- The inspector keeps the last 40 turns. An older turn leaves the page with its transcript and tool entries.
- When the connection drops, the bars that were still growing end at that moment, a running tool call is shown
  as disconnected, and the events of the next session start new rows.

### Client Tests

The client tests use Vitest and jsdom. Use Node.js 24 to meet the requirements of both the client
and its test dependencies.

```bash
cd examples/generic_voice_agent/client
npm install
npm test
```

## Non-Browser Client

Any WebSocket client works. `nemo_voice_agent/evaluation/bridge.py` is a complete Python implementation that
drives both bots in the eval harness. Use it as the implementation reference. A minimal client must:

1. `POST /connect` and read `ws_url` (or skip discovery and dial `ws://host:8765` directly).
2. Send a `client-ready` RTVI message and wait for `bot-ready`.
3. Stream 16 kHz mono PCM as serialized `OutputAudioRawFrame`s, paced in real time.
4. Deserialize incoming frames: audio arrives as `InputAudioRawFrame`, RTVI JSON as
   `InputTransportMessageFrame` with the parsed dict on `.message`.

```python
import asyncio
import json

import requests
import websockets
from pipecat.frames.frames import OutputAudioRawFrame
from pipecat.serializers.protobuf import MessageFrame, ProtobufFrameSerializer


async def main() -> None:
    serializer = ProtobufFrameSerializer()
    ws_url = requests.post("http://127.0.0.1:7860/connect", timeout=10).json()["ws_url"]

    async with websockets.connect(ws_url, ping_timeout=None) as ws:
        ready = {
            "label": "rtvi-ai",
            "type": "client-ready",
            "id": "client-ready-1",
            "data": {"version": "1.1.0", "about": {"library": "my-client", "library_version": "0.1.0"}},
        }
        await ws.send(await serializer.serialize(MessageFrame(data=json.dumps(ready))))

        # Then, per 20 ms tick: send microphone PCM.
        chunk = b"\x00" * 640  # 320 samples of int16 at 16 kHz
        await ws.send(await serializer.serialize(
            OutputAudioRawFrame(audio=chunk, sample_rate=16000, num_channels=1)
        ))

        async for message in ws:
            frame = await serializer.deserialize(message)
            print(type(frame).__name__)


asyncio.run(main())
```

Send `OutputAudioRawFrame` even though the server sees it as input — that is the direction the
serializer's tables expect.

## Connection Rules

Clients must follow these lifecycle rules to connect without replacing or corrupting the active session:

- **One client at a time.** While a client is connected, a second connection is closed immediately with
  WebSocket code `1013` and reason `Server already has a connected client`. The incumbent keeps talking.
- **The pipeline outlives the connection.** On disconnect the server deliberately does not end the
  pipeline task. The WebSocket listener lives inside the input transport, so ending the task would
  leave `/connect` advertising a dead port. The next client enters the same running pipeline.
- **Context survives reconnects.** Because the pipeline persists, so does the LLM conversation history.
  Send the `reset` message to clear it explicitly.

## Next

Continue with the protocol guide or reference that matches your integration work:

- [RTVI control plane](rtvi-actions.md) — add your own client message types.
- [RTVI message reference](../../../reference/runtime/rtvi-messages.md) — every message the server understands.
- [How it works](../../../about/architecture.md) — where the transport sits in the pipeline.
- [Troubleshooting](../../../troubleshooting/index.md) — connection failures and what causes them.
