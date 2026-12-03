# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Check the Nemotron Nano v2 tool parser through vLLM's plugin loader."""

import json
from pathlib import Path
from types import SimpleNamespace

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.tool_parsers.abstract_tool_parser import ToolParserManager


def test_nemotron_tool_parser_loads_and_accepts_request_tools(monkeypatch):
    path = (
        Path(__file__).resolve().parents[2]
        / "examples/generic_voice_agent/server/parsers/nemotron_toolcall_parser_streaming.py"
    )
    monkeypatch.setattr(ToolParserManager, "tool_parsers", ToolParserManager.tool_parsers.copy())
    ToolParserManager.import_tool_parser(str(path))
    parser_class = ToolParserManager.get_tool_parser("nemotron_json")
    tokenizer = SimpleNamespace(get_vocab=lambda: {"<TOOLCALL>": 1})
    request = ChatCompletionRequest(
        model="nemotron-nano-v2",
        messages=[{"role": "user", "content": "Check the weather in Toronto."}],
        tools=[{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}],
    )
    parser = parser_class(tokenizer, request.tools)

    output = '<TOOLCALL>[{"name":"weather","arguments":{"city":"Toronto"}}]'
    result = parser.extract_tool_calls(output, request)

    assert result.tools_called
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].function.name == "weather"
    assert json.loads(result.tool_calls[0].function.arguments) == {"city": "Toronto"}
