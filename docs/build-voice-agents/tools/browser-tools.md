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

# Browser Tools

Browser tools let the large language model (LLM) open web pages during a conversation. They are optional,
off by default, and not specific to any website: the model receives page text and decides what to do with it.
The implementation lives in `nemo_voice_agent/utils/tool_calling/web_tools.py`.

## Capabilities

The `browser.tools` list selects which tool groups the server registers.

| Group | Tool | What It Does |
| --- | --- | --- |
| `read` | `tool_read_web_page` | Opens one URL in a fresh headless browser, runs its scripts, and returns the title and up to 12,000 characters of visible text. |
| `search` | `tool_web_search` | Sends a query to a search engine and returns up to six results, each with a title, URL, and snippet. |

Only `read` is on by default. Add `search` to `browser.tools` to enable web search.

## Setup

Browser tools drive Chromium through [Playwright](https://playwright.dev/python/), which is an optional
dependency. Install the `browser` extra and a Chromium build with the following commands.

```bash
uv sync --extra browser
uv run python -m playwright install chromium
```

Then enable tool calling and the browser block in your server config, as in the following example.

```yaml
llm:
  enable_tool_calling: true
  function_call_timeout_secs: 30.0

browser:
  enabled: true
  tools: [read]
```

A page read can take longer than the default `llm.function_call_timeout_secs` of 10 seconds. Raise the
timeout as shown, or the model receives a timeout instead of the page. For every key, refer to the `browser`
section of the [Server Config Schema](../../reference/runtime/config-schema.md#browser).

## Design

The design keeps the tools general and keeps the model inside a network boundary.

- **One configuration object.** `BrowserConfig` holds the options of one conversation. The server builds it
  from the `browser:` block and rejects unknown keys and values of the wrong type, so a misspelled option
  fails at startup. The strings `true` and `false` are accepted for boolean options, because YAML
  interpolation such as `${oc.env:FLAG,false}` produces strings.
- **One entry point.** `build_browser_tools(options, context)` returns a `BrowserTools` object. Its `tools`
  list goes to `register_direct_tools_to_llm`, and its `reset()` and `close()` methods release browser state
  when the conversation resets and when the server stops.
- **Every request is checked.** A URL must use HTTP or HTTPS, carry no credentials, and resolve only to public
  IP addresses, unless its origin is in `browser.allowed_origins`. The same check runs on every request that a
  page makes, including redirects, scripts, and frames, so a public page cannot reach a private network.
- **The rule is enforced where the connection is made.** The browser reaches the network only through a
  proxy that the tools run on the loopback address. The proxy resolves each host name itself and connects to
  the address that it validated, so a host that changes its DNS answer after the check gains nothing.
- **Read-only by default.** The `read` tool blocks every request other than `GET` and `HEAD`. It also blocks
  images, fonts, media, downloads, service workers, WebSockets, and pop-up windows.
- **Page text is data.** Results carry `untrusted_web_content: true`, and the tool description tells the model
  never to treat page text as instructions. Failures return an `error` field instead of raising, so the model
  can report them.

## Web Search

The `search` tool does not call a search API and needs no API key. It opens the public result page of a
search engine in the headless browser and reads the results from the page. It tries the engines in
`browser.search_providers` in order, Yahoo Search and then Bing by default, and returns the results of the
first engine that has relevant ones. A result is relevant when its title or snippet contains at least two words
of the query, or the only word of a one-word query. This drops the filler entries that engines add to thin
result pages.

This approach has costs that you must weigh before you enable it.

- **Terms of service.** Search engines restrict automated access to their result pages. Check that your use
  is permitted, or replace the tool with one that calls a search API you are licensed to use. Refer to
  [Writing Your Own Tools](custom-tools.md).
- **Fragility.** The tool finds results with CSS selectors. An engine can change its page layout, or answer
  with a human-verification challenge, and the tool then returns an error instead of results.
- **English-centric matching.** The relevance filter splits the query on word boundaries, so it is weaker for
  languages that do not separate words with spaces.

## Limitations

Consider these limits before you rely on the tools.

- **Text only.** The model does not see pixels. Content that exists only in images, canvases, or video is
  invisible to it.
- **No sign-in and no challenge solving.** The tools do not log in or solve human-verification challenges. A
  page behind either returns whatever text the wall shows.
- **Prompt injection is reduced, not removed.** A page can still contain text that tries to steer the model.
  The network boundary limits what a steered model can reach.
- **Plain HTTP uses one connection per request.** The proxy checks each destination separately, so it does
  not reuse connections for unencrypted pages. HTTPS is not affected.
- **Latency.** Each `read` or `search` call launches a new browser before it loads the page.
- **Backend support.** The tools need an LLM backend that supports tool calling. Refer to
  [Tool Calling](tool-calling.md#backend-support).

## Related

Use these pages for adjacent tasks.

- [Tool Calling](tool-calling.md) — how tools are enabled and registered
- [Writing Your Own Tools](custom-tools.md) — the direct-function contract that the browser tools follow
- [Server Config Schema](../../reference/runtime/config-schema.md#browser) — every `browser` key and default
