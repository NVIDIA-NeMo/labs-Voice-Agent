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
The implementation lives in `web_tools.py` and `browser_session.py` under
`nemo_voice_agent/utils/tool_calling/`.

## Capabilities

The `browser.tools` list selects which tool groups the server registers.

| Group | Tool | What It Does |
| --- | --- | --- |
| `read` | `tool_read_web_page` | Opens one URL in a fresh headless browser, runs its scripts, and returns the title and up to 12,000 characters of visible text. |
| `search` | `tool_web_search` | Sends a query to a search engine and returns up to six results, each with a title, URL, and snippet. |
| `interact` | `tool_browser` | Drives one persistent browser for the conversation: navigates, clicks, types, selects, presses keys, scrolls, and manages tabs on any website. |

Only `read` is on by default. Add `search` to `browser.tools` to enable web search, and `interact` to let
the model operate pages.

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

## Interactive Browsing

The `interact` group registers one function, `tool_browser(action, target, text)`. The model works in a loop:
it takes an action, receives a snapshot of the page, and chooses the next action from what the snapshot shows.

A snapshot contains the page title, URL, up to 4,000 characters of text, the open tabs, and up to 35 visible
interactive elements. Each element has a reference such as `3:e12`, which the model passes back as `target`
to act on that element. References belong to one snapshot. After the page changes, an old reference is
rejected with a message that tells the model to take a new snapshot, so the model cannot act on the wrong
control. A `target` can also be the exact visible label of a control or a `css=` selector.

The following table lists the actions.

| Action | Target | Text |
| --- | --- | --- |
| `navigate`, `new_tab` | URL | |
| `snapshot`, `back`, `forward`, `reload` | | |
| `click` | Element | |
| `type` | Element | Text to enter |
| `select` | Element | Label of the option |
| `press` | Element | Key, such as `Enter` |
| `scroll` | `up`, `down`, or a signed pixel count | |
| `find` | Text to locate and scroll to | |
| `read` | CSS selector whose text and attributes to return | |
| `switch_tab`, `close_tab` | Tab ID from the snapshot | |
| `wait` | Milliseconds, up to 3,000 | |

The browser keeps cookies, form contents, and tabs between calls. It closes when the conversation resets or
the server stops. Each action has a 25-second limit, so raise `llm.function_call_timeout_secs` to 30.

The following options tune the interactive browser.

- `blocked_selectors` lists controls that the tool refuses to act on, such as `"#pay"`. The tool checks the
  element that an action targets and the ancestors of that element. It does not stop other ways to the same
  outcome: with a blocked submit button, the model can still submit the form by pressing `Enter` in a field.
- `settle_ms` is the pause after each action before the page is observed.
- `concise_type_result` returns a short confirmation after `type` instead of a snapshot, which keeps long
  form entries out of the context. The confirmation reads the field back: when the page shortened or changed
  the text, it reports `ok: false` with the value that the field holds.
- `warm_start` and `start_url` launch the browser with the server and open a page, so the first action is
  fast.

## Visible Browser

By default the interactive browser is headless. To let the user watch it, point `browser.cdp_url` at a Chrome
that runs with remote debugging. The `interact` tool then works in a tab of that browser. The `read` tool
stays headless, so it never disturbs the visible window.

Start Chrome with a debugging port and a separate profile, as in the following example.

```bash
google-chrome --remote-debugging-port=9222 --user-data-dir=/tmp/voice-agent-chrome
```

Then set the address in the server config, as in the following example.

```yaml
browser:
  enabled: true
  tools: [read, interact]
  cdp_url: http://127.0.0.1:9222
  highlight: true
```

The tool takes a tab that already shows an origin from `allowed_origins`, then an empty tab, and otherwise
opens a new one. It compares whole origins, so a tab on another host or port that merely starts with the
same characters is not taken, and it never takes over another tab. When the model switches tabs, the tool
brings the selected tab forward. When the conversation resets or the server stops, the tool disconnects and
leaves the browser open.

While Chrome cannot be reached, the tool uses headless Chromium, and it moves to the visible browser on the
next action after Chrome answers. The page in the visible browser is not the page that the model last saw.
Unless that action is `navigate` or `new_tab`, the tool therefore does not perform it: it returns a snapshot
of the new page, marked `browser_changed`, and the model sends the action again if it still applies. The same
happens when a browser is replaced because its page was closed.

The network guarantee is narrower in a visible browser. The tools check the address of every request that
their tabs make before the request is sent, but they cannot make the browser connect through the checking
proxy, because they did not launch it. A host that changes its DNS answer between the check and the
connection can therefore reach a private address from a visible browser. Use the headless browser where
that risk is not acceptable.

When Chrome runs on a different machine from the server, such as the laptop of the user, forward the port
instead of exposing it. Run the following command on the machine with Chrome, and keep
`cdp_url: http://127.0.0.1:9222` on the server.

```bash
ssh -N -R 9222:127.0.0.1:9222 <server-host>
```

Two options help in this setup.

- `highlight` draws a ring around the element that the tool is about to use. The action itself is the same as
  without the option: text is filled into the chosen field in one edit, so the field keeps its constraints,
  such as a length limit, and the text stays in that field when the page moves the focus.
- `fast_actions` resolves `css=` targets and clicks with one round trip to the browser instead of several,
  which matters when each round trip crosses a network. The click is then a sequence of synthetic events, and
  it skips the checks that a real pointer click makes, such as whether another element covers the target.

> **Protect the debugging port.** The port gives full control of the browser, including its cookies and saved
> sessions, to anyone who can connect to it. Bind it to the loopback address, reach it through an
> authenticated tunnel, and use a separate browser profile.

## Sample Site

`examples/browser_sample_site/` holds PaperDesk, a small fictional review portal for trying the `interact`
tool without touching a real website. It has three linked pages, text boxes with a length limit, and a
submission that cannot be undone, so one short conversation exercises navigation, reading, typing, and a
confirmation. Serve it on the machine that runs the server with the following command.

```bash
python -m http.server 8011 --bind 127.0.0.1 --directory examples/browser_sample_site
```

The site is on a private address, so list its origin in `allowed_origins`, as in the following example.

```yaml
browser:
  enabled: true
  tools: [interact]
  allowed_origins: ["http://127.0.0.1:8011"]
  warm_start: true
  start_url: "http://127.0.0.1:8011/index.html"
```

The `README.md` in that directory describes the pages and lists things to say.

## Prompting Notes

The tool description already tells the model how to use the browser, but a small model follows a short,
explicit system prompt more reliably. `examples/generic_voice_agent/server/example_prompts/browser_assistant.txt`
is a starting point. To try it, start the server from `examples/generic_voice_agent/server/` with the
following settings.

```yaml
llm:
  enable_tool_calling: true
  function_call_timeout_secs: 30.0
  system_prompt: example_prompts/browser_assistant.txt

browser:
  enabled: true
  tools: [interact]
  concise_type_result: true
  warm_start: true
```

The following practices make a small model more dependable with the browser.

- **Register only the groups you need.** Each extra tool is another way to choose wrong. A model that has
  `interact` rarely needs `read`.
- **Ask for action, not narration.** Models tend to say that they will open a page without emitting the
  call. Tell the model to call the tool right away and to keep going until the task is done.
- **Point the model at the latest snapshot.** Tell it to use references from the most recent snapshot and to
  take a new snapshot when a reference is rejected or when it needs to see the page again. With
  `concise_type_result`, the result of `type` is a confirmation without an element list.
- **Set `concise_type_result`.** A snapshot truncates long field values, which a model can misread as a
  failed edit and type again. The short confirmation prevents the repeat.
- **Keep speech and page text apart.** Tell the model to summarize in a sentence or two and never to read
  out URLs, references, or long passages.
- **Limit retries.** A click or a submission that reports a failure may still have taken effect. Tell the
  model to retry only reads and results marked `action_not_performed`, to inspect the page after any other
  failure, and to stop and tell the user when it cannot tell whether a transaction went through.
- **Ask for confirmation in the prompt, and enforce authorization in the application.** Tell the model to
  ask before it buys, sends, publishes, or submits. The prompt is a request to the model, not a control.
  `blocked_selectors` keeps the model off a specific control, but it cannot require a spoken yes, and it
  does not stop another control from submitting the same transaction. Where a step needs authorization, the
  application that handles the transaction has to require it. Refer to [Limitations](#limitations).
- **Give the tool time.** Keep `llm.function_call_timeout_secs` at 30 or more, and use `warm_start` so the
  first action does not wait for the browser to launch.

For how tool availability changes model behavior in general, refer to
[Tool Calling](tool-calling.md#prompting-notes).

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
- **In the headless browser, the rule is enforced where the connection is made.** The headless browser
  reaches the network only through a proxy that the tools run on the loopback address. The proxy resolves
  each host name itself and connects to the address that it validated, so a host that changes its DNS answer
  after the check gains nothing. This does not hold for a visible browser, which the tools do not launch.
  Refer to [Visible Browser](#visible-browser).
- **Read-only by default.** The `read` tool blocks every request other than `GET` and `HEAD`. It also blocks
  images, fonts, media, downloads, service workers, WebSockets, and pop-up windows. The `interact` tool allows
  other request methods, because forms need them, and keeps every other block.
- **One generic tool, not one per website.** The interactive browser exposes actions on elements. It contains
  no code for particular websites, so it works on a page that it has never seen.
- **Bounded context.** After each action, older browser results in the LLM context are replaced by short
  summaries. The snapshot that holds the current references is kept whole.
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
- **Actions have effects.** The `interact` tool can submit forms on any page that it can open. The tool
  description tells the model not to buy, publish, or send without explicit authorization, but that is an
  instruction, not a control.
- **The options do not prevent transactions.** `blocked_selectors` blocks actions on the listed elements,
  not the outcome that those elements lead to. `allowed_origins` adds private origins that the browser can
  open; it does not restrict the browser to them, and every public website stays reachable. To prevent a
  purchase or a submission, require authorization in the application that handles the transaction, for
  example a confirmation that only the user can give.
- **Partial page coverage.** A snapshot lists at most 35 elements, with the ones in view first. The tool does
  not act inside frames, upload files, drag, or hover.
- **Weaker isolation in a visible browser.** The request checks cover the tabs that the tool uses. Other
  tabs, and windows that a page opens by itself, belong to the user's browser and are not checked. Downloads,
  service workers, and WebSockets are not blocked there, and the browser keeps the user's cookies.
  Addresses are checked before each request, but the proxy that enforces the rule at connection time applies
  only to the headless browser, so DNS rebinding is not prevented there.
- **One browser per server.** The interactive browser serves one conversation at a time.
- **Latency.** Each `read` or `search` call launches a new browser before it loads the page. The interactive browser
  launches once, on its first action or at startup with `warm_start`.
- **Backend support.** The tools need an LLM backend that supports tool calling. Refer to
  [Tool Calling](tool-calling.md#backend-support).

## Related

Use these pages for adjacent tasks.

- [Tool Calling](tool-calling.md) — how tools are enabled and registered
- [Writing Your Own Tools](custom-tools.md) — the direct-function contract that the browser tools follow
- [Server Config Schema](../../reference/runtime/config-schema.md#browser) — every `browser` key and default
