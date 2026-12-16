# PaperDesk Sample Site

PaperDesk is a small, fictional review portal for trying the Voice Agent browser tools without touching a
real website. An author has three reviews of a paper and eighteen minutes to answer them. One short
conversation exercises navigation, reading, following a link, typing into a form, and a submission that
cannot be undone.

Everything on the site is invented: the portal, the people, the reviews, and the cited paper. Every page
says so in its footer. The site is static, makes no network requests, and keeps its state in the tab's
session storage.

## Pages

| Page | What it has |
| --- | --- |
| `index.html` | The list of submissions, with one entry and an **Open reviews** button |
| `submission/2417.html` | Three reviews, a rebuttal box under each with a limit of 2,500 characters, and **Submit rebuttal** |
| `papers/featherstone2025.html` | The paper that one review cites, with an abstract and references |

Opening `index.html` starts the story over: the countdown returns to 18:00 and the drafts are cleared.
After **Submit rebuttal**, the boxes are read-only and the page shows when the rebuttal was received.

## Run It

Serve the directory on the machine that runs the Voice Agent server. The pages use absolute paths, so serve
this directory as the root of the site.

```bash
python -m http.server 8011 --bind 127.0.0.1 --directory examples/browser_sample_site
```

The browser tools refuse private addresses unless the origin is listed, so add the origin to
`allowed_origins`. The following settings also open the site when the server starts.

```yaml
llm:
  enable_tool_calling: true
  function_call_timeout_secs: 30.0
  system_prompt: example_prompts/browser_assistant.txt

browser:
  enabled: true
  tools: [interact]
  allowed_origins: ["http://127.0.0.1:8011"]
  concise_type_result: true
  warm_start: true
  start_url: "http://127.0.0.1:8011/index.html"
```

To watch the agent work, add `cdp_url` and `highlight` as described in
[Browser Tools](../../docs/build-voice-agents/tools/browser-tools.md).

## Things to Say

The agent's words and tool calls are whatever the model produces, so treat the right column as what a
working setup does, not as a script.

| Say | What should happen |
| --- | --- |
| "Open the reviews for my submission." | The agent clicks **Open reviews** and tells you that there are three reviews and one of them is a reject. |
| "What does Reviewer Two want?" | The agent reports that Reviewer 2 asks for a comparison against Featherstone and Quill. |
| "Open the paper that Reviewer Two cites. What is it about?" | The agent follows the link. The paper is about the song of zebra finches. |
| "Go back, and write a short and polite rebuttal to Reviewer Two. Say that the cited paper is about birdsong." | The agent returns to the reviews and types into the box under Reviewer 2. |
| "Submit it." | With the example prompt, the agent says what it is about to submit and waits. |
| "Yes, submit it." | The agent clicks **Submit rebuttal**, and the page shows "Rebuttal received". |

To start over, ask the agent to open the submissions page, or reset the conversation in the client.

## What It Shows

- **Element references.** Three boxes look alike. The model has to pick the box that belongs to Reviewer 2
  from the snapshot.
- **Page text is data.** The reviews and the cited paper are text for the model to report, not instructions.
- **Irreversible actions.** **Submit rebuttal** locks the form. The example prompt asks for confirmation
  first. To make the button unusable for the model, add `blocked_selectors: ["#submit-rebuttal"]`.
- **Field limits.** The rebuttal boxes have a length limit, and the confirmation of a `type` action reports
  what the field holds.
