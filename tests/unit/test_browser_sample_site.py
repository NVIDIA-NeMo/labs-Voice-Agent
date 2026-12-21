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

"""The PaperDesk sample site: it is self-contained, and the ``interact`` tool can complete its story."""

import asyncio
import functools
import http.server
import threading
from html.parser import HTMLParser
from pathlib import Path

import pytest

from nemo_voice_agent.utils.tool_calling.browser_session import BrowserSession
from nemo_voice_agent.utils.tool_calling.web_tools import BrowserConfig


SITE = Path(__file__).resolve().parents[2] / "examples" / "browser_sample_site"
PAGES = ["index.html", "submission/2417.html", "papers/featherstone2025.html"]


class _Links(HTMLParser):
    """Collect the addresses that a page links to or loads."""

    def __init__(self):
        super().__init__()
        self.found = []

    def handle_starttag(self, tag, attrs):
        self.found += [value for name, value in attrs if name in ("href", "src", "action") and value]


@pytest.mark.parametrize("page", PAGES)
def test_pages_link_only_to_files_of_the_site(page):
    parser = _Links()
    parser.feed((SITE / page).read_text())
    assert parser.found
    for address in parser.found:
        # Absolute paths on the site itself: no other host, and nothing that is missing.
        assert address.startswith("/") and not address.startswith("//"), address
        assert (SITE / address.lstrip("/")).is_file(), address


def test_assets_make_no_network_requests():
    script = (SITE / "assets" / "paperdesk.js").read_text()
    style = (SITE / "assets" / "paperdesk.css").read_text()
    for call in ("fetch(", "XMLHttpRequest", "WebSocket", "sendBeacon", "import("):
        assert call not in script
    assert "url(" not in style and "@import" not in style


@pytest.fixture(scope="module")
def site():
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(SITE))
    handler.log_message = lambda *args: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_the_interact_tool_completes_the_story(site):
    pytest.importorskip("playwright.async_api")

    async def run():
        config = BrowserConfig(
            enabled=True, tools=("interact",), allowed_origins=(site,), settle_ms=0, concise_type_result=True
        )
        browser = BrowserSession(config)
        try:
            snapshot = await browser.perform("navigate", f"{site}/index.html")
            assert "My submissions" in snapshot["title"] and "Reviews available" in snapshot["text"]

            snapshot = await browser.perform("click", "Open reviews for submission 2417")
            assert snapshot["url"] == f"{site}/submission/2417.html"
            assert "Featherstone and Quill (2025)" in snapshot["text"] and "Reject (1)" in snapshot["text"]

            snapshot = await browser.perform("click", "Featherstone and Quill (2025)")
            assert snapshot["url"] == f"{site}/papers/featherstone2025.html" and "zebra finches" in snapshot["text"]

            snapshot = await browser.perform("back")
            assert snapshot["url"] == f"{site}/submission/2417.html"

            # Three boxes look alike; the label picks the one that belongs to Reviewer 2.
            reply = "The cited paper studies birdsong, not speech."
            typed = await browser.perform("type", "Rebuttal to Reviewer 2", reply)
            assert typed["ok"] is True
            page = browser._page
            assert await page.locator("#rebuttal-2").input_value() == reply
            assert await page.locator("#rebuttal-1").input_value() == ""
            assert await page.locator("#count-2").inner_text() == f"{len(reply)} / 2500"

            snapshot = await browser.perform("click", "Submit rebuttal")
            assert "Rebuttal received" in snapshot["text"]
            assert await page.locator("#submit-rebuttal").is_disabled()
            assert await page.locator("#rebuttal-2").get_attribute("readonly") is not None

            # Opening the first page starts the story over.
            await browser.perform("navigate", f"{site}/index.html")
            await browser.perform("click", "Open reviews for submission 2417")
            assert await browser._page.locator("#rebuttal-2").input_value() == ""
            assert not await browser._page.locator("#submit-rebuttal").is_disabled()
        except Exception as exc:
            if "Executable doesn't exist" in str(exc) or "playwright install" in str(exc):
                pytest.skip("Chromium is not installed; run: python -m playwright install chromium")
            raise
        finally:
            await browser.close()

    asyncio.run(run())
