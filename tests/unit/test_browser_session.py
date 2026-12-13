# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The interactive browser session, against a local website and against fakes."""

import asyncio
import functools
import http.server
import json
import socket
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from pipecat.adapters.schemas.direct_function import DirectFunctionWrapper

from nemo_voice_agent.utils.tool_calling import browser_session
from nemo_voice_agent.utils.tool_calling.browser_session import BrowserSession
from nemo_voice_agent.utils.tool_calling.web_tools import BrowserConfig, BrowserPage, build_browser_tools


FORM = """<title>Form</title>
<form onsubmit="event.preventDefault();document.getElementById('out').innerText='Submitted '+this.q.value">
  <label>Search<input name="q"></label><button>Go</button></form>
<label>Size<select><option>Small</option><option>Medium</option></select></label>
<input type="password" value="do-not-expose"><p id="out"></p>
<label>Code<input name="code" maxlength="3"></label>
<button id="pay" onclick="document.getElementById('out').innerText='Paid'">Pay now</button>"""

# A form that moves the focus to its second field as soon as the first one receives input.
FOCUS = """<title>Focus</title>
<label>Code<input name="code" oninput="document.querySelector('[name=notes]').focus()"></label>
<label>Notes<input name="notes"></label>"""

PAGES = {
    "/": "<title>Home</title><h1>Fixture home</h1><a href='/form'>Open form</a>"
    "<a href='/second' target='_blank'>New window</a><div style='height:3000px'></div><p>Footer note</p>",
    "/form": FORM,
    "/focus": FOCUS,
    "/second": "<title>Second</title><p>Second page</p>",
}


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = PAGES.get(self.path.split("?")[0])
        self.send_response(200 if body is not None else 404)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write((body or "not found").encode())

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def site():
    """A local website, reachable only because its origin is listed in ``allowed_origins``."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def needs_chromium(test):
    """Skip a test when Playwright or its Chromium build is not installed."""

    @functools.wraps(test)
    def wrapper(*args, **kwargs):
        pytest.importorskip("playwright.async_api")
        try:
            return test(*args, **kwargs)
        except Exception as exc:
            if "Executable doesn't exist" in str(exc) or "playwright install" in str(exc):
                pytest.skip("Chromium is not installed; run: python -m playwright install chromium")
            raise

    return wrapper


def _config(site, **options):
    return BrowserConfig(enabled=True, tools=("interact",), allowed_origins=(site,), settle_ms=0, **options)


def _ref(snapshot, **wanted):
    """The ref of the first element of ``snapshot`` whose fields equal ``wanted``."""
    return next(e["ref"] for e in snapshot["elements"] if all(e.get(k) == v for k, v in wanted.items()))


# --- Against a real browser and a local website -------------------------------------------


@needs_chromium
def test_forms_keep_their_state_and_old_refs_are_rejected(site):
    async def run():
        browser = BrowserSession(_config(site))
        try:
            snapshot = await browser.perform("navigate", f"{site}/form")
            assert browser.mode == "headless" and snapshot["title"] == "Form" and snapshot["untrusted_web_content"]
            assert "do-not-expose" not in str(snapshot)
            assert "do-not-expose" not in str(await browser.perform("read", 'input[type="password"]'))
            snapshot = await browser.perform("find", "Search")
            assert snapshot["text_match_found"]
            field = _ref(snapshot, tag="input", name="q")
            snapshot = await browser.perform("type", field, "white shorts")
            with pytest.raises(ValueError, match="stale"):
                await browser.perform("click", field)
            snapshot = await browser.perform("press", _ref(snapshot, tag="input", name="q"), "Enter")
            assert "Submitted white shorts" in snapshot["text"]
            snapshot = await browser.perform("select", _ref(snapshot, tag="select"), "Medium")
            assert next(e for e in snapshot["elements"] if e["tag"] == "select")["value"] == "Medium"
            field = _ref(snapshot, tag="input", name="q")
            await browser._page.locator("input[name=q]").evaluate("el => el.outerHTML = '<input name=q>'")
            with pytest.raises(ValueError, match="replaced"):
                await browser.perform("type", field, "new text")
            # Exact visible labels and css= selectors work without a ref.
            await browser.perform("type", "Search", "label entry")
            assert "Submitted label entry" in (await browser.perform("click", "Go"))["text"]
            await browser.perform("type", "css=input[name=q]", "CSS entry")
            with pytest.raises(ValueError, match="No visible element"):
                await browser.perform("click", "Not on the page")
            with pytest.raises(ValueError, match="Provide a current ref"):
                await browser.perform("click", "")
            await browser._page.set_content("<button>Duplicate</button><button>Duplicate</button>")
            with pytest.raises(ValueError, match="ambiguous"):
                await browser.perform("click", "Duplicate")
        finally:
            await browser.close()
        assert browser._manager is None and browser.mode == ""

    asyncio.run(run())


@needs_chromium
def test_navigation_history_tabs_and_scrolling(site):
    async def run():
        browser = BrowserSession(_config(site))
        try:
            snapshot = await browser.perform("navigate", f"{site}/")
            assert [tab["active"] for tab in snapshot["tabs"]] == [True]
            snapshot = await browser.perform("click", _ref(snapshot, label="Open form"))
            assert snapshot["url"] == f"{site}/form"
            assert (await browser.perform("back"))["url"] == f"{site}/"
            assert (await browser.perform("forward"))["url"] == f"{site}/form"
            assert (await browser.perform("reload"))["title"] == "Form"
            # A new-window link opens in the same guarded tab.
            snapshot = await browser.perform("navigate", f"{site}/")
            snapshot = await browser.perform("click", _ref(snapshot, label="New window"))
            assert snapshot["url"] == f"{site}/second" and len(snapshot["tabs"]) == 1
            snapshot = await browser.perform("new_tab", f"{site}/")
            assert [tab["active"] for tab in snapshot["tabs"]] == [False, True]
            assert (await browser.perform("switch_tab", "0"))["url"] == f"{site}/second"
            with pytest.raises(ValueError, match="Unknown tab"):
                await browser.perform("switch_tab", "7")
            snapshot = await browser.perform("close_tab", "0")
            assert len(snapshot["tabs"]) == 1 and snapshot["url"] == f"{site}/"
            with pytest.raises(ValueError, match="Keep one tab"):
                await browser.perform("close_tab")
            await browser.perform("scroll", "down")
            assert await browser._page.evaluate("scrollY") == 700
            await browser.perform("scroll", "-200")
            assert await browser._page.evaluate("scrollY") == 500
            snapshot = await browser.perform("find", "", "Footer note")
            assert snapshot["text_match_found"] and await browser._page.evaluate("scrollY") > 1000
            await browser.perform("wait", "10")
            # Only allowed origins and public addresses can be opened.
            with pytest.raises(ValueError, match="public websites"):
                await browser.perform("navigate", "http://127.0.0.1:9/")
        finally:
            await browser.close()

    asyncio.run(run())


@needs_chromium
def test_blocked_selectors_concise_typing_and_restart(site):
    async def run():
        browser = BrowserSession(_config(site, blocked_selectors=("#pay",), concise_type_result=True))
        try:
            await browser.perform("navigate", f"{site}/form")
            with pytest.raises(ValueError, match="blocked by configuration"):
                await browser.perform("click", "Pay now")
            assert await browser._page.locator("#out").inner_text() == ""
            result = await browser.perform("type", "Search", "kayak")
            assert result["ok"] and result["field_now_contains_exactly_the_text"] and result["characters"] == 5
            assert "elements" not in result and "Do not type it again" in result["note"]
            # A field that shortens the text is reported as a failed edit, with what it holds.
            result = await browser.perform("type", "Code", "ABCDEF")
            assert result["ok"] is False and result["field_now_contains_exactly_the_text"] is False
            assert result["field_value"] == "ABC" and result["characters"] == 3
            assert result["characters_requested"] == 6
            assert "does not contain the requested text" in result["note"]
            assert "Do not type it again" not in result["note"]
            # A page that was closed behind the session's back is replaced on the next action.
            await browser._page.close()
            assert (await browser.perform("navigate", f"{site}/second"))["title"] == "Second"
        finally:
            await browser.close()

    asyncio.run(run())


@needs_chromium
def test_warm_start_opens_the_start_url_and_reset_clears_state(site):
    async def run():
        built = build_browser_tools(
            {
                "enabled": True,
                "tools": ["interact"],
                "allowed_origins": [site],
                "settle_ms": 0,
                "warm_start": True,
                "start_url": f"{site}/form",
            }
        )
        session = built.session
        try:
            await built.start()
            if session._page is None:
                # A failed warm start is only logged. Start the browser the ordinary way, so that
                # a missing Chromium skips this test instead of failing it.
                await session.perform("snapshot")
            assert session._page.url == f"{site}/form"
            await session.perform("type", "Search", "to be forgotten")
            await built.reset()
            assert session._page.url == f"{site}/form"
            assert await session._page.locator("input[name=q]").input_value() == ""
        finally:
            await built.close()
        assert session._manager is None

    asyncio.run(run())


@needs_chromium
@pytest.mark.parametrize("highlight", [True, False])
def test_typing_stays_in_the_chosen_field_when_the_page_moves_the_focus(site, highlight):
    async def run():
        browser = BrowserSession(_config(site, highlight=highlight))
        try:
            await browser.perform("navigate", f"{site}/focus")
            await browser.perform("type", "Code", "ABCDEF")
            assert await browser._page.locator("input[name=code]").input_value() == "ABCDEF"
            assert await browser._page.locator("input[name=notes]").input_value() == ""
            assert await browser._page.evaluate("document.activeElement.name") == "notes"
        finally:
            await browser.close()

    asyncio.run(run())


@needs_chromium
def test_highlight_and_fast_actions_in_the_headless_browser(site):
    async def run():
        browser = BrowserSession(_config(site, highlight=True, fast_actions=True))
        try:
            snapshot = await browser.perform("navigate", f"{site}/form")
            await browser.perform("type", "css=input[name=q]", "typed visibly")
            assert await browser._page.locator("[data-browser-tool-highlight]").count() == 1
            # With highlighting, a field with a length limit keeps its limit.
            await browser.perform("type", "Code", "ABCDEF")
            assert await browser._page.locator("input[name=code]").input_value() == "ABC"
            await browser.perform("type", "Code", "Z")
            assert await browser._page.locator("input[name=code]").input_value() == "Z"
            assert "Submitted typed visibly" in (await browser.perform("click", "css=form button"))["text"]
            # Highlighting does not break elements that the visible typing cannot fill.
            snapshot = await browser.perform("select", "css=select", "Medium")
            assert next(e for e in snapshot["elements"] if e["tag"] == "select")["value"] == "Medium"
            with pytest.raises(ValueError, match="ambiguous"):
                await browser.perform("click", "css=button")
            with pytest.raises(ValueError, match="No visible element"):
                await browser.perform("click", "css=#absent")
            # A selector that only Playwright understands still works.
            assert "Paid" in (await browser.perform("click", "css=button:has-text('Pay now')"))["text"]
            # A fast click that navigates waits for the new page, and a new-window link opens here.
            snapshot = await browser.perform("navigate", f"{site}/")
            assert (await browser.perform("click", "css=a[href='/form']"))["url"] == f"{site}/form"
            await browser.perform("navigate", f"{site}/")
            snapshot = await browser.perform("click", "css=a[target=_blank]")
            assert snapshot["url"] == f"{site}/second" and len(snapshot["tabs"]) == 1
            assert (await browser.perform("find", "Second page"))["text_match_found"]
        finally:
            await browser.close()

    asyncio.run(run())


def _free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@needs_chromium
def test_visible_chrome_is_used_when_reachable_and_left_open(site):
    from playwright.async_api import async_playwright

    async def run():
        port = _free_port()
        config = _config(site, cdp_url=f"http://127.0.0.1:{port}", highlight=True)
        browser = BrowserSession(config)
        async with async_playwright() as playwright:
            try:
                # Nothing listens yet: the session falls back to the headless browser.
                await browser.perform("navigate", f"{site}/form")
                assert browser.mode == "headless"
                chrome = await playwright.chromium.launch(args=[f"--remote-debugging-port={port}"])
                try:
                    # The user's browser already shows a form with the same labels as the page
                    # that the headless browser is on.
                    user = await playwright.chromium.connect_over_cdp(config.cdp_url)
                    tab = await user.contexts[0].new_page()
                    await tab.goto(f"{site}/form?visible")
                    # The next action notices the visible browser and moves to it. It is not
                    # applied to the other page: the model gets that page's snapshot instead.
                    result = await browser.perform("type", "Code", "XYZ")
                    assert browser.mode == "cdp" and result["browser_changed"]
                    assert result["action_not_performed"] == "type" and "not performed" in result["note"]
                    assert result["url"] == f"{site}/form?visible" and result["elements"]
                    assert await tab.locator("input[name=code]").input_value() == ""
                    # Sent again, the action applies to the page that the model has now seen.
                    await browser.perform("type", "Code", "XY")
                    assert await tab.locator("input[name=code]").input_value() == "XY"
                    # With highlighting, the length limit of the field still holds.
                    await browser.perform("type", "Code", "ABCDEF")
                    assert await tab.locator("input[name=code]").input_value() == "ABC"
                    snapshot = await browser.perform("navigate", f"{site}/form")
                    assert browser.mode == "cdp" and snapshot["title"] == "Form"
                    await browser.perform("type", "Search", "seen by the user")
                    assert "Submitted seen by the user" in (await browser.perform("click", "Go"))["text"]
                    snapshot = await browser.perform("new_tab", f"{site}/second")
                    assert len(snapshot["tabs"]) == 2
                    assert (await browser.perform("switch_tab", "0"))["url"] == f"{site}/form"
                    with pytest.raises(ValueError, match="public websites"):
                        await browser.perform("navigate", "http://127.0.0.1:9/")
                    await browser.close()
                    # Closing the session only disconnects: the user's browser keeps its tabs.
                    assert chrome.is_connected()
                    again = BrowserSession(config)
                    try:
                        # A new session takes the tab that already shows an allowed origin.
                        assert (await again.perform("snapshot"))["url"].startswith(site)
                        assert again.mode == "cdp"
                    finally:
                        await again.close()
                finally:
                    await chrome.close()
                # The visible browser is gone: the session starts a headless one again.
                assert (await browser.perform("navigate", f"{site}/"))["title"] == "Home"
                assert browser.mode == "headless"
            finally:
                await browser.close()

    asyncio.run(run())


# --- Against fakes, so that these run where no browser is installed -----------------------


def _fake_session(config=None, context=None):
    """A session whose browser is a mock, with one open page at https://example.com/."""
    page = MagicMock()
    page.url = "https://example.com/"
    page.is_closed.return_value = False
    page.context.browser.is_connected.return_value = True
    page.context.pages = [page]
    for name in ("goto", "wait_for_timeout", "go_back", "go_forward", "reload", "wait_for_function", "close"):
        setattr(page, name, AsyncMock())
    page.wait_for_load_state = AsyncMock()

    async def evaluate(script, arg=None):
        if script is browser_session.SNAPSHOT_JS:
            return {"title": "Example", "text": "hello", "elements": [{"ref": "e0", "tag": "a", "disabled": False}]}
        return None

    page.evaluate = AsyncMock(side_effect=evaluate)
    session = BrowserSession(config or BrowserConfig(settle_ms=0), context)
    session._manager = SimpleNamespace(__aexit__=AsyncMock())
    session._opened = BrowserPage(page=page, allowed_pages={page})
    session._page = page
    return session, page


def test_tool_schema_and_errors_are_delivered_once(monkeypatch):
    async def run():
        browser = BrowserSession()
        DirectFunctionWrapper(browser.tool_browser)
        callback = AsyncMock()
        monkeypatch.setattr(browser, "perform", AsyncMock(side_effect=ValueError("stale ref")))
        await browser.tool_browser(SimpleNamespace(result_callback=callback), "click", "1:e2")
        callback.assert_awaited_once()
        assert "stale ref" in callback.call_args.args[0]["error"]
        monkeypatch.setattr(browser, "perform", AsyncMock(return_value={"title": "ok"}))
        callback.reset_mock()
        await browser.tool_browser(SimpleNamespace(result_callback=callback), "snapshot")
        callback.assert_awaited_once_with({"title": "ok"})

    asyncio.run(run())


def test_arguments_are_validated_before_the_browser_starts():
    async def run():
        browser = BrowserSession()
        with pytest.raises(ValueError, match="Unknown browser action"):
            await browser.perform("purchase")
        with pytest.raises(ValueError, match="size limit"):
            await browser.perform("type", "css=input", "x" * 4001)
        assert browser._manager is None and browser.mode == ""
        await browser.close()

    asyncio.run(run())


def test_actions_on_a_fake_page(monkeypatch):
    async def run():
        session, page = _fake_session()
        monkeypatch.setattr(browser_session, "check_url", AsyncMock())
        snapshot = await session.perform("navigate", "https://example.com/next")
        page.goto.assert_awaited_once_with("https://example.com/next", wait_until="domcontentloaded", timeout=15000)
        assert snapshot["elements"] == [{"ref": "1:e0", "tag": "a"}]
        assert snapshot["tabs"] == [{"id": "0", "url": "https://example.com/", "active": True}]
        for action, method in (("back", page.go_back), ("forward", page.go_forward), ("reload", page.reload)):
            await session.perform(action)
            method.assert_awaited_once()
        await session.perform("scroll", "up")
        assert page.evaluate.await_args_list[-2].args == ("y => window.scrollBy(0, y)", -700)
        await session.perform("scroll", "99999")
        assert page.evaluate.await_args_list[-2].args[1] == 4000
        await session.perform("wait", "99999")
        page.wait_for_timeout.assert_awaited_with(3000)
        await session.perform("find", "needle")
        assert page.evaluate.await_args_list[-2].args == (browser_session.FIND_JS, ["needle", False])
        page.locator.return_value.evaluate_all = AsyncMock(return_value=[{"tag": "P"}])
        assert (await session.perform("read", "p"))["matches"] == [{"tag": "P"}]
        assert session._generation == 8
        with pytest.raises(ValueError, match="Keep one tab"):
            await session.perform("close_tab", "0")

    asyncio.run(run())


def test_a_dead_page_restarts_the_browser(monkeypatch):
    async def run():
        session, page = _fake_session()
        old_manager = session._manager
        page.is_closed.return_value = True
        new_page = MagicMock()
        manager = SimpleNamespace(
            __aenter__=AsyncMock(return_value=BrowserPage(page=new_page, allowed_pages={new_page})),
            __aexit__=AsyncMock(),
        )
        open_page = MagicMock(return_value=manager)
        monkeypatch.setattr(browser_session, "open_page", open_page)
        await session._start()
        old_manager.__aexit__.assert_awaited_once()
        open_page.assert_called_once_with(session.config, allow_writes=True, visible=True)
        assert session._page is new_page and session.mode == "headless"
        await session.close()
        manager.__aexit__.assert_awaited_once()

    asyncio.run(run())


def test_a_failed_warm_start_is_logged_not_raised(monkeypatch):
    async def run():
        session = BrowserSession(BrowserConfig(warm_start=True))
        monkeypatch.setattr(session, "_start", AsyncMock(side_effect=RuntimeError("no browser")))
        await session.reset()
        session._start.assert_awaited_once()

    asyncio.run(run())


def test_build_browser_tools_wires_the_session(monkeypatch):
    async def run():
        built = build_browser_tools({"enabled": True, "tools": ["read", "interact"]}, context="context")
        assert [tool.__name__ for tool in built.tools] == ["tool_read_web_page", "tool_browser"]
        assert built.session._context == "context"
        monkeypatch.setattr(built.session, "warm", AsyncMock())
        monkeypatch.setattr(built.session, "reset", AsyncMock())
        monkeypatch.setattr(built.session, "close", AsyncMock())
        await built.start()
        built.session.warm.assert_not_awaited()
        await built.reset()
        await built.close()
        built.session.reset.assert_awaited_once()
        built.session.close.assert_awaited_once()

        warm = build_browser_tools({"enabled": True, "tools": ["interact"], "warm_start": True})
        monkeypatch.setattr(warm.session, "warm", AsyncMock())
        await warm.start()
        warm.session.warm.assert_awaited_once()

        assert build_browser_tools({"enabled": True}).session is None

    asyncio.run(run())


def test_history_compaction_keeps_current_refs_tool_pairs_and_recent_facts():
    snapshot = {
        "url": "https://example.com",
        "title": "Product",
        "text": "A" * 10000 + "Price 24.49 Medium White",
        "elements": [{"ref": "4:e0"}],
    }
    messages = [
        {"role": "assistant", "tool_calls": [{"id": "browser-1", "function": {"name": "tool_browser"}}]},
        {"role": "tool", "tool_call_id": "browser-1", "content": json.dumps(snapshot)},
        {"role": "assistant", "content": "Working", "tool_calls": None},
        {"role": "tool", "tool_call_id": "unrelated", "content": "unrelated tool result"},
    ]
    browser = BrowserSession(context=SimpleNamespace(get_messages=lambda: messages))
    browser._generation = 4
    # An action without a snapshot keeps the observation that carries the current refs.
    browser._compact_history({"matches": []})
    assert json.loads(messages[1]["content"])["elements"] == [{"ref": "4:e0"}]
    browser._generation = 5
    browser._compact_history({"elements": []})
    compact = json.loads(messages[1]["content"])
    assert compact["browser_observation_compacted"] and "24.49 Medium White" in compact["text_excerpt"]
    assert "elements" not in compact and len(messages[1]["content"]) < 2500
    assert messages[1]["tool_call_id"] == "browser-1"
    assert messages[3]["content"] == "unrelated tool result"


def test_history_compaction_drops_excerpts_of_old_observations():
    messages = []
    for index in range(12):
        call = f"call-{index}"
        result = {"url": f"https://example.com/{index}", "text": "page text", "error": "x" if index == 0 else ""}
        messages.append({"role": "assistant", "tool_calls": [{"id": call, "function": {"name": "tool_browser"}}]})
        messages.append({"role": "tool", "tool_call_id": call, "content": json.dumps(result)})
    messages.append({"role": "assistant", "tool_calls": [{"id": "bad", "function": {"name": "tool_browser"}}]})
    messages.append({"role": "tool", "tool_call_id": "bad", "content": "not json"})
    browser = BrowserSession(context=SimpleNamespace(get_messages=lambda: messages))
    browser._compact_history({"elements": []})
    oldest, newest = json.loads(messages[1]["content"]), json.loads(messages[23]["content"])
    assert "text_excerpt" not in oldest and oldest["error"] == "x" and "Older observation" in oldest["notice"]
    assert newest["text_excerpt"] == "page text"
    assert messages[25]["content"] == "not json"
    # A second pass leaves recent summaries as they are.
    before = messages[23]["content"]
    browser._compact_history({"elements": []})
    assert messages[23]["content"] == before


def test_a_headless_session_moves_to_a_visible_chrome_only_when_it_is_new(monkeypatch):
    async def run():
        session, page = _fake_session(BrowserConfig(cdp_url="http://127.0.0.1:9222", settle_ms=0))
        seen = AsyncMock(return_value=None)
        monkeypatch.setattr(session, "_visible_browser", seen)
        assert not await session._stale()
        # The Chrome that already refused an attach is not tried again.
        seen.return_value = session._visible_tried = "ws://chrome tabs=False"
        assert not await session._stale()
        seen.return_value = "ws://chrome tabs=True"
        assert await session._stale()
        # A session that is already in the visible browser stays there.
        session._opened.mode = "cdp"
        assert not await session._stale()
        page.context.browser.is_connected.return_value = False
        assert await session._stale()

    asyncio.run(run())


def test_visible_browser_probe_without_a_listener():
    async def run():
        assert await BrowserSession()._visible_browser() is None
        assert await BrowserSession(BrowserConfig(cdp_url="http://127.0.0.1:9"))._visible_browser() is None

    asyncio.run(run())


def test_fast_click_on_a_fake_element(monkeypatch):
    async def run():
        session, page = _fake_session(BrowserConfig(fast_actions=True, highlight=True, settle_ms=0))
        check = AsyncMock()
        monkeypatch.setattr(browser_session, "check_url", check)
        page.wait_for_url = AsyncMock()
        element = SimpleNamespace(evaluate=AsyncMock(), dispose=AsyncMock())
        monkeypatch.setattr(session, "_element", AsyncMock(return_value=element))

        async def click_result(result):
            # The blocked-selector check is skipped without ``blocked_selectors``, so the
            # element sees the highlight first, which may fail, and then the click.
            element.evaluate.side_effect = [RuntimeError("no highlight"), result]
            await session.perform("click", "css=a")

        await click_result({"link": "https://example.com/new"})
        check.assert_awaited_once_with("https://example.com/new", session.config)
        page.goto.assert_awaited_once_with("https://example.com/new", wait_until="domcontentloaded")
        await click_result({"navigating": True})
        page.wait_for_url.assert_awaited_once()
        await click_result({"navigating": False})
        page.wait_for_url.assert_awaited_once()
        assert element.dispose.await_count == 3

    asyncio.run(run())


def test_the_result_is_delivered_once_with_provider_specific_messages_in_the_context(monkeypatch):
    """A real Pipecat context can hold messages that are not mappings."""
    from pipecat.processors.aggregators.llm_context import LLMContext, LLMSpecificMessage

    old = {"url": "https://example.com", "title": "Old", "text": "old page", "elements": [{"ref": "1:e0"}]}
    context = LLMContext(
        messages=[
            {"role": "user", "content": "open the page"},
            {"role": "assistant", "tool_calls": [{"id": "b1", "function": {"name": "tool_browser"}}]},
            {"role": "tool", "tool_call_id": "b1", "content": json.dumps(old)},
        ]
    )
    specific = LLMSpecificMessage(llm="provider", message={"thought_signature": "opaque"})
    context.add_message(specific)

    async def run():
        browser = BrowserSession(context=context)
        browser._generation = 2
        result = {"title": "New", "elements": [{"ref": "2:e0"}]}
        monkeypatch.setattr(browser, "perform", AsyncMock(return_value=result))
        callback = AsyncMock()
        await browser.tool_browser(SimpleNamespace(result_callback=callback), "snapshot")
        callback.assert_awaited_once_with(result)

    asyncio.run(run())
    messages = context.get_messages()
    # The old observation was shortened, and the provider-specific message was not touched.
    assert json.loads(messages[2]["content"])["browser_observation_compacted"]
    assert messages[3] is specific and specific.message == {"thought_signature": "opaque"}


def test_the_result_is_delivered_once_when_compaction_fails(monkeypatch):
    async def run():
        browser = BrowserSession(context=SimpleNamespace(get_messages=lambda: 1 / 0))
        result = {"title": "Submitted"}
        monkeypatch.setattr(browser, "perform", AsyncMock(return_value=result))
        callback = AsyncMock()
        await browser.tool_browser(SimpleNamespace(result_callback=callback), "click", "1:e0")
        callback.assert_awaited_once_with(result)

    asyncio.run(run())


def test_an_action_is_not_applied_to_a_browser_that_replaced_the_one_it_was_chosen_for(monkeypatch):
    async def run():
        session, old_page = _fake_session()
        _, new_page = _fake_session()
        old_page.is_closed.return_value = True
        manager = SimpleNamespace(
            __aenter__=AsyncMock(return_value=BrowserPage(page=new_page, mode="cdp", allowed_pages={new_page})),
            __aexit__=AsyncMock(),
        )
        monkeypatch.setattr(browser_session, "open_page", MagicMock(return_value=manager))
        element = AsyncMock(side_effect=AssertionError("the element must not be looked up"))
        monkeypatch.setattr(session, "_element", element)

        result = await session.perform("type", "Code", "XYZ")
        assert result["browser_changed"] and result["action_not_performed"] == "type"
        assert result["elements"] == [{"ref": "1:e0", "tag": "a"}] and "not performed" in result["note"]
        element.assert_not_awaited()

        # The same holds for every action that depends on the page, and a plain snapshot is
        # marked without a refusal.
        for action in ("click", "press", "select", "scroll", "find", "read", "back", "close_tab"):
            new_page.is_closed.return_value = True
            assert (await session.perform(action, "x"))["action_not_performed"] == action
            new_page.is_closed.return_value = False
        new_page.is_closed.return_value = True
        marked = await session.perform("snapshot")
        assert marked["browser_changed"] and "action_not_performed" not in marked
        new_page.is_closed.return_value = False

        # Navigation does not depend on the old page, and later actions run as usual.
        monkeypatch.setattr(browser_session, "check_url", AsyncMock())
        new_page.is_closed.return_value = True
        assert "browser_changed" not in await session.perform("navigate", "https://example.com/")
        new_page.is_closed.return_value = False
        assert "browser_changed" not in await session.perform("scroll", "down")

    asyncio.run(run())


def test_switching_tabs_in_a_visible_browser_brings_the_tab_forward():
    async def run():
        session, first = _fake_session()
        _, second = _fake_session()
        for page in (first, second):
            page.context.pages = [first, second]
            page.bring_to_front = AsyncMock()
        second.context = first.context
        session._opened.allowed_pages.add(second)

        await session.perform("switch_tab", "1")
        second.bring_to_front.assert_not_awaited()  # headless: nothing to show
        session._opened.mode = "cdp"
        await session.perform("switch_tab", "0")
        first.bring_to_front.assert_awaited_once()
        await session.perform("switch_tab", "1")
        second.bring_to_front.assert_awaited_once()
        # Closing the active tab shows the one that the session falls back to.
        await session.perform("close_tab", "1")
        assert first.bring_to_front.await_count == 2 and session._page is first

    asyncio.run(run())
