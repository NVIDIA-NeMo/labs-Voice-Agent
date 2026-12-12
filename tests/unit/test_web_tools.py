# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Configuration, network boundaries, the page reader, and web search of the browser tools."""

import asyncio
import base64
import functools
import http.server
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pipecat.adapters.schemas.direct_function import DirectFunctionWrapper

from nemo_voice_agent.utils.tool_calling import web_tools
from nemo_voice_agent.utils.tool_calling.web_tools import (
    BrowserConfig,
    GuardProxy,
    SearchProvider,
    WebPageReader,
    WebSearcher,
    build_browser_tools,
)


PAGES = {
    "/": "<title>Home</title><h1>Fixture home</h1><a href='/next'>Next page</a>",
    "/next": "<title>Next</title><p>Second page</p><script>document.body.append('rendered by script')</script>",
    "/missing": None,
    "/results": (
        "<title>Results</title>"
        "<div class='hit'><a href='https://example.com/kayak'><h3>Sea kayak rental</h3></a>"
        "<p>Rent a sea kayak by the hour.</p></div>"
        "<div class='hit'><a href='https://example.org/sea'><h3>Sea level</h3></a><p>Tides and currents.</p></div>"
        "<div class='hit'><a href='javascript:void(0)'><h3>Sea kayak rental advert</h3></a></div>"
    ),
    "/empty": "<title>Results</title><p>No results.</p>",
    "/unrelated": (
        "<title>Results</title>"
        "<div class='hit'><a href='https://example.com/garden'><h3>Garden furniture</h3></a>"
        "<p>Chairs and tables for the patio.</p></div>"
    ),
    "/related": (
        "<title>Results</title>"
        "<div class='hit'><a href='https://example.org/ai'><h3>What is AI</h3></a><p>An introduction.</p></div>"
    ),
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


def test_config_defaults_and_mapping():
    config = BrowserConfig.from_mapping(None)
    assert not config.enabled and config.tools == ("read",) and config.allowed_origins == ()
    config = BrowserConfig.from_mapping(
        {"enabled": True, "tools": ["read"], "allowed_origins": ["http://LOCALHOST:3000/"], "executable_path": None}
    )
    assert config.enabled and config.allows_origin("http://localhost:3000/app?x=1")
    assert not config.allows_origin("http://localhost:3001/") and config.executable_path == ""


def test_config_rejects_unknown_options_and_tools():
    with pytest.raises(ValueError, match="alowed_origins"):
        BrowserConfig.from_mapping({"alowed_origins": []})
    with pytest.raises(ValueError, match="teleport"):
        BrowserConfig.from_mapping({"tools": ["read", "teleport"]})


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com",
        "https://user:pass@example.com",
        "http://127.0.0.1",
        "http://[::1]",
        "http://169.254.169.254",
        "http://10.1.2.3:8080/admin",
    ],
)
def test_private_local_and_credentialed_urls_are_rejected(url):
    with pytest.raises(ValueError):
        asyncio.run(web_tools.check_url(url, BrowserConfig()))


def test_allowed_origin_is_accepted_without_resolving():
    async def run():
        config = BrowserConfig(allowed_origins=("http://127.0.0.1:8011",))
        await web_tools.check_url("http://127.0.0.1:8011/page", config)
        with pytest.raises(ValueError):
            await web_tools.check_url("http://127.0.0.1:8012/page", config)

    asyncio.run(run())


def test_name_that_resolves_to_a_private_address_is_rejected(monkeypatch):
    async def run():
        async def resolve(*args, **kwargs):
            return [(2, 1, 6, "", ("93.184.216.34", 443)), (2, 1, 6, "", ("10.0.0.1", 443))]

        monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", resolve)
        with pytest.raises(ValueError):
            await web_tools.check_url("https://rebinding.example", BrowserConfig())

    asyncio.run(run())


@pytest.mark.parametrize(
    "allow_writes,method,resource,expected",
    [
        (False, "GET", "Document", "Fetch.continueRequest"),
        (False, "POST", "Document", "Fetch.failRequest"),
        (True, "POST", "Document", "Fetch.continueRequest"),
        (True, "GET", "Image", "Fetch.failRequest"),
    ],
)
def test_page_guard_checks_every_request(monkeypatch, allow_writes, method, resource, expected):
    async def run():
        session = SimpleNamespace(send=AsyncMock())
        handlers = {}
        session.on = lambda event, handler: handlers.update({event: handler})
        page = SimpleNamespace(
            context=SimpleNamespace(new_cdp_session=AsyncMock(return_value=session)),
            set_default_timeout=lambda timeout: None,
        )
        check = AsyncMock()
        monkeypatch.setattr(web_tools, "check_url", check)
        config = BrowserConfig()
        await web_tools.guard_page(page, config, allow_writes)
        event = {
            "requestId": "1",
            "resourceType": resource,
            "request": {"url": "https://example.com/search", "method": method},
        }
        await handlers["Fetch.requestPaused"](event)
        assert session.send.call_args.args[0] == expected
        # A request to a target that fails the address check never continues.
        check.side_effect = ValueError("private target")
        await handlers["Fetch.requestPaused"](event)
        assert session.send.call_args.args[0] == "Fetch.failRequest"

    asyncio.run(run())


def test_read_tool_registers_and_delivers_one_result(monkeypatch):
    async def run():
        reader = WebPageReader()
        DirectFunctionWrapper(reader.tool_read_web_page)
        callback = AsyncMock()

        async def success(url, config):
            return {"url": url, "text": "hello"}

        monkeypatch.setattr(web_tools, "read_web_page", success)
        await reader.tool_read_web_page(SimpleNamespace(result_callback=callback), "https://example.com")
        callback.assert_awaited_once_with({"url": "https://example.com", "text": "hello"})

        async def failure(url, config):
            raise TimeoutError("page took too long")

        callback.reset_mock()
        monkeypatch.setattr(web_tools, "read_web_page", failure)
        await reader.tool_read_web_page(SimpleNamespace(result_callback=callback), "https://example.com")
        callback.assert_awaited_once()
        assert "page took too long" in callback.call_args.args[0]["error"]

    asyncio.run(run())


def test_build_browser_tools_follows_the_config():
    assert build_browser_tools(None).tools == []
    assert build_browser_tools({"enabled": False, "tools": ["read"]}).tools == []
    built = build_browser_tools({"enabled": True})
    assert [tool.__name__ for tool in built.tools] == ["tool_read_web_page"]
    assert build_browser_tools({"enabled": True, "tools": []}).tools == []
    both = build_browser_tools({"enabled": True, "tools": ["read", "search"]})
    assert [tool.__name__ for tool in both.tools] == ["tool_read_web_page", "tool_web_search"]
    every = build_browser_tools({"enabled": True, "tools": ["interact", "search", "read"]})
    assert [tool.__name__ for tool in every.tools] == ["tool_read_web_page", "tool_web_search", "tool_browser"]
    asyncio.run(built.reset())
    asyncio.run(built.close())


def test_missing_playwright_is_reported_with_the_fix(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def without_playwright(name, *args, **kwargs):
        if name.startswith("playwright"):
            raise ImportError("No module named playwright")
        return real_import(name, *args, **kwargs)

    async def run():
        monkeypatch.setattr(builtins, "__import__", without_playwright)
        with pytest.raises(RuntimeError, match="playwright install chromium"):
            async with web_tools.open_page(BrowserConfig()):
                pass

    asyncio.run(run())


@needs_chromium
def test_read_web_page_renders_scripts_and_reports_http_errors(site):
    async def run():
        config = BrowserConfig(enabled=True, allowed_origins=(site,))
        result = await web_tools.read_web_page(f"{site}/next", config)
        assert result["title"] == "Next" and "Second page" in result["text"]
        assert "rendered by script" in result["text"] and result["untrusted_web_content"]
        with pytest.raises(RuntimeError, match="404"):
            await web_tools.read_web_page(f"{site}/missing", config)
        # The same local site is out of reach when its origin is not allowed.
        with pytest.raises(ValueError):
            await web_tools.read_web_page(f"{site}/", BrowserConfig(enabled=True))

    asyncio.run(run())


def test_visible_chrome_that_cannot_be_reached_falls_back_to_headless(monkeypatch):
    """``open_page`` asks for the visible browser first and launches its own when that fails."""
    playwright_api = pytest.importorskip("playwright.async_api")
    calls = []

    class _Stop(Exception):
        pass

    class _Chromium:
        async def connect_over_cdp(self, url, timeout):
            calls.append(("attach", url))
            raise OSError("connection refused")

        async def launch(self, **options):
            calls.append(("launch", options))
            raise _Stop()

    class _Playwright:
        chromium = _Chromium()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    monkeypatch.setattr(playwright_api, "async_playwright", lambda: _Playwright())

    async def run():
        config = BrowserConfig(cdp_url="http://127.0.0.1:9222", executable_path="/opt/chrome")
        with pytest.raises(_Stop):
            async with web_tools.open_page(config, allow_writes=True, visible=True):
                pass
        assert [name for name, _ in calls] == ["attach", "launch"]
        assert calls[0][1] == "http://127.0.0.1:9222"
        launch = calls[1][1]
        assert launch["headless"] and launch["executable_path"] == "/opt/chrome"
        # The headless browser always gets the guarding proxy as its only route.
        assert launch["proxy"]["server"].startswith("http://127.0.0.1:")
        calls.clear()
        # The read tool never asks for the visible browser.
        with pytest.raises(_Stop):
            async with web_tools.open_page(config):
                pass
        assert [name for name, _ in calls] == ["launch"]

    asyncio.run(run())


def test_search_providers_are_validated():
    assert BrowserConfig().search_providers == ("yahoo", "bing")
    assert BrowserConfig.from_mapping({"search_providers": ["bing"]}).search_providers == ("bing",)
    with pytest.raises(ValueError, match="Unknown search providers"):
        BrowserConfig(search_providers=("altavista",))


def test_search_result_links_lose_their_redirect_wrapper():
    target = "https://example.com/product?id=1"
    yahoo = "https://r.search.yahoo.com/test/RU=https%3A%2F%2Fexample.com%2Fproduct%3Fid%3D1/RK=2/RS=abc"
    assert web_tools._source_url(yahoo) == target
    encoded = base64.urlsafe_b64encode(target.encode()).decode().rstrip("=")
    assert web_tools._source_url(f"https://www.bing.com/ck/a?u=a1{encoded}&ntb=1") == target
    # A wrapper that cannot be decoded has no usable address, so the result is dropped.
    assert web_tools._source_url("https://www.bing.com/ck/a?u=a1%%%") == ""
    assert web_tools._source_url(target) == target
    assert web_tools._source_url("javascript:void(0)") == ""
    # An ordinary page keeps its address, even on a look-alike host with a look-alike query.
    for article in (
        f"https://www.climbing.com/skills/article?u=a1{encoded}",
        f"https://notbing.com/ck/a?u=a1{encoded}",
        f"https://www.bing.com/news/story?u=a1{encoded}",
        "https://myyahoo.com/blog/RU=https%3A%2F%2Fexample.org/RK=2/RS=abc",
        "https://news.yahoo.com/story?next=/RU=https%3A%2F%2Fexample.org/RK=2/",
    ):
        assert web_tools._source_url(article) == article


def test_search_discards_results_that_match_a_single_query_word():
    results = [
        {"title": "White running shorts", "url": "https://example.com/a", "snippet": "Medium, in stock"},
        {"title": "White paint", "url": "https://example.com/b", "snippet": "For walls"},
        {"title": "White running shorts", "url": "ftp://example.com/c", "snippet": "Medium"},
    ]
    selected = web_tools._relevant_results("white shorts medium", results)
    assert [row["url"] for row in selected] == ["https://example.com/a"]
    # A one-word query keeps every result that contains the word.
    assert len(web_tools._relevant_results("white", results)) == 2
    # Short terms count: an unrelated result is dropped for "AI" and for "UK news".
    short = [
        {"title": "Garden furniture", "url": "https://example.com/garden", "snippet": "Chairs and tables"},
        {"title": "What is AI", "url": "https://example.com/ai", "snippet": "An introduction"},
        {"title": "UK news today", "url": "https://example.com/uk", "snippet": "Headlines"},
    ]
    assert [row["url"] for row in web_tools._relevant_results("AI", short)] == ["https://example.com/ai"]
    assert [row["url"] for row in web_tools._relevant_results("UK news", short)] == ["https://example.com/uk"]
    # "a" alone is not a term when the query has longer words, and a query without words matches nothing.
    assert web_tools._relevant_results("a garden", short)[0]["url"] == "https://example.com/garden"
    assert [row["url"] for row in web_tools._relevant_results("C", [{**short[0], "title": "C language"}])]
    assert web_tools._relevant_results("?!", short) == []


def test_search_rejects_empty_and_oversized_queries():
    async def run():
        for query in ("  ", "x" * 501):
            with pytest.raises(ValueError, match="between 1 and 500"):
                await web_tools.search_web(query, BrowserConfig())

    asyncio.run(run())


def test_search_tool_registers_and_delivers_one_result(monkeypatch):
    async def run():
        searcher = WebSearcher()
        DirectFunctionWrapper(searcher.tool_web_search)
        callback = AsyncMock()

        async def success(query, config):
            return {"query": query, "results": []}

        monkeypatch.setattr(web_tools, "search_web", success)
        await searcher.tool_web_search(SimpleNamespace(result_callback=callback), "sea kayak")
        callback.assert_awaited_once_with({"query": "sea kayak", "results": []})

        async def failure(query, config):
            raise RuntimeError("No search provider returned relevant results")

        callback.reset_mock()
        monkeypatch.setattr(web_tools, "search_web", failure)
        await searcher.tool_web_search(SimpleNamespace(result_callback=callback), "sea kayak")
        callback.assert_awaited_once()
        assert "No search provider" in callback.call_args.args[0]["error"]

    asyncio.run(run())


@needs_chromium
def test_search_falls_back_to_the_next_provider(site):
    async def run():
        config = BrowserConfig(enabled=True, allowed_origins=(site,))
        broken = SearchProvider("Broken", site + "/missing?q={query}", ".hit", "a")
        empty = SearchProvider("Empty", site + "/empty?q={query}", ".hit", "a")
        working = SearchProvider("Fixture", site + "/results?q={query}", ".hit", "a:has(h3)")
        result = await web_tools.search_web("sea kayak rental", config, [broken, working])
        assert result["provider"] == "Fixture" and result["untrusted_web_content"]
        assert [row["url"] for row in result["results"]] == ["https://example.com/kayak"]
        assert result["results"][0]["title"] == "Sea kayak rental"
        with pytest.raises(RuntimeError, match="No search provider"):
            await web_tools.search_web("sea kayak rental", config, [broken, empty])
        # A first provider with only an unrelated result does not end the search, also for a
        # query of one short word.
        unrelated = SearchProvider("Unrelated", site + "/unrelated?q={query}", ".hit", "a:has(h3)")
        related = SearchProvider("Related", site + "/related?q={query}", ".hit", "a:has(h3)")
        result = await web_tools.search_web("AI", config, [unrelated, related])
        assert result["provider"] == "Related"
        assert [row["url"] for row in result["results"]] == ["https://example.org/ai"]

    asyncio.run(run())


@pytest.mark.parametrize(
    "options,message",
    [
        ({"enabled": "yes"}, "enabled must be true or false"),
        ({"enabled": 1}, "enabled must be true or false"),
        ({"tools": "read"}, "tools must be a list of strings"),
        ({"allowed_origins": [8080]}, "allowed_origins must be a list of strings"),
        ({"executable_path": 7}, "executable_path must be a string"),
    ],
)
def test_option_values_of_the_wrong_type_are_rejected(options, message):
    with pytest.raises(ValueError, match=message):
        BrowserConfig.from_mapping(options)
    with pytest.raises(ValueError, match=message):
        BrowserConfig(**options)


def test_an_interpolated_false_does_not_enable_the_tools(monkeypatch):
    """``${oc.env:FLAG,false}`` resolves to the string "False", which is truthy."""
    from omegaconf import OmegaConf

    monkeypatch.delenv("BROWSER_TEST_FLAG", raising=False)
    block = OmegaConf.create({"enabled": "${oc.env:BROWSER_TEST_FLAG,false}"})
    options = OmegaConf.to_container(block, resolve=True)
    assert options == {"enabled": "false"} or options == {"enabled": "False"}
    assert build_browser_tools(options).tools == []
    assert BrowserConfig.from_mapping({"enabled": " TRUE "}).enabled is True
    monkeypatch.setenv("BROWSER_TEST_FLAG", "true")
    assert len(build_browser_tools(OmegaConf.to_container(block, resolve=True)).tools) == 1


async def _through_proxy(proxy_url, request):
    """Send raw bytes to the proxy and return everything it answers until it closes."""
    reader, writer = await asyncio.open_connection("127.0.0.1", int(proxy_url.rsplit(":", 1)[1]))
    writer.write(request)
    await writer.drain()
    answer = await asyncio.wait_for(reader.read(-1), 10)
    writer.close()
    return answer


def test_proxy_connects_only_to_public_addresses_and_allowed_origins(site, monkeypatch):
    host, port = site.removeprefix("http://").split(":")

    async def run():
        get = f"GET {site}/next?x=1 HTTP/1.1\r\nHost: {host}:{port}\r\nProxy-Connection: keep-alive\r\n\r\n".encode()
        connect = f"CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n\r\n".encode()

        closed = GuardProxy(BrowserConfig())
        address = await closed.start()
        try:
            # The fixture site is on a loopback address and its origin is not allowed.
            assert (await _through_proxy(address, get)).startswith(b"HTTP/1.1 403")
            assert (await _through_proxy(address, connect)).startswith(b"HTTP/1.1 403")
            assert (await _through_proxy(address, b"GET /relative HTTP/1.1\r\n\r\n")).startswith(b"HTTP/1.1 403")
            assert (await _through_proxy(address, b"nonsense\r\n\r\n")).startswith(b"HTTP/1.1 403")

            # A name that resolves to a private address is refused when the proxy connects,
            # whatever an earlier lookup returned. This is the DNS rebinding case.
            async def rebound(self, name, port, **kwargs):
                return [(None, None, None, "", ("10.0.0.7", port))]

            monkeypatch.setattr(asyncio.BaseEventLoop, "getaddrinfo", rebound)
            rebind = b"GET http://rebind.example/ HTTP/1.1\r\nHost: rebind.example\r\n\r\n"
            assert (await _through_proxy(address, rebind)).startswith(b"HTTP/1.1 403")
            assert (await _through_proxy(address, b"CONNECT rebind.example:443 HTTP/1.1\r\n\r\n")).startswith(
                b"HTTP/1.1 403"
            )
            monkeypatch.undo()
        finally:
            await closed.close()

        opened = GuardProxy(BrowserConfig(allowed_origins=(site,)))
        address = await opened.start()
        try:
            answer = await _through_proxy(address, get)
            assert answer.startswith(b"HTTP/1.0 200") or answer.startswith(b"HTTP/1.1 200")
            assert b"Second page" in answer
            # A tunnel to the allowed origin carries bytes in both directions.
            reader, writer = await asyncio.open_connection("127.0.0.1", int(address.rsplit(":", 1)[1]))
            writer.write(connect)
            assert (await reader.readuntil(b"\r\n\r\n")).startswith(b"HTTP/1.1 200")
            writer.write(f"GET / HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n".encode())
            assert b"Fixture home" in await asyncio.wait_for(reader.read(-1), 10)
            writer.close()
        finally:
            await opened.close()
            await opened.close()

    asyncio.run(run())


@needs_chromium
def test_a_page_cannot_reach_a_private_address_that_passed_the_first_check(site, monkeypatch):
    """The browser itself is stopped at connection time, not only by the check before it."""

    async def run():
        # Simulate a host that looked public when it was checked: every check passes.
        async def passes(url, config):
            return None

        monkeypatch.setattr(web_tools, "check_url", passes)
        with pytest.raises(Exception) as refused:
            await web_tools.read_web_page(f"{site}/next", BrowserConfig(enabled=True))
        assert "Second page" not in str(refused.value)
        assert "403" in str(refused.value) or "ERR_" in str(refused.value)

    asyncio.run(run())


def test_a_visible_tab_is_chosen_by_whole_origin_never_by_prefix():
    config = BrowserConfig(allowed_origins=("http://localhost:80", "https://app.example.com"))
    tab = lambda url: SimpleNamespace(url=url)  # noqa: E731
    lookalikes = [
        tab("http://localhost:8080/admin"),
        tab("http://localhost:80.evil.example/"),
        tab("https://app.example.com.evil.example/login"),
        tab("https://app.example.community/"),
        tab("https://mail.example.com/inbox"),
    ]
    # None of these is an allowed origin, although each shares a prefix with one.
    assert web_tools.pick_tab(lookalikes, config) is None
    blank = tab("about:blank")
    assert web_tools.pick_tab([*lookalikes, blank], config) is blank
    allowed = tab("https://app.example.com/orders?id=7")
    assert web_tools.pick_tab([*lookalikes, blank, allowed], config) is allowed
    assert web_tools.pick_tab([tab("http://localhost:80/")], config).url == "http://localhost:80/"
    # Without allowed origins only an empty tab is taken.
    assert web_tools.pick_tab([allowed], BrowserConfig()) is None
    assert web_tools.pick_tab([allowed, blank], BrowserConfig()) is blank
