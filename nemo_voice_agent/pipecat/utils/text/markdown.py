# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render Markdown as text for local speech synthesis."""

from markdown_it import MarkdownIt
from markdown_it.token import Token


_MARKDOWN = MarkdownIt("commonmark", {"html": False}).enable(["strikethrough", "table"])


def _inline_text(tokens: list[Token]) -> str:
    parts = []
    for token in tokens:
        if token.type in ("text", "code_inline"):
            parts.append(token.content)
        elif token.type in ("softbreak", "hardbreak"):
            parts.append("\n")
        elif token.type == "image":
            parts.append(_inline_text(token.children or []))
    return "".join(parts)


def strip_markdown_for_tts(text: str) -> str:
    """Keep speakable content from one synthesis segment, including list numbers and code."""
    parts = []
    for token in _MARKDOWN.parse(text):
        if token.type == "inline":
            parts.extend((_inline_text(token.children or []), "\n"))
        elif token.type in ("fence", "code_block"):
            parts.extend((token.content, "\n"))
        elif token.type == "list_item_open" and token.info:
            # Keep the written number, including a standalone year such as "1776.".
            parts.append(token.info + token.markup + " ")
    return "".join(parts).rstrip()
