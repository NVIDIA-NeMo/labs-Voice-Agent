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

import re
from typing import AsyncIterator, Optional

from loguru import logger
from pipecat.utils.string import match_endofsentence
from pipecat.utils.text.base_text_aggregator import Aggregation, AggregationType
from pipecat.utils.text.simple_text_aggregator import SimpleTextAggregator


def has_partial_decimal(text: str) -> bool:
    """Check if the text ends with a partial decimal.

    Returns True if the text ends with a number that looks like it could
    be a partial decimal (e.g., "3.", "3.14", "($3.14)"), but NOT if it's
    clearly a complete sentence (e.g., "It costs $3.14.") or a bullet point
    (e.g., "1. Alpha; 2.").
    """

    # Check for bullet point pattern: ends with 1-3 digits followed by period
    # Examples: "1.", "12.", "123.", or "text; 2."
    # Bullet points are typically small numbers (1-999) at the end
    bullet_match = re.search(r"(?:^|[\s;,]|[^\d])(\d{1,3})\.$", text)
    if bullet_match:
        # It's likely a bullet point, not a partial decimal
        return False

    # Pattern to find decimal numbers near the end, allowing for trailing
    # non-word characters like ), ], ", ', etc.
    # Match: digit(s) + period + optional digit(s) + optional trailing non-word chars
    match = re.search(r"\d+\.(?:\d+)?([^\w\s]*)$", text)

    if not match:
        return False

    trailing = match.group(1)  # e.g., ")" or "" or "."

    # If trailing contains a period, it's sentence-ending punctuation
    # e.g., "3.14." means complete sentence
    if "." in trailing:
        return False

    # Otherwise, it's a partial decimal (either incomplete like "3."
    # or complete number but sentence not finished like "($3.14)")
    return True


def find_last_period_index(text: str) -> int:
    """
    Find the last occurrence of a period in the text,
    but return -1 if the text doesn't seem to be a complete sentence.
    """
    num_periods = text.count(".")
    if num_periods == 0:
        return -1

    if num_periods == 1:
        if has_partial_decimal(text):
            # if the only period in the text is part of a number, return -1
            return -1
        # Check if the only period is a bullet point (e.g., "1. Alpha" or incomplete "1.")
        if re.search(r"(?:^|[\s;,]|[^\d])(\d{1,3})\.(?:\s+\w|\s*$)", text):
            # The period is after a bullet point number, either:
            # - followed by content (e.g., "1. Alpha")
            # - or at the end with optional whitespace (e.g., "1." or "1. ")
            return -1

        # Check if any of the abbreviations "e.", "i." "g.", "etc." are present in the text
        if re.search(r"\b(e\.|i\.|g\.)\b", text):
            # The period is after a character/word that is likely to be a abbreviation, return -1
            return -1

    # otherwise, check the last occurrence of a period
    idx = text.rfind(".")
    if idx <= 0:
        return idx
    if text[idx - 1].isdigit():
        # A digit before the period is still ambiguous. "3." can grow into
        # "3.5", and "3.14." can grow into "3.14.2" before the next chunk
        # arrives. A finished decimal ends the sentence only when whitespace
        # follows the period, as in "$3.14. Thank you".
        if not (re.search(r"\d+\.\d+\.$", text[: idx + 1]) and text[idx + 1 : idx + 2].isspace()):
            return -1
    elif text[idx - 1].isupper():
        # if the period is after a capital letter (e.g., "Washington, D.C."), it's likely a abbreviation, return -1
        return -1
    elif idx > 1 and text[idx - 2 : idx + 1].lower() in ["a.m.", "p.m."]:
        # if the period is after a.m. or p.m., it's likely a time, return -1
        return -1
    elif idx > 2 and text[idx - 3 : idx + 1] in ["e.g.", "i.e.", "etc."]:
        # The period is after a character/word that is likely to be a abbreviation, return -1
        return -1
    elif idx >= 2 and text[idx - 2 : idx + 1].lower() in [
        "st.",
        "mr.",
        "mrs.",
        "ms.",
        "dr.",
    ]:
        # if the period is after a character/word that is likely to be a abbreviation, return -1
        return -1

    # the text seems to have a complete sentence, return the index of the last period
    return idx


def find_last_comma_index(text: str, min_residual_length: int = 5) -> int:
    """
    Find the last occurrence of a valid comma in the text,
    ignoring the commas in the numbers (e.g., "1,234,567").
    If the leftover text after the comma is too short, it may be an abbreviation, return -1.

    Args:
        text: The text to find the last occurrence of a valid comma.
        min_residual_length: The minimum length of the leftover text after the rightmost comma
                             to be considered as a valid sentence (e.g., "Santa Clara, CA, US.").
    Returns:
        The index of the last occurrence of a valid comma, or -1 if no valid comma is found.
    """
    # find the last occurrence of a comma in the text
    idx = text.rfind(",")
    if idx == -1:
        return -1
    # check if the comma is in a number
    if re.search(r"\d+,\d+", text[: idx + 1]):
        # the comma is in a number, return -1
        return -1

    # check if the leftover text after the comma is too short
    if len(text[idx + 1 :]) <= min_residual_length:
        # the leftover text is too short, it may be an abbreviation, return -1
        return -1

    # the comma is not in a number, return the index of the comma
    return idx


class SimpleSegmentedTextAggregator(SimpleTextAggregator):
    """A simple text aggregator that segments the text into sentences based on punctuation marks."""

    def __init__(
        self,
        punctuation_marks: str | list[str] = ".,!?;:\n",
        ignore_marks: str | list[str] = "*",
        min_sentence_length: int = 0,
        use_legacy_eos_detection: bool = False,
        first_segment_words: Optional[int] = None,
        **kwargs,
    ):
        """
        Args:
            punctuation_marks: The punctuation marks to use for sentence detection.
            ignore_marks: The strings to ignore in the text (e.g., "*").
            min_sentence_length: The minimum length of a sentence to be considered.
            use_legacy_eos_detection: Whether to use the legacy EOS detection from pipecat.
            first_segment_words: Optional complete-word limit for the opening segment.
            **kwargs: Additional arguments to pass to the SimpleTextAggregator constructor.
        """
        super().__init__(**kwargs)
        if first_segment_words is not None and (type(first_segment_words) is not int or first_segment_words < 1):
            raise ValueError("first_segment_words must be a positive integer or null")
        self._first_segment_words = first_segment_words
        self._opening_segment = True
        self._use_legacy_eos_detection = use_legacy_eos_detection
        self._min_sentence_length = min_sentence_length
        self._ignore_marks = set(["*"] if ignore_marks is None else set(ignore_marks))
        if not punctuation_marks:
            self._punctuation_marks = list()
        else:
            punctuation_marks = (
                [c for c in punctuation_marks] if isinstance(punctuation_marks, str) else punctuation_marks
            )
            punctuation_marks = list(set(punctuation_marks))
            if "." in punctuation_marks:
                punctuation_marks.remove(".")
                # Match explicitly configured periods after other punctuation.
                punctuation_marks += ["."]
            if "," in punctuation_marks:
                punctuation_marks.remove(",")
                # Match explicitly configured commas last.
                punctuation_marks += [","]
            self._punctuation_marks = punctuation_marks
        logger.debug(
            f"text aggregator initialized with punctuation marks: {self._punctuation_marks} "
            f"and ignore strings: {self._ignore_marks}"
        )

    def _find_segment_end(self, text: str) -> Optional[int]:
        """find the end of text segment.

        Args:
            text: The text to find the end of the segment.

        Returns:
            The index of the end of the segment, or None if the text is too short.
        """
        # drop leading whitespace but keep trailing whitespace to
        # allow "\n" to trigger the end of the sentence
        text_len = len(text)
        text = text.lstrip()
        offset = text_len - len(text)
        if len(text) < self._min_sentence_length:
            return None

        for punc in self._punctuation_marks:
            if punc == ".":
                idx = find_last_period_index(text)
            elif punc == ",":
                idx = find_last_comma_index(text)
            else:
                idx = text.find(punc)
            if idx != -1:
                # add the offset to the index to account for the leading whitespace
                return idx + 1 + offset
        return None

    async def flush(self):
        self._opening_segment = True
        return await super().flush()

    async def reset(self):
        self._opening_segment = True
        await super().reset()

    async def handle_interruption(self):
        self._opening_segment = True
        await super().handle_interruption()

    async def aggregate(self, text: str) -> AsyncIterator[Aggregation]:
        """Aggregate the input text and return the first complete sentence in the text.

        Args:
            text: The text to aggregate.

        Returns:
            The first complete sentence in the text, or None if none is found.
        """
        result: Optional[str] = None
        self._text += str(text)

        eos_end_index = self._find_segment_end(self._text)

        if not eos_end_index and not has_partial_decimal(self._text) and self._use_legacy_eos_detection:
            # if the text doesn't have partial decimal, and no punctuation marks,
            # we use match_endofsentence to find the end of the sentence
            eos_end_index = match_endofsentence(self._text)

        if self._opening_segment and self._first_segment_words is not None:
            # Wait for whitespace so a token fragment cannot split a spoken word.
            for count, match in enumerate(re.finditer(r"\S+", self._text), start=1):
                if (
                    count >= self._first_segment_words
                    and match.end() < len(self._text)
                    and len(self._text[: match.end()].strip()) >= self._min_sentence_length
                ):
                    if not eos_end_index or len(self._text[:eos_end_index].strip()) < self._min_sentence_length:
                        eos_end_index = match.end()
                    else:
                        eos_end_index = min(eos_end_index, match.end())
                    break

        if eos_end_index:
            result = self._text[:eos_end_index]
            if len(result.strip()) < self._min_sentence_length:
                logger.debug(
                    f"Text is too short, skipping: `{result}`, full text: `{self._text}`, input text: `{text}`"
                )
                result = None
            else:
                logger.debug(f"Text Aggregator Result: `{result}`, full text: `{self._text}`, input text: `{text}`")
                self._text = self._text[eos_end_index:]

        if result:
            for ignore_mark in self._ignore_marks:
                if ignore_mark in result:
                    logger.debug(f"Ignoring string: `{ignore_mark}` in result: `{result}`")
                    result = result.replace(ignore_mark, "")
            if result.strip():
                self._opening_segment = False
            yield Aggregation(text=result, type=AggregationType.SENTENCE)
