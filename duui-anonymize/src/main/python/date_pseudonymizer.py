from __future__ import annotations

from collections import Counter
from datetime import date, timedelta
from functools import lru_cache
import re
from typing import Any, Literal, NamedTuple

from babel.core import UnknownLocaleError
from babel.dates import get_month_names
from dateparser.date import DateData, DateDataParser

_TOKEN_RE = re.compile(r"\d+|[^\W\d_]+")
_NUMERIC_DATE_RE = re.compile(r"(?<!\d)(\d{1,2})([./-])(\d{1,2})\2(?:\d{4}|\d{2})(?!\d)")
_ORDINAL_SUFFIXES = frozenset({"st", "nd", "rd", "th"})
_MonthWidth = Literal["wide", "abbreviated"]
_MonthContext = Literal["format", "stand-alone"]


class _DayToken(NamedTuple):
    start: int
    end: int
    digits: str
    suffix: str


class _MonthToken(NamedTuple):
    start: int
    end: int
    raw: str
    is_numeric: bool
    width: _MonthWidth | None = None
    context: _MonthContext | None = None


class _YearToken(NamedTuple):
    start: int
    end: int
    digits: str


@lru_cache(maxsize=256)
def _month_names(locale: str, width: _MonthWidth, context: _MonthContext) -> dict[int, str] | None:
    try:
        return {
            k: str(v)
            for k, v in get_month_names(width, context=context, locale=locale).items()
            if isinstance(k, int)
        }
    except (UnknownLocaleError, ValueError):
        return None


def _match_month_word(word: str, month: int, locale: str, period: str) -> tuple[_MonthWidth, _MonthContext] | None:
    needle = word.rstrip(".").casefold()
    contexts: tuple[_MonthContext, ...] = ("stand-alone", "format") if period == "month" else ("format", "stand-alone")
    widths: tuple[_MonthWidth, ...] = ("wide", "abbreviated")
    for width in widths:
        for context in contexts:
            names = _month_names(locale, width, context)
            if names and names.get(month, "").rstrip(".").casefold() == needle:
                return width, context
    return None


def _is_time_digit(text: str, start: int, end: int) -> bool:
    return (
        (start >= 2 and text[start - 1] == ":" and text[start - 2].isdigit())
        or (end + 1 < len(text) and text[end] == ":" and text[end + 1].isdigit())
    )


def _english_ordinal(day: int, original_suffix: str) -> str:
    if 11 <= (day % 100) <= 13:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    return suffix.upper() if original_suffix.isupper() else suffix


def _match_case(original: str, replacement: str) -> str:
    if original.isupper():
        return replacement.upper()
    if original.islower():
        return replacement.lower()
    if original[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def _format_number(value: int, original: str, zero_pad: bool) -> str:
    if zero_pad:
        return f"{value:0{len(original)}d}"
    return str(value)


def _detect_languages(texts: list[str]) -> list[str] | None:
    parsed_texts: list[str] = []
    counts: Counter[str] = Counter()
    unhinted = DateDataParser()
    for text in texts:
        if not any(ch.isalpha() for ch in text):
            continue
        parsed = unhinted.get_date_data(text)
        if parsed.date_obj is not None and parsed.locale:
            parsed_texts.append(text)
            counts[parsed.locale] += 1
    for candidate, _ in counts.most_common():
        parser = DateDataParser(languages=[candidate])
        if all(parser.get_date_data(text).date_obj is not None for text in parsed_texts):
            return [candidate]
    return None


def document_date_hints(texts: list[str]) -> tuple[list[str] | None, str | None]:
    """Infer document-level `(languages, date_order)` hints from date span texts."""
    languages = _detect_languages(texts)

    orders: set[str] = set()
    separators: set[str] = set()
    for text in texts:
        for match in _NUMERIC_DATE_RE.finditer(text):
            first, sep, second = int(match.group(1)), match.group(2), int(match.group(3))
            separators.add(sep)
            if 12 < first <= 31 and 1 <= second <= 12:
                orders.add("DMY")
            elif 12 < second <= 31 and 1 <= first <= 12:
                orders.add("MDY")

    if len(orders) == 1:
        date_order: str | None = next(iter(orders))
    elif not orders and languages is None and separators == {"."}:
        date_order = "DMY"
    else:
        date_order = None

    return languages, date_order


def _parse_date(text: str, languages: list[str] | None, date_order: str | None) -> DateData:
    if not languages and not date_order:
        return DateDataParser().get_date_data(text)
    settings: dict[str, Any] | None = (
        {"DATE_ORDER": date_order, "PREFER_LOCALE_DATE_ORDER": False} if date_order else None
    )
    parsed = DateDataParser(languages=languages or None, settings=settings).get_date_data(text)
    if parsed.date_obj is None:
        return DateDataParser().get_date_data(text)
    return parsed


def shift_date(
    text: str,
    offset_days: int,
    languages: list[str] | None = None,
    date_order: str | None = None,
) -> str | None:
    """Return `text` with its date moved by `offset_days`, in the same format.
    Return `text` unchanged for year-only dates, None if the date cannot be handled."""
    if not text or not text.strip():
        return None

    parsed = _parse_date(text, languages, date_order)
    date_obj = parsed.date_obj
    period = parsed.period
    if date_obj is None or period not in ("day", "month", "year"):
        return None

    tokens = list(_TOKEN_RE.finditer(text))
    if period == "year":
        has_year = any(
            not _is_time_digit(text, tok.start(), tok.end())
            and tok.group().isdigit()
            and len(tok.group()) == 4
            and int(tok.group()) == date_obj.year
            for tok in tokens
        )
        return text if has_year else None

    locale = (parsed.locale or "en").replace("-", "_")
    day_tok: _DayToken | None = None
    month_tok: _MonthToken | None = None
    year_tok: _YearToken | None = None

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        raw = tok.group()
        start, end = tok.start(), tok.end()
        if raw.isdigit():
            if _is_time_digit(text, start, end):
                i += 1
                continue
            suffix = ""
            suffix_end = end
            if (
                i + 1 < len(tokens)
                and tokens[i + 1].start() == end
                and tokens[i + 1].group().casefold() in _ORDINAL_SUFFIXES
            ):
                suffix = tokens[i + 1].group()
                suffix_end = tokens[i + 1].end()
            value = int(raw)
            if suffix:
                if period == "day" and day_tok is None and value == date_obj.day:
                    day_tok = _DayToken(start, suffix_end, raw, suffix)
                i += 2
                continue
            if year_tok is None and len(raw) == 4 and value == date_obj.year:
                year_tok = _YearToken(start, end, raw)
            elif period == "day" and day_tok is None and value == date_obj.day:
                day_tok = _DayToken(start, end, raw, "")
            elif month_tok is None and value == date_obj.month:
                month_tok = _MonthToken(start, end, raw, is_numeric=True)
            elif year_tok is None and len(raw) == 2 and value == date_obj.year % 100:
                year_tok = _YearToken(start, end, raw)
        elif month_tok is None:
            matched = _match_month_word(raw, date_obj.month, locale, period)
            if matched is not None:
                width, context = matched
                month_tok = _MonthToken(start, end, raw, is_numeric=False, width=width, context=context)
        i += 1

    if period == "day":
        if day_tok is None or month_tok is None:
            return None
        if month_tok.is_numeric and date_obj.day == date_obj.month:
            return None
        base_date = date_obj.date()
    else:
        if month_tok is None or year_tok is None:
            return None
        base_date = date(date_obj.year, date_obj.month, 15)

    try:
        shifted = base_date + timedelta(days=offset_days)
    except OverflowError:
        return None

    numeric_pair_padded = (
        day_tok is not None
        and month_tok.is_numeric
        and len(day_tok.digits) == 2
        and len(month_tok.raw) == 2
    )

    replacements: list[tuple[int, int, str]] = []
    if day_tok is not None:
        pad_day = numeric_pair_padded or (len(day_tok.digits) > 1 and day_tok.digits.startswith("0"))
        new_day = _format_number(shifted.day, day_tok.digits, pad_day)
        if day_tok.suffix:
            new_day += _english_ordinal(shifted.day, day_tok.suffix)
        replacements.append((day_tok.start, day_tok.end, new_day))

    if month_tok.is_numeric:
        pad_month = (
            numeric_pair_padded
            or (period == "month" and len(month_tok.raw) == 2)
            or (len(month_tok.raw) > 1 and month_tok.raw.startswith("0"))
        )
        new_month = _format_number(shifted.month, month_tok.raw, pad_month)
    else:
        width, context = month_tok.width, month_tok.context
        if width is None or context is None:
            return None
        names = _month_names(locale, width, context)
        if not names or shifted.month not in names:
            return None
        new_month = _match_case(month_tok.raw, names[shifted.month].rstrip("."))
    replacements.append((month_tok.start, month_tok.end, new_month))

    if year_tok is not None:
        new_year = f"{shifted.year % 100:02d}" if len(year_tok.digits) == 2 else f"{shifted.year:04d}"
        replacements.append((year_tok.start, year_tok.end, new_year))

    replacements.sort(key=lambda item: item[0])
    parts: list[str] = []
    cursor = 0
    for start, end, value in replacements:
        parts.append(text[cursor:start])
        parts.append(value)
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)
