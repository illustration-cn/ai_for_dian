"""Extract and conservatively repair JSON from LLM outputs."""

from __future__ import annotations

import re


def extract_json_substring(text: str) -> str:
    """Return the first JSON object or array substring from ``text``.

    Strips common markdown fences (``json ... ```) then scans for balanced
    ``{...}`` or ``[...]`` using brace depth (strings are not parsed; rare
    false positives if braces appear unescaped in string literals).
    """
    t = text.strip()
    for marker in ("```json", "```JSON", "```"):
        if marker in t:
            start = t.index(marker) + len(marker)
            rest = t[start:]
            fence_end = rest.find("```")
            t = rest[:fence_end].strip() if fence_end != -1 else rest.strip()
            break

    for open_char, close_char in ("{", "}"), ("[", "]"):
        first = t.find(open_char)
        if first == -1:
            continue
        depth = 0
        in_string = False
        escaped = False
        for i in range(first, len(t)):
            ch = t[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
                continue
            if ch == open_char:
                depth += 1
            elif ch == close_char:
                depth -= 1
            if depth == 0:
                return t[first : i + 1]

    return t


_BARE_KEY = re.compile(r'(?P<prefix>[{,]\s*)(?P<key>[A-Za-z_][\w.-]*)\s*:')
_TRAILING_COMMA = re.compile(r",\s*(?=[}\]])")
_MISSING_KEY_COMMA = re.compile(
    r'(?P<value>[}\]"0-9]|\btrue|\bfalse|\bnull)\s*(?P<key>"(?:[^"\\]|\\.)+"\s*:)',
    flags=re.IGNORECASE,
)
_MISSING_BARE_KEY_COMMA = re.compile(
    r'(?P<value>[}\]"0-9]|\btrue|\bfalse|\bnull)\s+'
    r'(?P<key>[A-Za-z_][\w.-]*)\s*:',
    flags=re.IGNORECASE,
)
_MISSING_OBJECT_COMMA = re.compile(r"}\s*(?={)")


def _inside_string_mask(value: str) -> list[bool]:
    mask = [False] * len(value)
    in_string = False
    escaped = False
    for index, char in enumerate(value):
        mask[index] = in_string
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
    return mask


def _sub_outside_strings(
    pattern: re.Pattern[str],
    replacement: str | object,
    value: str,
    *,
    anchor_group: str | None = None,
) -> str:
    """Apply a regex substitution only when its structural anchor is outside a string."""

    mask = _inside_string_mask(value)

    def replace(match: re.Match[str]) -> str:
        anchor = match.start(anchor_group) if anchor_group else match.start()
        if anchor < len(mask) and mask[anchor]:
            return match.group(0)
        if callable(replacement):
            return replacement(match)  # type: ignore[operator]
        return str(replacement)

    return pattern.sub(replace, value)


def repair_json_substring(text: str) -> str:
    """Repair common LLM JSON punctuation errors without changing field values.

    The repair is intentionally narrow: it quotes bare object keys, inserts
    structurally obvious missing commas, removes trailing commas, discards
    unmatched closing delimiters, and closes a truncated string/container.
    Schema and semantic validation remain responsible for rejecting a repair
    that does not represent the requested response.
    """

    value = extract_json_substring(text).strip().lstrip("\ufeff")
    value = _sub_outside_strings(
        _MISSING_BARE_KEY_COMMA,
        lambda match: f'{match.group("value")},"{match.group("key")}":',
        value,
        anchor_group="key",
    )
    value = _sub_outside_strings(
        _BARE_KEY,
        lambda match: f'{match.group("prefix")}"{match.group("key")}":',
        value,
        anchor_group="key",
    )
    value = _sub_outside_strings(
        _MISSING_KEY_COMMA,
        lambda match: f'{match.group("value")},{match.group("key")}',
        value,
        anchor_group="key",
    )
    value = _sub_outside_strings(_MISSING_OBJECT_COMMA, "},{", value)
    value = _sub_outside_strings(_TRAILING_COMMA, "", value)

    repaired: list[str] = []
    stack: list[str] = []
    in_string = False
    escaped = False
    matching = {"}": "{", "]": "["}
    closing = {"{": "}", "[": "]"}
    for ch in value:
        if in_string:
            if escaped:
                repaired.append(ch)
                escaped = False
            elif ch == "\\":
                repaired.append(ch)
                escaped = True
            elif ch == '"':
                repaired.append(ch)
                in_string = False
            elif ord(ch) < 0x20:
                repaired.append("\\n" if ch in "\r\n" else " ")
            else:
                repaired.append(ch)
            continue
        if ch == '"':
            repaired.append(ch)
            in_string = True
        elif ch in closing:
            repaired.append(ch)
            stack.append(ch)
        elif ch in matching:
            if stack and stack[-1] == matching[ch]:
                repaired.append(ch)
                stack.pop()
            # Ignore an unmatched closer; it cannot belong to the root JSON.
        else:
            repaired.append(ch)
    if escaped:
        repaired.append("\\")
    if in_string:
        repaired.append('"')
    while stack:
        repaired.append(closing[stack.pop()])
    return _sub_outside_strings(_TRAILING_COMMA, "", "".join(repaired))
