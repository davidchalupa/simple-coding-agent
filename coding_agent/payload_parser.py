import json
import re


def _is_example_context(text: str, match_start: int) -> bool:
    """Return True if text immediately before a match looks like example or tutorial prose."""
    # Look back up to 300 characters so we catch lead-in phrases like "for example" or "here's how".
    prefix = text[max(0, match_start - 300):match_start].lower()
    patterns = [
        r'\bfor example\b', r'\bfor instance\b', r'\ban example\b',
        r'\bhypothetical\b', r'\bfollowing\b.*\b(json|command|tool|call|format)\b',
        r'\byou can use\b', r'\bhere is how\b', r'\bhere\'s how\b',
        r'\blike this\b', r'\bas follows\b'
    ]
    return any(re.search(p, prefix) for p in patterns)


def _has_trailing_prose(text: str, match_end: int) -> bool:
    """Return True if non-payload, non-code prose follows a bare JSON candidate."""
    suffix = text[match_end:].strip()
    if not suffix:
        return False

    # Strip trailing <payload> tags, fenced blocks, and backticks before checking for prose text.
    suffix = re.sub(r"<payload>.*?(?:</payload>|$)", "", suffix, flags=re.DOTALL)
    suffix = re.sub(r"```.*?```", "", suffix, flags=re.DOTALL)
    suffix = re.sub(r"`+", "", suffix)
    return bool(re.search(r'[a-zA-Z0-9]', suffix))


def _clean_over_escaped_quotes(text):
    """Normalize over-escaped double quotes (\\") to plain double quotes in strings."""
    return text.replace('\\"', '"') if isinstance(text, str) else text


def _extract_balanced_json_object(text, start_idx=0):
    """Extract a balanced {...} substring starting at or after start_idx, respecting strings."""
    start = text.find('{', start_idx)
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape = False

    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            # Consume the escaped character so \" or \\ does not prematurely close/open quotes.
            if escape:
                escape = False
            elif ch == '\\':
                escape = True
            elif ch == '"':
                in_string = False
            continue

        # Track brace depth only outside JSON string literals.
        if ch == '"':
            in_string = True
        elif ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                return text[start:i + 1]

    return None


def _raw_string_arg(text, key):
    """Extract the raw (undecoded) JSON string value for a given key from text."""
    m = re.search(
        rf'"{re.escape(key)}"\s*:\s*"((?:\\.|[^"\\])*)"',
        text,
        re.DOTALL,
    )
    return m.group(1) if m else None


def _fix_double_escaped_newlines(raw):
    """
    Detect when a model emitted \\n everywhere a newline was intended rather than \\n.

    Heuristic: three or more \\n sequences indicates over-escaped source code rather than
    legitimate content containing a literal backslash-n.

    IMPORTANT: \\n is valid JSON (it decodes cleanly to the two characters '\\' and 'n'),
    so this must be checked BEFORE trusting a successful json.loads — a plain try/except
    around json.loads will never raise on this input and will silently return the wrong,
    over-escaped result.
    """
    if not isinstance(raw, str):
        return raw
    if raw.count(r'\\n') >= 3:
        return raw.replace(r'\\n', r'\n')
    return raw


def _decode_inline_content(raw):
    """
    Decode a raw JSON string value for file content while handling model escape quirks.

    Repairs:
    1. Removes invalid JSON-style escaping of single quotes: \\'
    2. Distinguishes structural escaped newlines from literal \\n inside Python string literals.
    """
    if raw is None:
        return ""

    out = []
    i = 0
    quote_char = None

    while i < len(raw):
        # JSON-level escaped single quote is not a meaningful JSON escape; keep literal '
        # without changing Python quote state.
        if raw.startswith(r"\'", i):
            out.append("'")
            i += 2
            continue

        # Track double-quote state when not inside a single-quoted Python string.
        if raw.startswith(r'\"', i):
            if quote_char == '"':
                quote_char = None
            elif quote_char is None:
                quote_char = '"'

            out.append(r'\"')
            i += 2
            continue

        # Unescaped single quote in the raw payload acts as a Python quote delimiter.
        if raw[i] == "'":
            if quote_char == "'":
                quote_char = None
            elif quote_char is None:
                quote_char = "'"

            out.append("'")
            i += 1
            continue

        # Doubly escaped newline: outside a Python string it becomes a structural newline,
        # while inside a Python string it stays a literal \n escape in code.
        if raw.startswith(r'\\n', i):
            if quote_char is None:
                out.append(r'\n')
            else:
                out.append(r'\\n')

            i += 3
            continue

        out.append(raw[i])
        i += 1

    # Decode via JSON string unescaping with strict=False to tolerate control chars.
    try:
        return json.loads(f'"{"".join(out)}"', strict=False)
    except json.JSONDecodeError:
        return raw


def _decode_string_field(raw):
    """Decode a raw JSON string field that may hold multi-line source code (such as patch args)."""
    if raw is None:
        return None
    return _decode_inline_content(raw)


def extract_tool_call(response_content: str, allow_patch: bool = True) -> dict | None:
    """Locate a tool-call JSON block in model output and parse it into a structured dict."""
    tool_json_str = None
    search_start = 0

    # Priority 1: explicit <tool_call> wrapper tags.
    m = re.search(r"<tool_call>(.*?)</tool_call>", response_content, re.DOTALL)
    if m:
        tool_json_str = m.group(1).strip()
        search_start = m.end()
    else:
        # Priority 2: fenced ```json blocks containing "name", skipping example prose.
        candidates = []
        for m in re.finditer(r"```json\s*\n(.*?)\n```", response_content, re.DOTALL):
            candidate = m.group(1).strip()
            if '"name"' not in candidate:
                continue
            if _is_example_context(response_content, m.start()):
                continue
            candidates.append((candidate, m.start(), m.end()))

        if candidates:
            if len(candidates) > 1:
                print(
                    f"⚠️  [Parser] {len(candidates)} JSON tool-call blocks found in one response; "
                    f"executing the FIRST only and ignoring the rest. The model should emit ONE "
                    f"tool call per turn."
                )

            # Allow trailing explanation after a fenced JSON block; examples were filtered above.
            candidate, start, end = candidates[0]
            tool_json_str, search_start = candidate, end

    # Priority 3: bare balanced JSON object with "name", rejecting example context or trailing prose.
    if not tool_json_str:
        m = re.search(r'\{\s*"name"\s*:\s*"[^"]+"', response_content, re.DOTALL)
        if m and not _is_example_context(response_content, m.start()):
            balanced = _extract_balanced_json_object(response_content, m.start())
            if balanced:
                end = m.start() + len(balanced)
                if not _has_trailing_prose(response_content, end):
                    tool_json_str = balanced.strip()
                    search_start = end

    if not tool_json_str:
        return None

    return parse_robust_tool_call(
        response_content,
        tool_json_str,
        allow_patch=allow_patch,
        search_start=search_start,
    )


def _extract_fallback_payload(remainder: str, tool_json_str: str):
    """Extract fallback payload content from <payload> tags or a trailing fenced code block."""
    # Check <payload> after the tool JSON first, then inside tool_json_str.
    payload_match = re.search(
        r"<payload>(.*?)(?:</payload>|$)",
        remainder,
        re.DOTALL,
    )
    raw_payload = (
        payload_match.group(1).strip('\r\n')
        if payload_match else None
    )

    if raw_payload is None:
        payload_match = re.search(
            r"<payload>(.*?)(?:</payload>|$)",
            tool_json_str,
            re.DOTALL,
        )
        if payload_match:
            raw_payload = payload_match.group(1).strip('\r\n')

    # Fall back to the first fenced code block in the remainder when no payload is found.
    if not raw_payload:
        m = re.search(r"```[a-zA-Z]*\n(.*?)\n```", remainder, re.DOTALL)
        if m:
            raw_payload = m.group(1)

    return raw_payload


def _repair_decoded_json_args(name: str, args: dict, json_clean: str, raw_content, raw_payload):
    """Repair decoded JSON arguments for file-editing tools and clean over-escaped quotes."""
    # Prefer custom inline decoding of raw "content" before falling back to <payload>.
    if name in ("write_file", "append_file", "replace_lines"):
        if raw_content is not None:
            args["content"] = _decode_inline_content(raw_content)
        elif not args.get("content") and raw_payload is not None:
            args["content"] = raw_payload

    if name == "patch_file":
        raw_old = _raw_string_arg(json_clean, "old_content")
        raw_new = _raw_string_arg(json_clean, "new_content")
        if raw_old is not None:
            args["old_content"] = _decode_string_field(raw_old)
        if raw_new is not None:
            args["new_content"] = _decode_string_field(raw_new)

    # Normalize over-escaped double quotes across code/patch content fields.
    for key in ("content", "old_content", "new_content"):
        if key in args:
            args[key] = _clean_over_escaped_quotes(args[key])


def _build_fallback_tool_pattern(allow_patch: bool) -> str:
    """Return the regex alternation of allowed tool names for fallback extraction."""
    if allow_patch:
        return (
            "write_file|append_file|replace_lines|read_file|run_cmd|patch_file|"
            "extract_code_blocks|list_tree|search_codebase|read_symbol"
        )
    return (
        "write_file|append_file|read_file|run_cmd|extract_code_blocks|"
        "list_tree|search_codebase|read_symbol"
    )


def _extract_fallback_tool_args(tool_name: str, cleaned: str, raw_payload) -> dict:
    """Extract tool arguments using regex/partial-JSON rules when full JSON decoding fails."""
    args = {}

    if tool_name in ("write_file", "append_file"):
        fp = re.search(r'"filepath"\s*:\s*"(.*?)"', cleaned)
        if fp:
            args["filepath"] = fp.group(1)

        raw = _raw_string_arg(cleaned, "content")
        if raw is not None:
            args["content"] = _decode_inline_content(raw)
        elif raw_payload is not None:
            args["content"] = raw_payload
        else:
            args["content"] = ""
        return args

    if tool_name == "replace_lines":
        fp = re.search(r'"filepath"\s*:\s*"(.*?)"', cleaned)
        sl = re.search(r'"start_line"\s*:\s*(\d+)', cleaned)
        el = re.search(r'"end_line"\s*:\s*(\d+)', cleaned)

        if fp:
            args["filepath"] = fp.group(1)
        if sl:
            args["start_line"] = int(sl.group(1))
        if el:
            args["end_line"] = int(el.group(1))

        # Unescape \" before \\ so escaped backslashes remain single backslashes.
        for key in ("expected_start_snippet", "expected_end_snippet"):
            value = _raw_string_arg(cleaned, key)
            if value is not None:
                args[key] = (
                    value.replace('\\"', '"')
                    .replace('\\\\', '\\')
                )

        raw = _raw_string_arg(cleaned, "content")
        if raw is not None:
            args["content"] = _decode_inline_content(raw)
        elif raw_payload is not None:
            args["content"] = raw_payload
        else:
            args["content"] = ""
        return args

    if tool_name == "patch_file":
        fp = re.search(r'"filepath"\s*:\s*"(.*?)"', cleaned)
        old = _raw_string_arg(cleaned, "old_content")
        new = _raw_string_arg(cleaned, "new_content")

        if fp:
            args["filepath"] = fp.group(1)
        if old is not None:
            args["old_content"] = _decode_string_field(old)
        if new is not None:
            args["new_content"] = _decode_string_field(new)
        return args

    if tool_name == "run_cmd":
        value = _raw_string_arg(cleaned, "command")
        if value is not None:
            args["command"] = json.loads(f'"{value}"')
        return args

    if tool_name == "read_file":
        fp = re.search(r'"filepath"\s*:\s*"(.*?)"', cleaned)
        sl = re.search(r'"start_line"\s*:\s*(\d+)', cleaned)
        ml = re.search(r'"max_lines"\s*:\s*(\d+)', cleaned)
        if fp:
            args["filepath"] = fp.group(1)
        if sl:
            args["start_line"] = int(sl.group(1))
        if ml:
            args["max_lines"] = int(ml.group(1))
        return args

    if tool_name == "list_tree":
        dp = re.search(r'"dir_path"\s*:\s*"(.*?)"', cleaned)
        md = re.search(r'"max_depth"\s*:\s*(\d+)', cleaned)
        if dp:
            args["dir_path"] = dp.group(1)
        if md:
            args["max_depth"] = int(md.group(1))
        return args

    if tool_name == "search_codebase":
        dp = re.search(r'"dir_path"\s*:\s*"(.*?)"', cleaned)
        q = _raw_string_arg(cleaned, "query")
        rg = re.search(r'"is_regex"\s*:\s*(true|false)', cleaned, re.I)
        mm = re.search(r'"max_matches"\s*:\s*(\d+)', cleaned)
        if dp:
            args["dir_path"] = dp.group(1)
        if q is not None:
            args["query"] = json.loads(f'"{q}"')
        if rg:
            args["is_regex"] = rg.group(1).lower() == "true"
        if mm:
            args["max_matches"] = int(mm.group(1))
        return args

    if tool_name == "extract_code_blocks":
        return json.loads(cleaned).get("args", {})

    if tool_name == "read_symbol":
        fp = re.search(r'"filepath"\s*:\s*"(.*?)"', cleaned)
        sym = _raw_string_arg(cleaned, "symbol_name")
        if fp:
            args["filepath"] = fp.group(1)
        if sym is not None:
            args["symbol_name"] = json.loads(f'"{sym}"')
        return args

    return args


def parse_robust_tool_call(
    response_content,
    tool_json_str,
    allow_patch=True,
    search_start=0,
):
    """Parse a candidate tool JSON string (and optional <payload> block) into {'name', 'args'}."""
    remainder = response_content[search_start:]
    raw_payload = _extract_fallback_payload(remainder, tool_json_str)

    # Strip <payload> tags from tool_json_str before attempting JSON parsing.
    json_clean = re.sub(
        r"<payload>.*?(?:</payload>|$)",
        "",
        tool_json_str,
        flags=re.DOTALL,
    ).strip()

    # Capture raw "content" before json.loads so escape repairs preserve literal \n in code.
    raw_content = _raw_string_arg(json_clean, "content")

    # Primary path: parse clean JSON and apply per-tool content/quote repairs.
    try:
        data = json.loads(json_clean, strict=False)

        if "name" not in data or data.get("name") is None:
            raise json.JSONDecodeError(
                "Parsed JSON has no 'name' field.",
                json_clean,
                0,
            )

        if "args" not in data:
            data["args"] = {}

        _repair_decoded_json_args(
            data["name"],
            data["args"],
            json_clean,
            raw_content,
            raw_payload,
        )
        return data

    except json.JSONDecodeError:
        pass

    # Fallback path: extract tool name and arguments via patterns when full JSON fails.
    cleaned = json_clean.strip()
    allowed = _build_fallback_tool_pattern(allow_patch)

    m = re.search(fr'"name"\s*:\s*"({allowed})"', cleaned)
    if not m:
        raise json.JSONDecodeError(
            "Could not isolate tool name signature from model string.",
            json_clean,
            0,
        )

    tool_name = m.group(1)
    args = _extract_fallback_tool_args(tool_name, cleaned, raw_payload)
    return {"name": tool_name, "args": args}
