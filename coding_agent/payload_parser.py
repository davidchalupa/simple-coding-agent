import json
import re


class ToolCallCandidateFinder:
    """Static helpers for locating candidate tool-call JSON blocks in model output."""

    @staticmethod
    def extract_balanced_json_object(text, start_idx=0):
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

    @staticmethod
    def find_fenced_json_candidate(response_content: str):
        """Find the first non-example fenced ```json block containing a tool "name"."""
        candidates = []
        for m in re.finditer(r"```json\s*\n(.*?)\n```", response_content, re.DOTALL):
            candidate = m.group(1).strip()
            if '"name"' not in candidate:
                continue
            # Skip documentation/tutorial examples that precede the match.
            if ExtractionGuardrails.is_example_context(response_content, m.start()):
                continue
            candidates.append((candidate, m.start(), m.end()))

        if not candidates:
            return None, 0

        if len(candidates) > 1:
            print(
                f"⚠️  [Parser] {len(candidates)} JSON tool-call blocks found in one response; "
                f"executing the FIRST only and ignoring the rest. The model should emit ONE "
                f"tool call per turn."
            )

        # Allow trailing explanation after a fenced JSON block; examples were filtered above.
        candidate, _, end = candidates[0]
        return candidate, end


class ExtractionGuardrails:
    """Static guardrails for filtering out example prose and trailing text false positives."""

    @staticmethod
    def is_example_context(text: str, match_start: int) -> bool:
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

    @staticmethod
    def has_trailing_prose(text: str, match_end: int) -> bool:
        """Return True if non-payload, non-code prose follows a bare JSON candidate."""
        suffix = text[match_end:].strip()
        if not suffix:
            return False

        # Strip trailing <payload> tags, fenced blocks, and backticks before checking for prose text.
        suffix = re.sub(r"<payload>.*?(?:</payload>|$)", "", suffix, flags=re.DOTALL)
        suffix = re.sub(r"```.*?```", "", suffix, flags=re.DOTALL)
        suffix = re.sub(r"`+", "", suffix)
        return bool(re.search(r'[a-zA-Z0-9]', suffix))


class EscapeAndPayloadCodec:
    """Static helpers for raw argument extraction, quote/escape repairs, and fallback payloads."""

    @staticmethod
    def clean_over_escaped_quotes(text):
        """Normalize over-escaped double quotes (\\") to plain double quotes in strings."""
        return text.replace('\\"', '"') if isinstance(text, str) else text

    @staticmethod
    def raw_string_arg(text, key):
        """Extract the raw (undecoded) JSON string value for a given key from text."""
        m = re.search(
            rf'"{re.escape(key)}"\s*:\s*"((?:\\.|[^"\\])*)"',
            text,
            re.DOTALL,
        )
        return m.group(1) if m else None

    @staticmethod
    def fix_double_escaped_newlines(raw):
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

    @staticmethod
    def decode_faithful(raw):
        """Plain JSON decoding of a raw string value. Returns None when the value is not valid JSON, or when it
        looks flattened (no real line breaks but several literal backslash-n sequences: the line breaks were
        double-escaped), the two cases the repair heuristics exist for."""
        try:
            decoded = json.loads(f'"{raw}"', strict=False)
        except json.JSONDecodeError:
            return None
        if "\n" not in decoded and decoded.count("\\n") >= 2:
            return None
        return decoded

    @staticmethod
    def decode_inline_content(raw):
        """
        Decode a raw JSON string value for file content while handling model escape quirks.

        Preserves backslash runs before quote delimiters and distinguishes structural
        escaped newlines from literal \\n inside Python string literals.
        """
        if raw is None:
            return ""

        faithful = EscapeAndPayloadCodec.decode_faithful(raw)
        if faithful is not None:
            return faithful

        out = []
        i = 0
        quote_char = None

        while i < len(raw):
            # Collapse invalid JSON-style \' escapes, accounting for
            # the parity of consecutive preceding backslashes.
            if raw.startswith(r"\'", i):
                preceding_backslashes = 0
                j = i - 1

                while j >= 0 and raw[j] == "\\":
                    preceding_backslashes += 1
                    j -= 1

                # An odd-length backslash run before the apostrophe
                # contains an invalid JSON escape at its final backslash.
                if preceding_backslashes % 2 == 0:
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

    @staticmethod
    def decode_string_field(raw):
        """Decode a raw JSON string field that may hold multi-line source code (such as patch args)."""
        if raw is None:
            return None
        return EscapeAndPayloadCodec.decode_inline_content(raw)

    @staticmethod
    def extract_fallback_payload(remainder: str, tool_json_str: str):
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

    @staticmethod
    def unescape_json_fragment(value: str):
        """Unescape a raw JSON string fragment by wrapping it in double quotes and decoding."""
        return json.loads(f'"{value}"')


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
        tool_json_str, search_start = ToolCallCandidateFinder.find_fenced_json_candidate(response_content)

    # Priority 3: bare balanced JSON object with "name", rejecting example context or trailing prose.
    if not tool_json_str:
        m = re.search(r'\{\s*"name"\s*:\s*"[^"]+"', response_content, re.DOTALL)
        if m and not ExtractionGuardrails.is_example_context(response_content, m.start()):
            balanced = ToolCallCandidateFinder.extract_balanced_json_object(response_content, m.start())
            if balanced:
                end = m.start() + len(balanced)
                if not ExtractionGuardrails.has_trailing_prose(response_content, end):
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


class ToolCallDecoders:
    """Static helpers for primary JSON tool decoding and regex-based fallback extraction."""

    @staticmethod
    def repair_decoded_json_args(name: str, args: dict, json_clean: str, raw_content, raw_payload):
        """Repair decoded JSON arguments for file-editing tools and clean over-escaped quotes."""
        # Prefer custom inline decoding of raw "content" before falling back to <payload>.
        if name in ("write_file", "append_file", "replace_lines"):
            if raw_content is not None:
                args["content"] = EscapeAndPayloadCodec.decode_inline_content(raw_content)
            elif not args.get("content") and raw_payload is not None:
                args["content"] = raw_payload

        raw_old = None
        raw_new = None
        if name == "patch_file":
            raw_old = EscapeAndPayloadCodec.raw_string_arg(json_clean, "old_content")
            raw_new = EscapeAndPayloadCodec.raw_string_arg(json_clean, "new_content")
            if raw_old is not None:
                args["old_content"] = EscapeAndPayloadCodec.decode_string_field(raw_old)
            if raw_new is not None:
                args["new_content"] = EscapeAndPayloadCodec.decode_string_field(raw_new)

        # Normalize over-escaped double quotes on patch fields or fallback-only content.
        for key, raw_val in (("old_content", raw_old), ("new_content", raw_new)):
            if key in args and raw_val is None:
                args[key] = EscapeAndPayloadCodec.clean_over_escaped_quotes(args[key])
        if "content" in args and raw_content is None:
            args["content"] = EscapeAndPayloadCodec.clean_over_escaped_quotes(args["content"])

    @staticmethod
    def parse_primary_json_call(json_clean: str, raw_content, raw_payload) -> dict:
        """Parse tool JSON via json.loads and apply content/quote repairs to the result."""
        # Use strict=False so unescaped control characters inside model strings don't fail decode.
        data = json.loads(json_clean, strict=False)

        if "name" not in data or data.get("name") is None:
            raise json.JSONDecodeError(
                "Parsed JSON has no 'name' field.",
                json_clean,
                0,
            )

        if "args" not in data:
            data["args"] = {}

        ToolCallDecoders.repair_decoded_json_args(
            data["name"],
            data["args"],
            json_clean,
            raw_content,
            raw_payload,
        )
        return data

    @staticmethod
    def build_fallback_tool_pattern(allow_patch: bool) -> str:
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

    @staticmethod
    def resolve_fallback_content(cleaned: str, raw_payload):
        """Resolve file content in fallback mode from raw "content", raw_payload, or empty string."""
        raw = EscapeAndPayloadCodec.raw_string_arg(cleaned, "content")
        if raw is not None:
            return EscapeAndPayloadCodec.decode_inline_content(raw)
        if raw_payload is not None:
            return raw_payload
        return ""

    @staticmethod
    def extract_fallback_tool_args(tool_name: str, cleaned: str, raw_payload) -> dict:
        """Extract tool arguments using regex/partial-JSON rules when full JSON decoding fails."""
        args = {}

        if tool_name in ("write_file", "append_file"):
            fp = re.search(r'"filepath"\s*:\s*"(.*?)"', cleaned)
            sl = re.search(r'"start_line"\s*:\s*(\d+)', cleaned)
            if fp:
                args["filepath"] = fp.group(1)
            if sl:
                args["start_line"] = int(sl.group(1))
            args["content"] = ToolCallDecoders.resolve_fallback_content(cleaned, raw_payload)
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
                value = EscapeAndPayloadCodec.raw_string_arg(cleaned, key)
                if value is not None:
                    args[key] = (
                        value.replace('\\"', '"')
                        .replace('\\\\', '\\')
                    )

            args["content"] = ToolCallDecoders.resolve_fallback_content(cleaned, raw_payload)
            return args

        if tool_name == "patch_file":
            fp = re.search(r'"filepath"\s*:\s*"(.*?)"', cleaned)
            old = EscapeAndPayloadCodec.raw_string_arg(cleaned, "old_content")
            new = EscapeAndPayloadCodec.raw_string_arg(cleaned, "new_content")

            if fp:
                args["filepath"] = fp.group(1)
            if old is not None:
                args["old_content"] = EscapeAndPayloadCodec.decode_string_field(old)
            if new is not None:
                args["new_content"] = EscapeAndPayloadCodec.decode_string_field(new)
            return args

        if tool_name == "run_cmd":
            value = EscapeAndPayloadCodec.raw_string_arg(cleaned, "command")
            if value is not None:
                args["command"] = EscapeAndPayloadCodec.unescape_json_fragment(value)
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
            q = EscapeAndPayloadCodec.raw_string_arg(cleaned, "query")
            rg = re.search(r'"is_regex"\s*:\s*(true|false)', cleaned, re.I)
            mm = re.search(r'"max_matches"\s*:\s*(\d+)', cleaned)
            if dp:
                args["dir_path"] = dp.group(1)
            if q is not None:
                args["query"] = EscapeAndPayloadCodec.unescape_json_fragment(q)
            if rg:
                args["is_regex"] = rg.group(1).lower() == "true"
            if mm:
                args["max_matches"] = int(mm.group(1))
            return args

        if tool_name == "extract_code_blocks":
            return json.loads(cleaned).get("args", {})

        if tool_name == "read_symbol":
            fp = re.search(r'"filepath"\s*:\s*"(.*?)"', cleaned)
            sym = EscapeAndPayloadCodec.raw_string_arg(cleaned, "symbol_name")
            if fp:
                args["filepath"] = fp.group(1)
            if sym is not None:
                args["symbol_name"] = EscapeAndPayloadCodec.unescape_json_fragment(sym)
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
    raw_payload = EscapeAndPayloadCodec.extract_fallback_payload(remainder, tool_json_str)

    # Strip <payload> tags from tool_json_str before attempting JSON parsing.
    json_clean = re.sub(
        r"<payload>.*?(?:</payload>|$)",
        "",
        tool_json_str,
        flags=re.DOTALL,
    ).strip()

    # Capture raw "content" before json.loads so escape repairs preserve literal \n in code.
    raw_content = EscapeAndPayloadCodec.raw_string_arg(json_clean, "content")

    # Primary path: parse clean JSON and apply per-tool content/quote repairs.
    try:
        return ToolCallDecoders.parse_primary_json_call(json_clean, raw_content, raw_payload)
    except json.JSONDecodeError:
        pass

    # Fallback path: extract tool name and arguments via patterns when full JSON fails.
    cleaned = json_clean.strip()
    allowed = ToolCallDecoders.build_fallback_tool_pattern(allow_patch)

    m = re.search(fr'"name"\s*:\s*"({allowed})"', cleaned)
    if not m:
        raise json.JSONDecodeError(
            "Could not isolate tool name signature from model string.",
            json_clean,
            0,
        )

    tool_name = m.group(1)
    args = ToolCallDecoders.extract_fallback_tool_args(tool_name, cleaned, raw_payload)
    return {"name": tool_name, "args": args}
