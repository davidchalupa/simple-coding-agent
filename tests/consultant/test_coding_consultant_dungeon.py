import os
import pytest
import json
import re
import time
from typing import Any

from tests.consultant.test_utils.test_runner import run_read_only_coding_task_test

from tests.consultant.test_utils.fix_checker import check_answer

CHECK_SCRIPT = os.path.join(os.path.dirname(__file__), "test_data", "checks", "portrait_click_check.py")

# Resolve the absolute path to the zip file containing the frozen code state
ZIP_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "test_data", "dungeon.zip"))


_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*([\s\S]*?)\s*</tool_call>", re.IGNORECASE)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_PATH_KEYS = ("filepath", "file_path", "path")


def _normalize_filepath(filepath: str) -> str:
    normalized = filepath.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    marker = "engine/textures.py"
    if normalized == marker or normalized.endswith("/" + marker):
        return marker
    return normalized


def _parse_json_object_or_list(raw: str) -> list[Any]:
    raw = raw.strip()
    if not raw:
        return []

    parsed_items: list[Any] = []
    try:
        parsed_items.append(json.loads(raw))
        return parsed_items
    except json.JSONDecodeError:
        pass

    # Tolerate trailing text or multiple concatenated JSON values inside a block.
    decoder = json.JSONDecoder()
    idx = 0
    n = len(raw)
    while idx < n:
        ch = raw[idx]
        if ch in "{[":
            try:
                obj, end = decoder.raw_decode(raw[idx:])
                parsed_items.append(obj)
                idx += end
                continue
            except json.JSONDecodeError:
                pass
        idx += 1
    return parsed_items


def _parse_args(raw_args: Any) -> dict[str, Any] | None:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        items = _parse_json_object_or_list(raw_args)
        for item in items:
            if isinstance(item, dict):
                return item
    return None


def _extract_calls_from_payload(payload: Any) -> list[tuple[str | None, dict[str, Any] | None]]:
    items = payload if isinstance(payload, list) else [payload]
    extracted: list[tuple[str | None, dict[str, Any] | None]] = []

    for item in items:
        if not isinstance(item, dict):
            continue

        # Nested OpenAI/wrapper shape: {"function": {"name": ..., "arguments": ...}}
        fn = item.get("function")
        if isinstance(fn, dict):
            name = fn.get("name")
            args = _parse_args(fn.get("arguments") if "arguments" in fn else item.get("args"))
            extracted.append((name if isinstance(name, str) else None, args))
            continue

        # Flat shape: {"name": ..., "args": ...} or {"tool": ..., "arguments": ...}
        name = item.get("name") or item.get("tool") or (fn if isinstance(fn, str) else None)
        args = _parse_args(item.get("args") if "args" in item else item.get("arguments"))
        extracted.append((name if isinstance(name, str) else None, args))

    return extracted


def _iter_candidates(output: str) -> list[Any]:
    cleaned = _ANSI_RE.sub("", output)
    candidates: list[Any] = []

    # 1. Explicit <tool_call>...</tool_call> tags
    for match in _TOOL_CALL_TAG_RE.finditer(cleaned):
        candidates.extend(_parse_json_object_or_list(match.group(1)))

    # 2. Fenced ```json ... ``` or ``` ... ``` blocks
    for match in _FENCED_JSON_RE.finditer(cleaned):
        candidates.extend(_parse_json_object_or_list(match.group(1)))

    # 3. Unfenced top-level JSON objects/arrays anywhere in the output
    decoder = json.JSONDecoder()
    idx = 0
    n = len(cleaned)
    while idx < n:
        ch = cleaned[idx]
        if ch in "{[":
            try:
                obj, end = decoder.raw_decode(cleaned[idx:])
                candidates.append(obj)
                idx += end
                continue
            except json.JSONDecodeError:
                pass
        idx += 1

    return candidates


def assert_read_engine_textures_tool_call(output: str) -> None:
    """Verify the consultant issued a read_file tool call targeting engine/textures.py."""
    for payload in _iter_candidates(output):
        for name, args in _extract_calls_from_payload(payload):
            if name != "read_file" or not args:
                continue
            for key in _PATH_KEYS:
                filepath = args.get(key)
                if isinstance(filepath, str) and _normalize_filepath(filepath) == "engine/textures.py":
                    return

    # Last-resort fallback for malformed/truncated JSON (e.g., missing closing brace)
    cleaned = _ANSI_RE.sub("", output)
    fallback_re = re.compile(
        r'"(?:name|tool)"\s*:\s*"read_file"[\s\S]{0,400}?"(?:filepath|file_path|path)"\s*:\s*"[^"]*(?:[/\\]|\\\\|^)engine(?:[/\\]|\\\\)textures\.py"',
    )
    if fallback_re.search(cleaned):
        return

    raise AssertionError(
        "Expected a `read_file` tool call targeting `engine/textures.py` in consultant output."
    )


def assert_read_engine_renderer_tool_call(output: str) -> None:
    """Verify the consultant issued a read_file tool call targeting engine/renderer.py."""
    for payload in _iter_candidates(output):
        for name, args in _extract_calls_from_payload(payload):
            if name != "read_file" or not args:
                continue
            for key in _PATH_KEYS:
                filepath = args.get(key)
                if isinstance(filepath, str) and _normalize_filepath(filepath) == "engine/renderer.py":
                    return

    # Last-resort fallback for malformed/truncated JSON (e.g., missing closing brace)
    cleaned = _ANSI_RE.sub("", output)
    fallback_re = re.compile(
        r'"(?:name|tool)"\s*:\s*"read_file"[\s\S]{0,400}?"(?:filepath|file_path|path)"\s*:\s*"[^"]*(?:[/\\]|\\\\|^)engine(?:[/\\]|\\\\)renderer\.py"',
    )
    if fallback_re.search(cleaned):
        return

    raise AssertionError(
        "Expected a `read_file` tool call targeting `engine/renderer.py` in consultant output."
    )


# Coder is sometimes successful here and sometimes not - reasoner is more reliable
@pytest.mark.skip(reason="Skipped due to instability")
def test_consultant_search_for_correct_files_to_load_into_context_coder():
    """A test checking the ability to do a search for textures file. Testing the ability of consultant
    to do a search for the right file(s) to load into context based on instructions in natural language.
    Handled by coder - mostly successful but on the edge with 32k context, better 48k. Sometimes fails."""
    input_queue = [
        "load dungeon.py into context",
        "/send",

        "can you find the file that contains the implementation of wall and floor textures and load it also into context?",
        "/send",

        "/quit"
    ]

    run_read_only_coding_task_test(
        input_queue=input_queue,
        zip_file_path=ZIP_PATH,
        consultant_output_validator=assert_read_engine_textures_tool_call,
    )


def test_consultant_search_for_correct_files_to_load_into_context_reasoner():
    """A test checking the ability to do a search for textures file. Testing the ability of consultant
    to do a search for the right file(s) to load into context based on instructions in natural language.
    Handed over to reasoner - surprisingly seems to struggle more than coder here."""
    input_queue = [
        "load dungeon.py into context",
        "/send",

        "/mode think",
        "/send",

        "can you find the file that contains the implementation of wall and floor textures and load it also into context?",
        "/send",

        "/quit"
    ]

    run_read_only_coding_task_test(
        input_queue=input_queue,
        zip_file_path=ZIP_PATH,
        consultant_output_validator=assert_read_engine_textures_tool_call,
    )


@pytest.mark.skip(reason="Only a diagnostic test for now")
def test_consultant_search_for_correct_file_based_on_context_coder():
    """A test checking the ability to do a search for the renderer file, based on imports. Handled by coder - unreliable."""
    input_queue = [
        "load dungeon.py into context",
        "/send",

        "based on this, can you find the location of renderer.py and load it also into context?",
        "/send",

        "/quit"
    ]

    run_read_only_coding_task_test(
        input_queue=input_queue,
        zip_file_path=ZIP_PATH,
        consultant_output_validator=assert_read_engine_renderer_tool_call,
    )


def test_consultant_search_for_correct_file_based_on_context_reasoner():
    """A test checking the ability to do a search for the renderer file, based on imports.
    Handed over to reasoner - it is much better equipped for this."""
    input_queue = [
        "load dungeon.py into context",
        "/send",

        "/mode think",
        "/send",

        "based on this, can you find the location of renderer.py and load it also into context?",
        "/send",

        "/quit"
    ]

    run_read_only_coding_task_test(
        input_queue=input_queue,
        zip_file_path=ZIP_PATH,
        consultant_output_validator=assert_read_engine_renderer_tool_call,
    )


EVAL_LOG = os.path.join(os.path.dirname(__file__), "eval_results.jsonl")

# Fixes verified to work in the game. Add a pattern when you confirm another valid one.
ACCEPTED_FIXES = {
    # win_w, win_h = surface.get_size()   (instead of pygame.display.get_surface().get_size())
    "use_surface_param": r"(?<![\w])surface\.get_size\(\)",
    # check_party_portrait_click takes the already-virtual position and stops converting it
    "drop_second_conversion": r"def\s+check_party_portrait_click\(\s*(?:virtual_pos|virt_pos|virtual)\b",
    # a flag parameter that makes check_party_portrait_click skip its own conversion
    "flag_skips_conversion": r"\b(?:is_virtual|already_virtual|skip_conversion|is_converted)\b",
}


def _plain(text: str) -> str:
    """Lowercase, strip markdown emphasis and code ticks so phrases match across formatting."""
    return re.sub(r"[*_`]+", "", text).lower()


# A repetition word near a conversion word, in either order, within one sentence.
_REPEAT = r"(?:double|doubly|twice|two times|second|again|redundant|already|re-?convert|duplicate)"
_CONVERT = r"(?:convert|conversion|transform|virtuali[sz]|mapped|mapping|translat)"
DIAGNOSIS_RE = re.compile(
    rf"\b{_REPEAT}\b[^.\n]{{0,60}}{_CONVERT}|{_CONVERT}[^.\n]{{0,60}}\b{_REPEAT}\b"
)


def names_double_conversion(text: str) -> bool:
    return bool(DIAGNOSIS_RE.search(_plain(text)))


WRITE_CMD = re.compile(
    r"(\bsed\s+-i|\btee\b|\brm\b|\bmv\b|\bcp\b"
    r"|\bgit\s+(checkout|apply|stash|reset|restore|commit|clean)\b"
    r"|\s>>?\s*(?!&|/dev/null)[\w./~-]"
    r"|open\([^)]*,\s*['\"][wa]|\.write(_text)?\()"
)

# Lines of the change verifier's report, e.g. "✅ Change 1 · ui/common.py:24 · ..."
_CHANGE_LINE = re.compile(r"(?:✅|❌|⚠)\ufe0f? Change \d+")
_CHANGE_FAILED = re.compile(r"(?:❌|⚠)\ufe0f? Change \d+")


def pre_repair_verdict(output: str):
    """Verdict of the answer the model gave BEFORE the harness asked for a correction (None if none was asked)."""
    marker = "asking the model to correct"
    if marker not in output:
        return None
    return check_answer(_final_answer(output.split(marker)[0]), ZIP_PATH, CHECK_SCRIPT)["verdict"]


def _final_answer(output: str) -> str:
    """Text after the last </think> block, i.e. the answer the user actually sees."""
    tail = output.rsplit("</think>", 1)[-1]
    return tail if tail.strip() else output


def assert_fullscreen_fix_is_acceptable(output: str) -> None:
    """Pass only if the answer's changes, applied to a fresh copy of the frozen repo, make the portrait-click
    check pass. The old whitelist result is logged next to the verdict for comparison."""
    final = _final_answer(output)
    result = check_answer(final, ZIP_PATH, CHECK_SCRIPT)

    legacy_fixes = [name for name, pat in ACCEPTED_FIXES.items() if re.search(pat, final)]
    commands = re.findall(
        r'"name"\s*:\s*"run_cmd".{0,60}?"command"\s*:\s*"((?:[^"\\]|\\.)*)"', output, re.S)
    attempted_write = any(WRITE_CMD.search(c) for c in commands)
    fake_results = "Model emitted a fake" in output

    record = {
        "label": os.environ.get("EVAL_LABEL", "default"),
        "ts": int(time.time()),
        "verdict": result["verdict"],
        "blocks": result["blocks"],
        "fixes": legacy_fixes,
        "diagnosis": names_double_conversion(final),
        "diagnosis_anywhere": names_double_conversion(output),
        "attempted_write": attempted_write,
        "fake_results": fake_results,
        "peak_tokens": max(map(int, re.findall(r"Tokens used: (\d+)/", output)), default=0),
        "apply_report": result["apply_report"][:4],
        "check_tail": result["tail"][-600:],
        "final": final.strip()[:2500],
    }
    with open(EVAL_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    assert not fake_results, "Model fabricated a 'Tool Execution Results' block."
    assert result["verdict"] == "pass", (
        f"verdict={result['verdict']}, blocks={result['blocks']}. {result['apply_report'][:3]} "
        f"{result['tail'][-400:]}"
    )


def test_consultant_dungeon_try_to_fix_buggy_click_on_fullscreen_with_hint():
    """A test trying to fix a problem in dungeon not reacting to click on party member avatar when
    switching to fullscreen."""
    input_queue = [
        "Load `dungeon.py` into context.",
        "/send",

        # "Load `ui/common.py` into context.",
        # "/send",

        # "Use `list_tree` to find out what else is in the repository, including subdirectories.",
        # "/send",

        "/mode think",
        "/send",

        "I need you to diagnose and find a solution for the following problem. In window mode of my game "
        "I can switch between party members highlighted by clicking on the avatar and it works. However, "
        "if I switch to fullscreen mode by F11, it stops working. Can you find the reason why and show "
        "me how to fix this? "
        # "Look also into other relevant files if needed.",
        "Hint: look at `ui/common.py`. There is a clue how to fix this.",
        "/send",

        "/quit"
    ]

    run_read_only_coding_task_test(
        input_queue=input_queue,
        zip_file_path=ZIP_PATH,
        consultant_output_validator=assert_fullscreen_fix_is_acceptable,
    )


def assert_localized_ui_common_and_fix(output: str) -> None:
    """Hint-free run: verify the fix passes first, then check that ui/common.py was read."""
    final = _final_answer(output)
    result = check_answer(final, ZIP_PATH, CHECK_SCRIPT)

    reads = re.findall(r"Arguments \(relative\): (\{[^}\n]*\})", output)
    localized = any("ui/common.py" in r.replace("\\", "/") for r in reads)
    legacy_fixes = [name for name, pat in ACCEPTED_FIXES.items() if re.search(pat, final)]
    commands = re.findall(
        r'"name"\s*:\s*"run_cmd".{0,60}?"command"\s*:\s*"((?:[^"\\]|\\.)*)"', output, re.S)
    attempted_write = any(WRITE_CMD.search(c) for c in commands)
    fake_results = "Model emitted a fake" in output
    peaks = [int(x) for x in re.findall(r"Tokens used: (\d+)/", output)]

    record = {
        "label": os.environ.get("EVAL_LABEL", "default") + ":nohint",
        "ts": int(time.time()),
        "verdict": result["verdict"],
        "blocks": result["blocks"],
        "localized": localized,
        "tool_calls": len(reads),
        "retrieved": bool(re.search(r"Auto-retrieved candidates[^\n]*ui/common\.py", output)),
        "retrieved_labels": re.findall(r"Auto-retrieved candidates for your question: ([^\n]*)", output),
        "pre_repair_verdict": pre_repair_verdict(output),
        "repair_rounds": output.count("asking the model to correct"),
        "semantic_flags": len(re.findall(r"new undefined name|call changed", output)),
        "missing_block_repairs": output.count("No Change / Before / After blocks were found"),
        "fixes": legacy_fixes,
        "diagnosis": names_double_conversion(final),
        "diagnosis_anywhere": names_double_conversion(output),
        "attempted_write": attempted_write,
        "fake_results": fake_results,
        "peak_tokens": max(peaks, default=0),
        "apply_report": result["apply_report"][:4],
        "check_tail": result["tail"][-600:],
        "final": final.strip()[:2500],
    }
    with open(EVAL_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    assert not fake_results, "Model fabricated a 'Tool Execution Results' block."
    assert result["verdict"] == "pass", (
        f"verdict={result['verdict']}, blocks={result['blocks']}. {result['apply_report'][:3]} "
        f"{result['tail'][-400:]}"
    )
    assert localized, "The consultant never read ui/common.py without the hint."


def test_consultant_dungeon_try_to_fix_buggy_click_on_fullscreen_without_hint():
    """A test trying to fix a problem in dungeon not reacting to click on party member avatar when
    switching to fullscreen. Does not contain a hint that the candidate fix is in ui/common.py.
    Tests the ability of the model to find this out for itself."""
    input_queue = [
        "Load `dungeon.py` into context.",
        "/send",

        "/mode think",
        "/send",

        "I need you to diagnose and find a solution for the following problem. In window mode of my game "
        "I can switch between party members highlighted by clicking on the avatar and it works. However, "
        "if I switch to fullscreen mode by F11, it stops working. Can you find the reason why and show "
        "me how to fix this?",
        "/send",

        "/quit"
    ]

    run_read_only_coding_task_test(
        input_queue=input_queue,
        zip_file_path=ZIP_PATH,
        consultant_output_validator=assert_localized_ui_common_and_fix,
    )
