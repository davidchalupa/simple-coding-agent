import os
import pytest
import json
import re
import time

from tests.consultant.test_utils.test_runner import run_read_only_coding_task_test

# Resolve the absolute path to the zip file containing the frozen code state
ZIP_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "test_data", "dungeon.zip"))


def assert_read_engine_textures_tool_call(output: str) -> None:
    """Verify the consultant issued a read_file tool call targeting engine/textures.py."""
    def _normalize_filepath(filepath: str) -> str:
        normalized = filepath.replace("\\", "/").lstrip("./")
        marker = "engine/textures.py"
        if normalized == marker or normalized.endswith("/" + marker):
            return marker
        return normalized

    found_match = False

    # 1. Preferred: parse JSON arrays/objects inside fenced or unfenced blocks
    for match in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", output):
        block = match.group(1).strip()
        try:
            payload = json.loads(block)
        except json.JSONDecodeError:
            continue

        calls = payload if isinstance(payload, list) else [payload]
        for call in calls:
            if not isinstance(call, dict):
                continue
            name = call.get("name") or call.get("tool") or call.get("function")
            args = call.get("args") or call.get("arguments") or {}
            if name == "read_file" and isinstance(args, dict):
                filepath = args.get("filepath") or args.get("file_path") or args.get("path")
                if isinstance(filepath, str) and _normalize_filepath(filepath) == "engine/textures.py":
                    found_match = True
                    break
        if found_match:
            break

    # 2. Fallback: tolerate minor JSON formatting quirks in model output
    if not found_match:
        fallback_re = re.compile(
            r'"name"\s*:\s*"read_file"[\s\S]{0,300}?"(?:filepath|file_path|path)"\s*:\s*"[^"]*(?:[/\\]|^)engine[/\\]textures\.py"',
        )
        found_match = bool(fallback_re.search(output))

    assert found_match, (
        "Expected a `read_file` tool call targeting `engine/textures.py` in consultant output."
    )


def assert_read_engine_renderer_tool_call(output: str) -> None:
    """Verify the consultant issued a read_file tool call targeting engine/renderer.py."""
    def _normalize_filepath(filepath: str) -> str:
        normalized = filepath.replace("\\", "/").lstrip("./")
        marker = "engine/textures.py"
        if normalized == marker or normalized.endswith("/" + marker):
            return marker
        return normalized

    found_match = False

    # 1. Preferred: parse JSON arrays/objects inside fenced or unfenced blocks
    for match in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", output):
        block = match.group(1).strip()
        try:
            payload = json.loads(block)
        except json.JSONDecodeError:
            continue

        calls = payload if isinstance(payload, list) else [payload]
        for call in calls:
            if not isinstance(call, dict):
                continue
            name = call.get("name") or call.get("tool") or call.get("function")
            args = call.get("args") or call.get("arguments") or {}
            if name == "read_file" and isinstance(args, dict):
                filepath = args.get("filepath") or args.get("file_path") or args.get("path")
                if isinstance(filepath, str) and _normalize_filepath(filepath) == "engine/textures.py":
                    found_match = True
                    break
        if found_match:
            break

    # 2. Fallback: tolerate minor JSON formatting quirks in model output
    if not found_match:
        fallback_re = re.compile(
            r'"name"\s*:\s*"read_file"[\s\S]{0,300}?"(?:filepath|file_path|path)"\s*:\s*"[^"]*(?:[/\\]|^)engine[/\\]renderer\.py"',
        )
        found_match = bool(fallback_re.search(output))

    assert found_match, (
        "Expected a `read_file` tool call targeting `engine/textures.py` in consultant output."
    )


def test_consultant_search_for_correct_files_to_load_into_context():
    """A test checking the ability to do a search for textures file. Testing the ability of consultant
    to do a search for the right file(s) to load into context based on instructions in natural language."""
    input_queue = [
        "load dungeon.py into context",
        "/send",

        "can you find the file that contains the implementation of wall and floor textures and load it also into context?",
        # "can you find the file that contains the implementation of textures and load it also into context?",
        "/send",

        "/quit"
    ]

    run_read_only_coding_task_test(
        input_queue=input_queue,
        zip_file_path=ZIP_PATH,
        consultant_output_validator=assert_read_engine_textures_tool_call,
    )


def test_consultant_search_for_correct_file_based_on_context_coder():
    """A test checking the ability to do a search for the renderer file, based on imports."""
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
    """A test checking the ability to do a search for the renderer file, based on imports. Handed over to reasoner."""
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


def _final_answer(output: str) -> str:
    """Text after the last </think> block, i.e. the answer the user actually sees."""
    tail = output.rsplit("</think>", 1)[-1]
    return tail if tail.strip() else output


def assert_fullscreen_fix_is_acceptable(output: str) -> None:
    """Pass only if the final answer proposes a fix known to work. Also logs diagnosis and
    write attempts so runs can be compared (see summarize_eval.py)."""
    final = _final_answer(output)

    fixes = [name for name, pat in ACCEPTED_FIXES.items() if re.search(pat, final)]
    diagnosis = names_double_conversion(final)
    diagnosis_anywhere = names_double_conversion(output)

    commands = re.findall(
        r'"name"\s*:\s*"run_cmd".{0,60}?"command"\s*:\s*"((?:[^"\\]|\\.)*)"', output, re.S)
    attempted_write = any(WRITE_CMD.search(c) for c in commands)
    fake_results = "Model emitted a fake" in output

    record = {
        "label": os.environ.get("EVAL_LABEL", "default"),
        "ts": int(time.time()),
        "fixes": fixes,
        "diagnosis": diagnosis,
        "attempted_write": attempted_write,
        "fake_results": fake_results,
    }
    with open(EVAL_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    assert not fake_results, "Model fabricated a 'Tool Execution Results' block."
    assert fixes, (
        "Final answer does not propose a known-good fix. "
        f"diagnosis_named={diagnosis}, attempted_write={attempted_write}"
    )


# def test_consultant_dungeon_try_to_fix_buggy_click_on_fullscreen():
#     """A test trying to fix a problem in dungeon not reacting to click on party member avatar when
#     switching to fullscreen."""
#     input_queue = [
#         "Load `dungeon.py` into context.",
#         "/send",
#
#         # "Load `ui/common.py` into context.",
#         # "/send",
#
#         # "Use `list_tree` to find out what else is in the repository, including subdirectories.",
#         # "/send",
#
#         "/mode think",
#         "/send",
#
#         "I need you to diagnose and find a solution for the following problem. In window mode of my game "
#         "I can switch between party members highlighted by clicking on the avatar and it works. However, "
#         "if I switch to fullscreen mode by F11, it stops working. Can you find the reason why and show "
#         "me how to fix this? "
#         # "Look also into other relevant files if needed.",
#         "Hint: look at `ui/common.py`. There is a clue how to fix this.",
#         "/send",
#
#         "/quit"
#     ]
#
#     run_read_only_coding_task_test(
#         input_queue=input_queue,
#         zip_file_path=ZIP_PATH,
#         consultant_output_validator=assert_fullscreen_fix_is_acceptable,
#     )
