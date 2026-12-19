import os
import pytest
import json
import re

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


def test_consultant_dungeon_try_to_fix_buggy_click_on_fullscreen():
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
    )
