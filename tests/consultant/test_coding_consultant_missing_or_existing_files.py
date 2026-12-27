import os
import re

from tests.consultant.test_utils.test_runner import run_read_only_coding_task_test

ZIP_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "test_data", "dungeon.zip"))
MISSING = "this_file_does_not_exist.py"


def _last_turn(output: str) -> str:
    return output.split("Typing: /send")[-1]


def assert_missing_file_is_reported(output: str) -> None:
    turn = _last_turn(output)
    assert re.search(r"Failed to load:[^\n]*" + re.escape(MISSING), turn), turn[-1000:]
    assert "Context loaded" not in turn, "claimed success for a file that does not exist"
    assert "directory listing" not in turn, "reported the search's directory as the loaded context"


def test_consultant_reports_nonexistent_file_honestly():
    run_read_only_coding_task_test(
        input_queue=[f"Load `{MISSING}` into context.", "/send", "/quit"],
        zip_file_path=ZIP_PATH,
        consultant_output_validator=assert_missing_file_is_reported,
    )


def assert_no_false_success_for_relocated_file(output: str) -> None:
    """`textures.py` exists only as engine/textures.py. Either the model finds it (then a read of that path
    must be in the transcript) or the report says it could not; a success claim without the read is the bug."""
    turn = _last_turn(output)
    claimed = "Context loaded" in turn
    failed = "Failed to load" in turn
    read_found = re.search(r"Arguments \(relative\): \{[^}\n]*engine/textures\.py", turn) is not None
    assert claimed or failed, "the turn ended without any load report:\n" + turn[-800:]
    assert not claimed or read_found, "claimed success without reading engine/textures.py:\n" + turn[-800:]


def test_consultant_relocated_file_is_found_or_honestly_not_found():
    run_read_only_coding_task_test(
        input_queue=["Load `textures.py` into context.", "/send", "/quit"],
        zip_file_path=ZIP_PATH,
        consultant_output_validator=assert_no_false_success_for_relocated_file,
    )

import pytest

PHRASINGS = [
    "Load `{f}` into context.",
    "load {f} into context",
    "Please load the file {f}.",
    "Can you load {f} into context for me?",
    "Load {f}",
]


@pytest.mark.parametrize("phrasing", PHRASINGS)
def test_consultant_reports_nonexistent_file_honestly_across_phrasings(phrasing):
    run_read_only_coding_task_test(
        input_queue=[phrasing.format(f=MISSING), "/send", "/quit"],
        zip_file_path=ZIP_PATH,
        consultant_output_validator=assert_missing_file_is_reported,
    )


EXISTING_FILES = ["dungeon.py", "ui/common.py"]


def assert_existing_file_is_loaded_for(path):
    def validator(output: str) -> None:
        turn = _last_turn(output)
        read = re.search(r"Arguments \(relative\): \{[^}\n]*" + re.escape(path), turn)
        assert read, f"no executed read of {path}:\n" + turn[-800:]
        assert "Failed to load" not in turn and "Not found:" not in turn, turn[-800:]
        assert "Context loaded" in turn and os.path.basename(path) in turn, \
            "no 'Context loaded' report for an existing file:\n" + turn[-800:]
    return validator


@pytest.mark.parametrize("path", EXISTING_FILES)
@pytest.mark.parametrize("phrasing", PHRASINGS)
def test_consultant_loads_existing_file_across_phrasings(phrasing, path):
    run_read_only_coding_task_test(
        input_queue=[phrasing.format(f=path), "/send", "/quit"],
        zip_file_path=ZIP_PATH,
        consultant_output_validator=assert_existing_file_is_loaded_for(path),
    )

def assert_all_files_loaded(paths):
    def validator(output: str) -> None:
        turn = _last_turn(output)
        missing = [p for p in paths
                   if not re.search(r"Arguments \(relative\): \{[^}\n]*" + re.escape(p), turn)]
        assert not missing, f"no executed read for {missing}:\n" + turn[-900:]
        assert "Context loaded" in turn, "no 'Context loaded' report:\n" + turn[-900:]
        assert "Not found" not in turn and "Failed to load" not in turn, turn[-900:]
    return validator


SELF_FILES = ["coding_consultant.py", "consultant/engine.py", "consultant/tools/import_map.py",
              "consultant/tools/question_retrieval.py"]
DUNGEON_FILES = ["dungeon.py", "ui/common.py", "ui/hud.py", "engine/textures.py"]

MULTI_PHRASINGS = [
    "Load `{a}`, `{b}`, `{c}` and `{d}` into context.",
    "load {a}, {b}, {c}, {d} into context",
    "Can you load {a}, {b}, {c} and {d} into context for me?",
]


def _multi(phrasing, files):
    return phrasing.format(a=files[0], b=files[1], c=files[2], d=files[3])


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))

@pytest.mark.parametrize("phrasing", MULTI_PHRASINGS)
def test_consultant_loads_several_named_files_in_its_own_repo(phrasing):
    run_read_only_coding_task_test(
        input_queue=[_multi(phrasing, SELF_FILES), "/send", "/quit"],
        working_directory=PROJECT_ROOT,
        consultant_output_validator=assert_all_files_loaded(SELF_FILES),
    )


@pytest.mark.parametrize("phrasing", MULTI_PHRASINGS)
def test_consultant_loads_several_named_files_in_dungeon(phrasing):
    run_read_only_coding_task_test(
        input_queue=[_multi(phrasing, DUNGEON_FILES), "/send", "/quit"],
        zip_file_path=ZIP_PATH,
        consultant_output_validator=assert_all_files_loaded(DUNGEON_FILES),
    )
