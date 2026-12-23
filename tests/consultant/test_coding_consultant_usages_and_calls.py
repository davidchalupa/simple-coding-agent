import os
import pytest
from tests.consultant.test_utils.test_runner import run_read_only_coding_task_test
import shutil

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))


def test_consultant_workflow_load_files_into_context():
    input_queue = [
        "/mode think",
        "/send",

        "Call `find_usages` for `main_loop` and `show_calls` for `run_consultant_turn` in `.` before answering.",
        "/send",

        "/quit"
    ]
    run_read_only_coding_task_test(
        input_queue=input_queue,
        working_directory=PROJECT_ROOT,
    )
