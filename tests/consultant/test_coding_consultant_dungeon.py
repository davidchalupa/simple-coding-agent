import os
import pytest
from tests.consultant.test_utils.test_runner import run_read_only_coding_task_test

# Resolve the absolute path to the zip file containing the frozen code state
ZIP_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "test_data", "dungeon.zip"))


def test_consultant_dungeon_check_read_file_loop_avoided_on_reasoner():
    """A test checking for a previous looping on consultant's reasoner mode falsely assuming
    that a file failed to load into context (but it did). Checking the guardrail."""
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


def test_consultant_dungeon_reproduce_fabricating_non_existing_files():
    """A test checking the ability to do a search for textures file - a fuzzy prompt that sometimes leads
    to the model fabricating its own code - a test for further diagnostics."""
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
    )
