import os
import pytest
from tests.consultant.test_utils.test_runner import run_read_only_coding_task_test

# Resolve the absolute path to the zip file containing the frozen code state
ZIP_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "test_data", "dungeon.zip"))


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
