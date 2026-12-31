import pytest
import shutil
import os

from tests.agent.test_utils.test_runner import run_automated_coding_task_test

# Project root directory (parent of the tests/ folder)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))


def prepare_self_repo_sandbox(target_dir):
    """Copies the actual repository into a sandbox, ignoring cache and git history."""
    ignore_patterns = shutil.ignore_patterns(
        ".git", ".venv", ".venv*", "venv", "env", "__pycache__",
        ".idea", ".vscode", "dist", "build", ".pytest_cache", "models",
        "README.md", "*.zip"
    )
    repo_dest = os.path.join(target_dir, "simple-coding-agent")
    shutil.copytree(PROJECT_ROOT, repo_dest, ignore=ignore_patterns)


@pytest.mark.level("baseline")
def test_agent_load_file_into_context():
    def check_tool_call(stdout: str):
        """
        We must verify the agent didn't just spill out some generic instructions on how to load into context
        instead of issuing the real tool call.
        """
        if "read_file" not in stdout:
            raise AssertionError("FAIL: Agent did not issue a `read_file` tool call.")

    """
    Serves as a guard test for a behavior when the LLM sometimes misunderstands and just recites some Minesweeper code.
    """
    target_file = "coding_consultant.py"

    input_queue = [
        "load simple_coding_agent.py into context",
        # "Load `coding_consultant.py` into context. ",
        "/send",

        "/quit"
    ]

    run_automated_coding_task_test(
        input_queue=input_queue,
        zip_file_path=None,  # We are hooking into the directory copy directly!
        repo_name="simple-coding-agent",
        setup_sandbox_hook=prepare_self_repo_sandbox,
        target_file_path=target_file,
        max_calls_limit=30,
        agent_output_validator=check_tool_call,
    )


@pytest.mark.level("baseline")
def test_agent_load_file_into_context_twice():
    """
    Serves as a test reproducing the behavior for context hygiene utility prune_stale_reads whether
    the repeated tool call does not bloat the context, and validates that hygiene kicked in.
    """
    target_file = "coding_consultant.py"

    def check_hygiene_triggered(stdout: str):
        """Callback to assert that the context hygiene pruner successfully fired on the second read."""
        if "[Context Hygiene]" not in stdout:
            raise AssertionError("FAIL: Context hygiene pruner did not trigger on the second full-file read.")

    input_queue = [
        "Load `coding_consultant.py` into context. ",
        "/send",

        "Load `coding_consultant.py` into context. ",
        "/send",

        "/quit"
    ]

    run_automated_coding_task_test(
        input_queue=input_queue,
        zip_file_path=None,  # We are hooking into the directory copy directly!
        repo_name="simple-coding-agent",
        setup_sandbox_hook=prepare_self_repo_sandbox,
        target_file_path=target_file,
        max_calls_limit=30,
        agent_output_validator=check_hygiene_triggered,
    )
