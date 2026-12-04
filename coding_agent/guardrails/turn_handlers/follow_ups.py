import sys

from pathlib import Path


def handle_automated_follow_up(state, agent_flags, execution_state, tool_args):
    """Automated follow-up trigger"""
    if state.force_testing and agent_flags.file_was_modified and not execution_state.is_split_mode:
        # Directly use .get() since tool_args is guaranteed to be a dict
        raw_path = tool_args.get("filepath", "")
        fn = Path(raw_path).name.lower()
        if (raw_path and fn.endswith(".py") and
                (fn.startswith("test_") or fn.endswith("_test.py")) and not execution_state.has_prompted_for_tests):
            print("\n[System]: Automatically queuing follow-up test prompt.")
            safe_exec = sys.executable.replace("\\", "/")
            state.messages.append({"role": "user",
                                   "content": f"Great. Use `run_cmd` (e.g. `\"{safe_exec}\" -m unittest`) to verify. If a test fails, analyze if the test itself is wrong before fixing the source code."})
            execution_state.has_prompted_for_tests = True
        else:
            print("\n[System]: Main script written / modified.")
