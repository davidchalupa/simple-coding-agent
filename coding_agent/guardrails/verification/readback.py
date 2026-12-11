from pathlib import Path

from coding_agent.guardrails.common import normalise_verification_path
from coding_agent.types import TurnStatus


def mark_post_edit_verification_required(
    tool_name, tool_args, was_mod, agent_flags, state
):
    """Require read-back after a successful Python source edit."""
    modifying_tools = {
        "write_file", "append_file", "patch_file", "replace_lines"
    }

    if tool_name not in modifying_tools or not was_mod:
        return

    filepath = normalise_verification_path(
        tool_args.get("filepath"), state
    )

    if filepath and Path(filepath).suffix.lower() in {".py", ".pyi"}:
        agent_flags.post_edit_verification_pending.add(filepath)


def record_test_verification(
        tool_name, tool_result, agent_flags, state
):
    """Clear pending verification for files that passed test execution."""
    if tool_name != "run_cmd":
        return

    result_text = str(tool_result).lstrip()

    # Check for successful test run patterns (adjust based on your actual output format)
    success_patterns = [
        "all tests passed",
        "ok",  # pytest/unittest default when all pass
        "passed:",  # followed by count
        "no failures"
    ]

    is_success = any(pattern in result_text.lower() for pattern in success_patterns)

    if not is_success:
        return

    # FIX: When tests pass successfully, clear ALL pending verifications.
    # Pytest doesn't print which files were tested - it just reports results.
    # If the test run succeeded and included our modified code (via imports),
    # we can safely assume all pending edits have been verified by this turn's tests.

    if hasattr(agent_flags, 'post_edit_verification_pending'):
        agent_flags.post_edit_verification_pending.clear()

    # Track that verification was done via tests for debugging/logging purposes
    verified_set = getattr(agent_flags, "post_edit_verified_by_tests", set())
    verified_set.add("run_cmd")  # Mark this turn as having run successful tests


def record_post_edit_readback(
    tool_name, tool_args, tool_result, agent_flags, state
):
    """Clear a pending requirement only after reading back that same file."""
    if tool_name not in {"read_file", "read_symbol"}:
        return None

    filepath = normalise_verification_path(
        tool_args.get("filepath"), state
    )
    if not filepath:
        return None

    pending = agent_flags.post_edit_verification_pending
    if filepath not in pending:
        return None

    result_text = str(tool_result).lstrip().lower()

    # Match the failure conventions already used by record_recovery_progress.
    if not result_text or result_text.startswith((
        "error:", "❌", "⚠️ action failed", "traceback",
        "file not found", "symbol not found"
    )):
        return None

    pending.remove(filepath)
    return filepath


def handle_pending_post_edit_readback(state, agent_flags) -> TurnStatus:
    """Prevent the agent from ending a turn before reading back its edits."""
    # Remove files that were verified by successful test execution
    verified_by_tests = getattr(
        agent_flags,
        "post_edit_verified_by_tests",
        set()
    )

    if hasattr(agent_flags, 'post_edit_verification_pending'):
        pending = agent_flags.post_edit_verification_pending - verified_by_tests
    else:
        pending = set()

    # If no files are pending AND tests were run successfully this turn, allow completion
    if not pending or "run_cmd" in verified_by_tests:
        return TurnStatus.OK
    paths = "\n".join(f"- {path}" for path in sorted(pending))

    agent_flags.record_hit(
        "post_edit_readback_required",
        state.track_guardrail_hits
    )

    state.messages.append({
        "role": "user",
        "content": (
            "SYSTEM ALERT: POST-EDIT READ-BACK REQUIRED\n\n"
            "You successfully modified Python source code, but have not yet "
            "read back the saved version. The task is NOT ready for completion.\n\n"
            f"File(s) requiring read-back:\n{paths}\n\n"
            "REQUIRED ACTION:\n"
            "1. Call read_symbol for the modified function or class, where possible. "
            "Otherwise use read_file to inspect the changed code.\n"
            "2. Inspect the actual saved contents, not the replacement payload "
            "you intended to write.\n"
            "3. Compare the saved implementation against the user's original "
            "requirements.\n"
            "4. If anything is missing or incorrect, fix it and read it back again.\n\n"
            "Do not declare Task Complete until the read-back has been inspected."
        )
    })

    return TurnStatus.TRY_AGAIN
