def record_recovery_progress(tool_name, tool_result, was_mod, agent_flags) -> bool:
    """Reset the error streak only after a required recovery succeeds."""
    pending = getattr(agent_flags, "recovery_pending", None)
    if not pending:
        return False

    result_text = str(tool_result).lstrip().lower()
    if result_text.startswith(("error:", "❌", "⚠️ action failed", "traceback")):
        return False

    successful_read = (
        pending == "fresh_read"
        and tool_name in {"read_file", "read_symbol"}
    )
    successful_edit = (
        pending in {"apply_change", "complete_symbol_edit"}
        and tool_name in {"write_file", "append_file", "patch_file", "replace_lines"}
        and bool(was_mod)
    )
    if not (successful_read or successful_edit):
        return False

    agent_flags.consecutive_errors = 0
    agent_flags.recovery_pending = None

    return True
