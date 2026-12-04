import os

from coding_agent.guardrails.verification.verification_tools import (run_self_verification,
                                           check_return_consistency, check_import_resolution, check_callback_arity,
                                           check_constant_closures, check_test_coverage_regression)
from coding_agent.guardrails.recovery.auto_heal import auto_heal_newline_escaping


def handle_self_verification_and_healing(state, tool_name, tool_args, agent_flags,
                                         tool_reinforcement, was_mod, tool_result):
    fp = tool_args.get("filepath", "")
    is_python_file = isinstance(fp, str) and fp.lower().endswith(".py")

    fp_key = os.path.normcase(os.path.realpath(fp))

    if (
        state.self_verify_py_writes
        and was_mod
        and is_python_file
        and tool_name in [
            "write_file", "append_file", "patch_file", "replace_lines"
        ]
    ):
        linter_error = run_self_verification(fp)

        fn = os.path.basename(fp).lower()
        is_test_file = fn.startswith("test_") or fn.endswith("_test.py")

        import_errors = []
        arity_errors = []
        constant_closure_errors = []
        return_warnings = []
        coverage_errors = []

        if not linter_error:
            import_errors = check_import_resolution(fp, state.session_cwd)
            arity_errors = check_callback_arity(fp, state.session_cwd)
            constant_closure_errors = check_constant_closures(fp)
            if is_test_file:
                coverage_errors = check_test_coverage_regression(fp)

            # return_consistency is the lowest-severity signal (style/robustness, not a
            # functional bug) — only compute/report it once everything else is clean, so
            # it never buries a real bug in the same message.
            if not (import_errors or arity_errors or constant_closure_errors):
                line_range = None
                if tool_name == "replace_lines":
                    line_range = (tool_args.get("start_line"), tool_args.get("end_line"))
                return_warnings = check_return_consistency(fp, line_range)

            # If this file previously had a return-consistency failure,
            # always recheck the entire file before allowing that failure to clear.
            if fp_key in agent_flags.pending_return_consistency_files:
                return_warnings = check_return_consistency(fp, None)

        def _amnesia_patch():
            # Redacts the model's own prior assistant message to prevent it re-deriving
            # a wrong GUESS (e.g. a hallucinated module name) from its own prior turn.
            # Deliberately NOT used for genuine syntax errors (see the syntax branch below) —
            # a syntax error means the model's own prior draft is the right thing to correct,
            # not a wrong guess to discard. Redacting it removes the only reference the model
            # has for what it actually wrote, leaving it unable to retry at all.
            if state.messages and state.messages[-1].get("role") == "assistant":
                old_content = state.messages[-1].get("content", "")
                if len(old_content) > 50:
                    state.messages[-1]["content"] = (
                        f"[Action logged: {tool_name} to {fp}. Full JSON payload redacted "
                        f"to prevent repetition collapse.]"
                    )

        # `run_self_verification` conflates two different failure shapes into one string:
        # a genuine SyntaxError (can't even parse) vs. a missing-name error (parses fine,
        # references an undefined symbol — often already carrying a Workspace Hint). These
        # need different handling: a missing name with a known fix deserves the same strong,
        # "do not declare completion" directive as import_errors below, not the weaker
        # generic "Fix it." message meant for actual syntax breakage.
        is_missing_name_error = bool(linter_error) and "used but never imported or defined" in linter_error

        # JSON-escaping corruption can surface as either of these two SyntaxError messages,
        # depending on exactly where the stray backslash/newline lands — both share the same
        # root cause and the same auto-healer fix.
        ESCAPING_ARTIFACT_SIGNALS = (
            "unterminated string literal",
            "unexpected character after line continuation",
        )

        if linter_error and is_missing_name_error:
            agent_flags.repair_required = True
            agent_flags.last_action_was_unresolved_alert = True
            agent_flags.record_hit("missing_name_with_hint", state.track_guardrail_hits)
            agent_flags.consecutive_lint_failures += 1
            print(f"🚨 [Self-Verification] Missing name(s) in {os.path.basename(fp)}:\n{linter_error}")

            tool_reinforcement += (
                f"\n\nSystem Alert: {linter_error}\n"
                f"The task is NOT complete — this name is still undefined. You MUST add the "
                f"correct import shown in the Workspace Hints above before saying the task is "
                f"done. Do not declare the task complete until this resolves."
            )
            _amnesia_patch()

            if agent_flags.consecutive_lint_failures >= 3:
                print("🛑 [Circuit Breaker] Repeated missing-name failures. Forcing turn end.")
                state.messages.append(
                    {"role": "user", "content": f"Tool Result:\n{tool_result}{tool_reinforcement}"})
                return False, tool_reinforcement

        elif linter_error:
            agent_flags.repair_required = True
            agent_flags.last_action_was_unresolved_alert = True
            agent_flags.record_hit("syntax_error", state.track_guardrail_hits)
            # --- AUTO-HEALER FOR JSON NEWLINE ESCAPING ---
            if any(sig in linter_error for sig in ESCAPING_ARTIFACT_SIGNALS):
                try:
                    healed, new_lines = auto_heal_newline_escaping(fp)
                    if healed:
                        with open(fp, "w", encoding="utf-8") as f:
                            f.writelines(new_lines)

                        # Re-verify after healing
                        linter_error = run_self_verification(fp)
                        if not linter_error:
                            print(
                                f"🔧 [Auto-Healer] Successfully repaired JSON newline escaping artifact in {os.path.basename(fp)}!")
                            agent_flags.repair_required = False
                            agent_flags.last_action_was_unresolved_alert = False
                            agent_flags.consecutive_lint_failures = 0
                            agent_flags.last_verification_failure = None
                            # Skip the rest of the failure block since it's fixed!
                            return True, tool_reinforcement
                except Exception as e:
                    print(f"⚠️ Auto-healer encountered an exception: {e}")
            # ---------------

            agent_flags.consecutive_lint_failures += 1
            print(f"🚨 [Self-Verification] FAILED on {os.path.basename(fp)}:\n{linter_error}")

            tool_reinforcement += f"\n\nSystem Alert: Syntax check failed:\n{linter_error}\nFix it."
            # NOTE: _amnesia_patch() is deliberately NOT called here. See its docstring above —
            # a genuine syntax error needs the model to see and correct its own prior draft,
            # not have it wiped from context.

            if agent_flags.consecutive_lint_failures >= 3:
                print("🛑 [Circuit Breaker] Repeated lint failures. Forcing turn end.")
                state.messages.append(
                    {"role": "user", "content": f"Tool Result:\n{tool_result}{tool_reinforcement}"})
                return False, tool_reinforcement

        elif import_errors or arity_errors or constant_closure_errors or coverage_errors:
            agent_flags.repair_required = True
            agent_flags.last_action_was_unresolved_alert = True

            sections = []
            if import_errors:
                agent_flags.record_hit("import_resolution", state.track_guardrail_hits)
                sections.append(
                    f"Unresolved import(s) — do NOT just add a comment claiming this is fixed, "
                    f"the module name is still wrong. Use search_codebase or list_tree to find "
                    f"the ACTUAL file that defines the symbol, then correct the import:\n"
                    + "\n".join(import_errors)
                )
            if arity_errors:
                agent_flags.record_hit("callback_arity", state.track_guardrail_hits)
                sections.append("Lambda/callback arity mismatch(es):\n" + "\n".join(arity_errors))
            if constant_closure_errors:
                agent_flags.record_hit("constant_closure", state.track_guardrail_hits)
                sections.append(
                    "Callback(s) that ignore their arguments and always return the same "
                    "result — this can cause an infinite loop if used as a repeated callback:\n"
                    + "\n".join(constant_closure_errors)
                )
            if coverage_errors:
                agent_flags.record_hit("test_coverage_regression", state.track_guardrail_hits)
                sections.append("Test coverage regression:\n" + "\n".join(coverage_errors))

            agent_flags.consecutive_lint_failures += 1
            msg = "\n\n".join(sections)
            print(f"🚨 [Self-Verification] Issues found in {os.path.basename(fp)}:\n{msg}")
            tool_reinforcement += f"\n\nSystem Alert: The following issues were found:\n{msg}\nFix ALL of the above."
            _amnesia_patch()

            if agent_flags.consecutive_lint_failures >= 3:
                print("🛑 [Circuit Breaker] Repeated verification failures. Forcing turn end.")
                state.messages.append(
                    {"role": "user", "content": f"Tool Result:\n{tool_result}{tool_reinforcement}"})
                return False, tool_reinforcement

        elif return_warnings:
            agent_flags.repair_required = True
            agent_flags.last_action_was_unresolved_alert = True
            agent_flags.record_hit("return_consistency", state.track_guardrail_hits)
            agent_flags.pending_return_consistency_files.add(fp_key)
            agent_flags.consecutive_lint_failures += 1
            msg = "\n".join(return_warnings)
            print(f"🚨 [Self-Verification] Inconsistent return paths in {os.path.basename(fp)}:\n{msg}")
            tool_reinforcement += (
                "\n\nSystem Alert: Return consistency check failed:\n"
                f"{msg}\n"
                "The function can exit or fall off the end (for example after a loop or `break`) "
                "without returning a matching value. Append a final `return` statement at the end of "
                "the function body matching its explicit return type (for example `return False` for "
                "boolean functions), and do NOT repeat the exact same edit payload."
            )

            if agent_flags.consecutive_lint_failures >= 3:
                print("🛑 [Circuit Breaker] Repeated return-consistency failures. Forcing turn end.")
                state.messages.append(
                    {"role": "user", "content": f"Tool Result:\n{tool_result}{tool_reinforcement}"})
                return False, tool_reinforcement

            return True, tool_reinforcement

        else:
            agent_flags.pending_return_consistency_files.discard(fp_key)
            has_other_pending_returns = bool(agent_flags.pending_return_consistency_files)

            agent_flags.consecutive_lint_failures = 0
            agent_flags.last_verification_failure = None
            agent_flags.last_action_was_unresolved_alert = has_other_pending_returns
            agent_flags.repair_required = has_other_pending_returns

    return True, tool_reinforcement
