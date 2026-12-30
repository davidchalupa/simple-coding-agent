import os
import json

from pathlib import Path

from typing import Optional

from common.input_handler import get_user_prompt
from common.execute_tool import execute_tool
from common.guardrails.tools import check_context_guardrail
from common.output_handler import stream_agent_response
from common.context_hygiene_utils import render_token_footer, prune_stale_reads
from common.display_tools import format_tool_args_for_display
from common.model_switcher import ModelSwitcher

from coding_agent import system_prompt_builder_light, system_prompt_builder
from coding_agent import payload_parser
from coding_agent.welcome_banner import display_welcome_banner
from coding_agent.types import TurnStatus
from coding_agent.input_and_macro_handlers import (
    handle_user_input, handle_macros, handle_ast_extraction_interception, handle_sandbox_guardrail
)

from coding_agent.guardrails.detectors import should_route_to_reasoner, is_insert_or_append_at_location_request
from coding_agent.guardrails.execution_guardrails.schema_validation import validate_tool_call
from coding_agent.guardrails.execution_guardrails.read_guards import check_and_handle_unread_replace_lines
from coding_agent.guardrails.turn_handlers.completion_guards import handle_empty_generation
from coding_agent.guardrails.turn_handlers.follow_ups import handle_automated_follow_up
from coding_agent.guardrails.turn_handlers.alert_handling import (
    handle_unresolved_verification_alert, handle_unapplied_code_change, handle_literal_ellipsis_anchor,
    handle_memory_regurgitation_on_read, handle_partial_symbol_replacement
)
from coding_agent.guardrails.structural_integrity.file_modification_guards import (
    check_and_handle_identical_write, check_and_handle_drastic_shrinkage, check_and_handle_loop_guardrail
)
from coding_agent.guardrails.verification.readback import (
    handle_pending_post_edit_readback, mark_post_edit_verification_required, record_post_edit_readback,
    record_test_verification
)
from coding_agent.guardrails.verification.self_verification import handle_self_verification_and_healing
from coding_agent.guardrails.recovery.progress_tracking import record_recovery_progress
from coding_agent.guardrails.content_recovery import handle_content_recovery
from coding_agent.guardrails.tool_response_reinforcement import manage_tool_response

from cli import parse_cli_arguments
# the agent currently supports: Qwen2.5-Coder-7B-Instruct-Q4_K_M/Q5_K_M
from model_registry import MODEL_REGISTRY


class AgentState:
    def __init__(self, parsed_args):
        self.allow_patch = parsed_args["allow_patch"]
        self.force_testing = parsed_args["force_testing"]
        self.self_verify_py_writes = parsed_args["self_verify_py_writes"]
        self.kv_quantization_type = parsed_args["kv_quantization_type"]
        # toggle for per-guardrail hit tallying, printed once per user-turn cycle.
        # Falls back to False if the CLI arg parser doesn't define it yet.
        self.track_guardrail_hits = parsed_args.get("track_guardrail_hits", True)
        self.light_system_prompt = parsed_args["light_system_prompt"]

        # === Support for primary and reasoning models ===
        self.primary_model_key = parsed_args["model"]
        self.reasoning_model_key = parsed_args["reasoning_model"]
        self.models_dir = Path(__file__).resolve().parent / "models"

        self.active_config = MODEL_REGISTRY[parsed_args["model"]]

        self.target_path = Path(__file__).resolve().parent / "models" / self.active_config["filename"]
        self.loaded_model_name = self.active_config["display_name"]

        self.messages = []
        self.session_cwd = os.getcwd()

class AgentExecutionState:
    def __init__(self):
        self.is_split_mode: bool = False  # Indicates whether the agent is currently in split mode
        self.is_execute_mode: bool = False  # Indicates whether the agent is using AST interception
        self.original_split_file: str | None = None  # Stores the original file path when in split mode
        self.sandbox_directory: str | None = None  # Stores the path to the sandbox directory when in split mode
        self.automated_followup: str | None = None  # Buffer for system-generated prompt injections
        self.has_prompted_for_tests: bool = False  # Indicates whether the agent has prompted the user for tests

class AgentFlags:
    def __init__(self):
        self.file_was_modified = False  # Track if any files change during this cycle
        self.last_tool_call_signature = None  # Track the last tool run
        self.consecutive_errors = 0  # Track infinite loop traps
        self.recovery_pending = None
        self.post_edit_verification_pending = set()
        self.pending_return_consistency_files = set()
        self.consecutive_lint_failures = 0  # Track repeated self-verification failures on the same turn
        self.last_verification_failure = None  # Track {filepath, content, error} of the last failed lint, to detect stale-fix reuse
        self.recent_tool_signatures = []  # Loop Guardrail: track recent signatures, not just the immediately previous one
        self.awaiting_fix = False  # set when a run_cmd failure needs a follow-up fix
        self.last_run_cmd_error = None
        self.repair_required = False
        self.guardrail_hits = {}  # NEW: {guardrail_name: count} for this user-turn cycle
        self.tool_calls_this_turn = 0
        self.run_cmd_needs_rerun = False
        self.post_edit_verified_by_tests = set()  # Track files validated by successful test runs

    def record_hit(self, name, enabled=True):
        """No-op when tallying is disabled, so call sites never need an `if` wrapper."""
        if not enabled:
            return
        self.guardrail_hits[name] = self.guardrail_hits.get(name, 0) + 1

parsed_args = parse_cli_arguments(MODEL_REGISTRY.keys())
state = AgentState(parsed_args)
execution_state = AgentExecutionState()


def switch_model_based_on_recovery(state, switcher, llm, context_window):
    current_flags = locals().get("agent_flags")
    current_model_key = locals().get("active_model_key")
    in_recovery = bool(
        current_flags
        and (current_flags.consecutive_errors >= 1 or current_flags.awaiting_fix)
    )

    if current_model_key:
        desired_model_key = (
            state.primary_model_key
            if in_recovery and current_model_key != state.primary_model_key
            else current_model_key
        )

        if desired_model_key != current_model_key:
            active_model_key = desired_model_key
            llm, context_window = switcher.load(active_model_key)

            if current_flags:
                current_flags.record_hit("demoted_reasoner_on_retry", state.track_guardrail_hits)

            print(f"\n💻 [Model Router] Recovery retry -> switched to coder ({switcher.display_name})")

    return llm, context_window


def select_model_for_turn(user_input, state, switcher):
    """Select which model (coder or reasoner) to use for this turn based on user input."""
    use_reasoner, routing_reason = should_route_to_reasoner(user_input)

    if use_reasoner and state.reasoning_model_key:
        active_model_key = state.reasoning_model_key
        reasoning_display = MODEL_REGISTRY[state.reasoning_model_key]["display_name"]
        print(f"\n🧭 [Model Router] Decision: 🧠 REASONER ({reasoning_display}) | Reason: {routing_reason}")
    else:
        active_model_key = state.primary_model_key
        if use_reasoner and not state.reasoning_model_key:
            print(
                f"\n🧭 [Model Router] Reasoner triggered, but no --reasoning-model provided. Falling back to coder.")
        else:
            print(f"\n🧭 [Model Router] Decision: 💻 CODER ({switcher.display_name}) | Reason: {routing_reason}")

    # Load the selected model for this turn via ModelSwitcher
    llm, context_window = switcher.load(active_model_key)

    return active_model_key, llm, context_window


def get_content_key(tool_name: str) -> str:
    """Returns the correct key for extracting content based on tool name."""
    return "new_content" if tool_name == "patch_file" else "content"


def validate_and_prepare_tool_call(
        tool_name: str, tool_args: dict, state: AgentState, agent_flags: AgentFlags, content_key: Optional[str] = None
) -> tuple[TurnStatus | None, dict]:
    """Validates a tool call and prepares it for execution."""
    # Path resolution
    for key in ["filepath", "dir_path"]:
        if key in tool_args and not os.path.isabs(tool_args[key]):
            tool_args[key] = os.path.abspath(os.path.join(state.session_cwd, tool_args[key]))

    # Payload recovery, empty file guard & no-op / regurgitation guardrail
    if tool_name in ["write_file", "append_file", "patch_file", "replace_lines"]:
        turn_status = handle_content_recovery(state, agent_flags, tool_args, content_key, tool_name)
        if turn_status in [TurnStatus.END_TURN, TurnStatus.TRY_AGAIN]:
            return turn_status, tool_args

        if tool_name == "write_file":
            intercepted, should_break = check_and_handle_identical_write(tool_args, state, agent_flags,
                                                                         content_key)
            if intercepted:
                if should_break:
                    return TurnStatus.END_TURN, tool_args
                return TurnStatus.TRY_AGAIN, tool_args
            if check_and_handle_drastic_shrinkage(tool_args, state, agent_flags, content_key):
                return TurnStatus.TRY_AGAIN, tool_args

    turn_status = handle_partial_symbol_replacement(tool_name, tool_args, agent_flags, state)
    if turn_status in [TurnStatus.END_TURN, TurnStatus.TRY_AGAIN]:
        return turn_status, tool_args

    if tool_name == "write_file" and agent_flags.repair_required and os.path.isfile(tool_args.get("filepath", "")):
        agent_flags.record_hit("repair_required_write_block", state.track_guardrail_hits)
        state.messages.append({
            "role": "user",
            "content": (
                "System Alert: `write_file` is blocked during repair of an existing file.\n"
                "The previous change failed verification.\n"
                "You must preserve the existing file and make a targeted fix using "
                "`patch_file` or `replace_lines`.\n"
                "Read the relevant code first if necessary. Do not regenerate the "
                "entire file."
            )
        })
        return TurnStatus.TRY_AGAIN, tool_args

    if check_and_handle_unread_replace_lines(tool_name, tool_args, state, agent_flags):
        agent_flags.record_hit("stale_read_guard", state.track_guardrail_hits)
        agent_flags.recovery_pending = "fresh_read"
        return TurnStatus.TRY_AGAIN, tool_args

    intercepted, should_break = check_and_handle_loop_guardrail(tool_name, tool_args, state, agent_flags)
    if intercepted:
        if should_break:
            return TurnStatus.END_TURN, tool_args
        return TurnStatus.TRY_AGAIN, tool_args

    return TurnStatus.OK, tool_args  # Tool is ready to execute


def handle_repeated_non_tool_response(response_content, last_non_tool_text, repeated_non_tool_turns, agent_flags, state):
    """Checks if the agent is repeating identical non-tool responses."""
    normalized_text = (response_content or "").strip()
    if normalized_text and normalized_text == last_non_tool_text:
        repeated_non_tool_turns += 1
        if repeated_non_tool_turns >= 2:
            print(
                "🛑 [Circuit Breaker] Agent repeating identical non-tool response. Forcing turn end.")
            return TurnStatus.END_TURN, repeated_non_tool_turns
        agent_flags.record_hit("repeated_non_tool_response", state.track_guardrail_hits)
        state.messages.append({
            "role": "user",
            "content": (
                "System Alert: You repeated the same response without calling a tool. "
                "Either emit a valid tool call now or finish the turn."
            )
        })
        return TurnStatus.TRY_AGAIN, repeated_non_tool_turns
    last_non_tool_text = normalized_text
    repeated_non_tool_turns = 0

    # No issue found
    return TurnStatus.OK, last_non_tool_text, repeated_non_tool_turns


def handle_premature_completion(response_content, state, agent_flags):
    """Checks if the agent claims completion while an error state persists."""
    is_completion_claim = "task complete" in response_content.lower()
    last_user_msg = state.messages[-1].get("content", "") if state.messages else ""

    # Check if the last interaction was a failure (e.g., failed patch_file or verification)
    is_error_state = (
            agent_flags.awaiting_fix or
            ("System Alert:" in last_user_msg and "failed" in last_user_msg.lower()) or
            "Error:" in last_user_msg
    )

    if is_completion_claim and is_error_state:
        agent_flags.consecutive_errors += 1
        if agent_flags.consecutive_errors >= 2:
            print(
                "🛑 [Circuit Breaker] Agent repeating 'Task Complete' after failures. Halting turn.")
            agent_flags.consecutive_errors = 0
            return TurnStatus.END_TURN

        agent_flags.record_hit("premature_completion_after_error", state.track_guardrail_hits)
        state.messages.append({
            "role": "user",
            "content": (
                "SYSTEM ERROR: You declared the task complete, but the previous action failed or unresolved errors remain. "
                "You MUST issue a tool call (like `read_file`, `patch_file`, or `replace_lines`) to investigate and fix the issue. "
                "Do NOT reply with 'Task Complete' until the fix is successfully applied."
            )
        })
        return TurnStatus.TRY_AGAIN
    return TurnStatus.OK


def handle_pre_flight_linter_guardrail(tool_name, tool_args, agent_flags, state, target_code):
    """
    Performs pre-flight linting validation on Python files before write operations.
    This guardrail intercepts malformed code attempts by checking syntax and imports using the native linter
    BEFORE writing to disk.
    """
    if tool_name == "write_file" and tool_args.get("filepath", "").endswith(".py"):
        from coding_agent.native_linter import check_python_syntax_and_imports

        filepath_abs = tool_args.get("filepath")
        lint_error = check_python_syntax_and_imports(
            filepath=filepath_abs,
            workspace_dir=state.session_cwd,
            source_code=target_code
        )

        if lint_error:
            agent_flags.record_hit("linter_pre_flight_failure", state.track_guardrail_hits)
            agent_flags.consecutive_errors += 1
            filename = os.path.basename(filepath_abs)

            print(f"\n❌ [Pre-Flight Guardrail] Blocked malformed code for {filename}.")

            if agent_flags.consecutive_errors >= 3:
                print("🛑 [Circuit Breaker] Agent stuck. Forcing task abort.")
                agent_flags.consecutive_errors = 0
                state.messages.append({
                    "role": "user",
                    "content": (
                        f"System Alert: You have failed to write valid code for `{filename}` 3 times in a row. "
                        "The circuit breaker has triggered. DO NOT ATTEMPT TO WRITE THIS FILE AGAIN. "
                        "Respond in plain text explaining what part of the logic you are struggling with."
                    )
                })
                return TurnStatus.END_TURN

            if state.messages and state.messages[-1].get("role") == "assistant":
                original_content = state.messages[-1].get("content", "")
                import re
                cleaned_content = re.sub(r"```python\n.*?\n```", "[Code block redacted to save tokens]",
                                         original_content, flags=re.DOTALL)
                state.messages[-1]["content"] = (
                    f"{cleaned_content}\n\n"
                    f"[System Note: The tool call payload for {filename} was intercepted by the linter. See error below.]"
                )

            for msg in reversed(state.messages[:-1]):
                if msg.get("role") == "user" and "Pre-flight linting failed" in msg.get("content", ""):
                    msg["content"] = f"[Previous Linter Error for {filename} scrubbed to save tokens]"

            state.messages.append({
                "role": "user",
                "content": (
                    f"System Alert: Pre-flight linting failed for `{filename}`.\n"
                    f"The file was NOT saved to disk.\n\n"
                    f"LINTER ERROR:\n{lint_error}\n\n"
                    f"YOUR FULL ATTEMPT:\n"
                    f"```python\n{target_code}\n```\n\n"
                    f"ACTION REQUIRED:\n"
                    f"1. Review the linter error. If it is a NameError or AttributeError, verify you are using correct function/variable names.\n"
                    f"2. Match line numbers in the error to your code above, and apply the fix.\n"
                    f"3. Issue a new `write_file` tool call containing the ENTIRE, corrected file.\n"
                    f"4. CRITICAL: Do NOT output placeholders like `...`. Provide the full working file."
                )
            })
            return TurnStatus.TRY_AGAIN

    return TurnStatus.OK


def handle_completion_block(state, agent_flags):
    if agent_flags.awaiting_fix:
        agent_flags.record_hit("completion_blocked_pending_fix", state.track_guardrail_hits)
        state.messages.append({
            "role": "user",
            "content": (
                "System Alert: The verification command failed earlier in this turn."
                "The task is NOT complete. Do not claim completion yet."
                "You must make a real fix and run the verification command again."
                "Only a successful verification run can clear this state."
            )
        })
        return True
    return False


def handle_pre_flight_validation(tool_name, response_content, agent_flags, state, is_truncated):
    if tool_name in ["read_file", "run_cmd"] and "<payload>" in response_content:
        agent_flags.record_hit("payload_on_wrong_tool", state.track_guardrail_hits)
        state.messages.append({"role": "user",
                               "content": f"System Alert: Tool `{tool_name}` does NOT accept <payload> blocks. Retry with ONLY the JSON block."})
        return True

    if is_truncated and tool_name == "write_file":
        raise json.JSONDecodeError("Incomplete payload due to context limit.", "", 0)
    return False


def display_tool_preview(tool_name: str, tool_args: dict, display_args: dict, target_code: str) -> None:
    if tool_name in ["write_file", "append_file", "patch_file", "replace_lines"]:
        display_filepath = display_args.get('filepath', tool_args.get('filepath'))
        if tool_name == "patch_file":
            old_snip = tool_args.get('old_content', '')
            print(f"Target: {display_filepath}\n--- Replacing ---\n{old_snip}\n--- With ---\n{target_code}\n" + "-" * 20)
        else:
            line_count = target_code.count('\n') + 1 if target_code else 0
            MAX_PREVIEW_CHARS = 5000
            if len(target_code) > MAX_PREVIEW_CHARS:
                shown = target_code[:MAX_PREVIEW_CHARS]
                print(f"Target: {display_filepath} ({line_count} lines, showing first {MAX_PREVIEW_CHARS} chars)\n" + "-" * 20 + f"\n{shown}\n...\n" + "-" * 20)
            else:
                print(f"Target: {display_filepath} ({line_count} lines)\n" + "-" * 20 + f"\n{target_code}\n" + "-" * 20)
    else:
        print(f"Arguments: {display_args}")


def handle_tool_approval_and_execution(state, execution_state, agent_flags, tool_name, tool_args):
    approval = input("Allow this action? (y/n/edit): ").strip().lower()
    tool_result, tool_reinforcement = "", ""
    should_break = False

    if approval == 'y':
        tool_result, tool_reinforcement, was_mod = execute_tool(
            tool_name, tool_args, execution_state.is_split_mode
        )
        agent_flags.tool_calls_this_turn += 1
        agent_flags.file_was_modified = agent_flags.file_was_modified or was_mod
        if was_mod:
            agent_flags.run_cmd_needs_rerun = True
        elif tool_name == "run_cmd":
            agent_flags.run_cmd_needs_rerun = False

        if was_mod and tool_name in {"write_file", "append_file", "patch_file", "replace_lines"}:
            edited_path = tool_args.get("filepath")
            if edited_path:
                agent_flags.recent_tool_signatures = [
                    sig for sig in agent_flags.recent_tool_signatures
                    if not (sig.startswith(("read_file:", "read_symbol:")) and edited_path in sig)
                ]

        # Reset awaiting fix flag
        if tool_name in ["write_file", "append_file", "patch_file", "replace_lines"] and was_mod:
            agent_flags.awaiting_fix = False

        # A rejected edit must remain an outstanding repair task.
        EDIT_TOOLS = {"write_file", "append_file", "patch_file", "replace_lines"}
        EDIT_FAILURE_MARKERS = (
            "⚠️ action reverted",
            "action failed",
            "syntaxerror",
            "traceback",
            "error:",
        )

        result_lower = str(tool_result).lower()
        if (tool_name in EDIT_TOOLS and not was_mod and any(marker in result_lower for marker in EDIT_FAILURE_MARKERS)):
            agent_flags.awaiting_fix = True
            agent_flags.record_hit("edit_failure_requires_repair", state.track_guardrail_hits)

        print("⚙️  Tool execution finished.")

        # Prune stale reads from history before adding the fresh one ---
        prune_stale_reads(state.messages, tool_name, tool_args, tool_result)

        # Auxiliary output of the tool_result, useful for debugging
        MAX_RESULT_PREVIEW = 400
        if len(tool_result) > MAX_RESULT_PREVIEW:
            preview = tool_result[:MAX_RESULT_PREVIEW]
            print(f"   Result ({len(tool_result)} chars, truncated): {preview}...")
        else:
            print(f"   Result: {tool_result}")

        # --- catch patch_file execution-time failures before they're silently ignored ---
        if tool_name == "patch_file" and "Error" in tool_result:
            agent_flags.record_hit("patch_file_execution_failure", state.track_guardrail_hits)
            tool_reinforcement += (
                f"\n\nSystem Alert: `patch_file` failed — the file was NOT changed. The task is not "
                f"complete. Review the error above and retry with a corrected old_content, or switch "
                f"to replace_lines."
            )

        # Self-Verification
        success, tool_reinforcement = handle_self_verification_and_healing(
            state, tool_name, tool_args, agent_flags, tool_reinforcement, was_mod, tool_result
        )
        if not success:
            state.messages.append(
                {"role": "user", "content": f"Tool Result:\n{tool_result}{tool_reinforcement}"}
            )
            return True

        if record_recovery_progress(tool_name, tool_result, was_mod, agent_flags):
            print("\n🛡️ [Recovery] Required recovery action succeeded. Consecutive error streak reset.")

        tool_reinforcement += "\n\nSystem Alert: Tool executed successfully."

        # Clear verification for files that passed tests
        record_test_verification(
            tool_name, tool_result, agent_flags, state
        )

        tool_reinforcement = manage_tool_response(
            tool_name, tool_args, tool_result, agent_flags, state, tool_reinforcement
        )

        # A successful source edit creates a mandatory read-back requirement.
        mark_post_edit_verification_required(
            tool_name, tool_args, was_mod, agent_flags, state
        )

        # A successful read of the same file satisfies the read-back requirement.
        readback_path = record_post_edit_readback(
            tool_name, tool_args, tool_result, agent_flags, state
        )

        if readback_path:
            tool_reinforcement += (
                "\n\n[Post-edit verification] The saved file has now been read back. "
                "Inspect the actual saved implementation above and compare it against "
                "the user's original requirements. Do not assume that the intended "
                "replacement payload and saved code are necessarily identical. "
                "If the implementation satisfies the user's requirements, respond "
                "with 'Task Complete' in plain text. Do not reproduce the implementation "
                "in a Markdown code block, rewrite the file, or make additional changes. "
                "If you identify a specific defect, make only the necessary targeted "
                "correction and verify it again."
            )

    elif approval == 'edit':
        tool_result = f"User denied and provided feedback: {input('Feedback: ')}"
    else:
        tool_result = "User denied permission."
        print("🛑 Action blocked.")

    state.messages.append(
        {"role": "user", "content": f"Tool Execution Result:\n{tool_result}{tool_reinforcement}"}
    )
    return should_break


def handle_json_decode_error(state, agent_flags, e):
    agent_flags.record_hit("json_decode_error", state.track_guardrail_hits)
    print(f"\n❌ [Parser Interceptor] Caught JSON error, feeding back to agent...")
    error_msg = (
        f"⚠️ ACTION FAILED: Your tool call was NOT executed because the JSON is invalid.\n"
        f"JSON Error: {str(e)}\n\n"
        f"Hint: In JSON, you cannot escape single quotes like \\'. To put a literal backslash "
        "and a quote in Python code via JSON, you must double-escape the backslash: \\\\', "
        f"or avoid illegal JSON escape sequences. Please fix your JSON and try again."
    )
    error_msg += (
        "\n\nDo NOT explain this error in prose. Do NOT tell the user to run any command "
        "manually — you have a `run_cmd` tool for that and must use it yourself. "
        "Immediately retry with a single corrected {...} block "
        "and nothing else."
    )
    state.messages.append({"role": "user", "content": error_msg})

    agent_flags.consecutive_errors += 1
    if agent_flags.consecutive_errors >= 3:
        print("🛑 [Circuit Breaker] Agent stuck in JSON formatting loop. Forcing exit.")
        return TurnStatus.END_TURN

    return TurnStatus.TRY_AGAIN


EDIT_TOOLS = {"write_file", "append_file", "patch_file", "replace_lines"}
NUDGE_TEXT = (
    "System Nudge: Apply the requested code change directly with an edit tool "
    "(`append_file`, `replace_lines`, or `patch_file`). Do not recite existing "
    "functions or paste full code blocks in your response."
)

def maybe_nudge_edit_tool(state, agent_flags, user_input):
    matched = is_insert_or_append_at_location_request(user_input)
    # print(f"[DEBUG maybe_nudge_edit_tool] matched={matched} modified={getattr(agent_flags, 'file_was_modified', None)} track={getattr(state, 'track_guardrail_hits', None)}")
    if not matched:
        return
    if agent_flags.file_was_modified:
        return
    if state.messages and state.messages[-1].get("content") == NUDGE_TEXT:
        return

    agent_flags.record_hit("edit_tool_nudge", state.track_guardrail_hits)
    state.messages.append({"role": "user", "content": NUDGE_TEXT})


def switch_back_to_primary_model(state, switcher, active_model_key, llm, context_window):
    """Post-turn: switch back to primary coder model if reasoner was used."""
    if active_model_key != state.primary_model_key:
        try:
            llm, context_window = switcher.load(state.primary_model_key)
            print(f"\n💻 [Router] Turn complete. Switched back to primary coder model.")
        except Exception as e:
            print(f"\n⚠️ Failed to switch back to primary coder model: {e}")
    return llm, context_window


def display_guardrail_tally(state, agent_flags):
    """Print the per-turn guardrail tally, if tracking is enabled and anything fired."""
    if state.track_guardrail_hits and agent_flags.guardrail_hits:
        total = sum(agent_flags.guardrail_hits.values())
        print(f"📊 [Guardrail Tally] total={total} | {agent_flags.guardrail_hits}")


def main(state, execution_state):
    if state.light_system_prompt:
        system_prompt = system_prompt_builder_light.build_system_prompt(allow_patch=state.allow_patch)
    else:
        system_prompt = system_prompt_builder.build_system_prompt(allow_patch=state.allow_patch)

    switcher = ModelSwitcher(state.kv_quantization_type, state.models_dir)
    llm, context_window = switcher.load(state.primary_model_key)

    state.messages = [{"role": "system", "content": system_prompt}]

    display_welcome_banner(switcher.display_name, state.allow_patch)

    if state.reasoning_model_key:
        reasoning_display = MODEL_REGISTRY[state.reasoning_model_key]["display_name"]
        print(f"💡 Multi-Model Agent mode enabled: Using Reasoner ({reasoning_display}) when complex reasoning is required.")
    print()

    while True:
        # Preventative step: once in a retry/repair state, drop back to the primary
        # coder model so the reasoner doesn't over-elaborate or brute-force fixes.
        llm, context_window = switch_model_based_on_recovery(state, switcher, llm, context_window)

        check_context_guardrail(state.messages, llm, context_window)

        # Check if we have an automated follow-up prompt queued
        if execution_state.automated_followup:
            user_input = execution_state.automated_followup
            execution_state.automated_followup = None
            print(f"\n[Automated User]: {user_input}")
        else:
            # smart input handler
            user_input = get_user_prompt()

        if handle_user_input(state, user_input, system_prompt):
            continue

        if handle_macros(user_input, state, execution_state, system_prompt, context_window):
            continue

        # Routing heuristic and dynamic model switching
        active_model_key, llm, context_window = select_model_for_turn(user_input, state, switcher)

        # Standard execution or continuation of sandbox mode
        state.messages.append({"role": "user", "content": user_input})

        agent_flags = AgentFlags()
        tool_args = {}  # Very important: this must exist in the first iteration
        last_non_tool_text = ""
        repeated_non_tool_turns = 0

        # Internal Agent Execution Loop (allows multi-step tool loops for the reasoner or coder)
        try:
            while True:
                check_context_guardrail(state.messages, llm, context_window)

                try:
                    maybe_nudge_edit_tool(state, agent_flags, user_input)

                    # a retry after a failed edit/verification must not follow the exact path that just failed
                    retry_temperature = 0.5 if (agent_flags.awaiting_fix or agent_flags.consecutive_errors) else 0.1
                    response_content, is_truncated, interrupted = stream_agent_response(
                        llm, state.messages, context_window, temperature=retry_temperature
                    )
                    if interrupted:
                        break

                    if handle_empty_generation(response_content, agent_flags, state):
                        continue

                    if execution_state.is_split_mode:
                        if handle_ast_extraction_interception(state, execution_state, response_content):
                            continue

                    # Check for tool calls FIRST. Never let "Refactor Phase Complete"
                    # short-circuit a turn that also contains a tool call.
                    tool_request = payload_parser.extract_tool_call(response_content, allow_patch=state.allow_patch)
                    if tool_request:
                        last_non_tool_text = ""
                        repeated_non_tool_turns = 0

                    if not tool_request:
                        turn_status, last_non_tool_text, repeated_non_tool_turns = handle_repeated_non_tool_response(
                            response_content, last_non_tool_text, repeated_non_tool_turns, agent_flags, state
                        )
                        if turn_status == TurnStatus.TRY_AGAIN:
                            continue
                        if turn_status == TurnStatus.END_TURN:
                            break

                        turn_status = handle_premature_completion(response_content, state, agent_flags)
                        if turn_status == TurnStatus.TRY_AGAIN:
                            continue
                        if turn_status == TurnStatus.END_TURN:
                            break

                        turn_status = handle_memory_regurgitation_on_read(response_content, state, agent_flags)
                        if turn_status == TurnStatus.TRY_AGAIN:
                            continue
                        if turn_status == TurnStatus.END_TURN:
                            break

                        turn_status = handle_unresolved_verification_alert(state, agent_flags)
                        if turn_status == TurnStatus.TRY_AGAIN:
                            continue
                        if turn_status == TurnStatus.END_TURN:
                            break

                        turn_status = handle_unapplied_code_change(response_content, state, agent_flags, active_model_key)
                        if turn_status == TurnStatus.TRY_AGAIN:
                            continue
                        if turn_status == TurnStatus.END_TURN:
                            break

                        turn_status = handle_pending_post_edit_readback(state, agent_flags)
                        if turn_status == TurnStatus.TRY_AGAIN:
                            continue
                        if turn_status == TurnStatus.END_TURN:
                            break

                        if execution_state.is_split_mode:
                            if handle_sandbox_guardrail(execution_state, state, response_content):
                                continue

                        if handle_completion_block(state, agent_flags):
                            continue

                        handle_automated_follow_up(state, agent_flags, execution_state, tool_args)

                        break

                    tool_name = tool_request.get("name")
                    tool_args = tool_request.get("args", {})

                    turn_status = validate_tool_call(tool_name, tool_args, agent_flags, state)
                    if turn_status == TurnStatus.TRY_AGAIN:
                        continue
                    if turn_status == TurnStatus.END_TURN:
                        break

                    turn_status = handle_literal_ellipsis_anchor(tool_name, tool_args, agent_flags, state)
                    if turn_status == TurnStatus.TRY_AGAIN:
                        continue
                    if turn_status == TurnStatus.END_TURN:
                        break

                    if handle_pre_flight_validation(tool_name, response_content, agent_flags, state, is_truncated):
                        continue

                    content_key = get_content_key(tool_name)

                    turn_status, prepared_tool_args = validate_and_prepare_tool_call(
                        tool_name, tool_args, state, agent_flags, content_key
                    )
                    if turn_status == TurnStatus.END_TURN:
                        break
                    elif turn_status == TurnStatus.TRY_AGAIN:
                        continue

                    print(f"\n⚠️  AGENT REQUESTS EXECUTION: {tool_name}")

                    display_args = format_tool_args_for_display(state, tool_args)
                    target_code = tool_args.get(content_key, '')

                    turn_status = handle_pre_flight_linter_guardrail(tool_name, tool_args, agent_flags, state, target_code)
                    if turn_status == TurnStatus.END_TURN:
                        break
                    elif turn_status == TurnStatus.TRY_AGAIN:
                        continue

                    display_tool_preview(tool_name, tool_args, display_args, target_code)

                    should_break = handle_tool_approval_and_execution(
                        state, execution_state, agent_flags, tool_name, tool_args
                    )
                    if should_break:
                        break

                # potential recovery from misformatted JSONs
                except json.JSONDecodeError as e:
                    turn_status = handle_json_decode_error(state, agent_flags, e)

                    if turn_status == TurnStatus.END_TURN:
                        break

                    continue  # CRITICAL: 'continue' lets the agent retry instantly

                except Exception as e:
                    print(f"\n[Error during generation]: {e}")
                    break

        finally:
            llm, context_window = switch_back_to_primary_model(state, switcher, active_model_key, llm, context_window)

            render_token_footer(state.messages, llm, context_window)

            # Reset test verification tracking for next turn
            if hasattr(agent_flags, 'post_edit_verified_by_tests'):
                agent_flags.post_edit_verified_by_tests = set()

        display_guardrail_tally(state, agent_flags)


if __name__ == "__main__":
    main(state, execution_state)
