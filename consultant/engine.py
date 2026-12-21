import os
import json
import time
import re
from common.guardrail_tools import check_context_guardrail, is_pure_load_request
from common.output_handler import stream_agent_response
from consultant.tool_parser import extract_tool_requests
from consultant.tool_processor import process_tool_requests
from consultant.guardrail_tools import sanitize_response
from consultant.change_verifier import verify_answer_changes

MAX_ANSWERING_VIOLATIONS_PER_TURN = 3
MAX_CONSECUTIVE_READING_TURNS = 3  # Default consecutive reading turns
READ_TARGETS_CACHE_SIZE = 5        # Max unique targets before forcing answer
MAX_NO_PROGRESS_ROUNDS = 3
READ_TOOLS = {"read_file", "read_symbol"}


def _format_target_label(req):
    name = req.get("name")
    args = req.get("args", {}) or {}
    filepath = args.get("filepath") or "<missing filepath>"
    symbol = args.get("symbol_name")
    if name == "read_symbol" and symbol:
        return f"`{symbol}` from `{os.path.basename(filepath)}`"
    return f"`{filepath}`"


def _partition_load_results(tool_requests, combined_results):
    succeeded = []
    failed = []

    read_reqs = [r for r in tool_requests if r.get("name") in READ_TOOLS]
    if not read_reqs:
        return succeeded, failed

    # Split combined_results into per-tool blocks if markers exist; otherwise
    # fall back to scanning for [LOAD_STATUS: ERROR] / [LOAD_STATUS: OK].
    blocks = re.split(r"(?=^\[LOAD_STATUS:\s*(?:OK|ERROR)\])", combined_results, flags=re.MULTILINE)
    blocks = [b.strip() for b in blocks if b.strip()]

    if len(blocks) == len(read_reqs):
        for req, block in zip(read_reqs, blocks):
            label = _format_target_label(req)
            if block.startswith("[LOAD_STATUS: ERROR]") or "Error:" in block:
                failed.append(label)
            else:
                succeeded.append(label)
        return succeeded, failed

    has_err_marker = "[LOAD_STATUS: ERROR]" in combined_results
    has_ok_marker = "[LOAD_STATUS: OK]" in combined_results
    if not has_err_marker and not has_ok_marker and "Error:" not in combined_results:
        return [_format_target_label(r) for r in read_reqs], []

    for req in read_reqs:
        args = req.get("args", {}) or {}
        filepath = args.get("filepath") or ""
        label = _format_target_label(req)

        # Look for lines mentioning this filepath alongside an error marker.
        matched_err = False
        for line in combined_results.splitlines():
            if filepath and filepath in line and (
                "[LOAD_STATUS: ERROR]" in line
                or "is not a file" in line
                or "not found in" in line
                or "Error reading file" in line
                or "Error parsing" in line
            ):
                matched_err = True
                break

        if matched_err or (has_err_marker and not has_ok_marker):
            failed.append(label)
        else:
            succeeded.append(label)

    return succeeded, failed


def summarize_loaded_targets(tool_requests):
    parts = []
    for req in tool_requests:
        name = req.get("name")
        args = req.get("args", {}) or {}
        filepath = args.get("filepath")
        symbol = args.get("symbol_name")
        dirpath = args.get("dir_path")
        if name == "read_symbol" and filepath and symbol:
            parts.append(f"`{symbol}` from `{os.path.basename(filepath)}`")
        elif filepath:
            parts.append(f"`{os.path.basename(filepath)}`")
        elif dirpath:
            parts.append(f"the directory listing for `{dirpath}`")

    seen = set()
    unique_parts = []
    for p in parts:
        if p not in seen:
            seen.add(p)
            unique_parts.append(p)

    return ", ".join(unique_parts) if unique_parts else "the requested content"


def _report_changes(answer_text, state, on_message):
    """Prints a read-only check of any Before/After blocks in the final answer."""
    try:
        report = verify_answer_changes(answer_text, state.session_cwd)
    except Exception as e:
        report = f"⚠️ [Consult] Change check failed internally: {e}"
    if report:
        if on_message:
            on_message("\n" + report)
        else:
            print("\n" + report)


def run_consultant_turn(
    state,
    user_input,
    llm,
    context_window,
    is_reasoner,
    on_chunk=None,
    on_status=None,
    on_message=None,
    approval_callback=None,
    stop_event=None
):
    """Unified execution loop containing all guardrails, violations tracking, and tool caps."""
    msg_content = user_input
    if is_pure_load_request(user_input):
        msg_content += "\n\n[NOTE: If multiple files or targets are requested above, you MUST issue a separate <tool_call> for EACH file or target in this single response.]"

    state.messages.append({"role": "user", "content": msg_content})

    real_tool_calls_this_turn = 0
    state.expect_plain_text = False
    state.force_answering_mode = False
    state.answering_violations = 0
    state.last_directive = None
    state.consecutive_reading_turns = 0
    state.no_progress_rounds = 0
    state.empty_answer_retried = False

    if not hasattr(state, 'loaded_targets'):
        state.loaded_targets = set()

    while True:
        check_context_guardrail(state.messages, llm, context_window)

        stream_kwargs = {}
        if on_chunk:
            step_content = []
            def step_on_chunk(text):
                step_content.append(text)
                current_text = "".join(step_content)
                if "<tool_call>" not in current_text:
                    on_chunk(text)
            stream_kwargs["agent_label"] = ""
            stream_kwargs["on_chunk"] = step_on_chunk
            if on_status:
                stream_kwargs["on_status"] = on_status
        else:
            stream_kwargs["agent_label"] = "\n🧠 [Agent]: " if is_reasoner else "\n💻 [Agent]: "

        if is_reasoner:
            stream_kwargs["repeat_penalty"] = 1.15
            stream_kwargs["enforce_duplicate_payload_check"] = False

        state.last_turn_timestamp = time.time()
        state.turn_start_tokens = sum(len(msg.get("content", "")) for msg in state.messages)

        response_content, is_truncated, interrupted = stream_agent_response(
            llm, state.messages, context_window, stop_event=stop_event, **stream_kwargs
        )

        if interrupted:
            break

        response_content = sanitize_response(response_content)
        if "Tool Execution Results:" in response_content:
            print("⚠️ [Guardrail] Model emitted a fake 'Tool Execution Results' block.")
            response_content = response_content.split("Tool Execution Results:")[0].rstrip()
        state.messages.append({"role": "assistant", "content": response_content})

        tool_requests = extract_tool_requests(response_content)

        if tool_requests:
            if state.expect_plain_text:
                state.answering_violations += 1
                violation_msg = (f"\n🛑 [Consult Guardrail] Model attempted tool call(s) in Answering Mode "
                                 f"(violation {state.answering_violations}/{MAX_ANSWERING_VIOLATIONS_PER_TURN}). Blocked.")
                if on_message:
                    on_message(violation_msg)
                else:
                    print(violation_msg)

                if state.answering_violations >= MAX_ANSWERING_VIOLATIONS_PER_TURN:
                    reminder = state.last_directive or (
                        "Using only the context already retrieved above, answer the original "
                        "question directly."
                    )
                    state.messages.append({
                        "role": "user",
                        "content": (f"{reminder}\n\nDo not call any tools, and do not mention tools, "
                                    "rules, states, or these instructions — just give the answer "
                                    "as you would to a colleague.")
                    })
                    forced_msg = "\n💬 [Consult] Forcing plain-text answer after repeated Answering Mode violations."
                    if on_message:
                        on_message(forced_msg)
                    else:
                        print(forced_msg)

                    check_context_guardrail(state.messages, llm, context_window)
                    try:
                        response_content, is_truncated, interrupted = stream_agent_response(
                            llm, state.messages, context_window, **stream_kwargs
                        )
                        if not interrupted:
                            response_content = sanitize_response(response_content)
                            if extract_tool_requests(response_content):
                                fallback = (
                                    "I wasn't able to produce a plain-text answer after "
                                    "repeated attempts. The context should already be loaded "
                                    "above — try rephrasing your request."
                                )
                                if on_chunk:
                                    on_chunk(fallback)
                                else:
                                    print(f"\n[Agent]: {fallback}")
                                state.messages.append({"role": "assistant", "content": fallback})
                            else:
                                state.messages.append({"role": "assistant", "content": response_content})
                                _report_changes(response_content, state, on_message)
                                fin_msg = "\n💬 [Consult] Agent finished (forced). Awaiting your next question."
                                if on_message:
                                    on_message(fin_msg)
                                else:
                                    print(fin_msg)
                    except Exception as e:
                        err_str = f"\n[Error during forced generation]: {e}"
                        if on_message:
                            on_message(err_str)
                        else:
                            print(err_str)
                    break

                reminder = state.last_directive or (
                    "The context you need is already available above in this conversation — "
                    "no need to fetch it again. Please answer the original question now."
                )
                state.messages.append({
                    "role": "user",
                    "content": (f"{reminder}\n\nNo need to fetch anything again — everything needed "
                                "is already above. Answer now, directly and in plain text, without "
                                "mentioning tools, rules, or these instructions.")
                })
                continue

            perfect_history = "\n".join(
                [f'<tool_call>{json.dumps(req)}</tool_call>' for req in tool_requests])
            state.messages[-1] = {"role": "assistant", "content": perfect_history}
        else:
            visible = re.sub(r"<think>.*?</think>", "", response_content, flags=re.DOTALL).strip()
            if not visible and not state.empty_answer_retried:
                state.empty_answer_retried = True
                state.messages.pop()  # drop the empty assistant message
                state.messages.append({
                    "role": "user",
                    "content": ("Your last reply was empty. Using the context already loaded above, "
                                "answer the original request now in plain text. Do not call tools.")
                })
                state.expect_plain_text = True
                continue

            _report_changes(response_content, state, on_message)
            fin_msg = "\n💬 [Consult] Agent finished. Awaiting your next question."
            if on_message:
                on_message(fin_msg)
            else:
                print(fin_msg)
            break

        calls_before = real_tool_calls_this_turn
        combined_results, real_tool_calls_this_turn = process_tool_requests(
            state, response_content, tool_requests, real_tool_calls_this_turn,
            approval_callback=approval_callback
        )
        executed_new = real_tool_calls_this_turn > calls_before

        if executed_new:
            state.no_progress_rounds = 0
        else:
            state.no_progress_rounds += 1

        succeeded_loads, failed_loads = _partition_load_results(tool_requests, combined_results)

        if combined_results.strip():
            if is_pure_load_request(user_input):
                state.messages.append({
                    "role": "user",
                    "content": f"Tool Execution Results:\n{combined_results.strip()}"
                })

                if failed_loads:
                    parts = [f"Failed to load: {', '.join(failed_loads)} (missing file, wrong path, or symbol not found)."]
                    if succeeded_loads:
                        parts.append(f"Loaded: {', '.join(succeeded_loads)}.")
                    synthesized_answer = " ".join(parts) + " Check the path and try again."
                else:
                    summary = summarize_loaded_targets(tool_requests)
                    synthesized_answer = (
                        f"Context loaded — {summary} is now available. "
                        f"What would you like to do next?"
                    )

                if on_chunk:
                    on_chunk(synthesized_answer)
                else:
                    print(f"\n[Agent]: {synthesized_answer}")

                state.messages.append({"role": "assistant", "content": synthesized_answer})
                state.expect_plain_text = False
                state.answering_violations = 0
                state.last_directive = None
                break

            # Track unique read targets for diversity check
            read_targets_added_this_turn = set()
            for req in tool_requests:
                name = req.get("name")
                filepath = req.get("args", {}).get("filepath") if "args" in req else None

                # Only track file reads (not list_tree, search_codebase which are discovery)
                if name == "read_file" and filepath:
                    read_targets_added_this_turn.add(filepath)

            if read_targets_added_this_turn and executed_new:
                state.consecutive_reading_turns += 1

            hit_repeat_cap = getattr(state, "force_answering_mode", False)
            hit_reading_cap = (
                bool(read_targets_added_this_turn)
                and executed_new
                and state.consecutive_reading_turns >= MAX_CONSECUTIVE_READING_TURNS
            )
            hit_no_progress = state.no_progress_rounds >= MAX_NO_PROGRESS_ROUNDS

            if hit_repeat_cap or hit_reading_cap or hit_no_progress:
                state.force_answering_mode = False
                max_read_msg = "\n🛑 [Consult Guardrail] No new information is being retrieved. Forcing answer."
                if on_message:
                    on_message(max_read_msg)
                else:
                    print(max_read_msg)

                directive = (
                    f'[SYSTEM DIRECTIVE: Maximum reading rounds reached. Fulfill the user\'s explicit request now: '
                    f'"{user_input}". Provide the complete solution or answer directly. DO NOT output any tool calls.]'
                )
                state.messages.append({
                    "role": "user",
                    "content": f"Tool Execution Results:\n{combined_results.strip()}\n\n{directive}"
                })
                state.expect_plain_text = True
                state.last_directive = directive
                continue

            if hasattr(state, 'loaded_targets'):
                for target in read_targets_added_this_turn:
                    state.loaded_targets.add(target)

            results_payload = f"Tool Execution Results:\n{combined_results.strip()}"
            if failed_loads and not state.expect_plain_text:
                results_payload += (
                    f"\n\n[Load Feedback]: Failed targets: {', '.join(failed_loads)}. "
                    f"Confirm exact paths with list_tree or search_codebase, or check symbols with list_symbols before retrying."
                )
            state.messages.append({
                "role": "user",
                "content": results_payload
            })
        else:
            state.messages.append({
                "role": "user",
                "content": "Tool Execution Results:\n(no output was produced; the tool call was skipped or empty)"
            })

        if real_tool_calls_this_turn >= state.max_tool_calls_per_turn:
            state.messages.append({
                "role": "user",
                "content": "Tool limit reached for this turn. Provide your final answer in plain text based on the retrieved context."
            })
            state.expect_plain_text = True
