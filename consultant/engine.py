import os
import json
import time
import re
from common.guardrail_tools import check_context_guardrail, is_pure_load_request
from common.output_handler import stream_agent_response
from consultant.tool_parser import extract_tool_requests
from consultant.tool_processor import process_tool_requests
from consultant.guardrails.tools import sanitize_response
from consultant.question_retrieval import retrieve_for_question, ENABLE_QUESTION_RETRIEVAL
from consultant.guardrails.progress_governor import ProgressGovernor
from common.context_hygiene_utils import get_tokens_used
from consultant.guardrails.change_verifier import verify_answer_changes, change_problems

LEGACY_ROUND_CAPS = False  # True = old MAX_NO_PROGRESS_ROUNDS / MAX_CONSECUTIVE_READING_TURNS caps
ENABLE_CHANGE_REPAIR = True  # one corrective round when proposed Before/After blocks do not match the files

MAX_ANSWERING_VIOLATIONS_PER_TURN = 3
MAX_CONSECUTIVE_READING_TURNS = 3  # Default consecutive reading turns
READ_TARGETS_CACHE_SIZE = 5        # Max unique targets before forcing answer
# This tends to mainly influence the behavior of the reasoner dealing with more complex tasks when exploring
# during diagnostics - how many times it can read for diagnostics before the guardrail forces the answer.
# MAX_NO_PROGRESS_ROUNDS = 3
MAX_NO_PROGRESS_ROUNDS = 5
MAX_PATH_RECOVERY_ATTEMPTS = 2
READ_TOOLS = {"read_file", "read_symbol"}
LOAD_TOOLS = ("read_file", "read_symbol")


def _basename(req):
    path = str((req.get("args") or {}).get("filepath", "")).replace("\\", "/")
    return os.path.basename(path).lower()


_FILE_NAME = re.compile(
    r"(?<![\w./\\-])((?:[\w.\-]+[/\\])*[\w\-]+(?:\.[\w\-]+)*\.[A-Za-z][A-Za-z0-9]{0,5})(?![\w])"
)


_POLITE_PREFIX = re.compile(
    r"^\s*(?:(?:hey|hi|hello|ok|okay|so)\b[,!.\s]*)?(?:please\b[,\s]*)?"
    r"(?:(?:can|could|would|will)\s+you(?:\s+please)?|i(?:'d|\s+would)\s+like\s+you\s+to"
    r"|i\s+(?:need|want)\s+you\s+to|would\s+you\s+mind)\s+",
    re.I,
)


def _normalize_request(text):
    """'Can you load X into context for me?' -> 'Load X into context' (politeness wrappers removed)."""
    t = _POLITE_PREFIX.sub("", text or "").strip()
    t = re.sub(r"(?:\s*,?\s*please)?(?:\s+for\s+me)?\s*[?.!]*\s*$", "", t, flags=re.I)
    return t[:1].upper() + t[1:] if t else t


def _is_pure_load(text):
    return bool(is_pure_load_request(text) or is_pure_load_request(_normalize_request(text)))


def _named_files(text):
    """File names (base names, as typed) that the user's request mentions. Skips things like 'e.g' and '3.5'."""
    out = []
    for m in _FILE_NAME.findall(text or ""):
        base = os.path.basename(m.replace("\\", "/"))
        if len(base.rsplit(".", 1)[0]) >= 2 and base.lower() not in [o.lower() for o in out]:
            out.append(base)
    return out


def _named_paths(text):
    """File paths exactly as the user typed them (with directories), in order, without duplicates."""
    out, seen = [], set()
    for m in _FILE_NAME.findall(text or ""):
        p = m.replace("\\", "/")
        if p.startswith("./"):
            p = p[2:]
        base = os.path.basename(p)
        if len(base.rsplit(".", 1)[0]) >= 2 and p.lower() not in seen:
            seen.add(p.lower())
            out.append(p)
    return out


def _was_attempted(typed, attempted):
    """True if a read already targeted the typed path: same path, a longer path ending with it, or (for a name
    typed without a directory) any file with that base name."""
    t = typed.replace("\\", "/").lower()
    if t.startswith("./"):
        t = t[2:]
    for a in attempted:
        a = str(a).replace("\\", "/").lower()
        if a == t or a.endswith("/" + t):
            return True
        if "/" not in t and os.path.basename(a) == t:
            return True
    return False


def _resolve_named_path(typed, root):
    """Path to read for a name the user typed: the typed path if it exists; for a name typed without a directory,
    the unique file with that base name in the repo; otherwise the typed path unchanged (it will fail honestly)."""
    from common.tool_definitions import IGNORE_DIRS
    p = typed.replace("\\", "/")
    if p.startswith("./"):
        p = p[2:]
    if os.path.isfile(os.path.join(root, p)):
        return p
    if "/" not in p:
        hits = []
        for r, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d not in IGNORE_DIRS and not d.startswith(".")]
            if p in files:
                hits.append(os.path.relpath(os.path.join(r, p), root).replace("\\", "/"))
        if len(hits) == 1:
            return hits[0]
    return p


def _record_load_round(reqs, succeeded, failed, ok_reqs, ok_labels, failed_reqs, attempted):
    """Books the load requests of one round: what was attempted, what loaded, what failed."""
    for r in reqs:
        if r.get("name") not in LOAD_TOOLS:
            continue
        attempted.append(str((r.get("args") or {}).get("filepath", "")))
        lbl = _format_target_label(r)
        if lbl in succeeded:
            if lbl not in ok_labels:
                ok_labels.add(lbl)
                ok_reqs.append(r)
        elif lbl in failed:
            failed_reqs.append(r)


def _pure_load_report(user_input, ok_reqs, failed_reqs, summarize_fn):
    """Final message of a "load X" turn, built from what actually loaded (not from the last round's requests)."""
    loaded = {_basename(r) for r in ok_reqs}
    missed = [n for n in _named_files(user_input) if n.lower() not in loaded]
    if ok_reqs:
        text = f"Context loaded — {summarize_fn(ok_reqs)} is now available."
        if missed:
            text += " Not found: " + ", ".join(f"`{m}`" for m in missed) + "."
        return text + " What would you like to do next?"
    names = missed or sorted({_basename(r) for r in failed_reqs if _basename(r)})
    if names:
        return ("Failed to load: " + ", ".join(f"`{n}`" for n in names)
                + " (missing file, wrong path, or symbol not found). Check the path and try again.")
    return "Nothing was loaded into context: no file was read. Check the name, or describe the file differently."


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
    # fall back to per-filepath error scanning without blanket-failing siblings.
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

        if matched_err:
            failed.append(label)
        else:
            succeeded.append(label)

    # If a single read request returned an error block with no filepath echo, mark it failed.
    if not failed and not succeeded and has_err_marker and len(read_reqs) == 1:
        failed.append(_format_target_label(read_reqs[0]))

    return succeeded, failed


def _extract_failed_basenames(tool_requests, failed_labels):
    failed_set = set(failed_labels)
    basenames = []
    for req in tool_requests:
        if req.get("name") not in READ_TOOLS:
            continue
        label = _format_target_label(req)
        filepath = (req.get("args") or {}).get("filepath") or ""
        base = os.path.basename(filepath)
        if label in failed_set and base and base not in basenames:
            basenames.append(base)
    return basenames


def _build_path_recovery_hint(state, tool_requests, failed_loads):
    if not failed_loads:
        return "", False

    state.failed_targets.update(failed_loads)
    basenames = _extract_failed_basenames(tool_requests, failed_loads)
    hint_files = ", ".join(f"`{b}`" for b in basenames) if basenames else "the target file"
    failed_list = ", ".join(sorted(state.failed_targets))

    if state.path_recovery_attempts < MAX_PATH_RECOVERY_ATTEMPTS:
        state.path_recovery_attempts += 1
        hint = (
            f"\n\n[Path Recovery {state.path_recovery_attempts}/{MAX_PATH_RECOVERY_ATTEMPTS}]: "
            f"Do NOT retry already-failed paths ({failed_list}). "
            f"Use `search_codebase` or `list_tree` to find the real location of {hint_files}, "
            f"then call `read_file` on the confirmed path."
        )
        return hint, True

    hint = (
        f"\n\n[Path Recovery Exhausted]: Could not resolve {', '.join(failed_loads)} "
        f"after {MAX_PATH_RECOVERY_ATTEMPTS} recovery attempts. Report it as missing/unresolved."
    )
    return hint, False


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


def _repair_message(problems):
    listing = "\n\n".join(problems)
    return (
        "[SYSTEM: the harness compared your proposed changes with the files on disk (nothing was modified) "
        "and found problems:\n\n" + listing + "\n\n"
        "Send ONLY the corrected changes, in the same Change / Before / After format. Copy each Before block "
        "exactly as it appears in the file text already in this conversation, as whole lines, without line "
        "numbers. Do not call tools and do not repeat your explanation.]"
    )


def _emit_message(text, on_message):
    if on_message:
        on_message(text)
    else:
        print(text)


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
    pure_load = _is_pure_load(user_input)
    msg_content = user_input
    if pure_load:
        if is_reasoner and not pure_load and ENABLE_QUESTION_RETRIEVAL:
            try:
                retrieved_block, retrieved_labels = retrieve_for_question(user_input, state)
            except Exception as e:
                retrieved_block, retrieved_labels = "", []
                _emit_message(f"\n⚠️ [Consult] Retrieval skipped: {e}", on_message)
            if retrieved_block:
                msg_content += "\n\n" + retrieved_block
                _emit_message("\n🔎 [Consult] Auto-retrieved candidates for your question: "
                              + ", ".join(retrieved_labels), on_message)

        pure_load_named = _named_files(user_input) if pure_load else []
        pure_load_named_paths = _named_paths(user_input) if pure_load else []
        pure_load_attempted, pure_load_autoloaded = [], False

        msg_content += (
            "\n\n[NOTE: If multiple files or targets are requested above, you MUST issue a "
            "separate <tool_call> for EACH file or target in this single response.]"
        )

    state.messages.append({"role": "user", "content": msg_content})

    real_tool_calls_this_turn = 0
    state.expect_plain_text = False
    state.force_answering_mode = False
    state.answering_violations = 0
    state.last_directive = None
    state.consecutive_reading_turns = 0
    state.no_progress_rounds = 0
    state.empty_answer_retried = False
    state.repair_retried = False
    state.failed_targets = set()
    state.path_recovery_attempts = 0
    pure_load_ok_reqs, pure_load_ok_labels, pure_load_failed_reqs = [], set(), []
    pure_load_nudged, pure_load_searched = False, False
    pure_load_named = _named_files(user_input) if pure_load else []

    governor = ProgressGovernor(state.session_cwd)

    if not hasattr(state, "loaded_targets"):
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

        if state.repair_retried and not is_reasoner:
            stream_kwargs["temperature"] = 0.5  # the coder runs near-greedy and would resend the same text

        if is_reasoner:
            stream_kwargs["repeat_penalty"] = 1.15
            # Experimental for now: reasoner might benefit from a higher temperature - already at 0.1 we see
            # quite a variation in results so a higher temperature might actually introduce good randomness
            stream_kwargs["temperature"] = 0.6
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
                _emit_message(
                    f"\n🛑 [Consult Guardrail] Model attempted tool call(s) in Answering Mode "
                    f"(violation {state.answering_violations}/{MAX_ANSWERING_VIOLATIONS_PER_TURN}). Blocked.",
                    on_message,
                )

                if state.answering_violations >= MAX_ANSWERING_VIOLATIONS_PER_TURN:
                    reminder = state.last_directive or (
                        "Using only the context already retrieved above, answer the original "
                        "question directly."
                    )
                    state.messages.append({
                        "role": "user",
                        "content": (
                            f"{reminder}\n\nDo not call any tools, and do not mention tools, "
                            "rules, states, or these instructions — just give the answer "
                            "as you would to a colleague."
                        ),
                    })
                    _emit_message(
                        "\n💬 [Consult] Forcing plain-text answer after repeated Answering Mode violations.",
                        on_message,
                    )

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
                                _emit_message(
                                    "\n💬 [Consult] Agent finished (forced). Awaiting your next question.",
                                    on_message,
                                )
                    except Exception as e:
                        _emit_message(f"\n[Error during forced generation]: {e}", on_message)
                    break

                reminder = state.last_directive or (
                    "The context you need is already available above in this conversation — "
                    "no need to fetch it again. Please answer the original question now."
                )
                state.messages.append({
                    "role": "user",
                    "content": (
                        f"{reminder}\n\nNo need to fetch anything again — everything needed "
                        "is already above. Answer now, directly and in plain text, without "
                        "mentioning tools, rules, or these instructions."
                    ),
                })
                continue

            perfect_history = "\n".join(
                [f"<tool_call>{json.dumps(req)}</tool_call>" for req in tool_requests]
            )
            state.messages[-1] = {"role": "assistant", "content": perfect_history}
        else:
            visible = re.sub(r"<think>.*?(?:</think>|\Z)", "", response_content, flags=re.DOTALL).strip()
            if not visible and not state.empty_answer_retried:
                state.empty_answer_retried = True
                state.messages.pop()
                state.messages.append({
                    "role": "user",
                    "content": (
                        "Your last reply was empty. Using the context already loaded above, "
                        "answer the original request now in plain text. Do not call tools."
                    ),
                })
                state.expect_plain_text = True
                continue

            if pure_load and not pure_load_ok_reqs and (pure_load_failed_reqs or pure_load_searched or pure_load_named):
                _emit_message(
                    "\n📋 [Consult] "
                    + _pure_load_report(user_input, pure_load_ok_reqs, pure_load_failed_reqs, summarize_loaded_targets),
                    on_message,
                )

            _report_changes(response_content, state, on_message)

            if ENABLE_CHANGE_REPAIR and not state.repair_retried:
                try:
                    problems = change_problems(response_content, state.session_cwd)
                except Exception:
                    problems = []
                if problems:
                    state.repair_retried = True
                    state.expect_plain_text = True
                    _emit_message(
                        "\n🔧 [Consult] Some proposed changes do not match your files; asking the model to "
                        "correct them once.", on_message)
                    state.messages.append({"role": "user", "content": _repair_message(problems)})
                    continue

            _emit_message("\n💬 [Consult] Agent finished. Awaiting your next question.", on_message)
            break

        calls_before = real_tool_calls_this_turn
        combined_results, real_tool_calls_this_turn = process_tool_requests(
            state, response_content, tool_requests, real_tool_calls_this_turn,
            approval_callback=approval_callback
        )
        executed_new = real_tool_calls_this_turn > calls_before

        succeeded_loads, failed_loads = _partition_load_results(tool_requests, combined_results)
        has_read_calls = any(r.get("name") in READ_TOOLS for r in tool_requests)
        had_successful_read = bool(succeeded_loads) or (has_read_calls and not failed_loads and executed_new)

        if executed_new and (had_successful_read or not has_read_calls):
            state.no_progress_rounds = 0
        else:
            state.no_progress_rounds += 1

        governor.observe(tool_requests, executed_new, succeeded_loads, failed_loads)

        recovery_hint, can_retry_path = _build_path_recovery_hint(state, tool_requests, failed_loads)

        if combined_results.strip():
            if pure_load:
                if any(r.get("name") == "search_codebase" for r in tool_requests):
                    pure_load_searched = True
                _record_load_round(tool_requests, succeeded_loads, failed_loads, pure_load_ok_reqs,
                                   pure_load_ok_labels, pure_load_failed_reqs, pure_load_attempted)

                state.messages.append({
                    "role": "user",
                    "content": f"Tool Execution Results:\n{combined_results.strip()}{recovery_hint}",
                })

                # A search round that loaded nothing is not a finished load: give the model one chance to act
                # on the results (existing path recovery handles failed reads)
                remaining = [p for p in pure_load_named_paths if not _was_attempted(p, pure_load_attempted)]
                if (remaining and not pure_load_autoloaded
                        and real_tool_calls_this_turn < state.max_tool_calls_per_turn):
                    pure_load_autoloaded = True
                    auto_reqs = [
                        {"name": "read_file",
                         "args": {"filepath": _resolve_named_path(p, state.session_cwd),
                                  "start_line": 1, "max_lines": -1}}
                        for p in remaining
                    ]
                    _emit_message("\n📥 [Consult] Loading the other files you named: "
                                  + ", ".join(r["args"]["filepath"] for r in auto_reqs), on_message)
                    state.messages.append({
                        "role": "assistant",
                        "content": "\n".join(f"<tool_call>{json.dumps(r)}</tool_call>" for r in auto_reqs),
                    })
                    auto_results, real_tool_calls_this_turn = process_tool_requests(
                        state, "", auto_reqs, real_tool_calls_this_turn, approval_callback=approval_callback)
                    auto_ok, auto_failed = _partition_load_results(auto_reqs, auto_results)
                    _record_load_round(auto_reqs, auto_ok, auto_failed, pure_load_ok_reqs,
                                       pure_load_ok_labels, pure_load_failed_reqs, pure_load_attempted)
                    state.messages.append({"role": "user",
                                           "content": f"Tool Execution Results:\n{auto_results.strip()}"})

                discovery_round = not any(r.get("name") in LOAD_TOOLS for r in tool_requests)
                if (discovery_round and not pure_load_ok_reqs and not pure_load_nudged
                        and (pure_load_named or pure_load_searched)
                        and real_tool_calls_this_turn < state.max_tool_calls_per_turn):
                    pure_load_nudged = True
                    state.messages[-1]["content"] += (
                        "\n\n[Nothing has been loaded yet. If the results above show the file the user asked for, "
                        "load it now with read_file using the exact path shown. Otherwise reply in plain text "
                        "that it was not found. Do not substitute a different file.]"
                    )
                    _emit_message("\n🔎 [Consult] Nothing loaded yet; checking the search results.", on_message)
                    continue

                if failed_loads and can_retry_path and real_tool_calls_this_turn < state.max_tool_calls_per_turn:
                    _emit_message(
                        f"\n🔎 [Consult] Path miss on {', '.join(failed_loads)}; retrying discovery/load "
                        f"({state.path_recovery_attempts}/{MAX_PATH_RECOVERY_ATTEMPTS}).",
                        on_message,
                    )
                    continue

                if not (pure_load_ok_reqs or pure_load_failed_reqs or pure_load_searched or pure_load_named):
                    # e.g. "load the directory listing": no file was involved, the old summary is correct
                    synthesized_answer = (
                        f"Context loaded — {summarize_loaded_targets(tool_requests)} is now available. "
                        f"What would you like to do next?"
                    )
                else:
                    synthesized_answer = _pure_load_report(
                        user_input, pure_load_ok_reqs, pure_load_failed_reqs, summarize_loaded_targets)

                if on_chunk:
                    on_chunk(synthesized_answer)
                else:
                    print(f"\n[Agent]: {synthesized_answer}")

                state.messages.append({"role": "assistant", "content": synthesized_answer})
                state.expect_plain_text = False
                state.answering_violations = 0
                state.last_directive = None
                break

            read_targets_added_this_turn = set()
            for req in tool_requests:
                name = req.get("name")
                filepath = (req.get("args") or {}).get("filepath")
                if name == "read_file" and filepath:
                    label = _format_target_label(req)
                    if label not in failed_loads and filepath not in state.loaded_targets:
                        read_targets_added_this_turn.add(filepath)

            norm_loaded = {os.path.abspath(p) for p in state.loaded_targets}
            norm_turn = {os.path.abspath(p) for p in read_targets_added_this_turn}
            new_files = norm_turn - norm_loaded
            if new_files and executed_new:
                state.consecutive_reading_turns += 1
            elif norm_turn and executed_new:
                state.no_progress_rounds += 1
                if not getattr(state, "cross_file_nudged", False):
                    state.cross_file_nudged = True
                    state.messages.append({
                        "role": "user",
                        "content": (
                            "[Hint]: You already read this file. Before concluding, check "
                            "related modules, definitions, or callers with list_tree, "
                            "search_codebase, find_usages, or show_calls."
                        ),
                    })

            hit_repeat_cap = getattr(state, "force_answering_mode",
                                     False)  # set by tool_processor: same full read repeated
            governor_note = None
            force_reason = None
            if LEGACY_ROUND_CAPS:
                hit_reading_cap = (
                        bool(read_targets_added_this_turn)
                        and executed_new
                        and state.consecutive_reading_turns >= MAX_CONSECUTIVE_READING_TURNS
                )
                hit_no_progress = state.no_progress_rounds >= MAX_NO_PROGRESS_ROUNDS
                if hit_repeat_cap or hit_reading_cap or hit_no_progress:
                    force_reason = "no new information is being retrieved"
            else:
                # this round's results are not in the history yet: add a rough size estimate (~3 chars per token)
                tokens_used = get_tokens_used(state.messages, llm) + len(combined_results) // 3
                gov_force, gov_reason, governor_note = governor.decide(tokens_used, context_window)
                if hit_repeat_cap:
                    force_reason = "the same content keeps being re-read"
                elif gov_force:
                    force_reason = gov_reason

            if force_reason:
                state.force_answering_mode = False
                _emit_message(
                    f"\n🛑 [Consult Guardrail] Stopping exploration: {force_reason}. Forcing answer.",
                    on_message,
                )

                directive = (
                    f"[SYSTEM DIRECTIVE: Stop gathering information ({force_reason}). Fulfill the user's "
                    f'explicit request now: "{user_input}". Provide the complete solution or answer directly. '
                    f"DO NOT output any tool calls.]"
                )
                state.messages.append({
                    "role": "user",
                    "content": f"Tool Execution Results:\n{combined_results.strip()}{recovery_hint}\n\n{directive}",
                })
                state.expect_plain_text = True
                state.last_directive = directive
                continue

            if hasattr(state, "loaded_targets"):
                state.loaded_targets.update(read_targets_added_this_turn)

            results_payload = f"Tool Execution Results:\n{combined_results.strip()}"
            if recovery_hint:
                results_payload += recovery_hint
            elif failed_loads and not state.expect_plain_text:
                results_payload += (
                    f"\n\n[Load Feedback]: Failed targets: {', '.join(failed_loads)}. "
                    f"Confirm exact paths with list_tree or search_codebase, or check symbols with list_symbols before retrying."
                )
            if governor_note:
                results_payload += "\n\n" + governor_note
            state.messages.append({"role": "user", "content": results_payload})
        else:
            state.messages.append({
                "role": "user",
                "content": "Tool Execution Results:\n(no output was produced; the tool call was skipped or empty)",
            })

        if real_tool_calls_this_turn >= state.max_tool_calls_per_turn:
            state.messages.append({
                "role": "user",
                "content": "Tool limit reached for this turn. Provide your final answer in plain text based on the retrieved context.",
            })
            state.expect_plain_text = True
