import os
from common.execute_tool import execute_tool
from common.display_tools import format_tool_args_for_display
from common.tool_definitions import call_digest
from consultant.tools.import_map import local_import_map


class ToolProcessingConfig:
    """Common configuration object for the consultant's engine and its settings."""
    # Enables appending a "where are the imported names defined" block to full reads of .py files
    ENABLE_IMPORT_MAP: bool = True
    MAX_REPEAT_CACHE_HITS: int = 2
    ENABLE_CALL_DIGEST = False          # Experimental: appends call sites to full .py reads in think mode


# Must match the tool names actually defined in build_consultant_system_prompt().
# Anything outside this set is a hallucinated tool (e.g. "load_file") and gets
# rejected the same way forbidden_tools are, rather than reaching execute_tool.
KNOWN_TOOLS = frozenset({
    "list_tree", "search_codebase", "read_file", "read_symbol",
    "find_usages", "show_calls", "run_cmd",
})


def _file_mtime_ns(filepath: str):
    try:
        return os.stat(filepath).st_mtime_ns
    except OSError:
        return None


def process_tool_requests(state, response_content, tool_requests, real_tool_calls_this_turn, compact_cache_hits=False, approval_callback=None):
    combined_results = ""

    if not hasattr(state, "repeat_cache_hits"):
        state.repeat_cache_hits = {}
    if not hasattr(state, "read_file_mtimes"):
        state.read_file_mtimes = {}

    for tool_request in tool_requests:
        tool_name = tool_request.get("name")
        tool_args = dict(tool_request.get("args", {}) or {})

        if tool_name in state.forbidden_tools:
            print(f"🛑 [Consult Guardrail] Blocked disallowed tool `{tool_name}`.")
            combined_results += f"System Alert: Tool `{tool_name}` is strictly disabled.\n\n"
            continue

        if tool_name not in KNOWN_TOOLS:
            print(f"🛑 [Consult Guardrail] Blocked unknown tool `{tool_name}` (not a real tool).")
            combined_results += (
                f"System Alert: `{tool_name}` is not a valid tool. "
                f"Valid tools are: {', '.join(sorted(KNOWN_TOOLS))}.\n\n"
            )
            continue

        if tool_name in ("read_file", "run_cmd") and "<payload>" in response_content:
            combined_results += f"System Alert: `{tool_name}` does NOT accept <payload> blocks.\n\n"
            continue

        for key in ["filepath", "dir_path"]:
            if key in tool_args and not os.path.isabs(tool_args[key]):
                tool_args[key] = os.path.abspath(os.path.join(state.session_cwd, tool_args[key]))

        cache_key = None
        filepath = tool_args.get("filepath")
        if tool_name in ("read_file", "read_symbol"):
            cache_key = (
                tool_name, filepath, tool_args.get("symbol_name"),
                tool_args.get("start_line"), tool_args.get("max_lines")
            )

            # Allow re-reading if the file was modified on disk since the last read
            current_mtime = _file_mtime_ns(filepath) if filepath else None
            previous_mtime = state.read_file_mtimes.get(filepath)
            file_modified = (
                current_mtime is not None
                and previous_mtime is not None
                and current_mtime != previous_mtime
            )

            if file_modified:
                state.repeat_cache_hits[cache_key] = 0
                state.consult_read_cache.pop(cache_key, None)

            if tool_name == "read_file" and filepath and cache_key not in state.consult_read_cache and not file_modified:
                full_key = next((k for k in state.consult_read_cache
                                 if k[0] == "read_file" and k[1] == filepath
                                 and k[4] == -1 and k[3] in (None, 1)), None)
                if full_key:
                    start = int(tool_args.get("start_line") or 1)
                    n = int(tool_args.get("max_lines", 75))
                    stop = start + n if n > 0 else 10 ** 9
                    picked = [l for l in state.consult_read_cache[full_key].splitlines()
                              if l[:5].strip().isdigit() and start <= int(l[:5]) < stop]
                    slice_hits = state.repeat_cache_hits.get(full_key, 0) + 1
                    state.repeat_cache_hits[full_key] = slice_hits
                    nudge = ""
                    if not getattr(state, "cross_file_nudged", False):
                        state.cross_file_nudged = True
                        nudge = (
                            "\n[Hint]: This file is already in context. Check other modules, "
                            "definitions, or callers with list_tree, search_codebase, "
                            "find_usages, or show_calls."
                        )
                    combined_results += (f"Result for read_file (served from the copy already in context):\n"
                                         f"--- File: {filepath} | from line {start} ---\n" + "\n".join(
                        picked) + nudge + "\n\n")
                    continue

            if cache_key in state.consult_read_cache and not file_modified:
                hits = state.repeat_cache_hits.get(cache_key, 0) + 1
                state.repeat_cache_hits[cache_key] = hits

                # Stop unchanged repeat-read loops and transition to answering mode
                if hits > ToolProcessingConfig.MAX_REPEAT_CACHE_HITS:
                    state.force_answering_mode = True
                    combined_results += (
                        f"System Notice: `{filepath}` was already loaded above and has not changed. "
                        f"Do not call `{tool_name}` again; answer using the context already provided.\n\n"
                    )
                    continue

                if hits == 1:
                    combined_results += (f"Result for {tool_name}:\n[Note: Content already loaded in context history]\n"
                                         f"{state.consult_read_cache[cache_key]}\n\n")
                else:
                    nudge = (
                        " Check other modules, definitions, or callers with list_tree, "
                        "search_codebase, find_usages, or show_calls."
                        if not getattr(state, "cross_file_nudged", False) else ""
                    )
                    state.cross_file_nudged = True
                    combined_results += (f"Note: {tool_name} for {filepath} was already loaded earlier in this "
                                         f"conversation and has not changed. Use the copy above; do not read it again."
                                         f"{nudge}\n\n")
                continue

        if real_tool_calls_this_turn >= state.max_tool_calls_per_turn:
            print("\n💬 [Consult] Tool call budget reached. Skipping remaining queued tools.")
            break

        display_args = format_tool_args_for_display(state, tool_args)

        # === Handle Approval via GUI callback or CLI input ===
        if approval_callback is not None:
            approval, feedback = approval_callback(tool_name, display_args)
        else:
            print(f"\n⚠️  CONSULTANT REQUESTS EXECUTION: {tool_name}")
            print(f"Arguments (relative): {display_args}")
            approval = input("Allow this action? (y/n/edit): ").strip().lower()
            feedback = input('Feedback: ') if approval == 'edit' else ''

        if approval == 'y':
            if tool_name == "search_codebase":
                tool_args["_root"] = state.session_cwd

            tool_result, tool_reinforcement, _ = execute_tool(tool_name, tool_args, is_split_mode=False)

            if (ToolProcessingConfig.ENABLE_IMPORT_MAP and tool_name == "read_file"
                    and str(tool_args.get("max_lines")) == "-1"
                    and str(tool_args.get("filepath", "")).endswith(".py")
                    and not str(tool_result).startswith("Error")
                    and "[LOAD_STATUS: FAIL" not in str(tool_result)[:60]):
                import_block = local_import_map(tool_args["filepath"], state.session_cwd)
                if import_block:
                    tool_result = f"{tool_result}\n\n{import_block}"

            if ToolProcessingConfig.ENABLE_CALL_DIGEST and (tool_name == "read_file" and state.active_mode == "think"
                    and str(tool_args.get("max_lines")) == "-1"
                    and str(tool_args.get("filepath", "")).endswith(".py")
                    and not tool_result.startswith("Error")):
                digest = call_digest(tool_args["filepath"], state.session_cwd)
                if digest:
                    tool_result += "\n\n" + digest

            real_tool_calls_this_turn += 1
            print(f"⚙️  Tool execution finished.") if approval_callback is None else None

            if cache_key:
                state.consult_read_cache[cache_key] = tool_result
                state.repeat_cache_hits[cache_key] = 0
                current_mtime = _file_mtime_ns(filepath) if filepath else None
                if filepath and current_mtime is not None:
                    state.read_file_mtimes[filepath] = current_mtime

            combined_results += f"Result for {tool_name}:\n{tool_result}{tool_reinforcement}\n\n"

        elif approval == 'edit':
            combined_results += f"User denied {tool_name}. Feedback: {feedback}\n\n"
        else:
            combined_results += f"User denied permission for {tool_name}.\n\n"

    return combined_results, real_tool_calls_this_turn
