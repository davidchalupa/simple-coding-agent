import os
import subprocess
import ast
import re
import difflib

from pathlib import Path


LOAD_STATUS_OK = "[LOAD_STATUS: OK]"
LOAD_STATUS_ERR = "[LOAD_STATUS: ERROR]"

def read_file(filepath, start_line=1, max_lines=100):
    """Reads a file with strict pagination to prevent context window exhaustion.
    Output includes 1-indexed line numbers and a machine-checkable load status
    prefix so callers can distinguish missing/bad paths from loaded content."""
    try:
        if not os.path.isfile(filepath):
            return (
                f"{LOAD_STATUS_ERR} Error: '{filepath}' is not a file or does not exist. "
                f"Verify the path with list_tree or search_codebase before retrying."
            )

        with open(filepath, "r", encoding="utf-8") as f:
            lines = f.readlines()

        total_lines = len(lines)
        start_idx = max(0, int(start_line) - 1)

        max_lines_int = int(max_lines)
        if max_lines_int == -1:
            end_idx = total_lines
        else:
            end_idx = min(total_lines, start_idx + max(1, max_lines_int))

        selected_lines = lines[start_idx:end_idx]
        numbered_lines = [
            f"{start_idx + i + 1:5d}\t{line.rstrip(chr(10))}"
            for i, line in enumerate(selected_lines)
        ]
        content = "\n".join(numbered_lines)

        if total_lines > end_idx:
            content += (
                f"\n\n... [TRUNCATED: Lines {end_idx + 1} to {total_lines} remain. "
                f"Use read_file with start_line={end_idx + 1} if needed] ..."
            )

        header = (
            f"{LOAD_STATUS_OK} --- File: {filepath} | "
            f"Lines {start_idx + 1}-{end_idx} of {total_lines} ---\n"
        )

        return header + content
    except Exception as e:
        return (
            f"{LOAD_STATUS_ERR} Error reading file '{filepath}': {e}. "
            f"Verify the path or permissions before retrying."
        )


def write_file(filepath, content):
    """Creates or completely overwrites a file."""
    try:
        if not content.strip():
            return "Error: Refused to write an empty file. If you meant to stop, just announce completion."
        os.makedirs(os.path.dirname(filepath), exist_ok=True) if os.path.dirname(filepath) else None
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        return f"Successfully wrote to {filepath}"
    except Exception as e:
        return f"Error writing file: {e}"


def append_file(filepath, content):
    """Appends content to the end of an existing file. Perfect for building large files safely."""
    try:
        if not content.strip():
            return "Error: Refused to append empty whitespace. If the file is complete, announce completion and stop."
        if not os.path.exists(filepath):
            return f"Error: File '{filepath}' does not exist. Use write_file to initialize it first."

        first_real_line = next((l for l in content.splitlines() if l.strip()), "")
        if re.match(r'^\s+(return|break|continue|yield)\b', first_real_line):
            return (
                "Error: Refused to append. This content starts with an indented "
                f"'{first_real_line.strip().split()[0]}' statement, which would be invalid outside a "
                "function body at the end of the file. If you need to modify an existing function, use "
                "replace_lines (with read_symbol to get exact line numbers) instead of append_file."
            )

        with open(filepath, 'a', encoding='utf-8') as f:
            f.write(content)
        return f"Successfully appended content to {filepath}"
    except Exception as e:
        return f"Error appending to file: {e}"


# def patch_file(filepath, search_text, replace_text):
#     """Surgically replaces a specific block of text inside a file."""
#     try:
#         if not os.path.exists(filepath):
#             return f"Error: File '{filepath}' does not exist."
#
#         with open(filepath, 'r', encoding='utf-8') as f:
#             content = f.read()
#
#         if search_text not in content:
#             return "Error: The exact 'search_text' block was not found in the file. Patch failed."
#
#         updated_content = content.replace(search_text, replace_text, 1)  # Only replace first match for safety
#
#         with open(filepath, 'w', encoding='utf-8') as f:
#             f.write(updated_content)
#
#         return f"Successfully patched {filepath}."
#     except Exception as e:
#         return f"Error patching file: {e}"


def run_cmd(command, max_chars=3000):
    """
    Catching the output for maximum max_chars at the tail - more likely to contain important info.
    Returns an informative message and a timeout flag.
    """
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=30  # Increased slightly for multi-step test suites
        )

        output = result.stdout or ""
        if result.stderr:
            output += f"\n\n--- STDERR ---\n{result.stderr}"

        output = output.strip()

        # Smart Head/Tail Truncation
        if len(output) > max_chars:
            head_len = 500
            tail_len = max_chars - head_len
            omitted = len(output) - max_chars

            head = output[:head_len]
            tail = output[-tail_len:]

            output = f"{head}\n\n... [TRUNCATED {omitted} CHARS — HEAD & TAIL SHOWN] ...\n\n{tail}"

        return output if output else "Command completed with no output.", False

    except subprocess.TimeoutExpired:
        return "Error: Command timed out after 30 seconds.", True
    except Exception as e:
        return f"Error executing command: {e}", False


def extract_code_blocks(source_filepath, target_filepath, block_names, wrap_in_class=None):
    """
    Deterministically extracts exact source code blocks from the source file
    and writes them to the target file, including global imports.
    """
    import os
    import ast
    import textwrap

    try:
        with open(source_filepath, 'r', encoding='utf-8') as f:
            source = f.read()

        tree = ast.parse(source)

        # 1. Grab all global imports from the original file
        imports = []
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                segment = ast.get_source_segment(source, node)
                if segment:
                    imports.append(segment)

        # 2. Extract and dedent requested blocks
        extracted_blocks = []
        found_blocks = 0
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name in block_names:
                    segment = ast.get_source_segment(source, node)
                    if segment:
                        # Strip original class/nested indentation
                        dedented_segment = textwrap.dedent(segment)

                        if wrap_in_class and not isinstance(node, ast.ClassDef):
                            # Indent 4 spaces under the new class header
                            indented_lines = ["    " + line if line.strip() else line
                                              for line in dedented_segment.splitlines()]
                            dedented_segment = "\n".join(indented_lines)

                        extracted_blocks.append(dedented_segment)
                        found_blocks += 1

        if found_blocks == 0:
            return f"Error: None of the requested blocks ({block_names}) were found."

        # 3. Format target file content
        content_parts = []
        is_same_file = os.path.abspath(source_filepath) == os.path.abspath(target_filepath)
        is_new_file = not os.path.exists(target_filepath) or is_same_file

        if is_new_file and imports:
            content_parts.append("\n".join(imports))

        if wrap_in_class:
            class_body = "\n\n".join(extracted_blocks)
            content_parts.append(f"class {wrap_in_class}:\n{class_body}")
        else:
            content_parts.append("\n\n".join(extracted_blocks))

        final_code = "\n\n".join(content_parts) + "\n"

        # 4. Write safely (overwrite if target is source or new file)
        os.makedirs(os.path.dirname(target_filepath), exist_ok=True)
        write_mode = 'w' if is_same_file else ('a' if os.path.exists(target_filepath) else 'w')

        with open(target_filepath, write_mode, encoding='utf-8') as f:
            f.write(final_code)

        return f"Success: Extracted {found_blocks} blocks and written to {os.path.basename(target_filepath)}"

    except Exception as e:
        return f"Extraction Error: {e}"


def replace_lines(filepath: str, start_line: int, end_line: int, content: str,
                   expected_start_snippet: str = None, expected_end_snippet: str = None) -> tuple[bool, str]:
    path = Path(filepath)
    if not path.exists():
        return False, f"Error: File '{filepath}' does not exist."

    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)

    if start_line < 1 or end_line > len(lines) or start_line > end_line:
        return False, f"Error: Invalid line range [{start_line}, {end_line}] for file with {len(lines)} lines."

    def _find_unique_hint(snippet, anchor_label):
        matches = [i + 1 for i, line in enumerate(lines) if snippet in line.strip()]
        if len(matches) == 1:
            return matches[0], f"\nThat exact text was found at line {matches[0]} instead."
        elif len(matches) > 1:
            return None, (
                f"\nThat text appears at {len(matches)} different lines: {matches}. "
                f"Pick the correct one based on the surrounding function you intend to replace."
            )
        else:
            return None, (
                f"\nThat exact text was not found anywhere else in the file either. "
                f"Re-read the file with read_file and copy the {anchor_label} exactly "
                f"as it appears, including whitespace."
            )

    # --- START ANCHOR CHECK ---
    actual_start_line = lines[start_line - 1].strip()
    if expected_start_snippet and expected_start_snippet.strip() not in actual_start_line:
        snippet = expected_start_snippet.strip()
        found_line, hint = _find_unique_hint(snippet, "expected_start_snippet")
        if found_line is not None:
            offset = found_line - start_line
            corrected_end = end_line + offset
            hint += (
                f" Retry with start_line={found_line} and end_line={corrected_end} "
                f"(same range length, shifted by {offset:+d}). Keep expected_start_snippet "
                f"and expected_end_snippet the same as this attempt."
            )
        return False, (
            f"Error: Line {start_line} does not contain what you expected.\n"
            f"You expected something like: {snippet!r}\n"
            f"Line {start_line} actually contains: {actual_start_line!r}"
            f"{hint}"
        )

    # --- END ANCHOR CHECK ---
    if expected_end_snippet:
        snippet = expected_end_snippet.strip()
        next_content_idx = None
        for i in range(end_line, min(end_line + 5, len(lines))):
            if lines[i].strip():
                next_content_idx = i
                break

        actual_next_line = lines[next_content_idx].strip() if next_content_idx is not None else ""
        if snippet not in actual_next_line:
            found_line, hint = _find_unique_hint(snippet, "expected_end_snippet")

            if found_line is not None:
                if found_line <= end_line:
                    hint = (
                        f"\nWARNING: You provided a snippet that exists at line {found_line}, "
                        f"which is INSIDE the block you are replacing. `expected_end_snippet` must be the line AFTER the replaced block.\n"
                        f"To fix this, change `expected_end_snippet` to exactly: {actual_next_line!r}"
                    )
                else:
                    corrected_end = found_line - 1
                    hint += (
                        f" Retry with end_line={corrected_end} (keep start_line={start_line} as-is). "
                        f"Keep expected_start_snippet and expected_end_snippet the same as this attempt."
                    )
            else:
                hint += f"\nTo fix this, change `expected_end_snippet` to exactly: {actual_next_line!r}"

            return False, (
                f"Error: The line after end_line ({end_line}) does not contain what you expected.\n"
                f"You expected the NEXT block after your replacement to start with: {snippet!r}\n"
                f"The next non-blank line actually contains: {actual_next_line!r}\n"
                f"This usually means end_line is wrong -- expected_end_snippet should be the signature "
                f"of the NEXT function/block, not the last line inside the one you're replacing.{hint}"
            )

    # --- PERFORM REPLACEMENT ---
    old_slice = "".join(lines[start_line - 1:end_line])
    new_lines = [line + "\n" for line in content.splitlines()]
    lines[start_line - 1:end_line] = new_lines

    path.write_text("".join(lines), encoding="utf-8")

    return True, (
        f"Successfully replaced lines {start_line}-{end_line} in {filepath}.\n"
        f"--- Old content (for verification) ---\n{old_slice}"
        f"--- New content ---\n{content}\n"
    )


# def patch_file(filepath: str, old_content: str, new_content: str) -> str:
#     """Patches a file by replacing old_content with new_content - strict 3-line match enforced."""
#     path = Path(filepath)
#     if not path.exists():
#         return f"Error: File '{filepath}' does not exist."
#     if not old_content:
#         return "Error: 'old_content' must not be empty. Provide the exact existing code to replace."
#
#     # Read + normalize BEFORE any check that needs to inspect file content
#     raw = path.read_text(encoding="utf-8")
#     uses_crlf = "\r\n" in raw
#     text = raw.replace("\r\n", "\n")
#     old = old_content.replace("\r\n", "\n")
#     new = new_content.replace("\r\n", "\n")
#
#     # --- STRICT CONTEXT VALIDATION ---
#     if old_content.count('\n') < 2:
#         line_count = old_content.count('\n') + 1
#         idx = text.find(old.strip())
#         context_hint = ""
#         if idx != -1:
#             start = text.rfind('\n', 0, idx)
#             end = text.find('\n', idx + len(old))
#             prev_line_start = text.rfind('\n', 0, start) if start != -1 else -1
#             next_line_end = text.find('\n', end + 1) if end != -1 else -1
#             if prev_line_start != -1 and next_line_end != -1:
#                 suggested = text[prev_line_start+1:next_line_end]
#                 context_hint = f"\nSuggested old_content:\n{suggested}"
#         return (
#             f"Error: 'old_content' has only {line_count} line(s); at least 3 lines are required."
#             f"{context_hint}"
#         )
#
#     occurrences = text.count(old)
#
#     if occurrences == 0:
#         # Assuming _closest_match_hint is defined elsewhere in your toolset
#         hint = _closest_match_hint(text, old)
#         return (
#             f"Error: 'old_content' was not found VERBATIM in '{filepath}' (0 exact matches).\n"
#             f"This usually means the file has changed since you last read it, or the "
#             f"whitespace/indentation doesn't match exactly.\n"
#             f"Action: re-read the current file content and copy the exact text you want "
#             f"to replace, including indentation.{hint}"
#         )
#
#     if occurrences > 1:
#         return (
#             f"Error: 'old_content' matched {occurrences} separate locations in "
#             f"'{filepath}' — it must be unique.\n"
#             f"Action: include more surrounding context (e.g. the function signature, "
#             f"or a preceding/following line) so the match is unambiguous."
#         )
#
#     new_text = text.replace(old, new, 1)
#     if uses_crlf:
#         new_text = new_text.replace("\n", "\r\n")
#
#     path.write_text(new_text, encoding="utf-8")
#
#     old_line_count = old.count("\n") + 1
#     new_line_count = new.count("\n") + 1
#     delta = new_line_count - old_line_count
#     delta_str = f"+{delta}" if delta > 0 else str(delta)
#
#     size_warning = ""
#     if old_line_count >= 5 and new_line_count <= 1:
#         size_warning = (
#             f"\nNote: this collapsed {old_line_count} lines down to {new_line_count}. "
#             f"If you only meant to ADD something (like an import) rather than replace "
#             f"an entire block, double-check this was intentional."
#         )
#
#     return (
#         f"Successfully replaced {old_line_count} line(s) with {new_line_count} line(s) "
#         f"in '{filepath}' (line delta: {delta_str}).{size_warning}"
#     )


# def patch_file(filepath, old_content, new_content):
#     """Patches a file by replacing old_content with new_content - no enforcement of multi-line match."""
#     try:
#         with open(filepath, 'r', encoding='utf-8') as f:
#             full_text = f.read()
#
#         if old_content not in full_text:
#             return f"Error: 'old_content' not found in {filepath}. Ensure exact whitespace and line matching."
#
#         match_count = full_text.count(old_content)
#         old_lines = old_content.strip().splitlines()
#
#         # If it's short (< 3 lines) and occurs multiple times, demand more context
#         if len(old_lines) < 3 and match_count > 1:
#             return (
#                 f"Error: 'old_content' has only {len(old_lines)} line(s) and appears {match_count} times in {filepath}. "
#                 "Please include at least 3 lines of surrounding code context to ensure a unique match."
#             )
#
#         updated_text = full_text.replace(old_content, new_content, 1)
#         with open(filepath, 'w', encoding='utf-8') as f:
#             f.write(updated_text)
#
#         return f"Successfully patched {filepath}."
#     except Exception as e:
#         return f"Error patching file: {str(e)}"


def patch_file(filepath, old_content, new_content):
    """
    Patches filepath by replacing old_content with new_content safely. Uses exact-occurrence counting.
    """
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            full_text = f.read()

        match_count = full_text.count(old_content)

        # 1. Zero matches
        if match_count == 0:
            return (
                f"Error: 'old_content' not found in {filepath}.\n"
                "Check for exact whitespace, indentation, or quotes. Use read_file to verify."
            )

        # 2. Multiple matches (Ambiguous)
        if match_count > 1:
            return (
                f"Error: 'old_content' appears {match_count} times in {filepath}.\n"
                "To ensure the correct location is edited, include 1-2 surrounding lines of code "
                "above or below 'old_content' to make it unique."
            )

        # 3. Exactly 1 match -> Safe to apply (even if it's just 1 line)
        updated_text = full_text.replace(old_content, new_content, 1)

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(updated_text)

        return f"Successfully patched {filepath}."

    except Exception as e:
        return f"Error patching file: {str(e)}"


def _closest_match_hint(text: str, old: str, context_lines: int = 2) -> str:
    """
    Best-effort diagnostic for a failed match: scan for the closest whitespace-
    insensitive candidate of the same size
    """
    file_lines = text.split("\n")
    old_lines = old.split("\n")
    window = len(old_lines)

    if window == 0 or len(file_lines) < window or len(file_lines) > 5000:
        return ""  # skip on pathological input or very large files (cost control)

    normalized_old = "\n".join(l.strip() for l in old_lines)
    best_ratio, best_start = 0.0, None

    for i in range(len(file_lines) - window + 1):
        normalized_candidate = "\n".join(l.strip() for l in file_lines[i:i + window])
        ratio = difflib.SequenceMatcher(None, normalized_old, normalized_candidate).ratio()
        if ratio > best_ratio:
            best_ratio, best_start = ratio, i

    if best_start is not None and best_ratio > 0.6:
        start = max(0, best_start - context_lines)
        end = min(len(file_lines), best_start + window + context_lines)
        snippet = "\n".join(file_lines[start:end])
        return (
            f"\n\nClosest match found around line {best_start + 1} "
            f"(similarity: {best_ratio:.0%}):\n---\n{snippet}\n---"
        )
    return ""


# Common directories and file types to hide from the LLM to save context
IGNORE_DIRS = {'.git', 'node_modules', '__pycache__', 'venv', 'env', '.venv', 'build', 'dist', '.idea', '.vscode'}
IGNORE_EXTS = {'.pyc', '.exe', '.dll', '.so', '.dylib', '.png', '.jpg', '.jpeg', '.pdf', '.zip', '.tar', '.gz', '.mp4'}


def list_tree(dir_path=".", max_depth=2):
    """
    Returns a visual tree structure of the codebase.
    Crucial for allowing the agent to discover files on its own.
    """
    try:
        max_depth = int(max_depth)
        base_path = Path(dir_path).resolve()

        if not base_path.exists() or not base_path.is_dir():
            return f"Error: '{dir_path}' is not a valid directory."

        tree_str = []

        def walk(current_path, current_depth, prefix=""):
            if current_depth > max_depth:
                return
            try:
                # Filter out hidden files and ignored directories
                items = sorted([item for item in current_path.iterdir()
                                if item.name not in IGNORE_DIRS
                                and not item.name.startswith('.')])
            except PermissionError:
                return

            limit = 50  # Prevent context blowup in massive flat directories
            for i, item in enumerate(items[:limit]):
                is_last = (i == min(len(items), limit) - 1)
                connector = "└── " if is_last else "├── "
                tree_str.append(f"{prefix}{connector}{item.name}")

                if item.is_dir():
                    extension = "    " if is_last else "│   "
                    walk(item, current_depth + 1, prefix + extension)

            if len(items) > limit:
                tree_str.append(f"{prefix}└── ... [{len(items) - limit} more items hidden. Use a more specific path.]")

        tree_str.append(f"{base_path.name}/")
        walk(base_path, 1)

        result = "\n".join(tree_str)
        return result if result.strip() else f"Directory '{dir_path}' is empty."

    except Exception as e:
        return f"Error generating tree: {e}"


_SEARCH_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "file", "files", "code", "implementation",
    "implement", "implements", "function", "functions", "class", "classes", "where", "which", "find",
    "load", "into", "context", "def", "how", "does", "what", "contains", "contain", "defined", "definition",
}
_MAX_SEARCH_FILE_BYTES = 1_000_000
_SEARCH_PER_FILE_CAP = 5
_DEF_LINE = re.compile(r"^\s*(?:async\s+def|def|class)\s+(\w+)")


def _query_tokens(query):
    """Words worth trying against file and definition names when an exact search finds nothing."""
    tokens = []
    for w in re.findall(r"[A-Za-z][A-Za-z0-9]{2,}", query):
        w = w.lower()
        if w in _SEARCH_STOPWORDS:
            continue
        if len(w) > 4 and w.endswith("s"):
            w = w[:-1]
        if w not in tokens:
            tokens.append(w)
    return tokens[:6]


def search_codebase(dir_path=".", query="", is_regex=False, max_matches=50, root=None):
    """
    Native Python grep equivalent. Searches file contents AND file names for a string or regex.
    Paths in the output are relative to `root` (the session directory, the same base read_file
    uses), not to dir_path. dir_path may also be a single file.
    """
    try:
        try:
            max_matches = max(1, int(max_matches))
        except (TypeError, ValueError):
            max_matches = 50

        base_path = Path(dir_path).resolve()
        root_path = Path(root).resolve() if root else Path.cwd().resolve()

        if not base_path.exists():
            return f"Error: '{dir_path}' does not exist. Use list_tree to check the path."
        if not query:
            return "Error: Search query cannot be empty."

        is_dir = base_path.is_dir()
        regex_requested = str(is_regex).lower() in ("true", "1", "t")
        was_plain_identifier = bool(re.fullmatch(r"\w+", query)) and not regex_requested
        raw_query = query
        try:
            pattern = re.compile(query if regex_requested else re.escape(query), re.IGNORECASE)
        except re.error as e:
            return f"Error: Invalid regex pattern - {e}"

        def rel(fp):
            try:
                return os.path.relpath(fp, root_path).replace("\\", "/")
            except ValueError:
                return str(fp).replace("\\", "/")

        def iter_files():
            if not is_dir:
                yield base_path
                return
            for r, dirs, files in os.walk(base_path):
                dirs[:] = sorted(d for d in dirs if d not in IGNORE_DIRS and not d.startswith('.'))
                for fname in sorted(files):
                    if any(fname.endswith(ext) for ext in IGNORE_EXTS) or fname.startswith('.'):
                        continue
                    yield Path(r) / fname

        # A plain identifier also gets an independent check for its DEFINITION, so usages and
        # imports elsewhere never crowd out or hide the definition site.
        def_pattern = None
        if was_plain_identifier:
            def_pattern = re.compile(rf"^\s*(?:async\s+def|def|class)\s+{re.escape(raw_query)}\b")

        def_results, name_hits = [], []
        per_file, file_order = {}, []
        scanned = 0

        for fp in iter_files():
            scanned += 1
            rp = rel(fp)
            if is_dir and pattern.search(rp):
                name_hits.append(rp)
            try:
                if fp.stat().st_size > _MAX_SEARCH_FILE_BYTES:
                    continue
                with open(fp, 'r', encoding='utf-8') as f:
                    for line_no, line in enumerate(f, 1):
                        if not pattern.search(line):
                            continue
                        text = line.strip()[:120]
                        if def_pattern and def_pattern.match(line):
                            def_results.append(f"{rp}:{line_no}: {text}")
                        else:
                            if rp not in per_file:
                                per_file[rp] = []
                                file_order.append(rp)
                            per_file[rp].append((line_no, text))
            except (UnicodeDecodeError, PermissionError, OSError):
                continue

        sections = []
        if def_results:
            sections.append("[Definition]:\n" + "\n".join(def_results))
        if name_hits:
            extra = f"\n... {len(name_hits) - 10} more files" if len(name_hits) > 10 else ""
            sections.append("[File names matching]:\n" + "\n".join(name_hits[:10]) + extra)

        total_matches = sum(len(v) for v in per_file.values())
        lines, shown, truncated = [], 0, False
        for rp in file_order:
            if truncated:
                break
            matches = per_file[rp]
            for line_no, text in matches[:_SEARCH_PER_FILE_CAP]:
                if shown >= max_matches:
                    truncated = True
                    break
                lines.append(f"{rp}:{line_no}: {text}")
                shown += 1
            if not truncated and len(matches) > _SEARCH_PER_FILE_CAP:
                lines.append(f"{rp}: ... +{len(matches) - _SEARCH_PER_FILE_CAP} more matches in this file "
                             f"(read it or narrow the query)")
        if lines:
            block = "[Other matches]:\n" + "\n".join(lines)
            block += f"\n[Summary: {total_matches} matches in {len(file_order)} file(s)]"
            if truncated:
                block += (f"\n... [TRUNCATED] Reached maximum of {max_matches} matches. "
                          f"Please narrow your search query.")
            sections.append(block)

        # Nothing matched literally: try the query's words against file names and definition names.
        if not sections:
            msg = f"No matches found for '{raw_query}' in {dir_path} ({scanned} files searched)."
            tokens = _query_tokens(raw_query)
            if not tokens:
                return msg

            file_scores, def_hits = {}, []
            for fp in iter_files():
                rp = rel(fp)
                score = sum(1 for t in tokens if t in rp.lower())
                if score and is_dir:
                    file_scores[rp] = score
                if fp.suffix != ".py":
                    continue
                try:
                    if fp.stat().st_size > _MAX_SEARCH_FILE_BYTES:
                        continue
                    with open(fp, 'r', encoding='utf-8') as f:
                        for line_no, line in enumerate(f, 1):
                            m = _DEF_LINE.match(line)
                            if not m:
                                continue
                            hit = [t for t in tokens if t in m.group(1).lower()]
                            if hit:
                                def_hits.append((len(hit), rp, line_no, line.strip()[:100]))
                except (UnicodeDecodeError, PermissionError, OSError):
                    continue

            top_files = sorted(file_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
            def_hits.sort(key=lambda h: (-h[0], h[1], h[2]))
            if not top_files and not def_hits:
                return msg + f" Words tried against file and definition names: {', '.join(tokens)}; nothing matched either."
            out = [msg + f" Closest by name (words tried: {', '.join(tokens)}):"]
            if top_files:
                out.append("[Files]:\n" + "\n".join(p for p, _ in top_files))
            if def_hits:
                out.append("[Definitions]:\n" + "\n".join(f"{rp}:{ln}: {txt}" for _, rp, ln, txt in def_hits[:8]))
            return "\n\n".join(out)

        result_text = "\n\n".join(sections)

        # A plain identifier with no definition anywhere and only import lines as matches is
        # usually your own (possibly broken) import, not the real source: say so explicitly.
        if was_plain_identifier and not def_results and file_order:
            all_look_like_import = all(
                re.search(r'^\s*(from|import)\s', text)
                for rp in file_order for _, text in per_file[rp]
            )
            if all_look_like_import:
                result_text += (
                    f"\n\n[Note: no 'def {raw_query}' or 'class {raw_query}' was found anywhere in "
                    f"{dir_path}. The match(es) above are import/usage lines only, NOT the "
                    f"definition. Check other files, or verify the symbol name is spelled correctly.]"
                )

        return result_text

    except Exception as e:
        return f"Error searching codebase: {e}"


def read_symbol(filepath: str, symbol_name: str) -> str:
    """Reads a top-level, class, or nested symbol with explicit missing-file
    and symbol-not-found load status markers."""
    try:
        if not os.path.isfile(filepath):
            return (
                f"{LOAD_STATUS_ERR} Error: '{filepath}' is not a file or does not exist. "
                f"Cannot read symbol '{symbol_name}'; verify the path with list_tree or search_codebase."
            )

        with open(filepath, "r", encoding="utf-8") as f:
            source = f.read()

        source_lines = source.splitlines()
        tree = ast.parse(source)
        top_level_defs = [
            n
            for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]

        for i, node in enumerate(top_level_defs):
            if node.name == symbol_name:
                start_line = node.lineno
                end_line = getattr(node, "end_lineno", start_line)
                snippet = ast.get_source_segment(source, node)

                next_symbol_hint = ""
                if i + 1 < len(top_level_defs):
                    next_node = top_level_defs[i + 1]
                    next_line = next_node.lineno
                    next_line_text = source_lines[next_line - 1].strip()
                    next_symbol_hint = (
                        f"\nNext symbol after this one: '{next_node.name}' starts at line {next_line}. "
                        f'If replacing this whole symbol via replace_lines, use end_line={end_line}, '
                        f'expected_end_snippet="{next_line_text}"'
                    )
                else:
                    next_symbol_hint = "\nThis is the LAST top-level symbol in the file."

                header = (
                    f"{LOAD_STATUS_OK} --- Symbol: '{symbol_name}' | "
                    f"File: {filepath} | Lines: {start_line}-{end_line} ---"
                )
                return f"{header}\n{snippet}{next_symbol_hint}"

        def collect(nodes, prefix, found):
            for n in nodes:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    qual = f"{prefix}{n.name}"
                    if qual == symbol_name or n.name == symbol_name:
                        found.append((qual, n))
                    if isinstance(n, ast.ClassDef):
                        collect(n.body, qual + ".", found)
            return found

        matches = collect(tree.body, "", [])
        if matches:
            parts = []
            for qual, n in matches[:3]:
                header = (
                    f"{LOAD_STATUS_OK} --- Symbol: '{qual}' | "
                    f"File: {filepath} | Lines: {n.lineno}-{n.end_lineno} ---"
                )
                parts.append(
                    header + "\n" + "\n".join(source_lines[n.lineno - 1 : n.end_lineno])
                )
            if len(matches) > 3:
                parts.append(
                    f"[{len(matches) - 3} more matches not shown; use 'Class.method' to be specific]"
                )
            return "\n\n".join(parts)

        return (
            f"{LOAD_STATUS_ERR} Error: Symbol '{symbol_name}' not found in {filepath}. "
            f"Use list_symbols to inspect available symbols."
        )
    except Exception as e:
        return (
            f"{LOAD_STATUS_ERR} Error parsing {filepath} for symbol '{symbol_name}': {e}"
        )


def list_symbols(filepath):
    """Outline of a Python file: classes, functions, methods with line ranges."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            source = f.read()
        tree = ast.parse(source)
    except Exception as e:
        return f"Error parsing {filepath}: {e}"

    out = [f"--- Outline: {filepath} | {len(source.splitlines())} lines ---"]

    def visit(nodes, depth):
        for n in nodes:
            pad = "  " * depth
            if isinstance(n, ast.ClassDef):
                out.append(f"{pad}class {n.name} [{n.lineno}-{n.end_lineno}]")
                visit(n.body, depth + 1)
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = ", ".join(a.arg for a in n.args.args)
                out.append(f"{pad}def {n.name}({args}) [{n.lineno}-{n.end_lineno}]")

    visit(tree.body, 0)
    return "\n".join(out)

MUTATORS = {"append", "extend", "insert", "remove", "pop", "clear", "update",
            "add", "discard", "setdefault", "sort", "reverse"}


def find_usages(dir_path=".", name="", max_per_group=25):
    """Where a name is defined, written, mutated (container ops), or read, with enclosing function."""
    if not name:
        return "Error: 'name' must not be empty."
    base = Path(dir_path).resolve()
    if not base.is_dir():
        return f"Error: '{dir_path}' is not a valid directory."

    groups = {"definition": [], "write": [], "mutate": [], "read": []}

    def scan(node, scope, mutate_ids, rel, src_lines):
        for child in ast.iter_child_nodes(node):
            new_scope = scope
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                new_scope = scope + [child.name]
                if child.name == name:
                    groups["definition"].append(
                        f"{rel}:{child.lineno} {'.'.join(new_scope)}")
            is_hit = (isinstance(child, ast.Attribute) and child.attr == name) or \
                     (isinstance(child, ast.Name) and child.id == name)
            if is_hit:
                if id(child) in mutate_ids:
                    kind = "mutate"
                elif isinstance(child.ctx, (ast.Store, ast.Del)):
                    kind = "write"
                else:
                    kind = "read"
                text = src_lines[child.lineno - 1].strip()[:100]
                groups[kind].append(f"{rel}:{child.lineno} in {'.'.join(scope) or '<module>'}: {text}")
            scan(child, new_scope, mutate_ids, rel, src_lines)

    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS and not d.startswith('.')]
        for fname in files:
            if not fname.endswith(".py"):
                continue
            fp = Path(root) / fname
            try:
                src = fp.read_text(encoding="utf-8")
                tree = ast.parse(src)
            except Exception:
                continue

            # container mutations: x.append(...), x[i] = ..., so they don't look like plain reads
            mutate_ids = set()
            for n in ast.walk(tree):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) \
                        and n.func.attr in MUTATORS:
                    mutate_ids.add(id(n.func.value))
                elif isinstance(n, ast.Subscript) and isinstance(n.ctx, (ast.Store, ast.Del)):
                    b = n.value
                    while isinstance(b, ast.Subscript):
                        b = b.value
                    mutate_ids.add(id(b))

            try:
                rel = fp.relative_to(Path.cwd())
            except ValueError:
                rel = fp.relative_to(base)
            scan(tree, [], mutate_ids, rel, src.splitlines())

    sections = []
    for kind in ("definition", "write", "mutate", "read"):
        items = groups[kind]
        if items:
            extra = f"\n... {len(items) - max_per_group} more" if len(items) > max_per_group else ""
            sections.append(f"[{kind}] ({len(items)})\n" + "\n".join(items[:max_per_group]) + extra)
    return "\n\n".join(sections) if sections else f"No usages of '{name}' found in {dir_path}."


def show_calls(dir_path=".", name="", max_calls=30):
    """Every call site of a function/method, with each argument bound to the parameter
    name from the definition. Makes 'value of kind A passed where kind B is expected'
    visible without simulating the code."""
    if not name:
        return "Error: 'name' must not be empty."
    base = Path(dir_path).resolve()
    if not base.is_dir():
        return f"Error: '{dir_path}' is not a valid directory."

    defs, calls = [], []

    def rel_path(fp):
        try:
            return fp.relative_to(Path.cwd())
        except ValueError:
            return fp.relative_to(base)

    def short(node):
        return ast.unparse(node).replace("\n", " ")[:60]

    def visit(node, scope, in_class, rel):
        for child in ast.iter_child_nodes(node):
            new_scope, child_in_class = scope, in_class
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if child.name == name:
                    params = [a.arg for a in child.args.posonlyargs + child.args.args]
                    if in_class and params and params[0] in ("self", "cls"):
                        params = params[1:]
                    defs.append((rel, child.lineno, params))
                new_scope, child_in_class = scope + [child.name], False
            elif isinstance(child, ast.ClassDef):
                new_scope, child_in_class = scope + [child.name], True
            elif isinstance(child, ast.Call):
                f = child.func
                fname = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
                if fname == name:
                    calls.append((rel, child.lineno, ".".join(scope) or "<module>", child))
            visit(child, new_scope, child_in_class, rel)

    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS and not d.startswith('.')]
        for fname in files:
            if not fname.endswith(".py"):
                continue
            fp = Path(root) / fname
            try:
                tree = ast.parse(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            visit(tree, [], False, rel_path(fp))

    if not defs and not calls:
        return f"No definition or calls of '{name}' found in {dir_path}."

    params = defs[0][2] if defs else []
    out = []
    for rel, line, p in defs:
        out.append(f"def {name}({', '.join(p)})   [{rel}:{line}]")
    if len(defs) > 1:
        out.append(f"[note: {len(defs)} definitions share this name; arguments below are bound to the first]")

    out.append(f"\n{len(calls)} call site(s):")
    for rel, line, scope, call in calls[:max_calls]:
        parts = []
        for i, arg in enumerate(call.args):
            if isinstance(arg, ast.Starred):
                parts.append(f"*{short(arg.value)}")
            else:
                label = params[i] if i < len(params) else f"arg{i}"
                parts.append(f"{label}={short(arg)}")
        for kw in call.keywords:
            parts.append(f"{kw.arg or '**'}={short(kw.value)}")
        out.append(f"  {rel}:{line} in {scope}: " + "  ".join(parts))
    if len(calls) > max_calls:
        out.append(f"  ... {len(calls) - max_calls} more")
    return "\n".join(out)


def call_digest(filepath, dir_path=".", max_funcs=15, max_lines=45):
    """Compact call-site summary for the functions defined in a file, appended to full reads."""
    try:
        tree = ast.parse(Path(filepath).read_text(encoding="utf-8"))
    except Exception:
        return ""
    names = [n.name for n in ast.walk(tree)
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("__")]
    blocks = []
    for nm in names[:max_funcs]:
        res = show_calls(dir_path, nm, max_calls=4)
        if "0 call site(s)" in res or "call site(s)" not in res:
            continue
        blocks.append(res)
    if not blocks:
        return ""
    lines = "\n\n".join(blocks).splitlines()[:max_lines]
    return ("[Auto-generated call sites for functions defined above: shows which argument "
            "expression is bound to which parameter name. Use as evidence.]\n" + "\n".join(lines))
