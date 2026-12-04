import os
import json
import re
import ast
import sys
import importlib.util


from coding_agent import split_tools
from coding_agent import native_linter


def verify_sandbox_health(split_file, sandbox_dir, messages):
    """Checks structural integrity and lints sandbox files."""
    print("\n⚙️  [System Guardrail] Analyzing sandbox refactoring health...")

    expected_files = []
    for msg in reversed(messages):
        content = msg.get("content", "")

        # 1. Try to find the XML tag first
        match = re.search(r"<blueprint>\s*(.*?)\s*</blueprint>", content, re.DOTALL)

        # 2. Fallback: If agent stubbornly used Markdown headers instead
        if not match:
            match = re.search(r"(?:###)?\s*BLUEPRINT\s*.*?```(?:json)?\s*\n(.*?)\n\s*```", content,
                              re.DOTALL | re.IGNORECASE)

        if match:
            try:
                # Clean up any residual markdown if it was wrapped inside the tags
                clean_json = re.sub(r'```json\s*|\s*```', '', match.group(1)).strip()
                plan = json.loads(clean_json)
                expected_files = list(plan.keys())
            except json.JSONDecodeError:
                pass
            break

    # Pass expected_files into the verifier
    passed, report = split_tools.verify_refactor_integrity(split_file, sandbox_dir, expected_files)

    if passed:
        for root, _, files in os.walk(sandbox_dir):
            for file in files:
                if file.endswith('.py') and not file.startswith('.'):
                    err = native_linter.check_python_syntax_and_imports(os.path.join(root, file))
                    if err: return False, f"Dependency Error in '{file}':\n{err}\nUse tools to add missing imports."
    return passed, report


NO_APPLY_REQUESTED_PATTERNS = re.compile(
    r"\b("
    # Catch "just / only write / show / draft / output"
    r"(just|only)\s+(show|output|print|display|write(\s+down)?|provide|draft|plan)|"
    # Catch "don't / do not use / call / write / apply / make changes"
    r"(do\s+not|don'?t)\s+(use|call|write|apply|save|modify|edit|change|make\s+(any\s+)?(modifications|changes|edits))|"
    # Catch "without applying / modifying / using"
    r"without\s+(using|calling|writing|applying|saving|modifying|editing|making\s+changes)|"
    # Catch explicit markdown/code requests (allowing optional words like "standard")
    r"in\s+(an?|the)\s+([a-zA-Z]+\s+)*(markdown|code)\s+block|"
    r"(show|give)\s+(me\s+)?the code|"
    r"no\s+need\s+to\s+(use|call|write|apply|save|modify|edit)"
    r")\b",
    re.IGNORECASE,
)

def _recent_tool_lines(messages, max_msgs=6):
    lines = set()
    if not messages:
        return lines
    count = 0
    for msg in reversed(messages):
        if count >= max_msgs:
            break
        count += 1
        content = msg.get("content", "")
        if isinstance(content, str) and content.startswith("Tool Execution Result:"):
            lines.update(line.strip() for line in content.splitlines() if len(line.strip()) >= 4)
    return lines


def looks_like_unapplied_code_change(response_content, last_user_message="", min_lines=5, messages=None):
    if NO_APPLY_REQUESTED_PATTERNS.search(last_user_message):
        return False

    tool_lines = _recent_tool_lines(messages)

    for m in re.finditer(r"```[a-zA-Z]*\n(.*?)\n```", response_content, re.DOTALL):
        block = m.group(1)
        if block.count("\n") + 1 < min_lines:
            continue

        block_lines = [line.strip() for line in block.splitlines() if len(line.strip()) >= 4]
        if block_lines and tool_lines and all(line in tool_lines for line in block_lines):
            continue

        return True

    return False


def check_unused_local_function_shadowed_by_wrong_call(filepath):
    """
    Flags a nested/local function that is defined but never called, when a
    higher-scope function with a different name is called with arguments that
    don't match its own signature — a strong signal the model meant to call
    the unused local function instead.
    """
    import ast
    with open(filepath, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=filepath)

    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        # collect nested function defs and all Call nodes within this function's body
        nested_defs = {n.name: n for n in ast.walk(node) if isinstance(n, ast.FunctionDef) and n is not node}
        calls_by_name = {}
        for n in ast.walk(node):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                calls_by_name.setdefault(n.func.id, []).append(n)

        for name, def_node in nested_defs.items():
            called = any(n.func.id == name for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name))
            if called:
                continue
            # nested function is unused — check if the OUTER function is called
            # with an arity matching the unused nested function instead of its own
            outer_calls = calls_by_name.get(node.name, [])
            expected_arity = len(def_node.args.args)
            for call in outer_calls:
                if len(call.args) == expected_arity and expected_arity != len(node.args.args):
                    return [
                        f"Line {call.lineno}: '{node.name}(...)' is called with "
                        f"{len(call.args)} argument(s), matching the unused nested "
                        f"function '{name}' defined at line {def_node.lineno}, not "
                        f"'{node.name}'s own signature. You likely meant to call "
                        f"'{name}(...)' instead."
                    ]
    return []
