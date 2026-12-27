import re


BACKTICK_SPAN_RE = re.compile(r'`[^`]*`')


def is_pure_load_request_simplified(user_input: str) -> bool:
    """Checks if the user prompt is strictly requesting to load/read context without asking a task."""
    # Strip backtick-quoted spans (filenames, symbols, paths) before keyword
    # matching. Otherwise a quoted identifier that happens to contain a task
    # word — e.g. `test_..._refactor.py` — falsely triggers the task-keyword
    # check and misclassifies a plain load request as a task request, which
    # then tells the model to "provide the complete solution directly" and
    # it dumps the whole file back instead of just acknowledging the load.
    stripped = BACKTICK_SPAN_RE.sub(' ', user_input)
    lowered = stripped.strip().lower()
    load_keywords = ("load ", "read ", "bring ", "fetch ", "show ")
    task_keywords = ("how", "why", "change", "refactor", "modify", "add", "fix", "update", "draft", "write", "create",
                     "implement", "start")

    is_load_cmd = any(lowered.startswith(kw) or f" {kw}" in lowered for kw in load_keywords) or (
        "into context" in lowered)
    has_task_cmd = any(kw in lowered for kw in task_keywords) or "?" in lowered

    return is_load_cmd and not has_task_cmd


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


def is_pure_load_request(user_input: str) -> bool:
    return bool(is_pure_load_request_simplified(user_input) or is_pure_load_request_simplified(_normalize_request(user_input)))


def is_pure_load_or_inspect_request(user_input: str) -> bool:
    """
    Checks if the user prompt is strictly requesting to read or inspect
    via tools (like read_file, read_symbol) without asking for a code rewrite.
    """
    lowered_raw = user_input.strip().lower()

    # Explicitly check for tool inspection intents before backtick stripping
    is_tool_inspection = any(tool in lowered_raw for tool in ("read_file", "read_symbol", "inspect"))

    stripped = BACKTICK_SPAN_RE.sub(' ', user_input)
    lowered = stripped.strip().lower()

    inspect_keywords = ("read ", "inspect ", "examine ", "check ")
    task_keywords = ("change", "refactor", "modify", "add", "fix", "update", "draft", "write", "create", "implement",
                     "start")

    has_inspect_intent = any(
        lowered.startswith(kw) or f" {kw}" in lowered for kw in inspect_keywords) or is_tool_inspection
    has_task_cmd = any(kw in lowered for kw in task_keywords) or "?" in lowered

    return has_inspect_intent and not has_task_cmd
