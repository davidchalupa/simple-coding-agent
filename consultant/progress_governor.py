"""Progress governor: decides when the consultant should stop gathering information and answer.
Replaces round-counting caps with signals that do not depend on how long a legitimate exploration is:
request novelty, failures, context headroom, and a generous backstop. Pure python, testable offline."""
import json
import os

KEYED_TOOLS = frozenset({"list_tree", "search_codebase", "read_file", "read_symbol", "run_cmd",
                         "list_symbols", "find_usages", "show_calls"})

MAX_STALLED_ROUNDS = 3     # consecutive rounds with nothing new (exact repeats or failures)
RESERVE_FRACTION = 0.20    # same share of the window that stream_agent_response reserves for output
RESERVE_MARGIN = 1000
WARN_FACTOR = 1.6          # one-time heads-up when free context falls below reserve * this
MAX_ROUNDS_PER_TURN = 40   # backstop only
_INF = 10 ** 9


def _as_int(value, default):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class ProgressGovernor:
    def __init__(self, root):
        self.root = os.path.abspath(root or ".")
        self.seen = set()
        self.ranges = {}
        self.stalled = 0
        self.rounds = 0
        self.headroom_warned = False
        self.last_kind = None

    def _abs(self, path):
        p = str(path or "")
        if not os.path.isabs(p):
            p = os.path.join(self.root, p)
        return os.path.normcase(os.path.normpath(p))

    def _key(self, req):
        name = req.get("name")
        if name not in KEYED_TOOLS:
            return None
        a = req.get("args") or {}
        if not isinstance(a, dict):
            a = {}
        if name == "read_file":
            start = max(1, _as_int(a.get("start_line"), 1))
            n = _as_int(a.get("max_lines"), 75)  # 75 is execute_tool's default
            end = _INF if n < 0 else start + max(1, n) - 1
            return ("read_file", self._abs(a.get("filepath")), start, end)
        if name in ("read_symbol", "list_symbols"):
            return (name, self._abs(a.get("filepath")), str(a.get("symbol_name", "")))
        if name == "list_tree":
            return (name, self._abs(a.get("dir_path", ".")), _as_int(a.get("max_depth"), 2))
        if name == "search_codebase":
            return (name, self._abs(a.get("dir_path", ".")), str(a.get("query", "")),
                    str(a.get("is_regex", False)).lower())
        if name in ("find_usages", "show_calls"):
            return (name, self._abs(a.get("dir_path", ".")), str(a.get("name", "")))
        if name == "run_cmd":
            return (name, str(a.get("command", "")).strip())
        return (name, json.dumps(a, sort_keys=True, default=str))

    def _covered(self, key):
        if key in self.seen:
            return True
        if key[0] == "read_file":
            _, path, start, end = key
            return any(s <= start and end <= e for s, e in self.ranges.get(path, ()))
        return False

    def _remember(self, key):
        self.seen.add(key)
        if key[0] == "read_file":
            self.ranges.setdefault(key[1], []).append((key[2], key[3]))

    def observe(self, tool_requests, executed_new, succeeded_loads, failed_loads):
        """Classifies one round: "novel" | "repeat" | "useless". Call once per round with tool requests."""
        self.rounds += 1
        keys = [k for k in (self._key(r) for r in tool_requests) if k is not None]
        if not keys:
            kind = "useless"  # only blocked, forbidden or invalid tools
        else:
            novel = [k for k in keys if not self._covered(k)]
            for k in keys:
                self._remember(k)
            if not novel:
                kind = "repeat"
            elif failed_loads and not succeeded_loads and not executed_new:
                kind = "useless"
            else:
                kind = "novel"
        self.stalled = 0 if kind == "novel" else self.stalled + 1
        self.last_kind = kind
        return kind

    def decide(self, tokens_used, context_window):
        """Returns (force, reason, note). `note` is an optional one-line hint for the model."""
        if self.rounds >= MAX_ROUNDS_PER_TURN:
            return True, f"{self.rounds} rounds of tool calls were already used in this turn", None
        if self.stalled >= MAX_STALLED_ROUNDS:
            return True, (f"the last {self.stalled} rounds only repeated earlier requests "
                          f"or returned nothing useful"), None
        reserve = int(RESERVE_FRACTION * context_window) + RESERVE_MARGIN
        free = context_window - tokens_used
        if free < reserve:
            return True, "the context window is nearly full and room is needed for the answer", None

        note = None
        if self.stalled:
            if MAX_STALLED_ROUNDS - self.stalled == 1:
                note = ("[Note: the last rounds added nothing new. One more round like that ends the "
                        "exploration: answer now from what is loaded, or request something you have not "
                        "requested yet.]")
            else:
                note = ("[Note: that round added nothing new; everything requested was already loaded or "
                        "failed. Answer from the loaded context, or request something different.]")
        elif free < reserve * WARN_FACTOR and not self.headroom_warned:
            self.headroom_warned = True
            note = "[Note: the context window is filling up. Request only what is essential, then answer.]"
        return False, None, note
