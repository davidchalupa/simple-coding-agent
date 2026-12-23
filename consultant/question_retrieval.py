"""Question-driven retrieval: matches the words of the user's question against symbol names, docstrings and
file paths of the repo's Python files, and returns the best matching symbol bodies as a block for the engine
to add to the user message. Deterministic (ast + keyword scoring), read-only, no model involved."""
import ast
import math
import os
import re

from common.tool_definitions import IGNORE_DIRS

ENABLE_QUESTION_RETRIEVAL = True
MAX_SYMBOLS = 3
MAX_LINES_PER_SYMBOL = 60
MAX_BLOCK_CHARS = 7000
MAX_FILE_BYTES = 500_000
MIN_QUESTION_WORDS = 6

_STOP = set("""
the and for with this that from have has had can you your why how what when where which would could should does
not but also while there here into about other some any all are was were been its use used using get gets make
need want look load read please just then than them they their our out off one two see find fix show help
problem issue bug work works working worked stop stops stopped diagnose solution reason explain code file files
function functions method methods class classes way like mode modes thing things case cases happen happens
hint clue tell give think know try tried able still only even after before again """.split())

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9_]{2,}")
_PIECES = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def _split(word):
    return [p.lower() for p in _PIECES.findall(word.replace("_", " "))]


def _stem(w):
    if len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    return w


def _tokens(text):
    out = set()
    for word in _WORD.findall(text):
        for piece in _split(word):
            if len(piece) < 3 or piece.isdigit():
                continue
            s = _stem(piece)
            if piece in _STOP or s in _STOP:
                continue
            out.add(s)
    return frozenset(out)


def _is_test_path(rel):
    return rel.startswith("tests/") or "/tests/" in rel or os.path.basename(rel).startswith("test_")


def _index_file(path, root):
    try:
        with open(path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read())
    except Exception:
        return []
    rel = os.path.relpath(path, root).replace("\\", "/")
    path_toks = _tokens(rel.replace("/", " ").replace(".", " "))
    out = []

    def visit(nodes, prefix):
        for n in nodes:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                qual = prefix + n.name
                doc = (ast.get_docstring(n) or "").strip()[:300]
                out.append({
                    "abs": path, "rel": rel, "qual": qual, "short": n.name,
                    "start": n.lineno, "end": getattr(n, "end_lineno", n.lineno),
                    "name": _tokens(qual.replace(".", " ")), "doc": _tokens(doc), "path": path_toks,
                })
                if isinstance(n, ast.ClassDef):
                    visit(n.body, qual + ".")

    visit(tree.body, "")
    return out


def _build_index(root, state):
    cache = getattr(state, "_qr_index", None)
    if cache is None:
        cache = state._qr_index = {}
    seen = set()
    for r, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS and not d.startswith(".")]
        for fname in files:
            if not fname.endswith(".py"):
                continue
            p = os.path.join(r, fname)
            try:
                st = os.stat(p)
            except OSError:
                continue
            if st.st_size > MAX_FILE_BYTES:
                continue
            seen.add(p)
            hit = cache.get(p)
            if hit is None or hit[0] != st.st_mtime_ns:
                cache[p] = (st.st_mtime_ns, _index_file(p, root))
    for p in list(cache):
        if p not in seen:
            del cache[p]
    return [e for _, entries in cache.values() for e in entries]


def _fully_loaded(state, abs_path):
    """True if the whole file is already in the conversation (a full read_file is in the read cache)."""
    target = os.path.normcase(os.path.abspath(abs_path))
    for k in getattr(state, "consult_read_cache", {}):
        if (isinstance(k, tuple) and len(k) >= 5 and k[0] == "read_file" and k[1]
                and os.path.normcase(os.path.abspath(k[1])) == target
                and str(k[4]) == "-1" and k[3] in (None, 1, "1")):
            return True
    return False


def retrieve_for_question(question, state, root=None):
    """Returns (block, labels). block is "" when nothing matches well enough."""
    if len(question.split()) < MIN_QUESTION_WORDS:
        return "", []
    root = os.path.abspath(root or state.session_cwd)
    entries = _build_index(root, state)
    if not entries:
        return "", []

    df = {}
    for e in entries:
        for t in e["name"] | e["doc"] | e["path"]:
            df[t] = df.get(t, 0) + 1
    n = len(entries)
    q_tokens = {t for t in _tokens(question) if t in df}
    if not q_tokens:
        return "", []
    idf = {t: math.log(1 + n / df[t]) for t in q_tokens}
    need = 2 if len(q_tokens) >= 2 else 1
    exact_words = {w.lower() for w in _WORD.findall(question)}

    scored = []
    for e in entries:
        score, matched = 0.0, 0
        for t in q_tokens:
            if t in e["name"]:
                w = 3.0
            elif t in e["doc"]:
                w = 1.5
            elif t in e["path"]:
                w = 1.0
            else:
                continue
            score += w * idf[t]
            matched += 1
        if matched < need:
            continue
        if e["short"].lower() in exact_words:
            score += 10.0
        if _is_test_path(e["rel"]):
            score *= 0.6
        scored.append((score, e))
    scored.sort(key=lambda s: -s[0])

    chosen = []
    for _, e in scored:
        if _fully_loaded(state, e["abs"]):
            continue  # the model already has this whole file
        chosen.append(e)
        if len(chosen) >= MAX_SYMBOLS:
            break
    if not chosen:
        return "", []

    parts, labels, total = [], [], 0
    for e in chosen:
        try:
            with open(e["abs"], "r", encoding="utf-8") as f:
                lines = f.read().split("\n")
        except OSError:
            continue
        end = min(e["end"], e["start"] + MAX_LINES_PER_SYMBOL - 1)
        body = "\n".join(f"{i:5d}\t{lines[i - 1]}" for i in range(e["start"], end + 1))
        note = (f"\n... [cut after {MAX_LINES_PER_SYMBOL} lines; use read_symbol for the rest]"
                if e["end"] > end else "")
        part = f"--- {e['rel']} :: {e['qual']} | lines {e['start']}-{e['end']} ---\n{body}{note}"
        if parts and total + len(part) > MAX_BLOCK_CHARS:
            break
        parts.append(part)
        labels.append(f"{e['rel']}::{e['qual']}")
        total += len(part)
    if not parts:
        return "", []

    header = ("[Auto-retrieved by the harness: symbols whose names or docstrings match words in the question above. "
              "This is a keyword match, so it can be incomplete or wrong. Treat it as leads, and read other code "
              "with the tools when needed.]")
    return header + "\n\n" + "\n\n".join(parts), labels
