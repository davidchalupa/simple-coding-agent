"""Parses Before/After change blocks in a consultant answer and checks them against the files on disk.
Read-only: nothing is written to the repository."""
import ast
import builtins
import os
import re
import symtable

from common.tool_definitions import IGNORE_DIRS, _closest_match_hint

T = "`" * 3  # a code fence, built here so this file contains no literal triple backticks

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
# A fenced block: opening fence (optional language tag), body, closing fence on its own line.
_FENCED = re.compile(r"^[ \t]*" + T + r"[^\n`]*\n(.*?)^[ \t]*" + T + r"[ \t]*$", re.DOTALL | re.MULTILINE)
_FENCE_LINE = re.compile(r"^\s*" + T)
_BEFORE_WORDS = re.compile(r"\b(before|old|original|current)\b", re.I)
_AFTER_WORDS = re.compile(r"\b(after|new|replacement|updated)\b", re.I)
_PATH = re.compile(r"[\w./\\-]+\.[A-Za-z]{1,5}(?=[\s:`'\")\],;]|$)")
_NUMBERED = re.compile(r"^\s*\d+\t")


# ----------------------------------------------------------------------------- parsing

def _body(m):
    body = m.group(1)
    return body[:-1] if body.endswith("\n") else body


def _extract_path(header):
    lines = [l.replace("*", "") for l in header.splitlines()[-8:] if l.strip()]
    for line in reversed(lines):
        if re.match(r"^\W*(change|file)\b", line, re.I):
            found = _PATH.findall(line)
            if found:
                return found[0].replace("\\", "/")
    for line in reversed(lines):
        found = _PATH.findall(line)
        if found:
            return found[-1].replace("\\", "/")
    return None


def _extract_label(header, index):
    nums = re.findall(r"Change\s+(\d+)", header, re.I)
    return f"Change {nums[-1]}" if nums else f"Change {index}"


def _role(zone):
    """'before' / 'after' / None, from the last non-empty line above a fenced block."""
    last = next((l for l in reversed(zone.splitlines()) if l.strip()), "")
    is_before, is_after = bool(_BEFORE_WORDS.search(last)), bool(_AFTER_WORDS.search(last))
    if is_before and not is_after:
        return "before"
    if is_after and not is_before:
        return "after"
    return None


_TOOL_TAGS = re.compile(r"</?tool_call>")
_LANG_TAG = re.compile(r"^[\w+#.-]*$")


def _normalize_answer(text):
    """Repairs formatting slips small models make around code fences: <tool_call> tags around the answer,
    a fence glued to the first code line, a closing fence glued to the last one. Code is never altered."""
    text = _TOOL_TAGS.sub("\n", _THINK.sub("", text or ""))
    out, inside = [], False
    for line in text.split("\n"):
        stripped = line.strip()
        if not inside:
            if stripped.startswith(T):
                rest = line.lstrip()[len(T):]
                if rest.rstrip().endswith(T) and rest.strip() != T:  # one-line block: <fence>code<fence>
                    out += [T, rest.rstrip()[:-len(T)], T]
                elif _LANG_TAG.match(rest.strip()):  # plain fence or language tag
                    out.append(line)
                    inside = True
                else:  # fence glued to the first code line
                    out += [T, rest]
                    inside = True
            else:
                out.append(line)
        elif stripped == T or (stripped.startswith(T) and not stripped[len(T):].strip()):
            out.append(line)
            inside = False
        elif stripped.endswith(T):  # closing fence glued to the last code line
            out += [line.rstrip()[:-len(T)], T]
            inside = False
        else:
            out.append(line)
    return "\n".join(out)


def parse_change_blocks(text):
    """Pairs a fenced block labelled Before with the next fenced block labelled After.
    Other code blocks in the answer are ignored."""
    text = _normalize_answer(text)
    blocks, pair_end, last_end, pending = [], 0, 0, None
    for m in _FENCED.finditer(text):
        role = _role(text[last_end:m.start()])
        if role == "before":
            pending = (m, text[pair_end:m.start()])
        elif role == "after" and pending:
            bm, header = pending
            blocks.append({
                "path": _extract_path(header),
                "label": _extract_label(header, len(blocks) + 1),
                "before": _body(bm),
                "after": _body(m),
            })
            pair_end, pending = m.end(), None
        last_end = m.end()
    return blocks


# ----------------------------------------------------------------------------- checking

def _clean_block(block):
    """Drops blank/fence edge lines and read_file line-number prefixes.
    Returns (text, numbers_were_stripped)."""
    lines = block.replace("\r\n", "\n").split("\n")
    while lines and (not lines[0].strip() or _FENCE_LINE.match(lines[0])):
        lines.pop(0)
    while lines and (not lines[-1].strip() or _FENCE_LINE.match(lines[-1])):
        lines.pop()
    stripped = False
    nonblank = [l for l in lines if l.strip()]
    if nonblank and all(_NUMBERED.match(l) for l in nonblank):
        lines = [_NUMBERED.sub("", l, count=1) for l in lines]
        stripped = True
    return "\n".join(lines), stripped


def _resolve(path, cwd):
    """Finds the file for a path the model wrote. Accepts relative, absolute, or a unique path suffix."""
    p = path.replace("\\", "/")
    cand = p if os.path.isabs(p) else os.path.join(cwd, p)
    if os.path.isfile(cand):
        return os.path.normpath(cand)
    parts = [x for x in p.split("/") if x not in ("", ".")]
    if not parts:
        return None
    base = parts[-1]
    found = []
    for root, dirs, files in os.walk(cwd):
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS and not d.startswith(".")]
        if base in files:
            found.append(os.path.join(root, base).replace("\\", "/"))
    for k in range(len(parts)):
        suffix = "/" + "/".join(parts[k:])
        hits = [f for f in found if f.endswith(suffix)]
        if len(hits) == 1:
            return os.path.normpath(hits[0])
        if len(hits) > 1:
            return None
    return None


def _load(path_abs, cache):
    if path_abs not in cache:
        with open(path_abs, "r", encoding="utf-8") as f:
            cache[path_abs] = f.read().replace("\r\n", "\n")
    return cache[path_abs]


def _find_all(text, needle):
    hits, start = [], 0
    while True:
        i = text.find(needle, start)
        if i < 0:
            return hits
        hits.append(i)
        start = i + 1


def _is_line_aligned(text, idx, length):
    starts_line = idx == 0 or text[idx - 1] == "\n"
    ends_line = idx + length == len(text) or text[idx + length] == "\n"
    return starts_line and ends_line


def _loose_find(text_lines, before_lines, mode):
    norm = (lambda s: s.strip()) if mode == "strip" else (lambda s: s.rstrip())
    target = [norm(l) for l in before_lines]
    n = len(target)
    return [i + 1 for i in range(len(text_lines) - n + 1)
            if all(norm(text_lines[i + j]) == target[j] for j in range(n))]


def _rel(path_abs, cwd):
    try:
        return os.path.relpath(path_abs, cwd)
    except ValueError:
        return path_abs


def _check_block(b, cwd, cache):
    """Returns (ok, report_line, edit); edit = (path_abs, idx, length, after) for verified blocks."""
    label = b["label"]
    before, nums_stripped = _clean_block(b["before"])
    after, _ = _clean_block(b["after"])
    if not b["path"]:
        return False, f"❌ {label} · no file path given above the block", None
    if not before:
        return False, f"❌ {label} · {b['path']} · Before is empty, include the neighbouring lines as an anchor", None
    path_abs = _resolve(b["path"], cwd)
    if not path_abs:
        return False, f"❌ {label} · {b['path']} · file not found (or the name is ambiguous)", None
    try:
        text = _load(path_abs, cache)
    except Exception as e:
        return False, f"❌ {label} · {b['path']} · cannot read file ({e})", None

    rel = _rel(path_abs, cwd)
    n_before = len(before.split("\n"))
    n_after = len(after.split("\n")) if after else 0
    delta = f"-{n_before}/+{n_after} lines"

    hits = _find_all(text, before)
    aligned = [h for h in hits if _is_line_aligned(text, h, len(before))]

    if len(aligned) == 1:
        idx = aligned[0]
        line_no = text.count("\n", 0, idx) + 1
        note = " (line numbers removed)" if nums_stripped else ""
        return True, f"✅ {label} · {rel}:{line_no} · Before matches exactly once{note} · {delta}", \
            (path_abs, idx, len(before), after)

    if len(aligned) > 1:
        where = [text.count("\n", 0, h) + 1 for h in aligned][:6]
        return False, (f"❌ {label} · {rel} · Before matches {len(aligned)} places (lines {where}); "
                       f"it must be unique, add neighbouring lines"), None

    if hits:
        line_no = text.count("\n", 0, hits[0]) + 1
        return False, (f"⚠️ {label} · {rel}:{line_no} · Before matches only part of a line "
                       f"(missing leading indentation or a partial line); copy whole lines"), None

    text_lines, before_lines = text.split("\n"), before.split("\n")
    for mode, what in (("rstrip", "trailing whitespace"), ("strip", "indentation")):
        loose = _loose_find(text_lines, before_lines, mode)
        if loose:
            return False, (f"⚠️ {label} · {rel}:{loose[0]} · Before matches only when ignoring {what}; "
                           f"it was not copied verbatim"), None

    hint = _closest_match_hint(text, before).strip()
    hint = "\n".join("      " + h for h in hint.splitlines()[:10]) if hint else ""
    return False, f"❌ {label} · {rel} · Before not found in the file" + (("\n" + hint) if hint else ""), None


def _parse_check(path_abs, text, edits, cwd, skipped):
    """Python files only: do the verified changes together still parse?"""
    if not path_abs.endswith(".py"):
        return ""
    rel = _rel(path_abs, cwd)
    edits = sorted(edits, key=lambda e: e[0])
    if any(edits[k][0] + edits[k][1] > edits[k + 1][0] for k in range(len(edits) - 1)):
        return f"⚠️ {rel} · the changes overlap each other, check them together"
    new = text
    for idx, length, after in reversed(edits):
        new = new[:idx] + after + new[idx + length:]
    scope = f"the {len(edits)} verified change(s)" + (" (blocks that did not match were skipped)" if skipped else "")
    try:
        ast.parse(new)
        return f"✅ {rel} · parses OK after applying {scope}"
    except SyntaxError as e:
        return f"❌ {rel} · SyntaxError after applying {scope}: line {e.lineno}, {e.msg}"


def verify_answer_changes(answer_text, cwd):
    """Returns a report string, or "" when the answer contains no change blocks."""
    blocks = parse_change_blocks(answer_text)
    if not blocks:
        return ""
    cache, per_file, lines, skipped, seen = {}, {}, [], False, set()
    for b in blocks:
        key = (b["path"], b["before"], b["after"])
        if key in seen:  # models sometimes repeat an identical pair
            continue
        seen.add(key)
        ok, line, edit = _check_block(b, cwd, cache)
        lines.append(line)
        if edit:
            per_file.setdefault(edit[0], []).append(edit[1:])
        if not ok:
            skipped = True
    for path_abs, edits in per_file.items():
        line = _parse_check(path_abs, cache[path_abs], edits, cwd, skipped)
        if line:
            lines.append(line)
    changed_py = {p: _apply_edits(cache[p], e) for p, e in per_file.items() if p.endswith(".py")}
    lines.extend(_semantic_lines(changed_py, cache, cwd))
    return "🔎 [Consult] Change check (read-only, nothing was written to your files):\n" + \
        "\n".join("  " + l for l in lines)


def change_problems(answer_text, cwd, require_blocks=False, fix_requested=False):
    """Returns one string per problem found by verify_answer_changes (❌ / ⚠ lines with their closest-match hint
    lines). Empty list when there are no change blocks or every block verified. With require_blocks, an answer
    that presents a fix without parseable Before/After blocks is reported as a problem."""
    report = verify_answer_changes(answer_text, cwd)
    if not report:
        if require_blocks and lacks_change_blocks(answer_text, fix_requested):
            return ["❌ No Change / Before / After blocks were found. A fix shown only as prose or as a loose code "
                    "snippet cannot be checked or applied."]
        return []
    problems, current = [], None
    for line in report.split("\n")[1:]:
        if line.startswith("      "):  # hint line that belongs to the previous problem
            if current is not None:
                current.append(line.strip())
        elif line.startswith("  "):
            body = line.strip()
            current = [body] if body.startswith(("❌", "⚠")) else None
            if current is not None:
                problems.append(current)
    return ["\n".join(p) for p in problems]

_FIX_CUE = re.compile(r"(?im)^\W*(?:#+\s*)?(?:minimal\s+)?fix\b|\bchange\s+\d+\s*:")


def lacks_change_blocks(answer_text, fix_requested=False):
    """True if the answer presents a fix (heading or 'Change N:') with a code fence, but no parseable
    Before/After blocks. With fix_requested (the user asked for a fix), any substantial answer without
    blocks counts."""
    text = _THINK.sub("", answer_text or "")
    if parse_change_blocks(text):
        return False
    if fix_requested and len(text.strip()) > 300 and "<tool_call>" not in text:
        return True
    return bool(_FIX_CUE.search(text)) and T in text


def _apply_edits(text, edits):
    new = text
    for idx, length, after in sorted(edits, key=lambda e: e[0], reverse=True):
        new = new[:idx] + after + new[idx + length:]
    return new


def _undefined_names(source):
    """Names read somewhere but defined nowhere (module level, enclosing scopes, builtins). None when undecidable."""
    try:
        tree = ast.parse(source)
        top = symtable.symtable(source, "<check>", "exec")
    except Exception:
        return None
    if any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names) for n in ast.walk(tree)):
        return None
    tables = []

    def collect(t):
        tables.append(t)
        for c in t.get_children():
            collect(c)

    collect(top)
    defined = {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
    for t in tables:
        for s in t.get_symbols():
            if s.is_declared_global() and s.is_assigned():
                defined.add(s.get_name())
    known = defined | set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__spec__", "__package__",
                                            "__builtins__", "__class__"}
    missing = set()
    for t in tables:
        for s in t.get_symbols():
            name = s.get_name()
            if name in known or not s.is_referenced():
                continue
            if t.get_type() == "module" or s.is_global():
                missing.add(name)
    return missing


def _call_signatures(tree):
    sigs = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            if any(isinstance(a, ast.Starred) for a in n.args) or any(k.arg is None for k in n.keywords):
                continue
            sigs.add((n.func.id, len(n.args), tuple(sorted(k.arg for k in n.keywords))))
    return sigs


def _function_defs(cwd, replaced, limit=400):
    """{name: [(relpath, FunctionDef)]} for top-level functions of the repo; `replaced` ({abs path: new source})
    overrides the files this answer changes, so a call is judged against the signature AFTER the change."""
    defs, count = {}, 0
    replaced_norm = {os.path.normcase(os.path.abspath(p)): src for p, src in replaced.items()}
    for root, dirs, files in os.walk(cwd):
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS and not d.startswith(".")]
        for f in files:
            if not f.endswith(".py"):
                continue
            count += 1
            if count > limit:
                return defs
            p = os.path.join(root, f)
            try:
                src = replaced_norm.get(os.path.normcase(os.path.abspath(p)))
                if src is None:
                    if os.path.getsize(p) > 500_000:
                        continue
                    with open(p, "r", encoding="utf-8") as fh:
                        src = fh.read()
                tree = ast.parse(src)
            except Exception:
                continue
            for n in tree.body:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    defs.setdefault(n.name, []).append((_rel(p, cwd), n))
    return defs


def _arity_problems(name, npos, kws, fn, where):
    a = fn.args
    pos = [x.arg for x in a.posonlyargs + a.args]
    kwonly = [x.arg for x in a.kwonlyargs]
    problems = []
    if npos > len(pos) and not a.vararg:
        problems.append(f"passes {npos} positional argument(s), but `{name}` ({where}) accepts at most {len(pos)}")
    for k in kws:
        if k not in pos + kwonly and not a.kwarg:
            problems.append(f"passes unknown keyword `{k}` to `{name}` ({where})")
    required_pos = pos[:len(pos) - len(a.defaults)]
    required_kw = [x.arg for x, d in zip(a.kwonlyargs, a.kw_defaults) if d is None]
    provided = set(pos[:npos]) | set(kws)
    missing = [n for n in required_pos if n not in provided] + [k for k in required_kw if k not in kws]
    if missing:
        problems.append(f"does not pass required argument(s) {', '.join(missing)} of `{name}` ({where})")
    return problems


def _semantic_lines(new_texts, old_texts, cwd, max_lines=4):
    """Checks that a parseable change does not introduce undefined names or calls that do not fit the callee's
    signature (judged after the change). Differential: only what the change newly introduces is reported."""
    out = []
    parsed = {}
    for path, new in new_texts.items():
        try:
            parsed[path] = (ast.parse(old_texts[path]), ast.parse(new))
        except Exception:
            continue  # a file that does not parse is reported by the parse check
    for path, new in new_texts.items():
        if path not in parsed:
            continue
        before, after = _undefined_names(old_texts[path]), _undefined_names(new)
        if before is not None and after is not None and after - before:
            out.append(f"❌ {_rel(path, cwd)} · new undefined name(s) after the change: "
                       f"{', '.join(sorted(after - before)[:6])}")
    if parsed:
        defs = _function_defs(cwd, {p: new_texts[p] for p in parsed})
        for path, (old_tree, new_tree) in parsed.items():
            for name, npos, kws in sorted(_call_signatures(new_tree) - _call_signatures(old_tree)):
                found = defs.get(name, [])
                if len(found) != 1:
                    continue
                where_file, fn = found[0]
                for problem in _arity_problems(name, npos, kws, fn, f"{where_file}:{fn.lineno}"):
                    out.append(f"❌ {_rel(path, cwd)} · call changed: `{name}(...)` {problem}")
    return out[:max_lines]
