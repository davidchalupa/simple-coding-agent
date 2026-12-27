"""Compact map of where a Python file's local imports are defined. Deterministic: ast only, no dependencies."""
import ast
import os

MAX_LINES = 14
MAX_NAMES_PER_FILE = 10


def _resolve(root, importer_dir, module, level):
    parts = [p for p in (module or "").split(".") if p]
    if level:
        base = importer_dir
        for _ in range(level - 1):
            base = os.path.dirname(base)
    else:
        base = root
    stem = os.path.join(base, *parts) if parts else base
    candidates = [os.path.join(stem, "__init__.py")]
    if parts:
        candidates.insert(0, stem + ".py")
    for cand in candidates:
        if os.path.isfile(cand):
            return os.path.normpath(cand)
    return None


def _top_level_defs(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read())
    except Exception:
        return {}
    return {n.name: n.lineno for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}


def local_import_map(filepath, root):
    """Returns a short block listing, per local module, the imported names and their definition lines.
    Returns "" when the file has no local imports or cannot be parsed."""
    root = os.path.abspath(root)
    filepath = os.path.abspath(filepath)
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read())
    except Exception:
        return ""

    importer_dir = os.path.dirname(filepath)
    defs_cache, found = {}, {}

    def defs_of(path):
        if path not in defs_cache:
            defs_cache[path] = _top_level_defs(path)
        return defs_cache[path]

    def add(path, entry):
        if path == filepath or not path.startswith(root + os.sep):
            return
        entries = found.setdefault(path, [])
        if entry and entry not in entries:
            entries.append(entry)

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod_file = _resolve(root, importer_dir, node.module, node.level)
            for alias in node.names:
                if alias.name == "*":
                    if mod_file:
                        add(mod_file, "*")
                    continue
                if mod_file and alias.name in defs_of(mod_file):
                    add(mod_file, f"{alias.name} [{defs_of(mod_file)[alias.name]}]")
                    continue
                dotted = ((node.module + ".") if node.module else "") + alias.name
                sub = _resolve(root, importer_dir, dotted, node.level)
                if sub:
                    add(sub, "")
                elif mod_file:
                    add(mod_file, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                f = _resolve(root, importer_dir, alias.name, 0)
                if f:
                    add(f, "")

    if not found:
        return ""

    lines = []
    for path in sorted(found):
        rel = os.path.relpath(path, root).replace("\\", "/")
        names = found[path][:MAX_NAMES_PER_FILE]
        more = len(found[path]) - len(names)
        text = ", ".join(names) + (f", +{more} more" if more > 0 else "")
        lines.append(f"{rel}: {text}" if text else f"{rel} (imported as a module)")

    shown = lines[:MAX_LINES]
    if len(lines) > MAX_LINES:
        shown.append(f"... +{len(lines) - MAX_LINES} more local modules")
    header = (f"[Local imports of {os.path.basename(filepath)}: where the imported names are defined "
              f"(definition line in brackets). Code that lives in another file can be read with read_symbol.]")
    return header + "\n" + "\n".join(shown)
