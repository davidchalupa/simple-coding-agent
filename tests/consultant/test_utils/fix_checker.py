"""Behavioral scorer: applies the Before/After blocks of a consultant answer to a fresh copy of a frozen repo
(a zip) and runs a check script against it, inside a separate virtualenv that holds only the repo's own
dependencies (pygame etc.), so nothing is ever installed into the consultant's environment.
Nothing touches the real repository."""
import ast
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

from consultant.guardrails.change_verifier import parse_change_blocks, _check_block

# What the frozen repo needs at runtime. If the calibration run reports "No module named X", add X here.
# ToDo: it will be better to initialize this based on requirements.txt rather than this hardcoded thing
DEFAULT_REQUIREMENTS = ("pygame", "numpy", )
ENV_INSTALL_TIMEOUT = 600

_baseline_cache = {}
_env_cache = {}


class CheckEnvError(RuntimeError):
    pass


def _venv_python(venv_dir):
    if os.name == "nt":
        return os.path.join(venv_dir, "Scripts", "python.exe")
    return os.path.join(venv_dir, "bin", "python")


def ensure_check_env(requirements=DEFAULT_REQUIREMENTS):
    """Returns the python executable of a venv holding `requirements`, creating it on first use.
    The venv is cached in the system temp dir (override with CHECK_VENV_DIR) and reused by later runs.
    Delete that folder to force a rebuild. CHECK_PYTHON selects the interpreter it is built from.
    Not safe against two processes building the same venv at the same moment."""
    reqs = tuple(sorted(requirements))
    base_python = os.environ.get("CHECK_PYTHON") or sys.executable
    key = (reqs, base_python)
    if key in _env_cache:
        return _env_cache[key]

    root = os.environ.get("CHECK_VENV_DIR") or os.path.join(tempfile.gettempdir(), "consultant_check_venvs")
    digest = hashlib.sha256(("|".join(reqs) + "|" + base_python).encode("utf-8")).hexdigest()[:12]
    venv_dir = os.path.join(root, digest)
    py = _venv_python(venv_dir)
    marker = os.path.join(venv_dir, ".ready")

    if os.path.isfile(marker) and os.path.isfile(py):
        _env_cache[key] = py
        return py

    os.makedirs(root, exist_ok=True)
    if os.path.isdir(venv_dir):  # left over from an interrupted build
        shutil.rmtree(venv_dir, ignore_errors=True)

    steps = [
        ([base_python, "-m", "venv", venv_dir], "create the virtualenv"),
        ([py, "-m", "pip", "install", "--disable-pip-version-check", "--quiet", *reqs],
         "install " + ", ".join(reqs)),
    ]
    for cmd, what in steps:
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=ENV_INSTALL_TIMEOUT)
        except subprocess.TimeoutExpired:
            shutil.rmtree(venv_dir, ignore_errors=True)
            raise CheckEnvError(f"timed out after {ENV_INSTALL_TIMEOUT}s trying to {what}")
        if p.returncode != 0:
            shutil.rmtree(venv_dir, ignore_errors=True)
            raise CheckEnvError(f"could not {what} (interpreter: {base_python}):\n"
                                f"{(p.stdout + p.stderr).strip()[-1200:]}")

    with open(marker, "w", encoding="utf-8") as f:
        f.write("ok\n")
    _env_cache[key] = py
    return py


def _prepare_repo(zip_path, dest):
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)
    entries = [e for e in os.listdir(dest) if not e.startswith("__MACOSX")]
    if (len(entries) == 1 and os.path.isdir(os.path.join(dest, entries[0]))
            and not any(e.endswith(".py") for e in entries)):
        return os.path.join(dest, entries[0])
    return dest


def _inside(path, root):
    root = os.path.normcase(os.path.abspath(root))
    p = os.path.normcase(os.path.abspath(path))
    return p == root or p.startswith(root + os.sep)


def _into_repo(path, repo):
    """The model sometimes copies an absolute path it saw in a tool result (the consultant's own sandbox).
    Map it onto the fresh copy by the longest path suffix that exists there."""
    if not path or not os.path.isabs(path) or _inside(path, repo):
        return path
    parts = [p for p in path.replace("\\", "/").split("/") if p]
    for k in range(len(parts)):
        cand = "/".join(parts[k:])
        if os.path.isfile(os.path.join(repo, cand)):
            return cand
    return path


def _run_check(repo, check_script, timeout, python):
    env = dict(os.environ)
    env.pop("VIRTUAL_ENV", None)
    env.pop("PYTHONHOME", None)
    env.update(
        SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONWARNINGS="ignore",
        PYTHONPATH=repo,
    )
    try:
        p = subprocess.run([python, os.path.abspath(check_script)], cwd=repo, env=env,
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return 2, f"timed out after {timeout}s"
    out = p.stdout.strip()
    if p.stderr.strip():
        out += "\n--- stderr ---\n" + p.stderr.strip()
    return p.returncode, out[-1500:]


def baseline_result(zip_path, check_script, timeout=90, requirements=DEFAULT_REQUIREMENTS):
    """(exit_code, output) of the check on the untouched repo. A useful check is red here (exit 1).
    Raises CheckEnvError if the check environment cannot be built."""
    key = (os.path.abspath(zip_path), os.path.abspath(check_script), tuple(sorted(requirements)),
           os.path.getmtime(zip_path), os.path.getmtime(check_script))
    if key not in _baseline_cache:
        python = ensure_check_env(requirements)
        with tempfile.TemporaryDirectory(prefix="fixcheck_base_") as d:
            _baseline_cache[key] = _run_check(_prepare_repo(zip_path, d), check_script, timeout, python)
    return _baseline_cache[key]


def _dedupe_change_blocks(raw_blocks):
    """Keep the last block when a change number repeats (self-correction),
    while also deduplicating identical (path, before, after) blocks."""
    # If blocks carry a change number (e.g. "num" or "index"), keep the last one per number.
    last_pos = {}
    for i, b in enumerate(raw_blocks):
        last_pos[(b.get("label"), b.get("path"))] = i
    ordered = [raw_blocks[i] for i in sorted(last_pos.values())]

    seen, blocks = set(), []
    for b in ordered:
        key = (b.get("path"), b.get("before"), b.get("after"))
        if key not in seen:
            seen.add(key)
            blocks.append(b)
    return blocks


def _format_apply_line(line: str, idx: int) -> str:
    stripped = line.strip()
    if stripped.startswith(("Change ", "✅", "❌", "⚠")):
        if stripped.startswith("Change "):
            return f"  ✅ {stripped}"
        return f"  {stripped}"
    return f"  • Change {idx}: {stripped}"


def check_answer(answer_text, zip_path, check_script, timeout=90, requirements=DEFAULT_REQUIREMENTS):
    """Verdicts: pass | fail | no_blocks | apply_failed | syntax_error | check_invalid | env_error
    (check_invalid = the check is not red on the original code, so it cannot judge anything;
    env_error = the check environment could not be built, see 'tail')."""
    result = {"verdict": None, "blocks": 0, "apply_report": [], "baseline_code": None,
              "after_code": None, "tail": ""}

    print("🧪 Applying the proposed change(s) in a sandbox.", flush=True)

    def _emit_verdict(verdict, code=None, detail=""):
        icon = "✅" if verdict == "pass" else "❌"
        suffix = f" (exit={code})" if code is not None else ""
        extra = f" — {detail}" if detail else ""
        print(f"{icon} [fix_checker] Overall result: {verdict.upper()}{suffix}{extra}", flush=True)

    try:
        python = ensure_check_env(requirements)
        base_code, base_tail = baseline_result(zip_path, check_script, timeout, requirements)
    except CheckEnvError as e:
        result.update(verdict="env_error", tail=str(e))
        _emit_verdict("env_error", detail="could not prepare check environment")
        return result
    result["baseline_code"] = base_code
    if base_code != 1:
        result.update(verdict="check_invalid", tail=base_tail)
        _emit_verdict("check_invalid", code=base_code, detail="baseline check was not red")
        return result

    raw_blocks = list(parse_change_blocks(answer_text or ""))
    blocks = _dedupe_change_blocks(raw_blocks)
    result["blocks"] = len(blocks)
    if not blocks:
        result["verdict"] = "no_blocks"
        print("🔎 [Consult] Change check (read-only, nothing was written to your files):", flush=True)
        print("  ❌ No Before/After change blocks found in answer.", flush=True)
        _emit_verdict("no_blocks")
        return result

    with tempfile.TemporaryDirectory(prefix="fixcheck_") as d:
        repo = _prepare_repo(zip_path, d)
        cache, per_file, failed = {}, {}, False
        apply_lines = []

        for i, b in enumerate(blocks, start=1):
            b = dict(b, path=_into_repo(b["path"], repo))
            ok, line, edit = _check_block(b, repo, cache)
            if ok and not _inside(edit[0], repo):
                ok, line, edit = False, f"❌ {b['label']} · {b['path']} · resolves outside the temporary copy", None
            result["apply_report"].append(line)
            formatted = _format_apply_line(line, i)
            if not ok and not formatted.lstrip().startswith(("❌", "⚠")):
                formatted = f"  ❌ {line.strip()}"
            apply_lines.append(formatted)
            if ok:
                per_file.setdefault(edit[0], []).append(edit[1:])
            else:
                failed = True

        overlap_lines = []
        new_texts = {}
        if not failed:
            for path_abs, edits in per_file.items():
                edits.sort(key=lambda e: e[0])
                if any(edits[k][0] + edits[k][1] > edits[k + 1][0] for k in range(len(edits) - 1)):
                    rel = os.path.relpath(path_abs, repo)
                    msg = f"overlapping changes in {rel}"
                    result["apply_report"].append(msg)
                    overlap_lines.append(f"  ⚠️ {rel} · the changes overlap each other, check them together")
                    failed = True

        # Print all per-change application results before any overall verdict.
        print("🔎 [Consult] Change check (read-only, nothing was written to your files):", flush=True)
        for line in apply_lines:
            print(line, flush=True)
        for line in overlap_lines:
            print(line, flush=True)

        if failed:
            result["verdict"] = "apply_failed"
            _emit_verdict("apply_failed", detail="one or more changes did not apply cleanly")
            return result

        for path_abs, edits in per_file.items():
            new = cache[path_abs]
            for idx, length, after in reversed(edits):
                new = new[:idx] + after + new[idx + length:]
            if path_abs.endswith(".py"):
                try:
                    ast.parse(new)
                except SyntaxError as e:
                    rel = os.path.relpath(path_abs, repo)
                    msg = f"SyntaxError in {rel} line {e.lineno}: {e.msg}"
                    result["apply_report"].append(msg)
                    result["verdict"] = "syntax_error"
                    print(f"  ❌ {msg}", flush=True)
                    _emit_verdict("syntax_error", detail=msg)
                    return result
            new_texts[path_abs] = new

        for path_abs, new in new_texts.items():
            with open(path_abs, "w", encoding="utf-8", newline="\n") as f:
                f.write(new)

        code, tail = _run_check(repo, check_script, timeout, python)
        # the check was red on the original, so anything but green now (including a change that
        # breaks the import or hangs) is a fail
        verdict = "pass" if code == 0 else "fail"
        result.update(after_code=code, tail=tail, verdict=verdict)
        _emit_verdict(verdict, code=code, detail=os.path.basename(check_script))
    return result
