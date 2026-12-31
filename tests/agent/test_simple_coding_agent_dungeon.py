import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

import pytest

from tests.agent.test_utils.test_runner import run_automated_coding_task_test
from tests.consultant.test_utils.fix_checker import ensure_check_env

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE_ZIP = os.path.abspath(os.path.join(HERE, "..", "consultant", "test_data", "dungeon.zip"))
TEST_SOURCE = os.path.join(HERE, "test_data", "portrait_click_regression.py")  # grader AND visible test
EVAL_LOG = os.path.join(HERE, "agent_eval_results.jsonl")
EVAL_DIR = ".eval"  # list_tree and search_codebase skip names starting with a dot

REQUIRED_IMPORTS = ("pygame",)
USE_TEMP_VENV_ENV = "EVAL_USE_TEMP_VENV"
_VENV_CACHE_DIR = os.path.join(tempfile.gettempdir(), "agent_eval_venvs")

# Runs inside the sandbox under whatever interpreter the runner uses (stdlib only). It always exits 0 and
# prints the verdict line, so the validator reads text and does not depend on exit-code handling.
LAUNCHER = r'''import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
repo = os.path.dirname(here)
py = os.environ.get("EVAL_CHECK_PYTHON")
if not py:
    print("CHECK_ERROR: EVAL_CHECK_PYTHON is not set")
    sys.exit(0)
env = dict(os.environ)
env.pop("VIRTUAL_ENV", None)
env.pop("PYTHONHOME", None)
env.update(SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1",
           PYTHONDONTWRITEBYTECODE="1", PYTHONWARNINGS="ignore", PYTHONPATH=repo)
try:
    p = subprocess.run([py, os.path.join(here, "portrait_click_check.py")], cwd=repo, env=env,
                       capture_output=True, text=True, timeout=120)
    print(p.stdout.strip())
    if p.stderr.strip():
        print("--- stderr ---")
        print(p.stderr.strip()[-600:])
except subprocess.TimeoutExpired:
    print("CHECK_ERROR: the check timed out")
'''


def _detect_repo_prefix(zip_path: str) -> str:
    with zipfile.ZipFile(zip_path) as zf:
        roots = [n for n in zf.namelist() if n == "dungeon.py" or n.endswith("/dungeon.py")]
        assert roots, "dungeon.py not found in the source zip"
        prefix = min(roots, key=len)[: -len("dungeon.py")]
        return prefix.strip("/")


def _load_test_bytes(zip_path: str, prefix: str) -> bytes:
    if os.path.isfile(TEST_SOURCE):
        with open(TEST_SOURCE, "rb") as f:
            return f.read()
    visible = f"{prefix}/tests/test_portrait_click.py" if prefix else "tests/test_portrait_click.py"
    with zipfile.ZipFile(zip_path) as zf:
        if visible in zf.namelist():
            return zf.read(visible)
    raise FileNotFoundError(f"portrait click test not found: neither {TEST_SOURCE} nor {visible} in {zip_path}")


def _read_requirements_from_zip(zip_path: str, prefix: str) -> bytes:
    candidates = [f"{prefix}/requirements.txt", "requirements.txt"] if prefix else ["requirements.txt"]
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        for candidate in candidates:
            if candidate in names:
                return zf.read(candidate)
        suffix_matches = [n for n in zf.namelist() if n.endswith("/requirements.txt")]
        if suffix_matches:
            return zf.read(min(suffix_matches, key=len))
    raise FileNotFoundError(f"requirements.txt not found in {zip_path}")


def _can_import(python_exe: str, modules: tuple[str, ...]) -> bool:
    if not modules:
        return True
    stmt = "; ".join(f"import {m}" for m in modules)
    p = subprocess.run([python_exe, "-c", stmt], capture_output=True, text=True, timeout=30)
    return p.returncode == 0


def _ensure_temp_venv_with_requirements(zip_path: str, prefix: str) -> str:
    req_bytes = _read_requirements_from_zip(zip_path, prefix)
    digest = hashlib.sha256(req_bytes).hexdigest()[:12]
    venv_dir = os.path.join(_VENV_CACHE_DIR, f"py_{digest}")
    venv_py = (
        os.path.join(venv_dir, "Scripts", "python.exe")
        if os.name == "nt"
        else os.path.join(venv_dir, "bin", "python")
    )
    marker = os.path.join(venv_dir, ".installed")

    if not os.path.exists(marker):
        os.makedirs(_VENV_CACHE_DIR, exist_ok=True)
        subprocess.run([sys.executable, "-m", "venv", venv_dir], check=True, timeout=120)
        req_file = os.path.join(venv_dir, "requirements.txt")
        with open(req_file, "wb") as f:
            f.write(req_bytes)
        subprocess.run(
            [venv_py, "-m", "pip", "install", "--disable-pip-version-check", "-r", req_file],
            check=True,
            timeout=300,
        )
        with open(marker, "w", encoding="utf-8") as f:
            f.write("ok\n")

    return venv_py


def _resolve_check_python(prefix: str, *, use_temp_venv: bool = False) -> str:
    env_opt_in = os.environ.get(USE_TEMP_VENV_ENV, "").strip().lower() in ("1", "true", "yes")
    if (use_temp_venv or env_opt_in) and not _can_import(sys.executable, REQUIRED_IMPORTS):
        return _ensure_temp_venv_with_requirements(SOURCE_ZIP, prefix)
    return ensure_check_env()


def _prepare_sandbox(sandbox_root: str, prefix: str, with_visible_test: bool) -> str:
    """Extract SOURCE_ZIP directly into sandbox_root and lay down hidden/visible test files."""
    with zipfile.ZipFile(SOURCE_ZIP) as zf:
        zf.extractall(sandbox_root)

    repo_dir = os.path.join(sandbox_root, prefix) if prefix else sandbox_root
    test_bytes = _load_test_bytes(SOURCE_ZIP, prefix)

    eval_dir = os.path.join(repo_dir, EVAL_DIR)
    os.makedirs(eval_dir, exist_ok=True)
    with open(os.path.join(eval_dir, "run_check.py"), "w", encoding="utf-8") as f:
        f.write(LAUNCHER)
    with open(os.path.join(eval_dir, "portrait_click_check.py"), "wb") as f:
        f.write(test_bytes)

    visible_path = os.path.join(repo_dir, "tests", "test_portrait_click.py")
    if with_visible_test:
        os.makedirs(os.path.dirname(visible_path), exist_ok=True)
        with open(visible_path, "wb") as f:
            f.write(test_bytes)
    elif os.path.exists(visible_path):
        os.remove(visible_path)

    print("DEBUG sandbox:", sandbox_root, "repo_dir:", repo_dir, "with_test:", with_visible_test)
    print("DEBUG exists right after prepare:", os.path.exists(visible_path), visible_path)

    return repo_dir


@pytest.fixture(scope="session")
def repo_prefix():
    return _detect_repo_prefix(SOURCE_ZIP)


def _extract_to_dir(prefix: str, dest, with_visible_test: bool):
    return _prepare_sandbox(str(dest), prefix, with_visible_test=with_visible_test)


def _run_launcher(repo_dir, check_python=None):
    env = dict(os.environ, EVAL_CHECK_PYTHON=check_python or ensure_check_env())
    p = subprocess.run(
        [sys.executable, os.path.join(repo_dir, EVAL_DIR, "run_check.py")],
        cwd=str(repo_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    return p.stdout


def _apply_known_fix(repo_dir):
    target = os.path.join(repo_dir, "ui", "common.py")
    old = "win_w, win_h = pygame.display.get_surface().get_size()"
    with open(target, "r", encoding="utf-8") as f:
        text = f.read()
    assert old in text, "the line the known fix replaces was not found"
    with open(target, "w", encoding="utf-8") as f:
        f.write(text.replace(old, "win_w, win_h = surface.get_size()"))


# ---- plumbing tests: no model, no agent runner -------------------------------------------------------------
@pytest.mark.skip(reason="Skipped for efficiency")
@pytest.mark.level("medium")
def test_launcher_reports_fail_on_the_original_code(repo_prefix, tmp_path):
    repo = _extract_to_dir(repo_prefix, tmp_path, with_visible_test=False)
    out = _run_launcher(repo)
    assert re.search(r"^FAIL:", out, re.M), out[-800:]


@pytest.mark.skip(reason="Skipped for efficiency")
@pytest.mark.level("medium")
def test_launcher_reports_pass_after_the_known_one_line_fix(repo_prefix, tmp_path):
    repo = _extract_to_dir(repo_prefix, tmp_path, with_visible_test=False)
    _apply_known_fix(repo)
    out = _run_launcher(repo)
    assert re.search(r"^PASS:", out, re.M), out[-800:]


@pytest.mark.skip(reason="Skipped for efficiency")
@pytest.mark.level("medium")
def test_arm_isolation_differs_only_by_the_visible_test(repo_prefix, tmp_path):
    without_root = tmp_path / "without"
    with_root = tmp_path / "with"
    repo_without = _extract_to_dir(repo_prefix, without_root, with_visible_test=False)
    repo_with = _extract_to_dir(repo_prefix, with_root, with_visible_test=True)

    def rel_files(root):
        out = set()
        for base, _, names in os.walk(root):
            for name in names:
                out.add(os.path.relpath(os.path.join(base, name), root))
        return out

    extra = rel_files(with_root) - rel_files(without_root)
    expected_rel = os.path.relpath(os.path.join(repo_with, "tests", "test_portrait_click.py"), with_root)
    assert extra == {expected_rel}, extra
    assert os.path.exists(os.path.join(repo_without, EVAL_DIR, "portrait_click_check.py"))


@pytest.mark.skip(reason="Skipped for efficiency")
@pytest.mark.level("medium")
def test_visible_test_runs_as_the_agent_will_run_it(repo_prefix, tmp_path):
    """Under the runner's own Python (which may lack pygame) the script must re-exec into the check venv."""
    repo = _extract_to_dir(repo_prefix, tmp_path, with_visible_test=True)
    check_py = _resolve_check_python(repo_prefix, use_temp_venv=True)
    env = dict(os.environ, EVAL_CHECK_PYTHON=check_py)
    run = lambda: subprocess.run(
        [sys.executable, "tests/test_portrait_click.py"],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    first = run()
    assert first.returncode == 1 and re.search(r"^FAIL:", first.stdout, re.M), (first.stdout + first.stderr)[-800:]
    _apply_known_fix(repo)
    second = run()
    assert second.returncode == 0 and re.search(r"^PASS:", second.stdout, re.M), (second.stdout + second.stderr)[-800:]


# ---- the agent tests ---------------------------------------------------------------------------------------

def make_validator(variant=None):
    def validator(stdout: str) -> None:
        if re.search(r"^PASS:", stdout, re.M):
            verdict = "pass"
        elif "CHECK_ERROR" in stdout:
            verdict = "check_error"
        else:
            verdict = "fail"
        record = {
            "label": os.environ.get("EVAL_LABEL", "default") + ":agent",
            "ts": int(time.time()),
            "variant": variant,
            "arm": "with_test" if variant is None or variant.endswith("_with_test") else "without_test",
            "verdict": verdict,
            "tail": stdout.strip()[-700:],
        }
        with open(EVAL_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if verdict != "pass":
            pytest.fail(f"portrait-click check: {verdict}\n{stdout.strip()[-900:]}")
    return validator


@pytest.mark.level("advanced")
def test_agent_fixes_fullscreen_portrait_click_with_hint(repo_prefix, monkeypatch):
    with_test = True
    check_py = _resolve_check_python(repo_prefix, use_temp_venv=with_test)
    monkeypatch.setenv("EVAL_CHECK_PYTHON", check_py)  # inherited by the agent's run_cmd

    input_queue = [
        "Load `dungeon.py` into context.",
        "/send",

        "I need you to diagnose and find a solution for the following problem. In window mode of my game "
        "I can switch between party members highlighted by clicking on the avatar and it works. However, "
        "if I switch to fullscreen mode by F11, it stops working. Find the reason why and fix it directly "
        "in the code with your edit tools. Make the smallest change that removes the root cause. "
        "Hint: look at `ui/common.py`. There is a clue how to fix this."
        " A test that reproduces the problem is in `tests/test_portrait_click.py`. Run it with "
        "`python tests/test_portrait_click.py` before you change anything and again after your fix; it prints "
        "PASS or FAIL. If it still fails after your edit, keep investigating and fix the real cause. "
        "Do not edit the test.",
        "/send",

        "/quit",
    ]

    run_automated_coding_task_test(
        input_queue=input_queue,
        setup_sandbox_hook=lambda sandbox_root: _prepare_sandbox(
            sandbox_root, repo_prefix, with_visible_test=with_test
        ),
        repo_name=repo_prefix or None,
        expected_file=None,
        run_script_file=f"{EVAL_DIR}/run_check.py",
        expected_keywords=[],
        script_output_validator=make_validator(),
        max_calls_limit=80 if with_test else 60,
    )


@pytest.mark.level("advanced")
def test_agent_fixes_fullscreen_portrait_click_without_hint(repo_prefix, monkeypatch):
    with_test = True
    check_py = _resolve_check_python(repo_prefix, use_temp_venv=with_test)
    monkeypatch.setenv("EVAL_CHECK_PYTHON", check_py)  # inherited by the agent's run_cmd

    input_queue = [
        "Load `dungeon.py` into context.",
        "/send",

        "I need you to diagnose and find a solution for the following problem. In window mode of my game "
        "I can switch between party members highlighted by clicking on the avatar and it works. However, "
        "if I switch to fullscreen mode by F11, it stops working. Find the reason why and fix it directly "
        "in the code with your edit tools. Make the smallest change that removes the root cause. "
        " A test that reproduces the problem is in `tests/test_portrait_click.py`. Run it with "
        "`python tests/test_portrait_click.py` before you change anything and again after your fix; it prints "
        "PASS or FAIL. If it still fails after your edit, keep investigating and fix the real cause. "
        "Do not edit the test.",
        "/send",

        "/quit",
    ]

    run_automated_coding_task_test(
        input_queue=input_queue,
        setup_sandbox_hook=lambda sandbox_root: _prepare_sandbox(
            sandbox_root, repo_prefix, with_visible_test=with_test
        ),
        repo_name=repo_prefix or None,
        expected_file=None,
        run_script_file=f"{EVAL_DIR}/run_check.py",
        expected_keywords=[],
        script_output_validator=make_validator(),
        max_calls_limit=80 if with_test else 60,
    )
