import json
import os
import re
import subprocess
import sys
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

_BUG = (
    "clicking on a party member avatar selects that member in window mode, but after switching to "
    "fullscreen mode with F11 the click does nothing"
)
_REPRO = (
    " A test that reproduces the problem is in `tests/test_portrait_click.py`. Run it with "
    "`python tests/test_portrait_click.py` before you change anything and again after your fix; it prints "
    "PASS or FAIL. If it still fails after your edit, keep investigating and fix the real cause. "
    "Do not edit the test."
)
PROMPTS = {
    "reasoner_with_hint": (
        "I need you to diagnose and find a solution for the following problem. In window mode of my game "
        "I can switch between party members highlighted by clicking on the avatar and it works. However, "
        "if I switch to fullscreen mode by F11, it stops working. Find the reason why and fix it directly "
        "in the code with your edit tools. Make the smallest change that removes the root cause. "
        "Hint: look at `ui/common.py`. There is a clue how to fix this."
    ),
    "reasoner": (
        "I need you to diagnose and find a solution for the following problem. In window mode of my game "
        "I can switch between party members highlighted by clicking on the avatar and it works. However, "
        "if I switch to fullscreen mode by F11, it stops working. Find the reason why and fix it directly "
        "in the code with your edit tools. Make the smallest change that removes the root cause. "
    ),
    # "coder": (
    #     "Fix this bug in the game code: clicking on a party member avatar selects that member in window "
    #     "mode, but after switching to fullscreen mode with F11 the click does nothing. Edit the code "
    #     "directly with your edit tools and keep the change minimal."
    # ),
}
PROMPTS["reasoner_with_hint_and_test"] = PROMPTS["reasoner_with_hint"] + _REPRO
PROMPTS["reasoner_with_test"] = PROMPTS["reasoner"] + _REPRO
# PROMPTS["coder_with_test"] = PROMPTS["coder"] + _REPRO

# # Only cases with test probed here
# del PROMPTS['reasoner_with_hint']
# del PROMPTS['reasoner']


def _build_zip(out, with_visible_test):
    """The dungeon zip plus the hidden grader; optionally the visible test. Returns (zip path, repo_name)."""
    with zipfile.ZipFile(SOURCE_ZIP) as src, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
        roots = [n for n in src.namelist() if n == "dungeon.py" or n.endswith("/dungeon.py")]
        assert roots, "dungeon.py not found in the source zip"
        prefix = min(roots, key=len)[: -len("dungeon.py")]
        visible = f"{prefix}tests/test_portrait_click.py"
        if os.path.isfile(TEST_SOURCE):
            with open(TEST_SOURCE, "rb") as f:
                test_bytes = f.read()
        elif visible in src.namelist():
            test_bytes = src.read(visible)  # the copy you added to the source zip is the source of truth
        else:
            raise FileNotFoundError(f"portrait click test not found: neither {TEST_SOURCE} nor {visible} in the zip")
        for info in src.infolist():
            if info.filename == visible:
                continue  # added below in the with-test arm only
            dst.writestr(info, src.read(info.filename))
        dst.writestr(f"{prefix}{EVAL_DIR}/run_check.py", LAUNCHER)
        dst.writestr(f"{prefix}{EVAL_DIR}/portrait_click_check.py", test_bytes)  # pristine copy the agent cannot edit
        if with_visible_test:
            dst.writestr(visible, test_bytes)
    return str(out), prefix.strip("/")


@pytest.fixture(scope="session")
def eval_zip(tmp_path_factory):
    return _build_zip(tmp_path_factory.mktemp("agent_dungeon") / "dungeon_eval.zip", False)


@pytest.fixture(scope="session")
def eval_zip_with_test(tmp_path_factory):
    return _build_zip(tmp_path_factory.mktemp("agent_dungeon_t") / "dungeon_eval_with_test.zip", True)


def _extract(zip_path, repo_name, dest):
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)
    return dest / repo_name if repo_name else dest


def _run_launcher(repo):
    env = dict(os.environ, EVAL_CHECK_PYTHON=ensure_check_env())
    p = subprocess.run([sys.executable, str(repo / EVAL_DIR / "run_check.py")], cwd=str(repo), env=env,
                       capture_output=True, text=True, timeout=240)
    return p.stdout


def _apply_known_fix(repo):
    target = repo / "ui" / "common.py"
    old = "win_w, win_h = pygame.display.get_surface().get_size()"
    text = target.read_text(encoding="utf-8")
    assert old in text, "the line the known fix replaces was not found"
    target.write_text(text.replace(old, "win_w, win_h = surface.get_size()"), encoding="utf-8")


# ---- plumbing tests: no model, no agent runner -------------------------------------------------------------

def test_launcher_reports_fail_on_the_original_code(eval_zip, tmp_path):
    zip_path, repo_name = eval_zip
    out = _run_launcher(_extract(zip_path, repo_name, tmp_path))
    assert re.search(r"^FAIL:", out, re.M), out[-800:]


def test_launcher_reports_pass_after_the_known_one_line_fix(eval_zip, tmp_path):
    zip_path, repo_name = eval_zip
    repo = _extract(zip_path, repo_name, tmp_path)
    _apply_known_fix(repo)
    out = _run_launcher(repo)
    assert re.search(r"^PASS:", out, re.M), out[-800:]


def test_the_zips_differ_only_by_the_visible_test(eval_zip, eval_zip_with_test):
    names = lambda pair: set(zipfile.ZipFile(pair[0]).namelist())
    extra = names(eval_zip_with_test) - names(eval_zip)
    assert [n.rsplit("/", 1)[-1] for n in extra] == ["test_portrait_click.py"], extra


def test_visible_test_runs_as_the_agent_will_run_it(eval_zip_with_test, tmp_path):
    """Under the runner's own Python (which may lack pygame) the script must re-exec into the check venv."""
    zip_path, repo_name = eval_zip_with_test
    repo = _extract(zip_path, repo_name, tmp_path)
    env = dict(os.environ, EVAL_CHECK_PYTHON=ensure_check_env())
    run = lambda: subprocess.run([sys.executable, "tests/test_portrait_click.py"], cwd=str(repo), env=env,
                                 capture_output=True, text=True, timeout=240)
    first = run()
    assert first.returncode == 1 and re.search(r"^FAIL:", first.stdout, re.M), (first.stdout + first.stderr)[-800:]
    _apply_known_fix(repo)
    second = run()
    assert second.returncode == 0 and re.search(r"^PASS:", second.stdout, re.M), (second.stdout + second.stderr)[-800:]


# ---- the agent tests ---------------------------------------------------------------------------------------

def make_validator(variant):
    def validator(stdout: str) -> None:
        if re.search(r"^PASS:", stdout, re.M):
            verdict = "pass"
        elif "CHECK_ERROR" in stdout:
            verdict = "check_error"
        else:
            verdict = "fail"
        record = {"label": os.environ.get("EVAL_LABEL", "default") + ":agent", "ts": int(time.time()),
                  "variant": variant, "arm": "with_test" if variant.endswith("_with_test") else "without_test",
                  "verdict": verdict, "tail": stdout.strip()[-700:]}
        with open(EVAL_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if verdict != "pass":
            pytest.fail(f"portrait-click check: {verdict}\n{stdout.strip()[-900:]}")
    return validator


@pytest.mark.parametrize("variant", list(PROMPTS))
def test_agent_fixes_fullscreen_portrait_click(variant, request, monkeypatch):
    with_test = variant.endswith("_with_test")
    zip_path, repo_name = request.getfixturevalue("eval_zip_with_test" if with_test else "eval_zip")
    monkeypatch.setenv("EVAL_CHECK_PYTHON", ensure_check_env())  # inherited by the agent's run_cmd

    input_queue = [
        "Use the `read_file` tool to read `dungeon.py` in full. "
        "CRITICAL: set `start_line: 1` and `max_lines: -1`.",
        "/send",

        PROMPTS[variant],
        "/send",

        "Looks good, task complete.",
        "/send",

        "/quit"
    ]

    run_automated_coding_task_test(
        input_queue=input_queue,
        zip_file_path=zip_path,
        repo_name=repo_name,
        expected_file=None,
        run_script_file=f"{EVAL_DIR}/run_check.py",
        expected_keywords=[],
        script_output_validator=make_validator(variant),
        max_calls_limit=80 if with_test else 60
    )
