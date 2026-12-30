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
CONSULTANT_DATA = os.path.abspath(os.path.join(HERE, "..", "consultant", "test_data"))
SOURCE_ZIP = os.path.join(CONSULTANT_DATA, "dungeon.zip")
CHECK_SCRIPT = os.path.join(CONSULTANT_DATA, "checks", "portrait_click_check.py")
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


@pytest.fixture(scope="session")
def eval_zip(tmp_path_factory):
    """The dungeon zip plus the hidden check files. Returns (zip path, repo_name inside the sandbox)."""
    out = tmp_path_factory.mktemp("agent_dungeon") / "dungeon_with_check.zip"
    with zipfile.ZipFile(SOURCE_ZIP) as src, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
        roots = [n for n in src.namelist() if n == "dungeon.py" or n.endswith("/dungeon.py")]
        assert roots, "dungeon.py not found in the source zip"
        prefix = min(roots, key=len)[: -len("dungeon.py")]
        for info in src.infolist():
            dst.writestr(info, src.read(info.filename))
        dst.writestr(f"{prefix}{EVAL_DIR}/run_check.py", LAUNCHER)
        dst.write(CHECK_SCRIPT, f"{prefix}{EVAL_DIR}/portrait_click_check.py")
    return str(out), prefix.strip("/")


def _extract(zip_path, repo_name, dest):
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)
    return dest / repo_name if repo_name else dest


def _run_launcher(repo):
    env = dict(os.environ, EVAL_CHECK_PYTHON=ensure_check_env())
    p = subprocess.run([sys.executable, str(repo / EVAL_DIR / "run_check.py")], cwd=str(repo), env=env,
                       capture_output=True, text=True, timeout=240)
    return p.stdout


# ---- plumbing tests: no model, no agent runner -------------------------------------------------------------
@pytest.mark.skip(reason="Skipped for efficiency")
def test_launcher_reports_fail_on_the_original_code(eval_zip, tmp_path):
    zip_path, repo_name = eval_zip
    out = _run_launcher(_extract(zip_path, repo_name, tmp_path))
    assert re.search(r"^FAIL:", out, re.M), out[-800:]


@pytest.mark.skip(reason="Skipped for efficiency")
def test_launcher_reports_pass_after_the_known_one_line_fix(eval_zip, tmp_path):
    zip_path, repo_name = eval_zip
    repo = _extract(zip_path, repo_name, tmp_path)
    target = repo / "ui" / "common.py"
    old = "win_w, win_h = pygame.display.get_surface().get_size()"
    text = target.read_text(encoding="utf-8")
    assert old in text, "the line the known fix replaces was not found"
    target.write_text(text.replace(old, "win_w, win_h = surface.get_size()"), encoding="utf-8")
    out = _run_launcher(repo)
    assert re.search(r"^PASS:", out, re.M), out[-800:]


# ---- the agent test ----------------------------------------------------------------------------------------

def make_validator(variant):
    def validator(stdout: str) -> None:
        if re.search(r"^PASS:", stdout, re.M):
            verdict = "pass"
        elif "CHECK_ERROR" in stdout:
            verdict = "check_error"
        else:
            verdict = "fail"
        record = {"label": os.environ.get("EVAL_LABEL", "default") + ":agent", "ts": int(time.time()),
                  "variant": variant, "verdict": verdict, "tail": stdout.strip()[-700:]}
        with open(EVAL_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if verdict != "pass":
            pytest.fail(f"portrait-click check: {verdict}\n{stdout.strip()[-900:]}")
    return validator


@pytest.mark.parametrize("variant", list(PROMPTS))
def test_agent_fixes_fullscreen_portrait_click_without_hint(variant, eval_zip, monkeypatch):
    zip_path, repo_name = eval_zip
    monkeypatch.setenv("EVAL_CHECK_PYTHON", ensure_check_env())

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
        max_calls_limit=60
    )
