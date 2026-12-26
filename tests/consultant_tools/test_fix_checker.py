import os

from tests.consultant.test_utils.fix_checker import check_answer, baseline_result

HERE = os.path.join(os.path.dirname(__file__), "..", "consultant")
ZIP_PATH = os.path.abspath(os.path.join(HERE, "test_data", "dungeon.zip"))
CHECK_SCRIPT = os.path.abspath(os.path.join(HERE, "test_data", "checks", "portrait_click_check.py"))
T = "`" * 3  # a code fence, built here so this file contains no literal triple backticks


def answer(*changes):
    parts = ["Here is the fix.\n"]
    for i, (path, before, after) in enumerate(changes, 1):
        parts.append(f"Change {i}: {path}\nReason: test\nBefore:\n{T}python\n{before}\n{T}\n"
                     f"After:\n{T}python\n{after}\n{T}\n")
    return "\n".join(parts)


REFERENCE = [
    ("ui/common.py",
     'def check_party_portrait_click(raw_pos, surface):\n'
     '    """Checks if a click hit any global party portrait and returns the hero index (0-3) or None."""\n'
     '    virt_pos = get_virtual_mouse_pos_from_raw(raw_pos, surface)\n'
     '    for i, rect in enumerate(global_party_portrait_rects):\n'
     '        if rect.collidepoint(virt_pos):\n'
     '            return i\n'
     '    return None',
     'def check_party_portrait_click(virtual_pos, surface):\n'
     '    """Checks if a virtual-space position hit any global party portrait and returns index (0-3) or None."""\n'
     '    if virtual_pos is None:\n'
     '        return None\n'
     '    for i, rect in enumerate(global_party_portrait_rects):\n'
     '        if rect.collidepoint(virtual_pos):\n'
     '            return i\n'
     '    return None'),
    ("dungeon.py",
     '    virtual_pos = window_to_virtual_pos(event.pos, display.window)\n'
     '    if virtual_pos is None:\n'
     '        return\n'
     '\n'
     '    clicked_idx = check_party_portrait_click(virtual_pos, display.game_surface)\n'
     '    if clicked_idx is None:',
     '    virtual_pos = window_to_virtual_pos(event.pos, display.window)\n'
     '    clicked_idx = (\n'
     '        check_party_portrait_click(virtual_pos, display.game_surface)\n'
     '        if virtual_pos is not None\n'
     '        else None\n'
     '    )\n'
     '    if virtual_pos is None or clicked_idx is None:'),
]
ONE_LINER = [("ui/common.py",
              "    win_w, win_h = pygame.display.get_surface().get_size()",
              "    win_w, win_h = surface.get_size()")]
NOOP = [("ui/common.py", "    raw_x, raw_y = raw_pos", "    raw_x, raw_y = raw_pos  # unchanged")]
MISMATCH = [("ui/common.py", "    this line does not exist", "    pass")]


def test_check_is_red_on_original_code():
    code, tail = baseline_result(ZIP_PATH, CHECK_SCRIPT)
    assert code == 1, f"the check must FAIL (exit 1) on the original code, got exit {code}:\n{tail}"


def test_reference_fix_passes():
    r = check_answer(answer(*REFERENCE), ZIP_PATH, CHECK_SCRIPT)
    assert r["verdict"] == "pass", r


def test_known_working_one_liner_passes():
    r = check_answer(answer(*ONE_LINER), ZIP_PATH, CHECK_SCRIPT)
    assert r["verdict"] == "pass", r


def test_noop_change_fails():
    assert check_answer(answer(*NOOP), ZIP_PATH, CHECK_SCRIPT)["verdict"] == "fail"


def test_answer_without_blocks_is_reported():
    assert check_answer("The fix is to change line 36.", ZIP_PATH, CHECK_SCRIPT)["verdict"] == "no_blocks"


def test_unmatched_before_is_reported():
    assert check_answer(answer(*MISMATCH), ZIP_PATH, CHECK_SCRIPT)["verdict"] == "apply_failed"


from tests.consultant.test_utils.fix_checker import _into_repo


def test_into_repo_maps_foreign_absolute_paths_by_suffix(tmp_path):
    (tmp_path / "ui").mkdir()
    (tmp_path / "ui" / "common.py").write_text("x = 1\n")
    assert _into_repo("/tmp/agent_coding_sandbox_x/ui/common.py", str(tmp_path)) == "ui/common.py"
    assert _into_repo("ui/common.py", str(tmp_path)) == "ui/common.py"
    inside = str(tmp_path / "ui" / "common.py")
    assert _into_repo(inside, str(tmp_path)) == inside


def test_absolute_sandbox_path_in_an_answer_is_scored_on_the_fresh_copy():
    changes = [("/tmp/agent_coding_sandbox_deadbeef/" + ONE_LINER[0][0], ONE_LINER[0][1], ONE_LINER[0][2])]
    assert check_answer(answer(*changes), ZIP_PATH, CHECK_SCRIPT)["verdict"] == "pass"
