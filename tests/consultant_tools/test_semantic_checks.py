from consultant.guardrails.change_verifier import _undefined_names, change_problems, lacks_change_blocks, T


def _answer(*changes):
    out = ""
    for i, (path, before, after) in enumerate(changes, 1):
        out += (f"Change {i}: {path}\nReason: x\nBefore:\n{T}python\n{before}\n{T}\n"
                f"After:\n{T}python\n{after}\n{T}\n")
    return out


def _repo(tmp_path):
    (tmp_path / "ui").mkdir()
    (tmp_path / "ui" / "common.py").write_text("def check(pos, surface):\n    return pos\n")
    (tmp_path / "main.py").write_text("from ui.common import check\n\n\ndef handle(p, s):\n    return check(p, s)\n")
    return str(tmp_path)


def test_new_undefined_names_are_found_differentially():
    old = "def f(raw):\n    x, y = raw\n    return x + y\n"
    new = "def f(raw):\n    return x + y\n"
    assert _undefined_names(new) - _undefined_names(old) == {"x", "y"}


def test_builtins_imports_and_module_names_are_not_undefined():
    src = "import os\nK = 1\n\n\ndef f(a):\n    return len(a) + K + os.sep.count('x')\n"
    assert _undefined_names(src) == set()


def test_call_with_too_many_arguments_is_reported(tmp_path):
    repo = _repo(tmp_path)
    ans = _answer(("main.py", "    return check(p, s)", "    return check(p, s, 1)"))
    assert any("accepts at most 2" in p for p in change_problems(ans, repo))


def test_call_that_fits_a_signature_changed_by_the_same_answer_is_fine(tmp_path):
    repo = _repo(tmp_path)
    ans = _answer(
        ("ui/common.py", "def check(pos, surface):", "def check(pos, surface, flag=False):"),
        ("main.py", "    return check(p, s)", "    return check(p, s, flag=True)"),
    )
    assert change_problems(ans, repo) == []


def test_change_introducing_an_undefined_name_is_reported(tmp_path):
    repo = _repo(tmp_path)
    ans = _answer(("ui/common.py", "    return pos", "    return pos + offset"))
    assert any("new undefined name(s)" in p and "offset" in p for p in change_problems(ans, repo))


def test_missing_blocks_are_reported_only_when_required(tmp_path):
    repo = _repo(tmp_path)
    prose = "## Minimal fix\n\n" + T + "python\nx = 1\n" + T + "\n"
    assert lacks_change_blocks(prose) and not lacks_change_blocks("The cause is in common.py; nothing to change.")
    assert change_problems(prose, repo) == []
    assert len(change_problems(prose, repo, require_blocks=True)) == 1


from consultant.guardrails.change_verifier import parse_change_blocks, T

B, A = "def f(a):\n    return a", "def f(a):\n    return a + 1"
EXPECT = [("ui/common.py", B, A)]


def _blocks(text):
    return [(b["path"], b["before"], b["after"]) for b in parse_change_blocks(text)]


def _answer(header, before_open, before_close, after_open, after_close):
    return (f"{header}\nReason: x\nBefore:\n{before_open}{B}{before_close}\nAfter:\n{after_open}{A}{after_close}\n")


def test_plain_format_still_parses():
    assert _blocks(_answer("Change 1: ui/common.py", T + "python\n", "\n" + T, T + "python\n", "\n" + T)) == EXPECT


def test_answer_wrapped_in_tool_call_tags():
    text = _answer('<tool_call>{"name": "Change 1: ui/common.py"}', T + "\n", "\n" + T, T + "\n", "\n" + T + "</tool_call>")
    assert _blocks(text) == EXPECT


def test_fences_glued_to_the_code():
    assert _blocks(_answer("Change 1: ui/common.py", T, T, T, T)) == EXPECT


def test_bold_header():
    assert _blocks(_answer("**Change 1: ui/common.py**", T + "python\n", "\n" + T, T + "python\n", "\n" + T)) == EXPECT


def test_inline_backticks_in_prose_are_left_alone():
    text = ("Use `get_size()` instead.\n\nChange 1: a.py\nReason: x\nBefore:\n" + T + "\nx = 1\n" + T +
            "\nAfter:\n" + T + "\nx = 2\n" + T + "\n")
    assert _blocks(text) == [("a.py", "x = 1", "x = 2")]


def test_fix_request_without_blocks_is_a_problem(tmp_path):
    repo = _repo(tmp_path)
    prose = "The cause is the function ignoring its surface parameter, so it should use it. " * 6
    assert change_problems(prose, repo, require_blocks=True) == []
    assert len(change_problems(prose, repo, require_blocks=True, fix_requested=True)) == 1
    assert change_problems("Short answer.", repo, require_blocks=True, fix_requested=True) == []
