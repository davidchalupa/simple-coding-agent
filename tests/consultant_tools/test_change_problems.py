import os

from consultant.change_verifier import change_problems

T = "`" * 3  # a code fence, built here so this file contains no literal triple backticks


def _repo(tmp_path):
    (tmp_path / "ui").mkdir()
    (tmp_path / "ui" / "common.py").write_text("def f(s):\n    w, h = get()\n    return w\n")
    return str(tmp_path)


def _answer(before):
    return ("Change 1: ui/common.py\nReason: test\nBefore:\n" + T + "python\n" + before + "\n" + T +
            "\nAfter:\n" + T + "python\n    w, h = s.get_size()\n" + T + "\n")


def test_good_answer_has_no_problems(tmp_path):
    assert change_problems(_answer("    w, h = get()"), _repo(tmp_path)) == []


def test_unmatched_before_is_a_problem(tmp_path):
    problems = change_problems(_answer("    w, h = gett()"), _repo(tmp_path))
    assert len(problems) == 1 and "Before not found" in problems[0]


def test_answer_without_blocks_has_no_problems(tmp_path):
    assert change_problems("Change line 2 to use s.get_size().", _repo(tmp_path)) == []
