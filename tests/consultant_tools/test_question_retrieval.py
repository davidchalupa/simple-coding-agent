from types import SimpleNamespace
from consultant.tools.question_retrieval import retrieve_for_question

QUESTION = "clicking on the party member avatar does not work after I switch to fullscreen mode, why?"


def _repo(tmp_path):
    (tmp_path / "ui").mkdir()
    (tmp_path / "ui" / "common.py").write_text(
        'def check_party_portrait_click(pos, surface):\n    """Checks if a click hit any party portrait."""\n'
        '    return None\n\n\ndef get_fonts():\n    """Returns fonts."""\n    return 1\n')
    (tmp_path / "dungeon.py").write_text(
        "def handle_mouse_click(event):\n    return event\n\n\ndef toggle_fullscreen():\n    return True\n")
    return tmp_path


def _state(root, cache=None):
    return SimpleNamespace(session_cwd=str(root), consult_read_cache=cache or {})


def test_matching_symbol_is_retrieved(tmp_path):
    repo = _repo(tmp_path)
    block, labels = retrieve_for_question(QUESTION, _state(repo))
    assert labels == ["ui/common.py::check_party_portrait_click"]
    assert "def check_party_portrait_click" in block


def test_fully_loaded_file_is_skipped(tmp_path):
    repo = _repo(tmp_path)
    key = ("read_file", str(repo / "ui" / "common.py"), None, 1, -1)
    block, labels = retrieve_for_question(QUESTION, _state(repo, {key: "x"}))
    assert block == "" and labels == []


def test_short_or_unrelated_questions_retrieve_nothing(tmp_path):
    repo = _repo(tmp_path)
    assert retrieve_for_question("fix it", _state(repo))[0] == ""
    assert retrieve_for_question("how do I bake sourdough bread at home please", _state(repo))[0] == ""
