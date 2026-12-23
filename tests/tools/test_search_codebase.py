import re
from common.tool_definitions import search_codebase


def _repo(tmp_path):
    (tmp_path / "ui").mkdir()
    (tmp_path / "engine").mkdir()
    (tmp_path / "ui" / "common.py").write_text("def check_click(pos):\n    return pos\n")
    (tmp_path / "engine" / "textures.py").write_text(
        "def load_wall_textures():\n    pass\n\ndef load_floor_textures():\n    pass\n")
    (tmp_path / "dungeon.py").write_text("from ui.common import check_click\n" + "x = check_click(1)\n" * 12)
    return tmp_path


def test_paths_are_relative_to_root_not_dir_path(tmp_path):
    repo = _repo(tmp_path)
    out = search_codebase(str(repo / "ui"), "check_click", root=str(repo))
    assert "ui/common.py:1:" in out
    assert not re.search(r"^common\.py:", out, re.M)


def test_file_path_as_dir_path(tmp_path):
    repo = _repo(tmp_path)
    out = search_codebase(str(repo / "ui" / "common.py"), "check_click", root=str(repo))
    assert not out.startswith("Error") and "ui/common.py" in out


def test_file_name_matches_are_listed(tmp_path):
    repo = _repo(tmp_path)
    out = search_codebase(str(repo), "textures", root=str(repo))
    assert "[File names matching]" in out and "engine/textures.py" in out


def test_per_file_cap_keeps_other_files_visible(tmp_path):
    repo = _repo(tmp_path)
    out = search_codebase(str(repo), "check_click", root=str(repo))
    assert len(re.findall(r"^dungeon\.py:\d+:", out, re.M)) <= 5
    assert "more matches in this file" in out
    assert out.index("[Definition]") < out.index("[Other matches]")


def test_natural_language_query_falls_back_to_names(tmp_path):
    repo = _repo(tmp_path)
    out = search_codebase(str(repo), "wall and floor textures", root=str(repo))
    assert out.startswith("No matches found")
    assert "engine/textures.py" in out and "load_wall_textures" in out
