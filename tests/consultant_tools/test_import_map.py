from consultant.tools.import_map import local_import_map


def test_import_map_resolves_local_imports(tmp_path):
    (tmp_path / "ui").mkdir()
    (tmp_path / "ui" / "__init__.py").write_text("")
    (tmp_path / "ui" / "common.py").write_text("X = 1\n\ndef check_click(p):\n    return p\n\nclass Panel:\n    pass\n")
    (tmp_path / "dungeon.py").write_text(
        "import os\nimport pygame\nfrom ui.common import check_click, Panel, X\nfrom ui import common\n")
    out = local_import_map(str(tmp_path / "dungeon.py"), str(tmp_path))
    assert "ui/common.py" in out
    assert "check_click [3]" in out and "Panel [6]" in out
    assert "pygame" not in out and "os:" not in out


def test_no_local_imports_gives_empty_block(tmp_path):
    (tmp_path / "a.py").write_text("import os\nprint(os.getcwd())\n")
    assert local_import_map(str(tmp_path / "a.py"), str(tmp_path)) == ""


def test_syntax_error_file_is_ignored(tmp_path):
    (tmp_path / "bad.py").write_text("def broken(:\n")
    assert local_import_map(str(tmp_path / "bad.py"), str(tmp_path)) == ""
