from consultant.engine import _named_paths, _was_attempted, _resolve_named_path


def test_named_paths_keep_directories_and_order():
    q = ("load coding_consultant.py, consultant/engine.py, consultant/import_map.py, "
         "consultant/question_retrieval.py into context")
    assert _named_paths(q) == ["coding_consultant.py", "consultant/engine.py",
                               "consultant/import_map.py", "consultant/question_retrieval.py"]


def test_attempt_matching():
    assert _was_attempted("consultant/engine.py", ["/tmp/x/consultant/engine.py"])
    assert not _was_attempted("consultant/engine.py", ["engine.py"])  # a different path than the one typed
    assert _was_attempted("engine.py", ["consultant/engine.py"])      # typed without a directory
    assert not _was_attempted("a.py", [])


def test_resolve_named_path(tmp_path):
    (tmp_path / "consultant").mkdir()
    (tmp_path / "consultant" / "engine.py").write_text("x")
    (tmp_path / "top.py").write_text("x")
    root = str(tmp_path)
    assert _resolve_named_path("top.py", root) == "top.py"
    assert _resolve_named_path("engine.py", root) == "consultant/engine.py"
    assert _resolve_named_path("consultant/engine.py", root) == "consultant/engine.py"
    assert _resolve_named_path("nope.py", root) == "nope.py"
