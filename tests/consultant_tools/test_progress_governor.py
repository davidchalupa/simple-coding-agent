from consultant.guardrails.progress_governor import ProgressGovernor, MAX_STALLED_ROUNDS


def req(name, **args):
    return {"name": name, "args": args}


def test_new_reads_never_stall_however_long_the_exploration(tmp_path):
    g = ProgressGovernor(str(tmp_path))
    for i in range(30):
        assert g.observe([req("read_file", filepath=f"f{i}.py", start_line=1, max_lines=-1)],
                         True, ["x"], []) == "novel"
    assert g.decide(1000, 65536)[0] is False


def test_identical_repeats_are_warned_twice_then_forced(tmp_path):
    g = ProgressGovernor(str(tmp_path))
    r = req("read_file", filepath="a.py", start_line=857, max_lines=40)
    assert g.observe([r], False, [], []) == "novel"
    for expect_force in (False, False, True):
        assert g.observe([r], False, [], []) == "repeat"
        assert g.decide(1000, 65536)[0] is expect_force


def test_slice_inside_a_full_read_is_a_repeat_other_file_is_novel(tmp_path):
    g = ProgressGovernor(str(tmp_path))
    g.observe([req("read_file", filepath="a.py", start_line=1, max_lines=-1)], True, ["a"], [])
    assert g.observe([req("read_file", filepath="a.py", start_line=58, max_lines=40)], False, [], []) == "repeat"
    assert g.observe([req("read_file", filepath="b.py", start_line=58, max_lines=40)], True, ["b"], []) == "novel"


def test_relative_and_absolute_paths_are_the_same_target(tmp_path):
    g = ProgressGovernor(str(tmp_path))
    g.observe([req("read_symbol", filepath="ui/common.py", symbol_name="f")], True, ["x"], [])
    absolute = str(tmp_path / "ui" / "common.py")
    assert g.observe([req("read_symbol", filepath=absolute, symbol_name="f")], False, [], []) == "repeat"


def test_failed_loads_and_blocked_tools_stall(tmp_path):
    g = ProgressGovernor(str(tmp_path))
    for i in range(MAX_STALLED_ROUNDS - 1):
        assert g.observe([req("read_file", filepath=f"missing{i}.py", start_line=1, max_lines=-1)],
                         False, [], ["missing"]) == "useless"
    assert g.observe([req("write_file", filepath="a.py", content="x")], False, [], []) == "useless"
    assert g.decide(1000, 65536)[0] is True


def test_headroom_warns_once_then_forces(tmp_path):
    g = ProgressGovernor(str(tmp_path))
    g.observe([req("list_tree", dir_path=".")], True, [], [])
    ctx = 50000  # reserve = 11000; heads-up below 17600 free
    assert g.decide(ctx - 20000, ctx) == (False, None, None)
    force, _, note = g.decide(ctx - 15000, ctx)
    assert not force and note and "filling up" in note
    assert g.decide(ctx - 15000, ctx)[2] is None
    assert g.decide(ctx - 10000, ctx)[0] is True
