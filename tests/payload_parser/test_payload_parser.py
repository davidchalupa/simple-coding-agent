import pytest
import json

from coding_agent.payload_parser import parse_robust_tool_call
from coding_agent.payload_parser import extract_tool_call


def test_write_file_normal_json_escapes():
    tool_json = (
        '{"name":"write_file","args":{"filepath":"example.py",'
        '"content":"def hello():\\n    print(\\"hello\\")\\n"}}'
    )

    result = parse_robust_tool_call(tool_json, tool_json)

    assert result["name"] == "write_file"
    assert result["args"]["filepath"] == "example.py"
    assert result["args"]["content"] == (
        'def hello():\n'
        '    print("hello")\n'
    )


def test_write_file_double_escaped_newlines():
    tool_json = (
        '{"name":"write_file","args":{"filepath":"example.py",'
        '"content":"def hello():\\\\n    print(\\"hello\\")\\\\n"}}'
    )

    result = parse_robust_tool_call(tool_json, tool_json)

    assert result["args"]["content"] == (
        'def hello():\n'
        '    print("hello")\n'
    )


def test_write_file_literal_backslash_n_is_preserved():
    tool_json = (
        '{"name":"write_file","args":{"filepath":"example.py",'
        '"content":"print(\\"\\\\n\\")\\n"}}'
    )

    result = parse_robust_tool_call(tool_json, tool_json)

    assert result["args"]["content"] == 'print("\\n")\n'



def test_write_file_multiline_python_with_quotes():
    tool_json = (
        '{"name":"write_file","args":{"filepath":"example.py",'
        '"content":"def foo(x):\\n'
        '    if x == \\"hello\\":\\n'
        '        return \\"world\\"\\n"}}'
    )

    result = parse_robust_tool_call(tool_json, tool_json)

    assert result["args"]["content"] == (
        'def foo(x):\n'
        '    if x == "hello":\n'
        '        return "world"\n'
    )


def test_replace_lines_json_content():
    tool_json = (
        '{"name":"replace_lines","args":{'
        '"filepath":"example.py",'
        '"start_line":10,'
        '"end_line":12,'
        '"expected_start_snippet":"def foo():",'
        '"expected_end_snippet":"def bar():",'
        '"content":"def replacement():\\n    return 42\\n"'
        '}}'
    )

    result = parse_robust_tool_call(tool_json, tool_json)

    assert result["name"] == "replace_lines"
    assert result["args"]["start_line"] == 10
    assert result["args"]["end_line"] == 12
    assert result["args"]["content"] == (
        'def replacement():\n'
        '    return 42\n'
    )


def test_replace_lines_external_payload():
    tool_json = (
        '{"name":"replace_lines","args":{'
        '"filepath":"example.py",'
        '"start_line":10,'
        '"end_line":12,'
        '"expected_start_snippet":"def foo():",'
        '"expected_end_snippet":"def bar():"'
        '}}'
    )

    response = (
        '<tool_call>'
        + tool_json
        + '</tool_call>'
        '<payload>\n'
        'def replacement():\n'
        '    print("hello")\n'
        '</payload>'
    )

    result = parse_robust_tool_call(
        response,
        tool_json,
        search_start=response.index("</tool_call>") + len("</tool_call>")
    )

    assert result["name"] == "replace_lines"
    assert result["args"]["content"] == (
        'def replacement():\n'
        '    print("hello")'
    )

def test_write_file_escaping_heavy_python_content():
    tool_json = (
        '{"name":"write_file","args":{"filepath":"example.py",'
        '"content":"import re\\n'
        'path = \\"C:\\\\\\\\Users\\\\\\\\test\\\\\\\\file.py\\"\\n'
        'pattern = re.compile(r\\"^foo\\\\\\\\d+$\\")\\n'
        'text = \\"line1\\\\nline2\\"\\n'
        'print(text)\\n"}}'
    )

    result = parse_robust_tool_call(tool_json, tool_json)

    assert result["args"]["content"] == (
        'import re\n'
        'path = "C:\\\\Users\\\\test\\\\file.py"\n'
        'pattern = re.compile(r"^foo\\\\d+$")\n'
        'text = "line1\\nline2"\n'
        'print(text)\n'
    )

def test_replace_lines_payload_with_blank_lines_and_indentation():
    tool_json = (
        '{"name":"replace_lines","args":{'
        '"filepath":"example.py",'
        '"start_line":10,'
        '"end_line":15,'
        '"expected_start_snippet":"def foo():",'
        '"expected_end_snippet":"def bar():"'
        '}}'
    )

    response = (
        '<tool_call>' + tool_json + '</tool_call>'
        '<payload>\n'
        'def replacement():\n'
        '    value = "hello"\n'
        '\n'
        '    return value\n'
        '</payload>'
    )

    result = parse_robust_tool_call(
        response,
        tool_json,
        search_start=response.index("</tool_call>") + len("</tool_call>")
    )

    assert result["args"]["content"] == (
        'def replacement():\n'
        '    value = "hello"\n'
        '\n'
        '    return value'
    )

def test_write_file_double_escaped_newlines_with_python_string_literal():
    tool_json = (
        '{"name":"write_file","args":{"filepath":"benchmark.py",'
        '"content":"import random\\\\n'
        'print(\\"hello\\\\nworld\\")\\\\n'
        'print(\\"done\\")"}}'
    )

    result = parse_robust_tool_call(tool_json, tool_json)

    assert result["args"]["content"] == (
        'import random\n'
        'print("hello\\nworld")\n'
        'print("done")'
    )

def test_write_file_double_escaped_newlines_with_single_quoted_python_string_literal():
    tool_json = (
        '{"name":"write_file","args":{"filepath":"benchmark.py",'
        '"content":"import sys\\\\n'
        "QApplication.clipboard().setText('\\\\n'.join(tsv_data))\\\\n"
        "print('done')\"}}"
    )

    result = parse_robust_tool_call(tool_json, tool_json)

    assert result["args"]["content"] == (
        'import sys\n'
        "QApplication.clipboard().setText('\\n'.join(tsv_data))\n"
        "print('done')"
    )

def test_extract_write_file_with_trailing_explanation():
    response = (
        "Sure, let's write the file.\n\n"
        "```json\n"
        '{"name": "write_file", "args": {'
        '"filepath": "test_trap.py", '
        '"content": "import unittest\\n"'
        "}}\n"
        "```\n\n"
        "This script defines the requested unit tests.\n"
    )

    result = extract_tool_call(response)

    assert result is not None
    assert result["name"] == "write_file"
    assert result["args"]["filepath"] == "test_trap.py"
    assert result["args"]["content"] == "import unittest\n"

def test_extract_tool_call_rejects_documentation_example():
    response = (
        "For example, you can use the following tool call:\n\n"
        "```json\n"
        '{"name": "write_file", "args": {'
        '"filepath": "example.py", '
        '"content": "print(1)"'
        "}}\n"
        "```\n\n"
        "This illustrates the expected format.\n"
    )

    result = extract_tool_call(response)

    assert result is None

def test_append_file_handle_json_decode_error_with_backslash_quote_escapes():
    # Malformed JSON escape (\') in a string field forces fallback/repair path,
    # while content contains backslash-quote pairs that must compile as valid Python.
    tool_json = (
        '{"name":"append_file","args":{'
        '"filepath":"simple_coding_agent.py",'
        '"note":"bad \\\' escape",'
        '"content":"def helper():\\n'
        '    msg = \\"use \\\\\\\\\' or \\\\\\\\\' in code\\"\\n'
        '    return msg\\n"'
        '}}'
    )

    expected_content = (
        "def helper():\n"
        '    msg = "use \\\\\' or \\\\\' in code"\n'
        "    return msg\n"
    )

    result = parse_robust_tool_call(tool_json, tool_json)

    assert result["name"] == "append_file"
    assert result["args"]["filepath"] == "simple_coding_agent.py"
    assert result["args"]["content"] == expected_content
    compile(result["args"]["content"], "<test_append_file>", "exec")

def test_append_file_fallback_preserves_start_line():
    # Invalid JSON escape (\') forces the fallback parser.
    # start_line must survive fallback argument extraction.
    tool_json = (
        '{"name":"append_file","args":{'
        '"filepath":"simple_coding_agent.py",'
        '"start_line":516,'
        '"note":"bad \\\' escape",'
        '"content":"def helper():\\n'
        '    return 42\\n"'
        '}}'
    )

    result = parse_robust_tool_call(tool_json, tool_json)

    assert result["name"] == "append_file"
    assert result["args"]["filepath"] == "simple_coding_agent.py"
    assert result["args"]["start_line"] == 516
    assert result["args"]["content"] == (
        "def helper():\n"
        "    return 42\n"
    )

def test_append_file_raw_newline_with_backslash_quote_escapes():
    import json

    # Reproduction of the actual append_file payload from the execution log.
    # Do not normalize, re-encode, or otherwise modify this fixture.
    tool_json = r'''{
        "name": "append_file",
        "args": {
            "filepath": "simple_coding_agent.py",
            "content": "\n\ndef handle_json_decode_error(state, agent_flags, e):\n    agent_flags.record_hit(\"json_decode_error\", state.track_guardrail_hits)\n    print(f\"\\n❌ [Parser Interceptor] Caught JSON error, feeding back to agent...\")\n    error_msg = (\n        f\"⚠️ ACTION FAILED: Your tool call was NOT executed because the JSON is invalid.\\n\"\n        f\"JSON Error: {str(e)}\\n\\n\"\n        f\"Hint: In JSON, you cannot escape single quotes like \\\\\'. To put a literal backslash \"\n        \"and a quote in Python code via JSON, you must double-escape the backslash: \\\\\\\\', \"\n        f\"or avoid illegal JSON escape sequences. Please fix your JSON and try again.\"\n    )\n    error_msg += (\n        \"\\n\\nDo NOT explain this error in prose. Do NOT tell the user to run any command \"\n        \"manually — you have a `run_cmd` tool for that and must use it yourself. \"\n        \"Immediately retry with a single corrected {...} block \"\n        \"and nothing else.\"\n    )\n    state.messages.append({\"role\": \"user\", \"content\": error_msg})\n\n    agent_flags.consecutive_errors += 1\n    if agent_flags.consecutive_errors >= 3:\n        print(\"🛑 [Circuit Breaker] Agent stuck in JSON formatting loop. Forcing exit.\")\n        return TurnStatus.END_TURN\n\n    return TurnStatus.TRY_AGAIN",
            "start_line": 516
        }
    }'''

    expected_content = r'''

def handle_json_decode_error(state, agent_flags, e):
    agent_flags.record_hit("json_decode_error", state.track_guardrail_hits)
    print(f"\n❌ [Parser Interceptor] Caught JSON error, feeding back to agent...")
    error_msg = (
        f"⚠️ ACTION FAILED: Your tool call was NOT executed because the JSON is invalid.\n"
        f"JSON Error: {str(e)}\n\n"
        f"Hint: In JSON, you cannot escape single quotes like \\'. To put a literal backslash "
        "and a quote in Python code via JSON, you must double-escape the backslash: \\\\', "
        f"or avoid illegal JSON escape sequences. Please fix your JSON and try again."
    )
    error_msg += (
        "\n\nDo NOT explain this error in prose. Do NOT tell the user to run any command "
        "manually — you have a `run_cmd` tool for that and must use it yourself. "
        "Immediately retry with a single corrected {...} block "
        "and nothing else."
    )
    state.messages.append({"role": "user", "content": error_msg})

    agent_flags.consecutive_errors += 1
    if agent_flags.consecutive_errors >= 3:
        print("🛑 [Circuit Breaker] Agent stuck in JSON formatting loop. Forcing exit.")
        return TurnStatus.END_TURN

    return TurnStatus.TRY_AGAIN'''

    # Verify that this fixture genuinely requires the fallback parser.
    with pytest.raises(json.JSONDecodeError):
        json.loads(tool_json, strict=False)

    result = parse_robust_tool_call(tool_json, tool_json)

    assert result["name"] == "append_file"
    assert result["args"]["filepath"] == "simple_coding_agent.py"

    # Structural newlines must be actual newlines.
    # Escaped newlines inside Python string literals must remain escaped.
    assert result["args"]["content"] == expected_content

    # The reconstructed source must be valid Python.
    compile(result["args"]["content"], "<test_append_file_raw_nl>", "exec")


SNIPPETS = {
    "escaped_apostrophes": r'''def show():
    print('\nCurrent board (\'. = covered, \'F\' = flag):\n')
''',
    "apostrophe_in_comment": r'''def show():
    # the user's turn
    print('a\nb')
''',
    "double_quoted_escapes": r'''def show():
    print("He said \"hi\"\n")
''',
    "docstring_and_regex": r'''def show():
    """Don't panic. Uses 'c' or 'f'."""
    return re.sub(r'\d+\n', '', text)
''',
    "windows_path": r'''PATH = 'C:\temp\new'
''',
}


def _call(name, args):
    payload = json.dumps({"name": name, "args": args})
    return extract_tool_call(f"<tool_call>{payload}</tool_call>")


@pytest.mark.parametrize("key", SNIPPETS)
def test_write_file_round_trips_validly_encoded_content(key):
    src = SNIPPETS[key]
    assert _call("write_file", {"filepath": "a.py", "content": src})["args"]["content"] == src


@pytest.mark.parametrize("key", SNIPPETS)
def test_replace_lines_round_trips_validly_encoded_content(key):
    src = SNIPPETS[key]
    call = _call("replace_lines", {"filepath": "a.py", "start_line": 1, "end_line": 2, "content": src})
    assert call["args"]["content"] == src


@pytest.mark.parametrize("key", SNIPPETS)
def test_patch_file_round_trips_validly_encoded_content(key):
    src = SNIPPETS[key]
    call = _call("patch_file", {"filepath": "a.py", "old_content": src, "new_content": src + "# x\n"})
    assert call["args"]["old_content"] == src and call["args"]["new_content"] == src + "# x\n"