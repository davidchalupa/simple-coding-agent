import ast
import pytest

from coding_agent.native_linter import DependencyChecker


def check_source(source):
    checker = DependencyChecker()
    checker.visit(ast.parse(source))
    return checker


@pytest.mark.parametrize("source", [
    # Direct local import
    """
def example():
    import re
    return re.sub(r'\\\\s+', ' ', 'hello')
""",
    # Local from-import
    """
def example():
    from pathlib import Path
    return Path('example.py')
""",
    # Aliased module import
    """
def example():
    import os.path as osp
    return osp.basename('/tmp/example.py')
""",
    # Aliased from-import
    """
def example():
    from pathlib import Path as P
    return P('example.py')
""",
    # Import inside a conditional block
    """
def example(condition):
    if condition:
        import re
    return re.sub(r'\\\\s+', ' ', 'hello')
""",
])
def test_function_local_imports_are_recognized(source):
    checker = check_source(source)

    assert not checker.missing_names


def test_nested_function_import_does_not_leak_into_outer_scope():
    source = """
def outer():
    def inner():
        import re
        return re.compile('hello')

    return re.sub('hello', 'world', 'hello')
"""

    checker = check_source(source)

    # The import inside inner() must not make re available in outer().
    assert "re" in checker.missing_names


def test_outer_function_import_is_available_to_nested_function():
    source = """
def outer():
    import re

    def inner():
        return re.compile('hello')

    return inner()
"""

    checker = check_source(source)

    assert not checker.missing_names
