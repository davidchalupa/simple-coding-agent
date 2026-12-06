import os
import ast
import builtins
import re


def attempt_quote_delimiter_fix(filepath, error_line_no):
    """
    Narrow, deterministic repair for a specific recurring failure: a line uses
    single-quote string delimiters but the string's own content contains an
    unescaped literal single quote (e.g. print('Use 'c' to click')). If the
    line contains no double quotes at all, it's almost always safe to swap
    the outer delimiters to double quotes instead of trying to escape the
    inner ones.

    Returns True if a fix was applied and the file was rewritten, else False.
    """
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        if error_line_no < 1 or error_line_no > len(lines):
            return False

        idx = error_line_no - 1
        line = lines[idx]

        # Bail out if the line contains any double quote already -- ambiguous,
        # don't guess.
        if '"' in line:
            return False

        # Heuristic: only proceed if there are enough single-quote characters
        # to indicate a genuinely broken multi-quote string, not ordinary code.
        if line.count("'") < 4:
            return False

        first = line.find("'")
        last = line.rfind("'")
        if first == -1 or first == last:
            return False

        inner = line[first + 1:last]
        # Un-escape any already-escaped single quotes the model may have
        # inserted, since they're no longer needed once we swap to double
        # quotes as the delimiter.
        inner = inner.replace("\\'", "'")

        new_line = line[:first] + '"' + inner + '"' + line[last + 1:]

        candidate_lines = lines[:]
        candidate_lines[idx] = new_line
        candidate_source = ''.join(candidate_lines)

        try:
            ast.parse(candidate_source)
        except SyntaxError:
            return False  # Fix didn't actually resolve it; don't apply.

        with open(filepath, 'w', encoding='utf-8') as f:
            f.writelines(candidate_lines)

        return True

    except Exception:
        return False


class DependencyChecker(ast.NodeVisitor):
    def __init__(self):
        self.missing_names = set()
        self.global_names = set(dir(builtins))
        self.scopes = [self.global_names]
        self.allowed_symbols = ['__file__']

        # NEW: Track function signatures to catch hallucinated arguments
        self.function_signatures = {}  # name -> (min_args, max_args, has_varargs)
        self.arity_errors = []

    def visit_Module(self, node):
        checker_instance = self

        class GlobalVisitor(ast.NodeVisitor):
            def __init__(self, global_names):
                self.global_names = global_names

            def visit_FunctionDef(self, n):
                self.global_names.add(n.name)

                # --- NEW: Calculate Arity (Argument Count) ---
                defaults_count = len(n.args.defaults)
                pos_args = len(getattr(n.args, 'posonlyargs', [])) + len(n.args.args)
                min_args = pos_args - defaults_count
                max_args = pos_args
                has_varargs = bool(n.args.vararg or n.args.kwarg)

                checker_instance.function_signatures[n.name] = (min_args, max_args, has_varargs)
                # Stop traversal

            def visit_AsyncFunctionDef(self, n):
                self.visit_FunctionDef(n)  # Share arity logic

            def visit_Name(self, n):
                if isinstance(n.ctx, ast.Store):
                    self.global_names.add(n.id)

            def visit_ClassDef(self, n):
                self.global_names.add(n.name)

            def visit_Import(self, n):
                for alias in n.names:
                    self.global_names.add((alias.asname or alias.name).split('.')[0])

            def visit_ImportFrom(self, n):
                for alias in n.names:
                    self.global_names.add(alias.asname or alias.name)

        GlobalVisitor(self.global_names).visit(node)
        self.generic_visit(node)

    # --- NEW: Catch Function Call Argument Mismatches ---
    def visit_Call(self, node):
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
            if func_name in self.function_signatures:
                min_args, max_args, has_varargs = self.function_signatures[func_name]

                # If there are *args, **kwargs, or keyword arguments in the call,
                # we skip the strict arity check to avoid false positives.
                has_starred = any(isinstance(a, ast.Starred) for a in node.args)
                if not has_varargs and not has_starred and not node.keywords:
                    passed_args = len(node.args)
                    if passed_args < min_args or passed_args > max_args:
                        expected = min_args if min_args == max_args else f"{min_args}-{max_args}"
                        self.arity_errors.append(
                            f"Function '{func_name}' expects {expected} positional arguments, but was called with {passed_args}.")
        self.generic_visit(node)

    def _add_to_scope(self, node, scope_set):
        """Recursively extract variable names from assignments."""
        if isinstance(node, ast.Name):
            scope_set.add(node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            for elt in node.elts:
                self._add_to_scope(elt, scope_set)

    def _get_locals(self, node):
        """Finds all locally assigned variables in a block to prevent false forward-reference errors."""
        local_vars = set()

        class LocalVisitor(ast.NodeVisitor):
            def visit_Name(self, n):
                if isinstance(n.ctx, ast.Store):
                    local_vars.add(n.id)

            def visit_arg(self, n):
                local_vars.add(n.arg)

            def visit_ExceptHandler(self, n):
                if n.name:
                    local_vars.add(n.name)
                self.generic_visit(n)

            def visit_FunctionDef(self, n):
                local_vars.add(n.name)
                # Do not bleed into nested function body

            def visit_AsyncFunctionDef(self, n):
                local_vars.add(n.name)
                # Do not bleed into nested function body

            def visit_ClassDef(self, n):
                local_vars.add(n.name)
                # Do not bleed into nested class body

            def visit_Import(self, n):
                for alias in n.names:
                    local_vars.add(
                        alias.asname or alias.name.split('.')[0]
                    )

            def visit_ImportFrom(self, n):
                for alias in n.names:
                    if alias.name != '*':
                        local_vars.add(alias.asname or alias.name)

        for stmt in getattr(node, 'body', []):
            LocalVisitor().visit(stmt)
        return local_vars

    def visit_FunctionDef(self, node):
        # 1. Get locally assigned variables
        local_vars = self._get_locals(node)

        # 2. Add function arguments to local scope
        for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
            local_vars.add(arg.arg)
        if node.args.vararg:
            local_vars.add(node.args.vararg.arg)
        if node.args.kwarg:
            local_vars.add(node.args.kwarg.arg)

        # 3. Push new scope onto the stack
        self.scopes.append(local_vars)

        # 4. Visit function body
        for stmt in node.body:
            self.visit(stmt)

        # 5. Pop scope after exiting function
        self.scopes.pop()

    def visit_AsyncFunctionDef(self, node):
        self.visit_FunctionDef(node)

    def visit_ClassDef(self, node):
        self.scopes.append(self._get_locals(node))
        for stmt in node.body:
            self.visit(stmt)
        self.scopes.pop()

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load):
            # Check if variable is available in any accessible scope (Local -> Enclosing -> Global)
            found = False
            for scope in reversed(self.scopes):
                if node.id in scope:
                    found = True
                    break
            if not found and node.id not in self.allowed_symbols:
                self.missing_names.add(node.id)
        self.generic_visit(node)


def find_symbol_definitions(workspace_dir, missing_names):
    """Scans sibling Python files to find where missing names are defined."""
    found_locations = {name: [] for name in missing_names}
    for root, dirs, files in os.walk(workspace_dir):
        dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ('venv', '__pycache__', 'env')]
        for file in files:
            if file.endswith('.py'):
                file_path = os.path.join(root, file)
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        source = f.read()
                    tree = ast.parse(source, filename=file_path)
                    for node in ast.walk(tree):
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                            if node.name in missing_names:
                                found_locations[node.name].append(os.path.relpath(file_path, workspace_dir))
                        elif isinstance(node, ast.Assign):
                            for target in node.targets:
                                if isinstance(target, ast.Name) and target.id in missing_names:
                                    found_locations[target.id].append(os.path.relpath(file_path, workspace_dir))
                except Exception:
                    pass
    return found_locations


def check_python_syntax_and_imports(filepath, workspace_dir=None, source_code=None):
    if not filepath.endswith('.py'):
        return None

    if workspace_dir is None:
        workspace_dir = os.path.dirname(os.path.abspath(filepath))

    try:
        if source_code is None:
            with open(filepath, 'r', encoding='utf-8') as f:
                source_code = f.read()

        tree = ast.parse(source_code, filename=filepath)
        checker = DependencyChecker()
        checker.visit(tree)

        error_msg = ""

        # 1. Check for arity errors (The exact bug you encountered!)
        if checker.arity_errors:
            error_msg += "Linter Error: Function signature mismatch detected:\n"
            for err in checker.arity_errors:
                error_msg += f"  - {err}\n"
            error_msg += "Check if you accidentally called the wrong function or missed an argument.\n\n"

        # 2. Check for missing names
        if checker.missing_names:
            error_msg += f"Linter Error: The following names/modules are used but never imported or defined: {list(checker.missing_names)}\n"
            locations = find_symbol_definitions(workspace_dir, checker.missing_names)
            hints = []
            for name, paths in locations.items():
                if paths:
                    module_names = [p.replace('.py', '').replace(os.sep, '.') for p in paths]
                    hints.append(f"  - '{name}' is defined in: {', '.join(paths)} (import via `{module_names[0]}`)")
            if hints:
                error_msg += "[Workspace Hints - Do not guess, use these]:\n" + "\n".join(hints)
            else:
                error_msg += "[Workspace Hints]: Could not find definitions for these symbols."

        return error_msg.strip() if error_msg else None

    except SyntaxError as e:
        return f"SyntaxError on line {e.lineno}: {e.msg}\n{e.text}"
    except Exception as e:
        return f"Linter error: {e}"
