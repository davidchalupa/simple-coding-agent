import io
import logging
import os
import shutil
import sys
import tempfile
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import pytest

import coding_consultant


class _TeeStream:
    """Duplicates writes to an underlying stream and an in-memory buffer."""

    def __init__(self, original_stream):
        self.original_stream = original_stream
        self.buffer = io.StringIO()

    def write(self, data):
        self.original_stream.write(data)
        self.buffer.write(data)

    def flush(self):
        self.original_stream.flush()
        self.buffer.flush()

    def getvalue(self):
        return self.buffer.getvalue()


class _ListLogHandler(logging.Handler):
    """Captures formatted log records emitted during a test run."""

    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(self.format(record))

    def getvalue(self):
        return "\n".join(self.records)


def _snapshot_state_attrs(state, names):
    return {name: getattr(state, name) for name in names if hasattr(state, name)}


def _restore_state_attrs(state, snapshot):
    for name, value in snapshot.items():
        setattr(state, name, value)


def run_read_only_coding_task_test(
        input_queue,
        zip_file_path=None,
        repo_name=None,
        setup_sandbox_hook=None,
        target_file_path=None,
        check_for_change=False,
        max_calls_limit=50,
        working_directory=None,
        consultant_output_validator=None,
        on_output=None,
        capture_logs=True,
):
    """
    Drop-in runner for read-only consultant tasks. Extracts a repo or runs a setup hook,
    streams and captures output, restores global state/cwd, and runs an optional
    consultant_output_validator(output_text) callback.
    """
    validator = consultant_output_validator or on_output
    print("🧪 Starting Automated Read-Only Agent Coding Task Test...", flush=True)

    original_cwd = os.getcwd()
    test_sandbox = tempfile.mkdtemp(prefix="agent_coding_sandbox_")
    state_snapshot = _snapshot_state_attrs(
        coding_consultant.state,
        ("session_cwd", "force_testing", "active_mode"),
    )

    log_handler = None
    root_logger = logging.getLogger()
    if capture_logs:
        log_handler = _ListLogHandler()
        log_handler.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))
        root_logger.addHandler(log_handler)

    try:
        # --- Environment Setup ---
        if zip_file_path:
            source_zip_path = os.path.abspath(os.path.join(original_cwd, zip_file_path))
            if not os.path.exists(source_zip_path):
                pytest.fail(f"Real target zip file not found at: {source_zip_path}")

            with zipfile.ZipFile(source_zip_path, "r") as zip_ref:
                zip_ref.extractall(test_sandbox)
        elif setup_sandbox_hook:
            setup_sandbox_hook(test_sandbox)

        repo_sandbox = working_directory or (
            os.path.join(test_sandbox, repo_name) if repo_name else test_sandbox
        )

        # Snapshot pristine file if we are checking for modifications
        pristine_contents = {}
        if check_for_change and target_file_path:
            sandbox_dest_path = os.path.join(repo_sandbox, target_file_path)
            if os.path.exists(sandbox_dest_path):
                with open(sandbox_dest_path, "r", encoding="utf-8") as f:
                    pristine_contents[sandbox_dest_path] = f.read()

        # State Injection (copy queue so parametrized/reused inputs are not mutated)
        queued_inputs = list(input_queue)
        coding_consultant.state.consult_read_cache.clear()
        coding_consultant.state.session_cwd = repo_sandbox
        coding_consultant.state.force_testing = True
        coding_consultant.state.active_mode = "code"

        safety_counter = {"calls": 0, "max_calls": max_calls_limit}

        def smart_input_mocker(prompt=""):
            safety_counter["calls"] += 1
            if safety_counter["calls"] > safety_counter["max_calls"]:
                print("\n🛑 [Test Overload] Too many input calls. Forcing exit.", flush=True)
                return "/quit"

            prompt_str = str(prompt).lower()
            if "allow" in prompt_str or "y/n" in prompt_str:
                print("\n🤖 [Automated Test] Auto-approving tool execution: 'y'", flush=True)
                return "y"

            if queued_inputs:
                next_input = queued_inputs.pop(0)
                print(f"\n⌨️  [Automated Test] Typing: {next_input}", flush=True)
                return next_input

            if "error" in prompt_str or "json" in prompt_str or "failed" in prompt_str:
                print("\n⚠️ [Automated Test] Agent hit an error (likely truncated JSON). Triggering retry.", flush=True)
                return "Your output was truncated or invalid. Please write the file again, but keep it brief and DO NOT repeat lines."

            return "/quit"

        tee_stdout = _TeeStream(sys.stdout)
        tee_stderr = _TeeStream(sys.stderr)

        os.chdir(repo_sandbox)

        with patch("builtins.input", side_effect=smart_input_mocker), \
             redirect_stdout(tee_stdout), \
             redirect_stderr(tee_stderr):
            try:
                coding_consultant.main(coding_consultant.state)
            except SystemExit:
                pass

        combined_parts = [tee_stdout.getvalue(), tee_stderr.getvalue()]
        if log_handler is not None:
            logs_text = log_handler.getvalue()
            if logs_text:
                combined_parts.append(logs_text)
        output_text = "\n".join(part for part in combined_parts if part)

        if validator is not None:
            print("\n" + "=" * 60, flush=True)
            print("🤖 Consultant Output Validation", flush=True)
            validator(output_text)
            print("✅ SUCCESS: Consultant output validation passed.", flush=True)

    finally:
        if log_handler is not None:
            root_logger.removeHandler(log_handler)
        _restore_state_attrs(coding_consultant.state, state_snapshot)
        os.chdir(original_cwd)
        shutil.rmtree(test_sandbox, ignore_errors=True)
        print("\n🧹 Cleaned up temporary sandbox.", flush=True)
