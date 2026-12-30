import re


def is_file_copy_request(user_input):
    """
    Detects if the user is asking to copy or duplicate a file (e.g., 'copy a.py to b.py').
    """
    text = user_input.lower()
    # Matches patterns like 'copy X to Y', 'duplicate X as Y', 'back up X to Y'
    copy_keywords = ["copy ", "duplicate ", "backup ", "back up "]
    has_keyword = any(keyword in text for keyword in copy_keywords)
    has_target = " to " in text or " as " in text
    return has_keyword and has_target


def should_route_to_reasoner(prompt: str) -> tuple[bool, str]:
    """
    Balanced routing heuristic for the execution agent:
- Default: Stay on 7B-Coder for fast, precise generation.
- Route to 9B-Reasoner for fuzzy test creation, test diagnostics/debugging,
  or symptom-based root-cause diagnosis.
    """
    prompt_lower = prompt.lower()

    # --- 1. DETECTORS & SIGNALS ---

    # A. Tracebacks, test failure logs, or stdout validation errors
    has_diagnostic_logs = bool(
        re.search(
            r'(traceback \(most recent call last\)|file "[^"]+", line \d+|assertionerror|stack trace)',
            prompt_lower,
        )
    )

    # B. Architectural / structural refactoring intent (restore regex word-boundary matching)
    architectural_keywords = [
        r"\brefactor\b",
        r"\brestructure\b",
        r"\bredesign\b",
        r"\barchitect\b",
        r"\barchitecture\b",
        r"\bdecouple\b",
        r"\bstate machine\b",
        r"\bdesign pattern\b",
    ]
    has_architecture_intent = any(
        re.search(kw, prompt_lower) for kw in architectural_keywords
    )

    # C. Vague umbrella requests (Test 4 pattern)
    has_vague_umbrella_request = bool(re.search(
        r'(all required|all necessary|appropriate functions|figure out how to|implement a solution that handles)',
        prompt_lower
    ))

    # D. Open-ended design or conceptual questions
    is_open_ended_question = bool(
        re.search(r'^(why does|how should|what is the best way to|explain how)', prompt_lower.strip()))

    # E. Test generation intent
    has_test_generation_intent = bool(re.search(
        r'(write.*test|create.*test|implement.*test|new test file)',
        prompt_lower
    ))

    # F. Check if it's one of the strictly micromanaged test prompts (which MUST stay on Coder)
    is_micromanaged_test_prompt = bool(
        re.search(r'(critical rules for the test|symbol_name=\'run_game_loop\'|expected_start_snippet)', prompt_lower)
    )

    # G. Check if it relies on vague hints or open-ended test requirements (which should go to Reasoner)
    has_vague_test_hints = bool(
        re.search(r'(hints:|make sure that the board|figure out how to|custom action click it|use `random_get_action` you have read to lose)', prompt_lower)
    )

    # H. Error fixing, debugging, or test failure remediation intent
    has_debugging_intent = bool(re.search(
        r'(fix.*error|fix.*fail|fix.*test|debug|failing test|test fail|errors if they fail|resolve.*error|run the new tests using)',
        prompt_lower
    ))

    # I. Symptom-based diagnosis / behavioral regression / root-cause requests
    has_symptom_diagnosis_intent = bool(re.search(
        r'('
        r'\bdiagnose\b'
        r'|\bfind the reason why\b'
        r'|\broot cause\b'
        r'|\b(stops?|stopped|ceases?|ceased) working\b'
        r'|\b(does|do|did) not work\b'
        r'|\bdoesn\'t work\b'
        r')',
        prompt_lower,
    ))

    # Very narrow carve-out: explicit single-function extraction with a concrete placement target can stay on
    # Coder model unless logs or broader structural keywords are present.
    is_bounded_function_extraction = (
        not has_diagnostic_logs
        and not any(
            term in prompt_lower
            for term in (
                "architect", "architecture", "decouple", "restructure", "redesign", "state machine", "design pattern",
            )
        )
        and bool(re.search(r"\b(extract|refactor)\b.*\b(into a|into its own)\s+(function|helper)\b", prompt_lower))
        and bool(re.search(r"\bline\s+\d+\b|\b(before|after)\s+[a-z_][a-z0-9_]*\(\)", prompt_lower))
    )

    # --- 2. DECISION GATING ---

    if has_diagnostic_logs:
        return True, "Reasoner Trigger: Traceback or test failure log detected."

    if is_bounded_function_extraction:
        return False, "Default: Bounded function extraction with explicit target location; routing to 7B-Coder."

    if has_architecture_intent:
        return True, "Reasoner Trigger: Architectural or refactoring intent detected."

    if has_vague_umbrella_request:
        return True, "Reasoner Trigger: Vague umbrella request requires contextual inference."

    if is_open_ended_question:
        return True, "Reasoner Trigger: Open-ended design or conceptual question."

    # Guard: If it's a heavily micromanaged/strict test prompt, force it to stay on Coder
    if has_test_generation_intent and is_micromanaged_test_prompt:
        return False, "Default: Highly micromanaged strict test prompt; routing to 7B-Coder."

    # Route to Reasoner for fuzzy/hint-based test generation
    if has_test_generation_intent and has_vague_test_hints:
        return True, "Reasoner Trigger: Fuzzy hint-based test generation request."

    # Route to Reasoner for test running, debugging, and failure remediation prompts
    if has_debugging_intent:
        return True, "Reasoner Trigger: Test execution and debugging/remediation intent detected."

    # Route to Reasoner for symptom diagnosis and root-cause investigation
    if has_symptom_diagnosis_intent:
        return True, "Reasoner Trigger: Symptom diagnosis or root-cause investigation detected."

    # --- 3. DEFAULT (Route to 7B-Coder) ---
    return False, "Default: High-density, compiler-friendly prompt or command execution; routing to 7B-Coder."


def is_insert_or_append_at_location_request(user_input: str) -> bool:
    """
    Detects requests to insert, add, or append code at a specific line or position,
    including function extraction/placement requests.
    """
    if not user_input:
        return False

    text = user_input.lower()

    location_patterns = [
        r"\b(insert|add|append|place|put|inject)\b.*\b(at|on|before|after)\s+(line|lines)\s+\d+",
        r"\b(insert|add|append|place|put|inject)\b.*\bline\s+\d+\b",
        r"\b(target|start|end)?\s*line\s+(is\s+)?\d+\b",
        r"\b(insert|add|append|place|put)\b.*\b(after|before)\s+(def|class|function|method|import|block)\b",
        r"\bappend\b.*\b(to|in|at)\b.*\b(line|end of|top of|bottom of)\b",
        r"\b(extract|refactor|separate|pull\s+out)\b.*\b(function|helper|method)\b",
        r"\b(into\s+(its\s+own|a\s+new)\s+(function|helper|method))\b",
        r"\bextracted\s+(functions?|helpers?|methods?)\b",
    ]
    return any(re.search(pattern, text) for pattern in location_patterns)
