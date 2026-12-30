import json
import re
from common.context_hygiene_utils import get_tokens_used


# def _detect_repetition(significant_lines, window=80, threshold=6):
#     """
#     Line-level fallback: catches degenerate single-line spam loops.
#     Problematic: causes very common false-positives. Not worth keeping
#     """
#     recent = significant_lines[-window:]
#     if len(recent) < threshold:
#         return False
#     _, count = Counter(recent).most_common(1)[0]
#     return count >= threshold


def _detect_repetition(lines):
    """Extremely conservative version of the guardrail: only flag if SAME LINE repeats 50+ times in a row."""
    if len(lines) < 50:
        return False

    # Count only exact consecutive matches
    from collections import Counter
    freq = Counter(lines[-100:])  # Look at last 100 lines
    most_common, count = freq.most_common(1)[0]

    # Require 50+ identical lines to trigger (extremely rare)
    return count >= 50


def _extract_completed_payloads(normalized_content):
    """Yields the string content of each fully-closed ```json {...} ``` block."""
    for match in re.finditer(r"```json\s*\n(.*?)\n```", normalized_content, re.DOTALL):
        try:
            payload = json.loads(match.group(1))
            if "args" in payload and "content" in payload.get("args", {}):
                yield payload["args"]["content"]
        except json.JSONDecodeError:
            continue


def check_context_guardrail(messages, llm, limit):
    """Calculates tokens and warns on memory overload."""
    try:
        tokens = get_tokens_used(messages, llm)

        # Critical Token Budget Enforcement ===
        if tokens > int(limit * 0.9):
            print(f"\n🚨 [CRITICAL TOKEN BUDGET]: {tokens}/{limit} ({(tokens / limit) * 100:.1f}%). "
                  f"Injecting system directive to enforce brevity.")

            # Inject critical instruction as user message (follows existing pattern)
            messages.append({
                "role": "user",
                "content": "CRITICAL: Token budget nearly exhausted. Provide only essential information now. "
                           "Use concise diffs, avoid re-printing full files, and answer directly."
            })

        if tokens > limit:
            print(
                f"\n🚨 [MEMORY OVERLOAD]: Prompt size is {tokens} tokens (Limit: {limit}).\n   The agent will likely hallucinate... Consider using '/clear'.")
        elif tokens > int(limit * 0.85):
            print(
                f"\n⚠️  [MEMORY WARNING]: Approaching context limit ({tokens}/{limit} tokens, {(tokens / limit) * 100:.1f}%).")
    except Exception:
        pass


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_NORM_WS_RE = re.compile(r"\s+")

def _normalize_sentence(s: str) -> str:
    s = _NORM_WS_RE.sub(" ", s.strip().lower())
    return s.strip(" .!?:;-")

def detect_reasoning_loop(text: str, *, max_sentences: int = 36, min_len: int = 12) -> str | None:
    if not text or len(text) < 250:
        return None

    # Focus on an unclosed <think> block if present, otherwise trailing prose.
    think_open = text.rfind("<think>")
    think_close = text.rfind("</think>")
    scope = text[think_open + 7:] if (think_open != -1 and think_close < think_open) else text[-4000:]

    raw_sents = [_normalize_sentence(p) for p in _SENT_SPLIT_RE.split(scope)]
    sents = [s for s in raw_sents if len(s) >= min_len][-max_sentences:]

    if len(sents) >= 6:
        # 1. Single-sentence spam
        counts = {}
        for s in sents:
            counts[s] = counts.get(s, 0) + 1
            if counts[s] >= 4:
                return "single_sentence_loop"

        # 2. Alternating / multi-sentence cycles (k = 2, 3, 4)
        for k in (2, 3, 4):
            if len(sents) < k * 2:
                continue
            grams = [tuple(sents[i:i + k]) for i in range(len(sents) - k + 1)]
            streak = 1
            for i in range(k, len(grams)):
                if grams[i] == grams[i - k]:
                    streak += 1
                    if streak >= 2:  # e.g. A,B,A,B or A,B,C,A,B,C
                        return f"{k}_sentence_cycle"
                else:
                    streak = 1

    # 3. Punctuation-free run-on tail check
    tail = scope[-1500:]
    if len(tail) >= 900:
        chunk_len = 80
        chunks = [tail[i:i + chunk_len] for i in range(0, len(tail) - chunk_len + 1, chunk_len)]
        if len(chunks) >= 6 and len(set(chunks)) <= max(2, len(chunks) // 3):
            return "runon_tail_loop"

    return None
