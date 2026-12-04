def handle_empty_generation(response_content, agent_flags, state):
    """Catch empty/near-empty generations before anything else processes them."""
    if not response_content or len(response_content.strip()) < 5:
        agent_flags.consecutive_errors += 1
        agent_flags.record_hit("empty_generation", state.track_guardrail_hits)
        if agent_flags.consecutive_errors >= 3:
            print("🛑 [Circuit Breaker] Model producing empty responses. Forcing turn end.")
            return True
        print("🛡️  [Guardrail] Empty or near-empty generation detected — prompting to continue.")
        state.messages.append({
            "role": "user",
            "content": (
                "System Alert: your last response was empty. If the previous action succeeded, "
                "state that briefly. If more work remains, take the next action now."
            )
        })
        return True
    return False
