PRICING = {
    # model prefix: (prompt_cost_per_1k, completion_cost_per_1k) in USD

    # ── OpenAI ────────────────────────────────────────────────────────────────
    "gpt-3.5-turbo": (0.0005, 0.0015),
    "gpt-4-turbo": (0.01, 0.03),
    "gpt-4o": (0.005, 0.015),
    "gpt-4o-mini": (0.00015, 0.0006),
    "gpt-4.1": (0.002, 0.008),
    "gpt-4": (0.03, 0.06),
    "o1": (0.015, 0.06),
    "o3": (0.01, 0.04),

    # ── Anthropic Claude ──────────────────────────────────────────────────────
    "claude-3-5-sonnet": (0.003, 0.015),   # claude-3-5-sonnet-20240620 and later
    "claude-3-5-haiku":  (0.0008, 0.004),
    "claude-3-opus":     (0.015, 0.075),
    "claude-3-sonnet":   (0.003, 0.015),
    "claude-3-haiku":    (0.00025, 0.00125),
    "claude-2":          (0.008, 0.024),
    "claude-instant":    (0.0008, 0.0024),

    # ── IBM Watsonx.ai (per 1k tokens) ────────────────────────────────────────
    # Granite family
    "ibm/granite-3-8b-instruct":   (0.0002, 0.0002),
    "ibm/granite-13b-instruct-v2": (0.0006, 0.0006),
    "ibm/granite-20b-multilingual":(0.0008, 0.0008),
    "ibm/granite-34b-code-instruct":(0.001, 0.001),
    # Llama on Watsonx
    "meta-llama/llama-3-8b-instruct":  (0.0002, 0.0002),
    "meta-llama/llama-3-70b-instruct": (0.0009, 0.0009),
    "meta-llama/llama-3-1-8b-instruct":(0.0002, 0.0002),
    # Mistral on Watsonx
    "mistralai/mistral-large":    (0.002, 0.006),
    "mistralai/mixtral-8x7b-instruct-v01": (0.0006, 0.0006),
}


def calculate_cost(model_name: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Calculates cost in USD for the given token usage and model tier."""
    for prefix, (p_cost, c_cost) in PRICING.items():
        if model_name.startswith(prefix):
            return (prompt_tokens / 1000.0 * p_cost) + (completion_tokens / 1000.0 * c_cost)
    return 0.0

