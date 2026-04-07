from __future__ import annotations

import os

import dspy


def get_qwen_lm(temperature: float = 0.3) -> dspy.LM:
    """Create a DSPy LM configured for Qwen via OpenAI-compatible API."""
    api_key = os.getenv("QWEN_API_KEY", "")
    if not api_key:
        raise ValueError("QWEN_API_KEY environment variable is required")

    base_url = os.getenv(
        "QWEN_BASE_URL", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
    )
    model = os.getenv("QWEN_MODEL", "qwen-plus")

    return dspy.LM(
        f"openai/{model}",
        api_key=api_key,
        api_base=base_url,
        temperature=temperature,
    )


def get_reflection_lm() -> dspy.LM:
    """Get LM for GEPA reflection. Falls back to Qwen if not configured."""
    reflection_model = os.getenv("REFLECTION_LM_MODEL")

    if not reflection_model:
        return get_qwen_lm(temperature=1.0)

    api_key = os.getenv("REFLECTION_LM_API_KEY") or os.getenv("QWEN_API_KEY")
    base_url = os.getenv("REFLECTION_LM_BASE_URL") or os.getenv("QWEN_BASE_URL")

    return dspy.LM(
        f"openai/{reflection_model}",
        api_key=api_key,
        api_base=base_url,
        temperature=1.0,
        max_tokens=32000,
    )


def configure_dspy() -> dspy.LM:
    """Configure DSPy with default Qwen LM."""
    lm = get_qwen_lm()
    dspy.configure(lm=lm)
    return lm
