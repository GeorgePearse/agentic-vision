from __future__ import annotations

import os
from dataclasses import dataclass

from openai import OpenAI


@dataclass
class QwenConfig:
    api_key: str
    base_url: str = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
    model: str = "qwen-plus"


class QwenClient:
    def __init__(self, cfg: QwenConfig):
        self.cfg = cfg
        self.client = OpenAI(api_key=cfg.api_key, base_url=cfg.base_url)

    @classmethod
    def from_env(cls) -> "QwenClient":
        api_key = os.getenv("QWEN_API_KEY", "")
        if not api_key:
            raise ValueError("QWEN_API_KEY is required")
        base_url = os.getenv("QWEN_BASE_URL", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1")
        model = os.getenv("QWEN_MODEL", "qwen-plus")
        return cls(QwenConfig(api_key=api_key, base_url=base_url, model=model))

    def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.3) -> str:
        resp = self.client.chat.completions.create(
            model=self.cfg.model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return resp.choices[0].message.content or ""
