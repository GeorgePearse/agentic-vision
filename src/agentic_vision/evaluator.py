from __future__ import annotations

from agentic_vision.qwen_client import QwenClient


def make_demo_evaluator(client: QwenClient):
    """Demo evaluator.

    Replace this with your real task evaluation:
    - run prompt against your dataset/task
    - parse model output
    - compute metric (accuracy/mAP/IoU/etc.)
    """

    task_input = "Given a traffic scene description, list likely objects and confidence scores."

    def evaluate(prompt: str) -> float:
        out = client.complete(system_prompt=prompt, user_prompt=task_input)

        # Placeholder scoring heuristic.
        quality = 0.0
        if "confidence" in out.lower():
            quality += 0.5
        if "car" in out.lower() or "person" in out.lower():
            quality += 0.5
        return quality

    return evaluate
