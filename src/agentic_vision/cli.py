from __future__ import annotations

import argparse

from dotenv import load_dotenv

from agentic_vision.evaluator import make_demo_evaluator
from agentic_vision.gepa import run_gepa
from agentic_vision.qwen_client import QwenClient


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run GEPA template with Qwen")
    p.add_argument("--generations", type=int, default=3)
    p.add_argument("--population", type=int, default=6)
    p.add_argument(
        "--seed-prompt",
        type=str,
        default="You are a precise vision assistant for object-centric reasoning.",
    )
    return p.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    client = QwenClient.from_env()
    evaluator = make_demo_evaluator(client)

    best = run_gepa(
        seed_prompt=args.seed_prompt,
        evaluate=evaluator,
        generations=args.generations,
        population=args.population,
    )

    print("Best score:", best.score)
    print("Best prompt:\n")
    print(best.prompt)


if __name__ == "__main__":
    main()
