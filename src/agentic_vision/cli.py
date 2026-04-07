from __future__ import annotations

import argparse
import json
from pathlib import Path

import dspy
from dotenv import load_dotenv

from agentic_vision.dspy_gepa import run_dspy_gepa


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run DSPy GEPA optimization for vision tasks")

    p.add_argument(
        "--task",
        type=str,
        default="detection",
        choices=["detection", "classification"],
        help="Vision task to optimize",
    )
    p.add_argument("--trainset", type=str, help="Path to training examples JSON")
    p.add_argument("--valset", type=str, help="Path to validation examples JSON")
    p.add_argument(
        "--auto",
        type=str,
        default="medium",
        choices=["light", "medium", "heavy"],
        help="GEPA budget preset",
    )
    p.add_argument("--threads", type=int, default=8, help="Number of parallel threads")
    p.add_argument("--seed", type=int, default=0, help="Random seed")
    p.add_argument("--output", type=str, help="Path to save optimized module")

    return p.parse_args()


def load_examples(path: str) -> list[dspy.Example]:
    """Load examples from JSON file."""
    with open(path) as f:
        data = json.load(f)

    examples = []
    for ex in data:
        inputs = ex.pop("_inputs", ["image"])
        if "image" in ex and isinstance(ex["image"], str):
            ex["image"] = dspy.Image(url=ex["image"])
        examples.append(dspy.Example(**ex).with_inputs(*inputs))
    return examples


def create_demo_trainset() -> list[dspy.Example]:
    """Create demo training set for testing."""
    return [
        dspy.Example(
            image=dspy.Image(url="https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/PNG_transparency_demonstration_1.png/300px-PNG_transparency_demonstration_1.png"),
            query="dice",
            detections='[{"label": "dice", "bbox": [50, 50, 250, 250], "confidence": 0.95}]',
        ).with_inputs("image", "query"),
    ]


def main() -> None:
    load_dotenv()
    args = parse_args()

    trainset = load_examples(args.trainset) if args.trainset else create_demo_trainset()
    valset = load_examples(args.valset) if args.valset else None

    print(f"Running DSPy GEPA optimization for {args.task} task...")
    print(f"Training examples: {len(trainset)}")
    print(f"Validation examples: {len(valset) if valset else 'using trainset'}")
    print(f"Budget: {args.auto}")

    result = run_dspy_gepa(
        task=args.task,
        trainset=trainset,
        valset=valset,
        auto=args.auto,
        num_threads=args.threads,
        seed=args.seed,
    )

    print("\nOptimization complete!")
    print(f"Best validation score: {result.best_score:.4f}")

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        result.optimized_module.save(args.output)
        print(f"Saved optimized module to: {args.output}")


if __name__ == "__main__":
    main()
