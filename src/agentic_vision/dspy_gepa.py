from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import dspy

from agentic_vision.dspy_config import configure_dspy, get_reflection_lm
from agentic_vision.metrics import classification_metric, detection_metric
from agentic_vision.modules import ImageClassifier, ObjectDetector


@dataclass
class GEPAResult:
    """Results from GEPA optimization."""

    optimized_module: dspy.Module
    best_score: float = 0.0
    optimization_history: list[float] = field(default_factory=list)


def run_dspy_gepa(
    task: str,
    trainset: list[dspy.Example],
    valset: list[dspy.Example] | None = None,
    metric: Callable[..., dict[str, Any]] | None = None,
    auto: str = "medium",
    num_threads: int = 8,
    track_stats: bool = True,
    seed: int = 0,
) -> GEPAResult:
    """
    Run GEPA optimization on a vision task.

    Args:
        task: One of "detection", "classification"
        trainset: Training examples for optimization
        valset: Validation examples (uses trainset if None)
        metric: Custom metric function (uses default for task if None)
        auto: GEPA budget preset ("light", "medium", "heavy")
        num_threads: Parallelization threads
        track_stats: Whether to track optimization statistics
        seed: Random seed for reproducibility

    Returns:
        GEPAResult with optimized module and metrics
    """
    configure_dspy()

    task_config: dict[str, tuple[type[dspy.Module], Callable[..., dict[str, Any]]]] = {
        "detection": (ObjectDetector, detection_metric),
        "classification": (ImageClassifier, classification_metric),
    }

    if task not in task_config:
        raise ValueError(f"Unknown task: {task}. Choose from {list(task_config.keys())}")

    module_class, default_metric = task_config[task]
    student = module_class()
    metric_fn = metric or default_metric

    optimizer = dspy.GEPA(
        metric=metric_fn,
        reflection_lm=get_reflection_lm(),
        auto=auto,
        num_threads=num_threads,
        track_stats=track_stats,
        seed=seed,
    )

    optimized = optimizer.compile(
        student=student,
        trainset=trainset,
        valset=valset,
    )

    result = GEPAResult(optimized_module=optimized)

    if track_stats and hasattr(optimizer, "stats"):
        stats = optimizer.stats
        if "best_score" in stats:
            result.best_score = stats["best_score"]
        if "history" in stats:
            result.optimization_history = stats["history"]

    return result
