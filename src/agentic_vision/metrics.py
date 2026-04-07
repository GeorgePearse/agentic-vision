from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass
class Detection:
    label: str
    bbox: list[float]  # [x1, y1, x2, y2]
    confidence: float


def compute_iou(box1: list[float], box2: list[float]) -> float:
    """Compute Intersection over Union between two bounding boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


def parse_detections(json_str: str) -> list[Detection]:
    """Parse detection JSON, handling common format errors."""
    try:
        data = json.loads(json_str)
        if isinstance(data, dict) and "detections" in data:
            data = data["detections"]
        return [Detection(**d) for d in data]
    except (json.JSONDecodeError, TypeError, KeyError):
        return []


def detection_metric(
    gold: Any,
    pred: Any,
    trace: Any = None,
    pred_name: str | None = None,
    pred_trace: Any = None,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """
    GEPA-compatible metric for object detection.
    Returns {"score": float, "feedback": str} for ASI.
    """
    # Parse ground truth
    gt_detections: list[Detection] = []
    if hasattr(gold, "detections"):
        gt_raw = gold.detections
        if isinstance(gt_raw, str):
            gt_detections = parse_detections(gt_raw)
        elif isinstance(gt_raw, list):
            gt_detections = [
                Detection(**d) if isinstance(d, dict) else d for d in gt_raw
            ]

    # Parse predictions
    pred_str = pred.detections if hasattr(pred, "detections") else ""
    pred_detections = parse_detections(pred_str) if isinstance(pred_str, str) else []

    # Handle parsing failures
    if not pred_detections and pred_str:
        return {
            "score": 0.0,
            "feedback": f"Failed to parse detection JSON. Output was: {str(pred_str)[:200]}... "
            'Expected format: [{"label": str, "bbox": [x1,y1,x2,y2], "confidence": float}]',
        }

    if not gt_detections:
        if pred_detections:
            return {
                "score": 0.5,
                "feedback": f"No ground truth provided. Model predicted {len(pred_detections)} objects.",
            }
        return {"score": 1.0, "feedback": "No objects expected, none predicted. Correct."}

    # Match predictions to ground truth
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    feedback_parts: list[str] = []

    for pi, pred_det in enumerate(pred_detections):
        best_iou = 0.0
        best_gi = -1
        for gi, gt_det in enumerate(gt_detections):
            if gi in matched_gt:
                continue
            if pred_det.label.lower() != gt_det.label.lower():
                continue
            iou = compute_iou(pred_det.bbox, gt_det.bbox)
            if iou > best_iou:
                best_iou = iou
                best_gi = gi

        if best_iou >= iou_threshold and best_gi >= 0:
            matched_gt.add(best_gi)
            matched_pred.add(pi)
        elif best_gi >= 0:
            feedback_parts.append(
                f"Detection '{pred_det.label}' had IoU={best_iou:.2f} < {iou_threshold} threshold"
            )

    # Calculate metrics
    true_positives = len(matched_pred)
    false_positives = len(pred_detections) - true_positives
    false_negatives = len(gt_detections) - len(matched_gt)

    precision = true_positives / len(pred_detections) if pred_detections else 0.0
    recall = true_positives / len(gt_detections) if gt_detections else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # Build detailed feedback
    if false_positives > 0:
        fp_labels = [p.label for i, p in enumerate(pred_detections) if i not in matched_pred]
        feedback_parts.append(f"False positives ({false_positives}): {fp_labels}")

    if false_negatives > 0:
        fn_labels = [g.label for i, g in enumerate(gt_detections) if i not in matched_gt]
        feedback_parts.append(f"Missed detections ({false_negatives}): {fn_labels}")

    feedback_parts.append(f"Precision={precision:.2f}, Recall={recall:.2f}, F1={f1:.2f}")

    return {
        "score": f1,
        "feedback": " | ".join(feedback_parts) if feedback_parts else "Perfect detection.",
    }


def classification_metric(
    gold: Any,
    pred: Any,
    trace: Any = None,
    pred_name: str | None = None,
    pred_trace: Any = None,
) -> dict[str, Any]:
    """GEPA-compatible metric for image classification."""
    expected = gold.classification.lower().strip() if hasattr(gold, "classification") else ""
    predicted = pred.classification.lower().strip() if hasattr(pred, "classification") else ""

    if predicted == expected:
        return {"score": 1.0, "feedback": f"Correct classification: {expected}"}

    reasoning = getattr(pred, "reasoning", "none provided")
    return {
        "score": 0.0,
        "feedback": f"Incorrect. Expected '{expected}', got '{predicted}'. Reasoning: {reasoning}",
    }
