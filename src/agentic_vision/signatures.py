from __future__ import annotations

import dspy


class ObjectDetectionSignature(dspy.Signature):
    """Detect and localize objects in an image with bounding boxes."""

    image: dspy.Image = dspy.InputField(desc="The input image to analyze")
    query: str = dspy.InputField(
        desc="Optional: specific objects to detect (e.g., 'cars and pedestrians')",
        default="",
    )
    detections: str = dspy.OutputField(
        desc='JSON array: [{"label": str, "bbox": [x1,y1,x2,y2], "confidence": float}]'
    )


class ImageClassificationSignature(dspy.Signature):
    """Classify the primary content or scene of an image."""

    image: dspy.Image = dspy.InputField(desc="The input image to classify")
    categories: str = dspy.InputField(
        desc="Comma-separated list of possible categories",
        default="",
    )
    classification: str = dspy.OutputField(desc="The predicted category")
    confidence: str = dspy.OutputField(desc="Confidence score between 0 and 1")
    reasoning: str = dspy.OutputField(desc="Brief explanation of classification")


class VisionQASignature(dspy.Signature):
    """Answer questions about an image."""

    image: dspy.Image = dspy.InputField(desc="The image to analyze")
    question: str = dspy.InputField(desc="Question about the image")
    answer: str = dspy.OutputField(desc="Answer to the question")
