from __future__ import annotations

import dspy

from agentic_vision.signatures import (
    ImageClassificationSignature,
    ObjectDetectionSignature,
    VisionQASignature,
)


class ObjectDetector(dspy.Module):
    """DSPy module for object detection tasks."""

    def __init__(self):
        super().__init__()
        self.detector = dspy.ChainOfThought(ObjectDetectionSignature)

    def forward(self, image: dspy.Image, query: str = "") -> dspy.Prediction:
        return self.detector(image=image, query=query)


class ImageClassifier(dspy.Module):
    """DSPy module for image classification."""

    def __init__(self):
        super().__init__()
        self.classifier = dspy.Predict(ImageClassificationSignature)

    def forward(self, image: dspy.Image, categories: str = "") -> dspy.Prediction:
        return self.classifier(image=image, categories=categories)


class VisionQA(dspy.Module):
    """DSPy module for visual question answering."""

    def __init__(self):
        super().__init__()
        self.qa = dspy.ChainOfThought(VisionQASignature)

    def forward(self, image: dspy.Image, question: str) -> dspy.Prediction:
        return self.qa(image=image, question=question)
