# agentic-vision

Minimal template for running a GEPA-style prompt evolution loop with Qwen via an OpenAI-compatible API.

## What this gives you

- A small **GEPA loop** (selection + mutation over prompt candidates)
- A **Qwen client** wrapper (OpenAI-compatible)
- A runnable script you can adapt to your own vision task

## Quickstart

```bash
cd agentic-vision
python -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env
```

Then run:

```bash
agentic-vision-gepa --generations 3 --population 6
```

## Qwen setup

Set values in `.env`:

- `QWEN_API_KEY`: your API key
- `QWEN_BASE_URL`: default is DashScope compatible endpoint
- `QWEN_MODEL`: default `qwen-plus`

## Replace with your task

Update `agentic_vision/evaluator.py`:

- Replace `task_input` generation with your own samples
- Replace scoring logic with your objective (accuracy, IoU, mAP proxy, etc.)

Then tune mutation operators in `agentic_vision/gepa.py`.
