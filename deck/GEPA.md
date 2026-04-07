# GEPA

## Context = Actionable Side Information (ASI)

The key insight is that GEPA doesn't collapse execution into a scalar score. Instead, the context includes the full execution trace:

- **Error messages** - Why did parsing fail? What exception was raised?
- **Reasoning logs** - The model's chain-of-thought that led to a wrong answer
- **Profiling data** - Which steps took too long, token counts
- **Evaluation diagnostics** - Which specific examples failed and why
