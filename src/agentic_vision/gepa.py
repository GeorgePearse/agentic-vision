from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable


@dataclass
class Candidate:
    prompt: str
    score: float = float("-inf")


def mutate_prompt(base_prompt: str) -> str:
    mutations = [
        "Be concise and structured.",
        "Prioritize detection precision over recall.",
        "Explain uncertainty explicitly.",
        "Return output in strict JSON fields.",
        "Focus on spatial grounding cues.",
    ]
    return f"{base_prompt}\n\n{random.choice(mutations)}"


def run_gepa(
    seed_prompt: str,
    evaluate: Callable[[str], float],
    generations: int = 5,
    population: int = 8,
    elite_ratio: float = 0.25,
) -> Candidate:
    if population < 2:
        raise ValueError("population must be >= 2")

    elite_count = max(1, int(population * elite_ratio))
    population_list = [Candidate(prompt=seed_prompt)] + [Candidate(prompt=mutate_prompt(seed_prompt)) for _ in range(population - 1)]

    best = Candidate(prompt=seed_prompt, score=float("-inf"))

    for _ in range(generations):
        for c in population_list:
            c.score = evaluate(c.prompt)
            if c.score > best.score:
                best = Candidate(prompt=c.prompt, score=c.score)

        population_list.sort(key=lambda x: x.score, reverse=True)
        elites = population_list[:elite_count]

        next_gen = elites[:]
        while len(next_gen) < population:
            parent = random.choice(elites)
            next_gen.append(Candidate(prompt=mutate_prompt(parent.prompt)))

        population_list = next_gen

    return best
