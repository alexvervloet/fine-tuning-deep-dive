"""
finetune/grpo.py: the arithmetic inside GRPO, small enough to read in one sitting.

GRPO (Group Relative Policy Optimization) is the reinforcement fine-tuning method
behind many recent reasoning models. One training step works like this:

  1. Take a prompt and sample a GROUP of answers from the model (say 8).
  2. Score every answer with a grader: a function that returns a number.
  3. Compare each answer to its own group. The advantage of answer i is
         (reward_i - mean(group rewards)) / std(group rewards)
     Above the group average means a positive advantage, below means negative.
  4. Raise the probability of positive-advantage answers and lower the rest.

The group average plays the role a separate "value model" plays in older methods
like PPO. GRPO does not train one. That is the main reason it is cheaper to run.

This module has no model in it. `toy_train` trains a policy over four fixed
answer styles, not a language model. It is there to show two things you can
check by running it: the update moves probability toward whatever the grader
rewards, and a sloppy grader therefore trains the wrong behavior while its own
reward still climbs. Real trainers (Hugging Face TRL's GRPOTrainer, for one) add
token-level probabilities, a clipped update, and an optional KL penalty on top.
The group-relative advantage is the same idea.

Pure standard library. No GPU, no network.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from statistics import fmean, pstdev
from typing import Callable

# A grader takes (answer, expected) and returns a reward.
Grader = Callable[[str, str], float]


# --- the core: group-relative advantage ------------------------------------------

def group_advantages(rewards: list[float], eps: float = 1e-6) -> list[float]:
    """Each reward minus the group mean, divided by the group's std.

    If every answer in the group scored the same, the std is 0 and every
    advantage is 0. The group carries no signal, so that prompt teaches nothing
    on this step. (eps keeps the division safe; trainers do the same.)

    This uses the population std. Some trainers divide by the sample std (n - 1)
    instead, which scales every advantage in the group by the same factor. The
    signs and the ranking don't change, so neither does which answers get pushed up.
    """
    mean = fmean(rewards)
    std = pstdev(rewards)
    return [(r - mean) / (std + eps) for r in rewards]


# --- the task: pull an order id out of a support ticket ---------------------------
#
# The model must reply with JSON like {"order_id": "A-4417"}. That makes the
# answer checkable by a function, which is the condition RFT needs.

TICKETS = [
    ("my order #A-4417 never arrived", "A-4417"),
    ("order B-1020 came damaged, help", "B-1020"),
    ("where is C-7781? it's been two weeks", "C-7781"),
    ("cancel D-3302 please, ordered by mistake", "D-3302"),
]

# Four answer styles a model might produce. A real model produces free text; the
# toy collapses that into four buckets so you can watch the probabilities move.
STYLES = ["correct", "drops_prefix", "echoes_ticket", "lists_guesses"]


def render(style: str, ticket: str, order_id: str) -> str:
    """What an answer in each style looks like for one ticket."""
    letter, digits = order_id.split("-")
    if style == "correct":
        return json.dumps({"order_id": order_id})
    if style == "drops_prefix":
        return json.dumps({"order_id": digits})
    if style == "echoes_ticket":
        return ticket  # just repeats the customer's message back
    if style == "lists_guesses":
        swapped = f"{letter}-{digits[::-1]}"
        return json.dumps({"order_id": [order_id, swapped, f"X-{digits}"]})
    raise ValueError(style)


def strict_grader(answer: str, expected: str) -> float:
    """1.0 only for valid JSON whose order_id is exactly the expected string."""
    try:
        data = json.loads(answer)
    except json.JSONDecodeError:
        return 0.0
    if not isinstance(data, dict):
        return 0.0
    return 1.0 if data.get("order_id") == expected else 0.0


def sloppy_grader(answer: str, expected: str) -> float:
    """1.0 if the expected id appears anywhere in the answer.

    It looks reasonable and it is quick to write. It also gives full marks to an
    answer that echoes the ticket or lists several guesses, because the right id
    is somewhere inside both.
    """
    return 1.0 if expected in answer else 0.0


# --- a toy policy trained with group-relative advantages --------------------------

def softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    total = sum(exps)
    return [e / total for e in exps]


# The untrained "model" mostly echoes or guesses, and rarely gets it right.
# These starting odds are made up for the demo.
START_PROBS = [0.10, 0.25, 0.40, 0.25]


@dataclass
class TrainResult:
    grader_name: str
    probs: dict[str, float]          # final probability of each style
    reward_curve: list[float]        # mean reward per step, as the grader saw it
    strict_accuracy: float           # expected strict-grader score of the final policy


def toy_train(
    grader: Grader,
    grader_name: str,
    steps: int = 60,
    group_size: int = 8,
    lr: float = 0.5,
    seed: int = 0,
) -> TrainResult:
    """Train the four-style policy with GRPO-style updates. Deterministic per seed.

    Each step: pick a ticket, sample `group_size` styles, grade them, compute
    group advantages, then nudge the logits. For a softmax policy the gradient
    of log p(style k) is onehot(k) - p, so the update is the advantage-weighted
    average of that over the group.
    """
    rng = random.Random(seed)
    logits = [math.log(p) for p in START_PROBS]
    curve: list[float] = []

    for step in range(steps):
        ticket, expected = TICKETS[step % len(TICKETS)]
        probs = softmax(logits)
        picks = rng.choices(range(len(STYLES)), weights=probs, k=group_size)
        rewards = [grader(render(STYLES[k], ticket, expected), expected) for k in picks]
        advs = group_advantages(rewards)
        curve.append(fmean(rewards))

        grad = [0.0] * len(STYLES)
        for k, a in zip(picks, advs):
            for j in range(len(STYLES)):
                grad[j] += a * ((1.0 if j == k else 0.0) - probs[j])
        logits = [x + lr * g / group_size for x, g in zip(logits, grad)]

    final = softmax(logits)
    # Score the final policy with the STRICT check, whatever it was trained on.
    strict = fmean(
        sum(p * strict_grader(render(s, t, e), e) for p, s in zip(final, STYLES))
        for t, e in TICKETS
    )
    return TrainResult(
        grader_name=grader_name,
        probs=dict(zip(STYLES, final)),
        reward_curve=curve,
        strict_accuracy=strict,
    )
