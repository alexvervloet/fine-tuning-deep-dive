"""
Example 11: reinforcement fine-tuning with GRPO: learning from a grader. OFFLINE.

SFT learns from one right answer. DPO learns from a better/worse pair. RFT learns
from a GRADER: a function that scores any answer the model produces. GRPO is the
most common way to run it today, and its core is short:

  sample a group of answers  ->  grade each one  ->  advantage = how far above or
  below the group average it scored  ->  make above-average answers more likely

This script runs that arithmetic on a tiny extraction task (pull the order id out
of a support ticket, reply as JSON). There's no language model here. Part 3
trains a toy policy over four answer styles, which is enough to see the update
work, and to see a sloppy grader train the wrong thing while its reward goes up.

    python examples/11_grpo_rft.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from statistics import fmean

from finetune.grpo import (
    START_PROBS,
    STYLES,
    TICKETS,
    group_advantages,
    render,
    sloppy_grader,
    strict_grader,
    toy_train,
)


def show_group(title: str, grader, styles: list[str]) -> None:
    ticket, expected = TICKETS[0]
    answers = [render(s, ticket, expected) for s in styles]
    rewards = [grader(a, expected) for a in answers]
    advs = group_advantages(rewards)
    print(title)
    print(f"  ticket: {ticket!r}   expected id: {expected}")
    print(f"  {'answer':<52} reward  advantage")
    for a, r, adv in zip(answers, rewards, advs):
        arrow = "up" if adv > 0 else ("down" if adv < 0 else "no change")
        print(f"  {a:<52} {r:>5.1f}  {adv:>+8.2f}  {arrow}")
    print(f"  group mean reward: {fmean(rewards):.2f}\n")


def main() -> int:
    group = ["correct", "drops_prefix", "echoes_ticket", "lists_guesses"]

    print("Part 1: one group, scored against itself")
    print("=" * 72)
    show_group("Strict grader (valid JSON, order_id exactly right):", strict_grader, group)
    print(
        "Only one answer beat the group average, so only it gets pushed up. No one\n"
        "wrote the right answer down as a training target, and there's no separate\n"
        "value model guessing what a good score is. The group's own mean is the bar.\n"
    )

    print("Part 2: when the whole group scores the same")
    print("=" * 72)
    show_group("Strict grader, a group where every answer is wrong:", strict_grader,
               ["drops_prefix", "echoes_ticket", "lists_guesses", "drops_prefix"])
    print(
        "Every advantage is zero, so this prompt teaches nothing on this step. The\n"
        f"same happens when every answer is right: {group_advantages([1.0] * 4)}.\n"
        "GRPO learns only from prompts the model sometimes gets right and sometimes\n"
        "gets wrong. If the base model never solves the task, teach it the basics\n"
        "with SFT first.\n"
    )

    print("Part 3: train a toy policy, strict grader vs. sloppy grader")
    print("=" * 72)
    print(
        "The sloppy grader gives 1.0 if the expected id appears anywhere in the\n"
        "answer. Here is the same group from Part 1 under it:\n"
    )
    show_group("Sloppy grader (id appears anywhere):", sloppy_grader, group)
    print(
        "Echoing the ticket and listing three guesses now score the same as the\n"
        "correct JSON. Train on each grader and see where the probability goes.\n"
    )

    start_strict = START_PROBS[STYLES.index("correct")]
    print("Starting policy:  " + "  ".join(f"{s}={p:.2f}" for s, p in zip(STYLES, START_PROBS)))
    print(f"Starting strict accuracy: {start_strict:.2f}\n")

    for grader, name in [(strict_grader, "strict"), (sloppy_grader, "sloppy")]:
        r = toy_train(grader, name)
        first, last = fmean(r.reward_curve[:10]), fmean(r.reward_curve[-10:])
        print(f"Trained on the {name} grader (60 steps, groups of 8):")
        print("  final policy:   " + "  ".join(f"{s}={p:.2f}" for s, p in r.probs.items()))
        print(f"  its own reward: {first:.2f} over the first 10 steps -> {last:.2f} over the last 10")
        print(f"  strict accuracy of the final policy: {r.strict_accuracy:.2f}\n")

    print(
        "Both runs end with their own reward near 1.0. Only one of them learned the\n"
        "task. The sloppy grader can't tell the correct JSON from an echo, so the\n"
        "policy keeps what it already preferred (echoing) and strict accuracy ends\n"
        "no better than where it started. That's reward hacking: training optimizes\n"
        "the check you wrote, not the task you meant. Note also that the sloppy\n"
        "reward started near 0.9. A grader the untrained model already passes is\n"
        "checking the wrong thing.\n"
    )

    print("What to take from it")
    print("=" * 72)
    print(
        "Reach for GRPO/RFT when a function can check the answer: math with a known\n"
        "result, code with tests, extraction validated against a schema and a gold\n"
        "value. Skip it when no grader is reliable, or when you can just write the\n"
        "answers (SFT) or rank pairs (DPO). Test the grader on correct, wrong, and\n"
        "deliberately cheating answers before you train, and gate the result on a\n"
        "held-out set scored by a check the training never optimized."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
