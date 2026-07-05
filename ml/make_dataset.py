"""Generate a balanced, labeled review corpus for training.

The production platform was trained on real product-review data. To keep this
repository self-contained and reproducible, this script deterministically
synthesizes a *balanced* corpus (equal positive / negative / neutral) with a
clear sentiment signal — the same balancing strategy described in the design
write-up. Run it once to (re)create ``ml/data/reviews_sample.csv``.

    python -m ml.make_dataset --rows 3000
"""
from __future__ import annotations

import argparse
import csv
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "data", "reviews_sample.csv")

PRODUCTS = [
    "headphones", "laptop", "coffee maker", "backpack", "phone case",
    "blender", "keyboard", "office chair", "water bottle", "monitor",
    "running shoes", "smart watch", "desk lamp", "mattress", "camera",
]

POSITIVE = {
    "openers": ["Absolutely love", "Thrilled with", "Delighted by", "Impressed by", "So happy with"],
    "adjectives": ["fantastic", "excellent", "amazing", "outstanding", "superb", "wonderful", "flawless"],
    "clauses": [
        "Exceeded every expectation and arrived early.",
        "Best purchase I've made all year, highly recommend.",
        "Works perfectly and the quality feels premium.",
        "Great value for the money, would buy again.",
        "Setup was effortless and it performs beautifully.",
    ],
}
NEGATIVE = {
    "openers": ["Deeply disappointed by", "Frustrated with", "Regret buying", "Fed up with", "Unhappy with"],
    "adjectives": ["terrible", "awful", "useless", "defective", "cheap", "disappointing", "broken"],
    "clauses": [
        "It stopped working after two days and support ignored me.",
        "Poor build quality and a complete waste of money.",
        "Nothing like the description, I want a refund.",
        "Arrived damaged and the replacement was just as bad.",
        "Overpriced for something this flimsy, avoid it.",
    ],
}
NEUTRAL = {
    "openers": ["Reasonable", "Adequate", "Ordinary", "Fair", "Average"],
    "adjectives": ["okay", "acceptable", "standard", "middling", "unremarkable", "so-so"],
    "clauses": [
        "Does the job but nothing stands out.",
        "It's fine for the price, neither great nor bad.",
        "Meets basic needs, I have no strong feelings either way.",
        "Works as expected, no surprises.",
        "Decent enough, though I probably wouldn't reorder.",
    ],
}

LABELS = [("positive", POSITIVE), ("negative", NEGATIVE), ("neutral", NEUTRAL)]

# Hedges/connectives shared across every class. Real reviews are rarely pure
# signal — these blur the classes so the task isn't trivially separable.
HEDGES = [
    "Shipping was on time.", "Packaging was fine.", "Would consider other brands too.",
    "Been using it for a week now.", "Bought it on sale.", "Not sure I'd reorder.",
    "The color matched the photos.", "Instructions were in the box.",
]
# Opposite-signal asides that make a review genuinely mixed (label kept as the
# dominant sentiment, but the model has to weigh conflicting cues).
MIXED_ASIDES = {
    "positive": ["though setup took a while", "even if it's a bit pricey"],
    "negative": ["though it looks nice", "even if shipping was quick"],
    "neutral": ["could be better", "could be worse"],
}


def _make_review(rng: random.Random, label: str, bank: dict) -> str:
    product = rng.choice(PRODUCTS)
    opener = rng.choice(bank["openers"])
    adj = rng.choice(bank["adjectives"])
    clause = rng.choice(bank["clauses"])
    templates = [
        f"{opener} these {product}. Truly {adj}. {clause}",
        f"The {product} is {adj}. {clause}",
        f"{opener} this {product} — {adj} overall. {clause}",
        f"{clause} The {product} felt {adj}.",
    ]
    text = rng.choice(templates)
    # ~40% of reviews pick up a shared hedge; ~30% a conflicting aside.
    if rng.random() < 0.4:
        text += " " + rng.choice(HEDGES)
    if rng.random() < 0.3:
        text += ", " + rng.choice(MIXED_ASIDES[label]) + "."
    return text


def generate(rows: int, seed: int = 42, noise: float = 0.06):
    """Build a balanced corpus. ``noise`` flips that fraction of labels to
    simulate the mislabeled rows every real annotation set carries."""
    rng = random.Random(seed)
    per_class = rows // len(LABELS)
    all_labels = [name for name, _ in LABELS]
    data = []
    for label, bank in LABELS:
        for _ in range(per_class):
            text = _make_review(rng, label, bank)
            out_label = label
            if rng.random() < noise:
                out_label = rng.choice([l for l in all_labels if l != label])
            data.append((text, out_label))
    rng.shuffle(data)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a labeled review corpus.")
    parser.add_argument("--rows", type=int, default=3000, help="approximate total rows (balanced across 3 classes)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise", type=float, default=0.06, help="fraction of labels to flip (simulates real mislabels)")
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    data = generate(args.rows, args.seed, args.noise)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["text", "label"])
        writer.writerows(data)
    print(f"Wrote {len(data)} rows to {args.out}")


if __name__ == "__main__":
    main()
