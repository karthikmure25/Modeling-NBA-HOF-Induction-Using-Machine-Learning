"""Trains and tests the model on many random train/test splits and averages the results.

The test set is only 20 players, so a single split can swing a lot depending on which
players land in it. Averaging over many splits gives a more reliable picture.
"""
import contextlib
import importlib
import io
import random
import statistics

import matplotlib
matplotlib.use("Agg")

import hof_model

RUNS = 200

test_scores = {"accuracy": [], "precision": [], "recall": []}
train_scores = {"accuracy": [], "precision": [], "recall": []}
active_predictions = {}

for seed in range(RUNS):
    random.seed(seed)
    model = importlib.reload(hof_model)
    with contextlib.redirect_stdout(io.StringIO()):  # hide per-epoch loss printouts
        model.gradientdescent(model.training_set_players)

    model.evaluate(model.training_set_players)
    train_scores["accuracy"].append(model.accuracy())
    train_scores["precision"].append(model.precision())
    train_scores["recall"].append(model.recall())

    model.evaluate(model.testing_set_players)
    test_scores["accuracy"].append(model.accuracy())
    test_scores["precision"].append(model.precision())
    test_scores["recall"].append(model.recall())

    for player in model.prediction(model.validation_set_players):
        active_predictions.setdefault(player[0], []).append(player[9])

print(f"Averaged over {RUNS} random splits\n")
print(f"{'Metric':<10}{'Train':>8}{'Test':>8}{'Test range':>16}")
for metric in ["accuracy", "precision", "recall"]:
    tr = statistics.mean(train_scores[metric])
    te = statistics.mean(test_scores[metric])
    lo, hi = min(test_scores[metric]), max(test_scores[metric])
    print(f"{metric:<10}{tr:>8.3f}{te:>8.3f}{lo:>9.2f} - {hi:.2f}")

print("\nAverage predicted HOF probability for active players")
ranked = sorted(active_predictions.items(), key=lambda kv: -statistics.mean(kv[1]))
for name, probs in ranked:
    print(f"{name:<26}{statistics.mean(probs):.1%}")
