"""Train and evaluate the NCS pattern classifier (no ROS needed).

    ros2 run nerve_robot train_classifier                    # defaults
    ros2 run nerve_robot train_classifier --n-train 300 --out ~/nerve_exams/model

1. Simulates a training set and an independent test set (different random
   seeds: different patients, arm lengths, positioning errors, contact forces).
   Every study goes through the same processing pipeline as the live system.
2. Trains a multinomial logistic regression on the 9 NCS features.
3. Evaluates on the test set: accuracy, per-class sensitivity, confusion matrix,
   and compares with a rule-based baseline that maps the reference-limit
   findings directly to a pattern.
4. Saves the model (JSON, loaded by ncs_analysis), metrics.json and a figure.
"""

import argparse
import json
import os

import numpy as np

from nerve_robot.ncs.classifier import (CLASSES, FEATURE_LABELS, SoftmaxClassifier, confusion,
                                        make_dataset, rule_based)
from nerve_robot.ncs.processing import FEATURE_NAMES

PRETTY = {"normal": "Normal", "carpal_tunnel": "Carpal tunnel",
          "demyelinating": "Demyelinating", "axonal": "Axonal"}


def metrics(y_true, y_pred):
    M = confusion(y_true, y_pred)
    acc = float(np.trace(M) / M.sum())
    sens = {c: float(M[i, i] / M[i].sum()) for i, c in enumerate(CLASSES)}
    ppv = {c: float(M[i, i] / M[:, i].sum()) if M[:, i].sum() else float("nan")
           for i, c in enumerate(CLASSES)}
    return M, acc, sens, ppv


def plot(path, M_ml, acc_ml, M_rule, acc_rule, clf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    labels = [PRETTY[c] for c in CLASSES]
    for ax, M, title in ((axes[0], M_ml, f"Classifier, accuracy {acc_ml * 100:.1f}%"),
                         (axes[1], M_rule, f"Reference-limit rules, accuracy {acc_rule * 100:.1f}%")):
        ax.imshow(M / M.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                v = M[i, j]
                ax.text(j, i, str(v), ha="center", va="center",
                        color="white" if v > 0.6 * M[i].sum() else "black", fontsize=11)
        ax.set_xticks(range(len(CLASSES)))
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.set_yticks(range(len(CLASSES)))
        ax.set_yticklabels(labels)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true (simulated)")
        ax.set_title(title, fontsize=11)

    # standardised weights: which features push towards which class
    W = clf.W
    ax = axes[2]
    lim = np.abs(W).max()
    ax.imshow(W, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_yticks(range(len(FEATURE_NAMES)))
    ax.set_yticklabels([FEATURE_LABELS[n] for n in FEATURE_NAMES], fontsize=9)
    ax.set_xticks(range(len(CLASSES)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_title("Model weights (standardised features)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-train", type=int, default=300, help="training studies per class")
    ap.add_argument("--n-test", type=int, default=150, help="test studies per class")
    ap.add_argument("--train-seed", type=int, default=100)
    ap.add_argument("--test-seed", type=int, default=200)
    ap.add_argument("--out", default=os.path.expanduser("~/nerve_exams/model"))
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    print(f"Simulating {args.n_train} training studies per class...")
    Xtr, ytr, _ = make_dataset(args.n_train, args.train_seed)
    print(f"Simulating {args.n_test} independent test studies per class...")
    Xte, yte, rte = make_dataset(args.n_test, args.test_seed)

    clf = SoftmaxClassifier().fit(Xtr, ytr)
    M_ml, acc_ml, sens_ml, ppv_ml = metrics(yte, clf.predict(Xte))
    M_rule, acc_rule, sens_rule, ppv_rule = metrics(yte, [rule_based(r) for r in rte])

    print("\n================ TEST SET RESULTS ================")
    print(f"{'':16s}{'classifier':>12s}{'rules':>10s}   (sensitivity per class)")
    for c in CLASSES:
        print(f"{PRETTY[c]:16s}{sens_ml[c] * 100:11.1f}%{sens_rule[c] * 100:9.1f}%")
    print(f"{'Accuracy':16s}{acc_ml * 100:11.1f}%{acc_rule * 100:9.1f}%")
    print("\nConfusion matrix, classifier (rows true, columns predicted):")
    print("                " + "".join(f"{PRETTY[c][:12]:>14s}" for c in CLASSES))
    for i, c in enumerate(CLASSES):
        print(f"{PRETTY[c]:16s}" + "".join(f"{v:14d}" for v in M_ml[i]))

    model_path = os.path.join(args.out, "ncs_classifier.json")
    with open(model_path, "w") as f:
        f.write(clf.to_json())
    result = {
        "n_train_per_class": args.n_train, "n_test_per_class": args.n_test,
        "train_seed": args.train_seed, "test_seed": args.test_seed,
        "classifier": {"accuracy": acc_ml, "sensitivity": sens_ml, "ppv": ppv_ml,
                       "confusion": M_ml.tolist()},
        "rule_baseline": {"accuracy": acc_rule, "sensitivity": sens_rule, "ppv": ppv_rule,
                          "confusion": M_rule.tolist()},
        "classes": list(CLASSES), "features": FEATURE_NAMES,
        "note": "Simulated data only. Performance on real patients is unknown.",
    }
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(result, f, indent=2)
    fig_path = os.path.join(args.out, "classifier_evaluation.png")
    plot(fig_path, M_ml, acc_ml, M_rule, acc_rule, clf)
    print(f"\nSaved model    {model_path}")
    print(f"Saved metrics  {os.path.join(args.out, 'metrics.json')}")
    print(f"Saved figure   {fig_path}")


if __name__ == "__main__":
    main()
