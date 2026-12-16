"""Estimate reliability and compare area selection strategies."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from refinement.paths import CATEGORIES, CATEGORY_NAMES

CANDIDATES = {"threshold_baseline": "Dinomaly threshold", "area_regression": "Area MLP",
              "cnn_v1": "CNN v1", "cnn_v2": "CNN v2"}
# Area criteria. "abs" bounds the absolute error in percentage points. "rel25" allows
# 25% of the annotated area plus 0.25 pp, so large defects are not failed just for
# being large. The main criterion (1 pp absolute) was fixed before seeing the results.
CRITERIA = {"abs 0.5 pp": (0.5, 0.0), "abs 1 pp": (1.0, 0.0), "abs 2 pp": (2.0, 0.0), "rel 25% + 0.25 pp": (0.25, 0.25)}
MAIN = "abs 1 pp"
REVIEW = [0.1, 0.2, 0.3]
INK, GRAY = "#17253a", "#8a94a3"
COLORS = {"learned": "#2f6db5", "simple": "#e0a03a", "random": "#b8bec8", "area_only": "#7fb0e0"}


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        for k, v in r.items():
            if k not in ("category", "image_id", "label", "official_split", "type_prediction") and v != "":
                r[k] = float(v)
    return rows


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# features

def area(r, method):
    return r["area_regression_area_pct"] if method == "area_regression" else r[f"{method}_area_pct"]


def spread(r):
    return float(np.std([area(r, m) for m in CANDIDATES]))


def has_type_output(r):
    return r["cnn_v2_area_pct"] > 0


def area_features(r):
    v2 = r["cnn_v2_area_pct"]
    return [np.log1p(v2), np.log1p(r["cnn_v2_components"]), r["cnn_v2_largest_share"],
            np.log1p(r["cnn_v2_uncertain_pct"]), r["cnn_v2_mean_prob_in_mask"],
            np.log1p(abs(v2 - r["threshold_baseline_area_pct"])), np.log1p(abs(v2 - r["area_regression_area_pct"])),
            np.log1p(abs(v2 - r["cnn_v1_area_pct"])), np.log1p(spread(r)), np.log1p(r["area_regression_area_pct"]),
            r["heatmap_max"], r["heatmap_p99"], r["heatmap_mean"],
            *[float(r["category"] == c) for c in CATEGORIES]]


AREA_NAMES = ["log CNN v2 area", "log CNN v2 components", "CNN v2 largest-component share",
              "log CNN v2 uncertain border", "CNN v2 mean probability in mask", "log |v2 - baseline|",
              "log |v2 - area MLP|", "log |v2 - v1|", "log spread of 4 estimates", "log area MLP estimate",
              "heatmap max", "heatmap p99", "heatmap mean", "is wood", "is tile", "is metal nut"]


def type_features(r):
    out = has_type_output(r)
    return [r["type_p_max"] if out else 1.0, r["type_margin"] if out else 1.0, r["type_entropy"] if out else 0.0,
            float(out), np.log(r["type_classes"])]


TYPE_NAMES = ["type top probability", "type margin", "type entropy", "type is reported", "log number of types"]


def area_within(pred, gt, criterion):
    a, b = CRITERIA[criterion]
    return abs(pred - gt) <= (a if b == 0 else a * gt + b)


def targets(rows, criterion):
    area_ok = np.array([area_within(r["cnn_v2_area_pct"], r["gt_area_pct"], criterion) for r in rows])
    type_ok = np.array([r["label"] == "good" or r["type_prediction"] == r["label"] for r in rows])
    return area_ok, type_ok, area_ok & type_ok


def simple_scores(rows):
    area_s = np.array([-spread(r) for r in rows])
    type_s = np.array([type_features(r)[0] for r in rows])
    ranks = lambda x: np.argsort(np.argsort(x)) / (len(x) - 1)
    return area_s, type_s, (ranks(area_s) + ranks(type_s)) / 2


# scorers

def oof_logistic(X, y, repeats=5, seed=0):
    """Out-of-fold probability of y=1, averaged over repeated stratified 5-fold CV."""
    scores, counts = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=seed).split(X, y):
        model = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
                             {"logisticregression__C": [0.01, 0.1, 1.0]},
                             cv=StratifiedKFold(3, shuffle=True, random_state=seed), scoring="roc_auc")
        model.fit(X[tr], y[tr])
        scores[te] += model.predict_proba(X[te])[:, 1]
        counts[te] += 1
    return scores / counts


def auroc_ci(score, ok, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    value = roc_auc_score(ok, score)
    draws = []
    for _ in range(n_boot):
        i = rng.integers(0, len(ok), len(ok))
        if ok[i].all() or not ok[i].any():
            continue
        draws.append(roc_auc_score(ok[i], score[i]))
    return value, *np.percentile(draws, [2.5, 97.5])


def paired_auroc_diff(a, b, ok, n_boot=2000, seed=1):
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        i = rng.integers(0, len(ok), len(ok))
        if ok[i].all() or not ok[i].any():
            continue
        draws.append(roc_auc_score(ok[i], a[i]) - roc_auc_score(ok[i], b[i]))
    return roc_auc_score(ok, a) - roc_auc_score(ok, b), *np.percentile(draws, [2.5, 97.5])


def category_prior(rows, ok, sel):
    """Pass rate of the image's own category: knowing only which product it is. This is
    computed on all images of the category (three numbers in total); a leave-one-out
    rate would be biased against each image's own outcome."""
    cats = np.array([r["category"] for r in rows])
    prior = np.full(len(rows), np.nan)
    for c in CATEGORIES:
        idx = sel & (cats == c)
        prior[idx] = ok[idx].mean()
    return prior


def review_curve(score, ok, fractions):
    """Send the lowest-scoring share of images to review; report the rest."""
    order = np.argsort(score)
    n, fails = len(ok), (~ok).sum()
    out = []
    for f in fractions:
        k = int(round(f * n))
        reviewed, accepted = order[:k], order[k:]
        out.append({"review_fraction": f, "reviewed_images": k,
                    "accepted_pass_rate": float(ok[accepted].mean()) if len(accepted) else float("nan"),
                    "failures_caught": float((~ok[reviewed]).sum() / fails) if fails else float("nan")})
    return out


def calibration(prob, ok, bins=5):
    edges = np.quantile(prob, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, prob, side="right") - 1, 0, bins - 1)
    rows, ece = [], 0.0
    for b in range(bins):
        sel = idx == b
        if sel.any():
            rows.append({"bin": b, "images": int(sel.sum()), "mean_predicted": float(prob[sel].mean()),
                         "observed_pass_rate": float(ok[sel].mean())})
            ece += sel.mean() * abs(prob[sel].mean() - ok[sel].mean())
    return rows, float(ece)


# reward model

def reward_rows(rows):
    X, y, img, meth = [], [], [], []
    for i, r in enumerate(rows):
        values = {m: area(r, m) for m in CANDIDATES}
        med = float(np.median(list(values.values())))
        for m, v in values.items():
            comp = r[f"{m}_components"] if m != "area_regression" else 0.0
            share = r[f"{m}_largest_share"] if m != "area_regression" else 1.0
            X.append([*[float(m == c) for c in CANDIDATES], np.log1p(v), np.log1p(abs(v - med)),
                      np.log1p(abs(v - values["cnn_v2"])), np.log1p(abs(v - values["threshold_baseline"])),
                      np.log1p(abs(v - values["area_regression"])), np.log1p(comp), share,
                      np.log1p(r["cnn_v2_uncertain_pct"]), r["heatmap_max"], r["heatmap_p99"], r["heatmap_mean"],
                      *[float(r["category"] == c) for c in CATEGORIES]])
            y.append(np.log1p(abs(v - r["gt_area_pct"])))
            img.append(i)
            meth.append(m)
    return np.array(X), np.array(y), np.array(img), np.array(meth)


def reward_selection(rows, n_boot, seed=0):
    X, y, img, meth = reward_rows(rows)
    folds = np.array([rows[i]["fold"] for i in img])
    cats = np.array([rows[i]["category"] for i in img])
    groups = np.array([f"{c}-{int(f)}" for c, f in zip(cats, folds)])
    pred = np.zeros(len(y))
    # Hold out one fold of the pipeline at a time, across all categories, so that no
    # image's candidates appear in both training and prediction.
    for f in sorted(set(folds)):
        te = folds == f
        model = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300,
                                              min_samples_leaf=15, l2_regularization=1.0, random_state=seed)
        model.fit(X[~te], y[~te])
        pred[te] = model.predict(X[te])
    per_image = []
    for i, r in enumerate(rows):
        sel = img == i
        values = {m: area(r, m) for m in CANDIDATES}
        errors = {m: abs(v - r["gt_area_pct"]) for m, v in values.items()}
        chosen = meth[sel][np.argmin(pred[sel])]
        mean_v, med_v = np.mean(list(values.values())), np.median(list(values.values()))
        per_image.append({"category": r["category"], "image_id": r["image_id"], "label": r["label"],
                          "gt_area_pct": r["gt_area_pct"], "reward_choice": chosen,
                          **{f"predicted_log_error_{m}": float(p) for m, p in zip(meth[sel], pred[sel])},
                          **{f"error_{m}": e for m, e in errors.items()},
                          "error_mean_of_4": abs(mean_v - r["gt_area_pct"]),
                          "error_median_of_4": abs(med_v - r["gt_area_pct"]),
                          "error_reward_selected": errors[chosen], "error_oracle": min(errors.values())})
    strategies = {**{f"always {CANDIDATES[m]}": f"error_{m}" for m in CANDIDATES},
                  "mean of 4": "error_mean_of_4", "median of 4": "error_median_of_4",
                  "reward-model selection": "error_reward_selected", "oracle (best of 4)": "error_oracle"}
    rng = np.random.default_rng(seed)
    summary = []
    for category in CATEGORIES + ["pooled"]:
        group = [p for p in per_image if category in ("pooled", p["category"])]
        base = np.array([p["error_cnn_v2"] for p in group])
        for name, key in strategies.items():
            e = np.array([p[key] for p in group])
            boots = [(e[i].mean(), (e[i] - base[i]).mean()) for i in (rng.integers(0, len(e), len(e)) for _ in range(n_boot))]
            b = np.array(boots)
            summary.append({"category": category, "strategy": name, "images": len(e), "area_mae_pp": float(e.mean()),
                            "ci_low": float(np.percentile(b[:, 0], 2.5)), "ci_high": float(np.percentile(b[:, 0], 97.5)),
                            "diff_vs_cnn_v2": float((e - base).mean()),
                            "diff_ci_low": float(np.percentile(b[:, 1], 2.5)),
                            "diff_ci_high": float(np.percentile(b[:, 1], 97.5))})
    return per_image, summary


# figures

def plot_review(curves_by_criterion, output):
    labels = {"learned": "Learned combined scorer", "simple": "Training-free signals", "size_only": "Predicted size only"}
    colors = {**COLORS, "size_only": "#9aa5b1"}
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.6), layout="constrained")
    for row, (crit, (curves, base_rate)) in enumerate(curves_by_criterion.items()):
        for key, curve in curves.items():
            x = [c["review_fraction"] for c in curve]
            ls = ":" if key == "size_only" else "-"
            axes[row, 0].plot(x, [c["accepted_pass_rate"] for c in curve], color=colors[key], lw=1.8, ls=ls, label=labels[key])
            axes[row, 1].plot(x, [c["failures_caught"] for c in curve], color=colors[key], lw=1.8, ls=ls, label=labels[key])
        xs = np.linspace(0, 0.95, 50)
        axes[row, 0].plot(xs, np.full_like(xs, base_rate), color=COLORS["random"], ls="--", lw=1.2, label="Random review")
        axes[row, 1].plot(xs, xs, color=COLORS["random"], ls="--", lw=1.2, label="Random review")
        axes[row, 0].set_ylabel(f"Pass rate of accepted outputs\n(area: {crit})")
        axes[row, 1].set_ylabel("Share of failures sent to review")
    for ax in axes.ravel():
        ax.set_xlabel("Share of images sent to human review")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0, 0.95)
    axes[0, 0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.savefig(output / "review_curves.png", dpi=180)
    plt.close(fig)


def plot_auroc(table, output):
    tasks = [("area", "Area within 1 pp"), ("type", "Type correct\n(defects only)"), ("combined", "Area and type OK")]
    scorers = [("simple", "Training-free signal", COLORS["simple"]), ("category prior", "Category only", "#b8bec8"),
               ("learned", "Learned scorer", COLORS["learned"])]
    fig, ax = plt.subplots(figsize=(7.2, 3.4), layout="constrained")
    x = np.arange(len(tasks))
    for j, (scorer, label, color) in enumerate(scorers):
        rows = [next(r for r in table if r["task"] == t and r["scorer"] == scorer and r["area_criterion"] == MAIN
                     and r["images_subset"] == ("defective" if t == "type" else "all")) for t, _ in tasks]
        v = np.array([r["auroc"] for r in rows])
        err = np.array([v - [r["auroc_ci_low"] for r in rows], [r["auroc_ci_high"] for r in rows] - v])
        ax.bar(x + (j - 1) * 0.27, v, 0.25, yerr=err, capsize=3, color=color, label=label)
    ax.axhline(0.5, color=GRAY, ls="--", lw=1)
    ax.set_xticks(x, [t[1] for t in tasks])
    ax.set_ylim(0.2, 1.0)
    ax.set_ylabel("AUROC for spotting failures, 95% CI", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=3)
    fig.savefig(output / "scorer_auroc.png", dpi=180)
    plt.close(fig)


def plot_calibration(cal, prob, ok, output):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), layout="constrained")
    axes[0].plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1)
    axes[0].plot([c["mean_predicted"] for c in cal], [c["observed_pass_rate"] for c in cal], "o-", color=COLORS["learned"])
    for c in cal:
        axes[0].annotate(str(c["images"]), (c["mean_predicted"], c["observed_pass_rate"]), textcoords="offset points",
                         xytext=(4, -10), fontsize=7, color=GRAY)
    axes[0].set_xlabel("Predicted probability of passing")
    axes[0].set_ylabel("Observed pass rate")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1.02)
    bins = np.linspace(0, 1, 21)
    axes[1].hist(prob[ok], bins=bins, color=COLORS["learned"], alpha=0.75, label="Passed")
    axes[1].hist(prob[~ok], bins=bins, color="#c0504d", alpha=0.75, label="Failed")
    axes[1].set_xlabel("Combined reliability score")
    axes[1].set_ylabel("Images")
    axes[1].legend(fontsize=8, frameon=False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "calibration.png", dpi=180)
    plt.close(fig)


def plot_reward(summary, per_image, output):
    names = ["always Dinomaly threshold", "always Area MLP", "always CNN v1", "always CNN v2", "mean of 4",
             "median of 4", "reward-model selection", "oracle (best of 4)"]
    colors = ["#b8bec8"] * 4 + ["#d9c59a", "#d9c59a", "#2f6db5", "#5c6b7a"]
    colors[3] = "#7fb0e0"
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained", gridspec_kw={"width_ratios": [1.6, 1]})
    rows = [next(r for r in summary if r["category"] == "pooled" and r["strategy"] == n) for n in names]
    v = np.array([r["area_mae_pp"] for r in rows])
    err = np.array([v - [r["ci_low"] for r in rows], [r["ci_high"] for r in rows] - v])
    axes[0].barh(np.arange(len(names))[::-1], v, xerr=err, color=colors, capsize=3)
    axes[0].set_yticks(np.arange(len(names))[::-1], [n[0].upper() + n[1:] for n in names], fontsize=8.5)
    axes[0].set_xlabel("Pooled area MAE (pp), 95% CI, all 311 images")
    counts = {c: [sum(p["reward_choice"] == m for p in per_image if p["category"] == c) for m in CANDIDATES] for c in CATEGORIES}
    left = np.zeros(len(CATEGORIES))
    method_colors = ["#b8bec8", "#e0a03a", "#9ecae1", "#2f6db5"]
    for j, m in enumerate(CANDIDATES):
        vals = np.array([counts[c][j] for c in CATEGORIES])
        axes[1].barh(np.arange(len(CATEGORIES))[::-1], vals, left=left, color=method_colors[j], label=CANDIDATES[m])
        left += vals
    axes[1].set_yticks(np.arange(len(CATEGORIES))[::-1], [CATEGORY_NAMES[c] for c in CATEGORIES])
    axes[1].set_xlabel("Images: estimate chosen by the reward model")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower right", ncol=4, frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "reward_selection.png", dpi=180)
    plt.close(fig)


# main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path(".runs/reliability"))
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    out = args.out
    rows = read_rows(out / "pipeline_oof.csv")
    defects = np.array([r["label"] != "good" for r in rows])
    XA = np.array([area_features(r) for r in rows])
    XT = np.array([type_features(r) + area_features(r)[:2] + area_features(r)[-3:] for r in rows])
    XC = np.hstack([XA, np.array([type_features(r) for r in rows])])
    simple_area, simple_type, simple_comb = simple_scores(rows)
    # A trivial reference: larger predicted defects tend to have larger absolute errors.
    size_only = np.array([-r["cnn_v2_area_pct"] for r in rows])

    table, per_image, scores_main, combined_by_criterion = [], [], {}, {}
    for tau in CRITERIA:
        area_ok, type_ok, comb_ok = targets(rows, tau)
        learned_area = oof_logistic(XA, area_ok)
        learned_comb = oof_logistic(XC, comb_ok)
        combined_by_criterion[tau] = (learned_comb, comb_ok)
        if tau == MAIN:
            learned_type = np.full(len(rows), np.nan)
            learned_type[defects] = oof_logistic(XT[defects], type_ok[defects])
            scores_main = {"area": learned_area, "type": learned_type, "combined": learned_comb}
        everyone = np.ones(len(rows), bool)
        tasks = [("area", "all", learned_area, simple_area, area_ok, everyone),
                 ("area", "defective", learned_area, simple_area, area_ok, defects),
                 ("combined", "all", learned_comb, simple_comb, comb_ok, everyone),
                 ("combined", "defective", learned_comb, simple_comb, comb_ok, defects)]
        if tau == MAIN:
            tasks.insert(2, ("type", "defective", learned_type, simple_type, type_ok, defects))
        for task, subset, learned, simple, ok, sel in tasks:
            scorers = [("learned", learned), ("simple", simple), ("category prior", category_prior(rows, ok, sel))]
            if task != "type":
                scorers.append(("size only", size_only))
            for scorer, s in scorers:
                a, lo, hi = auroc_ci(s[sel], ok[sel], args.bootstrap)
                table.append({"task": task, "images_subset": subset, "area_criterion": tau if task != "type" else MAIN,
                              "scorer": scorer, "images": int(sel.sum()), "failures": int((~ok[sel]).sum()),
                              "auroc": a, "auroc_ci_low": lo, "auroc_ci_high": hi})
            d, lo, hi = paired_auroc_diff(learned[sel], simple[sel], ok[sel], args.bootstrap)
            table.append({"task": task, "images_subset": subset, "area_criterion": tau if task != "type" else MAIN,
                          "scorer": "learned minus simple", "images": int(sel.sum()), "failures": int((~ok[sel]).sum()),
                          "auroc": d, "auroc_ci_low": lo, "auroc_ci_high": hi})

    area_ok, type_ok, comb_ok = targets(rows, MAIN)
    cats = np.array([r["category"] for r in rows])
    within = []
    for task, learned, simple, ok, base in (("area", scores_main["area"], simple_area, area_ok, np.ones(len(rows), bool)),
                                            ("type", scores_main["type"], simple_type, type_ok, defects),
                                            ("combined", scores_main["combined"], simple_comb, comb_ok, np.ones(len(rows), bool))):
        for c in CATEGORIES:
            sel = base & (cats == c)
            entry = {"task": task, "category": c, "images": int(sel.sum()), "failures": int((~ok[sel]).sum())}
            for scorer, sc in (("learned", learned), ("simple", simple), ("size only", size_only)):
                if task == "type" and scorer == "size only":
                    continue
                entry[f"auroc_{scorer.replace(' ', '_')}"] = (float(roc_auc_score(ok[sel], sc[sel]))
                                                              if 0 < ok[sel].sum() < sel.sum() else "")
            within.append(entry)
    errors = np.array([abs(r["cnn_v2_area_pct"] - r["gt_area_pct"]) for r in rows])
    rho_learned = spearmanr(scores_main["area"], -errors).statistic
    rho_simple = spearmanr(simple_area, -errors).statistic
    fractions = list(np.round(np.arange(0, 0.951, 0.05), 2))
    curves_by_criterion, review_rows = {}, []
    for crit in (MAIN, "rel 25% + 0.25 pp"):
        learned_c, ok_c = combined_by_criterion[crit]
        curves = {"learned": review_curve(learned_c, ok_c, fractions),
                  "simple": review_curve(simple_comb, ok_c, fractions),
                  "size_only": review_curve(size_only, ok_c, fractions)}
        curves_by_criterion[crit] = (curves, float(ok_c.mean()))
        review_rows += [{"area_criterion": crit, "scorer": k, **c} for k, curve in curves.items() for c in curve]
        review_rows += [{"area_criterion": crit, "scorer": "random", "review_fraction": f,
                         "reviewed_images": int(round(f * len(rows))), "accepted_pass_rate": float(ok_c.mean()),
                         "failures_caught": f} for f in fractions]
    cal, ece = calibration(scores_main["combined"], comb_ok)

    # Coefficients of the combined scorer fitted on all images (for interpretation only).
    full = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)).fit(XC, comb_ok)
    coefs = sorted(zip(AREA_NAMES + TYPE_NAMES, full[-1].coef_[0]), key=lambda t: -abs(t[1]))

    for i, r in enumerate(rows):
        per_image.append({"category": r["category"], "image_id": r["image_id"], "label": r["label"],
                          "gt_area_pct": r["gt_area_pct"], "cnn_v2_area_pct": r["cnn_v2_area_pct"],
                          "cnn_v2_area_error_pp": errors[i], "type_prediction": r["type_prediction"],
                          "area_ok": bool(area_ok[i]), "type_ok": bool(type_ok[i]), "pass": bool(comb_ok[i]),
                          "score_area": scores_main["area"][i],
                          "score_type": "" if np.isnan(scores_main["type"][i]) else scores_main["type"][i],
                          "score_combined": scores_main["combined"][i],
                          "simple_spread_pp": -simple_area[i], "simple_type_p_max": simple_type[i]})
    reward_per_image, reward_summary = reward_selection(rows, args.bootstrap)

    write_csv(out / "reliability_auroc.csv", table)
    write_csv(out / "reliability_per_image.csv", per_image)
    write_csv(out / "reliability_auroc_by_category.csv", within)
    write_csv(out / "review_curves.csv", review_rows)
    write_csv(out / "calibration.csv", cal + [{"bin": "ECE", "images": len(rows), "mean_predicted": ece}])
    write_csv(out / "combined_scorer_coefficients.csv", [{"feature": n, "standardized_coefficient": c} for n, c in coefs])
    write_csv(out / "reward_per_image.csv", reward_per_image)
    write_csv(out / "reward_selection.csv", reward_summary)
    write_csv(out / "reliability_overview.csv", [{
        "images": len(rows), "defective_images": int(defects.sum()), "area_criterion": MAIN,
        "area_pass_rate": float(area_ok.mean()), "type_accuracy_defects": float(type_ok[defects].mean()),
        "combined_pass_rate": float(comb_ok.mean()), "spearman_area_score_learned": float(rho_learned),
        "spearman_area_score_simple": float(rho_simple), "combined_ece": ece}])
    plot_review(curves_by_criterion, out)
    plot_auroc(table, out)
    plot_calibration(cal, scores_main["combined"], comb_ok, out)
    plot_reward(reward_summary, reward_per_image, out)

    for r in table:
        print(f"{r['task']:9} {r['images_subset']:9} crit={r['area_criterion']:<18} {r['scorer']:21} AUROC {r['auroc']:+.3f} [{r['auroc_ci_low']:+.2f}, {r['auroc_ci_high']:+.2f}]")
    print(f"pass rate {comb_ok.mean():.3f}, ECE {ece:.3f}, spearman learned {rho_learned:.3f} simple {rho_simple:.3f}")
    for r in reward_summary:
        if r["category"] == "pooled":
            print(f"{r['strategy']:26} MAE {r['area_mae_pp']:.3f} diff vs v2 {r['diff_vs_cnn_v2']:+.3f} [{r['diff_ci_low']:+.2f}, {r['diff_ci_high']:+.2f}]")


if __name__ == "__main__":
    main()
