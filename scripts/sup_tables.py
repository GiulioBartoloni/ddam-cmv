import glob
import os
import re
import sys

import matplotlib.pyplot as plt
import pandas as pd

from cmv.config import data_path

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else data_path("supervised", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.transparent": True,
    "figure.facecolor": "none",
    "axes.facecolor": "none",
})


# sweep over k
ks = [1, 2, 3, 4, 5, 6, 8, 10]
kept_k = [665.871, 306.746, 232.111, 177.783, 145.705, 120.126, 87.086, 66.204]
events_lost = [0.0, 39.1, 44.1, 56.1, 60.7, 66.7, 73.6, 78.4]
delta_share = [4.1, 4.9, 5.9, 5.6, 6.0, 5.8, 5.8, 5.9]
rule2_share = [1.0, 1.9, 2.3, 2.8, 3.2, 3.6, 4.4, 5.2]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

color1, color2 = "#2b5c8f", "#c0392b"
l1 = ax1.plot(ks, kept_k, marker="o", color=color1, linewidth=2, label="Kept sub-threads (k)")
ax1.axvline(3, color="gray", linestyle="--", linewidth=1.2)
ax1.set_xlabel("Observed prefix length (k comments)")
ax1.set_ylabel("Kept sub-threads (thousands)", color=color1)
ax1.tick_params(axis="y", labelcolor=color1)
ax1.set_xticks(ks)
ax1.grid(True, alpha=0.25)

ax1b = ax1.twinx()
l2 = ax1b.plot(ks, events_lost, marker="s", linestyle="--", color=color2, linewidth=2,
               label="First events lost (%)")
ax1b.set_ylabel("Early events dropped (%)", color=color2)
ax1b.tick_params(axis="y", labelcolor=color2)
ax1.set_title("Population size vs. early events dropped")
lines = l1 + l2
ax1.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8.5, frameon=True, framealpha=0.85)

ax2.plot(ks, delta_share, marker="o", color="#1e8449", linewidth=2, label="Delta (%)")
ax2.plot(ks, rule2_share, marker="^", color="#d35400", linewidth=2, label="Rule 2 (%)")
ax2.axvline(3, color="gray", linestyle="--", linewidth=1.2, label="Chosen k = 3")
ax2.set_xlabel("Observed prefix length (k comments)")
ax2.set_ylabel("Class prevalence in kept population (%)")
ax2.set_xticks(ks)
ax2.set_title("Minority class share by k")
ax2.legend(frameon=True, framealpha=0.85, fontsize=8.5)
ax2.grid(True, alpha=0.25)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_sup_k_sweep.png"), transparent=True)
plt.close()


# Test set results
df = pd.read_csv(data_path("supervised", "sup_results.csv"))
test = df[df["phase"] == "test"].copy()

configs = ["A", "T", "AT"]
x = range(len(configs))
w = 0.25

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

# Panel A: PR-AUC Delta (test 2017, refitted models vs simple baseline)
for idx, (m_name, label, col) in enumerate([
    ("simple", "Simple baseline", "#95a5a6"),
    ("LR", "Logistic Regression", "#2980b9"),
    ("RF", "Random Forest", "#1b4f72"),
]):
    vals = [test[(test["config"] == c) & (test["model"] == m_name)]["prauc_delta"].values[0] for c in configs]
    ax1.bar([i + (idx - 1) * w for i in x], vals, width=w, label=label, color=col)

ax1.axhline(0.082, color="#c0392b", linestyle="--", linewidth=1.2, label="Random scorer (0.082)")
ax1.set_xticks(list(x))
ax1.set_xticklabels(["A (Structure)", "T (Text)", "AT (Combined)"])
ax1.set_ylabel("PR-AUC (Delta)")
ax1.set_title("Test (2017) PR-AUC on Delta")
ax1.set_ylim(0, 0.165)
ax1.legend(fontsize=8.5, loc="upper left", framealpha=0.85)
ax1.grid(axis="y", alpha=0.25)

# Panel B: Macro-F1 before and after multipliers (train-only vs + mult)
for idx, (m_name, label, col) in enumerate([
    ("LR train-only", "LR (argmax)", "#85c1e9"),
    ("LR + mult", "LR (+ multipliers)", "#2471a3"),
    ("RF train-only", "RF (argmax)", "#f5b041"),
    ("RF + mult", "RF (+ multipliers)", "#d35400"),
]):
    vals = [test[(test["config"] == c) & (test["model"] == m_name)]["macro_f1"].values[0] for c in configs]
    ax2.bar([i + (idx - 1.5) * 0.19 for i in x], vals, width=0.19, label=label, color=col)

ax2.axhline(0.324, color="black", linestyle=":", linewidth=1.2, label="Random prior (0.324)")
ax2.axhline(0.314, color="gray", linestyle="--", linewidth=1.1, label="Majority class (0.314)")
ax2.set_xticks(list(x))
ax2.set_xticklabels(["A (Structure)", "T (Text)", "AT (Combined)"])
ax2.set_ylabel("Macro-F1")
ax2.set_title("Test (2017) Macro-F1: Argmax vs. Threshold Multipliers")
ax2.set_ylim(0, 0.45)
ax2.legend(fontsize=8, loc="upper right", ncol=2, framealpha=0.85)
ax2.grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_sup_test_results.png"), transparent=True)
plt.close()


# feature importance random forest on A
imp = [
    ("t3_h (time to 3rd comment)", 0.165),
    ("gap_h (t3 - t2)", 0.146),
    ("root_rank (comment order in post)", 0.133),
    ("t2_h (time to 2nd comment)", 0.091),
    ("root_author_replied", 0.082),
    ("hour_cos", 0.065),
    ("hour_sin", 0.065),
    ("n_op (OP comments)", 0.053),
    ("n_authors (distinct authors)", 0.053),
    ("dow_sin", 0.041),
    ("op_replied_to_root", 0.037),
    ("dow_cos", 0.033),
    ("n_direct_replies", 0.012),
    ("max_depth", 0.011),
    ("n_mod", 0.010),
    ("root_is_mod", 0.001),
][::-1]

labels, scores = zip(*imp)
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.barh(labels, scores, color="#2b5c8f")
ax.set_xlabel("Gini Feature Importance")
ax.set_title("Random Forest Feature Importance - Configuration A (Structure)")
ax.grid(axis="x", alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_sup_feature_importance.png"), transparent=True)
plt.close()

print(f"Saved figures in {OUT_DIR}: fig_sup_k_sweep.png, fig_sup_test_results.png, fig_sup_feature_importance.png")


# multi-seed stability comparison on test set
seed_files = sorted(f for f in glob.glob(data_path("supervised", "sup_results*.csv")) if "quick" not in f)

if len(seed_files) > 1:
    dfs = []
    for f in seed_files:
        d = pd.read_csv(f)
        m = re.search(r"_s(\d+)", f)
        d["seed"] = int(m.group(1)) if m else 42
        dfs.append(d)

    all_seeds = pd.concat(dfs, ignore_index=True)
    test_s = all_seeds[all_seeds["phase"] == "test"].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))

    # Panel A: PR-AUC Delta across seeds (refitted RF models)
    t_prauc = [("A", "RF", "A + RF"), ("T", "RF", "T + RF"), ("AT", "RF", "AT + RF")]
    for idx, (cfg, mod, lbl) in enumerate(t_prauc):
        sub = test_s[(test_s["config"] == cfg) & (test_s["model"] == mod)]
        mean_v = sub["prauc_delta"].mean()
        std_v = sub["prauc_delta"].std(ddof=1)
        ax1.bar(idx, mean_v, yerr=std_v, capsize=5, width=0.5, color="#1b4f72", alpha=0.85)
        ax1.scatter([idx] * len(sub), sub["prauc_delta"], color="#e74c3c", zorder=5, s=35,
                    label="Individual seeds" if idx == 0 else "")

    ax1.axhline(0.082, color="#c0392b", linestyle="--", linewidth=1.2, label="Random scorer (0.082)")
    ax1.set_xticks(range(len(t_prauc)))
    ax1.set_xticklabels([x[2] for x in t_prauc])
    ax1.set_ylabel("PR-AUC (Delta)")
    ax1.set_title(f"Test (2017) PR-AUC Stability across {len(seed_files)} Seeds")
    ax1.set_ylim(0, 0.165)
    ax1.legend(fontsize=8.5, loc="upper left", framealpha=0.85)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Macro-F1 across seeds (Random vs RF + mult)
    t_f1 = [
        ("A", "random", "Random prior"),
        ("A", "RF + mult", "A + RF (+ mult)"),
        ("T", "RF + mult", "T + RF (+ mult)"),
        ("AT", "RF + mult", "AT + RF (+ mult)"),
    ]
    for idx, (cfg, mod, lbl) in enumerate(t_f1):
        sub = test_s[(test_s["config"] == cfg) & (test_s["model"] == mod)]
        mean_v = sub["macro_f1"].mean()
        std_v = sub["macro_f1"].std(ddof=1)
        col = "#95a5a6" if mod == "random" else "#d35400"
        ax2.bar(idx, mean_v, yerr=std_v, capsize=5, width=0.5, color=col, alpha=0.85)
        ax2.scatter([idx] * len(sub), sub["macro_f1"], color="#1b4f72", zorder=5, s=35,
                    label="Individual seeds" if idx == 0 else "")

    ax2.set_xticks(range(len(t_f1)))
    ax2.set_xticklabels([x[2] for x in t_f1], rotation=12)
    ax2.set_ylabel("Macro-F1")
    ax2.set_title(f"Test (2017) Macro-F1 Stability across {len(seed_files)} Seeds")
    ax2.set_ylim(0, 0.45)
    ax2.legend(fontsize=8.5, loc="upper left", framealpha=0.85)
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_sup_seeds.png"), transparent=True)
    plt.close()
    print(f"Saved: {os.path.join(OUT_DIR, 'fig_sup_seeds.png')} (from {len(seed_files)} seed runs)")
else:
    print("Only 1 seed file found; skipping fig_sup_seeds.png")