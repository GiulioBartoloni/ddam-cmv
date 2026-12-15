import glob
import os
import re
import sys

import pandas as pd

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "supervised", "tables")
os.makedirs(OUT_DIR, exist_ok=True)


seed_files = sorted(f for f in glob.glob("data/supervised/sup_results*.csv") if "quick" not in f)
if not seed_files:
    raise FileNotFoundError("No sup_results*.csv files found in the current directory.")

dfs = []
for f in seed_files:
    d = pd.read_csv(f)
    m = re.search(r"_s(\d+)", f)
    d["seed"] = int(m.group(1)) if m else 42
    d["source_file"] = f
    dfs.append(d)

all_df = pd.concat(dfs, ignore_index=True)
seeds_found = sorted(all_df["seed"].unique())
primary_seed = 42 if 42 in seeds_found else seeds_found[0]

print(f"Loaded {len(seed_files)} file(s) -> seeds: {seeds_found} (primary seed: {primary_seed})")


def fmt_num(val, decimals=4):
    if pd.isna(val):
        return "–"
    return f"{val:.{decimals}f}"


def fmt_ms(mean_v, std_v, decimals=4):
    if pd.isna(mean_v):
        return "–"
    if pd.isna(std_v):
        return f"{mean_v:.{decimals}f}"
    return f"{mean_v:.{decimals}f} ± {std_v:.{decimals}f}"


def clean_model_label(cfg, mod):
    mapping = {
        ("A", "majority"): "Majority class",
        ("A", "random"): "Random prior",
        ("A", "simple"): "Depth-2 tree (simple)",
        ("A", "LR"): "LR (refit, argmax)",
        ("A", "RF"): "RF (refit, argmax)",
        ("A", "LR train-only"): "LR (train-only, argmax)",
        ("A", "LR + mult"): "LR + mult (train-only)",
        ("A", "RF train-only"): "RF (train-only, argmax)",
        ("A", "RF + mult"): "RF + mult (train-only)",
        ("T", "majority"): "Majority class",
        ("T", "random"): "Random prior",
        ("T", "simple"): "Naive Bayes (simple)",
        ("T", "LR"): "LR (refit, argmax)",
        ("T", "RF"): "RF (refit, argmax)",
        ("T", "LR train-only"): "LR (train-only, argmax)",
        ("T", "LR + mult"): "LR + mult (train-only)",
        ("T", "RF train-only"): "RF (train-only, argmax)",
        ("T", "RF + mult"): "RF + mult (train-only)",
        ("AT", "majority"): "Majority class",
        ("AT", "random"): "Random prior",
        ("AT", "simple"): "Depth-2 tree (simple)",
        ("AT", "LR"): "LR (refit, argmax)",
        ("AT", "RF"): "RF (refit, argmax)",
        ("AT", "LR train-only"): "LR (train-only, argmax)",
        ("AT", "LR + mult"): "LR + mult (train-only)",
        ("AT", "RF train-only"): "RF (train-only, argmax)",
        ("AT", "RF + mult"): "RF + mult (train-only)",
    }
    return mapping.get((cfg, mod), mod)



#table 1: validation selection and  multipliers (primary seed)

val_main = all_df[(all_df["phase"] == "val") & (all_df["seed"] == primary_seed)].copy()
val_rows = []
for cfg in ["A", "T", "AT"]:
    for b_mod in ["majority", "random", "simple"]:
        r = val_main[(val_main["config"] == cfg) & (val_main["model"] == b_mod)].iloc[0]
        val_rows.append({
            "config": cfg,
            "model": clean_model_label(cfg, b_mod),
            "params": r["params"],
            "macro_f1": r["macro_f1"],
            "prauc_delta": r["prauc_delta"],
            "prauc_rule2": r["prauc_rule2"],
            "lift_mean": r["lift_mean"],
        })
    for algo in ["LR", "RF"]:
        sub = val_main[(val_main["config"] == cfg) & (val_main["model"] == algo)]
        best_r = sub.loc[sub["lift_mean"].idxmax()]
        val_rows.append({
            "config": cfg,
            "model": f"{algo} (best candidate)",
            "params": best_r["params"],
            "macro_f1": best_r["macro_f1"],
            "prauc_delta": best_r["prauc_delta"],
            "prauc_rule2": best_r["prauc_rule2"],
            "lift_mean": best_r["lift_mean"],
        })
        mult_r = val_main[(val_main["config"] == cfg) & (val_main["model"] == f"{algo} + mult")].iloc[0]
        val_rows.append({
            "config": cfg,
            "model": f"{algo} + mult",
            "params": mult_r["params"],
            "macro_f1": mult_r["macro_f1"],
            "prauc_delta": mult_r["prauc_delta"],
            "prauc_rule2": mult_r["prauc_rule2"],
            "lift_mean": mult_r["lift_mean"],
        })

df_val_table = pd.DataFrame(val_rows)
df_val_table.to_csv(os.path.join(OUT_DIR, "sup_table_val_selection.csv"), index=False)

#table 2: test set results (primary seeds)
test_main = all_df[(all_df["phase"] == "test") & (all_df["seed"] == primary_seed)].copy()
test_main["model_label"] = [clean_model_label(r["config"], r["model"]) for _, r in test_main.iterrows()]
test_main.to_csv(os.path.join(OUT_DIR, "sup_table_test_main.csv"), index=False)


#table 3: multi-seed validation comparison

val_all = all_df[all_df["phase"] == "val"].copy()
val_seed_rows = []
for seed, grp in val_all.groupby("seed"):
    for cfg in ["A", "T", "AT"]:
        for algo in ["LR", "RF"]:
            sub = grp[(grp["config"] == cfg) & (grp["model"] == algo)]
            best_r = sub.loc[sub["lift_mean"].idxmax()]
            mult_r = grp[(grp["config"] == cfg) & (grp["model"] == f"{algo} + mult")].iloc[0]
            val_seed_rows.append({
                "seed": seed,
                "config": cfg,
                "algorithm": algo,
                "best_params": best_r["params"],
                "val_lift_mean": best_r["lift_mean"],
                "multipliers": mult_r["params"],
                "val_macro_f1_mult": mult_r["macro_f1"],
            })

df_val_seeds = pd.DataFrame(val_seed_rows)
df_val_seeds.to_csv(os.path.join(OUT_DIR, "sup_seeds_val_comparison.csv"), index=False)


#tables 4 and 5: multi-seed test set summary (mean ± std)

test_all = all_df[all_df["phase"] == "test"].copy()
summary = (
    test_all.groupby(["config", "model"], sort=False)
    .agg(
        n_seeds=("seed", "count"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        f1_neither_mean=("f1_neither", "mean"),
        f1_neither_std=("f1_neither", "std"),
        f1_delta_mean=("f1_delta", "mean"),
        f1_delta_std=("f1_delta", "std"),
        f1_rule2_mean=("f1_rule2", "mean"),
        f1_rule2_std=("f1_rule2", "std"),
        prauc_delta_mean=("prauc_delta", "mean"),
        prauc_delta_std=("prauc_delta", "std"),
        prauc_rule2_mean=("prauc_rule2", "mean"),
        prauc_rule2_std=("prauc_rule2", "std"),
        prauc_mean_avg=("prauc_mean", "mean"),
        prauc_mean_std=("prauc_mean", "std"),
        lift_mean_avg=("lift_mean", "mean"),
        lift_mean_std=("lift_mean", "std"),
    )
    .reset_index()
)
summary["model_label"] = [clean_model_label(r["config"], r["model"]) for _, r in summary.iterrows()]
summary.to_csv(os.path.join(OUT_DIR, "sup_seeds_summary.csv"), index=False)


print(f"All tables generated in {OUT_DIR}:")
print("  - sup_table_val_selection.csv")
print("  - sup_table_test_main.csv")
print("  - sup_seeds_val_comparison.csv")
print("  - sup_seeds_summary.csv")
