# -*- coding: utf-8 -*-
"""Grouped CV by source study after mapping maghsudlu rows to original data.xlsx IDs."""
import json
import os
import sys
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut, cross_val_score

os.chdir(r"c:\Files\Projects\pnp")
sys.path.insert(0, r"c:\Files\Projects\pnp")
from match_study_ids import match_all, OUT as MAP_PATH
from revision2_analyses import (
    build_predictor, grouped_r2, make_et, make_cat, HAS_CAT, OUTDIR,
)

import importlib
import revision2_analyses as r2a


def within_study_noise(y, groups):
    df = pd.DataFrame({"y": np.asarray(y), "g": np.asarray(groups)})
    df = df.dropna()
    parts, ss_w, df_w = [], 0.0, 0
    for g, sub in df.groupby("g"):
        if len(sub) < 2:
            continue
        s = float(sub["y"].std(ddof=1))
        parts.append(s)
        ss_w += float(((sub["y"] - sub["y"].mean()) ** 2).sum())
        df_w += len(sub) - 1
    pooled = float(np.sqrt(ss_w / df_w)) if df_w else float("nan")
    total = float(df["y"].std(ddof=1))
    # Pessimistic R2 ceiling if all within-study variance were noise
    ceiling = float(1.0 - (pooled ** 2) / (total ** 2)) if total and total == total else float("nan")
    return {
        "n_rows": int(len(df)),
        "n_studies": int(df["g"].nunique()),
        "n_studies_with_ge2": int(sum(1 for _, s in df.groupby("g") if len(s) >= 2)),
        "median_rows_per_study": float(df.groupby("g").size().median()),
        "max_rows_per_study": int(df.groupby("g").size().max()),
        "pooled_within_study_SD": pooled,
        "overall_SD": total,
        "pessimistic_R2_ceiling": ceiling,
        "median_within_study_SD": float(np.median(parts)) if parts else float("nan"),
    }


def logo_r2(pipeline, X, y, groups):
    logo = LeaveOneGroupOut()
    n = pd.Series(groups).nunique()
    print(f"  LeaveOneGroupOut n_studies={n} n_splits={logo.get_n_splits(X, y, groups)} ...")
    scores = cross_val_score(pipeline, X, y, groups=groups, cv=logo, scoring="r2")
    # LOGO R2 per left-out study can be undefined for n=1; sklearn still returns a value
    return float(np.nanmean(scores)), float(np.nanstd(scores)), int(n), float(np.nanmedian(scores))


def main():
    if not os.path.exists(MAP_PATH):
        match_all()
    mapping = pd.read_csv(MAP_PATH)
    mapping["study_id"] = mapping["study_id"].astype(int)
    study_by_idx = mapping.set_index("mag_index")["study_id"]
    title_by_idx = mapping.set_index("mag_index")["article_title"]

    print("=== Build label-encoded predictor ===")
    p = build_predictor(onehot_high_card=False)

    study_full = study_by_idx.reindex(p.df.index)
    assert study_full.notna().all(), study_full.isna().sum()
    p.study_encap = study_full.loc[p.X_encap_train.index]
    p.study_load = study_full.loc[p.X_loading_train.index]
    p.study_encap_test = study_full.loc[p.X_encap_test.index]
    p.study_load_test = study_full.loc[p.X_loading_test.index]

    noise_ee = within_study_noise(
        pd.concat([p.y_encap_train, p.y_encap_test]),
        pd.concat([study_full.loc[p.X_encap_train.index], study_full.loc[p.X_encap_test.index]]),
    )
    noise_lc = within_study_noise(
        pd.concat([p.y_loading_train, p.y_loading_test]),
        pd.concat([study_full.loc[p.X_loading_train.index], study_full.loc[p.X_loading_test.index]]),
    )
    print("EE within-study", noise_ee)
    print("LC within-study", noise_lc)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    tasks = [
        ("Encapsulation Efficiency", p.X_encap_train, p.y_encap_train, p.study_encap,
         p.drug_groups_encap_train, p.poly_encap, p.meth_encap, "Extra Trees", make_et),
        ("Loading Capacity", p.X_loading_train, p.y_loading_train, p.study_load,
         p.drug_groups_loading_train, p.poly_load, p.meth_load, "CatBoost", make_cat if HAS_CAT else make_et),
        ("Loading Capacity", p.X_loading_train, p.y_loading_train, p.study_load,
         p.drug_groups_loading_train, p.poly_load, p.meth_load, "Extra Trees", make_et),
    ]
    for target, X, y, g_study, g_drug, g_poly, g_meth, name, factory in tasks:
        model = factory(target)
        pipe = p.make_model_pipeline(model)
        scores = cross_val_score(pipe, X, y, cv=cv, scoring="r2")
        r_study, s_study, n_study, _ = grouped_r2(clone(pipe), X, y, g_study)
        r_drug, s_drug, n_drug, _ = grouped_r2(clone(pipe), X, y, g_drug)
        r_poly, s_poly, n_poly, _ = grouped_r2(clone(pipe), X, y, g_poly)
        r_meth, s_meth, n_meth, _ = grouped_r2(clone(pipe), X, y, g_meth)
        row = {
            "Target": target, "Model": name, "n_train": int(len(X)),
            "n_study_groups_train": int(pd.Series(g_study).nunique()),
            "Random5_R2_mean": float(scores.mean()), "Random5_R2_std": float(scores.std()),
            "Group_Study_R2": r_study, "Group_Study_std": s_study,
            "Group_Drug_R2": r_drug, "Group_Polymer_R2": r_poly, "Group_Method_R2": r_meth,
            "optimism_random_minus_study": float(scores.mean() - r_study),
        }
        print(f"{target} {name}: random={scores.mean():.3f} study={r_study:.3f} "
              f"drug={r_drug:.3f} poly={r_poly:.3f} meth={r_meth:.3f} "
              f"optimism={row['optimism_random_minus_study']:.3f}")
        rows.append(row)

        # LOGO is expensive and unstable for 1-row papers; skip unless SKIP_LOGO=0
        if name == "Extra Trees" and os.environ.get("SKIP_LOGO", "1") != "1":
            logo_mean, logo_std, logo_n, logo_med = logo_r2(clone(pipe), X, y, g_study)
            row["LOGO_Study_R2_mean"] = logo_mean
            row["LOGO_Study_R2_std"] = logo_std
            row["LOGO_Study_R2_median"] = logo_med
            row["LOGO_n_studies"] = logo_n
            print(f"  LOGO mean R2={logo_mean:.3f} median={logo_med:.3f} std={logo_std:.3f}")

    # Held-out: seen vs unseen source study
    from sklearn.metrics import mean_squared_error, mean_absolute_error
    et = make_et("Encapsulation Efficiency")
    pipe_ee = p.make_model_pipeline(et)
    pipe_ee.fit(p.X_encap_train, p.y_encap_train)
    pred_ee = pipe_ee.predict(p.X_encap_test)
    unseen_ee = ~p.study_encap_test.isin(set(p.study_encap.astype(int)))
    held = {
        "ee_test_n": int(len(p.y_encap_test)),
        "ee_unseen_study_rows": int(unseen_ee.sum()),
        "ee_R2_all": float(r2_score(p.y_encap_test, pred_ee)),
        "ee_R2_seen_study": float(r2_score(p.y_encap_test[~unseen_ee], pred_ee[~unseen_ee])) if (~unseen_ee).sum() > 2 else None,
        "ee_R2_unseen_study": float(r2_score(p.y_encap_test[unseen_ee], pred_ee[unseen_ee])) if unseen_ee.sum() > 2 else None,
    }
    cat = make_et("Loading Capacity")
    pipe_lc = p.make_model_pipeline(cat)
    pipe_lc.fit(p.X_loading_train, p.y_loading_train)
    pred_lc = pipe_lc.predict(p.X_loading_test)
    unseen_lc = ~p.study_load_test.isin(set(p.study_load.astype(int)))
    held.update({
        "lc_test_n": int(len(p.y_loading_test)),
        "lc_unseen_study_rows": int(unseen_lc.sum()),
        "lc_R2_all": float(r2_score(p.y_loading_test, pred_lc)),
        "lc_R2_seen_study": float(r2_score(p.y_loading_test[~unseen_lc], pred_lc[~unseen_lc])) if (~unseen_lc).sum() > 2 else None,
        "lc_R2_unseen_study": float(r2_score(p.y_loading_test[unseen_lc], pred_lc[unseen_lc])) if unseen_lc.sum() > 2 else None,
    })
    print("held-out by study", held)

    out = {
        "n_mapped_rows": int(len(mapping)),
        "n_unique_studies": int(mapping["study_id"].nunique()),
        "mapping_sources": mapping["source"].value_counts().to_dict(),
        "within_study_EE": noise_ee,
        "within_study_LC": noise_lc,
        "grouped": rows,
        "heldout_by_study": held,
    }
    json.dump(out, open(os.path.join(OUTDIR, "revision2_study_grouped.json"), "w"), indent=2)
    pd.DataFrame(rows).to_csv(os.path.join(OUTDIR, "revision2_study_grouped.csv"), index=False)

    # Update grouped-CV bar chart with source-study bars
    fig, ax = plt.subplots(figsize=(9.6, 4.9))
    labels, series = [], {
        "Random 5-fold": [], "Source study": [], "Drug identity": [],
        "Polymer family": [], "Loading method": [],
    }
    for row in rows:
        if row["Model"] not in ("Extra Trees", "CatBoost"):
            continue
        if row["Target"] == "Loading Capacity" and row["Model"] != "Extra Trees":
            continue
        labels.append(
            row["Target"].replace("Encapsulation Efficiency", "EE").replace("Loading Capacity", "LC")
            + "\n" + row["Model"]
        )
        series["Random 5-fold"].append(row["Random5_R2_mean"])
        series["Source study"].append(row["Group_Study_R2"])
        series["Drug identity"].append(row["Group_Drug_R2"])
        series["Polymer family"].append(row["Group_Polymer_R2"])
        series["Loading method"].append(row["Group_Method_R2"])
    x = np.arange(len(labels))
    w = 0.15
    colors = ["#2563eb", "#7c3aed", "#dc2626", "#059669", "#d97706"]
    for i, (k, vals) in enumerate(series.items()):
        ax.bar(x + (i - 2) * w, vals, width=w, label=k, color=colors[i], edgecolor="#333", lw=0.4)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("R\u00b2")
    ax.set_title("Random vs grouped cross-validation (including source study)")
    ax.legend(fontsize=7.5, ncol=3)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    bar_path = os.path.join(OUTDIR, "fig5_grouped_cv.png")
    plt.savefig(bar_path, dpi=200, bbox_inches="tight")
    plt.close()

    # Combined Figure 5
    fig = plt.figure(figsize=(8.4, 9.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.22)
    ax0 = fig.add_subplot(gs[0])
    img = mpimg.imread(bar_path)
    ax0.imshow(img)
    ax0.axis("off")
    ax0.set_title("(a)", loc="left", fontsize=11, fontweight="bold")
    ax1 = fig.add_subplot(gs[1])
    resid = mpimg.imread(os.path.join(OUTDIR, "fig5_residuals_lc.png"))
    ax1.imshow(resid)
    ax1.axis("off")
    ax1.set_title("(b)", loc="left", fontsize=11, fontweight="bold")
    fig5 = os.path.join(OUTDIR, "Figure5_grouped_residuals.png")
    plt.savefig(fig5, dpi=220, bbox_inches="tight")
    plt.close()
    import shutil
    shutil.copy(fig5, os.path.join(OUTDIR, "revision2", "Figure5_grouped_residuals.png"))
    print("saved", fig5)
    print("DONE")
    print(json.dumps(out, indent=2)[:3000])


if __name__ == "__main__":
    main()
