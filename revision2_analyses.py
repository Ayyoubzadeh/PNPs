#!/usr/bin/env python3
"""Revision-2 analyses: encoding comparison, extra grouped CV, residuals, multi-task."""
import json
import os
import sys
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict, cross_val_score
from sklearn.multioutput import MultiOutputRegressor

os.chdir(r"c:\Files\Projects\pnp")
sys.path.insert(0, r"c:\Files\Projects\pnp")
import importlib.util
spec = importlib.util.spec_from_file_location("final", r"c:\Files\Projects\pnp\final.py")
final = importlib.util.module_from_spec(spec)
spec.loader.exec_module(final)

try:
    from catboost import CatBoostRegressor
    HAS_CAT = True
except ImportError:
    HAS_CAT = False

OUTDIR = r"c:\Files\Projects\pnp"
HP = json.load(open(os.path.join(OUTDIR, "best_hyperparameters.json")))


def polymer_family(s):
    if pd.isna(s):
        return "Unknown"
    first = str(s).split(",")[0].split(":")[0].strip().lower()
    if "plga" in first or "pla" in first or "polylactide" in first:
        return "polyester (PLGA/PLA)"
    if "chitosan" in first:
        return "chitosan family"
    if "pcl" in first or "caprolactone" in first:
        return "PCL family"
    if "peg" in first or "pluronic" in first or "poloxamer" in first or "peo" in first:
        return "PEO/PEG family"
    if "starch" in first or "dextran" in first or "zein" in first or "silk" in first or "fucoidan" in first or "curdlan" in first:
        return "natural polymer"
    return "other synthetic"


def loading_family(s):
    if pd.isna(s):
        return "Unknown"
    t = " ".join(str(s).lower().split())
    if "nanoprecipitation" in t:
        return "nanoprecipitation"
    if "double emulsion" in t:
        return "double emulsion"
    if "single emulsion" in t or "solvent evaporation" in t:
        return "emulsion/solvent evaporation"
    if "physical encapsulation" in t:
        return "physical encapsulation"
    if "electrostatic" in t:
        return "electrostatic"
    if "adsorption" in t or "surface" in t or "coating" in t:
        return "surface association"
    return "other method"


def make_et(target):
    params = {k: v for k, v in HP[target].get("Extra Trees", {}).items()}
    params.setdefault("n_estimators", 100)
    params.setdefault("random_state", 42)
    return ExtraTreesRegressor(**params)


def make_cat(target):
    params = {k: v for k, v in HP[target].get("CatBoost", {}).items()}
    params.setdefault("iterations", 100)
    params.setdefault("random_state", 42)
    params.setdefault("verbose", False)
    return CatBoostRegressor(**params)


def r2_rmse(y, pred):
    return r2_score(y, pred), float(np.sqrt(mean_squared_error(y, pred))), float(mean_absolute_error(y, pred))


def grouped_r2(pipeline, X, y, groups, n_splits=5):
    n_groups = pd.Series(groups).nunique()
    splits = min(n_splits, max(2, n_groups))
    gkf = GroupKFold(n_splits=splits)
    try:
        scores = cross_val_score(pipeline, X, y, groups=groups, cv=gkf, scoring="r2")
        return float(np.nanmean(scores)), float(np.nanstd(scores)), n_groups, splits
    except Exception as e:
        print(" grouped CV failed:", e)
        return float("nan"), float("nan"), n_groups, splits


def build_predictor(onehot_high_card=False):
    p = final.NanoparticleMLPredictor("maghsudlu.xlsx")
    p.load_and_explore_data()
    df = p.preprocess_polymers_column()
    df = p.clean_data_quality_issues(df)
    df = p.add_missingness_indicators(df)
    df = p.log_transform_skewed_features(df)
    df = p.handle_missing_values(df)
    p.polymer_family_full = p.df["Polymers"].map(polymer_family)
    p.loading_family_full = p.df["Drug loading method"].map(loading_family)
    if onehot_high_card:
        # Temporarily restore one-hot for Drug and Solvents (reviewer alternative)
        orig = p.encode_categorical_variables

        def encode_onehot(self, dff):
            print("\nEncoding categorical variables (ONE-HOT Drug/Solvents)...")
            df_encoded = dff.copy()
            self.drug_labels_full = df_encoded["Drug"].copy()
            df_encoded = self.consolidate_rare_categories(
                df_encoded, ["Drug", "Conjugated agent", "Solvents"], min_count=3
            )
            from sklearn.preprocessing import OneHotEncoder
            target_cols = ["Encapsulation efficiency", "Loading capacity"]
            ohe_cols = df_encoded.select_dtypes(include=["object"]).columns.tolist()
            ohe_cols = [c for c in ohe_cols if c not in target_cols]
            ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            encoded = ohe.fit_transform(df_encoded[ohe_cols])
            names = []
            for i, col in enumerate(ohe_cols):
                for cat in ohe.categories_[i]:
                    names.append(f"{col}_{cat}")
            names = self.clean_feature_names(names)
            encoded_df = pd.DataFrame(encoded, columns=names, index=df_encoded.index)
            df_encoded = df_encoded.drop(ohe_cols, axis=1)
            df_encoded = pd.concat([df_encoded, encoded_df], axis=1)
            print(f"One-hot encoded. New shape: {df_encoded.shape}")
            return df_encoded

        p.encode_categorical_variables = encode_onehot.__get__(p, final.NanoparticleMLPredictor)
    df = p.encode_categorical_variables(df)
    p.prepare_encapsulation_dataset(df)
    p.prepare_loading_dataset(df)
    p.poly_encap = p.polymer_family_full.loc[p.X_encap_train.index]
    p.poly_load = p.polymer_family_full.loc[p.X_loading_train.index]
    p.meth_encap = p.loading_family_full.loc[p.X_encap_train.index]
    p.meth_load = p.loading_family_full.loc[p.X_loading_train.index]
    return p


def evaluate_models(p, tag):
    rows = []
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    specs = [
        ("Encapsulation Efficiency", p.X_encap_train, p.y_encap_train,
         p.drug_groups_encap_train, p.poly_encap, p.meth_encap, "Extra Trees", make_et),
        ("Loading Capacity", p.X_loading_train, p.y_loading_train,
         p.drug_groups_loading_train, p.poly_load, p.meth_load, "CatBoost", make_cat if HAS_CAT else make_et),
        ("Loading Capacity", p.X_loading_train, p.y_loading_train,
         p.drug_groups_loading_train, p.poly_load, p.meth_load, "Extra Trees", make_et),
    ]
    seen = set()
    for target, X, y, g_drug, g_poly, g_meth, name, factory in specs:
        key = (tag, target, name)
        if key in seen:
            continue
        seen.add(key)
        model = factory(target)
        pipe = p.make_model_pipeline(model)
        scores = cross_val_score(pipe, X, y, cv=cv, scoring="r2")
        r_drug, s_drug, n_drug, k_drug = grouped_r2(clone(pipe), X, y, g_drug)
        r_poly, s_poly, n_poly, k_poly = grouped_r2(clone(pipe), X, y, g_poly)
        r_meth, s_meth, n_meth, k_meth = grouped_r2(clone(pipe), X, y, g_meth)
        row = {
            "encoding": tag, "Target": target, "Model": name,
            "n_features": X.shape[1], "n_train": len(X),
            "Random5_R2_mean": float(scores.mean()), "Random5_R2_std": float(scores.std()),
            "Group_Drug_R2": r_drug, "Group_Drug_std": s_drug, "n_drug_groups": n_drug,
            "Group_Polymer_R2": r_poly, "Group_Polymer_std": s_poly, "n_polymer_groups": n_poly,
            "Group_Method_R2": r_meth, "Group_Method_std": s_meth, "n_method_groups": n_meth,
        }
        rows.append(row)
        print(f"{tag} | {target} | {name} | feats={X.shape[1]} | "
              f"rand R2={scores.mean():.3f} | drug={r_drug:.3f} | poly={r_poly:.3f} | meth={r_meth:.3f}")
    return rows


def descriptor_only(p):
    """Drop Drug_type / one-hot Drug_* and keep physicochemical descriptors."""
    rows = []
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    for target, X, y, groups, factory, name in [
        ("Encapsulation Efficiency", p.X_encap_train, p.y_encap_train,
         p.drug_groups_encap_train, make_et, "Extra Trees"),
        ("Loading Capacity", p.X_loading_train, p.y_loading_train,
         p.drug_groups_loading_train, make_cat if HAS_CAT else make_et, "CatBoost" if HAS_CAT else "Extra Trees"),
    ]:
        drop_cols = [c for c in X.columns
                     if c == "Drug_type" or (c.startswith("Drug_") and "loading_method" not in c.lower()
                                             and c not in ("Drug_MW", "Drug_Log_P", "Drug_concentration",
                                                           "Drug_to_polymer_ratio"))]
        Xd = X.drop(columns=drop_cols, errors="ignore")
        model = factory(target)
        pipe = p.make_model_pipeline(model)
        scores = cross_val_score(pipe, Xd, y, cv=cv, scoring="r2")
        r_drug, s_drug, n_drug, _ = grouped_r2(clone(pipe), Xd, y, groups)
        rows.append({
            "Target": target, "Model": name, "n_features": Xd.shape[1],
            "Random5_R2_mean": float(scores.mean()), "Random5_R2_std": float(scores.std()),
            "Group_Drug_R2": r_drug, "Group_Drug_std": s_drug, "n_drug_groups": n_drug,
            "dropped": ",".join(drop_cols[:12]),
        })
        print(f"descriptor-only | {target} | rand={scores.mean():.3f} | grouped-drug={r_drug:.3f} | feats={Xd.shape[1]}")
    return rows


def heldout_diagnosis(p):
    """Diagnose LC Extra Trees (current best CV model) on the held-out split."""
    from sklearn.model_selection import train_test_split
    model = make_et("Loading Capacity")
    pipe = p.make_model_pipeline(model)
    pipe.fit(p.X_loading_train, p.y_loading_train)
    pred = pipe.predict(p.X_loading_test)
    y = p.y_loading_test
    r2, rmse, mae = r2_rmse(y, pred)
    train_drugs = set(p.drug_groups_loading_train.astype(str))
    test_drugs = p.drug_groups_loading_test.astype(str)
    unseen = ~test_drugs.isin(train_drugs)
    high = y >= 40
    out = {
        "heldout_R2": r2, "heldout_RMSE": rmse, "heldout_MAE": mae,
        "n_test": int(len(y)),
        "n_unseen_drug_rows": int(unseen.sum()),
        "frac_unseen_drug_rows": float(unseen.mean()),
        "R2_seen_drugs": float(r2_score(y[~unseen], pred[~unseen])) if (~unseen).sum() > 2 else float("nan"),
        "R2_unseen_drugs": float(r2_score(y[unseen], pred[unseen])) if unseen.sum() > 2 else float("nan"),
        "n_high_LC_ge40": int(high.sum()),
        "mean_residual_high_LC": float((pred[high] - y[high]).mean()) if high.any() else float("nan"),
        "train_LC_mean": float(p.y_loading_train.mean()),
        "test_LC_mean": float(y.mean()),
        "train_LC_p95": float(p.y_loading_train.quantile(0.95)),
        "test_LC_p95": float(y.quantile(0.95)),
        "train_R2_insample": float(r2_score(p.y_loading_train, pipe.predict(p.X_loading_train))),
    }
    print("LC held-out diagnosis:", json.dumps(out, indent=2))
    return out, y, pred, pipe


def residual_plots(y_true, y_pred, title, fname):
    resid = np.asarray(y_pred) - np.asarray(y_true)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    axes[0].scatter(y_true, y_pred, alpha=0.55, s=28, c="#2563eb", edgecolors="none")
    lo = min(np.min(y_true), np.min(y_pred))
    hi = max(np.max(y_true), np.max(y_pred))
    axes[0].plot([lo, hi], [lo, hi], "r--", lw=1.2, label="Identity")
    axes[0].set_xlabel("Observed")
    axes[0].set_ylabel("Predicted")
    axes[0].set_title(title)
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)
    axes[1].scatter(y_pred, resid, alpha=0.55, s=28, c="#d97706", edgecolors="none")
    axes[1].axhline(0, color="gray", lw=1)
    q = np.quantile(np.abs(resid), 0.90)
    axes[1].axhline(q, color="red", ls=":", lw=1, label="90% |residual|")
    axes[1].axhline(-q, color="red", ls=":", lw=1)
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Residual (predicted − observed)")
    axes[1].set_title("Residual plot")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fname, dpi=200, bbox_inches="tight")
    plt.close()
    print("saved", fname)
    return float(q), float(np.median(np.abs(resid)))


def calibration_plot(y_true, y_pred, fname, n_bins=8):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    qs = np.quantile(y_pred, np.linspace(0, 1, n_bins + 1))
    qs[0] -= 1e-6
    xs, ys, ns = [], [], []
    for i in range(n_bins):
        m = (y_pred >= qs[i]) & (y_pred <= qs[i + 1])
        if m.sum() < 3:
            continue
        xs.append(y_pred[m].mean())
        ys.append(y_true[m].mean())
        ns.append(int(m.sum()))
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    ax.plot([min(xs + ys), max(xs + ys)], [min(xs + ys), max(xs + ys)], "r--", lw=1.2, label="Perfect calibration")
    ax.scatter(xs, ys, s=[40 + 4 * n for n in ns], c="#059669")
    for x, y, n in zip(xs, ys, ns):
        ax.text(x, y, str(n), fontsize=7, ha="left", va="bottom")
    ax.set_xlabel("Mean predicted LC (%)")
    ax.set_ylabel("Mean observed LC (%)")
    ax.set_title("LC calibration (held-out, binned)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fname, dpi=200, bbox_inches="tight")
    plt.close()
    print("saved", fname)


def multitask(p):
    both = p.X_encap_train.index.intersection(p.X_loading_train.index)
    # Use intersection of columns
    cols = [c for c in p.X_encap_train.columns if c in p.X_loading_train.columns]
    X = p.X_encap_train.loc[both, cols]
    Y = pd.DataFrame({
        "EE": p.y_encap_train.loc[both],
        "LC": p.y_loading_train.loc[both],
    })
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    est = ExtraTreesRegressor(n_estimators=300, random_state=42)
    pipe = p.make_model_pipeline(MultiOutputRegressor(est))
    preds = cross_val_predict(pipe, X, Y, cv=cv)
    r_ee = r2_score(Y["EE"], preds[:, 0])
    r_lc = r2_score(Y["LC"], preds[:, 1])
    # single-task on same rows
    pipe_ee = p.make_model_pipeline(ExtraTreesRegressor(n_estimators=300, random_state=42))
    pipe_lc = p.make_model_pipeline(ExtraTreesRegressor(n_estimators=300, random_state=42))
    pred_ee = cross_val_predict(pipe_ee, X, Y["EE"], cv=cv)
    pred_lc = cross_val_predict(pipe_lc, X, Y["LC"], cv=cv)
    out = {
        "n_overlap_train": int(len(both)),
        "n_shared_features": len(cols),
        "multitask_EE_R2": float(r_ee),
        "multitask_LC_R2": float(r_lc),
        "singletask_EE_R2": float(r2_score(Y["EE"], pred_ee)),
        "singletask_LC_R2": float(r2_score(Y["LC"], pred_lc)),
    }
    print("multi-task:", out)
    return out


def grouped_bar_chart(df, fname):
    sub = df[(df["encoding"] == "label") & (df["Model"].isin(["Extra Trees", "CatBoost"]))]
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    labels = []
    series = {"Random 5-fold": [], "Drug identity": [], "Polymer family": [], "Loading method": []}
    for _, row in sub.iterrows():
        labels.append(f"{row['Target'].replace('Encapsulation Efficiency','EE').replace('Loading Capacity','LC')}\n{row['Model']}")
        series["Random 5-fold"].append(row["Random5_R2_mean"])
        series["Drug identity"].append(row["Group_Drug_R2"])
        series["Polymer family"].append(row["Group_Polymer_R2"])
        series["Loading method"].append(row["Group_Method_R2"])
    x = np.arange(len(labels))
    w = 0.18
    colors = ["#2563eb", "#dc2626", "#059669", "#d97706"]
    for i, (k, vals) in enumerate(series.items()):
        ax.bar(x + (i - 1.5) * w, vals, width=w, label=k, color=colors[i], edgecolor="#333", lw=0.4)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("R\u00b2")
    ax.set_title("Random vs grouped cross-validation")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fname, dpi=200, bbox_inches="tight")
    plt.close()
    print("saved", fname)


def main():
    print("=== LABEL encoding (current manuscript scheme) ===")
    p_label = build_predictor(onehot_high_card=False)
    rows = evaluate_models(p_label, "label")

    print("\n=== ONE-HOT Drug/Solvents ===")
    p_oh = build_predictor(onehot_high_card=True)
    rows += evaluate_models(p_oh, "onehot")

    enc_df = pd.DataFrame(rows)
    enc_df.to_csv(os.path.join(OUTDIR, "revision2_encoding_grouped.csv"), index=False)

    print("\n=== Descriptor-only (no drug identity codes) ===")
    desc = pd.DataFrame(descriptor_only(p_label))
    desc.to_csv(os.path.join(OUTDIR, "revision2_descriptor_only.csv"), index=False)

    print("\n=== Held-out LC diagnosis + residual plots ===")
    diag, y_lc, pred_lc, pipe_lc = heldout_diagnosis(p_label)
    json.dump(diag, open(os.path.join(OUTDIR, "revision2_lc_heldout_diag.json"), "w"), indent=2)

    q90_lc, med_lc = residual_plots(
        y_lc, pred_lc, "Extra Trees held-out LC",
        os.path.join(OUTDIR, "fig5_residuals_lc.png"))
    calibration_plot(y_lc, pred_lc, os.path.join(OUTDIR, "fig5_calibration_lc.png"))

    # EE held-out residuals
    et = make_et("Encapsulation Efficiency")
    pipe_ee = p_label.make_model_pipeline(et)
    pipe_ee.fit(p_label.X_encap_train, p_label.y_encap_train)
    pred_ee = pipe_ee.predict(p_label.X_encap_test)
    q90_ee, med_ee = residual_plots(
        p_label.y_encap_test, pred_ee, "Extra Trees held-out EE",
        os.path.join(OUTDIR, "fig5_residuals_ee.png"))

    print("\n=== Multi-task Extra Trees on overlapping train rows ===")
    mt = multitask(p_label)
    json.dump(mt, open(os.path.join(OUTDIR, "revision2_multitask.json"), "w"), indent=2)

    grouped_bar_chart(enc_df, os.path.join(OUTDIR, "fig5_grouped_cv.png"))

    summary = {
        "lc_90pct_abs_residual": q90_lc,
        "lc_median_abs_residual": med_lc,
        "ee_90pct_abs_residual": q90_ee,
        "ee_median_abs_residual": med_ee,
        "screening_note": (
            "A 90% residual band of +/-q on LC can be used as a naive conformal interval; "
            "formulations whose predicted LC is below a design threshold by more than q "
            "can be deprioritized with ~90% empirical coverage on the held-out set."
        ),
    }
    json.dump(summary, open(os.path.join(OUTDIR, "revision2_uncertainty.json"), "w"), indent=2)
    print("DONE")
    print(enc_df.to_string(index=False))
    print(desc.to_string(index=False))
    print(mt)
    print(diag)
    print(summary)


if __name__ == "__main__":
    main()
