# -*- coding: utf-8 -*-
"""Update rev 3 Word files after SHAP was refit without missingness indicators."""
import zipfile
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_COLOR_INDEX

YELLOW = WD_COLOR_INDEX.YELLOW
ROOT = Path(r"c:\Files\Projects\pnp")
REV = ROOT / "rev 3"

ee = pd.read_csv(ROOT / "shap_top10_encapsulation.csv")
lc = pd.read_csv(ROOT / "shap_top10_loading.csv")


def setp(p, text, highlight=True):
    el = p._p
    for child in list(el):
        if child.tag.endswith("}r"):
            el.remove(child)
    run = p.add_run(text)
    if highlight:
        run.font.highlight_color = YELLOW
    return run


def set_cell(cell, text):
    for i, p in enumerate(cell.paragraphs):
        if i == 0:
            setp(p, str(text), highlight=True)
        else:
            setp(p, "", highlight=False)


def mark(run, text):
    run.text = text
    run.font.highlight_color = YELLOW


ms = Document(REV / "Revised manuscript.docx")
ps = ms.paragraphs

# Abstract is split across runs; replace the whole paragraph (no fields).
setp(
    ps[29],
    "Results: Tree-based ensembles outperformed linear models. Extra Trees was the best model for both targets "
    "(EE: cross-validated R² = 0.507, held-out R² = 0.510; LC: cross-validated R² = 0.519, held-out R² = 0.766). "
    "CatBoost was second for EE (CV R² = 0.493) and for LC (CV R² = 0.499). SHAP analysis, computed after "
    "removing missingness indicators, highlighted Drug_type, pH, particle size, and drug-loading method for EE, "
    "and drug-to-polymer ratio, drug concentration, adsorption loading, nanosphere type, and polymer concentration "
    "for LC. Grouped cross-validation by source study (195 articles), drug identity, polymer family, and "
    "drug-loading method showed limited generalizability beyond the current literature-derived feature space.",
)

setp(
    ps[36],
    "SHAP analysis, with missingness indicators excluded, identified drug identity, pH of the medium, and particle "
    "size as the strongest EE predictors, followed by physical encapsulation and diffusion loading. For LC, the "
    "leading predictors were the drug-to-polymer ratio, drug concentration, adsorption loading, nanosphere particle "
    "type, and polymer concentration.",
)

setp(
    ps[73],
    "To improve model interpretability, SHapley Additive exPlanations (SHAP) analysis was performed for the "
    "best-performing models. TreeExplainer was employed for tree-based algorithms, whereas KernelExplainer was "
    "used when appropriate for non-tree ensemble models. For the rankings in Table 7 and Figure 4, Extra Trees was "
    "refit on the training split after the six missingness-indicator columns were removed, using the same "
    "hyperparameters as the reported model. Those indicators remain in the models that produce the cross-validated "
    "and held-out scores. The SHAP rankings therefore describe measured and formulation features.",
)

setp(
    ps[74],
    "Both SHAP summary plots and feature-importance bar plots were generated to quantify the contribution of "
    "individual variables to model predictions. Missingness indicators were omitted from this refit. These analyses "
    "identified the formulation, physicochemical, and process-related variables that most strongly influenced EE "
    "and LC predictions.",
)

setp(
    ps[110],
    "For EE, SHAP analysis of the Extra Trees model, refit without missingness indicators, ranked Drug_type first "
    "(mean |SHAP| = 2.013), followed by pH of the medium (1.792), size (1.429), physical encapsulation (1.297), "
    "diffusion loading (1.213), polyNVPAI (1.169), and nanoprecipitation (1.137) (Table 7). Drug_type is the "
    "label-encoded drug identity (63 levels after rare-category bucketing). Solvent_type is the label-encoded "
    "solvent system (43 levels) and ranks ninth (1.020). Drug_MW and polymer concentration are not among the ten "
    "strongest EE predictors. The color scale on Drug_type and Solvent_type is not a polarity or potency axis.",
)

setp(
    ps[111],
    "Measured size ranks third for EE (mean |SHAP| = 1.429) and sixth for LC (0.605) once missingness indicators "
    "are left out of the SHAP refit. The ablation that removes Size, PDI, and zeta potential together still costs "
    "Extra Trees 0.052 R² for EE (Table 6), so these measured characterization variables contribute, while "
    "formulation and process variables carry most of the signal. Drug_type remains the strongest EE feature, in "
    "line with the negative grouped-by-drug R², and shows that part of the EE fit is specific to drugs already "
    "seen in the corpus.",
)

mark(
    ps[112].runs[1],
    "Extra Trees model ranked the drug-to-polymer ratio first (mean |SHAP| = 1.914), followed by drug "
    "concentration (1.388), adsorption loading (1.036), nanosphere particle type (0.665), and polymer "
    "concentration (0.605) (Table 7). Higher drug-to-polymer ratios were associated with higher predicted LC, as "
    "expected from mass balance when the polymer can still accommodate the payload ",
)

mark(
    ps[113].runs[0],
    "Directional SHAP contributions were compared with physicochemical expectations (Figure 4). Higher "
    "drug-to-polymer ratios increased predicted LC. Polymer concentration is not among the ten strongest EE "
    "predictors (Table 7); it ranks fifth for LC (mean |SHAP| = 0.605). A higher polymer concentration is still "
    "expected to raise organic-phase viscosity and slow drug diffusion ",
)

mark(ps[132].runs[8], ps[132].runs[8].text.replace("0.642", "0.605").replace("trianed", "trained"))

setp(
    ps[127],
    "Removing size, PDI, and zeta potential reduced cross-validated R² by 0.054 for Extra Trees (EE) and by 0.025 "
    "for Extra Trees (LC). Formulation and process variables therefore carry most of the signal for both targets. "
    "With missingness indicators left out of the SHAP refit, measured size ranks third for EE and sixth for LC, "
    "and zeta potential ranks tenth for LC.",
)

old139 = ps[139].text
new139 = old139.replace(
    "For EE, SHAP ranked missingness of zeta potential and pH, Drug_type, pH, PDI missingness, and size among the "
    "leading features. For LC, the leading predictors were the drug-to-polymer ratio, drug concentration, "
    "adsorption loading, size missingness, and polymer concentration.",
    "For EE, SHAP ranked Drug_type, pH, size, physical encapsulation, and diffusion loading among the leading "
    "features. For LC, the leading predictors were the drug-to-polymer ratio, drug concentration, adsorption "
    "loading, nanosphere type, and polymer concentration.",
)
if new139 == old139:
    raise SystemExit("Conclusion SHAP sentence was not found")
setp(ps[139], new139)

shap_tbl = ms.tables[9]
if "SHAP" not in shap_tbl.rows[0].cells[1].text:
    raise SystemExit(f"Unexpected SHAP table header: {shap_tbl.rows[0].cells[1].text}")
for i in range(10):
    set_cell(shap_tbl.rows[i + 1].cells[0], str(i + 1))
    set_cell(
        shap_tbl.rows[i + 1].cells[1],
        f"{ee.iloc[i]['Feature']} ({ee.iloc[i]['Mean_abs_SHAP']:.3f})",
    )
    set_cell(
        shap_tbl.rows[i + 1].cells[2],
        f"{lc.iloc[i]['Feature']} ({lc.iloc[i]['Mean_abs_SHAP']:.3f})",
    )

ms_path = REV / "Revised manuscript.docx"
ms.save(str(ms_path))

resp = Document(REV / "Response to reviewers.docx")
setp(
    resp.paragraphs[23],
    "Response. The Abstract, Highlights, and Conclusion now name the features that lead the SHAP rankings for "
    "Extra Trees on both targets after missingness indicators were excluded from the SHAP refit (Table 7; Figure 4). "
    "For EE: Drug_type, pH, size, physical encapsulation, diffusion loading, polyNVPAI, and nanoprecipitation. "
    "For LC: drug-to-polymer ratio, drug concentration, adsorption loading, nanosphere type, and polymer "
    "concentration. The indicators remain in the models that produce the reported scores.",
)
resp.save(str(REV / "Response to reviewers.docx"))

figures = {
    "image12.png": ROOT / "shap_summary_Extra_Trees_Encapsulation_Efficiency.png",
    "image13.png": ROOT / "shap_bar_Extra_Trees_Encapsulation_Efficiency.png",
    "image14.png": ROOT / "shap_summary_loading_Extra_Trees.png",
    "image15.png": ROOT / "shap_bar_loading_Extra_Trees.png",
}
tmp = ms_path.with_suffix(".zipnew.docx")
with zipfile.ZipFile(ms_path, "r") as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
    replaced = []
    for item in zin.infolist():
        data = zin.read(item.filename)
        name = Path(item.filename).name
        if item.filename.startswith("word/media/") and name in figures:
            data = figures[name].read_bytes()
            replaced.append(name)
        zout.writestr(item, data)
tmp.replace(ms_path)
print("replaced figures", replaced)
print("EE", ee["Feature"].tolist())
print("LC", lc["Feature"].tolist())
