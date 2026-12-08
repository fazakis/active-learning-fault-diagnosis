"""Presentation-only assets from the frozen, audited study CSVs.

Writes only beside this script. No fitting, experiment selection, or new tests.
Run verify_structural_assets.py independently after this script.
"""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

SOURCE = (Path(__file__).resolve().parents[1]/'results')
OUT = Path(__file__).resolve().parents[1]/'generated'
protocol = json.loads((SOURCE / "protocol.json").read_text())
datasets = list(json.loads((SOURCE / "datasets.json").read_text()))
methods = protocol["methods"]
assert len(datasets) == 15 and len(methods) == 23 and methods[0] == "random"

names = dict(zip(methods, [
    "Random", "Entropy", "Margin", "QBC/JS", "Cost-D", "CoreSet", "CoreMSE",
    "CoreLog", "TypiClust", "ProbCover", "MaxHerding", "DAL", "Density-weighted",
    "CAL", "FALCUN", "McPAL", "BADGE", "BatchBALD", "ALCE", "UHerding",
    "Margin–CoreSet", "Gain–Herding", "Gain–CoreSet",
]))
dataset_names = {
    "HYDRAULIC": "Hydraulic", "PADERBORN": "Paderborn", "BRITO": "Brito",
    "PMSM_STATOR": "Stator", "DIESEL60dB": "Diesel",
}
def dn(name):
    return dataset_names.get(name, name)

def supported(dataset, family, method):
    return not ((method == "badge" and family != "LR") or
                (method == "alce" and dataset != "APS"))

tr = pd.read_csv(SOURCE / "trajectories.csv")
tr = tr[(tr.module == "main") & (tr.scenario == "clean") & tr.method.isin(methods)].copy()
cp = pd.read_csv(SOURCE / "checkpoints.csv.gz")
cp = cp[(cp.module == "main") & (cp.scenario == "clean") & cp.method.isin(methods)].copy()
assert not tr.duplicated(["dataset", "family", "method", "fold", "seed"]).any()
assert not cp.duplicated(["id", "step"]).any()
final = cp.sort_values("step").groupby("id", as_index=False).tail(1)
fields = ["id", "macro_f1", "budget", "annotations", "pool_n"]
tr = tr.merge(final[fields], on="id", validate="one_to_one", suffixes=("", "_checkpoint"))
assert len(tr) == 14455 and len(cp) == 157930
assert np.allclose(tr.final_macro_f1, tr.macro_f1, atol=1e-12, rtol=0)
assert (tr.pool_n == tr.pool_n_checkpoint).all()
assert np.allclose(tr.budget, tr.annotations / tr.pool_n, atol=1e-12, rtol=0)
assert (tr.annotations == np.ceil(.2 * tr.pool_n).astype(int)).all()

records = []
paired_records = []
keys = ["fold", "seed", "data_key"]
for family in ["RF", "LR"]:
    for dataset in datasets:
        random = tr[(tr.dataset == dataset) & (tr.family == family) & (tr.method == "random")]
        assert len(random) > 0
        budget_min = float(random.budget.min() * 100)
        budget_max = float(random.budget.max() * 100)
        for method in methods:
            sample = tr[(tr.dataset == dataset) & (tr.family == family) & (tr.method == method)]
            valid = supported(dataset, family, method)
            assert bool(len(sample)) == valid, (dataset, family, method)
            row = dict(dataset=dataset, family=family, method=method, supported=valid,
                       n=0, final_label_pct_min=budget_min, final_label_pct_max=budget_max,
                       random_final_f1=float(random.final_macro_f1.mean()),
                       final_f1=np.nan, delta_final_f1=np.nan, delta_aulc=np.nan)
            if valid:
                pairs = sample.merge(random, on=keys, how="outer", suffixes=("_m", "_r"),
                                     indicator=True, validate="one_to_one")
                assert (pairs._merge == "both").all()
                assert len(pairs) == len(random)
                assert (pairs.pool_n_m == pairs.pool_n_r).all()
                assert (pairs.validation_n_m == pairs.validation_n_r).all()
                assert (pairs.annotations_m == pairs.annotations_r).all()
                assert np.allclose(pairs.budget_m, pairs.budget_r, atol=1e-12, rtol=0)
                row.update(n=len(pairs), final_f1=float(pairs.final_macro_f1_m.mean()),
                           delta_final_f1=float((pairs.final_macro_f1_m - pairs.final_macro_f1_r).mean()),
                           delta_aulc=float((pairs.aulc_m - pairs.aulc_r).mean()))
                for p in pairs.itertuples():
                    paired_records.append(dict(dataset=dataset, family=family, method=method,
                        fold=p.fold, seed=p.seed, data_key=p.data_key,
                        trajectory_id=p.id_m, random_id=p.id_r,
                        endpoint_annotations=p.annotations_m, pool_n=p.pool_n_m,
                        final_label_pct=100 * p.budget_m,
                        final_f1=p.final_macro_f1_m, random_final_f1=p.final_macro_f1_r,
                        delta_final_f1=p.final_macro_f1_m-p.final_macro_f1_r,
                        aulc=p.aulc_m, random_aulc=p.aulc_r, delta_aulc=p.aulc_m-p.aulc_r))
            records.append(row)

effect = pd.DataFrame(records)
effect.to_csv(OUT / "all_method_effects.csv", index=False, float_format="%.17g")
pd.DataFrame(paired_records).to_csv(OUT / "paired_run_effects.csv", index=False, float_format="%.17g")
assert len(effect) == 690 and effect.supported.sum() == 647
assert len(paired_records) == 14455

# One common zero-centered scale: neither row normalization nor per-family scales.
limit = float(np.ceil(np.nanmax(np.abs(effect.delta_aulc)) * 100) / 100)
norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
cmap = plt.get_cmap("RdBu").copy()
cmap.set_bad("#dddddd")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7,
                     "pdf.fonttype": 42, "ps.fonttype": 42})

def plot_heatmap(ax, family):
    vals = effect[effect.family == family].pivot(index="dataset", columns="method", values="delta_aulc")
    vals = vals.reindex(index=datasets, columns=methods)
    im = ax.imshow(np.ma.masked_invalid(vals.to_numpy()), cmap=cmap, norm=norm,
                   aspect="auto", interpolation="nearest")
    ax.set_xticks(range(23), [names[m] for m in methods], rotation=65, ha="right", fontsize=8)
    ax.set_yticks(range(15), [dn(d) for d in datasets], fontsize=8)
    ax.set_xticks(np.arange(-.5, 23, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 15, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=.3)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(which="major", length=0, pad=2)
    for edge in ax.spines.values():
        edge.set_visible(False)
    for i, d in enumerate(datasets):
        for j, m in enumerate(methods):
            if not supported(d, family, m):
                ax.text(j, i, "–", ha="center", va="center", color="#777777", fontsize=8)
    ax.set_title(family, loc="left", fontweight="bold", fontsize=9, pad=5)
    return im

fig, axes = plt.subplots(2, 1, figsize=(6.85, 8.7))
fig.subplots_adjust(left=.115, right=.995, top=.975, bottom=.19, hspace=.74)
for ax, family in zip(axes, ["RF", "LR"]):
    im = plot_heatmap(ax, family)
cax = fig.add_axes([.25, .059, .47, .012])
bar = fig.colorbar(im, cax=cax, orientation="horizontal")
bar.set_label("Mean paired AULC difference from Random", fontsize=8, labelpad=3)
bar.ax.tick_params(labelsize=8)
fig.savefig(OUT / "all_method_aulc_heatmaps.pdf")
fig.savefig(OUT / "all_method_aulc_heatmaps.png", dpi=160)
plt.close(fig)

(OUT / "heatmaps.tex").write_text(r"""\begin{figure*}[p]
\centering
\includegraphics[width=\textwidth]{icae_assets/structural/all_method_aulc_heatmaps.pdf}
\caption{AULC differences from Random for all 23 methods. Each cell is the mean method-minus-Random difference over matched split--seed runs. Blue means higher AULC and red means lower AULC; both panels use the same scale centred at zero. Random is zero by definition. Grey cells are unsupported: BADGE is LR-only and ALCE is APS-only. The colours show descriptive effect sizes, not statistical significance.}
\label{fig:allmethods}
\end{figure*}
""")

headers = {
    "cost_disagreement": r"\shortstack{Cost-\\D}",
    "bemps_mse": r"CoreMSE$^{a}$", "bemps_log": r"CoreLog$^{a}$",
    "maxherding": r"\shortstack{Max-\\Herding}",
    "dwus": r"\shortstack{Density-\\weighted}",
    "batchbald": r"BatchBALD$^{b}$", "uherding": r"UHerding$^{c}$",
    "margin_coreset": r"\shortstack{Margin--\\CoreSet}",
    "gain_herding": r"\shortstack{Gain--\\Herding}",
    "gain_coreset": r"\shortstack{Gain--\\CoreSet}",
}
panels = [methods[1:9], methods[9:16], methods[16:23]]
assert [m for panel in panels for m in panel] == methods[1:]

def pct_label(lo, hi):
    if abs(lo-hi) < 1e-10:
        return f"{lo:.3f}"
    # Round outward so the printed range still contains every observed budget.
    lower = np.floor((lo+1e-12)*1000)/1000
    upper = np.ceil((hi-1e-12)*1000)/1000
    return f"{lower:.3f}--{upper:.3f}"

tex_cells = []
for family in ["RF", "LR"]:
    table = [r"\begin{table*}[!htbp]",
        r"\caption{" + family + r": Macro-F1 at the final observed annotation budget. Random is shown as an absolute score; every other method is shown as its paired difference from Random.}",
        r"\label{tab:endpoint-" + family + r"}", r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{1.03}"]
    for i, panel in enumerate(panels):
        if i:
            table += [r"\par\vspace{5pt}"]
        table += [r"\textbf{Panel " + "ABC"[i] + r"}\par\vspace{2pt}",
            r"\begin{tabular}{lrr" + "r"*len(panel) + "}", r"\toprule",
            "Dataset & " + r"\shortstack{Final labels\\(\% of pool)}" + " & " +
            r"\shortstack{Random\\Macro-F1}" + " & " + " & ".join(headers.get(m, names[m]) for m in panel) + r" \\",
            r"\midrule"]
        for dataset in datasets:
            e = effect[(effect.family == family) & (effect.dataset == dataset)].set_index("method")
            rand = e.loc["random"]
            row = [dn(dataset), pct_label(rand.final_label_pct_min, rand.final_label_pct_max),
                   f"{rand.random_final_f1:.3f}"]
            for method in panel:
                value = f"{e.loc[method].delta_final_f1:+.3f}" if e.loc[method].supported else "--"
                # Avoid a signed negative zero caused solely by rounding.
                if value == "-0.000":
                    value = "0.000"
                row.append(value)
                tex_cells.append(dict(family=family, dataset=dataset, method=method, panel="ABC"[i], displayed=value))
            table.append(" & ".join(row) + r" \\")
        table += [r"\bottomrule", r"\end{tabular}"]
    table += [r"\par\vspace{4pt}\begin{minipage}{\textwidth}\footnotesize",
        r"All 23 named methods appear across the three panels; Random is repeated for reference. "
        r"Each difference is the mean of method-minus-Random Macro-F1 over the same split--seed runs. "
        r"A positive value favours the method. There are five acquisition seeds per prepared split: "
        r"25 runs per cell except KAIST and Stator (15), MIMII (20), and SEU (10). "
        r"Label ranges reflect split-specific retained-pool sizes and are rounded outward to three decimals; "
        r"exact percentages and annotation counts accompany the study data. No interpolation is used. "
        r"A dash marks an unsupported cell. BADGE is LR-only; ALCE is APS-only. "
        r"Superscripts refer to the adaptations in Table~\ref{tab:methods}. "
        r"These endpoint differences are descriptive, not AULC differences or endpoint significance tests.",
        r"\end{minipage}", r"\end{table*}", ""]
    (OUT / f"endpoint_{family}.tex").write_text("\n".join(table))
pd.DataFrame(tex_cells).to_csv(OUT / "endpoint_display_cells.csv", index=False)
(OUT / "endpoint_tables.tex").write_text(
    r"\input{icae_assets/structural/endpoint_RF.tex}" + "\n" +
    r"\input{icae_assets/structural/endpoint_LR.tex}" + "\n")

