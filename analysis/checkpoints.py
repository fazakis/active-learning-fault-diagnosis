#!/usr/bin/env python3
"""Generate complete observed-checkpoint tables from the frozen final bundle.

Only main/clean records for the 23 named protocol methods are included. The
gain_component ablation and full_reference records are deliberately excluded.
Percentages are computed from paid annotations / retained-pool size; no nominal
budget substitution, interpolation, or averaging across corpora is performed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


METHOD_NAMES = {
    "random": "Random",
    "entropy": "Entropy",
    "margin": "Margin",
    "qbc_js": "QBC/JS",
    "cost_disagreement": "Cost-D",
    "coreset": "CoreSet",
    "bemps_mse": "CoreMSE$^{a}$",
    "bemps_log": "CoreLog$^{a}$",
    "typiclust": "TypiClust",
    "probcover": "ProbCover",
    "maxherding": "MaxHerding",
    "discriminative_al": "DAL",
    "dwus": "Density-weighted",
    "contrastive_al": "CAL",
    "falcun": "FALCUN",
    "mcpal": "McPAL",
    "badge": "BADGE",
    "batchbald": "BatchBALD$^{b}$",
    "alce": "ALCE",
    "uherding": "UHerding$^{c}$",
    "margin_coreset": "Margin--CoreSet",
    "gain_herding": "Gain--Herding",
    "gain_coreset": "Gain--CoreSet",
}
DATASET_NAMES = {
    "HYDRAULIC": "Hydraulic",
    "PADERBORN": "Paderborn",
    "PMSM_STATOR": "Stator",
    "DIESEL60dB": "Diesel",
    "BRITO": "Brito",
}
FAMILIES = ["RF", "LR"]
SOURCE_FILES = ["checkpoints.csv.gz", "protocol.json", "datasets.json"]


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256")
    return digest.hexdigest()


def supported(dataset: str, family: str, method: str) -> bool:
    return not ((method == "badge" and family == "RF")
                or (method == "alce" and dataset != "APS"))


def percentage(value: float) -> str:
    return f"{value:.3f}".rstrip("0").rstrip(".")


def percent_header(lo: float, hi: float) -> str:
    if np.isclose(lo, hi, rtol=0, atol=1e-12):
        return percentage(lo)
    return r"\shortstack[c]{" + percentage(lo) + r"--\\" + percentage(hi) + "}"


def render_table(dataset: str, family: str, methods: list[str],
                 summary: pd.DataFrame, schedule: pd.DataFrame,
                 run_count: int) -> str:
    ds = DATASET_NAMES.get(dataset, dataset)
    steps = sorted(schedule.step.unique())
    headers = schedule.groupby("step").label_percent.agg(["min", "max"])
    values = summary.set_index(["dataset", "classifier", "method", "step"])
    rows = []
    for method in methods:
        cells = []
        for step in steps:
            key = (dataset, family, method, step)
            cells.append(f"{values.loc[key, 'mean']:.3f}" if key in values.index else "--")
        rows.append(" & ".join([METHOD_NAMES[method], *cells]) + r" \\")
    note = (
        f"Means over {run_count} paired split--seed runs. Sample SDs are in "
        r"\texttt{checkpoint\_macro\_f1.csv}. Headers give actual percentages "
        r"of the retained pool (not the original corpus), rounded to three decimals; "
        r"budgets are neither nominal nor interpolated. Ranges give the "
        r"minimum--maximum across folds; single values are common to all folds. "
        r"A dash denotes an unsupported combination. Adapter superscripts follow "
        r"Table~\ref{tab:methods}."
    )
    return "\n".join([
        r"\begin{table}[!htbp]",
        rf"\caption{{{ds}: {family} mean Macro-F1 at every observed acquisition checkpoint.}}",
        rf"\label{{tab:checkpoint-{dataset}-{family}}}",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{l" + "r" * len(steps) + "}",
        r"\toprule",
        r"Method & \multicolumn{" + str(len(steps))
        + r"}{c}{Labelled pool (\%): min--max across folds} \\",
        r"\cmidrule(lr){2-" + str(len(steps) + 1) + "}",
        " & " + " & ".join(percent_header(headers.loc[s, "min"], headers.loc[s, "max"])
                            for s in steps) + r" \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vspace{3pt}\begin{minipage}{\linewidth}\scriptsize " + note + r"\end{minipage}",
        r"\end{table}",
        "",
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=(Path(__file__).resolve().parents[1]/'results'))
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1]/'generated')
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    source_hashes = {name: sha256(source / name) for name in SOURCE_FILES}
    protocol = json.loads((source / "protocol.json").read_text())
    metadata = json.loads((source / "datasets.json").read_text())
    methods, datasets = protocol["methods"], list(metadata)
    checks = {}

    def check(name: str, condition: bool) -> None:
        checks[name] = bool(condition)
        if not condition:
            raise AssertionError(name)

    check("exact_23_named_method_roster", methods == list(METHOD_NAMES))
    check("fifteen_corpora", len(datasets) == 15)
    check("RF_LR_families", protocol["families"] == FAMILIES)
    columns = ["id", "module", "dataset", "family", "fold", "seed", "method",
               "scenario", "step", "macro_f1", "budget", "annotations", "pool_n"]
    raw = pd.read_csv(source / "checkpoints.csv.gz", usecols=columns)
    main_clean = raw[(raw.module == "main") & (raw.scenario == "clean")]
    cp = main_clean[main_clean.method.isin(methods)].copy()
    check("157930_scoped_checkpoints", len(cp) == 157930)
    check("14455_scoped_trajectories", cp.id.nunique() == 14455)
    check("exact_dataset_coverage", set(cp.dataset) == set(datasets))
    check("only_named_methods", set(cp.method) == set(methods))
    check("gain_component_and_full_reference_excluded",
          not cp.method.isin(["gain_component", "full_reference"]).any())
    check("unique_trajectory_step", not cp.duplicated(["id", "step"]).any())
    pairing = ["dataset", "family", "method", "fold", "seed", "step"]
    check("unique_paired_checkpoint", not cp.duplicated(pairing).any())
    check("finite_macro_f1_in_unit_interval",
          np.isfinite(cp.macro_f1).all() and cp.macro_f1.between(0, 1).all())
    check("integer_positive_annotation_and_pool_counts",
          ((cp.annotations > 0) & (cp.pool_n >= cp.annotations)
           & (cp.annotations % 1 == 0) & (cp.pool_n % 1 == 0)).all())
    budget_error = (cp.budget - cp.annotations / cp.pool_n).abs().max()
    check("recorded_budget_equals_annotations_over_retained_pool", budget_error < 1e-12)
    cp["label_percent"] = 100 * cp.annotations / cp.pool_n

    actual_cells = set(cp[["dataset", "family", "method"]].itertuples(index=False, name=None))
    expected_cells = {(d, f, m) for d in datasets for f in FAMILIES for m in methods
                      if supported(d, f, m)}
    check("complete_supported_dataset_classifier_method_cells", actual_cells == expected_cells)

    # All methods and both classifiers use the same actual schedule within a fold.
    schedule_keys = ["dataset", "fold", "step"]
    unique_schedule_values = cp.groupby(schedule_keys)[["annotations", "pool_n", "budget"]].nunique()
    check("schedule_identical_across_methods_classifiers_and_seeds",
          (unique_schedule_values == 1).all().all())
    trajectory_meta = cp.groupby("id")[["dataset", "family", "method", "fold", "seed"]].nunique()
    check("trajectory_metadata_constant", (trajectory_meta == 1).all().all())
    expected_sizes = {}
    dataset_report = {}
    for dataset in datasets:
        part = cp[cp.dataset == dataset]
        split_meta = {int(s["fold"]): s for s in metadata[dataset]["splits"]}
        expected_pairs = {(fold, seed) for fold in split_meta for seed in protocol["al_seeds"]}
        expected_steps = list(range(10 if dataset == "UORED" else 11))
        expected_sizes[dataset] = len(expected_pairs)
        check(f"{dataset}_observed_step_sequence", sorted(part.step.unique()) == expected_steps)
        for (family, method), runs in part.groupby(["family", "method"], sort=False):
            pairs = set(runs[["fold", "seed"]].itertuples(index=False, name=None))
            check(f"{dataset}_{family}_{method}_complete_paired_runs", pairs == expected_pairs)
        check(f"{dataset}_each_trajectory_has_all_steps",
              (part.groupby("id").step.nunique() == len(expected_steps)).all())
        check(f"{dataset}_same_n_at_every_step_for_every_supported_method_classifier",
              (part.groupby(["family", "method", "step"]).size() == len(expected_pairs)).all())
        pool_by_fold = part.groupby("fold").pool_n.agg(["min", "max"])
        check(f"{dataset}_pool_sizes_match_prepared_splits",
              all(pool_by_fold.loc[fold, "min"] == pool_by_fold.loc[fold, "max"] == s["pool_n"]
                  for fold, s in split_meta.items()))
        dataset_report[dataset] = {
            "folds": len(split_meta), "acquisition_seeds": len(protocol["al_seeds"]),
            "runs_per_supported_cell": len(expected_pairs), "steps": len(expected_steps),
            "checkpoints": len(part), "trajectories": int(part.id.nunique()),
            "supported_method_counts": {f: sum(supported(dataset, f, m) for m in methods)
                                        for f in FAMILIES},
            "pool_n_min": int(part.pool_n.min()), "pool_n_max": int(part.pool_n.max()),
        }

    schedule = cp[schedule_keys + ["annotations", "pool_n", "budget", "label_percent"]].drop_duplicates()
    dataset_order = {d: i for i, d in enumerate(datasets)}
    schedule = schedule.sort_values(["dataset", "fold", "step"],
                                    key=lambda col: col.map(dataset_order) if col.name == "dataset" else col)
    schedule["split_seed"] = [next(s["seed"] for s in metadata[d]["splits"] if s["fold"] == fold)
                              for d, fold in zip(schedule.dataset, schedule.fold)]
    schedule = schedule[["dataset", "fold", "split_seed", "step", "annotations", "pool_n",
                         "budget", "label_percent"]]
    for (dataset, fold), part in schedule.groupby(["dataset", "fold"]):
        ordered = part.sort_values("step")
        check(f"{dataset}_fold{fold}_strictly_increasing_annotations",
              (ordered.annotations.diff().dropna() > 0).all())
        check(f"{dataset}_fold{fold}_endpoint_is_ceiling_20_percent",
              ordered.annotations.iloc[-1] == int(np.ceil(.2 * ordered.pool_n.iloc[-1])))

    summary = cp.groupby(["dataset", "family", "method", "step"], sort=False).agg(
        label_percent_min=("label_percent", "min"),
        label_percent_max=("label_percent", "max"),
        label_percent_mean=("label_percent", "mean"),
        annotations_min=("annotations", "min"), annotations_max=("annotations", "max"),
        pool_n_min=("pool_n", "min"), pool_n_max=("pool_n", "max"),
        mean=("macro_f1", "mean"), sd=("macro_f1", "std"), n=("macro_f1", "count"),
    ).reset_index().rename(columns={"family": "classifier"})
    order_maps = {"dataset": dataset_order, "classifier": {f: i for i, f in enumerate(FAMILIES)},
                  "method": {m: i for i, m in enumerate(methods)}}
    summary = summary.sort_values(["dataset", "classifier", "method", "step"],
                                  key=lambda col: col.map(order_maps[col.name])
                                  if col.name in order_maps else col)
    check("7074_supported_printed_numeric_cells", len(summary) == 7074)
    check("all_scoped_checkpoints_accounted_for_in_means", int(summary.n.sum()) == len(cp))
    check("sample_standard_deviations_finite", np.isfinite(summary.sd).all())
    check("732_exact_fold_schedule_rows", len(schedule) == 732)
    check("source_files_unchanged", source_hashes == {name: sha256(source / name) for name in SOURCE_FILES})

    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "checkpoint_macro_f1.csv", index=False, float_format="%.17g")
    schedule.to_csv(output / "checkpoint_schedule.csv", index=False, float_format="%.17g")
    inputs = []
    for dataset in datasets:
        filename = f"checkpoint_{dataset}.tex"
        corpus_schedule = schedule[schedule.dataset == dataset]
        tex = "% Generated by generate_checkpoint_tables.py; do not edit.\n"
        tex += "% Scope: main/clean, 23 named methods; excludes gain_component and full_reference.\n"
        tex += "\n".join(render_table(dataset, f, methods, summary, corpus_schedule,
                                     expected_sizes[dataset]) for f in FAMILIES)
        (output / filename).write_text(tex)
        inputs.append(r"\input{icae_assets/" + filename + "}")
    aggregator = "% Generated complete checkpoint appendix: 15 corpus pairs / 30 tables.\n"
    aggregator += "% Intended for the manuscript's single-column appendix.\n"
    aggregator += "\n\\clearpage\n".join(inputs) + "\n"
    (output / "checkpoint_tables.tex").write_text(aggregator)
    verification = {
        "source_directory": str(source), "source_sha256": source_hashes,
        "generator_sha256": sha256(Path(__file__)),
        "scope": {"module": "main", "scenario": "clean", "methods": methods,
                  "classifiers": FAMILIES,
                  "explicitly_excluded_main_methods": ["gain_component", "full_reference"],
                  "excluded_modules": sorted(set(raw.module) - {"main"})},
        "counts": {"source_checkpoint_rows": len(raw), "main_clean_rows": len(main_clean),
                   "excluded_main_clean_rows": len(main_clean) - len(cp),
                   "scoped_checkpoint_rows": len(cp), "scoped_trajectories": int(cp.id.nunique()),
                   "datasets": len(datasets), "tables": 2 * len(datasets),
                   "named_methods": len(methods), "method_rows_in_tables": 2 * len(datasets) * len(methods),
                   "supported_method_panels": len(actual_cells),
                   "unsupported_method_panels": 2 * len(datasets) * len(methods) - len(actual_cells),
                   "numeric_cells_and_summary_rows": len(summary),
                   "unsupported_dashes": sum(2 * len(methods) * v["steps"] for v in dataset_report.values()) - len(summary),
                   "exact_fold_schedule_rows": len(schedule), "dataset_step_headers": int(schedule.groupby("dataset").step.nunique().sum()),
                   "between_corpus_clearpages": len(datasets) - 1},
        "excluded_main_clean_method_rows": main_clean[~main_clean.method.isin(methods)].groupby("method").size().to_dict(),
        "aggregation": "Unweighted arithmetic mean over paired split/acquisition-seed runs within corpus, classifier, method and observed step; SD is sample SD (ddof=1).",
        "percentages": "100 * annotations / pool_n, where pool_n is the retained pool; no interpolation. Headers show fold min--max or a single common value, rounded to three decimals. Exact integer ratios are in checkpoint_schedule.csv.",
        "companion_csv_scope": "Supported cells only; unsupported method/classifier/corpus cells are printed as -- and are absent from checkpoint_macro_f1.csv.",
        "max_abs_recorded_budget_ratio_error": float(budget_error),
        "datasets": dataset_report, "checks": checks, "all_checks_passed": all(checks.values()),
    }
    (output / "checkpoint_verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(json.dumps({"output": str(output), "counts": verification["counts"],
                      "checks_passed": len(checks)}, indent=2))


if __name__ == "__main__":
    main()
