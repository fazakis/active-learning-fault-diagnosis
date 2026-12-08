# Active Learning for Industrial Fault Diagnosis with Limited Labels and Rare Faults

This is the reproduction package for the 8 December 2026 manuscript by Nikos Fazakis, Gregory Davrazos, Sotiris Kotsiantis and Yiannis Dimakopoulos. It compares 23 named query rules and a gain-only control on 15 corpora, with random forests and logistic regression. The main and stress designs account for 20,779 trajectories; an additional 2,800 trajectories replicate first-fault discovery.

The manuscript and supplement PDF SHA-256 identifiers are respectively
`67a7995d243558acac8824f93a8e846975e165e577a4a975f33de0d69d341e0b` and
`133fdcfa644953f21917dd70d7a840ac050b4d3d653cd1a00a4efdb772b8e39c`.

## Reproduce the tables and figures

On x86-64 Linux, use Python 3.12, GNU patch, libarchive and Poppler (24.02.0 for the exact raster checks). No GPU or dataset download is needed for the tables, figures, or the AI4I smoke test.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-lock.txt
python reproduce.py all
python smoke.py
```

The first command after installation builds the 11 main tables, 51 supplement tables (S0 through S50), and three figures under `generated/`. It verifies every formatted table against the delivered TeX, renders each figure at 120 dpi and checks the published raster. PDF metadata such as creation time can vary. It also checks the nine companion CSVs byte for byte. The TeX tables are manuscript fragments: surrounding preamble, bibliography and cross-references belong to the paper. Descriptive cells (such as the glossary) use editorial templates; numerical cells and the findings summary use the archived results and protocol metadata.

Each exhibit has a separate command using its printed number:

<details><summary>Main tables</summary>

```sh
python exhibits/T1.py
python exhibits/T2.py
python exhibits/T3.py
python exhibits/T4.py
python exhibits/T5.py
python exhibits/T6.py
python exhibits/T7.py
python exhibits/T8.py
python exhibits/T9.py
python exhibits/T10.py
python exhibits/T11.py
```

</details>

<details><summary>Figures</summary>

```sh
python exhibits/F1.py
python exhibits/F2.py
python exhibits/F3.py
```

</details>

<details><summary>Supplement tables</summary>

```sh
python exhibits/S0.py
python exhibits/S1.py
python exhibits/S2.py
python exhibits/S3.py
python exhibits/S4.py
python exhibits/S5.py
python exhibits/S6.py
python exhibits/S7.py
python exhibits/S8.py
python exhibits/S9.py
python exhibits/S10.py
python exhibits/S11.py
python exhibits/S12.py
python exhibits/S13.py
python exhibits/S14.py
python exhibits/S15.py
python exhibits/S16.py
python exhibits/S17.py
python exhibits/S18.py
python exhibits/S19.py
python exhibits/S20.py
python exhibits/S21.py
python exhibits/S22.py
python exhibits/S23.py
python exhibits/S24.py
python exhibits/S25.py
python exhibits/S26.py
python exhibits/S27.py
python exhibits/S28.py
python exhibits/S29.py
python exhibits/S30.py
python exhibits/S31.py
python exhibits/S32.py
python exhibits/S33.py
python exhibits/S34.py
python exhibits/S35.py
python exhibits/S36.py
python exhibits/S37.py
python exhibits/S38.py
python exhibits/S39.py
python exhibits/S40.py
python exhibits/S41.py
python exhibits/S42.py
python exhibits/S43.py
python exhibits/S44.py
python exhibits/S45.py
python exhibits/S46.py
python exhibits/S47.py
python exhibits/S48.py
python exhibits/S49.py
python exhibits/S50.py
```

</details>

## Rerun the experiments

`design.json` enumerates the split, seed, method, classifier, scenario and data key of each run. `protocol.json` specifies the committee, pool and candidate sizes, budgets and estimator settings. `method_metadata.json` identifies the strategy sources. Acquisition and evaluation are CPU-only, with one numerical thread per process.

```sh
python code/prepare_adapter.py
python prepare.py AI4I APS PMSM
python run.py --module main --dataset AI4I --family LR --fold 0 --seed 1109 --method margin coreset
```

Omit the corpus names in `prepare.py` to download all original datasets, build features and make every published split. Large source archives require substantial disk space and network access. The downloads use the original providers and SHA-256 inventories. For PMSM, use the upstream **converted_dataset-2.csv**, rather than the similarly named converted_dataset.csv.

After full data preparation, run `python run.py` for the complete design, then `python code/analyze_final.py` and `python code/group_uncertainty.py`. These local scripts use `replay/` for trajectory JSON and prediction arrays, and write recomputed statistics separately from the shipped `results/`. The full design took approximately **55.4 summed trajectory-hours** on the study CPUs, excluding data preparation, postprocessing and the separate discovery replication. This is a workload measure rather than a promised wall time. The recorded maximum worker high-water mark was 326 MiB; figure generation and raw feature extraction have different memory requirements.

The 25-pool discovery replication uses APS training rows and AI4I, both included in the three-corpus preparation above:

```sh
python experiments/discovery/replicate.py
python experiments/discovery/report.py --replay
```

The replication keeps the published pool indices and acquisition seeds, writing fresh traces to `replay/discovery/`. The reporting script validates each first-fault position and batch endpoint against the selected indices and true labels. Without `--replay` it analyzes the archived draws. This replication stops after the first observed fault or 400 annotations; it does not generate post-discovery classification scores.

## Contents and checks

- `results/trajectories.csv` and `checkpoints.csv.gz` contain per-trajectory and per-checkpoint scores; aggregate CSVs retain supported comparisons, timings, peak memory, warnings and uncertainty estimates. Composite identifiers join observations by experimental setting, not machine.
- `results/annotation_traces/*.jsonl.gz` retain the ordered selected indices, reference indices, per-round acquisition diagnostics, class counts and warnings. Replay regenerates candidate sets and the much larger per-example probability arrays.
- `results/checkpoint_macro_f1.csv`, `checkpoint_schedule.csv`, and `rare_fault_discovery.csv` are the supplement’s checkpoint, schedule, and original discovery summaries. `rare_paired.csv` is the five-pool comparison; `replication_paired.csv` is the distinct 25-pool analysis. `experiments/discovery/` holds all 2,800 archived replication traces and the pool indices.
- `analysis/` contains the exhibit generators, publication formatting and verification hashes. `smoke.py` reruns eight AI4I/LR trajectories (fold 0, seed 1109), comparing every Macro-F1 checkpoint to the archive at absolute tolerance 1e-12. Runtime depends on hardware; it is not a score-matching criterion.
- `examples/AI4I_f0.npz` is a prepared fold of the [UCI AI4I 2020 Predictive Maintenance Dataset](https://doi.org/10.24432/C5HS5C) by Stephan Matzka (CC BY 4.0). The replication’s binary target arrays derive from AI4I and [APS Failure at Scania Trucks](https://doi.org/10.24432/C51S51) (Scania, CC BY 4.0). Corpus citations, sources, features, conditions of use and split identities are in `results/datasets.json` and the preparation code. Upstream data retain their own licenses.
- The [MIT license](LICENSE) covers the authors’ original software. The TypiClust no-requery patch is relative to the installed scikit-activeml 1.0.0 BSD implementation; [BSD notice](licenses/SKACTIVEML_LICENSE.txt). The tabular UHerding adaptation follows [BorealisAI/uherding](https://github.com/BorealisAI/uherding/tree/75299cd2acaba2a47d5f5218f2b55c28f308aaf7), copyright Royal Bank of Canada; its [CC BY-NC-SA 4.0 license](licenses/UHerding_REFERENCE_LICENSE.txt) applies to that adaptation, including its use in combination rules.

## Release verification

On an Intel Core i9-14900 running Linux, a clean-clone `python smoke.py` run matched all 88 archived Macro-F1 checkpoints with zero absolute error. The final Macro-F1 values (nine decimal places, both archived and replayed) were 0.597617898 for Random, 0.679522320 for Margin, 0.690488388 for QBC/JS, 0.681919267 for CoreSet, 0.672488142 for FALCUN, 0.637047039 for TypiClust, 0.690767150 for Margin–CoreSet and 0.674660718 for Gain–Herding. All 15 main split archives rebuilt by `python prepare.py AI4I APS PMSM` matched the study checksums. A fresh `python experiments/discovery/replicate.py` run reproduced all 2,800 selected-index sequences, first-fault positions and batch endpoints exactly. These checks cover representative classifier trajectories and the whole discovery replication; they are not a second run of all 20,779 trajectories.
