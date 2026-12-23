# Where every result comes from

This file maps each table, figure and quoted number of the study (main text and supplement) to the code that
produces it and to the CSV or figure it is in. Numbers such as "Table III" or "Table S-XVIII" follow the current
version of the study.

The model the study calls the **Triplet NN** is the family `ivis` in the code (module, file, folder and flag names,
such as `--families ivis` and `runs_ivisvar/`); tables and figures print it as "Triplet NN".

Each result goes through two stages:

1. **Run.** A command attacks, trains or analyses models, and writes raw outputs under `runs/<dataset>/`,
   `runs_consistent/<dataset>/` (the consistent attacker) or `runs_ivisvar/` (the ivis variants). The detectors
   added after the first grid keep their outputs apart, so that the nine-family tables never mix them in:
   `runs_fm_adapt/` and `runs_fm_adapt_consistent/` (LoRA-tuned and zero-shot Chronos-2 and TimesFM),
   `runs_tabfm/` and `runs_tabfm_consistent/` (TabICLv2 and TabPFN-3.5, package `tabfm`) and `runs_c2batch/`
   (the Chronos-2 batch study). `fraudadv.paths` names every folder and the environment variables that move them.
2. **Summarize.** The report modules turn the raw outputs into CSVs and figures (`.pdf` and `.png`) in `reports/`:
   `python -m fraudadv.report.make_report` writes the summary CSVs and most figures, and the other modules write
   the tables that need more computation (`reports/tables/`, `reports/causal/`, `reports/attack_views/`,
   `reports/shap/`).

`bash scripts/make_results.sh` runs stage 2 in the right order from saved results. `scripts/reproduce.sh <dataset>`
runs stage 1 for one dataset. Below, "Output" is the file under `reports/` (unless another folder is named), "Made
by" the stage-2 code and "Run step" the stage-1 command. Every module path is under `src/fraudadv/`. Rates are
shares in [0, 1].

`scripts/reproduce.sh` uses the options of the study's runs: every attack grid ran with `--full-bb` and an
exact-MILP budget of 3,600 s per model and threat model (`--milp-budget 3600`); foundation models were attacked on a
random 240 frauds of the sample (`--fm-full-n 240`), or on all of them on Sparkov. The study's runs split these steps
across several machines; `scripts/reproduce.sh` runs the same commands on one.

## Notebooks

The notebooks in `notebooks/` run stage 2 interactively, one group of results at a time, and show each result
inline. Each ends by checking the files it wrote against a previous build of `reports/` (`FRAUDADV_REFERENCE`).

| Notebook | Results |
|---|---|
| `00_build_all_results` | everything below, in the order of `scripts/make_results.sh` |
| `01_data_and_threat_models` | Table II; feature schema; the three threat models on a few frauds |
| `02_models_and_clean_performance` | nine study families: Tables S-II, S-IV; clean performance (Section VI-A) |
| `03_attack_grid` | nine study families: Tables IV, S-V to S-XVIII; Figures S1, S2; RQ1 and RQ2 numbers |
| `04_consistent_attacker` | nine study families: Table III; Tables S-XX to S-XXVII; Figure S4 |
| `05_transfer_and_thickness` | nine study families: Figures 1, S3, S5; Table S-XXXI; RQ3 numbers |
| `06_history_and_foundation_models` | nine study families: Tables S-XXXV, S-XIX, S-XXXVI, S-LXI |
| `07_explanations` | Tables S-L, S-LI; Figures S8 to S12 |
| `08_ablations_and_attack_views` | Table V; Tables S-LII to S-LV; Figures 2, S13 to S18 |
| `09_defenses_and_ranking_metrics` | nine study families: Table VI; Tables S-XLVI (graph and foundation-model defenses), S-XXX, S-XXXI; Figures S6, S7 |
| `10_attack_checks_and_statistics` | Tables S-XXVIII to S-XXX, S-LVI to S-LX |
| `11_ivis_variants` | Tables S-XXXII to S-XXXIV |
| `12_every_detector` | Tables III, IV, VI, S-IV, S-VI to S-XXVI, S-XLVI to S-XLIX; Figures 1, S1 to S4 |
| `13_foundation_model_variants` | Tables S-XXXVI to S-XXXIX (LoRA and zero-shot Chronos-2 / TimesFM, Chronos-2 batch dependence) |
| `14_tabular_foundation_models` | Tables S-XL to S-XLIV (TabICLv2, TabPFN-3.5) |

## Main text

| Item | Output | Made by | Run step (inputs) |
|---|---|---|---|
| Table I, prior evaluations | none (a literature summary) | n/a | n/a |
| Table II, datasets | `tables/datasets.csv` | `report/tables.py: datasets` | `data/prepare.py` (`data/processed/<d>/meta.json`), the grid's fraud sample (`runs/<d>/attacks/sample.npz`) |
| Table III, worst case of every detector under the three attackers, eps 0.25 | `tables/worst_all.csv` (with the detected frauds behind each rate and a note: `few` below ten, `none` when no fraud is detected); Rank column: `tables/worst_rank_all.csv`; the nine study families alone: `tables/worst_case_three_attackers.csv`, `tables/worst_case_rank.csv` | `report/all_detectors.py: worst_case` (nine families: `report/consistent_tables.py: worst_case`) | grid (`attacks/run_attacks.py`) for U and C; `attacks/run_attacks.py --modes consistent` for K; LoRA-tuned and zero-shot Chronos-2 / TimesFM: `scripts/foundation_variants.sh <d>`; TabICLv2 / TabPFN-3.5: `scripts/tabular_fm.sh <d>` |
| Table IV, attack survey (mean ASR per detector, attack group and setting, eps 0.25) | `tables/survey_all.csv`; the nine families at every budget: `table2_robust.csv` | `report/all_detectors.py: survey` (`make_report.table_robust`) | grid of every detector: `runs/<d>/attacks/results*.csv`, `runs_fm_adapt/<d>/attacks/results_full_*.csv`, `runs_tabfm/<d>/attacks/results_*.csv` |
| Table S-XXXV, foundation models | `tables/foundation_models.csv` | `report/tables.py: foundation_models` (history column from `table10_history.csv`) | grid of `chronos2`/`timesfm`, `attacks/history.py`, `runs/<d>/<fm>/metrics.json`, `ablation_noemb.json` (`hpo/fm_ablation.py`) |
| Table V, controlled ablations (why trees are easier to evade) | `causal/contrasts.csv`, rows with dataset `pooled` | `causal/analyze.py` | `causal/ablate.py <d>` on Sparkov, IEEE-CIS, TabFormer, BAF (`runs/<d>/causal/`) |
| Table VI, defenses under adaptive attack, every detector | `tables/defenses_all.csv` (undefended, best defense that changes training, squeezing) | `report/all_detectors.py: defenses` | `defenses/run_defenses.py <d>` (`runs/<d>/defenses/results.csv`); graph and foundation models and ivis's augmentation `defenses/run_defenses_consistent.py ... --both` (`results_<f>_<x>.csv`); LoRA / zero-shot: `scripts/foundation_variants.sh <d> --stages defenses` (`runs_fm_adapt/<d>/defenses/`); tabular FMs: `tabfm/defend.py` (`runs_tabfm/<d>/defenses/`) |
| Figure 1, transfer rates between every pair of detectors (constrained) | `fig_transfer_all.{pdf,png}` (rates drawn: `fig_transfer_all_pairs.csv`); nine families: `fig_transfer_constrained.{pdf,png}` | `report/all_detectors.py: figure_transfer` | `attacks/transfer.py <d>` (`transfer_constrained.npz`); 13-detector matrices `transfer_constrained_all.npz` (`scripts/foundation_variants.sh <d> --stages transfer`); tabular FMs `tabfm/transfer_x.py tfm/old/merge` (`transfer_constrained_tfm.npz`) |
| Figure 2, what an evasion looks like | `fig_attack_views.{pdf,png}`; numbers quoted with it: `attack_views/attack_view_numbers.csv` | `report/attack_views.py figures` (drawing in `report/attack_figures.py`) | `report/attack_views.py compute <d>` on the ablation bases (`runs/<d>/causal/views.pkl`) |

### Numbers in the text

Every number in the text is a value of one of the CSVs above or below. The ones that are not in a table come from:

| Section | Numbers | Source |
|---|---|---|
| VI-A Clean performance | AUPRC, AUC, KS per model | `reports/table1_clean.csv` (`make_report.table_clean`) |
| VI-B RQ1, VI-C RQ2 | ASR per dataset, model and budget, ASR ranges, constrained/unconstrained ratios (81/78/51/25%, 0.73/0.55/0.52/0.37), attack-by-attack comparisons, budget check (7 of 92 cells) | `reports/tables/grid_per_dataset.csv`; `python scripts/check_claims.py` prints the ranges and ratios from the grid; budget check: `reports/tables/budget_check.csv` |
| VI-C Consistent attacker | C beside K per attack, history injection and best defense under K | `reports/tables/consistent_summary.csv`, `consistent_grid.csv`, `consistent_history.csv`, `consistent_defenses.csv` (`report/consistent_tables.py`) |
| VI-C Realizable records | shares of impossible records, medians 85/95/100% | `reports/analysis/consistent/realizable.csv` (`report/realizable_share.py`), `reports/tables/realizable_summary.csv` (`report/consistent_tables.py: realizable`) |
| VI-D Transferability | mean transfer rates, 67-97% to trees, consistent change <= 0.01 | `runs/<d>/attacks/transfer_*.npz`, `runs_consistent/<d>/attacks/transfer_consistent.npz` (`attacks/transfer.py <d> --modes consistent`), drawn in Figures 1, S3 and S4 |
| VI-E History injection | ASR after k injected transactions; 41-64% among identified IEEE-CIS clients | `reports/table10_history.csv` (`make_report.history_table`), `reports/table12_groups.csv` (`make_report.groups_table`) |
| VI-F Foundation models | accuracy and robustness comparisons, paired tests | `reports/tables/foundation_models.csv`, `reports/table1_clean.csv`, `reports/table6_mcnemar.csv` |
| VI-F Foundation models, every variant | worst case and dollar-weighted worst case of the LoRA-tuned and zero-shot models and of the tabular FMs quoted in the text | `reports/tables/variant_numbers.csv` (`report/all_detectors.py: numbers`) |
| VI-F Tabular foundation models | every TabICLv2 / TabPFN-3.5 number in the text (key, value) | `reports/tables/tfm_numbers.csv` (`tabfm/tables.py`) |
| VI-G RQ3 thickness | rank correlations -0.64/-0.60 (U), -0.29/-0.32 (C), p-values | `reports/table4_thickness_corr.csv` (`make_report.thickness_analysis`) |
| VI-H RQ4 explanations | attribution shares, Kendall tau, SHAP shift | `reports/table5_explain_summary.csv`, `table5_explain_agreement.csv` (`make_report.explain_summary`), `reports/shap/shap_shift_xgboost_constrained.csv` |
| VI-I Ablations | representation effect, distillation | `reports/causal/contrasts.csv`, `factorial_lpm.csv`, `factorial_effects.csv`, `variants_clean.csv` (`causal/analyze.py`, `causal/report.py`) |
| VI-J RQ5 Defenses | medians of improvement, mean worst case per group (0.32-0.35 etc.), ivis's augmentation; graph and foundation models: median gain of the better of PGD-AT and TRADES outside PaySim, squeezing | `reports/table7_defenses_by_dataset.csv`, `reports/table7_defense_tradeoff.csv` (`make_report.defense_tables`); graph and foundation models: `reports/tables/defenses_context.csv` |
| VI-K Ranking metrics | AUC/KS lost, median ratios 3.2/3.1 | `reports/table9_robust_auc.csv` (`make_report.robust_auc_table`, from `runs/<d>/attacks/robust_auc*.csv`), `reports/tables/robust_auc_mean.csv` |
| VI-L Statistics | mixed model, Friedman, McNemar pairs, Wilson intervals | `reports/table6_*.csv` (`make_report.stats_tables`, using `stats/inference.py`) |

## Supplement

| Item | Output | Made by | Run step (inputs) |
|---|---|---|---|
| Table S-I, attacks and settings | `table3_attacks.md` (the catalog); the settings are the defaults of `attacks/run_attacks.py` and `attacks/blackwhite.py` | `make_report.table_attacks` | none (settings) |
| Table S-II, models and hyperparameters | `tables/hpo_trials.csv` (finished trials); chosen hyperparameters in `runs/<d>/<f>/best_params.json` | `report/tables.py: hpo_trials` | `hpo/train_all.py`, `hpo/train_context.py` (`best_params.json`, `hpo_v2.json`) |
| Table S-III, hyperparameter search spaces | none (the spaces are defined in `hpo/train_all.py` and `hpo/train_context.py`) | n/a | n/a |
| Tables S-IV and S-V, clean performance of every detector | `tables/clean_all.csv` (mean and sample sd over seeds); nine families: `table1_clean.csv` | `report/all_detectors.py: clean_all, clean` (`make_report.table_clean`) | `runs/<d>/<f>/metrics*.json`, `runs_fm_adapt/<d>/<f>/metrics*.json`, tabular FMs from `reports/tabfm/clean.csv` |
| Tables S-VI to S-XVII, per-dataset grid, every detector (U even, C odd) | `tables/perdataset_all.csv` (one dataset and setting per table); nine families: `tables/grid_per_dataset.csv` | `report/supp_all.py: perdataset` (`report/tables.py: grid_per_dataset`) | grid `results*.csv` of every detector |
| Table S-XVIII, full attack survey, every detector | `tables/survey_full_all.csv`; nine families `table2_robust.csv`, per dataset `table2b_robust_<d>.md` | `report/supp_all.py: survey_full` (`make_report.table_robust`) | grid |
| Table S-XIX, history injection, every detector | `tables/history_all.csv`; nine families `table10_history.csv` | `report/supp_all.py: history` (`make_report.history_table`) | `attacks/history.py <d>` (`history*.csv`); variants `scripts/foundation_variants.sh --stages attacks`; tabular FMs `tabfm.history_x` (`history_tfm*.csv`) |
| Table S-XX, impossible records | `analysis/consistent/realizable.csv`; range over models `tables/realizable_summary.csv` | `report/realizable_share.py`; `report/consistent_tables.py: realizable` | the stored `adv_*.npz` of all three attackers |
| Table S-XXI, consistent attacker in brief | `tables/cons_summary_all.csv`; nine families `tables/consistent_summary.csv` | `report/supp_all.py: cons_summary` (`report/consistent_tables.py: summary`) | consistent grid, history, defenses |
| Tables S-XXII to S-XXIV, consistent grid per dataset | `tables/cons_perdataset_all.csv`; nine families `tables/consistent_grid.csv` | `report/supp_all.py: cons_perdataset` (`report/consistent_tables.py: grid`) | `attacks/run_attacks.py --modes consistent` |
| Table S-XXV, consistent ranking metrics | `tables/cons_robustauc_all.csv`; nine families `tables/consistent_robust_auc.csv` | `report/supp_all.py: cons_robustauc` (`report/consistent_tables.py: robust_auc`) | `attacks/robust_auc.py <d> <families> --modes consistent --eps 0.25` |
| Table S-XXVI, consistent history injection | `tables/cons_history_all.csv`; nine families `tables/consistent_history.csv` | `report/supp_all.py: cons_history` (`report/consistent_tables.py: history`) | `attacks/history_consistent.py` |
| Table S-XXVII, consistent defenses | `tables/consistent_defenses.csv` | `report/consistent_tables.py: defenses` | `defenses/run_defenses_consistent.py` |
| Table S-XXVIII, five-times budget check | `tables/budget_check.csv` | `report/tables.py: budget_check` | `attacks/budget_check.py` (`runs/<d>/attacks/budget_check.csv`) |
| Table S-XXIX, certification of AATS by the exact MILP | `table8_aats_vs_milp.csv`, modes `constrained` and `unconstrained` | `make_report.certify_table` | `attacks/certify.py <d> --mode constrained/unconstrained` |
| Table S-XXX, certification, continuous threat model | `table8_aats_vs_milp.csv`, mode `continuous` | `make_report.certify_table` | first-grid `attacks/certify.py --mode continuous` |
| Table S-XXXI, boundary thickness | `table4_thickness_corr.csv` (per model: `table4_thickness.csv`) | `make_report.thickness_analysis` | grid `thickness*.csv`, `boundary/run_thickness.py` |
| Table S-XXXII, ivis variants: clean AUPRC and worst case | `runs_ivisvar/report/clean.csv`, `worst_case.csv` | `scripts/analysis/ivis_variants.py report` | `scripts/analysis/ivis_variants.py tune/train/attack/adaptive` (`runs_ivisvar/`); consistent: the same `attack`/`adaptive` with `--modes consistent` |
| Table S-XXXIII, ivis variants: paired differences | `runs_ivisvar/report/paired_holm.csv` | `scripts/analysis/ivis_variants_paired.py` (from `paired.csv` of `ivis_variants.py report`) | as Table S-XXXII |
| Table S-XXXIV, ivis variants: embedding geometry | `runs_ivisvar/report/geometry.csv` | `scripts/analysis/ivis_variants.py diag` | as Table S-XXXII |
| Tables S-XXXVI and S-XXXVII, frozen, LoRA-tuned and zero-shot foundation models on every dataset | `tables/fmadapt_all.csv`; their Pareto points `pareto_extra_fm_adapt.csv` | `report/fmadapt_all.py` (RL column from `FRAUDADV_RL_RESULTS`) | `scripts/foundation_variants.sh <d>` (`runs_fm_adapt/`, `runs_fm_adapt_consistent/`; models in `models/foundation_adapt.py`) |
| Table S-XXXVIII, Chronos-2 batch dependence | `tables/c2batch.csv` (per-setting rows: `c2batch_rows.csv`) | `report/c2batch_report.py` | `scripts/foundation_variants/c2batch.py <d> <family> [seeds]` via `scripts/foundation_variants.sh <d> --stages batch` (`runs_c2batch/<d>/c2batch/*.json`) |
| Table S-XXXIX, attacks through the batch | `tables/c2attack.csv` | `report/c2batch_report.py` | `scripts/foundation_variants/c2attack.py <d> <family>` (same stage) |
| Table S-XL, tabular foundation models in full | `tables/tfm_full.csv` | `tabfm/tables.py` (from `tabfm/report.py`) | `scripts/tabular_fm.sh <d>` (`runs_tabfm/`, `runs_tabfm_consistent/`) |
| Table S-XLI, tabular foundation models against every study family, paired tests | `tables/tfm_paired.csv` (all pairs: `tabfm/paired_eps025.csv`) | `tabfm/paired.py`, `tabfm/tables.py` | as Table S-XL |
| Table S-XLII, LoRA fine-tuning of the tabular foundation models | `tables/tfm_lora.csv` | `tabfm/tables.py` (from `tabfm/report.py: lora_rows`) | `tabfm/train.py` (`metrics_seed<k>.json`, validation curves) |
| Table S-XLIII, defenses of the tabular foundation models | `tables/tfm_defenses.csv` | `tabfm/tables.py` | `tabfm/defend.py` (stage `defenses` of `scripts/tabular_fm.sh`) |
| Table S-XLIV, transfer with the tabular foundation models | `tables/tfm_transfer.csv` | `tabfm/tables.py` | `tabfm/transfer_x.py` (stage `transfer`) |
| Table S-XLV, every defense with its clean AUC (tabular models) | `table7_defenses_by_dataset.csv` | `make_report.defense_tables` | `defenses/run_defenses.py <d>` |
| Table S-XLVI, defenses of the graph and time-series foundation models (frozen, LoRA, zero-shot; C and K) | `tables/defenses_ctx_all.csv`; nine families `tables/defenses_context.csv` | `report/all_detectors.py: defenses_context` (`report/consistent_tables.py: defenses_context`) | `defenses/run_defenses_consistent.py <d> --families <f> --defenses <x> --eps 0.25 --tag _<f>_<x> --both` (`runs/<d>/defenses/results_<f>_<x>.csv`, `runs_consistent/<d>/defenses/results_consistent_<f>_<x>.csv`); variants: `scripts/foundation_variants.sh --stages defenses` |
| Table S-XLVII, ranking metrics, mean over datasets, every detector | `tables/robustauc_all.csv`; nine families `tables/robust_auc_mean.csv` | `report/supp_all.py: robust_tables` (`report/tables.py: robust_auc_mean`) | `attacks/robust_auc.py`; tabular FMs `tabfm/rauc.py` |
| Tables S-XLVIII and S-XLIX, ranking metrics in full, every detector | `tables/robustaucfull_all.csv`; nine families `table9_robust_auc.csv` | `report/supp_all.py: robust_tables` (`make_report.robust_auc_table`) | `attacks/robust_auc.py`; tabular FMs `tabfm/rauc.py` |
| Table S-L, explanations | `table5_explain_summary.csv` (column `share_controllable`), `table5_explain_agreement.csv` | `make_report.explain_tables`, `explain_summary` | `explain/attributions.py`, `explain/shap_values.py` |
| Table S-LI, drivers per dataset | `tables/drivers.csv` | `report/tables.py: drivers` | `explain/attributions.py` (`global_importance.csv`, `attack_shift.csv`) |
| Table S-LII, ablation variants, clean performance | `causal/variants_clean.csv` | `causal/report.py: variants_clean` | `causal/ablate.py` |
| Table S-LIII, ablation effects per dataset and pooled | `causal/contrasts.csv` | `causal/analyze.py` | `causal/ablate.py` |
| Table S-LIV, factorial model | `causal/factorial_lpm.csv`; derived effects `causal/factorial_effects.csv` | `causal/analyze.py`; `causal/report.py: factorial_effects` | `causal/ablate.py` |
| Table S-LV, evasion examples | `attack_views/attack_examples.csv`; score percentiles before and after `attack_views/attack_examples_scores.csv` | `report/attack_figures.py: tab_examples` | `report/attack_views.py compute` |
| Table S-LVI, Bayesian mixed model | `table6_mixed_model.csv` (without PaySim: `table6_mixed_model_nopaysim.csv`) | `make_report.stats_tables` | grid `per_example*.npz` |
| Table S-LVII, Friedman tests | `table6_friedman.csv` | `make_report.stats_tables` | grid `per_example*.npz` |
| Table S-LVIII, first vs second half of the sample | `table11_halves.csv` (per model); mean per dataset `tables/halves_by_dataset.csv` | `make_report.halves_table`; `report/tables.py: halves_by_dataset` | grid |
| Table S-LIX, first grid vs final grid | `table14_rerun_by_attack.csv` (cells: `table14_rerun_by_attack_cells.csv`) | `make_report.rerun_attack_table` | first grid archived in `runs/<d>/archive_attacks_20261114/`, final grid |
| Table S-LX, five-start HopSkipJump | `table15_hsj_starts.csv` | `make_report.hsj_starts_table` | `attacks/hsj_starts.py` |
| Table S-LXI, clients with and without an identity | `table12_groups.csv` | `make_report.groups_table` | grid and history on IEEE-CIS |
| Figures S1 and S2, ASR against budget, every detector | `fig_robust_curves_all_{constrained,unconstrained}.{pdf,png}`; nine families `fig_robust_curves_{constrained,unconstrained}` | `report/supp_all.py: fig_curves` (`make_report.fig_curves`) | grid |
| Figure S3, transfer (unconstrained), every detector | `fig_transfer_all_u.{pdf,png}` (`fig_transfer_all_u_pairs.csv`); nine families `fig_transfer_unconstrained` | `report/all_detectors.py: figure_transfer` | `attacks/transfer.py`, as Figure 1 |
| Figure S4, transfer (consistent), every detector | `fig_transfer_all_k.{pdf,png}` (`fig_transfer_all_k_pairs.csv`); nine families `fig_transfer_consistent` | `report/all_detectors.py: figure_transfer` | `attacks/transfer.py <d> --modes consistent`; variants: `scripts/foundation_variants.sh --stages transfer` |
| Figure S5, thickness against ASR | `fig_thickness_vs_asr.{pdf,png}` | `make_report.thickness_analysis` | grid `thickness*.csv` |
| Figure S6, defense trade-off | `fig_defense_tradeoff.{pdf,png}` (data: `table7_defense_tradeoff.csv`) | `make_report.fig_defense_tradeoff` | `defenses/run_defenses.py`, `defenses/run_defenses_consistent.py --both` |
| Figure S7, clean-robust Pareto frontiers | `fig_pareto.{pdf,png}` (points: `table16_pareto.csv`; LoRA / zero-shot points: `pareto_extra_fm_adapt.csv`) | `make_report.pareto_figure` (`report/pareto.py`) | grid, defenses, LoRA / zero-shot extras |
| Figures S8, S9 and S11, SHAP summaries (XGBoost, CatBoost, MLP) | `fig_shap_xgboost`, `fig_shap_catboost`, `fig_shap_mlp` `.{pdf,png}` (three-dataset XGBoost version: `fig_shap_xgboost_three`) | `report/shap_figures.py` | `explain/shap_values.py` |
| Figure S10, SHAP shift under attack | `fig_shap_shift.{pdf,png}` (data: `shap/shap_shift_xgboost_constrained.csv`) | `report/shap_figures.py` | `explain/shap_values.py` |
| Figure S12, attribution heatmap | `fig_attr_heatmap.{pdf,png}` (data: `shap/attribution_share_top_features.csv`) | `report/shap_figures.py` | `explain/attributions.py` |
| Figure S13, ablation effects | `fig_causal_effects.{pdf,png}` | `causal/report.py: fig_effects` | `causal/ablate.py` |
| Figure S14, ablation dose-response | `fig_causal_dose.{pdf,png}` (data: `causal/dose_response.csv`) | `causal/report.py: fig_dose` | `causal/ablate.py` |
| Figure S15, decision-function slices | `fig_attack_slices.{pdf,png}` | `report/attack_views.py figures` | `report/attack_views.py compute` |
| Figure S16, distance to the threshold | `fig_attack_distance.{pdf,png}` (data: `attack_views/distance_to_boundary.csv`) | `report/attack_views.py figures` | `report/attack_views.py compute` |
| Figure S17, UMAP of adversarial examples | `fig_attack_map.{pdf,png}` (k-NN summary: `attack_views/knn_fraud_share.csv`) | `report/attack_views.py figures` | `report/attack_views.py compute` |
| Figure S18, perturbation profile | `fig_attack_profile.{pdf,png}` (data: `attack_views/perturbation_profile.csv`) | `report/attack_views.py figures` | `report/attack_views.py compute` |

The feature schema (who controls which feature, described in an appendix) is set per dataset in `data/prepare.py`
(written to `meta.json`: `mutable`, bounds, integer and categorical levels) and turned into the threat models by
`attacks/constraints.py`.

## What each run step is

| Step | Command | Writes |
|---|---|---|
| Data | `python -m fraudadv.data.prepare <d> [--context]` | `data/processed/<d>/` |
| Training | `python -m fraudadv.hpo.train_all <d>`; `python -m fraudadv.hpo.train_context <d> --families hgnn,hgt,chronos2,timesfm`; second tuning passes `hpo/topup.py`, `hpo/topup_context.py` | `runs/<d>/<family>/` |
| Attack grid | `python -m fraudadv.attacks.run_attacks <d> --families ... --full-bb --milp-budget 3600` (foundation models: `--fm-full-n 240`) | `runs/<d>/attacks/results*.csv`, `per_example*.npz`, `attack_scores*.npz`, `adv_*.npz`, `thickness*.csv`, `milp_status*.csv` |
| Transfer | `python -m fraudadv.attacks.transfer <d>` | `transfer_<mode>.npz` |
| Certification | `python -m fraudadv.attacks.certify <d> --mode constrained` (and `unconstrained`) | `certify_<family>_<mode>.csv` |
| Ranking metrics | `python -m fraudadv.attacks.robust_auc <d> <families>` | `robust_auc*.csv` |
| Attack strength | `python -m fraudadv.attacks.budget_check <d> <families>`; `python -m fraudadv.attacks.hsj_starts <d> <families>` | `budget_check*.csv`, `hsj_starts*.csv` |
| Boundary thickness (class pairs) | `python -m fraudadv.boundary.run_thickness <d> <families>` | `thickness_pairs.csv` |
| History injection | `python -m fraudadv.attacks.history <d> <families> --tag _pe`, then `history_pe.csv` copied to `history.csv` (as the study's run did; the history-group table reads `history_per_example_pe.npz`); foundation models `--tag _fm_<family>` | `history*.csv`, `history_per_example*.npz` |
| Defenses | tabular models: `python -m fraudadv.defenses.run_defenses <d> --defenses none,pgd_at,trades,adv_boost,monotone,squeeze`; added later at eps 0.25, each model trained once and attacked by the constrained and (IEEE-CIS, Sparkov, PaySim) the consistent attacker: `python -m fraudadv.defenses.run_defenses_consistent <d> --families ivis --defenses adv_aug --eps 0.25 --tag _ivis_adv_aug --both` and, for each of hgnn, hgt, chronos2, timesfm and each of none, pgd_at, trades, squeeze, `... --families <f> --defenses <x> --eps 0.25 --tag _<f>_<x> --both` | `runs/<d>/defenses/results*.csv`, `runs_consistent/<d>/defenses/results_consistent_*.csv` |
| Explanations | `python -m fraudadv.explain.attributions <d> <families>`; `python -m fraudadv.explain.shap_values <d>` | `runs/<d>/explain/` |
| Foundation models without the encoding | `python -m fraudadv.hpo.fm_ablation <d> chronos2,timesfm` | `runs/<d>/<family>/ablation_noemb.json` |
| Ablations | `python -m fraudadv.causal.ablate <d> --variants ...` | `runs/<d>/causal/` |
| Attack views | `python -m fraudadv.report.attack_views compute <d>` | `runs/<d>/causal/views.pkl` |
| Consistent attacker | `python -m fraudadv.attacks.run_attacks <d> --modes consistent --full-bb --milp-budget 3600`; `fraudadv.attacks.transfer <d> --modes consistent`; `fraudadv.attacks.robust_auc <d> <families> --modes consistent --eps 0.25`; `fraudadv.attacks.history_consistent <d> <families>`; `fraudadv.defenses.run_defenses_consistent <d>` (all in `scripts/reproduce.sh`, stage `consistent`) | `runs_consistent/<d>/` |
| ivis variants | `scripts/analysis/ivis_variants.py tune/train/attack/adaptive/diag/report` | `runs_ivisvar/` |
| LoRA / zero-shot FMs | `bash scripts/foundation_variants.sh <d>` (stages setup, train, attacks, consistent, defenses, transfer, batch): `hpo/train_context.py --families chronos2_lora,timesfm_lora` (seeds 0-2) and `chronos2_zs,timesfm_zs` (seed 0), the grid with `--fm-full-n 240`, robust AUC, history, defenses, the 13-detector transfer matrices and the Chronos-2 batch study | `runs_fm_adapt/<d>/`, `runs_fm_adapt_consistent/<d>/`, `runs_c2batch/<d>/` |
| Tabular foundation models | `bash scripts/tabular_fm.sh <d>` (stages setup, train, attacks, history, robust, defenses, transfer; `report` builds the summaries): `tabfm/train.py` (TabICLv2, TabPFN-3.5, untrained and LoRA, seeds 0-2), the grid through `attacks/run_attacks.py`, `tabfm/rauc.py`, `tabfm/defend.py`, `tabfm/transfer_x.py`; needs a GPU and `environment/requirements-tabfm.txt` | `runs_tabfm/<d>/`, `runs_tabfm_consistent/<d>/` |
