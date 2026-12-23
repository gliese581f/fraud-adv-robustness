#!/bin/bash
# Rebuild every result table (CSV) and figure from saved results.
#
#   bash scripts/make_results.sh
#
# Needs runs/, runs_consistent/ and runs_ivisvar/ (its report/ summaries included) in this folder (the release
# bundle, or links to them), and data/processed/ for the dataset metadata. Writes reports/: the summary CSVs and
# figures of make_report, the result tables of reports/tables/, reports/causal/, reports/attack_views/ and
# reports/analysis/consistent/.
# The detectors added later are read when their folders exist (fraudadv.paths; a missing one leaves its rows out):
#   runs_fm_adapt/, runs_fm_adapt_consistent/  LoRA-tuned and zero-shot Chronos-2 / TimesFM (scripts/foundation_variants.sh;
#                                              FRAUDADV_RL_RESULTS adds the RL attacker's column of Table S-XXXVI)
#   runs_tabfm/, runs_tabfm_consistent/        TabICLv2 and TabPFN-3.5 (scripts/tabular_fm.sh; or reports/tabfm/ alone)
#   runs_c2batch/                              the Chronos-2 batch-dependence study (scripts/foundation_variants.sh)
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD/src TF_USE_LEGACY_KERAS=1 TF_CPP_MIN_LOG_LEVEL=3
export SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH:-0}    # the same PDF bytes on every build (matplotlib writes it as the creation date)
export FRAUDADV_PROC=${FRAUDADV_PROC:-$PWD/data/processed} FRAUDADV_RUNS=${FRAUDADV_RUNS:-$PWD/runs}
export FM_ADAPT_RUNS=${FM_ADAPT_RUNS:-$PWD/runs_fm_adapt} TABFM_RUNS=${TABFM_RUNS:-$PWD/runs_tabfm}
export C2BATCH_RUNS=${C2BATCH_RUNS:-$PWD/runs_c2batch} FRAUDADV_REPORTS=${FRAUDADV_REPORTS:-$PWD/reports}
step() { echo "== $* ($(date -u +%FT%TZ))"; }
mkdir -p "$FRAUDADV_REPORTS/tables"

if [ -d "$TABFM_RUNS" ]; then
  step "tabular foundation models: summaries, paired tests, Tables S-XL to S-XLIV (reports/tabfm/, reports/tables/)"
  python3 -m tabfm.report
  python3 -m tabfm.paired
  python3 -m tabfm.tables
elif [ -d "${TABFM_REPORT:-$FRAUDADV_REPORTS/tabfm}" ]; then
  step "tabular foundation models: Tables S-XL to S-XLIV from the summaries in reports/tabfm/"
  python3 -m tabfm.tables
fi
step "summary CSVs and figures (reports/)"
python3 -m fraudadv.report.make_report
if [ -d "$FM_ADAPT_RUNS" ]; then
  step "foundation models frozen, LoRA-tuned and zero-shot on every dataset: Tables S-XXXVI/S-XXXVII, Pareto points"
  # reads the defense and worst-case CSVs make_report just wrote (to add only what they lack), then redraws Figure S7
  python3 -m fraudadv.report.fmadapt_all
  python3 -m fraudadv.report.pareto --extra "$FRAUDADV_REPORTS/pareto_extra_fm_adapt.csv"
fi
step "controlled ablations: Table V, Tables S-LII to S-LIV, Figures S13-S14 (reports/causal/)"
python3 -m fraudadv.causal.analyze
step "attack views: Figure 2, Figures S15-S18, Table S-LV (reports/attack_views/)"
python3 -m fraudadv.report.attack_views figures
step "SHAP and attribution figures: Figures S8-S12"
python3 -m fraudadv.report.shap_figures
step "result tables (reports/tables/)"
python3 -m fraudadv.report.tables
step "ivis variants: Holm-adjusted paired comparisons, Table S-XXXIII"
python3 scripts/analysis/ivis_variants_paired.py
step "consistent attacker: Tables S-XX to S-XXVII (reports/analysis/consistent/, reports/tables/)"
python3 -m fraudadv.report.realizable_share
python3 -m fraudadv.report.consistent_tables
step "every detector side by side: Tables III, IV, VI, S-IV, S-XLVI, Figure 1, Figures S3-S4"
python3 -m fraudadv.report.all_detectors
step "every detector in the supplement: Tables S-VI to S-XIX, S-XXI to S-XXVI, S-XLVII to S-XLIX, Figures S1-S2"
python3 -m fraudadv.report.supp_all
if [ -d "$C2BATCH_RUNS" ]; then
  step "Chronos-2 batch dependence: Tables S-XXXVIII and S-XXXIX"
  python3 -m fraudadv.report.c2batch_report
fi
step "done"
