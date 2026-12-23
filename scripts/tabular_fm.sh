#!/bin/bash
# The tabular foundation models TabICLv2 and TabPFN-3.5 (package tabfm: zero-shot in-context and LoRA-tuned) on one
# dataset, with the protocol of the study's foundation models (supplement Section S-XVII, Tables S-XL to S-XLIV, and
# their rows in Tables III, IV, VI, S-IV, S-XVIII, S-XIX, S-XXI to S-XXVI, S-XLV to S-XLIX and Figures 1, S1-S4):
#
#   bash scripts/tabular_fm.sh <dataset> [--families tabicl,tabicl_lora,tabpfn,tabpfn_lora]
#                                         [--stages setup,train,attacks,history,robust,defenses,transfer]
#   then, once every dataset is done:  bash scripts/tabular_fm.sh report
#
# Needs a GPU (the paper's runs: one A40 per backend), the pinned packages of environment/requirements-tabfm.txt and,
# for TabPFN-3.5, a TabPFN licence token in TABPFN_TOKEN (the vendor's gated weights). Run scripts/reproduce.sh
# <dataset> first (or unpack the release bundle): the TFM runs read the study's processed data, fraud sample, attack
# examples and models. Outputs stay apart from the study's:
#   $TABFM_RUNS/<dataset>/            (default runs_tabfm)              models, attacks/, defenses/
#   $TABFM_RUNS_CONSISTENT/<dataset>/ (default runs_tabfm_consistent)   the consistent attacker's
#   $TABFM_REPORT                     (default reports/tabfm)           summary CSVs (stage report)
# LoRA checkpoints go to $TFM_CKPT (default ckpt/); only their adapters and metrics stay in the run folder.
#
# Stages (each resumable: a finished cell, row or detector is skipped):
#   setup     a run folder that sees the study's sample, attack examples, transfer matrices and models
#   train     zero-shot detectors seeds 0-2, LoRA fine-tuning seeds 0-2 (seed 0 is attacked)        tabfm.train
#   attacks   the grid: 240 random frauds (all of Sparkov's), APGD 20x2 with finite-difference gradients along the
#             attacker's features, Square 100 queries, five budgets; U and C, and K on IEEE-CIS, PaySim, Sparkov
#   history   history injection, k = 1, 2, 4, 8, best of four amounts (and with repaired records under K)
#   robust    ranking metrics under a score-minimising attacker                                     tabfm.rauc
#   defenses  none, adversarial prompt augmentation, feature squeezing, eps 0.25, C (U on ULB) and K tabfm.defend
#   transfer  transfer between the TFMs and the nine study families (eps 0.5 examples)        tabfm.transfer_x
#   report    tabfm.report (summaries), tabfm.paired (McNemar against the study families), tabfm.tables
set -euo pipefail
cd "$(dirname "$0")/.."
d=${1:?usage: bash scripts/tabular_fm.sh <dataset>|report [--families ...] [--stages ...]}
shift
FAMS=tabicl,tabicl_lora,tabpfn,tabpfn_lora
STAGES=setup,train,attacks,history,robust,defenses,transfer
while [ $# -gt 0 ]; do
  case $1 in
    --families) FAMS=$2; shift 2 ;;
    --stages) STAGES=$2; shift 2 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
export PYTHONPATH=$PWD/src TF_USE_LEGACY_KERAS=1 TF_CPP_MIN_LOG_LEVEL=3 TABPFN_NO_BROWSER=1
export FRAUDADV_PROC=${FRAUDADV_PROC:-$PWD/data/processed}
STUDY_RUNS=${FRAUDADV_RUNS:-$PWD/runs}
STUDY_RUNS_K=${FRAUDADV_RUNS_CONSISTENT:-$PWD/runs_consistent}
export TABFM_RUNS=${TABFM_RUNS:-$PWD/runs_tabfm}
export TABFM_RUNS_CONSISTENT=${TABFM_RUNS_CONSISTENT:-$PWD/runs_tabfm_consistent}
export TABFM_REPORT=${TABFM_REPORT:-$PWD/reports/tabfm}
export TFM_CKPT=${TFM_CKPT:-$PWD/ckpt}
has() { [[ ",$STAGES," == *",$1,"* ]]; }
step() { echo "== $d: $* ($(date -u +%FT%TZ))"; }
# every TFM command reads and writes the TFM folders
tfm() { FRAUDADV_RUNS=$TABFM_RUNS FRAUDADV_RUNS_CONSISTENT=$TABFM_RUNS_CONSISTENT python3 -m "$@"; }

if [ "$d" = report ]; then
  step "summaries beside the study's families, paired tests, the supplement's TFM tables"
  python3 -m tabfm.report --study-runs "$STUDY_RUNS" --study-consistent "$STUDY_RUNS_K"
  python3 -m tabfm.paired --eps 0.25 --out "$TABFM_REPORT/paired_eps025.csv"
  python3 -m tabfm.tables
  exit 0
fi

CONSISTENT=0; case $d in ieee_cis|sparkov|paysim) CONSISTENT=1 ;; esac
HISTORY=0; case $d in sparkov|tabformer|ieee_cis) HISTORY=1 ;; esac
# TabPFN-3.5's memory saving pinned per dataset, so a fit never depends on how busy the GPU is (IEEE-CIS's prompt is
# the largest: "build"; elsewhere off, which is what the vendor's "auto" picks when the GPU has room)
case $d in ieee_cis) export TABPFN_MEMORY_SAVING=build ;; *) export TABPFN_MEMORY_SAVING=0 ;; esac
N=240; [ $d = sparkov ] && N=100000        # all of Sparkov's sampled frauds

if has setup; then
  step "run folders that see the study's fraud sample, attack examples, transfer matrices and models"
  for pair in "$STUDY_RUNS:$TABFM_RUNS" "$STUDY_RUNS_K:$TABFM_RUNS_CONSISTENT"; do
    src=${pair%%:*}; dst=${pair#*:}
    [ -d "$src/$d" ] || continue
    mkdir -p "$dst/$d/attacks"
    for p in "$src/$d"/*/; do                      # the study's models, for the transfer stage
      f=$(basename "$p")
      case $f in attacks|defenses) continue ;; esac
      [ -e "$dst/$d/$f" ] || ln -s "$p" "$dst/$d/$f"
    done
    for p in "$src/$d"/attacks/sample.npz "$src/$d"/attacks/adv_*.npz "$src/$d"/attacks/transfer_*.npz; do
      [ -f "$p" ] && [ ! -e "$dst/$d/attacks/$(basename "$p")" ] && ln -s "$p" "$dst/$d/attacks/"
    done
    # a copy, not a link: the grid adds the TFM thresholds to this file
    [ -f "$src/$d/attacks/tau.json" ] && [ ! -f "$dst/$d/attacks/tau.json" ] && cp "$src/$d/attacks/tau.json" "$dst/$d/attacks/"
  done
fi

if has train; then
  for f in ${FAMS//,/ }; do
    step "$f: fit (zero-shot) or fine-tune (LoRA), seeds 0-2"
    tfm tabfm.train $d --families $f --seeds 0,1,2
  done
fi

if has attacks; then
  for f in ${FAMS//,/ }; do
    step "$f: attack grid, U and C"
    tfm fraudadv.attacks.run_attacks $d --families $f --tag _$f --full-bb --fm-full-n $N --modes unconstrained,constrained
    if [ $CONSISTENT = 1 ]; then
      step "$f: attack grid, K"
      tfm fraudadv.attacks.run_attacks $d --families $f --tag _$f --full-bb --fm-full-n $N --modes consistent
    fi
  done
fi

if has history && [ $HISTORY = 1 ]; then
  step "history injection (TabICLv2 rows in history_tfm.csv, TabPFN-3.5 rows in history_tfm_pfn.csv, as in the paper)"
  for be in tabicl tabpfn; do
    fams=$(echo ${FAMS//,/ } | tr ' ' '\n' | grep "^$be" | paste -sd, -)
    [ -n "$fams" ] || continue
    tag=_tfm; [ $be = tabpfn ] && tag=_tfm_pfn
    tfm fraudadv.attacks.history $d $fams --tag $tag
    [ $CONSISTENT = 1 ] && tfm fraudadv.attacks.history_consistent $d $fams --tag $tag
  done
fi

if has robust; then
  for be in tabicl tabpfn; do
    fams=$(echo ${FAMS//,/ } | tr ' ' '\n' | grep "^$be" | paste -sd, -)
    [ -n "$fams" ] || continue
    step "$fams: ranking metrics under a score-minimising attacker (U, C at eps 0.1, 0.25, 0.5; K at 0.25)"
    tfm tabfm.rauc $d $fams --tag _rauc_$be
    [ $CONSISTENT = 1 ] && tfm tabfm.rauc $d $fams --tag _rauc_$be --modes consistent --eps 0.25
  done
fi

if has defenses; then
  for be in tabicl tabpfn; do
    fams=$(echo ${FAMS//,/ } | tr ' ' '\n' | grep "^$be" | paste -sd, -)
    [ -n "$fams" ] || continue
    step "$fams: defenses under adaptive attack"
    tfm tabfm.defend $d --families $fams --tag _$be
  done
fi

if has transfer; then
  step "transfer: TFM targets for every source (GPU), then the study's families as targets for the TFM sources"
  tfm tabfm.transfer_x tfm $d
  tfm tabfm.transfer_x old $d
  tfm tabfm.transfer_x merge $d
fi
step "done"
