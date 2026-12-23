#!/bin/bash
# LoRA-tuned and zero-shot Chronos-2 / TimesFM 2.5 on one dataset, with the protocol of the study's frozen foundation
# models (Tables III, IV, VI, S-IV, S-XVIII, S-XIX, S-XXI to S-XXVI, S-XXXVI, S-XLV to S-XLIX; Figures 1, S1-S4, S7),
# and the Chronos-2 batch-dependence study (Tables S-XXXVIII, S-XXXIX):
#
#   bash scripts/foundation_variants.sh <dataset> [--stages setup,train,attacks,consistent,defenses,transfer,batch]
#
# Run scripts/reproduce.sh <dataset> first (or unpack the release bundle): this script reads the study's frozen
# Chronos-2 / TimesFM models and their tuned head hyperparameters, the fraud sample and, for transfer, every study
# model and its attack examples from runs/ and runs_consistent/. The variants keep their outputs apart, so that the
# study's own tables never mix them in:
#   $FM_ADAPT_RUNS/<dataset>/        (default runs_fm_adapt)             models, attacks/, defenses/
#   $FM_ADAPT_CONSISTENT/<dataset>/  (default runs_fm_adapt_consistent)  attacks/ and defenses/ of the consistent attacker
#   $C2BATCH_RUNS/<dataset>/c2batch/ (default runs_c2batch)              the batch-dependence JSONs
#
# The four variants (fraudadv.models.foundation_adapt):
#   chronos2_lora, timesfm_lora   rank-8 LoRA adapters on the encoder's attention, trained with the frozen family's
#                                 head and its tuned hyperparameters (no separate tuning); seeds 0-2, seed 0 attacked
#   chronos2_zs, timesfm_zs       zero-shot: forecast surprise of the log-amount and log-gap, nothing trained; seed 0
# The paper trained the LoRA models on a GPU for Sparkov and TabFormer and on CPU elsewhere; Chronos-2 LoRA on CPU
# needs eager attention, which foundation_adapt sets (fused CPU attention overflows on fully padded patches).
# Every step skips work whose outputs exist, as in reproduce.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
d=${1:?usage: bash scripts/foundation_variants.sh <dataset> [--stages ...]}
shift
STAGES=setup,train,attacks,consistent,defenses,transfer,batch
while [ $# -gt 0 ]; do
  case $1 in
    --stages) STAGES=$2; shift 2 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
export PYTHONPATH=$PWD/src TF_USE_LEGACY_KERAS=1 TF_CPP_MIN_LOG_LEVEL=3 HF_HUB_DISABLE_XET=1
export FRAUDADV_PROC=${FRAUDADV_PROC:-$PWD/data/processed}
STUDY_RUNS=${FRAUDADV_RUNS:-$PWD/runs}
STUDY_RUNS_K=${FRAUDADV_RUNS_CONSISTENT:-$PWD/runs_consistent}
export FM_ADAPT_RUNS=${FM_ADAPT_RUNS:-$PWD/runs_fm_adapt}
export FM_ADAPT_CONSISTENT=${FM_ADAPT_CONSISTENT:-$PWD/runs_fm_adapt_consistent}
export C2BATCH_RUNS=${C2BATCH_RUNS:-$PWD/runs_c2batch}
has() { [[ ",$STAGES," == *",$1,"* ]]; }
step() { echo "== $d: $* ($(date -u +%FT%TZ))"; }
py() { python3 -m "$@"; }
# every variant command below reads and writes the variants' folders
variants() { FRAUDADV_RUNS=$FM_ADAPT_RUNS FRAUDADV_RUNS_CONSISTENT=$FM_ADAPT_CONSISTENT "$@"; }

CONSISTENT=0; case $d in ieee_cis|sparkov|paysim) CONSISTENT=1 ;; esac   # elsewhere K = C
HISTORY=0; case $d in sparkov|tabformer|ieee_cis) HISTORY=1 ;; esac
# one attack run per group, as in the paper: <tag> <families>
GROUPS=("lora_chronos2 chronos2_lora" "lora_timesfm timesfm_lora" "zs chronos2_zs,timesfm_zs")
# black-box attacks on the whole sample of 240 random frauds (all of Sparkov's); one hour of exact tree attack is
# the study's setting and does not apply to these models
GRID="--full-bb --milp-budget 3600 --fm-full-n 240"

if has setup; then
  step "fraud sample and head hyperparameters from the study's frozen models"
  mkdir -p "$FM_ADAPT_RUNS/$d/attacks"
  cp -n "$STUDY_RUNS/$d/attacks/sample.npz" "$FM_ADAPT_RUNS/$d/attacks/"
  for f in chronos2 timesfm; do
    for v in lora zs; do
      mkdir -p "$FM_ADAPT_RUNS/$d/${f}_$v"
      [ -f "$FM_ADAPT_RUNS/$d/${f}_$v/best_params.json" ] || python3 - "$STUDY_RUNS/$d/$f/best_params.json" \
        "$FM_ADAPT_RUNS/$d/${f}_$v/best_params.json" "$f" <<'PY'
import json, sys
b = json.load(open(sys.argv[1]))
b["source"] = f"head hyperparameters of the frozen {sys.argv[3]} model (no separate tuning)"
json.dump(b, open(sys.argv[2], "w"), indent=1)
PY
    done
  done
fi

if has train; then
  step "LoRA: three seeds per backbone"
  variants py fraudadv.hpo.train_context $d --families chronos2_lora,timesfm_lora --seeds 0,1,2
  step "zero-shot: nothing to train (one deterministic model per backbone)"
  variants py fraudadv.hpo.train_context $d --families chronos2_zs,timesfm_zs --seeds 0
fi

if has attacks; then
  for g in "${GROUPS[@]}"; do
    read -r tag fams <<< "$g"
    step "$fams: attack grid U and C, transfer examples, thickness"
    variants py fraudadv.attacks.run_attacks $d --families $fams --modes unconstrained $GRID --tag _full_${tag}_u
    variants py fraudadv.attacks.run_attacks $d --families $fams --modes constrained $GRID --tag _full_${tag}_c
    step "$fams: ranking metrics under a score-minimising attacker"
    variants py fraudadv.attacks.robust_auc $d $fams --tag _$tag
    if [ $HISTORY = 1 ]; then
      step "$fams: history injection"
      for f in ${fams//,/ }; do variants py fraudadv.attacks.history $d $f --tag _${tag%%_*}_$f; done
    fi
  done
fi

if has consistent && [ $CONSISTENT = 1 ]; then
  for g in "${GROUPS[@]}"; do
    read -r tag fams <<< "$g"
    step "$fams: consistent attacker (grid, ranking metrics at eps 0.25, history with repaired records)"
    variants py fraudadv.attacks.run_attacks $d --families $fams --modes consistent $GRID --tag _consistent_$tag
    variants py fraudadv.attacks.robust_auc $d $fams --modes consistent --eps 0.25 --tag _consistent_$tag
    if [ $HISTORY = 1 ]; then variants py fraudadv.attacks.history_consistent $d $fams --tag _fm_$tag; fi
  done
fi

if has defenses; then
  step "defenses at eps 0.25, each model trained once and attacked by the study's and (IEEE-CIS, Sparkov, PaySim) the
       consistent attacker; zero-shot models have nothing to train, so only squeezing applies"
  for f in chronos2_lora timesfm_lora chronos2_zs timesfm_zs; do
    case $f in *_zs) DEF="none squeeze" ;; *) DEF="none pgd_at trades squeeze" ;; esac
    for x in $DEF; do
      variants py fraudadv.defenses.run_defenses_consistent $d --families $f --defenses $x --eps 0.25 --tag _${f}_$x --both
    done
  done
fi

if has transfer; then
  step "transfer between every study detector and the four variants (U, C, and K where it applies)"
  # one view of both folders: study and variant models, their attack examples, and one threshold file
  X=$(mktemp -d)
  mkdir -p $X/runs/$d/attacks $X/runs_consistent/$d/attacks
  for p in "$STUDY_RUNS/$d"/*/ "$FM_ADAPT_RUNS/$d"/*/; do
    f=$(basename "$p")
    case $f in attacks|defenses|c2batch) continue ;; esac
    ln -sfn "$p" $X/runs/$d/$f
  done
  for p in "$STUDY_RUNS/$d"/attacks/adv_*.npz "$FM_ADAPT_RUNS/$d"/attacks/adv_*.npz \
           "$STUDY_RUNS/$d"/attacks/sample.npz; do
    [ -f "$p" ] && ln -sf "$p" $X/runs/$d/attacks/
  done
  for p in "$STUDY_RUNS_K/$d"/attacks/adv_consistent_*.npz "$FM_ADAPT_CONSISTENT/$d"/attacks/adv_consistent_*.npz; do
    [ -f "$p" ] && ln -sf "$p" $X/runs_consistent/$d/attacks/
  done
  python3 - "$STUDY_RUNS/$d/attacks/tau.json" "$FM_ADAPT_RUNS/$d/attacks/tau.json" "$X/runs/$d/attacks/tau.json" <<'PY'
import json, sys
t = {}
for p in sys.argv[1:3]:
    try:
        t.update(json.load(open(p)))
    except FileNotFoundError:
        pass
json.dump(t, open(sys.argv[3], "w"), indent=1)
PY
  ALL=xgboost,catboost,mlp,ft_transformer,ivis
  case $d in ulb|baf) ;; *) ALL=$ALL,hgnn,hgt ;; esac
  ALL=$ALL,chronos2,chronos2_lora,chronos2_zs,timesfm,timesfm_lora,timesfm_zs
  modes=unconstrained,constrained; [ $CONSISTENT = 1 ] && modes=$modes,consistent
  FRAUDADV_RUNS=$X/runs FRAUDADV_RUNS_CONSISTENT=$X/runs_consistent py fraudadv.attacks.transfer $d $ALL --tag _all --modes $modes
  for m in unconstrained constrained; do cp $X/runs/$d/attacks/transfer_${m}_all.npz "$FM_ADAPT_RUNS/$d/attacks/"; done
  if [ $CONSISTENT = 1 ]; then
    mkdir -p "$FM_ADAPT_CONSISTENT/$d/attacks"
    cp $X/runs_consistent/$d/attacks/transfer_consistent_all.npz "$FM_ADAPT_CONSISTENT/$d/attacks/"
  fi
  rm -rf $X
fi

if has batch; then
  step "Chronos-2 batch dependence: every evaluation row scored five ways, then the batch-companion attacker"
  FRAUDADV_RUNS=$STUDY_RUNS python3 scripts/foundation_variants/c2batch.py $d chronos2 0,1,2
  variants python3 scripts/foundation_variants/c2batch.py $d chronos2_lora 0,1,2
  variants python3 scripts/foundation_variants/c2batch.py $d chronos2_zs 0
  FRAUDADV_RUNS=$STUDY_RUNS python3 scripts/foundation_variants/c2attack.py $d chronos2
  variants python3 scripts/foundation_variants/c2attack.py $d chronos2_lora
fi
step "done"
