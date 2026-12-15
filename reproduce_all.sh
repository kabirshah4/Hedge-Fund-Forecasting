#!/usr/bin/env bash
# Rebuild every number, table and figure in the paper from public data.
# Stages can be run separately: ./reproduce_all.sh [download|pipeline|experiments|paper|all]
# Full run from scratch takes days (SEC download limits, foundation-model fine-tuning);
# the 'paper' stage alone regenerates paper/numbers.tex and tables from saved result CSVs.
# Requires: Python 3.12 env with requirements installed; tectonic for LaTeX;
# EDGAR_IDENTITY="Your Name your@email" for SEC requests. Never run two SEC downloaders at once.
set -euo pipefail
cd "$(dirname "$0")/src"
PY=${PY:-python}
stage=${1:-all}
SAMPLES=("" adv longonly nport nportparent)
run_s() { local s=$1; shift; if [ -z "$s" ]; then env -u SAMPLE $PY "$@"; else SAMPLE=$s $PY "$@"; fi; }

if [[ $stage == download || $stage == all ]]; then
  $PY download_13f.py; $PY download_nport.py; $PY build_fund_list_adv.py
fi
if [[ $stage == pipeline || $stage == all ]]; then
  for s in "${SAMPLES[@]}"; do
    for step in build_holdings build_universe build_labels build_features baselines robustness rq1_sequence_models rq1_extra; do
      run_s "$s" $step.py
    done
  done
fi
if [[ $stage == experiments || $stage == all ]]; then
  for s in "" adv; do
    for step in decomposition framework heldout_funds selection_test late_filing_check threshold_grid fundid_ablation book_context concentration_test label_robustness; do
      run_s "$s" $step.py
    done
  done
  env -u SAMPLE $PY synthetic_framework.py; env -u SAMPLE $PY shapley.py; SAMPLE=adv $PY shapley.py; $PY rq3_holdout.py; env -u SAMPLE $PY decompose.py; $PY fig_decompose.py && $PY fig_ladder.py
  $PY trade_size.py; $PY rq3_v2.py; RQ3_LONG=1 $PY rq3_v2.py; RQ3_DGTW=1 $PY rq3_v2.py; $PY econ_value.py
  $PY run_chronos.py; $PY fm_e2e.py --skip-mlp; $PY fm_e2e.py --skip-mlp --random-init --out rq2_fm_e2e_rand2.csv
  $PY gap71.py
fi
if [[ $stage == paper || $stage == all ]]; then
  $PY make_numbers.py
  cd ../paper && tectonic main.tex && tectonic anonymous.tex && tectonic appendix.tex
  cd .. && $PY tests/run_tests.py
fi
