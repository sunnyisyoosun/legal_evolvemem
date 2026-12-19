#!/bin/sh
# Fill the per-class (Axis A) evolution runs that were never done.
#
# `evolution_percat/` held 12 runs: 6 of LeCaRDv2's 8 classes, 5 of COLIEE's 7,
# 1 of LEGAR's 8, and NONE of LeCaRD's 6 -- and that one (A_성범죄) was KILLED at round 4, so it has
# no best_config.json and `runs.py percat`'s pick() skips it. LEGAR therefore
# contributed zero per-category overrides, and the "0 overrides" reported for it
# was a missing file, not a measurement. This script closes the gap so the
# per-category result is read off all 29 classes instead of 11.
#
# One loop per class: each class gets its own theta_0, its own acceptance
# history and its own early stop (JOURNAL: "클래스마다 독립 루프"). Flags match
# the 2026-11-02 runs -- defaults plus --rounds 7, recipes `hand` (the round
# files name hand recipes such as lexical_first_light_semantic).
set -u
cd /home/yoosun/legal/evolve_legal
mkdir -p logs

run() {                       # run <dataset> <class> [extra flags]
  ds=$1; cl=$2; shift 2
  log="logs/percat_fill_${ds}.log"
  echo "##### $(date '+%m-%d %H:%M:%S') $ds / $cl $*" >> "$log"
  python3 legal_evolve.py --dataset "$ds" --split train --rounds 7 \
    --legal-class "$cl" --out evolution_percat --label "$cl" "$@" >> "$log" 2>&1
  echo "##### $(date '+%m-%d %H:%M:%S') $ds / $cl rc=$? " >> "$log"
}

# The three datasets run in parallel (as scripts/run_final.sh does); classes
# within a dataset run in series, because they share one GPU and one index.
(
  # A_성범죄 first and with --resume: it has rounds 0-4 on disk already, so a
  # fresh run would throw that compute away. The rest are new.
  run LEGAR_stricter A_성범죄 --resume
  for cl in A_상해및폭행 A_사기 A_교통사고및운전 A_마약 A_명예훼손및모욕 A_살인 A_금융및보험; do
    run LEGAR_stricter "$cl"
  done
  echo "##### $(date '+%m-%d %H:%M:%S') LEGAR ALL DONE" >> logs/percat_fill_LEGAR_stricter.log
) &
(
  for cl in A_조세 A_노동연금; do run COLIEE "$cl"; done
  echo "##### $(date '+%m-%d %H:%M:%S') COLIEE ALL DONE" >> logs/percat_fill_COLIEE.log
) &
(
  for cl in A9_독직 A_기타; do run LeCaRDv2 "$cl"; done
  echo "##### $(date '+%m-%d %H:%M:%S') LeCaRDv2 ALL DONE" >> logs/percat_fill_LeCaRDv2.log
) &
(
  # LeCaRD had NO per-class run at all -- the per-category result was read off
  # three datasets while the paper reports four. Its classes are tiny (train
  # 3..26), so the admission bar will reject most of them; that is a result,
  # not a reason to leave the cell empty.
  for cl in A6_사회관리질서 A5_재산 A4_인신권리 A3_시장질서 A2_공공안전 A8_탐오뇌물; do
    run LeCaRD "$cl"
  done
  echo "##### $(date '+%m-%d %H:%M:%S') LeCaRD ALL DONE" >> logs/percat_fill_LeCaRD.log
) &
wait
echo "##### $(date '+%m-%d %H:%M:%S') PERCAT FILL DONE"
