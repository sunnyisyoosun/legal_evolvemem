#!/bin/bash
# A/B on the PROPOSAL DESIGN, not on the model.
#
# 16 proposals (LeCaRDv2 + COLIEE, 8 each) were already measured under the
# old design: 0 admitted. Two things were wrong with that design and both
# are now fixed, so the same budget under the fix is a clean comparison.
#
#  1. the prompt said "four views ... fusing them" while printing a config
#     whose fusion_mode is `keyword_only`, where the other three views do
#     not run. From that base a 2x2 measured +0.0000 EXACTLY for all eight
#     singles and 25 of 28 pairs. The prompt now names the inert set.
#  2. proposals were only ever asked from theta_0 -- the flattest point in
#     the space. The second arm asks from the PLATEAU (a selected config),
#     where nothing is structurally inert, which is where the loop spends
#     rounds 3-7 and where a new dependency would have to live.
#
# Separate stores per arm: the dedup check compares against whatever the
# store holds, so a shared file would give the later arm a bigger collision
# set and make its proposals look more duplicated than they are.
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
# Wait for the first run to release its lock rather than racing it.
while [ -d logs/.recipes.lock ]; do sleep 30; done
LOCK=logs/.recipes_ab.lock
mkdir "$LOCK" 2>/dev/null || { echo "이미 실행 중" >&2; exit 3; }
trap 'rmdir "$LOCK" 2>/dev/null' EXIT
export FAST_RESCORE=1
S=/tmp/claude-1003/-home-yoosun-legal/0fb20f38-c757-4274-9424-b0e2730de3eb/scratchpad

for ds in LeCaRDv2 COLIEE; do
  # theta_0, fixed prompt
  echo "##### $(date '+%H:%M:%S') $ds FIX@theta0" >> logs/recipes_ab.log
  python3 -u learn_recipes.py --dataset "$ds" --proposals 8 --temperature 0.8 \
    --store "measurements/learned_recipes_fix_${ds}.json" \
    >> "logs/ab_fix_$ds.log" 2>&1

  # plateau, fixed prompt
  python3 - "$ds" <<'PY'
import json, sys
from dataclasses import asdict, replace
import evaluate as E
ds = sys.argv[1]
d = json.load(open(f"evolution_final/{ds}/final-5x/select_cv.json",
                   encoding="utf-8"))[ds]
sel = [r for r in d["replicates"] if r.get("selected")]
if not sel:
    sys.exit(9)
best = max(sel, key=lambda r: r["train"]["delta"])
out = f"/tmp/claude-1003/-home-yoosun-legal/0fb20f38-c757-4274-9424-b0e2730de3eb/scratchpad/plateau_{ds}.json"
json.dump(asdict(replace(E.weak_config(), **best["config"])),
          open(out, "w"), ensure_ascii=False, indent=1)
print(f"{ds} plateau <- {best['run']} {best['selected']} "
      f"train {best['train']['delta']:+.4f}")
PY
  if [ -f "$S/plateau_$ds.json" ]; then
    echo "##### $(date '+%H:%M:%S') $ds FIX@plateau" >> logs/recipes_ab.log
    python3 -u learn_recipes.py --dataset "$ds" --proposals 8 --temperature 0.8 \
      --from-config "$S/plateau_$ds.json" \
      --store "measurements/learned_recipes_plateau_${ds}.json" \
      >> "logs/ab_plateau_$ds.log" 2>&1
  else
    echo "##### $ds plateau 설정 없음 -- 건너뜀" >> logs/recipes_ab.log
  fi
done
echo "##### $(date '+%H:%M:%S') AB ALL DONE" >> logs/recipes_ab.log
