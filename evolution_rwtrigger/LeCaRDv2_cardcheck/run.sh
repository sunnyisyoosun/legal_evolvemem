#!/bin/sh
# Does the query_rewrite_append_once card get selected on LeCaRDv2?
# 5 seeds in PARALLEL (48 cores free). Each seed writes its own timestamped
# dir under evolution_rwtrigger/LeCaRDv2/rwtrigger-lcv2-5x/.
D=/home/yoosun/legal/evolve_legal/evolution_rwtrigger/LeCaRDv2_cardcheck
cd /home/yoosun/legal/evolve_legal
export PYTHONPATH=/home/yoosun/legal/SimpleMem/EvolveMem
for s in 1 2 3 4 5; do
  ( python3 legal_evolve.py --dataset LeCaRDv2 --rounds 7 --seed "$s" \
        --recipes hand --out evolution_rwtrigger --label rwtrigger-lcv2-5x \
      > "$D/seed$s.log" 2>&1 ) &
done
wait
python3 - > "$D/SUMMARY.txt" 2>&1 <<'PY'
import json, glob, os, re
root = "evolution_rwtrigger/LeCaRDv2/rwtrigger-lcv2-5x"
print("LeCaRDv2: was the query_rewrite_append_once card ever selected?")
print("=" * 70)
for d in sorted(glob.glob(root + "/*/")):
    txt = open(d + "config.yaml").read()
    m = re.search(r"seed:\s*(\d+)", txt)
    print(f"\n==== {os.path.basename(d.rstrip('/'))}  seed={m.group(1) if m else '?'}")
    for rf in sorted(glob.glob(d + "round_*.json"),
                     key=lambda p: int(os.path.basename(p)[6:-5])):
        n = int(os.path.basename(rf)[6:-5])
        r = json.load(open(rf))
        c = r["config_scored"]
        imp = [i for i in r["improvements"] if "ELITISM" in i or "query_rewrite" in i]
        print(f"  R{n} NDCG={r['NDCG@30']:.4f} "
              f"card={str(r.get('invoked_recipe')):26s} "
              f"rw={c.get('enable_query_rewrite')} "
              f"sw={c.get('enable_entity_swap')}  {imp}")
print("\n" + "=" * 70)
print("dropped-field lines from the logs (why the lever is or is not offered):")
for f in sorted(glob.glob(os.path.dirname(os.path.abspath(__file__))
                          + "/../LeCaRDv2_cardcheck/seed*.log")
                or glob.glob("evolution_rwtrigger/LeCaRDv2_cardcheck/seed*.log")):
    hits = [l.rstrip() for l in open(f, errors="replace")
            if "query_rewrite" in l and ("drop" in l or "제외" in l or "action space" in l)]
    print(f"\n-- {os.path.basename(f)}")
    for h in hits[:6]:
        print("   " + h)
PY
echo "FINISHED $(date '+%F %H:%M:%S')" >> "$D/SUMMARY.txt"
