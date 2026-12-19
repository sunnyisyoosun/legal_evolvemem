# probes/ — one-off measurement scripts

Scripts that produced numbers recorded in `measurements/` or in PAPER.
They lived in a session scratchpad until 2026-12-14, which was wrong twice
over: nobody but the running agent could read them, and a scratchpad is
cleared on reboot — so `measurements/lever_interactions.json` pointed its
`_produced_by` at paths that were going to stop existing.

They are kept, not polished. Each one answers a question that was open on a
given day; the answer is in `measurements/` or PAPER, and the script is here
so the number can be re-derived rather than trusted.

| script | question | where the answer landed |
|---|---|---|
| `factor2x2.py` | Do two retrieval levers need each other? Generic 2×2 over two named lever groups at a named base. | `measurements/lever_interactions.json` (all three pairs) |
| `score_base.py` | One config under one measurement condition — path, tokenizer, `semantic_query`, corpus build, θ₀, arbitrary fields. Every COLIEE question of 2026-12-14 was a flag on this script. | `measurements/path_equivalence.json`, and the `ruled_out` list in `lever_interactions.json`'s open question |
| `engine_guard_test.py` | Does the token-cache rejection guard actually fire? | It did not: `_engine_of` never unwrapped the FAST_RESCORE memo, so every sidecar said `unknown`. Fixed in `legal_retriever.py`. |
| `percat_score.py`, `percat_splits.py`, `percat_canon.py` | Do per-category overrides transfer? | **CORRECTED 2026-12-14, RE-MEASURED ON ALL 29 CLASSES 2026-12-15.** This row read "they do not: val +0.0101 significant → test +0.0015 not significant". Those numbers do not reproduce from the per-class `best_config.json` files on disk and most likely came from `evolution_percat/LeCaRDv2_assembled.json`, whose base is `keyword_only` with `semantic_top_k: 0`, i.e. θ₀-era and older than the per-class runs (the reason `percat_score.py` refuses that file). The first correction still read only 11 of the 29 Axis-A classes: LeCaRD had NO per-class run and LEGAR had 1 of 8, killed at round 4 with no `best_config.json`, so LEGAR's "zero overrides" was a missing file rather than a measurement. With all 29 filled (`scripts/percat_fill.sh`) and re-decided: **LEGAR** keeps 4 of 8 and, unfiltered, clears the floor on all three folds (train +0.0118 / val +0.0121 / test +0.0062) — the only such case, and the bar COSTS performance there; **LeCaRDv2** keeps 3 of 8, all-query test +0.00455 (just over its 0.00436 floor) and the acted-upon slice +0.0197 CI95 [+0.0062,+0.0352], 2.2x the slice floor; **COLIEE** keeps 0 of 7 and, re-run on the de-duplicated corpus (2026-12-15), is NEGATIVE rather than zero without the bar: train −0.01897 and val −0.04097 both clear the floor below zero, test −0.00451, with class 4 alone at −0.18823 (the one class that picked `enable_chapter_filter`, a lever already measured negative in §5); the original corpus had read +0.00038, a "measured zero" produced mainly by inert overrides; **LeCaRD** keeps 0 of 4 and cannot be measured (class train 6–22, floors 0.0196–0.0375). Inert overrides — a parameter of a view θ₀ leaves off, Δ exactly 0, CI [0,0] — cover 409/576 train queries on LeCaRDv2 and, on the original COLIEE corpus, 903/1148 (79%); after de-duplication only 39/1148 (3%) stay inert, which is why the sign flipped. **The tree is `evolution_percat/{dataset}/{class}/{run_id}`** (dataset first since 2026-12-15: seven class names are shared between datasets, so class-first put two datasets' runs in one folder). `runs.percat_dirs` resolves it and REFUSES the old class-first layout out loud. COLIEE's original-corpus tree cannot be re-audited as it stands — the corpus under it changed — so both trees carry a `CORPUS.txt` that `percat_splits.py` checks and announces on mismatch. PAPER §9.8, `measurements/percat_admission.json`. |

Run them from the project root with
`PYTHONPATH=/home/yoosun/legal/SimpleMem/EvolveMem python3 probes/<script>`.

`score_base.py --tokenizer regex` and `engine_guard_test.py` deliberately
block the `spacy` import to force the fallback. `engine_guard_test.py` REWRITES the token cache
it tests, so running it leaves the cache built by whichever tokenizer it last
used — re-run it in `spacy` mode afterwards, or let the (now working) guard
rebuild on the next real measurement.
