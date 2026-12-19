# Separating the Human and the LLM Contribution in a Self-Evolving Loop for Legal Case Retrieval

> **Draft.** Every number traces to [RESULTS.md](RESULTS.md) (the lab
> notebook) and `measurements/`. This document rearranges that record into
> claim → evidence → refutation → limits; its section numbers deliberately do
> not match the notebook's chronological ones. Korean version:
> [PAPER.md](PAPER.md).

---

## Abstract

Putting an LLM proposer inside a configuration-search loop raises the score.
What is usually *not* measured is **which part of the system raised it.** On
legal case retrieval (four datasets, NDCG@30) we decompose that gain into
three tiers.

- **① What the human fixes** — which fields are proposable, their ranges, the
  cap on changes per round (*step cap*), and which document field is indexed.
  This **opens the path and simultaneously sets its ceiling.**
- **② The LLM proposer** — actually finding that path. On all three
  measurable datasets it beats the best control by **test +0.0153 / +0.0114 /
  +0.0059** (2.3–3.5× the noise floor of the respective fold).
- **The sampler (TPE vs. uniform)** — **irrelevant.** Under matched ranges the
  best control is a different arm on every dataset, and the three
  values differ by less than the noise floor.

One pair of numbers summarises it: on LeCaRDv2 train, of the loop's +0.0185,
**+0.0171 (92%) is a single hand-written "card"**, while the model's share —
choosing the value of the one slot that card deliberately leaves empty — is
**+0.0158** (the argmax of a 9-point sweep). Why those two numbers do not
contradict each other is the subject of §3.

Finally, **the proposer's contribution is not the size of the gain but the
reliability of reaching it.** Random search also jumps straight to the plateau
once it draws the card — but only 1–2 of 5 seeds ever draw it. The loop
arrives 5 of 5.

---

## 1. What is being measured — three tiers and their boundary

| Tier | Decides | Who |
|---|---|---|
| **①** | proposable field set, per-field ranges, step cap, indexed document field | human, fixed before the run |
| **②** | which fields to change to which values, each round | LLM, one call per round |
| sampler | the algorithm, when it replaces ② | (controls only) |

The boundary matters. The sentence "the loop gained +0.018" bundles ① and ②
into one quantity. Our method is to **hold ① fixed and substitute only ②** —
putting uniform sampling, TPE, and uncapped TPE where the LLM was.

---

## 2. Setup

**Four datasets and their label density.** This has to come first; §6 explains
why — the same metric measures different things in the four places.

| | queries (train/val/test) | median \|gold\| | exactly 1 gold | θ₀ (train) |
|---|---|---|---|---|
| LeCaRD | 79 / 8 / 20 | 29 | 0 | 0.6637 |
| LeCaRDv2 | 576 / 64 / 160 | 30 | 1 | 0.3885 |
| COLIEE | 1,148 / 127 / 398 | 3 | 252 | 0.2413 |
| LEGAR_stricter | 4,228 / 414 / 1,161 | **1** | **2,631 (62%)** | 0.0516 |

The top two are **"rank ~30 relevant documents"**; the bottom two are **"find
1–3 needles."** θ₀ is `weak_config` (a shallow, BM25-centred setting) and is
the denominator of every Δ reported here.

**Models used.** Four places use different models, and collapsing them into
one name makes the work unreproducible.

| Place | Model / implementation | Notes |
|---|---|---|
| **BM25 view** | `rank_bm25.BM25Okapi` formula (k1=1.5, b=0.75, ε=0.25) | Per-language tokenisers: zh `jieba`, ko `mecab`, en `spaCy`. The code **refuses to run** on a fallback tokeniser (§9.3) |
| **semantic view** | `BAAI/bge-m3` (sentence-transformers, 1024-dim, L2-normalised) | No prefixes — bge-m3 uses neither `query:` nor `passage:` |
| **② proposer** | `openai/gpt-oss-120b` (OpenRouter) | One call per round. The substitution experiment uses `anthropic/claude-haiku-5.5` (§4.5) |
| **query-rewrite author** | `anthropic/claude-haiku-5.5` | Generated offline and cached. One call per query |

The proposer's stamp is the name **requested**. In practice the same
`gpt-oss-120b` was served by two providers, `AkashML` and `Google`, so the
response's own `model` and `provider` are captured separately. The 12
reranking models are all negative and are reported in §9.1.

**Decision rule.** A setting counts as a gain only if it clears three gates:

1. **bootstrap CI95 lower bound > 0** on the per-query paired difference;
2. above the **noise floor**, scaled to that fold's n;
3. endpoint above θ₀.

The floor is measured per dataset (median CI95 half-width over 11-12 config
pairs on the same corpus). Test floors are 0.00436 / 0.00470 / 0.00210 /
0.02053 — COLIEE's is re-derived on the deduplicated corpus (§9.6); the other
three are unchanged.
The notation `(k/5)` means k of 5 replicates cleared gates 1 and 2 together.

**Protocol.**

```
evolve on train (at most 7 rounds) → select a round → read test once
```

Selection uses **cross-validation inside train** — train CI lower bound > 0
**and** ≥4 of 5 subfolds positive, then maximum train Δ. §8 explains why val
is not used to select (its floor cannot resolve the differences being ranked).
Replicates that accept nothing count as **Δ=0**, not as missing data.

The budget is **at most** 7 rounds: after five consecutive rejections the
engine stops on convergence. Of the four datasets **only LeCaRD** reaches that
criterion, finishing at 5 rounds — which is a result, not a shortfall (§6).

---

## 3. Where the gain comes from — one card is 92% of it

On LeCaRDv2 train we compared the accepted setting of each of 5 replicates
against θ₀. Each replicate changed 5–6 fields, and **not one field moves the
score on its own.**

| field | alone | leave-one-out loss |
|---|---|---|
| `fusion_mode` | +0.0000 | **+0.0185** |
| `semantic_top_k` | +0.0000 | **+0.0173** |
| `weight_semantic` | +0.0000 | +0.0059 |
| `enable_entity_swap` | +0.0000 | +0.0021 |
| `keyword_top_k` | +0.0000 | +0.0005 |
| `per_category_overrides` | +0.0000 | −0.0002 |

The first three are exactly the field set of a human-written card,
`semantic_needs_score_fusion`. **The card alone gives +0.0171**
CI[+0.0118, +0.0221] — **92%** of the loop's +0.0185. What the loop adds
outside the card is +0.0014, below the floor (0.0023).

The table above is **one of the five replicates** (`20261203_14:54`,
round 5). Decomposing all five the same way, the card's share is
**73% / 76% / 81% / 92%**, and the fifth (`20261203_14:23`) never moved
`weight_semantic` at all, so only two of the card's three fields are set and
those two give +0.0013. On the means it is card +0.0128 against loop +0.0189
(68%). **92% is the maximum and 73% is the lower bound** — the card does its
share only in a replicate where the slot it leaves empty got filled, which is
also the point of the sweep below.

**The three fields are irreducible.** Drop `fusion_mode`: +0.0000. Drop
`semantic_top_k`: +0.0000. Drop `weight_semantic`: +0.0013. No pair reaches
the floor, and **the step cap is 2** — so without the card the setting is
**structurally unreachable.** That is the argument for calling the card ①.

**②'s share is measured too.** The card deliberately leaves
`weight_semantic` unset ("the right value is a property of the corpus"). With
the path fixed we swept 9 points:

```
1.00  +0.0013      0.60  +0.0128*     0.30  +0.0164*
0.80  +0.0083*     0.50  +0.0152*     0.20  +0.0140*
0.70  +0.0100*     0.40  +0.0171*     0.10  +0.0096*
```

The curve is unimodal, **0.40 is the peak, and the model chose it**
(+0.0158). The library default of 1.0 — the value nobody picks — is the worst
non-trivial point.

92% and +0.0158 are not in conflict. **The card says which three fields must
move together and leaves one slot inside it empty.** The first number answers
"who supplied the structure"; the second answers "who filled the slot."

**There are no further cards to write in ② space.** We ran every 2×2 over
eight fields (8 singles + 28 pairs). All 8 singles and 25 of the pairs are
exactly +0.0000 — because θ₀ is `keyword_only`, the other three views **never
run at all**. Only three pairs move, all of them containing `fusion_mode`, and **all
three are negative**: at the depth 100 θ₀ gives every view, they are
−0.0036 / −0.0059 / −0.0060. One of them, `fusion_mode+semantic_top_k`,
turns positive at +0.0013 when the depth is raised to 200 — still below the
floor (0.0023). **At no depth does a
single pair reach it.**

---

## 4. Controls — replacing ② with something that is not an LLM

Four arms, matched on choice set, budget, decision rule, **and range**.

| arm | step cap | who picks ② |
|---|---|---|
| **loop** | yes (2 fields) | **LLM** (`gpt-oss-120b`) |
| random | yes (a card, or 1–2 fields) | uniform sampling |
| TPE (capped) | yes (same as random) | TPE (Optuna) |
| TPE (uncapped) | no (11 fields at once) | TPE |

Letting the controls use the card matters. Forbidding it would make the
comparison a tautology (the card is 3 fields; the step cap is 2). We set the
card-draw probability to 1/3, **more generous** than the model's measured rate
(30 of 225 rounds, 13%).

### 4.1 Fairness was broken once, and fixing it widened the gap

In the first measurement **the ranges were not matched.** The loop's four
depth fields are clamped to (0, 200), while the controls sampled the declared
range (0, 2000) — **the controls searched a 10× wider space.** And they used
it: **1–5 of 5** of each control's finally-selected settings lay outside the
loop's cage. We re-ran all three controls at the loop's range (9 cells ×
5 replicates).

| | gap, wide ranges | gap, matched | change |
|---|---|---|---|
| **LeCaRDv2** | +0.0092 (2.1× floor) | **+0.0153 (3.5×)** | **+0.0061** |
| **COLIEE** | +0.0099 (2.0×) | **+0.0114 (2.3×)** | +0.0015 |
| **LEGAR** | +0.0058 (2.8×) | **+0.0059 (2.8×)** | +0.0001 |

**All three rows are the original corpus.** Isolating the effect of range
alignment requires the corpus to be held fixed, so COLIEE's deduplication is not
mixed in here. Running the same calculation on the deduplicated corpus gives
COLIEE a gap of **+0.0111 (2.4× its 0.00470 floor)**, effectively the same as the
aligned original (+0.0114, 2.3×) — **changing the corpus does not move ②'s
share** (§4.2, §9.6).

**On LeCaRDv2 more than half of the controls' gain came from depth > 200** —
random +0.0090 → +0.0034 and TPE (capped) +0.0106 → +0.0018, with acceptances
falling 3/5 → 1/5. The earlier numbers therefore **understated** ②'s share.

After matching, the "outside the loop's cage" count is 0/5 for every arm — the
table reports that the fix took effect.

**This table's bar is conservative, and the cost is not hidden.** Applied per class, the same acceptance rule **costs performance** on LEGAR — the per-category assembly clears the floor at test +0.00615 without the bar and falls to +0.00530 with a CI touching zero once it is applied, because classes that are individually underpowered but collectively contributing get filtered out (§9.8). We report the rigorous number as the headline in both places and record here and in §9.8 that the choice is not free.

### 4.2 Matched table (test Δ)

**LeCaRDv2** (floor 0.00436)

| arm | accepted | train Δ | **test Δ** | σ | **test Δ ▸bool** |
|---|---|---|---|---|---|
| **loop** | 5 | +0.0189 (5/5) | **+0.0198** (5/5) | 0.0022 | — (unaffected) |
| random | 1 | +0.0030 (1/5) | +0.0034 (1/5) | 0.0076 | +0.0034 (1/5) |
| TPE (capped) | 1 | +0.0017 (1/5) | +0.0018 (1/5) | 0.0041 | +0.0018 (1/5) |
| TPE (uncapped) | 2 | +0.0039 (2/5) | +0.0045 (1/5) | 0.0066 | +0.0000 (0/5) |

**COLIEE** (0.00470) — **these nine cells were re-run on the deduplicated
corpus** (§9.6). Its corpus differs from the other three blocks', so numbers
must not be carried between them. There is no `▸bool` column here: the boolean
defect is fixed in the code, and reproducing the pre-fix condition would mean
re-introducing the bug — that is staging, not measuring. All four arms are
therefore the single **aligned + boolean-fixed** condition, and the column to
compare against is the original corpus's `▸bool`.

| arm | accepted | train Δ | **test Δ** | σ | original corpus ▸bool |
|---|---|---|---|---|---|
| **loop** | 5 | +0.0133 (5/5) | **+0.0191** (5/5) | 0.0033 | +0.0128 (2/5) |
| random | 0 | +0.0000 (0/5) | +0.0000 (0/5) | — | +0.0049 (2/5) |
| TPE (capped) | 1 | +0.0011 (1/5) | +0.0012 (1/5) | 0.0027 | +0.0014 (1/5) |
| TPE (uncapped) | 2 | +0.0038 (2/5) | **+0.0080** (2/5) | 0.0109 | +0.0014 (0/5) |

**Deduplication moved three arms in different directions.** The loop goes from
2/5 to **5/5** significant on test and its σ falls from 0.0084 to 0.0033 — the
**drop in spread matters more than the rise in effect**. Random moves the other
way, from +0.0049 (2/5) to flat zero, and TPE (capped) is unchanged to four
decimals. TPE (uncapped) rises from 0/5 to 2/5 — with σ 0.0109 above its mean of
0.0080, that is not "it works now" but **2 of 5 positive and 3 of 5 exactly
zero**. Whether the original 0/5 was luck or was caused by the duplicates cannot
be told apart from five replicates. All this table can say is that **the
duplicate documents added noise for the controls and less of it for the loop**;
why, we did not measure.

**LEGAR** (0.00210)

| arm | accepted | train Δ | **test Δ** | σ | **test Δ ▸bool** |
|---|---|---|---|---|---|
| **loop** | 5 | +0.0141 (5/5) | **+0.0066** (3/5) | 0.0028 | — (unaffected) |
| random | 5 | +0.0115 (5/5) | +0.0007 (0/5) | 0.0012 | +0.0009 (0/5) |
| TPE (capped) | 5 | +0.0111 (5/5) | −0.0010 (0/5) | 0.0005 | +0.0003 (0/5) |
| TPE (uncapped) | 5 | +0.0077 (5/5) | −0.0019 (0/5) | 0.0029 | +0.0015 (0/5) |

**LeCaRD** (0.02053) — this fold (n=20) **adjudicates no arm at all.** Loop
0/5; random (matched) 0/5.

### 4.2a A second fairness defect — booleans were closed to the controls only

**There was a second defect of the same kind as §4.1's range mismatch.**
`random_search.sample_value` and both optuna `suggest`s identified booleans with
`_FIELD_TYPE.get(field) is bool`. Under `from __future__ import annotations` the
annotation is the **source text** `'bool'`, so that test **never once matched**.
Fourteen boolean fields were outside the controls' search space, while the loop
could propose the same fields through the LLM. Fixed on 2026-12-10 as
`measurement.is_bool_field`, and **six arms x four datasets x five replicates =
120 runs were re-run** (the `▸bool` column above; the full table is in
`measurements/control_arms.md`). Unlike §4.1, this fix moved **against us.**

```
22 paired cells (test Δ)      before +0.0017    after +0.0028
significant replicates (/110) before 10         after 16
cell direction               13 up, 3 down, 6 identical
```

The three largest changes:

- **All four negative LEGAR cells became positive.** The two TPE arms' −0.0010 /
  −0.0019 became +0.0003 / +0.0015. §4.3's "both TPE arms go negative" is
  **true only in the pre-fix condition** — after the fix they are not negative,
  though test significance is still 0/5.
- **LEGAR's `TPE (uncapped)` became significant at +0.0056 (2/5)** in the
  unmatched-range condition (−0.0002, 0/5 before). Its gap to the loop's
  +0.0066 (3/5) narrows to **+0.0010** — the closest a control comes to the loop
  on any of the four datasets.
- **COLIEE's `random (matched)` rose from 0/5 to +0.0049 (2/5).**

**The conclusion still does not flip.** Under matched ranges the strongest
control cell is LeCaRDv2 `TPE (capped)` at +0.0018 (1/5) against the loop's
+0.0198 (5/5). But **the gap narrowed, and on LEGAR it nearly closed.** This
subsection exists so that fact is not erased from the table: neither condition
is a wrong measurement, and what changed is **the controls' search space, not
the loop** — the loop does not use this code path, which is why it has no
`▸bool` entry.

**A hole this exposed**: the pre-fix table had **two empty cells — LeCaRD's
`TPE (capped) matched` and `TPE (uncapped) matched`.** The re-run fills them
(+0.0015 0/5 and +0.0000 0/5 — LeCaRD's test floor of 0.02053 adjudicates
neither anyway).

### 4.3 The controls overfit train — LEGAR

On LEGAR all three controls are **significant on train** (random +0.0115, 5/5)
and **significant on none of test** (0/5); both TPE arms go **negative**
(pre-fix condition — read with §4.2a: under `▸bool` all three are positive, and
test significance is still 0/5). Only the loop transfers (+0.0141 → +0.0066, 47%). What the wider range bought was
also train-only — which is why LEGAR's change in §4.1 is +0.0001.

**Do not read the controls' means as "small but positive."** No replicate is
significant — with one exception under `▸bool`: the unmatched-range
`TPE (uncapped)` at +0.0056 (2/5). That one cell does transfer.

### 4.4 The sampler is irrelevant

Under matched ranges the best control is a **different arm on each dataset** —
LeCaRDv2 `TPE (uncapped)` (+0.0045), COLIEE `TPE (capped)` (+0.0014), LEGAR
`random` (+0.0007). All three are within 1× the floor, and so are the
differences between them. **Which sampler "wins" is noise.** ②'s advantage
comes from the proposer, not from the search algorithm.

### 4.5 Mechanism — reliability, not magnitude

```
LeCaRDv2 random, best train Δ per seed (wide):  +0.0184  +0.0183  +0.0000  +0.0111  +0.0000
COLIEE   random, best train Δ per seed (wide):  +0.0165  +0.0114  +0.0000  +0.0000  +0.0000
```

Random **jumps straight to the plateau once it draws the card** (LeCaRDv2 seed
1 hits +0.0184 at `round_0`, then has all 6 remaining rounds rejected). That
is unsurprising: the card is the path and random can draw it. **But both
datasets show 2/5** — and matching the ranges reduces that to 1/5. The
remaining seeds spend the whole budget and stay at θ₀.

This does not contradict "changing the proposer **model** changes little."
Under identical conditions `claude-haiku-5.5` gives test +0.0187 (5/5) against
+0.0197 (5/5) — a difference of 0.0010, smaller than either σ — and on LeCaRD
haiku is also 0/5. **Swapping the model changes little; removing it changes a
lot.** The capability threshold is low, and below it nothing works.

---

## 5. ① sets the ceiling — three pieces of evidence

### 5.1 Step cap and range act multiplicatively

Uncapped TPE draws 11 fields at once and was **negative on all 35 trials** on
LeCaRDv2 (best −0.0007). Sampling 11 dimensions at once from the declared
ranges almost always yields a broken setting (`structured_only` + weight 7.3 +
depth 1800), and 7 trials cannot explore that space.

**Yet narrowing the range revives that arm**: 0/5 → **2/5 accepted, +0.0000 →
+0.0045** — making it the best *matched* control on LeCaRDv2. The cause of the
drowning was not `11 dimensions` alone but **11 dimensions × a 10× range.**

So **step cap and range are not two independent ①s but a product** — narrowing
either one makes the other survivable. **The step cap is not a handicap but a
prior:** it ties search to the neighbourhood of a working configuration.

### 5.2 The same clamp cages the answer on one dataset

On LeCaRD the loop is 0/5. The controls, with the range left open, cleared the
train floor — and **both settings are ones the loop cannot even propose**:

| arm | selected setting | train | val | test |
|---|---|---|---|---|
| random | `semantic_top_k=`**1242**, `rrf`, `weight_semantic=0.357` | **+0.0194** | **+0.0504** | +0.0085 |
| TPE (capped) | `semantic_top_k=`**1769**, `rrf`, `weight_semantic=0.089` | **+0.0172** | +0.0175 | +0.0068 |

Both are **the card**, at 6–9× the loop's depth ceiling. Re-run inside the
same cage, random is **0/5 — identical to the loop.**

**On LeCaRD something above the train floor genuinely exists, and what hides
it is neither task difficulty nor fold size but the (0, 200) clamp we chose as
①.** The same clamp that keeps search alive on three datasets (§5.1) cages the
answer here. (Neither setting clears test — that fold adjudicates nothing.)

### 5.3 The indexed document field (`doc_field`) is also ①, and its choice bounds ②

What happens if we index the facts section (`Fact`) instead of the full
document (`all`)? We measured θ₀ and the plateau setting under both indexes
and looked at **how the gap between them changes** (train).

| | gap @all | gap @Fact | change | CI95 | floor |
|---|---|---|---|---|---|
| LeCaRD | +0.0059 | +0.0165 | **+0.0106 ✻** | [+0.0004, +0.0211] | 0.0103 |
| LeCaRDv2 | +0.0207 | +0.0214 | +0.0007 | [−0.0036, +0.0050] | 0.0023 |
| COLIEE | +0.0156 | +0.0006 | **−0.0150 ✻** | [−0.0233, −0.0064] | 0.0029 |
| LEGAR | +0.0176 | +0.0151 | −0.0024 | [−0.0057, +0.0009] | 0.0011 |

**On LeCaRDv2 the two add.** The change is below the floor, so the loop's gain
is not a term that was compensating for a bad index:

```
θ₀ 0.3885  →  Fact (①) +0.0139  →  loop (②) +0.0207  →  0.4237
```

0.4237 is the best train figure in this project, and **the first time anything
has added to the loop's gain.**

**COLIEE goes the other way.** The gap collapses from +0.0156 to +0.0006
(significant). `Fact` damages that corpus (θ₀ 0.2413 → 0.1839), so the room
the loop could climb disappears with it — **a wrong ① erases ②.**

The sign tracks **whether θ₀ rises or falls under `Fact`** (LeCaRD +0.0046 and
LeCaRDv2 +0.0139 vs. COLIEE −0.0574 and LEGAR −0.0153). **No single global
recommendation follows.**

> **Read with care.** LeCaRD's +0.0106 belongs to **the card, not the loop.**
> That dataset accepts 0/5, so its "plateau" is not a round the loop reached
> but `θ₀ + card`, a setting we *constructed*; the other three are rounds the
> loop actually reached. So this row says the same thing as §5.2 — the room
> for the card is there, and what cannot get to it is ②.

---

## 6. Transfer — four datasets give four different answers

| | rounds | accepted | θ₀ (train) | train Δ | θ₀ (test) | test Δ | transfer |
|---|---|---|---|---|---|---|---|
| **LeCaRDv2** | 7 | 5/5 | 0.3885 | +0.0189 (5/5) | 0.3772 | **+0.0198** (5/5) | **105%** |
| **COLIEE** ▸dedup | 7 | 5/5 | 0.2494 | +0.0133 (5/5) | 0.2660 | **+0.0191** (5/5) | **144%** |
| **LEGAR** | 7 | 5/5 | 0.0516 | +0.0141 (5/5) | 0.0598 | +0.0066 (3/5) | **47%** |
| **LeCaRD** | **5** | 0/5 | 0.6637 | +0.0000 | 0.6179 | +0.0000 | — |

θ₀ is printed beside each Δ because a Δ alone cannot be read: LEGAR's
+0.0066 is **11%** above a θ₀ of 0.0598, and the same size is **1%** on
LeCaRD (θ₀ 0.6637). The four θ₀ span 0.05 to 0.66 (§2, label density), so
reading one Δ against another down the column requires the denominator to
be visible.

- **LeCaRDv2 — transfer holds.** test σ 0.0023, absolute 0.3772 → 0.3969; even
  the most conservative replicate has test CI95 [+0.0079, +0.0274]. All five
  replicates **converge on the same point** (`fusion_mode=rrf` 5/5,
  `semantic_top_k=200` 5/5).
- **COLIEE — deleting the duplicates made it stable.** On the original corpus
  test σ 0.0084 was the size of the effect (+0.0128), and we wrote that each
  replicate found something different. After deduplication σ is 0.0033, the
  effect is +0.0191, and test significance is **5/5** (§4.2, §9.6). **Part of
  the instability was the corpus, not the loop** — though whether dedup is what
  shrank σ, or whether five replicates on that corpus happened to agree, cannot
  be told apart from five replicates.
- **LEGAR — finds it, but only half transfers** (47%).
- **LeCaRD — finds nothing and stops itself.** Every proposed setting scored
  −0.05 to −0.14.

**LeCaRD's 5 rounds are not a shortfall in budget.** All five replicates end
round 4 at four consecutive rejections; round 5 is rejected, reaching the
convergence criterion (5), and the loop halts. The other three never exceed
three consecutive rejections and so spend the full budget. Round 5's scores
survive only in the logs (the engine's convergence branch writes no record for
the round it stops on) and **all five are at or below θ₀** — 0.6510 / 0.6555 /
0.6637 / 0.6485 / 0.6155. The lost round **confirms** the Δ=0 conclusion
rather than threatening it.

**COLIEE and LEGAR have a higher θ₀ on test than on train** (an easier fold).
Transfer shrinking under that condition points to the setting having fitted
properties of the train fold.

---

## 7. Name the denominator — not "improves" but "arrives"

Every Δ above is measured against **θ₀**. A hand-written setting (`FUSED`:
rrf + depth 100 + swap) scores 0.4058 on LeCaRDv2 train; what the loop found
scores **0.4065** — a difference of +0.0007, below the floor (0.0023).

**The loop rediscovers the place we had already written down by hand.** So this
result is not "it improves the score" but **"it arrives at what a human did,
without the human."** As a labour-cost claim that is a success; as a
performance claim it is unusable.

**Cost.** One run over four datasets takes about 4 hours wall-clock, about
8.1 single-process hours, and 130 diagnosis LLM calls. The dominant term is
not computation but **LLM latency and index construction**: scoring LeCaRDv2's
576 train queries takes ~10 s warm, so 7 rounds of scoring is ~70 s, yet a
replicate took 7 minutes. On the human side `measurements/` holds **968 cells**,
228 of which are the reranking search that this paper reports as negative (a
cell is a leaf carrying a delta, excluding the per-round `diag_audit`; the
gate counts them and checks the manuscript — adding a generator moves this
number).
**This comparison is tilted toward the loop** — the card the loop reached is
one a human wrote while holding a 2×2, and that 2×2 is among those 968 cells.

---

## 8. The resolution the measurement demands — val cannot rank rounds

Selection has to resolve differences of 0.005–0.02 between rounds. The val
floors on this benchmark are **0.0069 (n=64) / 0.0086 (n=127) / 0.0035
(n=414) / 0.0325 (n=8)** — **three of four cannot do the job they were given.**

Moving from val-maximising (`maxval`) to cross-validation inside train:

```
             maxval test            cv test                 cv train
LeCaRDv2     +0.0197 σ0.0022 5/5    +0.0198 σ0.0022 5/5     +0.0189 5/5
COLIEE       +0.0094 σ0.0081 1/5    +0.0128 σ0.0084 2/5     +0.0100 4/5
LEGAR        +0.0058          2/5   +0.0066 σ0.0028 3/5     +0.0141 5/5
```

**The rule changes the outcome in exactly one place, COLIEE** — which is the
only dataset where there is something to choose. The round `maxval` picked by
maximising val (+0.0176) had train +0.0003 and **test −0.0019**. CV discarded
it, selected a round consistent across train subfolds, and got test +0.0117 —
while rejecting one replicate **entirely**, and still averaging higher.

On LeCaRDv2 test does not move and **only val** falls, +0.0202 → +0.0193.
`maxval` maximises val, so val looking good was guaranteed: **test unchanged
while val drops is the signature of selection bias.**

**Val is 0/5 under both rules.** `maxval`'s val mean is higher (+0.0147 vs.
+0.0114) and neither is significant — **`maxval` was maximising a quantity
that cannot discriminate.**

**The same resolution limit appeared three times**: round selection (above),
recipe admission (dev 28/106/236/854), and the RRF-k test (n=398 with α/6). On
this benchmark **the binding constraint is not ideas but fold size.**

Recipe admission shows it most clearly. Of the recipes the LLM proposed, two
were admitted on LEGAR, and **both bundle "turn on the semantic view" with "change
the fusion"** — independently rediscovering the dependency of the
hand-written card. The other three datasets admitted zero, and not because the
proposals were worse:

```
           dev   dev floor   admitted   best proposal
LeCaRD      28    0.01735        0        +0.0000
LeCaRDv2   106    0.00536        0        +0.0085
COLIEE     236    0.00611        0        +0.0134   <- larger than either admitted one
LEGAR      854    0.00245        2        +0.0112
```

**What was bundled was not an effect but a fold.**

**This table compares the four datasets under one condition (the 20% dev
holdout); only COLIEE's floor moved after de-duplication, 0.00631 → 0.00611,
and the verdict is unchanged.** Re-running the same procedure on the
de-duplicated corpus — 8 proposals, now under `--admit-on cv`, the **stricter
present-day bar** — still admits **none**, with a best proposal of **+0.0036**,
smaller than before (`measurements/learned_recipes_COLIEE_dedup.json`). There is
no cell-for-cell comparison to be had: `learn_recipes` calls the diagnosis LLM,
so re-running is the same PROCEDURE rather than a re-scoring of the same
proposals, and the proposals differ every time. What can be compared is the
verdict, and the verdict holds.

---

## 9. Negative results

### 9.1 Reranking did not work (11 configurations)

The final system uses no reranker. Since the GPU time spent there is half of
the human-side cost (§7), we record why it is not used.

At `α=1` (discard the fusion order and let the reranker decide), **all 11
configurations are negative on a clean fold** — four base models
(`BAAI/bge-reranker-v2-m3` ×4, `hfl/chinese-roberta-wwm-ext-large` ×3,
`Qwen/Qwen3-Reranker` 0.6B ×2 and 4B ×1, `openai/gpt-oss-120b` listwise ×1).
Per-configuration numbers are in `measurements/rerank_lifts.json`.

Exactly one of the 33 cells came out positive — hard negatives at epoch 3,
depth 30, +0.0075, CI95 [+0.0027, +0.0127] — and it was **scored on the fold
it was trained on**, so it counts as 0
(`zero_reason: trained-on-this-fold`).

We measured down to the mechanism, which matters more than the list.

- **The intruders are genuinely irrelevant.** 22 of our top 30 are unlabelled
  documents, and charge-agreement is 0.9213 for gold, 0.7373 for intruders and
  0.7111 for a random control — intruders sit with the control. **This is not
  missing judgments.**
- **It is a scale failure, but fixing the scale does not help.** Among labelled
  candidates the reranker orders *better* than fusion (NDCG 0.9282 vs.
  0.9139). Retrained with an order-only loss (ListNet) it was still rejected
  on every clean fold. (These four mechanism figures — the three charge-match
  rates and NDCG 0.9282 — come from a one-off analysis in
  [JOURNAL.md](JOURNAL.md) §59 and have no generator. Since we do not ship a
  reranker, they were not re-measured.)
- **Not length, not fields.** At 12,000 characters and 8,192 tokens: −0.0285.
  Adding the `Result` field makes it **worse** (−0.0349).
- **The oracle headroom is still large** (+0.0939@30 / +0.3286@200 — §9.2,
  `headroom.py`). **What is closed is "these models," not "reranking."**

### 9.2 Rank arithmetic cannot extract the gold outside the pool

On LeCaRDv2 train, under the fused setting §9.1's reranking used (NDCG@30
0.4059), recall@30 is **37.9%** and recall@200 is **65.6%** — **27.7 pp of
the gold sits between rank 30 and rank 200.** To lift it we varied RRF's k. Raising k hurts all four
datasets and lowers recall@30 as well. Lowering k helps only COLIEE and fails
Bonferroni correction (α/6).

The oracle decomposition is **order +0.0939 (@30) / depth +0.3286 (@200) /
retrieval failure 0.0991** — depth is **3.5×** order, and 2.5 gold documents
per query (out of 27.9) are unreachable even at depth 2000. Most of the headroom is in "depth," and the two instruments for
reaching it — reranking (9.1) and rank arithmetic (9.2) — are both closed.

### 9.3 Our own refuted hypotheses

| hypothesis | measurement |
|---|---|
| BM25 `b` is the most promising knob | the default is optimal |
| fixing the prompt unblocks ② | +0.0024, below floor |
| the admission bar would reject our own card | it passes at k=8 |
| filtering before slicing differs from slicing first | the operations commute (the gate failed on its own false premise) |
| `max_context=100` makes depth inert | unjudgeable at θ₀, and NDCG@30 cannot judge it at all |
| query length predicts failure | r = −0.012 |
| a taxonomy too strict as a gate is still useful as a prior | refuted — off > soft 0.8 on all four datasets (§9.7) |
| uncapped TPE faces an easier problem | it faces a harder one — though range and cap act as a product (§5.1). Mechanism in §9.7: it steps on a trap in the range 7 times in 26 |
| NDCG@30 cannot be compared across datasets | it can, once pool and formula are matched (§10) |
| party-strip is why query rewriting is rarely selected | refuted — both are on in 5/5 COLIEE replicates (§9.4) |
| fixing the card's trigger bug changes performance | the bug was real and is fixed, but no effect was measured (§9.4) |
| the two re-scoring paths differ by floating-point precision | refuted — float32 and float64 disagree **equally**; it is order, not error (§9.6) |
| the two paths differ because one runs on a GPU | refuted — GPU float64 also matches CPU float64 on only 1/60 (§9.6) |
| COLIEE differs because its near-ties are denser | refuted — the boundary score gap is 1.0–1.6e-4 on all four corpora (§9.6) |
| deduplicating COLIEE lowers its score | refuted — it **raises** it: θ₀ +0.0081, base +0.0073 (§9.6) |

### 9.4 The query-rewrite lever — two numbers, two estimands, no decomposition

The lever is implemented as `strip_normalize`, the only rule in the third recipe
type (Rule). An LLM rewrites each fact pattern offline into a query that keeps
the conduct and the legal issue and drops the incidental half — parties,
addresses, amounts — and the rewrite is cached and fused with the original by RRF.

**Two things were measured, and they answer different questions.**

```
the whole loop (COLIEE, 5 seeds, cv selection, 7 rounds)
   train +0.0147 s0.0015  5/5 significant   floor 0.00286
   val   +0.0105 s0.0059  0/5 significant   floor 0.00860 (n=127)
   test  +0.0193 s0.0017  5/5 significant   floor 0.00486

the lever alone (one field flipped at a fixed base)
   COLIEE   +0.0064  CI95 [+0.0032, +0.0098]  admitted   (de-duplicated corpus, §9.6)
   LeCaRDv2 +0.0051  CI95 [-0.0006, +0.0106]  refused (CI)
   LeCaRD   -0.0205  CI95 [-0.0433, +0.0010]  refused (CI, size)
```

The first is a **bundle** of what seven rounds changed: party-strip,
`structured_top_k`, `keyword_top_k` and the fusion weights moved alongside the
rewrite. The second flips one field at the fixed base recorded in
`measured_from`.

**We do not write "x% of the bundle is the rewrite."** The card-share
decomposition in §3 (92%) was possible because a card fixes IN ADVANCE which
fields move together. Here there is no such structure. The remaining option is
an ablation at the final config the loop reached — but that config's other
fields were **selected with the rewrite on**. Turning one field off there
charges the rewrite with every loss the other fields no longer compensate for
(over-attribution); if instead another field has already taken over its role,
the number comes out too small. **Not knowing the direction in advance is why
this design is not used.** The final config also differs by seed (round_3 to
round_6). The interaction that a fixed-base 2×2 CAN decompose is already
measured (rewrite x party-strip: LeCaRDv2 −0.0056 CI[−0.0083, −0.0029];
independent on COLIEE and LEGAR).

**Why only two corpora admit it — query length.** The rewrite's premise is
that BM25 spends its weight on the incidental half of a **long narrative**:
names, addresses, plate numbers, amounts. Where the query is already short,
there is no incidental mass to strip. Train query lengths and what the rewrite
leaves (`query_length` in `measurements/rule_lifts.json`):

| | query chars (median) | after rewrite | compression | rule verdict |
|---|---|---|---|---|
| **COLIEE** | 9485 | 1032 | 0.11 | admitted (+0.64 pp) |
| **LEGAR** | 2137 | 425 | 0.20 | admitted (+0.58 pp) |
| LeCaRD | 373 | 157 | 0.42 | refused (CI, size) |
| LeCaRDv2 | 369 | 147 | 0.40 | refused (CI) |

**The two admitted corpora are long and the two refused ones are short.**
LeCaRDv2's queries are 1/26 of COLIEE's. With n=4 this is not proof, and it is
confounded with fold size (LeCaRD n=79), but the split says that the obvious
next experiment — "regenerate the cache with a stronger writer and LeCaRDv2 will
pass" — **aims at the wrong variable**. The variable suspected first, prompt
truncation, is dead by measurement: `MAX_CHARS` cuts **0** of LeCaRDv2's 576
queries. Inverted, truncation does bite on the two admitted corpora (COLIEE
434/1148, LEGAR 309/4228) — the rule passes while seeing only a query's first
12000 characters.

**Where the lever is selected and where it is forbidden is decided by the
rule's CI.** On COLIEE `strip_normalize` is admitted, stays in the action space,
and 5/5 replicates keep `enable_query_rewrite` in the final incumbent. On
LeCaRDv2 that rule's CI includes zero, so it is refused, and the field is
**removed from the action space before any proposal — and the card is removed
with it**: across 5 seeds x 7 rounds = 35 rounds the rewrite was never on, and
the log states why ("every measured rule was refused on this dataset").
**Not offering a refused rule is a design decision, and it is distinguished from
unmeasured** (§1: "tried and failed" and "never exercised" must not look alike).

**There was a bug on the card side, and fixing it had no measured effect.**
`query_rewrite_append_once`'s trigger also required `not enable_entity_swap`.
The moment elitism carries a config with party-strip on, that card becomes
permanently unreachable — 191 of 457 recorded rounds were in that state. Any
trigger that reads another lever's state dies the same way;
`entity_swap_shallow` had already been fixed for this reason. With the clause
removed, the card fired in **1 of 5** COLIEE seeds (and in that round party-strip
was indeed on — the state the removed clause had blocked), while the other four
seeds enabled the field through a direct LLM proposal, with no card. That one
seed's best (0.2548) sits inside the rest of the distribution (0.2531–0.2562).
**So the defensible claim is that the card pool is now correct; "the fix changed
performance" is not supported by this data.**

### 9.5 Most of party-strip's gain was **one scalar nobody chose**

Party-strip (`enable_entity_swap`) deletes party names from the query, searches
**separately** with the stripped query, and fuses the result.
`recipe_lifts.json` credits the card with +3.12 pp on LeCaRD and +0.91 pp on
LeCaRDv2. But θ₀ ships `weight_semantic = 1.0` — **a value nobody chose**, and
every tuned config comes down to about 0.3. Party-strip adds a **keyword** view,
so diluting an over-weighted semantic view comes along as a side effect. The two
levers may be two routes to the same correction.

With θ₀'s fusion and depth as the base (`rrf`, `semantic_top_k=100`) and
**`weight_semantic` itself raised to a factor**, the 2×2 was run on all four
datasets (`measurements/lever_interactions.json`,
`swap_x_w_sem_lower@t0_rrf_sem100`).

| | party-strip @ w_sem **1.0** | party-strip @ w_sem **0.3** | interaction |
|---|---|---|---|
| **LeCaRD** | **+8.57 pp** ✓ | +0.57 pp ✗ | **−8.00 pp** |
| **LeCaRDv2** | **+1.55 pp** ✓ | +0.21 pp ✗ | **−1.34 pp** |
| **COLIEE** | **+0.55 pp** ✓ | −0.03 pp ✗ | **−0.58 pp** |
| **LEGAR** | −0.03 pp ✗ | +0.02 pp ✗ | +0.05 pp (under floor) |

✓ = CI95 lower bound > 0 **and** over that fold's floor. On three datasets the
interaction's CI excludes zero. **The COLIEE row was re-measured on the
de-duplicated corpus** (§9.6): the interaction goes −0.60 → **−0.58 pp**
[−0.0095, −0.0018], same sign and same significance, and the file's other two
pairs (`rewrite_x_swap`, `swap_x_structured`) keep their verdicts too — rewrite
stays CI-positive above the floor (+0.73 → **+0.60 pp**) and party-strip stays
inert (−0.05 → **−0.08 pp**). The original cells are kept as
`COLIEE_orig_corpus`.

**How to read it.** Leave `weight_semantic` at the 1.0 θ₀ hands over and
party-strip pays a lot; set it to the 0.3 every tuned config reaches and **the
same lever disappears below the floor.** On LEGAR it does not pay even at 1.0 —
there is nothing there to recover. And **lowering the semantic weight pays more
than party-strip does at every point measured** (LeCaRD: +12.01 pp without swap,
+4.01 pp with).

So `recipe_lifts.json`'s +3.12 / +0.91 pp is not a wrong measurement but one
that is **true only at θ₀**. Most of what the card actually did was not "deleting
party names retrieves better" but **"correcting, by a detour, a scalar nobody
chose."**

**What this says about ①.** θ₀ is ①'s choice. That single choice moves one of
②'s cards between a measured +8.57 pp and +0.57 pp — the same phenomenon as §5's
"① sets the ceiling", showing up this time not in a bound but in **a lever's
apparent size**. It is why a card's number must never be quoted without its
base, and why every row of `rule_lifts.json` and of this file carries
`measured_from` / `base_fields` alongside it.

---

### 9.6 COLIEE's path gap was **duplicate documents**, not arithmetic

§11.8 left two things open: (3) why the two re-scoring paths diverge on
COLIEE alone (73/1148, against 1, 1 and 0 elsewhere), and (2) why the fast
path is consistently higher on those 73 — **56 up against 17 down**, where
symmetric tie-breaking noise would be about 50/50. There is one cause, and it
is not arithmetic.

**What is refuted first.** The two paths change device and precision at once;
split into three conditions, neither is the cause. Taking float64 as the
reference ordering, numpy float32 (= the slow path) reproduces it on **55 of
60** COLIEE queries — while torch float32 (= the fast path) **and torch
float64 both match on 1/60**. Raising the precision leaves the disagreement
exactly where it was, so it is not accumulation error. The returned **set**
differs on only 2 of 60: the same documents in a different order. Near-tie
density is not the discriminator either (median boundary gap 1.0e-4 on
COLIEE, 1.4 / 1.6 / 1.4e-4 on the others).

**The actual cause: the corpus contains the same judgment twice.**

| dataset | exact duplicate documents | duplicate groups | queries with an **exact tie** inside the semantic top-100 |
|---|---|---|---|
| **COLIEE** | **505 / 5,452 (9.3%)** | 470 | **60 / 60** |
| LeCaRD | 3 / 9,088 | 3 | 4 / 60 |
| LeCaRDv2 | 24 / 55,192 | 21 | 4 / 60 |
| LEGAR_stricter | 0 / 14,525 | 0 | 2 / 60 |

Byte-identical text gives an identical embedding and therefore an *exactly*
equal dot product. These are structural ties, not coincidences in 1024
dimensions.

**And the tie-breaking rule is correlated with the labels.**

- `torch.topk` puts the lowest index first in **200/200** tied pairs.
  `np.argsort(-scores)` — introsort, not stable — does so in **92/200**,
  i.e. arbitrarily.
- In COLIEE a tied duplicate group is **never relevant as a whole**: 0 of 811
  query×group pairs. Only one twin is judged relevant.
- That one is the **lowest-index copy in 667/811 (82%)**, the highest in 90,
  a middle one in 54.

So the fast path deterministically promotes the copy that qrels happens to
label, and the slow path flips a coin. 56:17 follows. The second copy sits
near the end of the corpus: 392 of 470 groups have their highest index above
4000 of 5452 (median min index 1820, median max 4672), while `doc_id` order
is unrelated to index order (255/470, chance). The corpus reads as a labelled
pool followed by a later block that re-includes some of the same judgments,
with the judgments attached to the earlier copy.

**What this does to our numbers.** The fast path's +0.0020 on COLIEE is a
**label artifact of a duplicated corpus**, not better retrieval; neither path
is "true". It contaminates **no reported Δ**: θ₀, every arm and every lever
are measured fast-against-fast and the artifact sits inside the shared base
(θ₀ is keyword-only and scores 0.241328 on both paths — BM25 never sees the
tie).

**We then deleted the duplicates, and our prediction was wrong.** The first
draft of this section said COLIEE's absolute NDCG@30 was "roughly 0.002
**optimistic** relative to a deduplicated corpus". Measured, the sign is the
other way: it is roughly 0.007 **pessimistic**.

| config | original | deduplicated | Δ | CI95 | queries (differ / up / down) |
|---|---|---|---|---|---|
| θ₀ (keyword-only) | 0.241328 | **0.249398** | **+0.008070** | [+0.006216, +0.010133] | 431 / 381 / 50 |
| base {rrf, sem 100} | 0.237801 | **0.245099** | **+0.007297** | [+0.005403, +0.009226] | 469 / 368 / 101 |

At the time of this measurement the train floor was 0.00286, so both are 2.5–2.8x it (re-derived after the corpus was replaced it is 0.00277, and the verdicts are unchanged). **The θ₀ row says why it
rises**: θ₀ is keyword-only and never sees a semantic tie, yet it gains the
most. So this is neither the path nor the ties — it is that **the unlabelled
twin was occupying one of the top 30 slots in every view**. Delete the
duplicate and that slot frees up, lifting the gold by one rank. The tie effect
(+0.0020, which of the two goes first) and the **competitor-removal effect
(+0.0073, the competitor is gone) are separate, and the second is 3.7x the
first.**

Why the comparison holds: the copies are byte-identical, so qrels was
**remapped** to the surviving copy rather than dropped (360 of 1148 queries had
a gold id remapped), and **zero** gold pairs collapsed into one, so NDCG's
denominator is unchanged. The surviving copy is the lowest-index one — the copy
qrels labels 82% of the time — which is the setting most favourable to the
artifact.

**All three admission verdicts survive.** The absolute moves by 0.007 and the
Δ barely moves at all — because deduplication lifts base and after *together*.

| item | original Δ (base) | deduplicated Δ (base) | shift in Δ | verdict |
|---|---|---|---|---|
| rewrite rule (`strip_normalize`) | +0.007699 (0.247350) | +0.006431 (0.256733) | −0.001268 | admitted → **admitted** |
| `entity_swap` @ w_sem 1.0 | +0.005616 (0.237801) | +0.005528 (0.245099) | −0.000088 | admitted → **admitted** |
| `entity_swap` @ w_sem 0.3 | −0.000414 (0.245662) | −0.000255 (0.255080) | +0.000159 | refused → **refused** |

The floor does not move either: the median CI95 half-width is 0.00304 on the
original against 0.003288 deduplicated, the same place as the recorded floor of
0.00286. So the verdicts hold because **the deltas hold**, not because the bar
got easier. §9.5's 2×2 survives intact as well — party-strip gains only at
`weight_semantic=1.0` and vanishes at 0.3, with the same signs on the
deduplicated corpus.

**So the corpus was replaced (2026-12-15).** The measurement above asked
"what happens if we delete them"; recording that as a limitation and fixing it
are not the same thing. `build.py dedup --write` makes the deduplicated corpus
canonical and archives the original as `corpus/COLIEE_orig_*` (and refuses if an
archive already exists — re-basing twice loses the true original). The grouping
rule is imported from `probes/coliee_dedup.py`: which copy survives and how
qrels is moved rather than filtered **is the experimental condition**, and two
copies of it are two conditions. Nothing is re-encoded; the vectors are the
original rows sliced, because the corpus is a subset.

| | original | deduplicated |
|---|---|---|
| documents | 5,452 | **4,947** |
| θ₀ train / val / test | 0.2413 / 0.2499 / 0.2531 | **0.2494 / 0.2593 / 0.2660** |
| floor train / val / test | 0.00286 / 0.00860 / 0.00486 | **0.00277 / 0.00833 / 0.00470** |

**One defect the re-base caught.** Updating the embedding meta's `n` but not its
`chars` made `legal_retriever._check_embedding_text` **refuse** to build the
semantic view — the vectors were right and the guard said they were not.
`chars` is not decoration: it is the only check that these vectors came from
this corpus.

**Numbers not yet replaced.** §10's external comparison stays on the original
corpus because the published models are reported **on that duplicated corpus** —
the fairness of the comparison rests on the corpora being identical. §9.8's per-category audit has been
replaced: all seven classes were re-run on the de-duplicated corpus, and the
conclusion's **sign changed from zero to negative** — a concrete case that
labelling the corpus is not bookkeeping. The **three cells that sit directly on
tie handling** — §5's chapter_filter, §8's lever 2x2 and rrf_k — were re-measured
next, and all three keep their verdicts (recorded in those sections). What
remains is §9.2's recipe/rule lifts and §10's pool head-to-head, and the latter
stays on the original corpus **deliberately**, since the published models are
reported there. This section is the reference for which cell came from which
corpus.

**Re-auditing the original tree today does not reproduce the original numbers.**
The original corpus is archived at `corpus/COLIEE_orig_*` and `load_fold`'s
`suffix` does not swap the qrels with it, so reading
`evolution_percat/COLIEE/` now scores configs chosen on 5452 documents against
4947 (test −0.00038) — neither the old cell nor the reported one. Both trees
therefore carry a `CORPUS.txt` that `probes/percat_splits.py` checks against the
corpus on disk and **announces on mismatch**. Mixing them silently is the exact
failure mode that hid the sign in §9.8.

Measured by `probes/semantic_arith.py`, `probes/coliee_dupes.py`,
`probes/coliee_tie_order.py`, `probes/coliee_dedup.py` and
`probes/coliee_dedup_rules.py` → `measurements/path_equivalence.json`
(`_open_resolved_2026_12_14`), `results/semantic_arith.json`,
`results/corpus_duplicates.json`, `results/coliee_tie_order.json`.

---

### 9.7 There is a trap in the action space, and only the search arms step on it

`enable_chapter_filter` restricts a query to documents of its own Axis-A
class. It is one of `measurement.EFFECTIVE_FIELDS`' 15 fields, so **every arm
may propose it**. Measured globally:

| dataset | hard mask | soft 0.5 | soft 0.8 | off | **off − hard** | CI95 | floor |
|---|---|---|---|---|---|---|---|
| LeCaRD | 0.470741 | 0.582771 | 0.601548 | **0.633300** | **+0.162559** | [+0.1104, +0.2197] | 0.01033 |
| LeCaRDv2 | 0.349548 | 0.372106 | 0.380981 | **0.394364** | **+0.044816** | [+0.0346, +0.0553] | 0.00230 |
| COLIEE | 0.185737 | — | — | **0.247718** | **+0.061981** | [+0.0506, +0.0740] | 0.00277 |
| LEGAR | 0.058093 | 0.058136 | 0.058226 | 0.057778 | −0.000316 | [−0.0022, **+0.0016**] | 0.00110 |

Harmful on three corpora at **15–22x their own floors**, and indistinguishable
from nothing on the fourth (the CI includes zero). **There is no setting at
which this field pays for itself.**

**The COLIEE row was re-measured on the de-duplicated corpus** (§9.6); the two
soft cells were refuted on the original corpus and were not re-run, hence the
dashes. Not just the verdict but the SIZE holds — train +0.062014 original vs
+0.061981 de-duplicated, test +0.0781 vs +0.0815, every CI far from zero on all
three folds. So this lever's harm was never a duplicate-label artifact, and
class 4's lone −0.188 in §9.8 is the lever rather than the corpus. The original
cells are kept in `measurements/chapter_filter.json` as `COLIEE_orig_corpus`.

**It transfers across all three folds.** The table above is train. An on/off
comparison selects nothing on train, so there is no overfitting path — but "no
selection bias" is not "the same size on another fold", and the explanation
below rests on LEGAR's null, so it needs checking. Hard vs off only (soft is
already refuted):

| dataset | train | val | test |
|---|---|---|---|
| LeCaRD | **+0.1626** [+0.110, +0.220] | −0.0236 [−0.176, +0.124] (n=8) | **+0.1203** [+0.029, +0.233] |
| LeCaRDv2 | **+0.0448** [+0.035, +0.055] | **+0.0740** [+0.043, +0.112] | **+0.0372** [+0.021, +0.056] |
| COLIEE | **+0.0620** [+0.051, +0.074] | **+0.0759** [+0.043, +0.111] | **+0.0815** [+0.059, +0.106] |
| LEGAR | −0.00032 [−0.0022, +0.0016] | −0.00113 [−0.0065, +0.0037] | +0.00070 [−0.0027, +0.0039] |

LeCaRDv2 and COLIEE are harmful on **all three folds**, every CI clearing zero.
LEGAR's null replicates on **all three**, with the sign itself alternating —
so the gold-survival explanation below is not one fold's accident. LeCaRD is
harmful on train and test; only its val fold is unjudgeable, and that fold is
**8 queries** (floor 0.03246, CI ±0.15) — a width that can say nothing either
way, not a counterexample. Its train and test agree in both direction and size.

**Why LEGAR alone is inert — the harm is monotone in gold survival.**

| dataset | corpus cut (median) | **gold surviving (mean)** | queries losing ALL gold | off − hard |
|---|---|---|---|---|
| LeCaRD | 80.9% | **0.575** | 5 (6.3%) | −0.1626 |
| COLIEE | 34.2% | **0.658** | 294 (25.6%) | −0.0620 |
| LeCaRDv2 | 80.4% | **0.713** | 13 (2.3%) | −0.0448 |
| LEGAR | 83.4% | **0.879** (median 1.0) | 384 (9.1%) | −0.0003 |

The two orderings match **exactly**. The filter's harm is explained by one
quantity — how far a query's chapter label diverges from its gold documents'
labels — and LEGAR is the only corpus whose document labels agree with its
query labels (87.9% of gold kept on average), which is why it is the only place
the grid could pick `best+filter` as the global best.

**And that agreement buys nothing.** Even on LEGAR the filter deletes **83.4%
of the corpus without moving the score**, so the distractors it removes were
not the ones costing anything. The field therefore cannot win: where it cuts
gold it loses badly, and where it spares gold it gains nothing. Even on LEGAR
**9.1% of queries lose all of their gold** (25.6% on COLIEE). On all four
corpora, zero queries have a class with no documents, so `set_chapter`'s
unrestricted fallback never fires — the mask was always really applied.

`soft` is a variant implemented for this section: out-of-chapter documents are
**demoted rather than deleted** (score × factor, view re-sorted). It asks
whether a taxonomy that fails as a GATE still works as a PRIOR. It does not:
on all four datasets `off > soft 0.8 > soft 0.5 > hard`. Softening only
interpolates between the gate and no gate. (`CHAPTER_SOFT=0` is the default
and reproduces every recorded number — gate 29/29.)

**Correct labels do not make it pay (closing one objection).** The objection
the table above invites is that the document labels were sloppy. They were:
`doc_chapter` copied the query-side rule ("the principal charge is the first
article cited") onto documents, **which have no principal charge**, collapsing
a judgment to its first 分则 article. 22% of LeCaRD and 29% of LeCaRDv2
documents cite two or more chapters. Making a document a member of **every
chapter it cites** (`doc_chapters`, `CHAPTER_MULTI=1`):

| dataset | hard (1 label) | hard (multi-label) | off | recovered by multi-label | **off − multi-label** | in floors |
|---|---|---|---|---|---|---|
| LeCaRD | 0.470741 | 0.521178 | 0.633300 | **+0.050437** [+0.0328,+0.0688] | **+0.112122** | 10.9× |
| LeCaRDv2 | 0.349548 | 0.367295 | 0.394364 | **+0.017747** [+0.0129,+0.0224] | **+0.027070** | 11.8× |

The label **was** defective, and fixing it recovers 31% / 40% of the loss at a
size whose CI clears zero. Gold survival rises 0.575 → 0.651 and 0.713 → 0.799,
and queries losing all of their gold fall from 6.3% to 2.5% and 2.3% to 1.6%.
**Off still wins by 11–12x the fold's floor.** The harm is therefore not a
by-product of label quality: **a chapter filter with correct multi-chapter
membership is still worse than no filter at all.** (Article-based corpora only:
COLIEE and LEGAR infer the class from text with first-match regexes, so a set
would mean rewriting those rules too.)

**And the arms do not step on the hole equally.** Of the configs each arm
finally selected, the number that had the filter on:

| arm | selected with filter ON | OFF |
|---|---|---|
| **loop** | **0** | 14 |
| capped TPE (+aligned) | 0 | 37 |
| random (+aligned) | 1 | 35 |
| **uncapped TPE (+aligned)** | **7** | 19 |

The loop **never** ended a replicate with it on. Uncapped TPE did so 7 times
out of 26, and that one field is worth −0.045 on LeCaRDv2 and −0.062 on
COLIEE. This is the **mechanism** behind §4.1's "uncapped TPE faces a harder
problem": the wider range contains a hole, and the LLM-guided arm is the one
that does not fall into it.

**Why this is reported rather than removed.** Removing the field would re-base
every arm and require the 120-run control re-run (§4.2a) a second time — and,
more to the point, **the asymmetry is itself the result**. Having a harmful
option inside one's own action space is the ordinary condition of automated
search; what is measured here is who avoids it.

Measured by `scripts/chapter_soft.sh` (`probes/score_base.py` with
`CHAPTER_SOFT`) → `measurements/chapter_filter.json`,
`results/chapter_*_*.json`.

---

### 9.8 Per-category overrides do transfer — on the queries they touch

§3's LOO table records `per_category_overrides` at **+0.0000 / −0.0002**. That
is the quantity "remove this field from a finished config"; what follows is a
different one — "add this class's override to θ₀" — so the two must not be
compared directly. This is the per-class loop runs in `evolution_percat/`
**re-decided against this project's own acceptance bar** (the assembly rebuilt
from each class's `best_config.json`).

**First: the previous version of this section saw 38% of the classes.** The
four datasets have 29 Axis-A classes between them and only 11 had a loop run —
LeCaRD had **none at all**, and LEGAR had 1 of 8, whose process was killed at
round 4 so it never wrote a `best_config.json`. `runs.py percat`'s `pick()`
skips such a folder, so LEGAR was tallied at zero overrides. **That zero was a
missing file, not a measurement.** The remaining 18 runs were filled in and
everything was re-decided.

| dataset | classes | finished runs | diff vs θ₀ |
|---|---|---|---|
| LeCaRD | 6 | 6 | 4 |
| LeCaRDv2 | 8 | 8 | 8 |
| COLIEE | 7 | 7 | 7 |
| LEGAR_stricter | 8 | 8 | 8 |

**Classes that clear the bar** (CI95 > 0 on that class's own train queries, and
Δ above the floor for that class's n):

| dataset | kept | classes kept (n, train Δ) |
|---|---|---|
| LeCaRD | **0 / 4** | — (train 6–22 per class → floors 0.0196–0.0375) |
| LeCaRDv2 | **3 / 8** | 4 = A2_공공안전 (50, +0.0180), 6 = A4_인신권리 (58, +0.0234), 7 = A_기타 (12, +0.0454) |
| COLIEE | **0 / 7** | — |
| LEGAR_stricter | **4 / 8** | 1 = A_상해및폭행 (672, +0.0140), 3 = A_명예훼손및모욕 (175, +0.0235), 4 = A_성범죄 (1900, +0.0131), 7 = A_교통사고및운전 (469, +0.0137) |

**On test, before and after the bar:**

| dataset | floor | no bar — all queries | bar — all queries | bar — **acted-upon slice** |
|---|---|---|---|---|
| LeCaRD | 0.02053 | +0.03019 [−0.0018, +0.0644] | +0.00000 (none kept) | — |
| LeCaRDv2 | 0.00436 | +0.00425 [+0.0009, +0.0084] | **+0.00455 [+0.0013, +0.0084] significant** | n=37 **+0.01967 [+0.0062, +0.0352]**, 2.2x the 0.00907 floor |
| COLIEE | 0.00470 | **−0.00451 [−0.0211, +0.0119]** | +0.00000 (none kept) | — |
| LEGAR_stricter | 0.00210 | **+0.00615 [+0.0003, +0.0121] significant** | +0.00530 [−0.0002, +0.0106] | n=877 **+0.00702 [+0.0001, +0.0139]**, 2.9x the 0.00242 floor |

**How to read it — the four datasets say four different things.**

**On LEGAR the bar costs performance.** The unfiltered assembly gives train
+0.01179, val +0.01208 and test +0.00615 — **above the floor on all three
folds**, the only case in this study where per-category is significant on
every fold. Applying the bar drops test to +0.00530 with a CI touching zero.
The four classes it removes (2, 5, 6, 8; n = 38–576; train Δ +0.0019 to
+0.0243) are **individually underpowered but collectively contributing**. This
is where rigour and performance part company; we report the rigorous number as
the headline and record here that the choice is not free.

**On LeCaRDv2 the bar concentrates the effect.** The all-query mean barely
moves (+0.0043 → +0.0046), but 160 queries carrying +0.004 each become 37
carrying **+0.020**. Without the bar coverage is 100%, so the "acted-upon
slice" is the same number as the all-query mean — **looking at the slice is
meaningless until the inert overrides are removed.**

**On COLIEE it is not zero but negative.** All 7 are rejected, and applying every
override regardless gives train −0.01897 [−0.0286, −0.0094] and val −0.04097
[−0.0726, −0.0128] — **two folds significantly below zero** — with only test,
at −0.00451, spanning zero. Class 4 = A_지식재산 (153) alone contributes
**−0.18823 [−0.2371, −0.1410]**; it is the one class of the seven that picked
`enable_chapter_filter: true`, a lever already measured negative in §5 and
re-selected by the diagnosis LLM at the class level. **Here the bar earns its
keep**: the exact opposite of LEGAR, keeping none returns the all-query mean
from −0.0045 to ±0.

These seven runs are on the **de-duplicated corpus** (§9.6). The same audit on
the original corpus gave test +0.00038 [−0.0048, +0.0055], one thirteenth of the
floor — a "measured zero". The sign flipped for the reason given under inert
overrides below.

**On LeCaRD the question cannot be measured.** Train per class is 6–22, which
pushes the class floors to 0.0196–0.0375, above any Δ observed. Without the bar
test is +0.03019, the largest of the four, but at n=20 its CI spans zero. **This
is a data-size limit, not a verdict on the idea** — the two are indistinguishable
here.

**Inert overrides appear in every dataset.** LeCaRDv2 classes 1, 2, 3
(A5_재산 96, A3_시장질서 111, A6_사회관리질서 202) and COLIEE class 2
(A_행정기타 39) change only `entity_swap_keyword_k`, or only a value θ₀ already
holds, while θ₀
carries `enable_entity_swap: False` — **a parameter of a view that is switched
off**, so Δ is exactly +0.00000 with a CI of [0, 0]. They nevertheless count
409 of 576 train queries on LeCaRDv2 as covered. That is what pulls the all-query
mean to the floor, and it is §9.7's action-space trap reappearing on the
per-category axis in the same shape.

**On COLIEE, clearing that trap flipped the sign.** On the original corpus the
inert classes were 1, 3 and 6 (171, 581, 151), counting 903 of 1148 queries —
79% — as covered while doing nothing, which is why the all-query mean sat at
+0.00038. After de-duplication the diagnosis LLM picked different configs and
only class 2 stays inert (39 of 1148, 3%); measured with **all 7 actually
changing the ranking**, the result is −0.0045. The original "measured zero" was
not evidence that per-category is harmless but evidence that **most of it never
fired**.

**A record corrected.** `probes/README.md` gave this question's answer as "they
do not: val +0.0101 significant → test +0.0015 not significant". Those numbers
do not reproduce from the per-class `best_config.json` files on disk
(rebuilding gives val +0.0053 / test +0.0039) and appear to come from
`evolution_percat/LeCaRDv2_assembled.json`, whose base is `keyword_only` with
`semantic_top_k: 0` — θ₀-era, older than the per-class runs, and the very
reason `percat_score.py` refuses that file. The README has been fixed.

**Two defects fixed during the measurement.** (i) `legal_evolve.py`'s
`--resume` picked "the newest subdirectory" as the run folder to continue, but
in the pre-2026-11-30 layout the rounds sit directly under that folder, so
`round_4/` was a candidate — the LEGAR A_성범죄 resume ran a fresh 7 rounds
inside `round_4/`; the result was sound but sat at a path no reader resolves.
A run folder is now one that holds `round_*.json`, and the old layout makes
`--resume` stop rather than guess. (ii) `probes/percat_splits.py` read only the
old layout's path and so skipped every new run **silently** — it now resolves
both layouts via `resolve_run_dir` and names any unfinished run.

Measured by `probes/percat_splits.py --dataset <DS> [--admit]` →
`measurements/percat_admission.json`, `results/percat_splits_*.json`,
`scripts/percat_fill.sh` (the 29 class runs).

---

## 10. External comparison — same pool, same formula, after subtracting the floor

Comparing against published neural models requires matching **both the
candidate set and the metric formula.** We placed our ranking on their
`bm25_pool_top30.json` (exactly 30 candidates per query) and scored it with
their formula (`2**rel`, summed over all K).

**That formula assigns gain `2**0 = 1` to irrelevant documents and sums over
all K, so its floor is not zero.** Scoring a 30-document ranking that retrieves
no gold at all, under each dataset's actual gold distribution, gives
0.2047 / 0.2459 / 0.8017 / 0.8605.

Rewritten as **headroom above that floor**:

| | θ₀ (BM25 only) | loop | best published model | which | |
|---|---|---|---|---|---|
| LeCaRD | +0.6627 | +0.6714 | **+0.7109** | `joint` | published ahead |
| LeCaRDv2 | +0.3061 | **+0.3183** | +0.2854 | `ranknet` | loop ahead |
| COLIEE | +0.0468 | **+0.0475** | +0.0297 | `ranknet` | all three near the floor |
| LEGAR | +0.0076 | **+0.0086** | +0.0061 | `bert_aux` | all three near the floor |

**The table is unreadable without the θ₀ column.** Over θ₀, the loop adds
+0.0087 / +0.0122 / +0.0007 / +0.0010 of over-floor headroom — **almost
everything this comparison separates is work BM25 was already doing**, and the
loop's own share is smaller than the gaps on LeCaRD and LeCaRDv2 (−0.0395 and
+0.0329). The three published models are `bert_aux` (a BERT auxiliary
classifier), `ranknet` (a pairwise ranking loss) and `joint` (TSR joint), and
the column gives the best of the three and which one it was.

**On LEGAR their best (`bert_aux`, 0.8666) is +0.0061 above a floor of
0.8605.** The reported performance is essentially the floor itself, and our
0.8690 is in the same position at +0.0086 — **on that dataset this metric measures nothing.** COLIEE
is similar, with a floor of 0.8017. Signal exists only on LeCaRD and LeCaRDv2
(floors 0.20–0.25), and there the two systems split.

**As a by-product, one contradiction inside those three models' own table is explained.** On
COLIEE, `bert_aux` reports 0.147 while `ranknet` and `joint` report 0.831 — a
gap of 0.68, where on the other three datasets the three models agree to three
decimals. **This is a formula difference, not a model difference.** The test:
if `NDCG@1` equals `Precision@1` the standard formula was used; if it is far
higher, the inflated one was.

Separately, **the three models' `Recall@30` is a property of the pool, not of the model**
(pool = 30, K = 30, so every candidate is returned). On three datasets all
three models report the same value — LeCaRD 1.0000, LeCaRDv2 0.3750, COLIEE
0.5879 — which is the evidence. **LEGAR is the exception**, splitting into
0.1051 and 0.2084 (`bert_aux` is the 0.2084), meaning `bert_aux` there
was not scored against the same pool as the other two.

---

## 11. Limitations

1. **Every Δ is a difference of replicate means,** not a per-query paired
   difference. We did not apply pairing to between-arm comparisons.
2. **LeCaRD is not measurable.** test n=20, floor 0.0205. That fold adjudicates
   no arm; we use the dataset only as a negative control.
3. **We do not compare absolute NDCG across datasets.** Setting 0.6696 /
   0.4092 / 0.2569 / 0.0691 side by side compares label density, not
   difficulty (§2).
4. **§5.3 is train-only.** Claiming 0.4237 would require val and test.
5. **The wide-range control numbers are kept, not deleted.** Removing them
   would erase the size of the asymmetry (§4.1), which is itself a result.
6. **No token or billing records.** The cost in §7 is wall-clock and call
   counts, not tokens.
7. **Only two proposer models were compared** (`gpt-oss-120b`,
   `claude-haiku-5.5`). "The threshold is low" is a line through two points.
8. **There are two re-scoring paths, and on COLIEE they do not agree.**
   `FAST_RESCORE=1` (one batched GPU top-k) has been the default since
   2026-12-04 and the **canonical path** since 2026-12-14. Against the
   per-query CPU path it is effectively identical on three datasets —
   LeCaRD 0.000006, LeCaRDv2 0.000001, LEGAR 0.000000 — and **COLIEE differs
   by +0.001972**, which is *below* that fold's floor (0.00286) but 69% of it.
   BM25 is not involved: θ₀ scores 0.241328 on both paths, and the embedding
   model and vector files are the same. What differs is the **top-k search
   arithmetic** over those vectors; the gap comes from order swaps among
   documents whose similarity differs by less than the accumulation limit
   (~2.45e-04). It appears on 73 of COLIEE's 1148 queries (6.4%) and on 1, 1
   and 0 queries elsewhere. **The cause is resolved in §9.6**: 9.3% of the
   COLIEE corpus (505/5452) are exact duplicate documents, which makes the
   semantic scores exactly tied; `torch.topk` puts the lowest index first in
   200/200 such ties, and qrels labels precisely that lower copy in 667/811
   cases. The fast path's +0.0020 is therefore a **label artifact of a
   duplicated corpus**, not better retrieval. What remains a limitation is
   this: **COLIEE's absolute NDCG@30 sits about 0.0073 BELOW what a
   deduplicated corpus gives** — the draft's "0.002 optimistic" had the sign
   wrong too, and §9.6 corrects it by measurement. All three admission verdicts
   survive deduplication (§9.6). No reported Δ is affected,
   all being fast-against-fast. `measurements/path_equivalence.json`,
   `results/coliee_dedup_train.json`.

---

## 12. Reproduction

```bash
./scripts/run_final.sh                                   # 29 gate cells → evolve → score
./scripts/arm.sh random_search.py  randalign-5x   <ds>   # controls (matched range is the default)
./scripts/arm.sh optuna_capped.py  tpecapalign-5x <ds>
./scripts/arm.sh optuna_search.py  tpealign-5x    <ds>
python3 source_decomp.py                                 # §3 (LOO · card share · sweep · 2x2)
python3 arm_table.py                                     # builds the §4 tables
python3 fact_plateau.py                                  # §5.3
python3 recipe_admission.py                              # §8 (recipe table)
python3 headroom.py                                      # §9.2 (recall, headroom)
python3 pool_headtohead.py                               # §10 (θ₀, floors, published)
python3 probes/score_base.py --dataset all                # §11.8 (path equivalence)
python3 probes/semantic_arith.py --dataset all            # §9.6 (device/precision/order)
python3 probes/coliee_dupes.py                            # §9.6 (corpus duplicates)
python3 probes/coliee_tie_order.py                        # §9.6 (tie order x labels)
python3 probes/coliee_dedup.py --split train              # §9.6 (dedup re-basing)
```

**Re-scoring path.** All of the above assumes `FAST_RESCORE=1` — the default
and the canonical path. Running with `FAST_RESCORE=0` changes COLIEE's numbers
below the floor but systematically (§11.8). Every file in `measurements/`
carries `_rescore_path`, and a measurement taken off the canonical path writes
a `_warning` into its own file.

**Gate cheatsheet.**

```bash
sh scripts/gate.sh          # all 29 cells, in parallel. 1m42s, 0 paid calls
python3 verify.py           # the same -- it hands off to gate.sh (there is no serial path)

# one cell: the 5 dataset-independent groups
python3 verify.py --only records|bm25|semcache|credential|paper
# one cell: the 6 per-dataset groups (--dataset required)
python3 verify.py --only levers|prompt|seams|rubric|main|vectors \
                  --dataset LeCaRD|LeCaRDv2|COLIEE|LEGAR_stricter
```

The verdict is read in two places: `_summary` in
`measurements/gate_runs.json` (`29/29 OK`, plus OK or the failure text per
cell), and the per-cell `[Ns]` in `logs/gate.log`. Passing `--dataset`
without `--only` is **rejected** -- it used to be silently ignored, which
left you believing only that dataset had been checked. If any cell fails,
`run_final.sh` does not start the evolution.

Artifacts live in `measurements/` (`control_arms.{json,md}`,
`doc_field_plateau_full.json`, `gate_runs.json`, `rerank_lifts.json`), run
records in `evolution_final/<ds>/<label>/`, and the full history in
[JOURNAL.md](JOURNAL.md), [RESULTS.md](RESULTS.md) and
[METHODOLOGY.md](METHODOLOGY.md).

**The adjudication machinery.** Every number reported here sits behind 29 gate
cells in `verify.py` — whether a record sits beside the run it read, whether a
cache stamp describes the body next to it, whether a short run converged or was
truncated, whether the rubric refrains from asserting that a low score implies
an ordering problem, and so on. Every gate was added **only after watching it
bite** (deliberately broken, failure observed).
