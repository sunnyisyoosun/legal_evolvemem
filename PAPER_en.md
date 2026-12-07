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

The floor is measured per dataset (median CI95 half-width over 11 config pairs
on the same corpus). Test floors are 0.00436 / 0.00486 / 0.00210 / 0.02053.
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

**On LeCaRDv2 more than half of the controls' gain came from depth > 200** —
random +0.0090 → +0.0034 and TPE (capped) +0.0106 → +0.0018, with acceptances
falling 3/5 → 1/5. The earlier numbers therefore **understated** ②'s share.

After matching, the "outside the loop's cage" count is 0/5 for every arm — the
table reports that the fix took effect.

### 4.2 Matched table (test Δ)

**LeCaRDv2** (floor 0.00436)

| arm | accepted | train Δ | **test Δ** | σ |
|---|---|---|---|---|
| **loop** | 5 | +0.0189 (5/5) | **+0.0198** (5/5) | 0.0022 |
| random | 1 | +0.0030 (1/5) | +0.0034 (1/5) | 0.0076 |
| TPE (capped) | 1 | +0.0017 (1/5) | +0.0018 (1/5) | 0.0041 |
| TPE (uncapped) | 2 | +0.0039 (2/5) | +0.0045 (1/5) | 0.0066 |

**COLIEE** (0.00486)

| arm | accepted | train Δ | **test Δ** | σ |
|---|---|---|---|---|
| **loop** | 4 | +0.0100 (4/5) | **+0.0128** (2/5) | 0.0084 |
| random | 0 | +0.0000 (0/5) | +0.0000 (0/5) | — |
| TPE (capped) | 1 | +0.0011 (1/5) | +0.0014 (1/5) | 0.0031 |
| TPE (uncapped) | 0 | +0.0000 (0/5) | +0.0000 (0/5) | — |

**LEGAR** (0.00210)

| arm | accepted | train Δ | **test Δ** | σ |
|---|---|---|---|---|
| **loop** | 5 | +0.0141 (5/5) | **+0.0066** (3/5) | 0.0028 |
| random | 5 | +0.0115 (5/5) | +0.0007 (0/5) | 0.0012 |
| TPE (capped) | 5 | +0.0111 (5/5) | −0.0010 (0/5) | 0.0005 |
| TPE (uncapped) | 5 | +0.0077 (5/5) | −0.0019 (0/5) | 0.0029 |

**LeCaRD** (0.02053) — this fold (n=20) **adjudicates no arm at all.** Loop
0/5; random (matched) 0/5.

### 4.3 The controls overfit train — LEGAR

On LEGAR all three controls are **significant on train** (random +0.0115, 5/5)
and **significant on none of test** (0/5); both TPE arms go **negative**. Only
the loop transfers (+0.0141 → +0.0066, 47%). What the wider range bought was
also train-only — which is why LEGAR's change in §4.1 is +0.0001.

**Do not read the controls' means as "small but positive."** No replicate is
significant.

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
| **COLIEE** | 7 | 4/5 | 0.2413 | +0.0100 (4/5) | 0.2531 | +0.0128 (2/5) | 128% |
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
- **COLIEE — unstable.** test σ 0.0084 is the size of the effect (+0.0128):
  each replicate found something different.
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
replicate took 7 minutes. On the human side `measurements/` holds **471 cells**,
216 of which are the reranking search that this paper reports as negative (a
cell is a leaf carrying a delta, excluding the per-round `diag_audit`; the
gate counts them and checks the manuscript — adding a generator moves this
number).
**This comparison is tilted toward the loop** — the card the loop reached is
one a human wrote while holding a 2×2, and that 2×2 is among those 471 cells.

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
COLIEE     236    0.00631        0        +0.0134   <- larger than either admitted one
LEGAR      854    0.00245        2        +0.0112
```

**What was bundled was not an effect but a fold.**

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
| uncapped TPE faces an easier problem | it faces a harder one — though range and cap act as a product (§5.1) |
| NDCG@30 cannot be compared across datasets | it can, once pool and formula are matched (§10) |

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
```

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
