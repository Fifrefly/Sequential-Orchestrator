# Two-week study: replication and stop decisions

## C2 matched-seed replication (before full run)

- Use 24 seeds, 3–26, disjoint from C2 pilot seeds 0–2. These are the C1 long-log seeds and reuse C1's 4,000-world pool design, 344,064 logged transitions, initialization, and replay RNG. Verify per-checkpoint input fingerprints and the raw and true-zero endpoints against C1. This is new for C2, not an independent reproduction of those C1 arms.
- Cross high/low/boundary, endpoints 768/5,376, and residual multipliers 0/.25/.5/1. Compare the exact simulator conditional terminal reward (preserves the population mean) and the realized `(state, terminal action)` mean within each planned replay block (preserves each actual block's mean, including repeated draws). Block boundaries are 1–768 and 769–5,376. Neither uses a deployable estimate; the block control is retrospective, not minibatch centering.
- All nonterminal targets, minibatch indices, target sync, and initialization are shared. Alpha 1 is physically run once per seed/environment, so there are 1,152 conceptual and 1,008 unique endpoints.
- Primary descriptive contrasts: late zero-residual minus raw exact policy regret, separately for each mean control, with equal weights over environments. Report seed-paired 95% percentile intervals, resampling the seed jointly across environments. Negative means improved. Also report each environment, early results, all doses versus raw, adjacent doses, and improved/tied/worsened counts. No dose selection or significance-based continuation.

### C2 replication result

The full `runs/two-week-c2-replication/` matrix produced 1,008 unique endpoints. All 144 pool/log/replay snapshots and 288 policy/metric anchors matched C1; the independent recount matched all reported paired means and signs. The 576 replay-block moment checks confirmed preservation of each realized conditional mean and variance scaling by the square of the dose.

| Late dose | True-mean regret change, pp (95% interval) | Block-mean regret change, pp (95% interval) |
|---|---:|---:|
| 0 | −7.00 [−8.10, −5.88] | −6.00 [−7.26, −4.70] |
| .25 | −5.29 [−6.18, −4.39] | −4.44 [−5.65, −3.24] |
| .5 | −2.97 [−3.83, −2.08] | −2.15 [−3.16, −1.21] |
| 1 | 0 (raw reference) | 0 (same raw reference) |

With zero residuals at the late endpoint, equal-environment regret improved for 24/24 seeds under true centering and 23/24 under block centering (one worsened). True/block changes by environment were −10.17/−8.85 pp (high), −3.98/−3.98 pp (low), and −6.86/−5.16 pp (boundary). Zero-residual effects at 768 updates were smaller (−2.35/−1.88 pp). The averaged dose curves are monotonic; seed/environment curves with both increasing and decreasing steps occurred in 4/72 true and 10/72 block cells at 5,376 updates (13/72 and 17/72 at 768). The block control isolates the effect of scaling residuals while preserving block-level conditional means, not an alternative deployment algorithm or a claim of pointwise monotonicity.

## A3 independent audit of the old 21

The archived C full arm scored 11/21 and exactly matched the independently correct ABC union item by item. Compared with A (10/21), it corrected one and induced no error; both the independent C and the no-call numerical extractor had that correction. All-number masking corrected one and induced one against A (10/21). Neither full nor masked produced a new correct answer outside the ABC union. There were only two items with three valid but incorrect independent answers. These are descriptions of the old development wave, not a new test or evidence that no reasoning occurred.

## A3 new development protocol (before generation)

- Allocate 84 MATH numeric development items, four per category × level 3–5, hash order at seed 25231. Exclude the 28 prior numeric development items by ID and normalized stem; the pinned eligibility index already excludes prior stem groups. Lock membership before projecting selected solutions. No formal manifest or formal labels are opened by this workflow.
- On one L40 at BF16/192 new tokens, collect independent greedy A/B/C/L; two additional independent A samples at temperature .7/top-p .95, seeded per item and sample; and B/C with actual A answer-only, explanation-only, full, and answer plus mask-all. Keep answer and explanation generation/parse identical to the number-aware A3 wave. Deduplicate only byte-identical handoff prompts within each recipient and item. A/B/C individual greedy output is its standalone answer; no silent fallback for an invalid A3 response.
- Pin C full as the primary handoff (B is diagnostic). Compare against A first answer, the zero-extra-call extraction diagnostic, and the two-call A+C independent deterministic selector. On two distinct valid answers, pick the candidate uniquely corroborated by the last recognizable numeric literal in its own explanation; otherwise prioritize A. If only one is valid, pick it. This rule can adopt a disagreeing C without learning or generating. Report ABC plurality with A/C/B tie priority, the same two-call selector on two stochastic A generations, and plurality with greedy A and both stochastic A generations. Report paired corrections, induced errors, net and intervals. All baseline token counts include their upstream generations; payload bytes exclude local selector operations. Latency is summed generation time, not network or end-to-end.
- Report genuinely new correct outputs outside independent ABC coverage both over all items (invalid as incorrect) and conditional on all three independent answers being valid and wrong. Report denominator and interval under both policies; ABC coverage uses gold and is not a deployable selector. Also report full versus masked/answer/explanation and L. Further freeze and allocation are separate: use the protected development pilot's paired discordance to price 80% power for a 3 percentage-point net advantage, two-sided family-controlled A and matched-call selector tests (`α=.025` per comparison). Use a conservative 95% Wilson upper bound on each pooled pilot discordance and the larger sample size. Only 40 remain in the smallest stratum. Candidate allocation is equal until a cell saturates, then adds to the smallest unsaturated cell; retain the equal-cell estimand, with harmonic effective sample size for planning. This pilot is a size estimate, not a power guarantee. Do not lower the bar to fit 1,000–2,000; a projected requirement above the range is a stop/decision point. Novelty is a separate bounded-rate outcome; report zero-event bounds rather than attributing ability from a point estimate.

## A1 native-format development gate (before generation)

- Use the same 84 development stems as A3 to avoid opening more questions, but do not reuse any generations or write to old A1/A3 caches. Hash-order the four items per category/level at seed 25232 and preassign two for fitting and two for checking. This is a new numeric MATH protocol, not an MMLU-Pro result.
- Use original pinned A/B/C and M (Qwen2.5-Math-1.5B-Instruct), one L40, BF16, identical content instructions and 384 new tokens, native chat templates. A gives a blind solution. Each B/C/M sees the same A answer and brief reasoning (up to 60 words), with no gold. Require a native final numeric `\boxed{...}` and request optional confidence for routing. If A and the recipient are both valid and disagree, run a role-neutral A adjudicator with both reasons and forward either candidate according to a literal boxed choice; balanced deterministic order. Agreement or a single valid candidate skips the judge; invalid judge output falls back to A. Count real calls, including the judge.
- Fixed pair comparison is C versus M; retain B/C as the generic diagnostic. S2 picks C or M by exact difficulty level on the fitting half; S3 picks by the same initial level plus A feedback (high if valid and stated confidence ≥70; otherwise low/unknown). Ties and strata with fewer than three fitting items fall back to S2 or, for S2, C. No fit on the check half.
- All gates must hold on checking: A/C/M each ≥95% valid, a same-level post-judge advantage reversal for M vs C with ≥3 items in both feedback strata and at least one net win in each direction, S3 adopts at least two newly correct recipient answers on genuine valid disagreement, changes at least two actual paths from S2, and net correct count is at least two above S2 and strictly above fixed C and A. Report paired correction/induced counts and cost; if any gate fails, stop, not tune. Passing would justify an independent development replication, never automatic formal rollout.

### Development dispatch

The 84-item manifest and its local label projection are stored at `runs/two-week-a3-replication-dev/`. A3 (`1174378`) and A1 (`1174379`) were submitted together for sequential single-card L40 use. Only the pinned source, development questions, and assignment were staged, not labels. A1's 42/42 split was checked against the identical question manifest on the cluster. There are 3,674 unallocated eligible MATH numeric items left (2,629 in levels 3–5); they are not a frozen validation set. The submission does not include a validation job. The scoped PyArrow-backed regression run passed 83 tests.

### A3 development decision

L40 job `1174378` completed in 55:06 with exit `0:0`. All 1,150 distinct generations and 1,176 arm slots were reconciled with the pinned prompts and decoded answers. Remote and local input/artifact hashes matched. The run and paired ledger are in `runs/two-week-a3-replication-dev/gpu-1174378/`.

| Reference vs C full (34/84) | Reference correct | Corrections / induced errors | Net pp (paired 95% interval) |
|---|---:|---:|---:|
| A first answer | 32 | 4 / 2 | +2.38 [−7.93, 12.42] |
| A+C independent, no-extra-call selector | 37 | 2 / 5 | −3.57 [−14.03, 7.29] |
| Two stochastic A generations, same selector | 36 | 3 / 5 | −2.38 [−13.52, 9.03] |
| A explanation extractor without a new call | 27 | 9 / 2 | +8.33 [−4.32, 20.05] |
| C answer-only | 20 | 15 / 1 | +16.67 [2.68, 28.78] |
| C full with numerical masking | 26 | 11 / 3 | +9.52 [−4.42, 22.39] |
| L alone | 43 | 5 / 14 | −10.71 [−25.31, 5.09] |

C alone and explanation-only each scored 21/84. B alone / answer-only / explanation-only / full / mask-all scored 6 / 18 / 22 / 27 / 19. Independent ABC covered 40/84 with oracle choice, while actual ABC plurality scored 33/84; greedy A plus two stochastic A generations scored 35/84. C full used 2 calls and averaged 620.4 input-plus-output tokens and 182.1 application bytes, versus 2 calls, 577.7 tokens and no wire payload for A+C independent selection. These are token counts across model tokenizers, not priced compute; measured generation times exclude networking and end-to-end overhead.

Outside independent ABC coverage, C full produced 1/84 new correct (1/44 among ABC misses counting invalid as incorrect). That answer was already recovered by L; A was invalid. C full recovered 0/10 when all three independent responses were valid and wrong (one-sided 95% zero-event upper bound 25.9%). Mask-all recovered 3/44 and 1/10 under the same denominators. The latter answer was also missed by L and the A extractor, but is a diagnostic single item, not evidence that the primary protocol adds general reasoning ability.

The locked approximation estimates 1,555 effective items for A and 1,713 for A+C selection. The first adequate capped equal-cell allocation would be 1,861 physical items (effective 1,713.45), so the size range is feasible. **Do not promote this protocol on this pilot.** The full handoff's small gain over A was not reproduced against either matched-call selector, and its only beyond-ABC correction disappears under the strict validity policy. This is a decision not to allocate the independent study now, not proof of no benefit. The plan consumes no new validation labels and freezes no held-out membership.

### A1 native-format stop decision

L40 job `1174379` completed in 56:49 with exit `0:0`. All 344 calls (336 solver calls and 8 A judge calls on disagreements with B), the exact 42/42 split, boxed answers, judge choices, and route decisions were independently reconciled. Artifact and input hashes matched. See `runs/two-week-a3-replication-dev/gpu-1174379/`.

| Solver on the 42 check items | Valid boxed output | At 384-token cap and invalid | Raw solver correct | Correct after selection with A |
|---|---:|---:|---:|---:|
| A | 14 | 28 | 13 | 13 |
| B | 18 | 23 | 7 | 14 |
| C | 17 | 25 | 15 | 15 |
| M | 11 | 31 | 11 | 15 |

All five frozen gates failed. A/C/M fell short of 95% valid output under the same 384-token cap. There was no supported same-level advantage reversal, no C/M disagreements between two valid answers to adjudicate against A, and no S2/S3 path changes. Both fitted policies always picked C on the check half. This gave 15/42 versus A's 13/42 (two corrections, no induced errors), both by filling invalid A responses, not by adopting a correct answer after a genuine valid disagreement. It cost two calls instead of one and 21.48 s versus 12.42 s of summed model generation per item, excluding other path costs. Fixed M also scored 15/42 but was not selected by the fitted policies. Stop this native protocol rather than adjusting the budget, parser or route on this check set. The outcome is about the tested format and budget, not an upper bound on the specialist.

No independent validation or formal evaluation was dispatched for A3 or A1. No submission or slides were changed.
