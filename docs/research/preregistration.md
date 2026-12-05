# Pre-registration (v5, frozen 2026-12-04)

Status: v5 written 2026-11-30 and frozen 2026-12-04 with the author's approval, after a dress rehearsal on development prompts. v4 followed a wall-clock pilot on development prompts (6 setups, data/pilot/); v5 follows three adversarial review rounds (docs/research/review_v4_ledger.md). No result on the test prompts has been looked at; the test logging job printed per-prompt acceptance rates into its slurm output, which has not been read. The author asked for every claim that might be reported to be tested, so the hypothesis list stays broad instead of naming one headline. Test prompt file sha256: 0636369c5cf7e78da8818a4dba85cd3a3b9592f31c02fff4a04156463c5e3b72. The freeze commit is the commit that adds docs/research/freeze_hashes.txt, which lists the source hash the test jobs check and the sha256 of every frozen input.

Changes from v3, and why:
- **Wall-clock is confirmatory.** Measured wall-clock is now the confirmatory measurement and replay is supporting. This follows the closest prior work, where measured wall-clock speedup is the headline metric; SpecDec++ is the one paper with a linear cost model, and it validates that model against wall-clock. The wall-clock arm grows from 4 to 6 setups.
- **The v3 consistency rule is dropped.** That rule called replay consistent with wall-clock if measured and predicted gains differ by at most 2 points.
  - In the pilot, H1's comparison (rule 7 against the faster of plain and Hugging Face kept) was checked on all 6 setups. Measured and predicted gains differ by more than 2 points on 4 setups with the frozen cost files, or on 5 with the same-node cost fit.
  - The causes (below) cannot be fixed by repricing.
  - Replay-versus-wall-clock agreement is now reported descriptively.
- **Three passes, the first dropped.** v3 used 2 passes and kept the last.
  - In the pilot's first pass, drafting rules took up to 21% more time per token than in the second, on 4 of 6 nodes.
  - Plain decoding changed by between −6.6% and +2.4%; it was faster in pass 1 on B300 1.5B, H200 14B and H200 7B.
  - This pattern is not explained. A pass-1-included result is therefore reported as a sensitivity, and each kept pass must pass on its own (below).
- **The tuned baselines are chosen on the same node's costs.** The fixed draft length, the fixed threshold and the threshold-or-plain choice are now picked on development logs priced with the same-node cost fit that rules 6 and 7 receive. Before, they came from the frozen cost files, sometimes fitted on another node. The fixed length timed in wall-clock is this tuned k, not k=3.
- **Different request orders per pass.** Each pass uses a different fixed request order (seeds 0, 1, 2), so the two kept passes time the persistent rules in two orders.
- **More recorded per run.** Every timed run now records a hash of its output tokens and the learner's own update time.
- **A decision rule is stated.** H1 and H2 are primary. H6 moves to supporting, since it is replay only.

## Question

Draft-length control in speculative decoding has four families of prior work:
- trained stopping heads: SpecDec++ derives a cost-dependent stopping threshold and trains a head to predict acceptance, and DISCO trains a classifier;
- training-free rules on the drafter's distribution, such as AdaEDL and SVIP (entropy) and Hugging Face's default confidence threshold with an online refit;
- bandits over configurations: BanditSpec chooses among configurations such as draft model and length, and Nightjar uses a bandit over length per batch size. Both include a length-0 arm that disables speculation;
- fixed lengths tuned offline.

Rule 7 is not a new kind of stopping criterion. Its stop test is a cost-dependent threshold on the probability that the draft so far survives, in the spirit of SpecDec++ (Theorem 4.3). It differs in three ways: acceptance is estimated by an online binned calibration of the drafter's confidence, not by a trained head; the threshold moves online with running throughput, where SpecDec++ grid-searches a fixed one; and the rule can also choose online to skip drafting.

Under greedy decoding with a separate autoregressive draft model, the feedback has this structure:
- every drafted position the target verifies yields a label (confidence, match) whatever the stopping rule does, so learning the map from confidence to acceptance needs no exploration over stopping actions. The primary rule uses these drafted-only labels. A full-information variant that also labels positions past the stop is replay only;
- the stopping action itself gets censored feedback: an early stop with everything accepted reveals one more label, not the run length, and draft cost past an unseen mismatch is seen only if drafted;
- the choice to draft at all gets one-armed bandit feedback: a plain step's value is known, confidences are seen only when drafting, and skipping also withholds labels.

The costs are not learned online. They come from an offline fit on the serving node (19 to 25 minutes of timed runs per node in the pilot). What rule 7 learns online is acceptance given confidence, and whether drafting beats plain decoding in cost-model units.

The study asks two things about this rule:
- whether, in wall-clock time, it beats Hugging Face's default rule, Hugging Face's rule kept across requests, and plain decoding where speculation pays;
- whether it stays within a stated margin of plain decoding where speculation does not pay, and of a threshold tuned offline on development data.

## Setups

- Models: draft model Qwen2.5-0.5B-Instruct; targets Qwen2.5-{1.5B, 3B, 7B, 14B, 32B}-Instruct.
- Hardware: GPU nodes A100, B300, H100, H200 and L40S.
  - Each setup's cost file comes from one job on one node; 9 of the 24 files did not record the host.
  - The A100 files come from two A100 models: SXM4 80GB for the 1.5B, 3B and 7B targets, and PCIe 80GB for 14B and 32B.
  - "H100" covers two cluster labels, h100 (1.5B to 7B targets) and h100p (14B and 32B); their cost files record the same GPU model, H100 80GB HBM3.
  - We say "GPU node" because host CPU matters in eager mode.
- Settings: greedy, batch 1, transformers 5.24.1 eager, bf16 timing, fp32 logs.
- The 24 setups are the cost files in data/cluster/cost, listed with their results in data/confirm/dev.json.
- Each setup is classified on development logs as "speculation pays" if some fixed confidence threshold beats plain decoding, otherwise "plain wins":
  - speculation pays (11 setups): A100 3B; the 14B and 32B targets on A100, B300, H100 and H200; L40S 7B and 14B;
  - plain wins: the other 13 setups.

  This is an in-sample choice over 19 thresholds on 48 prompts, so wall-clock also reports the measured best-threshold-versus-plain gain per setup. The development groups stay binding for the hypotheses. If the measured check disagrees for a setup, that is reported next to its verdicts, and the hypotheses of the other group are also read off for it by hand from the same output.

## Data

- Test: prompts/test.json, 160 prompts drawn with a fixed seed from HumanEval, GSM8K test, and Dolly open QA, general QA and creative writing without context, 40 per domain.
- Development: prompts/gate.json, 48 hand-written prompts (12 per domain), used for all design, tuning and the wall-clock pilot. Rule 7's settings went through several design iterations on these prompts, so development results are not evidence.
- 256 new tokens per prompt.

## Measurement

### Confirmatory: measured wall-clock on 6 setups

**Setups**
- speculation pays: L40S 14B, H100 (h100p) 32B, H200 14B;
- plain wins: H200 7B, A100 1.5B, B300 1.5B.

The 6 were fixed before the pilot reported here ran. v3 named two per group; two of those, H200 7B and L40S 14B, already had earlier wall-clock validation runs on development prompts. After a review of v3, H200 14B was added because replay had rule 7 mixing skipping and drafting there, and B300 1.5B because it had the worst development bound for H2. They are not a random sample of the 24, and wall-clock claims are limited to these 6.

**Prompts:** every 2nd test prompt (80; 20 per domain).

**The job.** One job per setup (cluster/confirm_wallclock.sh) does the following on one node:
1. Records the GPU, the host and the sha256 of the source, and stops if the GPU's name does not contain the setup's label. The name check cannot tell h100 from h100p, the two A100 models, or a shared slice of a GPU from a whole one, so the recorded GPU name is reported with each result.
2. Fits the cost model on development prompts.
3. Picks the fixed baselines on development logs (data/logs/<target>), priced with that fit:
   - the fastest draft length k in 1..8;
   - the fastest threshold in 0.05..0.95;
   - plain or that threshold, whichever is faster (the tuned threshold-or-plain baseline).
4. Times the rules on test prompts.

**Timing**
- Warm-up: every setting runs once at full length on one prompt before timing; rule 7 is warmed with explore 0.5 so that both its paths run.
- Passes: 3. Each pass runs the prompts in its own fixed shuffled order (seeds 0, 1, 2). Within each prompt the rules run in a seeded random order, so machine drift and any state left by the previous run spread over rules.
- Pass 1 is dropped as warm-up. A prompt's time and output length are the means over passes 2 and 3.
- Persistent rules reset their state at the start of each pass.

**Rules timed**
- plain;
- fixed tuned k;
- Hugging Face refit, reset per request and kept across requests;
- the tuned fixed threshold;
- cost-aware without skipping, persistent;
- rule 7, persistent.

**Recorded per run:** seconds (cuda synchronised around generate, prefill included), output length, a hash of the output tokens, and, for rules run through the patched generator, drafting rounds, drafted tokens, skipped rounds, drafter cache rebuilds and the learner's own update time.

**Comparison metric.** bf16 outputs can differ between rules, so rules are compared on time per generated token. The gain of rule a over b is (Σ time_b / Σ tokens_b) / (Σ time_a / Σ tokens_a) − 1, summed over prompts. This is total tokens over total time, as in BanditSpec's released code and PEARL's HumanEval and GSM8K scripts. Spec-Bench instead averages per-question token rates.

### Supporting: replay on 24 setups
- Exact replay of Hugging Face assisted generation on fp32 test logs, priced by each setup's cost model:
  - time = per_call·[any drafting] + per_round·(drafting rounds) + per_draft·(drafted tokens) + plain_per_token·(plain steps);
  - fitted on development timings (last repeat) and not refitted on test: plain_per_token is total plain time over total plain tokens, the other three are a least-squares fit on assisted runs.
- Groups and the tuned threshold-or-plain choice are fixed on development logs with the frozen cost files (data/confirm/dev.json).
- Replay describes fp32 decoding. In the pilot, 68% to 85% of bf16 timed runs differed somewhere from the fp32 logged text. Replay results are therefore claims about fp32 behaviour priced by the cost model, not evidence for the wall-clock claims.

### Replay versus wall-clock (descriptive)
For each wall-clock setup, report:
- measured gains next to replay-predicted gains, under both the same-node cost fit and the frozen cost files;
- each rule's measured over predicted token rate (predictions run persistent rules in the last pass's order);
- each rule's measured time over the time priced from its own live counts;
- live counts against replay counts (scripts/pilot_pricing.py and scripts/pilot_behaviour.py).

The pilot (24 development prompts, 2 passes) found:
- **Pricing from live counts.** Pricing given live behaviour is mostly accurate for the 5 rules with live counts: plain, Hugging Face kept, the threshold, rule 6 and rule 7. Fixed k and Hugging Face reset record no counts.
  - In the kept pass, each was within 3.3% of the time priced from its live counts on A100, H100, H200 14B and L40S.
  - On H200 7B the same holds except for rule 7, which ran 6.0% faster than priced.
  - On B300 every rule, plain included, ran 2.1% to 6.6% slower than priced, a node-level shift.
- **Skip and rebuild costs.** A refit on both passes with separate skip and cache-rebuild terms gave a skip cost within 9% of plain_per_token (A100 24.5 vs 24.0 ms; B300 21.4 vs 19.6 ms; H200 14B 21.2 vs 22.5 ms; H200 7B 13.3 vs 14.0 ms), so skipped rounds are not grossly mispriced. Rebuild cost could not be pinned down: at most 103 rebuilds per pass and 8 per prompt.
- **H200 14B behaviour.** On H200 14B, where rule 7 mixes skipping and drafting, the live bf16 rule drafted 9% fewer tokens and skipped 13% more rounds than fp32 replay predicted. Measured, rule 7 lost 3.7% to the tuned threshold, where replay predicted a 2.9% gain (same-node costs; 1.2% with the frozen cost file).

The dress rehearsal ran the final job script and protocol (3 passes, 24 development prompts) on H200 14B (node4300) and L40S 14B (node4305); output in data/rehearsal/. It found:
- **Job.** Both jobs completed, in 1 h 12 min and 1 h 25 min, of which 45 and 56 min were timed generation. The recorded GPU matched the label. Same-node tuning chose the same thresholds as data/confirm/dev.json (0.8 and 0.65), with fixed k=2 and k=4.
- **Pricing from live counts.** In the kept passes, L40S was within 3.4% for every rule with live counts. On H200, plain, the threshold, rule 6 and Hugging Face kept were within 5.0%, and rule 7 ran 7.3% and 8.3% slower than priced.
- **Pass 1.** On H200, drafting rules ran 17.5% to 20.8% slower than priced in pass 1, and plain 4.0% slower. L40S showed no such pattern.
- **H200 14B behaviour.** Live rule 7 drafted 21% fewer tokens and skipped 26% more rounds than replay predicted. Measured, rule 7 lost 2.9% to the tuned threshold (bound −4.8%), where replay predicted a 5.5% gain with same-node costs, so H7 failed there, as in the pilot. H7 passed on L40S 14B (+1.4%, bound +0.3%).
- **Hypotheses.** H1, H3, H5 and H9 passed on both setups. H4 failed on H200 14B (+4.3%, bound −0.3%; bound +1.0% with update time removed) and passed on L40S 14B. H2 and H8 have no rehearsal setup (both are plain-wins hypotheses), and H6 is replay only.
- **Update time.** Hugging Face kept spent 1.6 to 2.2 s per pass in its refit; rules 6 and 7 at most 0.1 s.
- **Identical outputs.** The pairwise identical-output sets held 1 to 12 of the 24 prompts. On H200 the points on those sets went against two passes: H1 −12.5% on 2 prompts and H9 −5.9% on 3 prompts.
No hypothesis, margin, rule or analysis was changed after the rehearsal.

## Rules (frozen at the freeze commit)

1. Plain decoding.
2. Fixed draft length:
   - k in 1..8, and the per-domain hindsight best over plain and k = 1..8 on test logs, a ceiling for stationary and domain-contextual choices of length (replay);
   - in wall-clock, the k tuned on development logs.
3. Greedy/UCB over k in 0..8, persistent; not a reimplementation of BanditSpec or Nightjar. Replay only.
   - The exploration bonus is chosen per setup on development logs from {0, 0.03, 0.1, 0.3, 1} (data/confirm/dev.json).
   - It is 0 (greedy after one pull per arm) on 18 of 24 setups.
4. Hugging Face refit as shipped, meaning the default configuration (constant schedule, up to 20 draft tokens, threshold 0.4 with refit, state reset per request), and the same with state kept across requests. Kept across requests, its roc refit runs on the whole history every round. That CPU time counts as part of the rule, and a sensitivity removes it (below). As shipped, the rule runs through Hugging Face's own code, so its update time is not recorded and is not removed in that sensitivity. The kept variant and rules 6 and 7 run through the patched candidate generator.
5. Fixed threshold or plain, tuned on development logs, and the per-domain hindsight best over plain and thresholds 0.05..0.95 on test logs, a ceiling (replay).
6. Cost-aware rule without skipping, drafted-only labels, reset and persistent.
7. Cost-aware rule with skipping (primary), drafted-only labels, persistent across requests:
   - plain_ratio from the cost model;
   - explore 0.02;
   - optimistic prior of 3 rounds at twice the plain rate;
   - discount 0.98.

   A reset variant and a full-information-label variant are reported (replay).
8. Per-round oracle (replay).

Rules 6 and 7 receive the setup's cost model; there is no per-setup threshold search. Persistent rules run in 20 fixed request orders (seeds 0-19) in replay. Code: src/llm_serving_engine/{policies,replay,gate,cost,analysis,summary,logs,confirm,wallclock,hf_rule}.py at the freeze commit.

## Hypotheses

**Pass rule.**
- In wall-clock, a setup passes a hypothesis when the one-sided 95% bootstrap bound of the gain beats the margin and the point estimate of each kept pass (pass 2 and pass 3) also beats it.
- In replay, only the bound applies.

**Decision rule.**
- A hypothesis is supported only if every setup in its group passes. This intersection rule needs no multiplicity correction.
- H1 and H2 are primary; the others are secondary. H1 and H2 concern different groups and are each tested and reported on their own at the 5% level; neither depends on the other.
- Setups that share a target share prompts, so per-setup results are not independent replications.

**Margins.**
- Margins are 0 for H1, H3, H4, H5, H6 and H8, −6% for H2, and −3% for H7 and H9.
- The −6% and −3% margins were set after seeing the development replay, and before the pilot; they were not changed after the pilot.
- For H2, H7 and H9 the reported result is the bound itself ("rule 7 loses at most X%"), with the margins stated as chosen after the development replay.

**Hugging Face refit cost.** Hugging Face kept across requests reruns its roc fit on its whole history every round, so its CPU cost grows with the number of prompts. H1, H4 and H5 are supported without qualification only if the bound also beats the margin with every rule's learner update time removed (update_time_removed in the output). Otherwise they are reported as "supported only with Hugging Face's refit cost included".

**Results listed below.** Each hypothesis gives the point estimate range, the worst one-sided bound and the failures for two sources:
- "dev": replay on development logs (data/confirm/dev.json);
- "pilot": wall-clock on 24 development prompts with 2 passes, the last kept; thresholds from data/confirm/dev.json, fixed k=3 (data/pilot/confirm_pilot.json).

### Confirmatory (wall-clock, 6 setups; replay on 24 setups as support)
- H1 (primary), speculation pays: rule 7 faster than the faster of plain and Hugging Face kept across requests; bound > 0.
  - Dev 11/11: +3.9% to +9.1%, worst bound +1.5%.
  - Pilot 3/3: +4.9% to +7.7%, worst bound +1.0% (H200 14B). With pass 1, H200 14B's pass-1 point is −2.1%.
- H2 (primary), plain wins: rule 7 loses at most 6% to plain; bound > −6%.
  - Dev 10/13: −5.7% to +0.1%, worst bound −9.8%; fails B300, H100 and L40S 1.5B.
  - Pilot 3/3: −3.1% to −1.7%, worst bound −4.0% (H200 7B). Pass-1 points: B300 1.5B −9.5%, H200 7B −7.1%.
- H3, speculation pays: rule 7 faster than Hugging Face as shipped; bound > 0. Hugging Face as shipped is untuned (cap 20, threshold 0.4), so this is a comparison with the default, not with a strong baseline.
  - Dev 11/11: +11.6% to +24.5%.
  - Pilot 3/3: +14.0% to +21.1%.
- H4, all setups: keeping Hugging Face's state across requests beats resetting it; bound > 0.
  - Dev 24/24: +6.2% to +11.3%.
  - Pilot 6/6: +5.8% to +15.5%, worst bound +1.3% (A100 1.5B).
- H5, all setups: cost-aware without skipping (persistent) faster than Hugging Face kept across requests; bound > 0.
  - Dev 24/24: +4.3% to +17.7%.
  - Pilot 6/6: +7.1% to +20.3%.
- H7, all setups: rule 7 loses at most 3% to the threshold-or-plain baseline tuned offline on the hand-written development prompts, which differ in distribution from the test prompts; bound > −3%. In the plain-wins group the tuned baseline is plain in all 13 setups on the frozen costs (same-node tuning could differ), so there H7 is H2 with a tighter margin.
  - Dev 15/24: −5.7% to +2.5%; fails all five 1.5B setups, A100, B300 and H100 7B, and L40S 3B.
  - Pilot 3/6: −3.7% to +1.8%; fails B300 1.5B, H200 7B and H200 14B.
- H8, plain wins: rule 7 faster than cost-aware without skipping; bound > 0.
  - Dev 13/13: +6.0% to +22.1%.
  - Pilot 3/3: +8.8% to +18.7%.
- H9, speculation pays: rule 7 loses at most 3% to cost-aware without skipping; bound > −3%.
  - Dev 11/11: −2.2% to +2.8%, worst bound −2.9%.
  - Pilot 2/3: −0.7% to +0.3%; fails H200 14B (bound −3.9%).

### Supporting (replay only)
- H6, speculation pays: rule 7 faster than greedy/UCB over k in 0..8 (bonus tuned on development logs); bound > 0.
  - Dev 11/11: +4.1% to +19.0%, worst bound +1.7%.

### Descriptive (estimate and interval, no pass/fail)

**Wall-clock**
- rule 7 against the tuned threshold-or-plain baseline with margin 0;
- rule 7 against the tuned fixed k;
- the tuned fixed threshold against plain, the measured group check;
- every confirmatory comparison:
  - with pass 1 included;
  - with each rule's learner update time removed;
  - per pass;
  - on the prompts where the rule and its comparators gave the same output in every kept pass, with that prompt count. In a 4-prompt smoke run such sets were empty for 5 of the 7 timed hypothesis comparisons, so this check may be uninformative, and that is stated here in advance;
- each rule's output identity rate against plain bf16, and its total output length over plain's.

**Replay**
- rule 7 against:
  - both per-domain hindsight ceilings;
  - its reset variant;
  - its full-information-label variant;
  - the oracle;
- Hugging Face kept across requests against plain;
- cost-aware without skipping against the faster of plain and Hugging Face kept;
- rule 7 run once in file order, which presents one domain after another (a drifting stream), against the tuned threshold-or-plain baseline and against its own shuffled-order result.

**Per-call-cost sensitivity.** Rule 7 against plain with the per-call cost removed from pricing. The fitted per-call cost is poorly identified (negative on some nodes), and it decides much of a mostly-skipping rule's loss to plain. On development logs, without it, the plain-wins results become −1.3% to −0.7% for the 1.5B and 7B targets and +0.7% to +1.7% for the 3B target.

**Other**
- the replay-versus-wall-clock reports above;
- bf16 versus fp32 acceptance on development prompts for the 1.5B and 7B targets, from the bf16 development logging run.

## Statistics

- Unit: the prompt.
- Bootstrap: paired over prompts, 10,000 resamples, stratified by domain, on the ratio of total time (replay) or of time per generated token (wall-clock).
- Replay:
  - each resample also refits the cost model on resampled development timing prompts, while rule behaviour stays fixed at the point fit;
  - hindsight choices are re-selected inside each resample;
  - persistent rules use per-prompt time averaged over the 20 orders, and resamples reuse those per-prompt times.
- Wall-clock:
  - the per-prompt time is the mean over the two kept passes, which ran in two different orders;
  - resamples reuse per-prompt times;
  - the interval leaves out pass-to-pass timing noise, which is why each kept pass must also pass.
- Code:
  - src/llm_serving_engine/confirm.py produces every hypothesis test and descriptive estimate; its development output is data/confirm/dev.json and its pilot output is data/pilot/confirm_pilot.json;
  - the replay-versus-wall-clock diagnostics come from scripts/pilot_pricing.py and scripts/pilot_behaviour.py.

### Commands on test, after the freeze
- **Replay:** `uv run python -m llm_serving_engine.confirm --cost-dir data/cluster/cost --log-dir data/cluster/logs_test --tuned data/confirm/dev.json --out data/confirm/test.json`
- **Wall-clock jobs:** for each of the 6 setups, `sbatch -t 05:30:00 -p <partition> --gres=gpu:<type>:1 cluster/confirm_wallclock.sh <gpu> Qwen/Qwen2.5-<size>-Instruct data/logs_test data/test_wallclock`. The job refuses to run if the source (package, job script, diagnostic scripts) differs from the frozen hash, a test log folder is incomplete, or the GPU does not match the label. The first job per setup that completes counts; a job is rerun, on another node, only if it does not complete (crash, timeout, preemption, lost GPU), and a completed run is never discarded. Every attempt is listed under Deviations.
- **Wall-clock analysis:** `uv run python -m llm_serving_engine.confirm --wallclock data/test_wallclock/wallclock_*.json --cost-dir data/cluster/cost --log-dir data/cluster/logs_test --tuned data/confirm/dev.json --every 2 --out data/confirm/test_wallclock.json`
- **Diagnostics:** `uv run python scripts/pilot_pricing.py data/test_wallclock` and `uv run python scripts/pilot_behaviour.py data/test_wallclock data/cluster/logs_test`

## Known limits

- **Scope:** greedy only; batch 1; one model family.
- **Engine:** Hugging Face eager mode, where per-step overhead dominates small targets, so the plain-wins share and cost ratios may not carry over to compiled engines such as vLLM.
- **Wall-clock coverage:** 6 GPU-target setups, one node each, 80 prompts, persistent rules in two request orders, 256 tokens.
- **Prior work:** prior work times more prompts (Spec-Bench uses 480). No learned or entropy-based competitor is reimplemented or timed: SpecDec++, DISCO, AdaEDL, SVIP, BanditSpec and Nightjar are all untested here, and so is Hugging Face's non-default "heuristic" draft-length schedule. The only bandit comparison (H6) is a home-made baseline in replay.
- **Stationary streams:** every timed pass and all 20 replay orders are uniform shuffles of the prompts. A constant threshold is the natural winner on a stationary stream; the case for an online rule is drift, which is covered only by one descriptive replay run in domain order.
- **Hyperparameters:** rule 7's explore rate, discount and prior were chosen on the same 24 node-target setups; only the prompts are held out.
- **Not lossless against plain bf16:** in the 4-prompt smoke run, 12% to 75% of a speculative rule's bf16 outputs matched plain bf16 output, depending on the rule. The timed system is therefore not claimed to be lossless; exactness is shown in fp32 only.
- **Tuning and distribution shift:** the offline baselines are tuned on 48 hand-written development prompts, while test prompts come from benchmarks. An online rule can adapt to that shift and an offline threshold cannot. That is part of what is being compared, but it favours rule 7 relative to an in-distribution tuned threshold. The per-domain hindsight ceilings in replay bound the size of this effect.
- **Pass-to-pass noise:** the wall-clock interval does not cover it; the per-pass rule and per-pass reports address it.
- **Replay fidelity:** replay uses fp32 logs while timing runs in bf16, and most timed runs differ from the logged text somewhere.
- **Cost model:** fitted on short development prompts, while test prompts are longer; the per-call cost is poorly identified.
- **Dependence on the cost fit:** rules 6 and 7 decide in cost-model units and do not measure time online, so they are only as good as the fit. In a smoke run of the timing job with a cost file that did not match its node (4 development prompts, data/smoke/; the run did not record its GPU), plain ran 60% slower than priced, and rule 7 skipped 863 of 896 rounds while the fixed threshold was 28% faster than plain. The confirmatory jobs fit costs on the same node minutes before timing.

## Deviations

None yet.
