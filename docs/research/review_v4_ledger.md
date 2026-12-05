# Review of pre-registration v4: objections and replies

Round 1, 2026-11-30, by an unprimed reviewer agent. Status: changed / defended / limitation.

| # | Objection | Reply | Status |
|---|---|---|---|
| F1 | H1/H2 pilot verdicts depend on dropping pass 1, chosen after the pilot; plain was 3-7% faster in pass 1 on 3 nodes; the interval leaves out pass noise | Each kept pass's point must also clear the margin; the pass-1-included result and per-pass points are reported; the unexplained pass-1 pattern is stated | changed |
| F2 | Frozen artefacts not under version control; dev.json and cost files git-ignored | Freeze commit; sha256 of dev.json, ucb_bonus_dev.json, cost files and pilot files in docs/research/freeze_hashes.txt | changed |
| M1 | Question overclaims; tuned threshold only tested for non-inferiority; no tuned fixed k timed | Question rewritten; rule 7 vs tuned threshold at margin 0 reported; fixed k is now tuned on dev per node and timed | changed |
| M2 | Margins fitted to dev | Kept, labelled as set after dev; every bound also reported against 0. A margin re-chosen now would be no less post hoc | defended + labelled |
| M3 | No decision rule; 33 uncorrected tests | Intersection rule (every setup in group must pass); H1 and H2 primary | changed |
| M4 | Tuned threshold priced with another node's costs; offline tuning on hand-written dev prompts vs benchmark test | Fixed baselines retuned per node with the same-node fit. A threshold tuned on test prompts is not added: tuning on test is the hindsight ceiling already reported in replay; the dev/test shift is stated as a limit | changed / limitation |
| M5 | HF kept's refit cost grows with history | It is HF's own algorithm kept across requests, so its CPU time is part of the rule; update time is now recorded and a sensitivity removes it. A windowed history would be a new rule, not HF's | defended + sensitivity |
| M6 | Persistent learners timed in one order | Each pass uses a different order; the two kept passes cover two orders. Replay already averages 20 orders | changed |
| M7 | bf16 outputs diverge and are not auditable | Output hash per run; identity rate per rule and a result on identical-output prompts reported | changed |
| M8 | Replay describes fp32, not bf16 | Stated; replay is not used as evidence for wall-clock claims | limitation |
| M9 | Group assignment is an in-sample max | Measured best-threshold-vs-plain gain reported per setup; dev groups binding; both ways if they disagree | changed |
| M10 | H6 is replay only yet confirmatory; UCB bonus 0 on 18/24 | H6 moved to supporting; baseline renamed greedy/UCB | changed |
| minor | counts include skipped rounds | drafting rounds now reported as rounds minus skipped | changed |
| minor | threshold passed by hand to the job | removed; tuned in the job | changed |
| minor | commands not pre-registered | listed in the pre-registration | changed |

Round 2, 2026-11-30, by a second reviewer agent (verdict: freeze after listed fixes).

| # | Objection | Reply | Status |
|---|---|---|---|
| M2 | Bound against 0 is uninformative for non-inferiority | Non-inferiority results are stated as the bound itself, margins labelled as chosen after dev | changed |
| M4 | No wall-clock measurement bounds the dev/test shift | H7 worded as a threshold tuned offline on out-of-distribution development prompts | changed |
| N1 | H1, H4 and H5 depend on prompt count through HF kept's growing refit cost | Supported without qualification only if they also pass with update time removed; computed in verdicts | changed |
| N2 | The cuda/bf16 path of the new job has never run | Smoke job on cuda (dev prompts, 3 passes) run through confirm and both scripts before the freeze | changed |
| N3 | Missing or partial logs silently mis-tune or time other prompts | wallclock asserts 48 development logs; the job checks 160 test logs | changed |
| N4 | HF reset's update time is not recorded; native vs patched path | Stated | limitation |
| N5 | Rerun rule not objective | First completed job counts; reruns only on non-completion; every attempt listed | changed |
| N6 | Predictions use the last pass's order only | Stated (descriptive only) | limitation |
| N7 | Identical-output filter compares with plain in the same pass | Stated | limitation |
| N8 | Source hash printed, not enforced; SBATCH -t contradicts | Job checks the source hash against docs/research/freeze_hashes.txt; -t 05:30:00 | changed |
| N9 | Test logging printed acceptance rates to slurm output | Stated that it has not been read | changed |
| N10 | predicted_times replays HF kept in 20 orders and discards them | Slow but no effect on numbers | defended |
| - | scripts/pilot_behaviour.py crashed on new files; stale confirm_pilot.json; per-domain line without code | Fixed; regenerated; line dropped | changed |

Round 3, 2026-11-30, by a third reviewer agent reading without the ledger first (verdict: freeze after listed fixes; returns on document review have diminished).

| # | Objection | Reply | Status |
|---|---|---|---|
| M-A | Smoke ran on another GPU type; label not tied to hardware; cost-fit step not exercised | GPU name and host written to the output; job stops if the GPU does not match the label; two dress rehearsals through the real script | changed |
| M-B | Joint identical-output set will be empty | Now pairwise per comparison with the prompt count; length ratio against plain added; stated in advance that it may be uninformative | changed |
| M-C | Rule 7 does not learn cost online | Question reworded; dependence on the cost fit and its cost stated. A frozen-cost arm is not added: with 7 timed rules the slowest job is already near 4 h of the 5.5 h limit | changed / defended |
| M-D | Related-work framing omits families; HF heuristic schedule; label bullet describes full information | Question rewritten around four families and drafted-only labels; untested competitors and the heuristic schedule named as limits. The heuristic schedule is not timed: it is not the default, and the time budget is the same as above | changed / limitation |
| M-E | Cyclic rotation gives each rule a fixed predecessor | Seeded random rule order per prompt | changed |
| M-F | Choice of the 6 setups not stated | Stated, with the reason for each addition; claims limited to these 6 | changed |
| M-G | Online rule tested on stationary streams only | Stated as a limit; one descriptive replay run in domain order added | limitation + changed |
| minor | UCB bonus zero count is 18, not 19 | Fixed | changed |
| minor | dev_table.txt stale; dev.json predates the code | Table no longer cited; dev.json regenerated and compared | changed |
| minor | Hash check skippable and covers src only | Mandatory on test logs; covers package, job script and scripts | changed |
| minor | No checkpoint after each pass | Not added: a partial file cannot be used under the 3-pass protocol, and the rerun rule covers non-completion | defended |
| minor | Update-time verdict checks only the bound | Stated in the decision rule | limitation |
| minor | Two primaries | Each tested on its own at 5% | changed |
| minor | Hyperparameters tuned on the same setups; not lossless in bf16 | Stated as limits | limitation |

Dress rehearsal, 2026-11-30 (data/rehearsal/): H200 14B and L40S 14B ran the final job end to end on development prompts. No code or design change followed. Findings are listed in the pre-registration under "Replay versus wall-clock".
