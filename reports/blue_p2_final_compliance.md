# Blue P2 final compliance and handoff

> November 8 Blue handoff snapshot. Statuses below describe that stage of the project. See the [final comparison and remaining work](../README.md).

Audit date 2026-11-08. **GO — ready for Attack Testing.** This certifies the approved fixed-budget Blue P2 deliverables, not completion of the full project.

## Sources and status scope

- **C** — authoritative Canvas project/data/PR2 excerpts supplied in the audit request. They identify B1, the three 50k splits, the shared hold-out requirement, and PR2 methodology/implementation focus (10 points, November 17, 2026, 11:59 PM). Live Canvas pages and grade records were not independently retrieved.
- **P** — actual submitted B1 Progress Report 1, page 1, supplied by the user and read in full. Filename/hash are in [source notes](sources/SOURCE_NOTES.md). This is B1 adversarial defense, not the B3 Neural Cleanse example. Original PDF remains local.
- **W** — working project overview, pages 1–3, identified in [source notes](sources/SOURCE_NOTES.md). This is the team's plan and transcription of Canvas criteria, subordinate to C. Original PDF remains local.
- **L** — later explicit team/user approvals in this working session locking Public-only training, Blue evaluation only, fresh Net, and fixed epsilon 8/255.
- **E** — current code, checkpoints, original logs, CSV, hashes, validation, and new frozen-model Public evaluation.
- **R** — past B1 presentation inside Spring2026.zip, read as reference only, including its black-box/white-box distinction and clean+PGD training. Its metrics and detector are outside this experiment.

COMPLETE means the precise row has evidence. Broad performance rows remain PENDING when only clean performance exists. NOT APPLICABLE identifies superseded scope or illustrative methods, not an experiment that was executed.

## Canvas grading criteria

| Requirement | Source | Status | Evidence | Owner/Next Step |
|---|---|---|---|---|
| Threat model — Who | C, P p1 | COMPLETE | External/adversarial user of the deployed CIFAR classifier; README | Blue documentation |
| Threat model — Where | C, P p1 | COMPLETE | Input-image perturbation at inference/query time; no training modification | Blue documentation |
| Attack goal — What | C, P p1 | COMPLETE | Visually similar perturbations causing untargeted misclassification | Attack Testing documents any later targeted objective |
| Attacker capability — How | C, P p1 | COMPLETE | Black-box queries, observe predictions, Public surrogate/transfer possibility; no weights/private Blue/defense settings | README and ATTACK_HANDOFF.md |
| Defense methodology | C, P, L | COMPLETE | Fresh-Net clean+PGD mean CE, fixed raw-pixel L-infinity PGD, README | Benjamin / Blue P2 |
| Defense implementation | C, W p2, E | COMPLETE | train_pgd_at.py, smoke tests, final checkpoint, recorded code at 7c8f769 | Benjamin / Blue P2 |
| Attack methodology/implementation | C, W p2 | PENDING | Concepts and evaluation contract documented; actual FGSM/PGD evaluation absent | Nikhith / Hannah, Attack Testing |
| Public-data performance, full clean/attack coverage | C | PENDING | Clean measured for both models; Public attacks absent | Attack Testing owns attack coverage |
| Defender-only performance, full clean/attack coverage | C | PENDING | Blue clean results recorded; Blue FGSM/PGD absent | Attack Testing |
| Attacker-only performance | C | PENDING | Red batch 4 excluded from Blue code | Authorized Red/Attack stage |
| Shared hold-out performance | C | NEEDS INSTRUCTOR CLARIFICATION | Both teams must share a hold-out; identity and access protocol unresolved | Instructor / final evaluation |

## Submitted PR1 crosswalk

| Requirement | Source | Status | Evidence | Owner/Next Step |
|---|---|---|---|---|
| CNN for image classification | P p1 opening paragraph | COMPLETE | Same Net in model.py for both models | Blue P1/P2 |
| CIFAR-10 application | P p1 opening paragraph | COMPLETE | Official batch loader, 32x32 RGB, 10 logits | Blue P1/P2 |
| Blue defense against adversarial examples | P p1 opening paragraph | COMPLETE | PGD-AT trained and checkpoint saved | Benjamin |
| Unknown exact attacker method; defense across multiple attack types | P p1 opening paragraph | PENDING | Defense is implemented; empirical multi-attack resilience unmeasured | Attack Testing FGSM/PGD |
| Small perturbations, human-similar image, incorrect class | P p1 paragraph 2 | COMPLETE | Threat documented; training budget/clamp implemented | Attack Testing assesses efficacy |
| Black-box query/prediction access | P p1 paragraph 2 | COMPLETE | README threat model; white-box internal benchmark separately labeled | Blue documentation |
| Exact weights unavailable to attacker | P p1 paragraph 2 | COMPLETE | Declared threat assumption; internal evaluator can load checkpoints | Team preserves distinction |
| Exact defense settings unavailable to attacker | P p1 paragraph 2 | COMPLETE | Real-attacker assumption separated from trusted-team handoff | Team |
| Blue data private from attacker | P p1 paragraphs 2–3, Dataset Usage | COMPLETE | Declared access rule; raw Blue data absent from Git | Team controls sharing/access |
| Public data available for surrogate learning | P p1 paragraph 3 | COMPLETE | Capability documented; surrogate evaluation is not claimed complete | Attack Testing decides transfer work |
| Potential surrogate transfer via FGSM/I-FGSM, JSMA, PGD | P p1 paragraph 3 | COMPLETE | Documented examples of attacker capability, not required Blue algorithms | Attack Testing |
| JSMA implementation as a Blue deliverable | P p1 illustrative list | NOT APPLICABLE | PR1 says attacker “could potentially” use these methods | No Blue scope expansion |
| Attacker cannot modify weights | P p1 paragraph 3 | COMPLETE | Evasion threat restriction explicitly documented | Team |
| Attacker cannot modify training algorithm | P p1 paragraph 3 | COMPLETE | Evasion threat restriction explicitly documented | Team |
| Attacker cannot modify training dataset | P p1 paragraph 3 | COMPLETE | Evasion threat restriction explicitly documented | Team |
| Public model development/training | P p1 Dataset Usage | COMPLETE | Corrected loaders use batches 1–3 only | Blue |
| Public initial attack/defense testing | P p1 Dataset Usage | PENDING | Public PGD generation in training and frozen clean evaluation complete; separate Public attack benchmarking unmeasured | Attack Testing |
| Blue used for private validation/final evaluation | P p1 Dataset Usage; L | COMPLETE | Intentionally narrowed to evaluation after training; no Blue selection/tuning | Explain narrowing in PR2/final report |
| Red data excluded from Blue | P p1 Dataset Usage | COMPLETE | No batch-4 read in comparison workflow | Blue |
| PGD-AT primary defense | P p1 Implementation Plan | COMPLETE | train_pgd_at.py and defended_pgd_at.pt | Benjamin |
| PGD examples generated during training | P p1 Implementation Plan | COMPLETE | Random start, seven input-gradient ascent/projection steps per batch | Benjamin |
| Mixture of clean and adversarial examples | P p1 final paragraph | COMPLETE | Equal-weight mean CE over concatenated copies | Benjamin |
| Madry robust-optimization/first-order rationale | P p1 Implementation Plan and reference [1] | COMPLETE | Accurate ICLR 2018 citation; no true-worst-case guarantee claimed | Report team |
| Epsilon-spread across strengths | P p1 final paragraph; L | NOT APPLICABLE | **Intentionally changed** to later approved fixed epsilon 8/255. Epsilon-spread was not executed. | Disclose change in PR2/final report; optional future work only if newly authorized |
| Avoid overfitting to one strength / improve black-box robustness | P p1 motivation | PENDING | Motivation, not an established result. No multi-epsilon or transfer robustness measurements | Attack Testing / future scope |

The fixed-budget choice is a documented change from PR1, justified by the later locked, reproducible single-budget comparison. README identifies the exact report wording to change. It is not evidence that epsilon-spread was completed. Blue's PR1 “held-out” terminology denotes a private defender split and does not identify the course's shared official hold-out.

## Instructor feedback and Blue deliverables

| Requirement | Source | Status | Evidence | Owner/Next Step |
|---|---|---|---|---|
| PR1 regular-vs-defense clean accuracy difference | Supplied feedback, E | COMPLETE | 82.36% vs 73.65%, **-8.71 percentage points** on identical Blue 10k | Prominently include in report |
| P1 comparable baseline trained | W p2, L, E | COMPLETE | Public-only 30 epochs; original log; a7b075d | Blue P1 / corrected comparison |
| P1 checkpoint saved | W p2, E | COMPLETE | baseline_public.pt and SHA-256 | Blue |
| P1 clean Blue accuracy | W p2, E | COMPLETE | 8,236/10,000 | Blue |
| P1 preprocessing/load contract | W p2 | COMPLETE | Raw [N,3,32,32], internal normalization, strict-load examples | README/handoff |
| P2 verify original architecture/checkpoint | W p2, E | COMPLETE | Identical Net/Block definitions, strict historical and comparison loads | Blue P2 |
| P2 implement PGD-AT | W p2, E | COMPLETE | train_pgd_at.py | Benjamin |
| P2 decide/document epsilon, alpha, steps, epochs | W p2, L | COMPLETE | 8/255, 2/255, 7, 30; remaining settings documented | Benjamin |
| P2 train defended CNN | W p2, E | COMPLETE | 30 CSV epochs, 7,050 updates | Benjamin |
| P2 save final defended checkpoint | W p2, E | COMPLETE | defended_pgd_at.pt, final epoch, recorded hash | Benjamin |
| P2 clean Blue accuracy | W p2, E | COMPLETE | 7,365/10,000 after save | Benjamin |
| P2 PGD correctness smoke tests | E | COMPLETE | results/handoff_smoke_test.txt | Blue P2 |
| P2 data-leakage audit | L, E | COMPLETE | Source/log checks in results/handoff_validation.txt | Blue P2 |
| P2 checkpoint/hash/forward verification | E | COMPLETE | results/handoff_validation.txt and checksums.txt | Blue P2 |
| P2 push code/model/docs and load/test handoff | W p2, E | COMPLETE | Published audit history and ATTACK_HANDOFF.md | Blue P2 |
| Public clean accuracy, frozen comparison models | C, E | COMPLETE | results/public_clean_results.json; 100.00% and 99.7667% on Public 30k | Descriptive training-set reporting only |

## Attack Testing

| Requirement | Source | Status | Evidence | Owner/Next Step |
|---|---|---|---|---|
| FGSM baseline | W p2 | PENDING | No attack result in current repository | Nikhith Kesa |
| FGSM defended | W p2 | PENDING | No attack result in current repository | Nikhith Kesa |
| I-FGSM scope clarification | W p1 role heading | PENDING | W names FGSM/I-FGSM; detailed checklist names FGSM/PGD | Nikhith / team confirms scope |
| PGD baseline | W p2 | PENDING | No attack result in current repository | Hannah Wilson |
| PGD defended | W p2 | PENDING | No attack result in current repository | Hannah Wilson |
| Record attack settings | W p2 | PENDING | Handoff lists epsilon/alpha/iterations/start/restarts/objective/mode/count | Attack Testing |
| Fair same-sample comparison under attacks | W p2 | PENDING | Contract exists; execution/results pending | Attack Testing |
| Black-box transfer/query empirical results | P p1 possible capability | PENDING | Threat assumption exists; no executed transfer/query benchmark claimed | Team decides required coverage |

## Progress Report 2

| Requirement | Source | Status | Evidence | Owner/Next Step |
|---|---|---|---|---|
| Methodology/implementation evidence | C, W p1 | COMPLETE | Code, methods, logs, notes | Blue content ready |
| Dataset setup | W p3 | COMPLETE | reports/progress_report_2_notes.md | Integrate into submission |
| Baseline explanation | W p3 | COMPLETE | Architecture/settings/checkpoint/result in notes | Report team |
| Attack methodology section, established concepts | W p3 | COMPLETE | FGSM/PGD concepts and fair-evaluation contract in notes | Attack Testing supplies executed settings/results |
| PGD-AT explanation | W p3 | COMPLETE | Random start, projection, clamp, BN, equal-weight objective | Report team |
| Hyperparameter table | W p3 | COMPLETE | LR, optimizer, batches, epochs, epsilon/alpha/steps/start/norm/bounds | Report team |
| Preliminary results | W p3 | COMPLETE | Blue and Public clean tables, loss provenance | Report team |
| Pending-work statement | W p3 | COMPLETE | Attack, Red, hold-out, integration owners explicit | Report team |
| References | P, C dataset source | COMPLETE | Madry ICLR 2018, Krizhevsky 2009, FGSM primary source | Report team |
| Reflect PR1 changes and instructor feedback in submitted prose | P, L | PENDING | README change table and evidence ready | Report team integrates |
| Final PR2 writing/review/submission | C | PENDING | Notes are an evidence sheet; no submitted PR2 artifact | Team; Nov 17, 11:59 PM |

## Final project and class-plan coordination

| Requirement | Source | Status | Evidence | Owner/Next Step |
|---|---|---|---|---|
| Final shared hold-out performance | C | NEEDS INSTRUCTOR CLARIFICATION | Identity/protocol unknown | Instructor / final evaluation |
| Final attacker-only performance | C | PENDING | Blue remains blind to Red | Authorized Red/Attack stage |
| Final defender-only clean/attack performance | C | PENDING | Clean complete; attack metrics pending | Attack Testing |
| Final Public clean/attack performance | C | PENDING | Clean complete; attacks unmeasured | Attack Testing |
| Clean/FGSM/PGD presentation visualization | W p3 | PENDING | Attack values unavailable | Presentation team; plan says Dec 1 |
| Final report integration | W p1 | PENDING | Evidence/handoff ready | Team assigns editor; plan says Dec 8 |
| Team members joined repository | W p1 | PENDING | Membership of every teammate not verified | Team coordinator |
| Shared data-loading code | W p2 | COMPLETE | Selected-batch loading in trainbaseline.py | Blue |
| Separate model/training scripts with documentation | W p1–2 | COMPLETE | model.py, trainbaseline.py, train_pgd_at.py, README | Blue |
| Red-team November 16 milestone | W p1 | PENDING | Upcoming planned deadline; completion not assumed | Nikhith / Hannah |
| Prior B1 Isolation Forest/detector | R only | NOT APPLICABLE | No current commitment; no detector added | Outside approved scope |
| B3 Neural Cleanse example | C warning, P identity | NOT APPLICABLE | Actual submission is B1 adversarial defense | Outside project |

## Performance-split access and leakage assessment

| Split / official mapping | Current Blue access | Actually measured | Owner / next step | Leakage implications |
|---|---|---|---|---|
| Public X[:30000], batches 1–3 | Authorized for training/development | Both frozen models' clean training-set accuracy; training losses | Blue clean complete; Attack Testing handles any attack metrics | Pure eval after locking checkpoints does not alter them. These are seen training examples and cannot estimate unseen generalization. |
| Defender-only Blue X[40000:50000], batch 5 | Authorized for private defender evaluation; private from real attacker | Both clean accuracies after save; no attacks | Attack Testing under trusted-team access rules | Existing evaluation is allowed. Using its results for architecture/settings/epoch selection would violate the locked methodology. |
| Attacker-only Red X[30000:40000], batch 4 | Excluded under Blue rules, regardless of downloadable dataset availability | No Blue measurements | Authorized Red/Attack stage | Accessing now to fill the rubric would violate role separation. |
| Shared course hold-out | Identity and access protocol unresolved | None | Instructor clarification / final evaluation | Do not select or open a reserved dataset by guessing. Standard test_batch remains reserved and is not confirmed as the shared hold-out. |

The project-level full performance rubric remains open even though the approved Blue P2 implementation/training/save handoff is complete.

## Fit, evidence, and interpretation

Baseline Public clean is 30,000/30,000 (100.00%) vs Blue 82.36%, a 17.64-point descriptive gap. PGD-AT Public clean is 29,930/30,000 (99.7667%) vs Blue 73.65%, a 26.1167-point gap. Public evaluation uses frozen checkpoints in eval mode and is training-set reporting only. Baseline CE about 0.0002 plus this gap suggests strong training fit/potential overfitting. These observations do not establish attack robustness or causal explanations for the gaps.

The original baseline and defense logs, 30-epoch CSV, exact temporary component-loss wrapper, environment, smoke output, and SHA-256s remain preserved. Current checkpoint metadata cannot independently prove a training trajectory; provenance relies on those source/log artifacts. Python/NumPy environment details were captured retrospectively, while the defense log records its PyTorch build and GPU.

## Final handoff decision and risks

The approved fixed-budget Blue P2 scope is complete. There is no discovered correctness issue requiring retraining. Remaining work is Attack Testing, report/presentation integration, and instructor-controlled evaluation.

- Material project gaps are pending adversarial/per-split measurements and final comparison. They belong to subsequent stages.
- Minor documentation risk is failing to carry the now-explicit PR1 scope changes into the submitted report. The evidence and wording are ready.
- Instructor-controlled risk is the unresolved shared hold-out identity/protocol. The PR1 grade/feedback and PR2 due-time facts are based on supplied Canvas excerpts.

Preserve the two comparison checkpoints and use ATTACK_HANDOFF.md for evaluation. Checkpoint identities are recorded in results/checksums.txt.
