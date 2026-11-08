# Blue P2 results and final audit

Audit date 2026-11-07. Results below are taken from preserved run files.

## Results

| Checkpoint | Method / training split | Blue clean | FGSM | PGD |
|---|---|---:|---:|---:|
| `baseline_public.pt` | Standard / Public 30k | 82.36% (8,236/10,000) | Pending | Pending |
| `defended_pgd_at.pt` | Clean + PGD / Public 30k | 73.65% (7,365/10,000) | Pending | Pending |

The defense's clean accuracy difference is -8.71 percentage points. Robustness results remain pending.

| Final-epoch loss | Recorded value |
|---|---:|
| Baseline training CE | 0.0002 (four-decimal log precision) |
| PGD-AT combined CE | 0.2466895469 |
| PGD-AT clean CE | 0.0380826576 |
| PGD-AT adversarial CE | 0.4552964366 |

PGD-AT used fresh Net initialization, Adam at 0.001, 30 epochs, seed 0, no augmentation, and a loader batch of 128 clean examples. Each optimizer batch contained up to 256 examples, equally weighted through one mean CE across clean and PGD copies. The last partial batch contained 48 clean + 48 adversarial examples. PGD used random-start L-infinity perturbations in raw [0,1] pixels, epsilon 8/255, alpha 2/255, and 7 training steps.

## Training provenance and component metrics

The corrected baseline source/checkpoint was committed as `a7b075dfde27281b7f11b298b109054ade8731b5`. That commit records the baseline state after its completed run. The defense's pre-training source is `7c8f76964f4fb4d8c5a1152547da72cd5ed90cb4`.

The completed defense run executed that committed `train_pgd_at.py` through a temporary Python wrapper. The exact original wrapper is preserved byte-for-byte as `provenance/run_pgd_with_reporting.py.txt`. Its original absolute repository path is historical evidence, not a portable executable entry point.

The wrapper created the same fresh Net, attached a forward hook, and delegated each optimizer step to the original `train_batch`. During the combined train-mode forward, the hook computed CE on detached first-half (clean) and second-half (PGD) logits with the same labels under `torch.no_grad()`. PGD eval-mode forwards were excluded. It added no model forwards, gradient updates, random draws, or objective weighting changes. It logged accessed batch numbers and averaged component batch means at epoch boundaries.

The committed trainer visibly logs combined CE only. Component metrics therefore came from this temporary instrumentation, not from another training objective or a later retraining. CSV combined CE equals one-half of clean plus adversarial CE within floating-point rounding for all 30 epochs.

There are 235 batches per epoch and 7,050 optimizer updates. Each checkpoint's BatchNorm counters agree with that count, providing a consistency check. The files are state dicts and do not embed training metadata. The association with the recorded run is established by the preserved workflow/logs and byte-identical copies of the original run artifacts, rather than by a self-authenticating checkpoint manifest.

## Data-leakage audit

`trainbaseline.get_public_loader` loads exactly batches 1, 2, 3 into a shuffled training loader. `get_blue_loader` loads batch 5 without shuffle. The baseline calls it after the training loop and checkpoint save. The PGD-AT trainer reuses those loaders and follows the same sequence.

The defense run log records batch accesses 1, 2, 3, then a checkpoint save, then batch 5 and one clean evaluation. The baseline log records all 30 training epochs, checkpoint save, and one Blue clean evaluation. The baseline log does not include per-file access instrumentation, so its split is corroborated by the preserved source and launch record rather than a per-file runtime trace.

Neither comparison trainer reads batch 4 or test_batch. Blue is excluded from gradient updates, epoch selection, and the recorded choices of epsilon, alpha, PGD steps, learning rate, epoch count, and other settings. These settings were fixed before the defense run and stayed fixed. This audit cannot establish what unrelated team code does outside these artifacts.

Historical P1 used Public+Blue and the standard test set. That older protocol is isolated to `baseline.pt` and its Git history. The corrected comparison uses `baseline_public.pt`.

## Validation and code quality

See `checkpoint_validation.txt`, `smoke_test.txt`, and `checksums.txt` for current strict-load/forward and smoke-test evidence. Both comparison checkpoints have finite tensors, no missing/unexpected keys, and output [2,10]. CPU smoke checks preserve clean inputs, detach adversarial outputs, enforce pixel/perturbation bounds, leave parameter gradients unset during PGD, hold BatchNorm buffers fixed in PGD, and update BatchNorm once during the optimizer step.

All repository Python files parse. Net and Block class definitions match P1. The import-time CUDA demo was removed in the earlier cleanup. Training methods were left intact during this final audit. Raw data/archive files are excluded from Git. Trainers use fixed checkpoint names relative to the working directory, so README reproduction commands use a fresh run directory to avoid overwriting the final comparison files.

## Preserved evidence

- `baseline_public_training.log` — original baseline epoch log and Blue result.
- `pgd_at_training.log` — original defense log including actual PyTorch/device, data-access audit, and Blue result.
- `pgd_at_epoch_losses.csv` — all 30 combined, clean, and adversarial CE rows.
- `provenance/run_pgd_with_reporting.py.txt` — original temporary instrumentation source.
- `checksums.txt` — SHA-256 identities for all three checkpoints.
- `checkpoint_validation.txt` — strict load, finite-tensor, forward, architecture, source, and evidence checks.
- `smoke_test.txt` — rerun CPU smoke output.
- `environment.txt` — versions observed in the preserved training environment.

The raw logs retain original local output paths. Those paths document the run workspace. The root repository copies have the same checkpoint bytes. Evidence was gathered into this directory retrospectively without retraining or repeating Blue evaluation.

## Remaining grading dependencies

Attack Testing must supply clean/FGSM/PGD comparisons, exact attack settings, and empirical robustness conclusions. At the November 7 audit, Public performance beyond training losses was unmeasured. The November 8 handoff audit added frozen-model Public clean evaluation below. Public attacks, Red-only results, and shared hold-out results remain pending with the authorized Attack/Red stage and instructor. Progress Report 2 must integrate the evidence and mark pending items explicitly.

## November 8 handoff addendum

The separate evaluate_public.py utility measured baseline Public clean accuracy 30,000/30,000 (100.00%) and PGD-AT 29,930/30,000 (99.7667%). These are training-set results with both frozen models on exactly the same Public examples. Model buffers and checkpoint hashes stayed fixed, and no gradients/optimizer were used. The JSON artifact records counts, identities, and evaluation environment. The higher Public than Blue accuracy suggests a generalization gap/potential overfitting, not an invalid baseline.

The actual submitted PR1 and working class overview were supplied and read during this audit. Their identities and notes are recorded under reports/sources; original PDFs remain local. PR1 explicitly proposed epsilon-spread training. The later approved fixed-budget run intentionally superseded that part of the proposal. Epsilon-spread was not executed. README documents the PR1 changes, including corrected Public-only P1, Blue's evaluation-only role, and report wording to update. See reports/blue_p2_final_compliance.md for every grading/PR1/PR2 item and owner.
