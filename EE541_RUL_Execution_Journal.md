# EE 541 RUL Implementation Execution Journal

## Purpose

This is the living record of what we implement, observe, learn, and decide. The experiment implementation plan defines the current intended path. This journal records what actually happens.

The implementation plan is not rigid. We may revise it when data checks, training behavior, results, time, or course requirements provide a clear reason. Any material change must record:

- What evidence triggered the change.
- What changed and what remained fixed.
- How the change affects fair comparison with earlier runs.
- Whether an earlier conclusion must be reconsidered.

## Project learning rule

Each experiment follows this sequence:

1. Explain the new concept from first principles.
2. State the question and hypothesis before running code.
3. Change one justified factor while keeping the comparison fair.
4. Record training and validation evidence, not only the best number.
5. State whether the hypothesis was supported, contradicted, or remains uncertain.
6. Record what we learned and what decision follows.

An underperforming or unstable run is still useful if it teaches us why a method, assumption, or training choice did not work.

## Execution workflow

- **Local workspace:** authoritative source edits, tests, documentation, and Git history.
- **GitHub:** public versioned source of truth for code. Data, credentials, checkpoints, and raw run folders remain excluded.
- **Google Colab:** remote execution. Each neural run selects the strongest supported device that Colab actually provides and records the result. CPU fallback is allowed and must be explicit.
- **Google Drive:** persistent FD001 data and unique run directories containing configurations, metrics, checkpoints, predictions, plots, logs, and conclusions.
- **Synchronization rule:** edit locally, test, inspect the Git scope, commit and push, pull the exact commit in Colab, then record that commit with the run.

## Phase status

| Phase | Purpose | Status | Evidence or next gate |
| --- | --- | --- | --- |
| 0 | Validate FD001, targets, split, normalization, windows, and metrics | Completed locally; remote replication queued | Passed from clean commit `14e3ea8`; Colab was still allocating a free T4 |
| 1 | Establish constant, cycle-only, and sensor baselines | Ready | Define baseline hypotheses and decision rules before fitting |
| 2 | Compare controlled neural architecture additions | Not started | Baselines must show a trustworthy reference |
| 3 | Compare 30, 50, and 80-cycle windows | Not started | Select CNN depth first |
| 4 | Investigate a small sequence of training choices | Not started | Select architecture and window first |
| 5 | Confirm the frozen model across three seeds | Not started | Freeze all modeling choices |
| 6 | Analyze RUL bands, sensors, failures, and trajectories | Not started | Reuse saved validation predictions and checkpoints |
| 7 | Evaluate the official test set once | Not started | Freeze the full pipeline and reporting rules |

## Phase 0: Data and metric foundation

### Pre-run question

Can we prove that FD001 is parsed correctly and that RUL labels, engine-level splitting, training-only normalization, temporal windows, and evaluation metrics behave as intended before fitting any model?

### Hypothesis

The local files should contain 100 training engines, 100 test engines, 26 columns per trajectory row, contiguous cycles within each engine, and one terminal RUL value per test engine. A split performed by engine should produce 80 development-training engines and 20 validation engines with no overlap. Windows of 30, 50, and 80 cycles should have shape `window length × retained feature count`.

### Test-use boundary

During Phase 0, the official test files may be read only to validate schema, engine counts, trajectory structure, and the length of the supplied terminal-RUL vector. Test targets will not be used to calculate model performance or make a modeling decision before the final evaluation.

### Implementation created

- `src/ee541_rul/data.py`: transparent FD001 loading, trajectory validation, RUL labels, engine splitting, feature filtering, training-only normalization, and window construction.
- `src/ee541_rul/metrics.py`: RMSE, MAE, signed bias, and NASA asymmetric score with an explicit error-sign convention.
- `configs/phase0.json`: frozen split seed, validation fraction, window candidates, and preprocessing rules.
- `scripts/run_phase0_validation.py`: repeatable Phase 0 validation and machine-readable profile generation.
- `tests/test_phase0.py`: hand-checkable tests for targets, split isolation, normalization, windows, and metrics.
- `online/EE541_RUL_Project.ipynb`: thin Colab runner that mounts Drive, pulls the exact public Git commit, reruns tests, and writes a unique Phase 0 profile under `MyDrive/EE541_Project/online_runs/`.

### Results

- The project environment uses Anaconda Python 3.13.9 through the local `.venv`. The available scientific packages are NumPy 2.3.5, pandas 2.3.3, and scikit-learn 1.7.2. Local PyTorch is intentionally not required because neural training will run on the verified Colab GPU workflow.
- All five hand-checkable unit tests passed. They cover linear RUL labels, deterministic engine splitting, contiguous cycles, training-only normalization, window shape, RMSE, MAE, signed bias, and both NASA-score error branches.
- `train_FD001.txt` contains 20,631 rows and 100 engines. Complete training lifetimes range from 128 to 362 cycles.
- `test_FD001.txt` contains 13,096 rows and 100 engines. Observed test histories range from 31 to 303 cycles. `RUL_FD001.txt` contains exactly 100 terminal values ranging from 7 to 145 cycles.
- Each trajectory row has 26 columns: engine identifier, cycle, three operating settings, and 21 sensor measurements.
- Training and test trajectories contain no duplicate engine-cycle rows. Every engine begins at cycle 1 and has contiguous cycle numbers.
- Seed 541 produced 80 development-training engines and 20 validation engines with zero overlap. Validation engine identifiers are `6, 7, 13, 18, 28, 30, 31, 38, 42, 61, 63, 64, 65, 66, 68, 77, 89, 95, 96, 100`.
- Seven channels are exactly constant within the 80 development-training engines: `setting_3`, `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18`, and `sensor_19`. Removing them leaves 17 input features.
- A standardized window therefore has shape `window length × 17 features`. The verified sample shapes are `30 × 17`, `50 × 17`, and `80 × 17`.
- The 80 development-training engines produce 14,137 eligible 30-cycle windows, 12,537 eligible 50-cycle windows, and 10,137 eligible 80-cycle windows. The 20 validation engines produce 3,594, 3,194, and 2,594 windows respectively.
- The complete machine-readable evidence is stored locally at `artifacts/phase0/data_profile.json`. The artifact directory is excluded from public Git tracking.
- The clean local rerun recorded commit `14e3ea8fae2283dec42e5276a67890bce5e8205c`, Python 3.13.9, and `dirty: false` in the profile provenance.
- The GitHub-hosted Colab runner loaded successfully and requested a T4. Colab remained in `Allocating runtime`, so no remote cell or Drive artifact was claimed as completed. We did not fall back to CPU. Remote Phase 0 replication remains pending free-GPU availability; this does not invalidate the completed local data checks.

### What Phase 0 taught us

- **RUL is a supervised target.** For a complete training trajectory, the target at cycle `t` is the final failure cycle minus `t`. The final training cycle therefore has RUL zero.
- **A temporal window is a matrix.** Rows represent consecutive cycles and columns represent the 17 retained channels. A future training batch will add one leading batch dimension, giving `batch size × window length × 17`.
- **Engine-level splitting prevents leakage.** Overlapping windows from one engine share most of their measurements. Placing them in both training and validation would make validation results unrealistically optimistic.
- **Normalization is learned information.** Means and standard deviations were fitted only on the 80 development-training engines. Using validation statistics would leak information from the evaluation partition.
- **Longer windows reduce the number of eligible examples.** An 80-cycle model has 4,000 fewer development-training windows than a 30-cycle model. The later common-endpoint comparison is therefore essential: otherwise window length would change both context and which examples are evaluated.

### Decision

The Phase 0 gate passed. We may proceed to the three Stage 1 baselines. No neural network has been trained, and the official test targets have not been used for model evaluation or selection.

## Experiment log

### Stage 1 pre-run declaration

- **B0 question:** How much error remains when every cycle receives the same mean training RUL?
- **B1 hypothesis:** Cycle alone should improve over the constant prediction because older engines are generally closer to failure. It will remain limited because engines fail at different total lifetimes.
- **B2 hypothesis:** Adding the 17 retained current-cycle channels to cycle should improve both RMSE and MAE because degradation measurements contain information that engine age alone cannot provide.
- **Fair comparison:** All baselines use the same 80 training engines, 20 validation engines, linear RUL target, validation cycles, and metric code. No official test target is used.
- **Decision rule:** Proceed to neural models only if B2 has lower RMSE and MAE than B1 and its absolute near-failure bias is no more than 2 cycles worse than B1.
- **Prediction rule:** Baseline predictions are evaluated without clipping. Negative values, if any, are counted and interpreted rather than hidden.
- **Compute choice:** These small scikit-learn regressions run on CPU. A GPU would add startup and data-transfer overhead without a meaningful speed benefit.

## Plan-change log

| Date | Evidence | Change | Effect on comparisons |
| --- | --- | --- | --- |
| December 6, 2026 | The project requires learning from evidence rather than executing a rigid checklist | Declared the implementation plan to be living; created this separate execution journal | Future changes must preserve or explicitly redefine fair-comparison controls |
| December 6, 2026 | The verified workflow required one stable Drive data location before real runs | Set the Colab FD001 path to `MyDrive/EE541_Project/CMAPSSData/` | All remote phases will read the same three FD001 files; model comparisons are unaffected |
| December 6, 2026 | The goal is to use the strongest free compute actually available rather than block on GPU allocation | Use CPU for data checks and classical baselines; neural code selects CUDA first and records any explicit CPU fallback | Device provenance becomes part of every run; fair comparisons must use the same device policy within a comparison |
| December 6, 2026 | B2 must isolate the incremental contribution of sensors beyond age | Changed B2 from ridge on sensors alone to ridge on `cycle + current retained features` | B1 is now nested inside B2 conceptually, so the B1-to-B2 difference directly tests added sensor information |
