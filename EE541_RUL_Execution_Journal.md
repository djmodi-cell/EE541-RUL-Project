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

## Plain-language reasoning trace

This section preserves the learning and decision nuances that can disappear in a metrics-only summary. Each entry records the observation, the deep-learning idea, the decision, rejected alternatives, and remaining uncertainty. New material decisions will add an entry here as well as the detailed phase record.

### Why the shallow summary MLP survived the architecture study

- **Observation:** current values plus 50-cycle mean and slope outperformed current-only inputs and both temporal CNNs. Adding MLP depth also worsened overall and early-life error, although it improved some near-failure behavior.
- **Deep-learning idea:** useful representation can matter more than model complexity. The mean provides recent level; the slope provides direction of change. Once these informative summaries exist, extra convolutional or fully connected capacity can fit training patterns that do not transfer to unseen engines.
- **Decision:** retain one hidden layer with 32 units and the current/mean/slope representation.
- **Rejected:** more CNN regularization, widths, depths, and recurrent models. They lacked a new question after the bounded corrections failed.
- **Uncertainty:** shallow A2 still produces some negative RUL values and struggles in early life; these are analysis targets, not reasons to reopen architecture search.

### Why W80 was helpful and still not selected

- **Observation:** on cases with at least 80 observed cycles, W80 beat W50 by 13.13% RMSE. Across the deployable cycle-30+ population, adaptive W80 was 3.77% worse in RMSE and 5.29% worse in MAE than adaptive W50.
- **Deep-learning idea:** an experiment answers only for its sampled population. Long windows stabilize summaries for mature trajectories, but a single adaptive-W80 model sees summary statistics computed from widely varying history lengths. That distribution is harder to map consistently, especially in early life.
- **Decision:** use adaptive W50: the most recent `min(50, observed cycles)` cycles after at least 30 observations.
- **Rejected:** strict W80, which excludes 23 test engines; and a W30/W50/W80 model-switching system, which adds checkpoints and discontinuities without a course requirement.
- **Uncertainty:** W80 remains useful evidence about long-history degradation; the conclusion is not that 80 cycles are universally unhelpful.

### What the learning-rate screen taught

- **Observation:** rate 0.0003 gained only 0.55% RMSE and took more than twice as long; 0.003 finished quickly but generalized worse; 0.001 gave the best balanced result.
- **Deep-learning idea:** learning rate is the optimizer's step size. Small steps can refine slowly; large steps can cross useful parameter regions and settle quickly at a worse solution.
- **Decision:** retain 0.001 rather than tuning intermediate values to validation noise.
- **Rejected:** a dense learning-rate grid, scheduler, and SGD. Stable early stopping left no specific instability or late-plateau question.
- **Uncertainty:** 0.0003 improved NASA score, showing that a hyperparameter can change rare large errors without materially improving the primary overall metrics.

### What batch size and weight decay taught

- **Observation:** batch 32 slightly improved RMSE and NASA score but worsened MAE beyond the guardrail and took longer. Weight decay 0.0001 worsened RMSE and MAE.
- **Deep-learning idea:** smaller batches produce noisier gradient estimates and more updates per epoch; this can help some regions while hurting consistency. Weight decay discourages large weights, but it helps only when excessive parameter magnitude is a meaningful source of overfitting.
- **Decision:** retain batch 64 and zero weight decay.
- **Rejected:** more batch sizes and decay strengths because the first controlled changes did not reveal a promising direction.
- **Uncertainty:** different metrics value different error patterns. The final report must show these tradeoffs instead of claiming one configuration dominates every measure.

### What seed repetition means

- **Observation:** RMSE and MAE were nearly identical across seeds, while NASA score varied more.
- **Deep-learning idea:** random initialization and minibatch order lead to different parameter paths. Low RMSE/MAE variation suggests stable overall generalization; the exponential NASA score remains sensitive to a small number of large errors.
- **Decision:** keep the configuration frozen, report all seeds, and use the predeclared seed-541 checkpoint for detailed validation analysis rather than choosing the best seed after seeing results.
- **Rejected:** selecting seed 543 because it has the lowest RMSE or NASA score; that would be validation-set selection disguised as reproducibility analysis.
- **Uncertainty:** failure cases may differ by seed even when average errors are stable, so detailed analysis should avoid universal claims from one trajectory.

### What the frozen-model analysis taught

- **Observation:** RMSE rises from 11.81 near failure to 25.75 in middle life and 49.98 early in life. Occluding sensors 20, 21, 15, 2, and 7 caused the largest RMSE increases. Even the strongest engine trajectory contained many upward prediction steps.
- **Deep-learning idea:** supervised regression learns statistical associations in the sampled data, not a guaranteed physical degradation law. Near failure, sensor changes are more distinctive. Early in life, several engines can have similar measurements but very different eventual lifetimes, so the target is less identifiable. A pointwise MLP also has no loss term forcing predictions to decline smoothly over time.
- **Decision:** report early-life ambiguity, channel dependence, negative outputs, and trajectory non-monotonicity as limitations. Do not hide them with post-hoc clipping or smoothing before the frozen test evaluation.
- **Rejected:** claiming occlusion proves physical causality, removing low-ranked correlated sensors, or adding a monotonic model after validation analysis. Each would require a new hypothesis and retraining branch.
- **Uncertainty:** occlusion effects can be shared among correlated sensors, and one seed's detailed trajectory failures may not reproduce identically even though overall metrics are stable.

### Why the final refit uses all training engines for exactly nine epochs

- **Observation:** the three frozen validation runs reached their best checkpoints at epochs 10, 9, and 8. The official test set has labels, but using those labels for early stopping would turn the test set into another validation set.
- **Deep-learning idea:** validation data is used to choose a training duration; test data is used only once to estimate performance after every choice is fixed. After selection, refitting on all labelled training engines gives the final model more legitimate training evidence.
- **Decision:** refit the unchanged adaptive-W50 shallow MLP on all 100 run-to-failure training engines for nine epochs, the median of the three validation-selected best epochs. Use seed 541, the frozen optimizer settings, raw outputs, and one terminal prediction per test engine.
- **Rejected:** early stopping on test error, choosing the seed with the best validation score, retaining only the original 80 training engines, or changing the epoch count after seeing the test result.
- **Uncertainty:** nine epochs is a principled transfer of the validation evidence, not proof of the mathematically optimal full-data training duration.

### What the official test result taught

- **Observation:** across 100 test engines, the final model reached RMSE 27.04 and MAE 19.46, with signed bias +10.10. Near-failure cases were most accurate, while middle- and early-life terminal cases were overestimated by about 15 cycles on average. Eight predictions were negative.
- **Deep-learning idea:** a positive signed bias means the model often predicts more remaining life than truth, which is operationally riskier and is punished more heavily by the NASA score. The test RUL-band values are not directly interchangeable with the Stage 6 validation bands: Stage 6 contained every eligible cycle from 20 engines, whereas Stage 7 contains only one terminal observation per test engine.
- **Decision:** report the raw official metrics, the asymmetric bias risk, and negative outputs without changing the model. The official test result closes the experiment rather than opening another tuning round.
- **Rejected:** clipping the eight negative predictions after seeing them, tuning specifically for the middle-life bias, rerunning with another seed, or presenting the lower test RMSE as proof that the model universally improved.
- **Uncertainty:** only 11 official test engines have terminal RUL above 125, so the early-life test-band estimate is much less stable than the 1,077-point early-life validation analysis.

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
| 1 | Establish constant, cycle-only, and sensor baselines | Completed locally; Colab replication ready | Clean run from commit `e1af7b2`; B2 passed the predeclared gate |
| 2 | Compare controlled neural architecture additions | Completed | Shallow A2 retained after the bounded depth audit; CNN and depth branches closed |
| 3 | Compare temporal context and define a deployable history rule | Completed | Adaptive W50 selected; window branch closed |
| 4 | Investigate a small sequence of training choices | Completed | Original recipe retained; scheduler and SGD not triggered |
| 5 | Confirm the frozen model across three seeds | Completed | RMSE and MAE stable; configuration remains frozen |
| 6 | Analyze RUL bands, sensors, failures, and trajectories | Completed | Required inference analyses and plots saved; no training added |
| 7 | Evaluate the official test set once | Completed | One frozen evaluation on 100 engines; no tuning reopened |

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

### Stage 1 execution trace

- **Authoritative run:** commit `e1af7b28de34bc75a3202e7f2df5417bbe191df2`, with `dirty: false`.
- **Runtime:** Python 3.13.9 on CPU with 8 logical threads. Model fitting and evaluation took 0.57 seconds.
- **Samples:** 16,457 training cycles from 80 engines and 4,174 validation cycles from 20 different engines.
- **Trace root:** `artifacts/stage1/` locally. The folder is excluded from Git because it contains generated evidence, not source code.
- **Stage trace:** `stage1_summary.json` stores configuration, environment, Git provenance, data counts, metrics, diagnostics, and the stage decision.
- **Per-run traces:** each of `B0/`, `B1/`, and `B2/` stores `metrics.json` and `predictions.csv` containing engine ID, cycle, true RUL, and raw predicted RUL.
- **Colab trace rule:** the notebook writes the same structure to a unique `MyDrive/EE541_Project/online_runs/stage1_<commit>_<timestamp>/` folder. A remote result will be claimed only after that artifact exists and its commit matches the synchronized Git commit.

### Stage 1 results

| Run | Model | RMSE | MAE | Signed bias | NASA score | Negative predictions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| B0 | Training-target mean | 69.95 | 57.48 | -1.61 | 568,500,674 | 0 |
| B1 | Cycle-only linear regression | 48.04 | 37.82 | -2.80 | 4,849,580 | 149 |
| B2 | Ridge on cycle plus current retained features | 41.77 | 32.54 | +0.43 | 3,093,889 | 197 |

B2 reduced RMSE by 13.1% and MAE by 13.9% relative to B1. It therefore passed every predeclared criterion and supports the hypothesis that current sensor measurements contain degradation information beyond engine age.

### RUL-range evidence

| RUL range | B1 RMSE | B2 RMSE | B1 bias | B2 bias | Interpretation |
| --- | ---: | ---: | ---: | ---: | --- |
| Near failure, 0-30 | 45.52 | 27.59 | +29.54 | +2.63 | Sensors greatly reduce dangerous late predictions near failure. |
| Middle life, 31-125 | 37.63 | 37.02 | +13.07 | +21.73 | RMSE changes little and B2 overestimates more; this remains a weakness. |
| Early life, above 125 | 58.49 | 50.44 | -33.16 | -24.85 | Both models underestimate long remaining life; sensors help but do not solve ambiguity early in life. |

For these baselines, later cycles near failure are easier to predict than early-life cycles once sensors are included. This supports the idea that degradation becomes more visible near failure, but it is only preliminary evidence from a current-cycle linear model, not a final project conclusion.

### What Stage 1 taught us

- **Age is informative but insufficient.** B1 substantially improves over a constant prediction, yet engines with the same cycle count can have different remaining lifetimes.
- **Sensors add useful evidence.** B2 improves both main error metrics and sharply reduces near-failure overestimation.
- **Aggregate bias can hide local bias.** B2's overall signed bias is near zero because middle-life overestimation and early-life underestimation partly cancel.
- **A lower RMSE does not make every output valid.** B2 still produces 197 negative RUL predictions. These raw failures remain preserved rather than clipped away.
- **NASA score exposes safety-relevant late predictions.** B2 improves the overall NASA score, but its middle-life NASA score is worse than B1 because positive errors are penalized more strongly.

### Stage 1 decision

Proceed to Stage 2. B2 is the reference baseline for current-cycle sensor evidence. Every neural run must preserve raw predictions and report negative-output counts. If neural models repeat the physically impossible negative-RUL behavior, the plan permits one controlled nonnegative-output comparison rather than silent clipping.

### Stage 2 pre-run declaration

- **A1 hypothesis:** A shallow multilayer perceptron may improve over ridge regression because nonlinear combinations of current measurements can represent relationships that one linear equation cannot.
- **A2 hypothesis:** Adding each feature's 50-cycle mean and slope may improve over A1 because recent level and direction summarize degradation history before learned temporal filters are introduced.
- **A3 hypothesis:** A one-block one-dimensional convolutional neural network may improve over A2 because it can learn short ordered temporal patterns that fixed mean and slope summaries cannot express.
- **A4 hypothesis:** A second convolutional block may capture wider or more abstract temporal patterns, but it is justified only if its measurable gain exceeds the simplicity margin.
- **Fair comparison:** A1 through A4 use the same 80 training engines, 20 validation engines, seed, 50-cycle-eligible endpoints, linear RUL target, normalization fitted on training engines, optimizer recipe, batch size, learning rate, early-stopping rule, and metric code. Only the representation or network depth changes.
- **Fair baseline:** `B2_50` refits ridge regression on the identical 50-cycle-eligible training endpoints and evaluates the identical validation endpoints used by A1. This prevents a sample-selection difference from being mistaken for a nonlinear-model improvement.
- **Tensor shapes:** A1 receives `batch × (1 + F)`, A2 receives `batch × (1 + 3F)`, and each CNN receives `batch × (1 + F) × 50`, where `F` is the number of retained features and the added channel is standardized cycle.
- **Training recipe:** Adam, learning rate 0.001, batch size 64, raw linear RUL targets standardized using training targets only, maximum 60 epochs, and early stopping after 10 epochs without sufficient validation-loss improvement.
- **Decision rule:** A candidate must reduce RMSE by at least 2%, increase MAE by no more than 1%, and increase absolute near-failure bias by no more than 2 cycles relative to its simpler comparator. If A4 is within 1% RMSE of A3, select A3.
- **Failure rule:** Preserve raw predictions, negative-output counts, every epoch's losses, the best checkpoint, and the last resumable checkpoint. Do not clip predictions or silently restart an unstable run.
- **Compute rule:** Select CUDA when available and record the accelerator; otherwise record explicit CPU fallback. Mixed precision is enabled only for CUDA.

### Stage 2 implementation created

- `configs/stage2.json`: fixed comparison recipe and numerical decision thresholds.
- `src/ee541_rul/stage2_data.py`: aligned current-cycle, manual-summary, and full-window representations with training-only statistics.
- `src/ee541_rul/models.py`: compact shallow MLP and one- or two-block 1D CNN definitions.
- `src/ee541_rul/training.py`: repeatable training, early stopping, epoch traces, best and last checkpoints, mixed precision, and resume support.
- `scripts/run_stage2_architectures.py`: fair B2 reference, A1-A4 execution, metrics, raw predictions, pairwise decisions, and stage summary.
- `tests/test_stage2_data.py` and `tests/test_stage2_models.py`: representation alignment and model-interface tests; PyTorch model tests run in Colab when the framework is available.
- `online/EE541_RUL_Project.ipynb`: persistent Stage 2 Drive run with explicit resume support.

### Stage 2 pre-training trace

- Colab synchronized commit `5a870a8`, mounted Drive, and selected a Tesla T4 with CUDA mixed precision enabled.
- The configured Drive dataset folder was initially absent. The exact local `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` files were uploaded to `MyDrive/EE541_Project/CMAPSSData/`, after which the notebook path check passed.
- The first Stage 2 cell attempt stopped before tests, array construction, or training because `datetime` had been imported only inside the skipped Phase 0 section. No model result was created or claimed.
- The notebook was corrected so the Stage 2 execution and result cells import their own section-specific dependencies. This is an infrastructure correction and does not change any experiment configuration or comparison.

### Stage 2 execution trace

- **Authoritative run:** commit `4ac9e4cb2e036b83bb1cb72a294429a710fd2cf7`, with `dirty: false`.
- **Drive trace:** `MyDrive/EE541_Project/online_runs/stage2_4ac9e4cb_20261206T093957Z/`.
- **Compute:** Tesla T4, CUDA mixed precision, Python 3.13.16, PyTorch 2.14.1+cu130.
- **Runtime:** 60.99 seconds for data construction, the fair ridge reference, and four neural runs.
- **Fair samples:** 12,537 training endpoints from 80 engines and 3,194 validation endpoints from 20 different engines. Every endpoint had at least 50 cycles of history.
- **Retained inputs:** 17 nonconstant settings and sensors, plus standardized cycle where specified.

### Stage 2 results

| Run | Representation | RMSE | MAE | Signed bias | NASA score | Negative predictions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| B2_50 | Ridge: cycle + current features | 36.71 | 27.88 | +1.09 | 1,373,921 | 148 |
| A1 | MLP: cycle + current features | 34.39 | 24.78 | +1.62 | 627,904 | 79 |
| A2 | MLP: current + 50-cycle mean + slope | **27.65** | **19.12** | +1.72 | **582,504** | 135 |
| A3 | One-block 1D CNN | 38.53 | 28.67 | -2.17 | 1,006,233 | 81 |
| A4 | Two-block 1D CNN | 38.79 | 29.05 | +0.37 | 879,591 | 74 |

- A1 improved RMSE by 6.33% and MAE by 11.09% over B2_50. Nonlinear current-cycle relationships therefore added useful evidence.
- A2 improved RMSE by 19.58% and MAE by 22.86% over A1. Simple recent-history summaries produced the strongest result and passed the predeclared rule.
- A3 was 39.33% worse in RMSE and 49.98% worse in MAE than A2. It failed every predeclared guardrail.
- A4 was 0.68% worse in RMSE and 1.30% worse in MAE than A3. Additional depth was not justified.

### RUL-range evidence

| Run | Near-failure RMSE | Middle-life RMSE | Early-life RMSE | Main pattern |
| --- | ---: | ---: | ---: | --- |
| B2_50 | 21.50 | 30.19 | 56.32 | Early life is hardest. |
| A1 | 12.88 | 29.29 | 53.29 | Nonlinearity mainly helps near failure. |
| A2 | **9.40** | **24.93** | **41.06** | Manual history helps in all three ranges. |
| A3 | 23.98 | 28.12 | 62.99 | Learned filters lose the A2 advantage. |
| A4 | 22.83 | 30.69 | 61.03 | Extra depth does not recover it. |

For every Stage 2 model, early-life RUL was harder to predict than near-failure RUL. A2 still underestimated early-life RUL by 19.95 cycles on average, showing that early degradation remains ambiguous even in the strongest model.

### Training-behavior evidence

- A1 had 641 trainable parameters and selected epoch 14.
- A2 had 1,729 parameters and selected epoch 21.
- A3 had 1,473 parameters and selected epoch 1. Its training loss kept falling while validation loss worsened, which is direct evidence of overfitting rather than insufficient optimization.
- A4 had 3,057 parameters and selected epoch 2. Its train-validation gap became still larger.
- A3 has fewer parameters than A2, so parameter count alone does not explain the failure. The CNN's learned temporal pattern assumptions fit the development trajectories but did not generalize to held-out engines under this recipe.

### Bounded A3 correction

- **Authoritative correction:** commit `29c09fb16ce17eb33cf6e7e871dfc82ede3e1abd`, with `dirty: false`.
- **Drive trace:** `MyDrive/EE541_Project/online_runs/stage2_a3r_29c09fb1_20261206T095134Z/`.
- **Controlled change:** A3 weight decay changed from `0` to `0.0001`. The split, seed, samples, architecture, learning rate, batch size, early stopping, target, preprocessing, and raw-prediction policy remained fixed.

| Model | RMSE | MAE | Near-failure RMSE | Near-failure bias | Best epoch |
| --- | ---: | ---: | ---: | ---: | ---: |
| A2 original | **27.65** | **19.12** | **9.40** | -2.23 | 21 |
| A3 original | 38.53 | 28.67 | 23.98 | +12.48 | 1 |
| A3 with weight decay | 38.53 | 28.68 | 23.98 | +12.48 | 1 |

Weight decay produced no meaningful improvement. Corrected A3 remained 39.34% worse in RMSE and 49.99% worse in MAE than A2, while its best epoch stayed at 1. The correction therefore did not solve the generalization problem.

The first two focused launches trained A3 and wrote per-run artifacts, but the runner then failed while trying to make a full A1-A4 chain decision from an A3-only run. This was an execution-orchestration bug, not a modeling result. Commit `29c09fb` made focused runs return a valid partial-stage summary; the authoritative correction above is the clean rerun after that fix.

### Original Stage 2 decision

A2 is the selected Stage 2 model. Stop the CNN branch: neither added temporal convolution nor extra CNN depth was justified, and the one predeclared regularization correction did not help. Stage 3 will compare 30-, 50-, and 80-cycle context using A2's current-value, mean, and slope summaries. This preserves the required window-length investigation while respecting the interpretability stop rule.

### A2 depth-audit pre-run declaration

- **Reason for reopening one question:** A3 versus A4 tested depth only for convolutional models. It did not isolate whether deeper fully connected processing helps the winning A2 representation.
- **A2D hypothesis:** three hidden layers may learn higher-order interactions among a sensor's current state, its recent average, and its recent slope better than A2's one hidden layer.
- **Overfitting risk:** the deeper network has more parameters, while the genuinely independent training units remain 80 engines rather than 12,537 independent trajectories.
- **Controlled comparison:** rerun A2 and train A2D from the same clean commit. Both receive the same 52 inputs and use the same engines, endpoints, normalization, seed, target, optimizer, learning rate, batch size, early stopping, metrics, and unmodified predictions.
- **Single change:** A2 has one hidden layer of width 32. A2D has three hidden layers, each width 32. No other architecture or hyperparameter is introduced.
- **Decision rule:** A2D must improve RMSE by at least 2%, increase MAE by no more than 1%, and increase absolute near-failure bias by no more than 2 cycles. Otherwise retain A2 and close Stage 2.
- **Scope control:** this is one missing comparison, not a new search branch. Do not try alternative deep widths, layer counts, residual connections, dropout values, or activation functions based on the result.

### A2 depth-audit execution trace

- **Authoritative run:** commit `9b720e1bd16de5279d4e032edc182a27a62d5224`, with `dirty: false`.
- **Drive trace:** `MyDrive/EE541_Project/online_runs/stage2_a2_depth_9b720e1b_20261206T100700Z/`.
- **Compute:** Tesla T4 with CUDA mixed precision.
- **Fair samples:** 12,537 training endpoints and 3,194 validation endpoints, all with at least 50 cycles of history.
- **Verification:** the complete test suite passed in Colab before training. A2 and A2D were then trained from the same commit and configuration.

### A2 depth-audit results

| Model | Hidden layers | Parameters | RMSE | MAE | Near-failure RMSE | Near-failure bias | Early-life RMSE | Negative predictions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A2 | 1 | 1,729 | **27.65** | **19.12** | 9.40 | -2.23 | **41.06** | 135 |
| A2D | 3 | 3,841 | 28.92 | 19.39 | **7.28** | +5.58 | 46.95 | **9** |

A2D made overall RMSE 4.58% worse and MAE 1.41% worse. Its absolute near-failure bias increased by 3.35 cycles, exceeding the allowed 2-cycle deterioration. It therefore failed the RMSE, MAE, and near-failure-bias conditions.

Depth produced a real but uneven tradeoff. A2D improved near-failure and middle-life errors and greatly reduced physically impossible negative outputs. However, it underestimated early-life RUL more strongly: early-life signed bias changed from -19.95 cycles for A2 to -26.88 cycles for A2D. This early-life deterioration dominated the overall result and raised the NASA score from 582,504 to 975,286.

A2D used 2.22 times as many parameters. It selected epoch 6 and stopped after 16 epochs, while A2 selected epoch 21 and stopped after 31. The deeper network therefore reached its best generalization point earlier, but additional representational capacity did not produce better overall generalization.

### Stage 2 final decision after the depth audit

Retain shallow A2. The hypothesis that added fully connected depth would improve the A2 representation was not supported under the controlled recipe. Do not test more depths or widths. Stage 2 is closed. Stage 3 will compare 30 with the verified 50-cycle reference and will test 80 only if the predeclared conditional gate passes.

## Stage 3: Bounded window-length comparison

### Pre-run declaration

- **Source correction:** the course suggests 30-50 cycles as a starting range. It does not state that 50 is optimal or require an 80-cycle experiment.
- **Scope:** train one new W30 model and reuse the clean W50 A2 result from `stage2_a2_depth_9b720e1b_20261206T100700Z`.
- **Hypothesis:** W50 may reduce noise in the mean and slope by using more history, but W30 may preserve more recent degradation changes and covers all observed FD001 test histories.
- **Controlled representation:** both models use the current retained features, window mean, and window slope with one hidden layer of width 32.
- **Fair endpoints:** W30 is trained and evaluated only at the identical engine-cycle endpoints used by W50: cycles 50 and later. The runner must verify the saved W50 prediction rows against W30 metadata before training.
- **Core decision:** choose W30 if its RMSE is within 1% of W50 and its MAE and absolute near-failure bias remain within the existing guardrails. Otherwise retain W50.
- **Conditional W80 gate:** test 80 only if W50 beats W30 by at least 2% RMSE without increasing MAE by more than 1% or absolute near-failure bias by more than 2 cycles. If this gate fails, stop the window search.

### W30 versus W50 result

- **Execution:** Google Colab, Tesla T4, clean commit `9a1474a`, evidence directory `stage3_9a1474a8_20261206T102439Z` in Drive.
- **Fair samples:** both models used the same 12,537 cycle-50+ training endpoints and 3,194 cycle-50+ validation endpoints.

| Window | RMSE | MAE | Signed bias | NASA score | Near-failure RMSE | Early-life RMSE |
|---|---:|---:|---:|---:|---:|---:|
| W30 | 30.02 | 21.06 | +0.61 | 781,266 | 9.63 | 45.52 |
| W50 | **27.65** | **19.12** | +1.72 | **582,504** | **9.40** | **41.06** |

W50 reduced RMSE by 7.88% and MAE by 9.21% relative to W30. Its absolute near-failure bias changed by only 0.04 cycles. The improvement appeared in every RUL band, with the largest absolute RMSE gain in early life. The evidence supports the hypothesis that, for the mean-and-slope representation, 50 cycles stabilize degradation summaries better than 30 cycles.

**Decision:** retain W50 provisionally and activate the predeclared W80 gate. This does not assume that 80 is better; it justifies one bounded audit.

### Pre-run declaration for the conditional W80 audit

- **Question:** when 80 cycles are available, does an 80-cycle mean and slope improve meaningfully over a 50-cycle mean and slope?
- **Fair comparison:** train a fresh W50 control and W80 candidate on the exact same cycle-80+ training endpoints and evaluate the exact same cycle-80+ validation endpoints. This isolates context length from sample count.
- **Why the W50 control is retrained:** the earlier W50 model used cycle-50-to-79 training endpoints that W80 cannot use. Comparing that checkpoint directly with W80 would change both context length and training data.
- **Coverage boundary:** this audit applies only to histories with at least 80 observed cycles. In FD001 test data, 23 of 100 engines have histories shorter than 80 cycles and 7 are shorter than 50 cycles. A selected W80 model therefore requires a separately validated short-history fallback.
- **Decision:** select W80 only for a relative RMSE improvement of at least 2%, MAE deterioration no greater than 1%, and an increase in absolute near-failure bias no greater than 2 cycles. Otherwise retain W50 and stop the window search.
- **Test-use boundary:** official test targets remain unused. The observed minimum test-history length is used only as a deployment-coverage constraint.

### Conditional W80 result

- **Execution:** Google Colab, Tesla T4, clean commit `6054365`, evidence directory `stage3_w80_6054365f_20261206T103215Z` in Drive.
- **Fair samples:** both models were trained on the same 10,137 cycle-80+ training endpoints and evaluated on the same 2,594 cycle-80+ validation endpoints.

| Window | RMSE | MAE | Signed bias | NASA score | Near-failure RMSE | Middle-life RMSE | Early-life RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| W50 at cycle-80+ | 20.15 | 13.71 | -1.07 | 33,829 | 8.19 | 17.70 | 36.65 |
| W80 at cycle-80+ | **17.51** | **11.93** | -0.75 | **23,919** | **6.20** | **14.79** | **33.28** |

W80 improved RMSE by 13.13% and MAE by 12.96%. It improved RMSE in every RUL band, reduced negative predictions from 83 to 48, and increased absolute near-failure bias by only 1.05 cycles, within the predeclared tolerance. The hypothesis that longer history stabilizes the mean-and-slope degradation summary is supported when at least 80 cycles are available.

**Decision:** select W80 for long-history cases, but do not freeze or deploy it yet because a strict 80-cycle input excludes 23 test engines.

### Pre-run declaration for the adaptive-history coverage audit

- **Problem:** a strict W80 rule is accurate where it applies but lacks coverage. A three-model W30/W50/W80 fallback would add switching behavior, extra checkpoints, and discontinuities that are not required by the problem.
- **First-principles solution:** a mean and slope always have the same output width. For an engine with fewer than the maximum number of cycles, compute them from all observed cycles; otherwise use the most recent maximum window. No padding is required.
- **Controlled comparison:** train adaptive maximum-window-50 and maximum-window-80 models on the exact same cycle-30+ training endpoints and evaluate the exact same cycle-30+ validation endpoints. The minimum of 30 is fixed before training because the shortest test history is 31 cycles.
- **Hypothesis:** adaptive W80 will retain the benefit of longer history for mature trajectories while naturally using the available history for shorter trajectories.
- **Decision:** select adaptive W80 only if it improves RMSE by at least 2%, worsens MAE by no more than 1%, and increases absolute near-failure bias by no more than 2 cycles. Otherwise select adaptive W50. After this comparison, close the window branch.

### Adaptive-history coverage result

- **Execution:** Google Colab, Tesla T4, clean commit `4a9c788`, evidence directory `stage3_coverage_4a9c7882_20261206T103804Z` in Drive.
- **Fair samples:** both models used the same 14,137 cycle-30+ training endpoints and 3,594 cycle-30+ validation endpoints.

| Maximum history | RMSE | MAE | Signed bias | NASA score | Near-failure RMSE | Early-life RMSE | Negative predictions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Adaptive W50 | **33.51** | **22.82** | -1.07 | 1,710,743 | 11.81 | **49.98** | 154 |
| Adaptive W80 | 34.77 | 24.03 | -0.07 | **1,530,777** | **11.73** | 52.33 | **78** |

Adaptive W80 reduced the NASA score and negative predictions, but it worsened RMSE by 3.77%, MAE by 5.29%, middle-life error, early-life error, and absolute near-failure bias. It failed the selection guardrails. This mixed result suggests that 80-cycle summaries help when all cases have long histories, but one model has more difficulty learning a consistent mapping when its summary length changes from 30 up to 80 cycles across the full deployable population.

The adaptive scores are higher than the strict cycle-80+ scores because the adaptive audit includes 1,000 additional and earlier validation endpoints. Early-life RUL is less identifiable from the sensors, so this is a harder evaluation population. This is a sample-population effect, not evidence that the code regressed.

**Decision:** select adaptive W50. At inference, use the most recent `min(50, observed cycles)` cycles after at least 30 observed cycles. This covers all observed FD001 test histories without padding or model switching. Close Stage 3; do not test more window lengths.

## Stage 4: Sequential hyperparameter investigation

### Pre-run declaration for learning rate

- **Fixed choices:** adaptive W50 shallow A2, identical engines and cycle-30+ endpoints, 52 inputs, Adam, batch size 64, zero weight decay, seed 541, and the same early-stopping rule.
- **Baseline:** reuse learning rate 0.001 from the selected adaptive-W50 run.
- **Candidates:** train only 0.0003 and 0.003. These bracket the baseline by roughly one order of magnitude without creating a dense grid.
- **Question:** does a smaller step learn too slowly within the epoch budget, and does a larger step converge faster or overshoot?
- **Decision:** change the rate only for at least 1% RMSE improvement, MAE deterioration no greater than 1%, and an increase in absolute near-failure bias no greater than 2 cycles. Otherwise retain 0.001.
- **Scope rule:** batch size and weight decay remain one-run questions after the rate decision. A scheduler or SGD run requires a specific unresolved trace pattern; neither is automatic.

### Learning-rate result

- **Execution:** Google Colab, Tesla T4, clean commit `4b16d01`, evidence directory `stage4_lr_4b16d01f_20261206T104318Z` in Drive.
- **Control:** all three rates used identical cycle-30+ samples, model, seed, batch size, weight decay, and stopping rules.

| Learning rate | RMSE | MAE | NASA score | Best epoch | Epochs run | Runtime |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0003 | **33.32** | 22.96 | **1,402,499** | 33 | 43 | 26.48 s |
| 0.001 | 33.51 | **22.82** | 1,710,743 | 10 | 20 | 12.47 s |
| 0.003 | 33.92 | 23.35 | 2,526,783 | 5 | 15 | **9.46 s** |

The small rate moved cautiously and improved RMSE by only 0.55%, below the predeclared 1% threshold, while taking more than twice the runtime. The large rate reached its best epoch quickly but produced worse generalization and much worse asymmetric NASA cost. This is the expected step-size tradeoff: smaller updates can refine more slowly; larger updates can move quickly but skip over better parameter regions.

**Decision:** retain learning rate 0.001. Do not add intermediate rates.

### Pre-run declaration for batch size and weight decay

- **Batch-size question:** does batch size 32 provide useful gradient noise and improve generalization over 64, or does it only increase update count and runtime?
- **Sequential rule:** compare batch 32 with the selected batch 64 first. Use the winner as the control for the weight-decay test.
- **Weight-decay question:** does a mild penalty of 0.0001 discourage unnecessarily large weights and improve held-out error?
- **Decision:** accept each change only for at least 1% RMSE improvement, MAE deterioration no greater than 1%, and an increase in absolute near-failure bias no greater than 2 cycles.
- **Stop rule:** close Stage 4 after these two fits. Existing traces show stable training and ordinary early stopping, so scheduler and SGD comparisons would add outputs without a specific unresolved failure.

### Batch-size and weight-decay result

- **Execution:** Google Colab, Tesla T4, clean commit `559affd`, evidence directory `stage4_controls_559affdc_20261206T104745Z` in Drive.
- **Sequential control:** batch size was decided first. Because batch 32 failed its rule, weight decay was compared with the original batch-64 baseline.

| Run | RMSE | MAE | NASA score | Near-failure RMSE | Runtime | Decision |
|---|---:|---:|---:|---:|---:|---|
| Batch 64, no decay | **33.51** | **22.82** | 1,710,743 | 11.81 | **12.47 s** | Retain |
| Batch 32, no decay | 33.42 | 23.09 | **1,434,072** | **10.86** | 16.60 s | Reject: 0.27% RMSE gain and MAE guardrail failure |
| Batch 64, decay 0.0001 | 34.30 | 23.37 | 1,875,250 | 11.14 | 12.46 s | Reject: RMSE and MAE worse |

Batch 32 made twice as many optimizer updates per epoch and improved near-failure error and NASA cost, but it did not materially improve overall RMSE and worsened overall MAE. Mild weight decay did not improve generalization, suggesting that excessive weight magnitude was not the dominant limitation of this small 1,729-parameter model.

**Decision:** freeze Adam with learning rate 0.001, batch size 64, and zero weight decay. Close Stage 4. Do not run scheduler or SGD because the completed traces show stable optimization and the interpretability stop rule has been reached.

## Stage 5: Final configuration across seeds

### Pre-run declaration

- **Purpose:** measure how much random initialization and minibatch order affect the frozen model. This is uncertainty measurement, not model selection.
- **Fixed data:** keep split seed 541 so the same 80 engines train the model and the same 20 engines validate it.
- **Training seeds:** reuse the existing seed-541 baseline and train new seeds 542 and 543.
- **Frozen choices:** shallow adaptive-W50 summaries, minimum history 30, linear RUL target, 17 retained channels, Adam, learning rate 0.001, batch size 64, zero weight decay, and the same early-stopping rule.
- **Reporting:** report all three runs plus mean and population standard deviation. Do not choose the best seed and do not reopen tuning.
- **Implementation correction:** separate `training_seed` from `split_seed`; varying initialization must not change which engines belong to training and validation.

### Seed-confirmation result

- **Execution:** Google Colab, Tesla T4, clean commit `6a30902`, evidence directory `stage5_seeds_6a309029_20261206T105221Z` in Drive.
- **Fairness:** all runs used the same engine split, endpoints, preprocessing, architecture, target, optimizer settings, and stopping rule. Only initialization and minibatch order changed.

| Training seed | RMSE | MAE | Signed bias | NASA score | Best epoch |
|---:|---:|---:|---:|---:|---:|
| 541 | 33.51 | 22.82 | -1.07 | 1,710,743 | 10 |
| 542 | 33.31 | **22.79** | -0.93 | 1,260,601 | 9 |
| 543 | **33.27** | 22.92 | -0.93 | **1,145,769** | 8 |
| Mean | 33.36 | 22.84 | -0.97 | 1,372,371 | — |
| Population standard deviation | 0.11 | 0.05 | 0.07 | 243,815 | — |

RMSE varied by only 0.11 cycles and MAE by 0.05 cycles across seeds, so overall error is stable to initialization and minibatch order. NASA score varied much more proportionally because its exponential penalty magnifies a few large positive or negative errors. That metric variation is a reason to analyze failures, not a reason to choose the best seed.

**Decision:** keep the configuration frozen. Use the predeclared seed-541 checkpoint for Stage 6 validation analysis and report the three-seed distribution. Do not tune again and do not replace seed 541 with the numerically best validation seed.

## Stage 6: Frozen-model analysis

### Pre-run declaration

- **No new fitting:** load the seed-541 best checkpoint and reproduce its saved validation predictions before analysis.
- **RUL ranges:** report the already predeclared near-failure, middle-life, and early-life metrics. Do not redefine bands after seeing errors.
- **Channel contribution:** set one standardized retained channel's current value, mean, and slope to zero at inference. Zero is the training mean in standardized units. Rank the resulting RMSE increase. Report sensor channels separately from operating settings.
- **Interpretation limit:** occlusion measures how much this fitted model depends on a channel when it is removed. Correlated channels can substitute for each other, so a small individual increase does not prove a sensor is physically unimportant.
- **Failure ranking:** rank validation engines by mean absolute trajectory error and preserve the five worst. Record worst cycle, terminal error, upward prediction steps, and prediction volatility.
- **Trajectory selection:** select strong, median, and failure engines by the recorded engine-level error ranking, not by visual preference. Plot predicted and true RUL over cycles.
- **Decision boundary:** Stage 6 explains behavior; it does not reopen architecture, window, or hyperparameter selection.

### Stage 6 result

- **Execution:** Google Colab, Tesla T4, clean commit `9d5841c`, evidence directory `stage6_analysis_9d5841c8_20261206T105916Z` in Drive.
- **Checkpoint reproduction:** the reloaded seed-541 checkpoint reproduced the saved validation predictions within the predeclared 0.1-cycle tolerance.

#### Error changes with RUL

| RUL range | Samples | RMSE | MAE | Signed bias | Interpretation |
|---|---:|---:|---:|---:|---|
| Near failure, 0-30 | 620 | **11.81** | **9.18** | -3.05 | Most accurate; degradation evidence is strongest. |
| Middle life, 31-125 | 1,897 | 25.75 | 18.65 | +12.53 | Model tends to overestimate remaining life. |
| Early life, above 125 | 1,077 | 49.98 | 38.02 | -23.88 | Hardest; long-life engines are compressed toward typical lifetimes. |

Later-life predictions are substantially more accurate than early-life predictions. The model underestimates long early-life RUL because early sensor states do not uniquely reveal when degradation will accelerate. This is a data-identifiability limitation as well as a modeling limitation.

#### Sensor dependence from inference-time occlusion

| Rank | Sensor | Physical quantity | RMSE increase when removed |
|---:|---|---|---:|
| 1 | s20 | W31, high-pressure-turbine coolant bleed | +7.13 |
| 2 | s21 | W32, low-pressure-turbine coolant bleed | +4.51 |
| 3 | s15 | Bypass ratio | +4.02 |
| 4 | s2 | T24, low-pressure-compressor outlet temperature | +3.24 |
| 5 | s7 | P30, high-pressure-compressor outlet pressure | +2.66 |

The frozen model depends most strongly on turbine coolant-flow, bypass-ratio, compressor-temperature, and compressor-pressure signals. This is model dependence, not proof of physical causality. Correlated sensors can substitute for each other, so lower individual occlusion effects do not establish irrelevance.

#### Failure cases and trajectory behavior

- Engine 96 was the worst by mean trajectory absolute error: 50.33 cycles. At cycle 61, true RUL was 275 but the model predicted 115, an underestimation of about 160 cycles. Its unusually long 336-cycle life supports the hypothesis that the model compresses rare long-life engines toward the training population's typical range.
- Engines 65 and 28 showed large positive middle-life errors, predicting substantially more remaining life than truth. These cases help explain the positive middle-life bias and are operationally important because late predictions receive the steeper NASA penalty.
- Objectively selected trajectories were engine 89 (strong), 30 (median), and 96 (failure). Their upward-step fractions were 46.5%, 43.9%, and 46.7%. Even when average error is low, nearby predictions frequently rise rather than decrease.
- The non-monotonicity is expected from a pointwise MLP: it sees a summary at each endpoint but is not trained with a trajectory-smoothness or monotonic-decline constraint. Preserve this as a limitation rather than smoothing predictions after the fact.
- Negative terminal predictions remained in all three cases. Raw predictions are retained for honest comparison; no clipping rule is introduced after validation analysis.

**Decision:** Stage 6 is complete. The model and reporting policy remain frozen. Proceed once to the official test evaluation using seed 541, adaptive W50 summaries, and raw outputs.

## Stage 7: Pre-run declaration for the official test evaluation

- **Purpose:** estimate final generalization on the 100 official FD001 test engines after every modeling choice is frozen.
- **Final fit:** rebuild preprocessing on all 100 labelled training engines and refit the same shallow adaptive-W50 model for exactly nine epochs.
- **Why nine:** frozen seeds 541, 542, and 543 selected epochs 10, 9, and 8 on the untouched validation engines; nine is their median and is fixed before reading test performance.
- **Fixed controls:** seed 541, 32 hidden units, Adam, learning rate 0.001, batch size 64, zero weight decay, minimum history 30, raw predictions, and no clipping.
- **Evaluation unit:** one prediction at the last observed cycle of each test engine, using the supplied `RUL_FD001.txt` value as its true terminal RUL.
- **Outputs:** RMSE, MAE, signed bias, NASA score, RUL-band metrics, per-engine predictions, training trace, checkpoint, code commit, and runtime provenance.
- **Stopping rule:** run once. Whatever the result, do not return to model or hyperparameter selection.

### Stage 7 result

- **Execution:** Google Colab, Tesla T4, clean commit `c90ea45`, evidence directory `stage7_test_c90ea453_20261206T110821Z` in Drive.
- **Final fit:** all 100 labelled training engines, adaptive W50 summaries, seed 541, and exactly nine epochs as declared before evaluation.

| Test population | Samples | RMSE | MAE | Signed bias | NASA score |
|---|---:|---:|---:|---:|---:|
| All official test engines | 100 | **27.04** | **19.46** | **+10.10** | **23,868.65** |
| Near failure, RUL 0-30 | 25 | 13.89 | 9.10 | -6.11 | 60.02 |
| Middle life, RUL 31-125 | 64 | 30.31 | 22.99 | +15.58 | 22,914.74 |
| Early life, RUL above 125 | 11 | 29.38 | 22.50 | +15.05 | 893.89 |

The final model is strongest near failure. Its positive overall bias comes mainly from middle- and early-life terminal cases, where it predicts more life than truth. That direction is operationally important because late maintenance warnings receive the steeper NASA penalty.

The test early-life RMSE is lower than the Stage 6 early-life validation RMSE, but the populations are different. Stage 6 evaluated 1,077 early-life trajectory endpoints; Stage 7 has only 11 terminal test cases above 125 RUL. This difference does not contradict the earlier finding that early-life prediction is difficult.

Raw predictions ranged from -24.61 to 205.66 cycles, with eight negative predictions. The predeclared raw-output rule is preserved. No clipping, seed replacement, or test-guided retraining is performed.

#### Tangible engine-level accuracy

The saved 100-engine prediction table was reanalyzed to express performance as counts rather than only aggregate metrics.

| Absolute prediction error | Engines within threshold |
|---|---:|
| At most 5 cycles | 27 of 100 |
| At most 10 cycles | 43 of 100 |
| At most 15 cycles | 56 of 100 |
| At most 20 cycles | 63 of 100 |
| At most 30 cycles | 76 of 100 |
| At most 40 cycles | 87 of 100 |
| At most 50 cycles | 91 of 100 |

The median engine was missed by 13.34 cycles. One quarter were within 4.68 cycles, while one quarter missed by more than 29.01 cycles. Nine engines missed by more than 50 cycles, and the worst miss was 98.66 cycles. Predictions were too high for 64 engines and too low for 36, confirming that the positive signed bias is broad rather than coming from one isolated outlier.

Near failure, 12 of 25 engines were within five cycles and 20 of 25 were within ten; median absolute error was 5.26 cycles. In middle life, only 14 of 64 were within five and median error rose to 18.85 cycles. For the 11 early-life terminal cases, only one was within five and median error was 16.32 cycles.

**Plain-language interpretation:** the model is useful for approximate maintenance-range estimation and is materially stronger near failure, but it is not a high-precision ±5-cycle predictor across the fleet. Large, mostly optimistic errors remain a material limitation.

**Decision:** Stage 7 and the core experiment are complete. The official test set was evaluated once. Model selection remains closed.

## Plan-change log

| Date | Evidence | Change | Effect on comparisons |
| --- | --- | --- | --- |
| December 6, 2026 | The project requires learning from evidence rather than executing a rigid checklist | Declared the implementation plan to be living; created this separate execution journal | Future changes must preserve or explicitly redefine fair-comparison controls |
| December 6, 2026 | The verified workflow required one stable Drive data location before real runs | Set the Colab FD001 path to `MyDrive/EE541_Project/CMAPSSData/` | All remote phases will read the same three FD001 files; model comparisons are unaffected |
| December 6, 2026 | The goal is to use the strongest free compute actually available rather than block on GPU allocation | Use CPU for data checks and classical baselines; neural code selects CUDA first and records any explicit CPU fallback | Device provenance becomes part of every run; fair comparisons must use the same device policy within a comparison |
| December 6, 2026 | B2 must isolate the incremental contribution of sensors beyond age | Changed B2 from ridge on sensors alone to ridge on `cycle + current retained features` | B1 is now nested inside B2 conceptually, so the B1-to-B2 difference directly tests added sensor information |
| December 6, 2026 | The clean B2 run improved error but produced 197 negative RUL predictions | Require every model to preserve raw predictions and report prediction range and negative counts; permit at most one controlled nonnegative-output comparison if neural models repeat the issue | Primary metrics remain comparable because no prediction clipping is applied |
| December 6, 2026 | A1 cannot be compared fairly with the all-cycle B2 result when A2-A4 require 50 cycles of history | Use the same 50-cycle-eligible endpoints for A1-A4 and add a `B2_50` ridge reference on those exact endpoints | Stage 2 architecture differences are no longer confounded by different samples |
| December 6, 2026 | Too many outputs can weaken first-principles interpretation even when the runs are technically valid | Added an interpretability stop rule: reduce planned experimentation when the resulting evidence cannot be explained clearly and honestly | The run budget is now a ceiling rather than a target; fewer controlled comparisons take priority over exhaustive coverage |
| December 6, 2026 | The first Stage 2 notebook attempt raised `NameError: datetime is not defined` before training because it depended on a skipped Phase 0 import | Made Stage 2 notebook cells import `datetime`, `timezone`, and `json` within their own section | No experimental comparison changed; the correction only makes the Stage 2 section independently executable |
| December 6, 2026 | A2 substantially outperformed both CNNs, while A3 and A4 showed falling training loss but worsening validation loss | Permit exactly one A3 correction with weight decay `0.0001`; if it fails, stop the CNN branch and use A2 summaries for window testing | The correction changes only regularization and preserves the original comparator, split, seed, samples, and decision rule; it prevents open-ended CNN tuning |
| December 6, 2026 | The A3 weight-decay correction reproduced the same best epoch and essentially the same errors as unregularized A3 | Close the CNN branch and select A2 for window-length testing | Stage 3 still answers the temporal-context question, but with the representation that generalized best instead of training more failed CNN variants |
| December 6, 2026 | An A3-only launch tried to execute the full A1-A4 decision and raised `KeyError` after saving model artifacts | Make focused runs return a valid partial summary unless all four chained comparators are present | No model calculation changed; the clean correction rerun records the fixed commit and complete provenance |
| December 6, 2026 | Post-stage review showed that CNN depth was tested, but depth was never isolated for the winning A2 summary representation | Add one predeclared A2-versus-A2D comparison with identical inputs and training controls | Stage 2 is reopened for one bounded question; the CNN branch stays closed and Stage 3 waits for this decision |
| December 6, 2026 | A2D improved near-failure error and negative-output behavior but worsened overall RMSE, MAE, absolute near-failure bias, and early-life error | Retain shallow A2 and close the depth branch after the single predeclared comparison | Stage 3 proceeds with A2; the mixed result is preserved as evidence that added depth changes failure behavior without improving overall generalization |
| December 6, 2026 | Source reinspection confirmed that 30-50 cycles is a suggested starting range, 50 is not a known optimum, and 80 is not required | Narrow Stage 3 to one new W30 run against the existing W50 reference; make W80 conditional on a clear W50 gain | The core comparison still satisfies the required window analysis while avoiding an unjustified long-window run and its short-history coverage problem |
| December 6, 2026 | W50 improved RMSE by 7.88% and MAE by 9.21% over W30 on identical endpoints, passing the W80 trigger | Run a bounded W50-versus-W80 audit on newly aligned cycle-80+ endpoints | Two fits are required to isolate history length from the smaller training set; no other window lengths are opened |
| December 6, 2026 | W80 improved RMSE by 13.13% and MAE by 12.96% over W50 on cycle-80+ endpoints, but 23 test engines have shorter histories | Compare one adaptive W50 control with one adaptive W80 candidate on identical cycle-30+ endpoints | The audit tests a deployable coverage rule without padding or a multi-model fallback; the window branch closes after this decision |
| December 6, 2026 | Adaptive W80 worsened RMSE by 3.77% and MAE by 5.29% on the full deployable endpoint population | Select adaptive W50 and close the window branch | The project uses one model with up to 50 cycles of available history; no padding, switching, or extra window search is added |
| December 6, 2026 | Architecture and history policy are frozen, and the interpretability budget should remain bounded | Start Stage 4 with only two learning-rate candidates against the reused baseline; keep scheduler and optimizer conditional | The first hyperparameter comparison isolates optimizer step size without running a Cartesian grid |
| December 6, 2026 | Learning rate 0.0003 gained only 0.55% RMSE at more than twice the runtime, while 0.003 converged faster but generalized worse | Retain 0.001 and do not test intermediate rates | The experiment answers step-size behavior without tuning to tiny validation differences |
| December 6, 2026 | Learning-rate traces were stable and ended through normal early stopping | Run one batch-size control and one sequential weight-decay control; skip scheduler and SGD | Stage 4 retains coverage of gradient noise and regularization while cutting experiments that lack a data-driven trigger |
| December 6, 2026 | Batch 32 failed the MAE guardrail and weight decay worsened both RMSE and MAE | Retain the original batch 64 and zero-decay recipe; close Stage 4 | The final recipe is frozen and scheduler/SGD are omitted because no unresolved optimization failure remains |
| December 6, 2026 | Final-seed confirmation must vary training randomness without changing the engine partition | Add a separate `training_seed` while preserving split seed 541 | Seeds 541, 542, and 543 measure initialization/minibatch variation on identical data |
| December 6, 2026 | Three frozen-configuration seeds produced RMSE 33.36 ± 0.11 and MAE 22.84 ± 0.05, while NASA score was more variable | Keep the model frozen and use the predeclared seed-541 checkpoint for detailed analysis | Stage 6 analyzes error structure and failures; it does not select the best validation seed |
| December 6, 2026 | Frozen-model analysis showed near-failure RMSE 11.81 versus early-life RMSE 49.98, strong dependence on sensors 20/21/15/2/7, and frequent upward trajectory steps | Preserve early-life ambiguity, correlated-sensor caveats, negative outputs, and non-monotonicity as reportable limitations | Stage 6 closes without retraining, clipping, smoothing, or removing sensors; the frozen pipeline is ready for one test evaluation |
| December 6, 2026 | Frozen seeds selected best epochs 10, 9, and 8, while the final fit can legitimately use all labelled training engines but not test-guided early stopping | Refit the unchanged model on all 100 training engines for the predeclared median of nine epochs | The official test set is evaluated once and cannot alter preprocessing, architecture, optimization, output handling, or training duration |
| December 6, 2026 | The one-time official test produced RMSE 27.04, MAE 19.46, bias +10.10, NASA score 23,868.65, and eight negative predictions | Freeze and report the result without clipping, rerunning another seed, or tuning the middle-life bias | The core experiment is complete; test evidence informs interpretation and limitations only |
