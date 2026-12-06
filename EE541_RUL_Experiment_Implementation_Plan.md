# EE 541 RUL Experiment Implementation Plan

## Purpose

This plan converts the submitted proposal into a manageable implementation sequence. It keeps the experiments needed to understand the data, compare meaningful model choices, and answer the course's expected analysis questions. It removes model training that would only create more combinations without adding a clear lesson.

The governing rule is simple:

> Every training run must answer one stated question. If a run does not change a decision or explain model behavior, we do not run it.

> **Interpretability stop rule:** If the planned runs, outputs, metrics, or comparisons become too numerous to explain clearly from first principles, reduce the experiment scope before training more models. Prefer fewer controlled comparisons that we can understand honestly over broader experimentation that produces results we cannot interpret.

The project's deeper goal is to build an understanding of deep learning from fundamentals. Each stage must therefore explain the new technique before using it, state what capability it adds, predict what we expect it to change, and compare that expectation with the observed evidence. A result is useful even when performance does not improve, provided we interpret the failure honestly and explain what it teaches us about the model, training process, or data.

This is an implementation plan, not a claim that the experiments have already been completed.

## Scope decision

### Keep in the core project

- One fixed FD001 train-validation split by engine.
- Training-only preprocessing and normalization.
- Simple baselines before neural networks.
- A shallow current-cycle multilayer perceptron (MLP), the same class of model with simple temporal summaries, and compact one-block and two-block one-dimensional convolutional neural networks (1D CNNs).
- A controlled 30-versus-50-cycle comparison; 80 cycles is conditional on a clear 50-cycle gain.
- A small, sequential hyperparameter investigation on the selected shallow MLP.
- Three seeds for the final selected neural configuration only.
- Error analysis by RUL range, sensor contribution, failure cases, and predicted RUL trajectories.
- One final evaluation on the official test set after every choice is frozen.

### Remove from the core project

- The 2D CNN. Adjacent sensor columns do not represent a physical spatial neighborhood, so this model adds complexity without a strong first-principles reason.
- Recurrent or Long Short-Term Memory models. They are not required to answer the current questions. They become optional only if the selected CNN clearly fails to use longer history.
- Full hyperparameter grids and all permutations of learning rate, batch size, regularization, schedule, and optimizer.
- Repeating every architecture with multiple seeds.
- Retraining once per sensor. Sensor contribution will use inference-time occlusion first, which requires no new training.
- Core experiments on capped RUL, artificial noise, smoothing, denoising, or data augmentation. The released data already contain simulated noise. These are optional extensions only after the required work is complete.
- Additional windows such as 40 and 60 cycles. An 80-cycle run is also excluded from the core plan unless the predeclared 30-versus-50 result triggers it.

## Questions the experiments must answer

1. **Do sensors add useful information beyond a constant prediction and engine age?**
2. **Do nonlinear sensor interactions improve prediction?**
3. **Does ordered recent history improve prediction?**
4. **Does a second convolutional block add useful depth, or only complexity?**
5. **Does 50-cycle context improve meaningfully over 30 cycles, and is there evidence to justify testing 80?**
6. **How do a few important training choices affect convergence and generalization?**
7. **Are predictions more accurate near failure or earlier in engine life?**
8. **Which sensors contribute most to the selected model?**
9. **Where does the model fail, and are its predicted trajectories smooth and physically sensible?**

## Learning and interpretation standard

Before each new technique is implemented, document:

- The problem the technique is intended to solve.
- Its mechanism in plain language, including the input and output tensor shapes.
- The hypothesis: what behavior or metric should change, and why.
- The controlled comparison that can support or reject that hypothesis.

After each experiment, document:

- What changed and what stayed fixed.
- What happened to training, validation, and RUL-specific behavior.
- Whether the hypothesis was supported, contradicted, or left uncertain.
- What was learned and what decision follows.

We will not describe an underperforming model as a wasted run. We will preserve it when it reveals overfitting, unstable optimization, insufficient temporal context, unnecessary depth, or a weak assumption about the data.

## Fixed experimental protocol

These choices remain fixed unless a data-integrity check proves that they are invalid.

- **Dataset:** C-MAPSS FD001 only.
- **Split:** 80 training engines and 20 validation engines, selected once with seed 541. Every cycle and window from one engine stays in the same partition.
- **Official test set:** untouched until the model, preprocessing, window, hyperparameters, and reporting rules are frozen.
- **Target:** linear RUL, where the target at cycle `t` is the engine's final failure cycle minus `t`.
- **Features:** remove channels that are exactly constant in the training engines. Keep the remaining operating settings and sensors. Record the final feature list.
- **Normalization:** calculate means and standard deviations from training engines only. Apply those values unchanged to validation and test engines.
- **Neural loss:** mean squared error.
- **Selection metric:** validation root mean squared error (RMSE).
- **Supporting metrics:** mean absolute error (MAE), signed bias, NASA asymmetric score, parameter count, runtime, best epoch, and training-validation curves.
- **Initial neural recipe:** Adam, learning rate 0.001, batch size 64, no weight decay, fixed learning rate, early stopping, and a maximum of 100 epochs.
- **Checkpoint rule:** save the epoch with the lowest validation RMSE.
- **Comparison rule:** use the same split, target, features, normalization, eligible prediction endpoints, seed, training budget, and evaluation code unless the experiment explicitly changes one of them.
- **Compute rule:** use CPU for data checks and small classical baselines. Neural code selects CUDA first, then another supported accelerator, then CPU. Every run records the actual device and whether mixed precision was used. CPU fallback is explicit, never silent.

For the core window comparison, train and evaluate both models on the same endpoints with at least 50 observed cycles. This prevents the 30-cycle model from receiving easier or more numerous cases than the existing 50-cycle reference. If the conditional 80-cycle gate passes, define a new common-endpoint and short-history coverage rule before that run.

## Stage 0: Validate data and metrics before training

This stage does not train a neural network.

- Confirm column count, engine identifiers, cycle ordering, and absence of parsed missing values.
- Reproduce the known FD001 engine counts and lifetime range.
- Identify constant training channels and freeze the retained feature list.
- Create the engine split before constructing windows.
- Unit-test linear RUL labels on a small engine trajectory.
- Unit-test RMSE, MAE, signed bias, and both branches of the NASA score using hand-calculated errors.
- Verify tensor shapes for a small batch from each window length.
- Verify that normalization statistics come only from training engines.

**Gate:** no model training begins until all integrity and metric checks pass.

## Stage 1: Establish meaningful baselines

| Run | Model | Main question | Training cost |
| --- | --- | --- | --- |
| B0 | Training-target mean | How well does a constant prediction perform? | No optimization |
| B1 | Cycle-only linear regression | How much can engine age explain by itself? | Very low |
| B2 | Ridge regression on cycle plus current retained features | Do current sensor values add evidence beyond age? | Very low |

Use the same validation engines and report RMSE, MAE, signed bias, and NASA score. B0 and B1 are controls, not serious final models.

**Decision:** sensors show useful evidence if B2 improves both RMSE and MAE over B1 and its absolute near-failure bias is no more than 2 cycles worse than B1. If it does not, stop and audit preprocessing, target construction, and sensor behavior before building neural models.

## Stage 2: Explore architecture with controlled additions

| Run | Model | Capability added | Question answered |
| --- | --- | --- | --- |
| A1 | Shallow current-cycle MLP | Nonlinear interactions | Do nonlinear current sensor relationships improve over ridge regression? |
| A2 | Shallow MLP using current value, 50-cycle mean, and 50-cycle slope | Coarse recent history | Does recent history help before introducing learned temporal filters? |
| A3 | One-block 1D CNN, 50-cycle window | Learned ordered local patterns | Do learned temporal filters improve over manual summaries? |
| A4 | Two-block 1D CNN, 50-cycle window | Additional depth and receptive field | Is the second convolutional block justified? |

Keep these networks compact. Use the same starting training recipe and seed. Do not tune each architecture independently before comparing them.

For a fair architecture comparison, all four neural models use only endpoints with at least 50 cycles of history. Refit the Stage 1 ridge model on these same training endpoints and evaluate it on these same validation endpoints as `B2_50`. This is a reference calculation, not an additional modeling hypothesis. Compare A1 with `B2_50`, A2 with A1, A3 with A2, and A4 with A3.

For every model, preserve raw predictions and report their minimum, maximum, and number below zero. Primary metrics use the raw predictions. If neural models also produce physically impossible negative RUL values, add at most one controlled comparison using a nonnegative output function; do not silently clip predictions.

**Decision rules:**

- Prefer a neural model only when its RMSE improves by at least 2% over the simpler comparison and its MAE and near-failure behavior do not meaningfully deteriorate.
- Define “do not meaningfully deteriorate” before training as: MAE increases by no more than 1%, and absolute near-failure bias increases by no more than 2 cycles.
- If A4 is within 1% RMSE of A3, choose A3 because it is simpler.
- If a model is unstable, preserve the failed run and explain the training behavior before attempting one justified correction.

**Bounded correction rule after the first Stage 2 run:** If a CNN's training loss keeps improving while validation loss worsens, allow one A3 correction with weight decay `0.0001` while holding every other choice fixed. If corrected A3 still fails the A3-versus-A2 decision rule, stop the CNN branch. Do not tune more CNN variants merely to obtain a better number.

**Original executed decision:** A2 was selected. Both CNNs underperformed, and the single A3 weight-decay correction did not improve generalization. The CNN branch remains closed.

### Bounded A2 depth audit added after review

The original comparisons tested depth only inside the CNN branch. They did not answer whether the winning A2 representation benefits from additional fully connected layers. A deeper CNN failing does not prove that a deeper MLP using A2's current values, means, and slopes will fail.

Add exactly one controlled candidate, `A2D`: three hidden layers, each width 32, using the identical 52 A2 inputs. Compare it with a clean A2 rerun from the same commit. Keep the engine split, eligible endpoints, preprocessing, target, seed, optimizer, learning rate, batch size, early stopping, and raw-prediction policy fixed. The added capability is depth alone; no CNN branch is reopened.

**Hypothesis:** extra fully connected layers may learn higher-order interactions among current sensor state, recent level, and recent trend. The competing risk is overfitting because FD001 has only 100 independent engine trajectories.

**Decision:** select A2D only if it improves validation RMSE by at least 2%, increases MAE by no more than 1%, and increases absolute near-failure bias by no more than 2 cycles. Otherwise retain shallow A2. After this single comparison, close Stage 2 and proceed to the window study.

**Executed depth-audit result:** retain shallow A2. A2D increased overall RMSE from 27.65 to 28.92 and MAE from 19.12 to 19.39. It improved near-failure RMSE from 9.40 to 7.28 and reduced negative predictions from 135 to 9, but its absolute near-failure bias increased from 2.23 to 5.58 cycles and its early-life RMSE increased from 41.06 to 46.95. It failed all three predeclared selection conditions. No additional depth variants will be trained.

## Stage 3: Test temporal window length

The course presents 30-50 cycles as a starting range, not a proven optimum, and requires comparison across window sizes without prescribing 80 cycles. The shortest observed FD001 test history is 31 cycles, so 80 cycles would also introduce a substantial coverage problem unless a separate short-history rule were added.

Use shallow A2 and the unchanged training recipe. Both models use current value, window mean, and window slope. The core comparison changes only how many recent cycles produce the mean and slope.

| Run | Window | Status | Interpretation |
| --- | --- | --- | --- |
| W30 | 30 cycles | One new run | Short context that covers every observed test history |
| W50 | 50 cycles | Reuse the verified A2 reference | Course-suggested upper starting point; not assumed optimal |
| W80 | 80 cycles | Conditional only | Longer context, tested only if W50 clearly beats W30 |

Train W30 on the exact training endpoints used by W50 and evaluate it on the exact same validation engine-cycle endpoints. The runner must verify endpoint identity against the saved W50 predictions before training.

**Core decision:** select W30 when its RMSE is within 1% of W50 and its MAE and near-failure bias remain within the existing guardrails. Otherwise retain W50.

**W80 gate:** run W80 only if W50 improves RMSE over W30 by at least 2%, increases MAE by no more than 1%, and increases absolute near-failure bias by no more than 2 cycles. Passing this gate shows that added history helped from 30 to 50; it does not prove that 80 will help. If the gate fails, stop the window search.

The gate passed: on identical cycle-50+ endpoints, W50 improved RMSE by 7.88% and MAE by 9.21% over W30 while leaving near-failure bias essentially unchanged. Therefore perform one bounded W80 audit. Train both a W50 control and W80 candidate on identical cycle-80+ training endpoints and evaluate them on identical cycle-80+ validation endpoints. Retraining the W50 control is necessary because the earlier W50 model saw extra cycle-50-to-79 training examples; reusing it would confound history length with training-set size.

This W80 audit answers only whether longer context helps when 80 cycles are available. It does not solve short-history coverage: 23 of the 100 FD001 test engines have fewer than 80 observed cycles, including 7 with fewer than 50. Select W80 only if it improves RMSE by at least 2%, worsens MAE by no more than 1%, and increases absolute near-failure bias by no more than 2 cycles. If W80 passes, a separate, explicit short-history fallback must be validated before final test evaluation. Otherwise retain W50 and stop the window search.

**Executed W80 result:** on identical cycle-80+ endpoints, W80 reduced RMSE from 20.15 to 17.51 and MAE from 13.71 to 11.93 relative to the retrained W50 control. This is a 13.13% RMSE improvement and a 12.96% MAE improvement. W80 also improved RMSE in all three RUL bands and passed the near-failure-bias guardrail. The long-history hypothesis is supported.

Run one final coverage audit before freezing the window policy. A single adaptive-summary model uses the most recent `min(maximum window, observed history)` cycles. Compare maximum windows of 50 and 80 on identical endpoints with at least 30 observed cycles. Both models therefore cover every observed FD001 test history, whose minimum is 31 cycles, without padding or switching among separately trained models. The input width remains unchanged because current value, mean, and slope each produce one number per feature regardless of history length.

Select adaptive W80 only if it improves RMSE by at least 2%, worsens MAE by no more than 1%, and increases absolute near-failure bias by no more than 2 cycles. Otherwise select adaptive W50. This is a deployment-coverage check, not an invitation to test more window lengths.

**Executed coverage result:** adaptive W50 achieved RMSE 33.51 and MAE 22.82; adaptive W80 achieved RMSE 34.77 and MAE 24.03 on the same cycle-30+ endpoints. W80 worsened RMSE by 3.77% and MAE by 5.29% and failed the guardrails. Select adaptive W50 and close the window branch. The large difference from the strict cycle-80+ scores is expected because the coverage audit includes 1,000 additional, earlier and harder validation endpoints; scores from the two endpoint populations must not be compared as if they were the same task.

## Stage 4: Run a focused hyperparameter investigation

Use only the selected shallow A2 architecture and adaptive-W50 history rule. Change one training choice at a time. Reuse the clean adaptive-W50 run whenever it already matches the comparison.

| Investigation | Configurations | Maximum new runs | What to learn |
| --- | --- | ---: | --- |
| Learning rate | 0.0003, 0.001, 0.003 | 2 | Slow learning, stable convergence, or oscillation |
| Batch size | 32 versus 64 | 1 | Gradient noise, runtime, and generalization |
| Weight decay | 0 versus 0.0001 | 1 | Whether mild regularization reduces the train-validation gap |
| Schedule | Fixed rate versus ReduceLROnPlateau | Conditional | Run only if the selected fixed-rate trace plateaus before useful convergence |
| Optimizer recipe | Selected Adam recipe versus one predeclared momentum-SGD recipe | Conditional | Run only if Adam shows instability not explained by learning rate |

Apply the chosen value from one row before moving to the next row. Do not run the Cartesian product of all values.

**Decision:** accept a more complex training choice when it improves RMSE by at least 1%, clearly improves stability, or reduces computation without meaningful metric loss. Otherwise keep the simpler recipe.

Begin with the learning-rate screen only. Compare Adam rates 0.0003 and 0.003 with the reused 0.001 baseline on identical endpoints. This directly tests step size: too small may learn slowly within 60 epochs, while too large may overshoot useful minima or fluctuate. After this result, evaluate whether batch size and weight decay still answer distinct questions. Scheduler and SGD are not automatic runs.

**Executed learning-rate result:** retain 0.001. The 0.0003 candidate improved RMSE by only 0.55%, below the 1% threshold, increased MAE by 0.61%, and required 43 epochs rather than 20. The 0.003 candidate finished in 15 epochs but worsened RMSE by 1.22%, MAE by 2.31%, near-failure error, and NASA score. Smaller steps were slower without meaningful generalization gain; larger steps converged quickly to a worse solution.

Complete Stage 4 with two sequential one-factor controls. First compare batch size 32 with the selected batch size 64. Then compare weight decay 0.0001 with zero using whichever batch size the first control selects. Apply the same 1% RMSE and safety guardrails. Stop after these two fits: the traces show normal early stopping rather than instability or an unresolved late plateau, so neither SGD nor a scheduler is justified.

**Executed final controls:** retain batch size 64 and zero weight decay. Batch 32 improved RMSE by only 0.27%, increased MAE by 1.19%, and took longer. Weight decay 0.0001 worsened RMSE by 2.36% and MAE by 2.41%. Stage 4 is closed. Freeze the shallow adaptive-W50 model with Adam, learning rate 0.001, batch size 64, and zero weight decay.

## Stage 5: Confirm the selected model

- Freeze architecture, window, features, target, preprocessing, optimizer, and training choices.
- Train the final configuration with seeds 541, 542, and 543.
- Reuse an earlier run if it exactly matches the frozen configuration and seed.
- Report each run, the mean, and the standard deviation. Do not tune again after viewing these repetitions.
- Select one deterministic checkpoint rule for producing the final test predictions.

This stage measures training variation. It does not reopen architecture or hyperparameter search.

**Executed seed result:** seeds 541, 542, and 543 produced RMSE `33.51`, `33.31`, and `33.27`, for mean `33.36` and population standard deviation `0.11`. MAE mean was `22.84` with standard deviation `0.05`. NASA score varied more because its exponential penalty is sensitive to a small number of large errors. Keep the configuration frozen and use the predeclared seed-541 checkpoint for detailed validation analysis; do not select the numerically best seed after seeing validation results.

## Stage 6: Produce the required analysis without extra model training

### Error by RUL range

Report RMSE, MAE, signed bias, NASA score, and sample count for:

- Near failure: RUL 0-30 cycles.
- Middle life: RUL 31-125 cycles.
- Early life: RUL above 125 cycles.

Use validation predictions during development. Explain whether later cycles predict RUL better because degradation is more visible, or whether near-failure noise and limited examples make them harder.

### Sensor contribution

For the selected model, replace one standardized channel at a time with zero, which represents its training mean after standardization. Measure the increase in validation RMSE. Rank sensors by this change.

This is an inference-time occlusion analysis. It requires evaluation passes but no retraining. State that correlated sensors can share information, so a small individual effect does not prove that a sensor is useless.

For the summary MLP, occluding one retained channel means setting its standardized current value, window mean, and window slope to zero together. Keep the standardized cycle input unchanged. Rank all retained channels, then report sensor channels separately from operating settings.

### Failure cases

- Rank validation engines by their endpoint absolute error and by their worst trajectory error.
- Inspect the five largest-error engines.
- Compare overestimation and underestimation, engine lifetime, RUL range, sensor behavior, and prediction stability.
- Form a specific hypothesis for each major failure pattern.

### Predicted RUL trajectories

Plot predicted and true RUL across cycles for three validation engines:

- One near the median error.
- One strong case.
- One failure case.

Inspect whether predictions follow the downward degradation trend, fluctuate sharply between nearby cycles, or systematically overestimate remaining life. The engines are selected by a recorded ranking rule, not by visual preference.

### Training behavior and lessons

- Plot training and validation loss for the main architecture and hyperparameter comparisons.
- Preserve failed, divergent, and underperforming runs.
- Explain what each comparison taught about model capacity, temporal context, optimization, or the data.
- Report model size and runtime so that a small metric gain is not presented as automatically worthwhile.

**Executed Stage 6 result:** near-failure RMSE was `11.81`, middle-life RMSE was `25.75`, and early-life RMSE was `49.98`, so later-life predictions were much more accurate. Sensors 20, 21, 15, 2, and 7 caused the largest RMSE increases under grouped current/mean/slope occlusion. Objectively selected strong, median, and failure trajectories all showed frequent upward prediction steps, confirming that the pointwise MLP does not enforce monotonic degradation. These findings are reported as limitations and do not reopen training.

## Stage 7: Final official test evaluation

Run this stage once after all choices are frozen.

- Refit preprocessing on all 100 labelled training engines under the frozen protocol.
- Refit the unchanged model for exactly nine epochs. Nine is the median of the frozen seeds' validation-selected best epochs: 10, 9, and 8.
- Generate one terminal RUL prediction for each of the 100 FD001 test engines.
- Report RMSE, MAE, NASA score, signed bias, and per-engine error distribution.
- Save the final configuration, Git commit, package versions, seed, checkpoint, predictions, and metrics.
- Do not use test labels for early stopping. Do not use the test result to return to model selection.

**Executed Stage 7 result:** after refitting on all 100 labelled training engines for the predeclared nine epochs, the frozen model achieved RMSE `27.04`, MAE `19.46`, signed bias `+10.10`, and NASA score `23,868.65` on the 100 official test engines. Near-failure RMSE was `13.89`; middle-life and early-life terminal cases had positive biases of `+15.58` and `+15.05`. Eight raw predictions were negative. The test set is closed: these findings are reported without clipping, rerunning another seed, or reopening model selection.

## Run budget

The run budget is a maximum, not a target. We may cut it further when accumulated outputs become difficult to connect to one hypothesis, one controlled change, and one defensible conclusion.

Completed Stage 1 and Stage 2 runs remain preserved as evidence. From the start of Stage 3, the remaining core plan has a maximum of:

- 1 core W30 run because the verified W50 A2 result is reused.
- 2 conditional common-endpoint fits only if the predeclared W80 gate passes: one W50 control and one W80 candidate.
- 2 adaptive-history coverage fits only because W80 passed but cannot cover every test history under a strict window rule.
- Up to 4 core sequential hyperparameter runs: two learning-rate candidates, one batch-size candidate, and one weight-decay candidate. Scheduler and SGD are conditional only.
- 2 additional seed runs because one matching seed-541 run is reused.
- 1 final official test evaluation with the frozen model.

This leaves at most 9 additional fitted configurations before the final test evaluation, plus the two conditional W80-audit fits and two required coverage fits. It is a ceiling, not a target. Sensor occlusion, RUL-band metrics, failure analysis, and trajectory plots reuse saved predictions or checkpoints and do not train new models.

## Optional extensions

Optional work begins only after every core analysis is complete and the report is supportable.

1. One controlled Gaussian-noise augmentation run to test robustness.
2. One recurrent model only if later evidence supports a specific unresolved ordered-memory question; it is not triggered by the core window comparison alone.
3. One capped-RUL sensitivity run if target definition becomes a major limitation in the error analysis.

Optional results must be labeled as extensions. They must not delay the core submission.

## Required artifact for every run

Each run directory must contain:

- Run identifier and the question tested.
- Git commit and configuration.
- Data split identifier and retained feature list.
- Seed, device, package versions, start time, and runtime.
- Epoch-level training and validation losses.
- Best epoch and checkpoint.
- RMSE, MAE, signed bias, NASA score, parameter count, and termination reason.
- A short conclusion stating what changed, what happened, and what was learned.

## Completion criteria

The experimentation is complete when:

- All data and metric checks pass.
- Baselines, MLP, CNN depth, window, and focused training comparisons are complete.
- The selected model has three seed results.
- Error by RUL range, sensor contribution, failure cases, and trajectory behavior are analyzed.
- Fair-comparison controls and failed runs are documented.
- The official test set has been evaluated once with the frozen pipeline.
- The report explains the lessons from the comparisons instead of presenting only the best score.
- Every added deep-learning technique is explained from first principles and tied to observed behavior.
- Negative and uncertain results are reported honestly rather than hidden.
