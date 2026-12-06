# EE 541 RUL: Exploratory W30 2D-CNN Experiment

## Role and boundary

This is a separate, bounded hunch test requested after the core experiment and after the official FD001 test results had already been inspected. It does not reopen or replace the primary model-selection record. Its test metrics are post-test exploratory evidence, not a fresh unbiased generalization estimate.

## Question

Can a basic two-dimensional convolutional neural network learn useful local patterns directly from a time-by-feature matrix and outperform the previously selected summary MLP on the already-observed official test metrics?

## Why one W30 model

- The course problem statement suggests treating a window as `time × sensors` for 2D convolution.
- Every FD001 test engine has at least 31 observed cycles. A strict 30-cycle window therefore covers all 100 engines without padding, adaptive resizing, or model switching.
- This experiment tests one hunch only. It does not compare W30, W50, and W80 or tune alternative CNN designs.

## Pre-run declaration

### Data and comparison controls

- Keep the existing engine split: 80 development-training engines and 20 validation engines from split seed 541.
- Fit feature normalization only on the engines used for training each fit.
- Remove the same seven exactly constant channels, leaving 17 retained settings and sensors.
- Use a strict `30 × 17` standardized matrix. No current-cycle scalar, mean, slope, padding, augmentation, or clipping is added.
- Use linear RUL targets and the existing RMSE, MAE, signed-bias, NASA-score, and RUL-band definitions.

### Fixed architecture

1. Input shape: `batch × 1 × 30 cycles × 17 channels`.
2. `Conv2d(1, 16, 3×3, padding=1)` and ReLU.
3. `MaxPool2d(2×2)`.
4. `Conv2d(16, 32, 3×3, padding=1)` and ReLU.
5. Adaptive average pooling to `1×1`.
6. One linear output for RUL.

The convolution across the channel axis follows the suggested image-like formulation. It assumes that local adjacency in the retained feature ordering can be useful; this is an experimental assumption, not a claim that sensor columns form a physical spatial grid.

### Training and final-fit rule

- Adam, learning rate 0.001, batch size 64, zero weight decay, seed 541.
- Maximum 60 epochs with the existing validation early-stopping rule.
- Train the single CNN once on the existing 80/20 split. Use its validation-selected best epoch as the fixed epoch count for one refit on all 100 training engines.
- Evaluate one terminal prediction for each test engine using its last 30 observed cycles.

### Outputs

- Validation and post-test RMSE, MAE, signed bias, NASA score, and negative predictions.
- Official-test counts within ±5, ±10, ±15, ±20, ±30, ±40, and ±50 cycles.
- Median, upper-quartile, and worst absolute test errors.
- Model size, epoch history, checkpoints, raw predictions, compute provenance, and Git commit.

## Results

Run: `exploratory_2dcnn_7246ea97_20261206T223059Z`

Evidence: `/content/drive/MyDrive/EE541_Project/online_runs/exploratory_2dcnn_7246ea97_20261206T223059Z`

The validation fit reached the predeclared 60-epoch maximum. Its validation RMSE was 39.6194 and validation MAE was 29.4758. The final model was then refit on all 100 training engines for the same 60 epochs before official-test evaluation.

### Official-test comparison

| Measure | Selected model | W30 2D CNN | Better result |
|---|---:|---:|---|
| RMSE | 27.0372 | 35.8244 | Selected model |
| MAE | 19.4619 | 27.5312 | Selected model |
| Signed bias | +10.1010 | +19.5994 | Selected model; closer to zero |
| NASA score | 23,868.65 | 162,706.94 | Selected model |
| Within ±5 cycles | 27/100 | 12/100 | Selected model |
| Within ±10 cycles | 43/100 | 26/100 | Selected model |
| Within ±15 cycles | 56/100 | 35/100 | Selected model |
| Within ±20 cycles | 63/100 | 46/100 | Selected model |
| Within ±30 cycles | 76/100 | 62/100 | Selected model |
| Within ±40 cycles | 87/100 | 78/100 | Selected model |
| Within ±50 cycles | 91/100 | 82/100 | Selected model |

The 2D CNN's median absolute test error was 21.8482 cycles. Its 75th-percentile error was 36.9018 cycles, and its worst error was 116.8336 cycles. It overpredicted RUL for 72 engines and underpredicted for 28, showing a strong unsafe-side positive bias.

### Conclusion

The hunch was not supported by this controlled run. The basic W30 2D CNN performed worse than the selected model on every reported official-test measure. Its RMSE was 32.5% higher and its MAE was 41.5% higher. Only 12 engines were within ±5 cycles, compared with 27 for the selected model.

This does not prove that every convolutional model is unsuitable. It shows that this specific image-like 2D formulation did not help. A likely limitation is that a `3×3` filter assumes neighboring feature columns have meaningful local relationships, while the retained sensor order is a table convention rather than a physical spatial layout. The result supports retaining the simpler selected model instead of adding CNN complexity for its own sake.

### Execution note

The saved provenance reports PyTorch `2.14.1+cpu`; therefore, this run used Colab's CPU despite the notebook UI having previously shown a T4 runtime. The completed evidence remains valid, but the 795.8-second runtime should not be interpreted as GPU training speed.

Because official test labels were already inspected before this hunch was proposed, this remains post-test exploratory evidence and does not replace the primary model's one-time test estimate.
