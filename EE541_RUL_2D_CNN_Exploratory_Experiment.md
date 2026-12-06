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

Pending execution.
