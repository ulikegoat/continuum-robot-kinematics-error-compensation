# Continuum Lab

**Machine learning-based error compensation for continuum robot kinematics**
*Kompenzácia chýb kinematiky kontinuum robota pomocou strojového učenia*

This diploma project asks a practical question: how much can measured or simulated endpoint error be removed from an analytical continuum-robot model without replacing its geometry? The work proceeds from piecewise constant-curvature (PCC) kinematics through a controlled synthetic reference study to seven held-out tests on physical endpoint measurements. The browser workstation lets a reader inspect these saved results and command-level predictions; it does not train models or run benchmarks.

The distinction between the two reference sources is fundamental. `synthetic_reference.py` (historically `real_model.py`) is a **perturbed PCC model**, not an identified physical robot. Phase 6 uses measured physical **tip positions**. It contains no measured robot backbone, dynamic trajectory, or independent sensor-frame calibration. The physical scene therefore renders a train-registered analytical PCC curve and measured endpoints only.

## Application showcase

<a href="figures/gui/residual_compensation_3d.png.png"><img src="figures/gui/residual_compensation_3d.png.png" alt="Continuum Lab residual compensation workspace with registered PCC backbone and measured endpoint" width="960"></a>

*Residual compensation workspace. Interactive visualization of the registered PCC backbone, measured endpoint and Polynomial Ridge degree-2 residual correction.*

<a href="figures/gui/model_analysis_random.png.png"><img src="figures/gui/model_analysis_random.png.png" alt="Continuum Lab model analysis of six endpoint predictors on the random physical test split" width="960"></a>

*Experimental model analysis. Endpoint prediction errors across six methods on the random physical test split containing 4,538 observations.*

## Methodology

The forward correction adds a learned Cartesian residual to the analytical prediction: `p_corr(Δl) = p_PCC(Δl) + f_NN(Δl)`. Training uses pairs of tendon commands and synthetic-reference residuals. The independent held-out reference is used only to score baseline and corrected endpoints.

<img src="figures/publication/phase2/residual_compensation_pipeline.png" alt="Two-panel scientific diagram of residual-model training and held-out endpoint evaluation" width="900">

*Residual-model training (a) and held-out inference and evaluation (b).* [SVG](figures/publication/phase2/residual_compensation_pipeline.svg) · [PDF](figures/publication/phase2/residual_compensation_pipeline.pdf).

## The study in six phases

### 1. Analytical forward kinematics

The robot is one segment with three tendons, nominal backbone length **110 mm**, and the existing PCC tendon-routing parameter **5 mm**. Tendon shortening is limited to **0–10 mm** per cable, with one or at most two cables active. The forward model converts tendon lengths into bending-plane angle `φ`, curvature `κ`, and bend angle `θ`, then samples the constant-curvature centreline and Cartesian tip. The straight configuration has an explicit numerical guard. [`pcc_model.py`](src/continuum_robot/kinematics/pcc_model.py) is the common baseline for subsequent phases; its predicted workspace must not be interpreted as measured space.

<img src="figures/publication/phase1/analytical_geometry_and_workspace.png" alt="Analytical PCC centreline examples and theoretical reachable tip workspace" width="800">

*Analytical PCC configurations and theoretical reachable tips under the command constraints.*

### 2. Synthetic reference and dataset

Before physical data were introduced, a perturbed PCC reference supplied controlled error sources: nonlinear curvature response, bending-plane asymmetry, saturation, systematic offset, and Gaussian endpoint noise. The canonical [20,000-row dataset](data/final/dataset_3.csv) stores tendon commands, PCC and synthetic-reference XYZ, and the residual `Δp = p_syn − p_PCC`. Its [provenance](data/final/dataset_3_provenance.json) fixes the random seed and perturbation parameters. The canonical NPZ is [`dataset_3.npz`](data/final/dataset_3.npz). The interactive synthetic display uses the saved provenance parameters with measurement noise disabled; it is a deterministic expectation, not a row replay or physical observation.

<img src="figures/publication/phase2/synthetic_reference_and_residuals.png" alt="Selected synthetic PCC and reference endpoints with residual-norm distribution" width="800">

*Eight large synthetic residual vectors and the distribution across 20,000 generated samples.* [SVG](figures/publication/phase2/synthetic_reference_and_residuals.svg) · [PDF](figures/publication/phase2/synthetic_reference_and_residuals.pdf).

### 3. Forward residual compensation

The Phase 3 feedforward PyTorch network predicts a **Cartesian residual**, not absolute XYZ. Its inputs are three tendon shortenings and activity indicators; its outputs are `ΔX, ΔY, ΔZ`. The corrected position is `p_PCC + f_NN(Δl)`. The canonical split is **14,000 train / 3,000 validation / 3,000 test**; scalers and regressors are fit on training data. The saved NN in [`artifacts/phase3_model/`](artifacts/phase3_model/) is loaded without retraining. The [evaluation](src/continuum_robot/phase3/evaluate_extended.py) compares PCC, Linear Regression, Polynomial Ridge, KNN, and NN on identical held-out synthetic positions.

Euclidean test RMSE is **2.227 mm** for PCC, **1.285 mm** for Linear Regression, **0.868 mm** for Polynomial Ridge, **0.955 mm** for KNN, and **0.869 mm** for NN. Ridge is marginally below NN on this particular test; there is no universal NN-win claim. See [full Phase 3 metrics](results/final/phase3_forward_compensation/phase3_metrics.csv), [boundary metrics](results/final/phase3_forward_compensation/phase3_boundary_metrics.csv), [loss curve](results/final/phase3_forward_compensation/loss_curve.png), and [position comparison](results/final/phase3_forward_compensation/reference_pcc_nn_3d.png).

<img src="figures/publication/phase3/forward_model_rmse.png" alt="Held-out synthetic endpoint RMSE by method for full and boundary subsets" width="760">

*Full and boundary-subset Euclidean endpoint RMSE for the five forward methods.* [SVG](figures/publication/phase3/forward_model_rmse.svg) · [PDF](figures/publication/phase3/forward_model_rmse.pdf).

<img src="figures/publication/phase3/forward_axis_error.png" alt="Synthetic forward-model RMSE by Cartesian axis for PCC and neural correction" width="680">

*Per-axis PCC and NN errors on the synthetic test split.* [SVG](figures/publication/phase3/forward_axis_error.svg) · [PDF](figures/publication/phase3/forward_axis_error.pdf).

### 4. Compensated inverse kinematics

Numerical inverse kinematics (IK) uses either `f_PCC` or `f_PCC + f_NN` as its forward map. The synthetic reference generates reachable targets and evaluates the positions reached by the resulting commands; it is **not called inside the IK solver**. Each error is `p_reached − p_target`, not the Phase 3 same-command forward-model difference. The [IK code](src/continuum_robot/phase4/inverse_kinematics.py) enforces the same command bounds.

Across **50** deterministic synthetic targets, including **15 boundary / large-bend cases**, PCC IK and PCC+NN IK yield **2.107 mm** and **0.057 mm** Euclidean RMSE. The separate **σ = 0.5 mm** noise test yields **2.297 mm** and **0.962 mm**. These are simulation results, not physical IK validation. See [deterministic metrics](results/final/phase4_ik_validation/phase4_ik_metrics.csv), [noisy metrics](results/final/phase4_ik_validation_noise05/phase4_ik_metrics.csv), and [target-versus-reached errors](results/final/phase4_ik_validation/ik_error_histogram.png). The sample index in saved plots is not a continuous robot trajectory.

<img src="figures/publication/phase4/ik_error_distributions.png" alt="Deterministic and noisy synthetic inverse-kinematics endpoint error distributions" width="760">

*Separate deterministic and noisy synthetic IK error distributions.* [SVG](figures/publication/phase4/ik_error_distributions.svg) · [PDF](figures/publication/phase4/ik_error_distributions.pdf).

<img src="figures/publication/phase4/target_vs_reached_xy.png" alt="Synthetic inverse-kinematics target and reached XY endpoints" width="760">

*Target and reached XY positions in deterministic synthetic IK.* [SVG](figures/publication/phase4/target_vs_reached_xy.svg) · [PDF](figures/publication/phase4/target_vs_reached_xy.pdf). Further [target-level](figures/publication/phase4/ik_error_by_target.png) and [boundary-group](figures/publication/phase4/ik_error_by_target_group.png) figures are available.

### 5. Synthetic sensitivity studies

Four follow-up experiments test the dependence on training-set size, synthetic observation noise, actuation range, and NN capacity. They use the synthetic reference and held-out samples; their [summary](results/final/summer_experiments/summary.json) records settings.

| Study | Saved observation | Source |
|---|---|---|
| Dataset size | From **500** to **20,000** fitting samples, RMSE changes from **0.892** to about **0.869 mm**; gain flattens beyond 5,000–10,000. | [Metrics](results/final/summer_experiments/dataset_size_metrics.csv) · [Figure](results/final/summer_experiments/dataset_size_rmse.png) |
| Test noise | The canonical NN is **evaluated only**, not retrained, over σ = 0–1.0 mm; RMSE rises from **0.069** to **1.701 mm**. | [Metrics](results/final/summer_experiments/noise_metrics.csv) · [Figure](results/final/summer_experiments/noise_rmse.png) |
| Range | With fitting in **0–8 mm**, NN RMSE is **0.008 mm** inside and **0.259 mm** in **(8, 10] mm**. | [Metrics](results/final/summer_experiments/generalization_metrics.csv) · [Figure](results/final/summer_experiments/generalization_boxplot.png) |
| Architecture | `[32,32]`, `[128,64]`, and `[256,128,64]` give **0.871**, **0.869**, and **0.871 mm** RMSE on the common test. | [Metrics](results/final/summer_experiments/architecture_metrics.csv) · [Figure](results/final/summer_experiments/architecture_boxplot.png) |

The noise experiment measures test-time sensitivity, not the advantage of retraining at each noise level. No uncertainty intervals are inferred from these single saved runs.

<img src="figures/publication/phase5/dataset_size.png" alt="Synthetic endpoint RMSE versus training-set size" width="650">

*Dataset size: improvement flattens as the synthetic fitting pool grows.* [SVG](figures/publication/phase5/dataset_size.svg) · [PDF](figures/publication/phase5/dataset_size.pdf).

<img src="figures/publication/phase5/noise.png" alt="Synthetic endpoint RMSE versus Gaussian test noise" width="650">

*Noise sensitivity of the saved model, evaluated without retraining.* [SVG](figures/publication/phase5/noise.svg) · [PDF](figures/publication/phase5/noise.pdf).

<img src="figures/publication/phase5/generalization.png" alt="Synthetic endpoint RMSE inside and outside the trained tendon-shortening range" width="650">

*Actuation-range generalization from 0–8 mm training commands to (8, 10] mm tests.* [SVG](figures/publication/phase5/generalization.svg) · [PDF](figures/publication/phase5/generalization.pdf).

<img src="figures/publication/phase5/architecture.png" alt="Synthetic endpoint RMSE for three neural-network architectures" width="650">

*Network-capacity comparison on a common synthetic test set.* [SVG](figures/publication/phase5/architecture.svg) · [PDF](figures/publication/phase5/architecture.pdf).

### 6. Physical endpoint validation

The immutable source contains **30,250** configurations. Recorded actuator values `l1,l2,l3` in 0–100 are converted to shortening by `Δlᵢ = lᵢ / 10 mm`; the output is measured endpoint XYZ. Most configurations lie on two-tendon planes. Each Phase 6 review-v2 experiment fits empirical PCC-to-measurement registration and model scalers on **training data only**, selects settings on validation, and evaluates on untouched test rows. The comparison includes registered PCC, Linear Regression, degree-2 and degree-3 Polynomial Ridge, KNN, and FFNN residual models. Registration is an empirical alignment, not an independently measured sensor transform. The [physical protocol](docs/physical_validation.md), [reviewed runner](src/continuum_robot/phase5/review_v2.py), [saved model artifacts](artifacts/phase6_review_v2/), and [provenance](docs/reproducibility.md) give the full method.

Seven protocols separate interpolation from reduced coverage and held-out-region extrapolation. Values below are Euclidean **test RMSE [mm]** from [saved review-v2 metrics](results/final/phase6_review_v2/all_metrics.csv):

| Protocol | Registered PCC | KNN | FFNN |
|---|---:|---:|---:|
| Random interpolation (N = 4,538) | 4.970 | **0.320** | 0.389 |
| Sparse grid, 0.2 mm | 4.950 | **0.407** | 0.537 |
| Sparse grid, 0.5 mm | 4.960 | **0.577** | 0.671 |
| Sparse grid, 1.0 mm | 4.972 | **0.863** | 0.964 |
| Excluded region, plane 1 | 3.016 | 0.684 | **0.228** |
| Excluded region, plane 2 | 4.234 | 0.656 | **0.251** |
| Excluded region, plane 3 | 3.221 | 0.622 | **0.323** |

KNN has the lowest RMSE on random and sparse-grid tests; FFNN leads the three region tests. The [paired v1–v2 comparison](results/final/phase6_review_v2/paired_legacy_comparison.csv) uses common test IDs and does **not** show universal improvement in v2. The [research answers](results/final/phase6_review_v2/research_answers.md) and [random-test error distribution](results/final/phase6_review_v2/random/error_distribution.png) provide context. These data validate static endpoint prediction, not physical IK or measured shape reconstruction.

<img src="figures/publication/phase6/measured_workspace_and_random_accuracy.png" alt="Physical measured endpoint workspace and random-test RMSE across six methods" width="760">

*Measured XY endpoints and the six-method random-test RMSE comparison.*

<img src="figures/publication/phase6/random_error_cdf.png" alt="Empirical physical endpoint-error cumulative distributions for PCC, KNN and FFNN" width="680">

*Physical random-test endpoint-error distributions.* [SVG](figures/publication/phase6/random_error_cdf.svg) · [PDF](figures/publication/phase6/random_error_cdf.pdf).

<img src="figures/publication/phase6/sparse_and_region_generalization.png" alt="Physical model RMSE for sparse actuator grids and three excluded regions" width="760">

*Sparse-grid interpolation and held-out-region generalization use different test protocols.* [SVG](figures/publication/phase6/sparse_and_region_generalization.svg) · [PDF](figures/publication/phase6/sparse_and_region_generalization.pdf).

<img src="figures/publication/phase6/plane12_error_map.png" alt="Physical plane-12 endpoint error maps for registered PCC and FFNN on a common colour scale" width="760">

*Plane-12 physical endpoint errors on a common colour scale.* Additional [FFNN training history](figures/publication/phase6/random_ffnn_training_history.png) and [per-axis and paired-version comparison](figures/publication/phase6/axis_and_paired_version_comparison.png) are available.

## Install and launch the application

The **Continuum Lab browser workstation** is a local React/Three.js front end backed by a read-only FastAPI adapter over the repository's validated artifacts. Its four workspaces are Robot, Compensation, Measurements, and Analysis. The physical mode displays a registered analytical backbone, a selectable **saved-test** point cloud, and exact measured test endpoints. A free command between saved test rows has a prediction but **no observed endpoint or error**. Chart export, viewport PNG export, and user-approved application screen capture do not change datasets, weights, or metrics. [Application and capture guide](docs/application.md) explains the controls and evidence boundaries.

From the repository root, create a Python environment, install the saved-artifact API and install the locked frontend dependencies:

```powershell
py -3.11 -m venv .venv-clean
.\.venv-clean\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-clean\Scripts\python.exe -m pip install -e . --no-deps
Push-Location frontend
npm ci
Pop-Location
```

```powershell
# Terminal 1, repository root
.\.venv-clean\Scripts\python.exe -m uvicorn continuum_robot.api.main:app --host 127.0.0.1 --port 8000
```

```powershell
# Terminal 2, frontend directory
npm run dev
```

Open `http://127.0.0.1:5173`. The server binds to localhost and Vite routes `/api` to port 8000. The earlier PySide6 / pyqtgraph interface remains available with `.\.venv-clean\Scripts\python.exe -m continuum_robot.gui.pcc_gui`.

## Reproducibility

The saved figures above come from [publication figure code](scripts/regenerate_publication_figures.py) using existing results and analytical PCC geometry. Rebuild only the methodology diagram after changes to its layout:

```powershell
.\.venv-clean\Scripts\python.exe scripts/regenerate_publication_figures.py --only 2/residual_compensation_pipeline
```

The generator writes PNG, SVG and PDF without training or changing numerical metrics. Phase 3 sample-level distributions and numeric training history are not saved in the current artifact set; the original [error histogram](results/final/phase3_forward_compensation/error_hist_pcc_vs_nn.png), [boxplot](results/final/phase3_forward_compensation/model_error_boxplot.png), and [loss curve](results/final/phase3_forward_compensation/loss_curve.png) remain for traceability. See [application and figure workflow](docs/application.md), [physical validation](docs/physical_validation.md), and [full reproduction commands](docs/reproducibility.md). Verify documentation links with `.\.venv-clean\Scripts\python.exe scripts/check_docs_links.py`.

## Repository structure

| Location | Role |
|---|---|
| [`src/continuum_robot/`](src/continuum_robot/) | PCC, synthetic reference, residual learning, IK, physical review, read-only adapters and API. |
| [`frontend/`](frontend/) | Local browser workstation. |
| [`data/final/`](data/final/) | Canonical synthetic dataset and provenance. |
| [`data/real/`](data/real/) | Preserved physical source and preprocessing record. |
| [`artifacts/`](artifacts/) | Saved NN, scalers, regression models, Phase 6 split artifacts. |
| [`results/final/`](results/final/) | Numerical results, per-row physical predictions and original figures. |
| [`figures/`](figures/) | Publication figures, historical methodology figure and real application screenshots. |

The local API can be checked with `.\.venv-clean\Scripts\python.exe -m pytest tests/test_api.py`. [Archived technical notes](docs/legacy_readme.md) and original plots remain for traceability.

## Scientific limitations

The physical file has unique static endpoint observations, not repeated trials or dynamic trajectories. Its XYZ units and frame are provisional; registration can absorb some PCC geometry error. Three-active-tendon commands are outside the studied assumptions. Differences between models on one dataset do not alone establish statistical significance. Synthetic and physical RMSE values refer to different reference sources and must not be treated as one benchmark.
