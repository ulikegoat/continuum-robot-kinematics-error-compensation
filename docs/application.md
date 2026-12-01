# Continuum Lab application and figure workflow

Continuum Lab is a **local, read-only viewer** over saved research artifacts. The browser has no endpoint for dataset generation, model fitting, retraining, or benchmark execution. Python source and saved numerical results remain the scientific authority. The old PySide6 application is retained as a fallback.

## Architecture

- `frontend/`: React, TypeScript, Vite, Three.js / React Three Fiber, Drei, ECharts, Zustand, Lucide. The browser sends constrained commands and receives coordinates, metrics, and sampled saved test rows; it does not calculate PCC or residual models.
- `src/continuum_robot/api/`: FastAPI endpoints backed by the existing `gui.model_adapter` and saved Phase 6 review-v2 artifacts. Synthetic and physical adapters are cached. Physical model hashes, registration, and split-specific scalers are checked by the adapter before use.
- `src/continuum_robot/gui/model_adapter.py`: scientific presentation adapter shared with the desktop UI. The browser API explicitly opts into **canonical dataset provenance parameters** for its deterministic synthetic reference; the legacy viewer's default invocation is unchanged. This avoids mixing current module defaults with the saved Phase 3 model in the new interface. No PCC or synthetic-reference equations were changed.

The API binds to `127.0.0.1:8000` and the development browser app to `127.0.0.1:5173`. Run from separate PowerShell terminals after the install commands in the main README:

```powershell
.\.venv\Scripts\python.exe -m uvicorn continuum_robot.api.main:app --host 127.0.0.1 --port 8000
```

```powershell
cd frontend
npm run dev
```

The Vite proxy forwards `/api` requests to localhost port 8000; no remote service or account is required. `GET /api/health` and `GET /api/config` expose availability and physical constraints. `POST /api/evaluate` accepts a mode, model, three finite shortening values in 0–10 mm, and an optional saved observation index. More than two nonzero tendon values are rejected server-side. The observation index must match the command. The experiment metrics, workspace sample, error distribution and exact test-row endpoints are read from saved Phase 6 outputs. Requests are debounced and stale evaluation responses are aborted in the browser.

## Interpretation of the scene

| Browser view | Meaning |
|---|---|
| Synthetic | Analytical PCC curve and perturbed synthetic-reference curve. The synthetic tip includes its configured systematic offset, with Gaussian measurement noise disabled for deterministic exploration. A saved Phase 3 NN gives a residual-corrected **tip**, not a predicted backbone. |
| Physical | Train-registered analytical PCC curve in the **assumed** measurement frame. Only measured test **endpoints** are shown. There are no measured backbone curves. |
| Selected correction | The chosen model's endpoint is PCC tip plus predicted Cartesian residual. Endpoint markers and connecting vectors use returned XYZ. Displayed tube radius and base are illustrative. |
| Cloud | Saved test endpoints from the current Phase 6 protocol only. Light is a deterministic subsample; Full requests all saved test rows. Error colour saturates at the saved P95, and the maximum is disclosed. |

The browser's `Compensation` detail is a local coordinate plot with its current span labelled in millimetres. It is not a physically magnified robot. The XY/XZ/YZ projections use returned positions. Pointwise percentage change is shown only when a reference endpoint exists and baseline error is nonzero. A free command between saved physical test rows has a prediction but **no measured endpoint, pointwise error or improvement**. Clicking a cloud point carries its exact test index so repeated tendon commands are not confused with another observation.

The `Analysis` workspace reads saved aggregate metrics and per-row test errors. Its CDF and histogram use the actual saved error columns; sparse-grid and held-out-region charts remain separate protocols. Its v1/v2 view uses the saved paired comparison. ECharts PNG export is a presentation action. The top-toolbar camera button asks the user to choose a browser tab or window via the Screen Capture API, saves a local PNG, then stops the stream; the viewport camera button exports only the 3D canvas. Inspect either capture for nonblank WebGL pixels. These actions do not recompute or overwrite any CSV. Scientific quantities are in millimetres; the physical frame and units remain provisional as documented in [physical validation](physical_validation.md).

## Manual visual verification

The workstation has **not** been launched as part of this implementation. After installing dependencies and starting both local processes:

1. Check the synthetic default `[5, 5, 0]`: a nonblank 3D PCC curve, synthetic curve, separate corrected tip, and no overlapping toolbar, legend or telemetry.
2. Try straight `[0, 0, 0]`, a single tendon, and a large two-tendon bend. A third nonzero tendon must be blocked by the controls and rejected by the API.
3. Switch to physical `random`. Choose saved row 1 and compare its measured and model endpoints with `results/final/phase6_review_v2/random/predictions.csv`. Enter a free unsaved command and confirm that measured pointwise errors become unavailable.
4. Check Off, Light, and Full cloud; click a point, zoom, pan, fit workspace, and change error colour. Confirm the legend and P95 clipping label.
5. Test Robot, Compensation, Measurements, Analysis; all six analysis tabs; PNG export; perspective/orthographic switch; and desktop and narrow browser widths. Inspect the exported PNG for a nonblank WebGL canvas. Browser page screenshots can omit WebGL pixels, so do not claim an HTML screenshot is valid without checking it.
6. On mobile, verify that the inspector, navigation, scene controls and text remain usable without overlap. If performance is poor, use Light cloud.

Saved screenshot names and evidence rules are in [`figures/gui/README.md`](../figures/gui/README.md). Only real captures of the running application may be added to README.

## Publication figure regeneration

The separate generator has a shared light publication style in `scripts/publication_style.py`. It reads only existing CSVs and analytical PCC geometry and writes images under `figures/publication/phase1/` through `phase6/`. Existing plots in `results/final/` remain unchanged. The method diagram is generated from the actual residual pipeline; the synthetic panel uses actual rows from the canonical dataset. Dense measured clouds are rasterized for practical file size; other suitable 2D figures also export SVG and PDF. No uncertainty bars are invented from single runs.

```powershell
.\.venv\Scripts\python.exe scripts/regenerate_publication_figures.py --phase all
.\.venv\Scripts\python.exe scripts/regenerate_publication_figures.py --phase 6
```

The command is **figure-only**: it does not call training or full evaluation. Phase 3 sample-level corrected errors and numeric epoch history are not present in the saved artifacts, so it leaves the original error-distribution and loss-curve plots in place rather than reverse-engineering values. Phase 4's sample-index figure is explicitly labelled as a sampled-target order, not a physical trajectory. Inspect generated PNG/SVG/PDF manually before thesis insertion. The script has not been run here; publication files are not yet claimed to exist.

## Manual checks

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_api.py
cd frontend
npm run typecheck
npm run build
```

These are verification commands, not prerequisites for reading saved results. The API tests compare a selected physical test row and saved aggregate metrics with returned values. They have not been executed in this task.
