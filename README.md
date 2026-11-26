# PINN PDE Solver — an evaluation-gated Azure ML pipeline

[![CI](https://github.com/sahmed0/PINN-PDE-Solver/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sahmed0/PINN-PDE-Solver/actions/workflows/ci.yml)
[![Model checks](https://github.com/sahmed0/PINN-PDE-Solver/actions/workflows/model-checks.yml/badge.svg?branch=main)](https://github.com/sahmed0/PINN-PDE-Solver/actions/workflows/model-checks.yml)

> A physics-informed neural network that solves the 1D heat equation to **2.48 × 10⁻⁴**
> mean relative L2 — measured on four interior diffusivities on a 100 x 100 grid against the
> closed-form solution — wrapped in an Azure ML pipeline whose decision point is an **evaluation
> gate**, so the model registry only ever contains models that earned their place.
>
> **[Live demo](https://pinn-pde-solver.vercel.app/)** · runs entirely in your browser, no server.

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![JAX](https://img.shields.io/badge/JAX-grad%2Bjit-EE4C2C)
![Equinox](https://img.shields.io/badge/Equinox-PyTree%20NN-5A29E4)
![Optax](https://img.shields.io/badge/Optax-optimisers-00897B)
![Azure ML](https://img.shields.io/badge/Azure%20ML-pipeline-0078D4?logo=microsoftazure&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-tracking-0194E2?logo=mlflow&logoColor=white)
![React + TS](https://img.shields.io/badge/React%2BTypeScript-frontend-3178C6?logo=react)

<p align="center">
  <img src="docs/screenshots/baseline-solution-heatmaps.png" alt="Predicted vs exact heat-equation field and the absolute error between them" width="1024">
</p>

*The trained PINN (left) reproduces the closed-form heat-equation solution (centre); the absolute error
(right) peaks at ~4 × 10⁻⁴. The network learned the physics, not a lookup table.*

### Run it

```powershell
cd python
uv sync --group mlops
uv run --group mlops pytest -m "not slow"                       # 59 tests
uv run --group mlops python mlops/train_entry.py --epochs 20000 # train + log to ./mlruns
uv run --group mlops python mlops/gate.py --model-dir outputs/<run-dir>
```

```bash
cd frontend && pnpm install && pnpm dev
```

Full Azure runbook: [mlops/README.md](mlops/README.md).

---

## TL;DR

- **A real solver.** A parametric PINN in JAX/Equinox solves the 1D heat equation across a continuous
  range of diffusivities `α ∈ [0.01, 0.1]` — one network, infinitely many PDE instances — validated
  against the analytical solution to **2.48 × 10⁻⁴** mean relative L2 on the gate's four
  interior α. Across a dense 19-point sweep of the whole range the mean is **2.97 × 10⁻⁴**,
  worst **1.26 × 10⁻³** at α = 0.01, where the network is
  extrapolating toward the edge of its training band.
- **A real pipeline.** Training runs as an Azure ML command job; MLflow captures params/metrics/artifacts;
  an **evaluation gate** decides promotion; passing models land in a versioned **Model Registry**; one is
  served as a live **REST endpoint**.
- **Gates, not just training loops.** A deliberately under-trained config is run through the same gate and
  correctly **rejected** – nothing is registered. The registry's value *is* what it refuses to admit.
- **Local-first.** The identical train → gate → register scripts run against a local MLflow store with
  **zero Azure dependency**, so the whole thing is validated before any cloud round-trip.
- **Cost-disciplined.** CPU, scale-to-zero compute; the online endpoint was deployed, proven with a live
  call, then **torn down** – no resources left billing.

---

## 1. The science – a parametric PINN for the heat equation

The 1D heat equation with homogeneous Dirichlet boundaries and a sinusoidal initial profile:

```
∂u/∂t = α ∂²u/∂x²,    x ∈ [-1, 1],  t ∈ [0, 1]
u(x, 0) = sin(π x),   u(±1, t) = 0
```

A *physics-informed* network is trained not on labelled data but on the **PDE residual itself** – it
minimises how badly its own derivatives (taken with `jax.grad`) violate the equation at randomly sampled
collocation points. The model is **parametric in `α`**: inputs are `[x, t, α]`, output is `u`, so a single
network represents the entire family of solutions over the diffusivity range.

Two engineering decisions did the heavy lifting (see [python/pinn/model.py](python/pinn/model.py)):

- **Hard-constraint ansatz.** Instead of penalising boundary/initial-condition violations softly in the
  loss (where the optimiser trades them off against the residual), the output is structured as
  `u = sin(π x) + (1 − x²) · t · N(x, t, α)`. At `t = 0` this collapses to `sin(π x)`; at `x = ±1` the
  `(1 − x²)` factor kills it. The IC and BCs are therefore **exact by construction**, and the network `N`
  only has to learn the interior dynamics.
- **Input normalisation.** `α` spans `[0.01, 0.1]`, two orders of magnitude narrower than `x` and `t`,
  so every input is normalised to ~`[-1, 1]` before the network sees it. Measured by ablation (identical
  seed, initialisation and collocation points, 2 000 epochs,
  [python/scripts/ablate_normalisation.py](python/scripts/ablate_normalisation.py)): 6.83 × 10⁻³ vs
  1.45 × 10⁻² mean relative L2, so the raw-input model has about **2.1×** the error, and is 1.3–3.7× worse
  at every `α` tested. The ablation also **ruled out** the explanation this README used to give: the
  raw-input model does not collapse toward an `α`-averaged solution. It reproduces 96.4% of the true
  `α`-sensitivity of the field, against 94.7% for the normalised model. Normalisation buys accuracy
  and faster early training (the raw arm's loss stalls near 2 × 10⁻² for its first ~500 epochs), not the
  ability to resolve `α`. This is a single seed at a reduced budget.

<p align="center">
  <img src="python/figures/normalisation_ablation.png" alt="Relative L2 error against alpha and alpha-sensitivity spread, with and without input normalisation" width="800">
</p>

*Left: relative L2 vs `α` for both arms. Right: how much of the true `α`-sensitivity of the field each
arm reproduces. Same seed, same initialisation, same collocation points, 2 000 epochs each. The only
difference is the input normalisation.*

**Convergence:**

<p align="center">
  <img src="docs/screenshots/baseline-loss_curve.png" alt="Training loss and mean relative L2 vs epoch, both decaying over 20k epochs" width="800">
</p>

*Total PDE loss (blue) and mean relative L2 (red) over 20 000 epochs. The spikes are the cosine
learning-rate restarts. The red curve is `train()`'s validation metric, averaged over
α ∈ {0.01, 0.05, 0.1} — it includes **both** edges of the trained band, so it sits above the gate's
interior-α figure by design: **6.95 × 10⁻⁴** here versus
**2.48 × 10⁻⁴** on the gate's four interior α.*

**Breadth (in the core, outside the Azure ML pipeline):** the same architecture also solves **Burgers' equation**
(nonlinear, validated against a method-of-lines numerical reference since it has no closed form) and an
**inverse problem** – recovering an unknown diffusivity `α` from sparse, noisy observations, a
parameter-estimation task a classical forward solver cannot do directly. Over 8 noise realisations the
recovered `α` has a spread of 4.25 × 10⁻⁴ against a Cramér–Rao floor of 2.44 × 10⁻⁴. With 8 noise
realisations the standard error on an estimated standard deviation is about 27%, so the ratio is
1.74 ± 0.47 — the estimator sits close to the information floor, but "close" is all this many seeds can
support.

### How accuracy scales

*How do you know the collocation budget is enough?* A convergence study
([python/pinn/convergence_study.py](python/pinn/convergence_study.py)) trains the network from a
fixed seed across a range of collocation-point counts – each through the same `train()` loop as
the headline model (cosine-annealed Adam) – and measures the mean relative L2 against the analytical
solution.

<p align="center">
  <img src="python/figures/convergence.png" alt="Log-log plot of mean relative L2 error vs number of collocation points" width="640">
</p>

*Reduced-budget study (2000 epochs per point; the headline model runs 20 000).* Error falls from
**1.368e-02** at 100 points to **9.285e-03** at 1000 points – roughly halving over that range – then
**plateaus**: 2000 and 4000 points only reach **9.150e-03** and **8.982e-03**, each under a 2% further
drop versus 8–16% per doubling below 1000. Past that point the bottleneck is optimisation/network
capacity, not collocation density. The **slope**, not the absolute level, is the finding: at the full
20 000-epoch budget the whole curve sits lower.

For **Burgers'**, the "exact" field is itself a numerical (method-of-lines) reference, so it carries
its own discretisation error. A grid-refinement check (nx = 512 vs nx = 2048, via
[python/scripts/burgers_refinement.py](python/scripts/burgers_refinement.py)) puts that at rel-L2
**4.32 × 10⁻³** — about 4.1% of the PINN's
**0.105**. The remaining error is the model's: a smooth tanh network smears the steep
front at x = 0. Away from it (excluding |x| < 0.1) the PINN's relative L2 is
**2.91 × 10⁻³**, and its L∞ of **1.08** — on a field with
|u| ≤ 1 — means it misses the jump essentially completely at the worst point. This is the textbook
PINN failure mode on advection-dominated problems.

**What was not tried here:** L-BFGS polish after Adam, residual-adaptive collocation resampling near
the front, causal or time-marching training, and a larger collocation budget (this run uses 2 000
points and Adam only). Raissi et al. report ~1e-3 on this benchmark with a soft-constraint
formulation and L-BFGS. The Burgers model is included as breadth — a second, nonlinear PDE through
the same architecture — not as a competitive result.

---

## 2. Interactive frontend

A React + TypeScript app runs the trained model **entirely in the browser**. The Python training step
exports the network as plain JSON weights ([frontend/public/pinn_model.json](frontend/public/pinn_model.json))
and a TypeScript forward pass ([frontend/src/lib/inference.ts](frontend/src/lib/inference.ts))
re-implements it – no ONNX, no WASM runtime, no server.

> **Intended Tradeoff:** for a 3-layer tanh MLP, a ~30-line TS forward pass is smaller, dependency-free, and
> easier to debug than shipping an ONNX runtime to the client. This would be suboptimal for a larger model –
> it's a deliberate choice for *this* model's size.

---

## 3. The Azure MLOps pipeline

```
        ┌──────────────┐     ┌──────────┐     ┌─────────────────────┐     ┌──────────────┐     ┌──────────────┐
        │  Train job   │────▶│  MLflow  │────▶│   EVALUATION GATE   │────▶│    Model     │────▶│   Online     │
        │ (Azure ML    │     │ params,  │     │  held-out test set  │     │   Registry   │     │   endpoint   │
        │  CPU cluster)│     │ metrics, │     │  in-dist L2 < 1e-2  │     │ (passing     │     │ (REST, then  │
        │              │     │ artifacts│     │  AND  OOD  < 5e-2   │     │  models only)│     │  torn down)  │
        └──────────────┘     └──────────┘     └──────────┬──────────┘     └──────────────┘     └──────────────┘
                                                         │ FAIL
                                                         ▼
                                              register NOTHING, exit ≠ 0
```

**The evaluation gate is the crux of the MLOps pipeline.** A training loop that converges is necessary but not the only requirement to being promoted to the Model Registry.
**Promotion is a decision** made against a held-out test set, and **a model that doesn't clear the bar does not enter the Model Registry.**

### 3a. Training on Azure ML

The training entrypoint runs unchanged as an Azure ML command job on an existing **CPU,
scale-to-zero** cluster (`PINN-training-cluster`, `Standard_DS3_v2`). No GPU – this MLP trains in minutes.
MLflow auto-captures the run because Azure injects the tracking URI; the same script falls back to a local
`./mlruns` store off-cloud (see [§4](#4-local-first--the-same-scripts-run-anywhere)).

<p align="center">
  <img src="docs/screenshots/azure-train-baseline-job-overview.png" alt="Azure ML training job overview page" width="800">
</p>

*A completed training job under the `pinn-heat-equation` experiment.*

<p align="center">
  <img src="docs/screenshots/azure-baseline-training-loss-graph.png" alt="Per-epoch loss curve rendered in the Azure ML portal" width="800">
</p>

*The same loss history, captured automatically by MLflow and rendered in the portal.*

### 3b. The evaluation gate (the decision point)

The gate ([python/mlops/gate.py](python/mlops/gate.py)) reloads a trained model and scores it on a held-out
test set defined as two honest slices ([python/mlops/test_set.py](python/mlops/test_set.py)):

- **In-distribution interpolation** – diffusivities *inside* `[0.01, 0.1]` chosen not to coincide with the
  training-time validation values. Because training samples `α` *continuously and uniformly* over the range,
  these are genuine interpolation (not "unmemorised anchors"). This is the **primary promotion metric**.
- **Out-of-distribution extrapolation** – diffusivities *just outside* the trained band. This is the only
  truly held-out regime, where the analytical solution still provides ground truth. The threshold is looser
  because extrapolation is intrinsically harder.

> **What "held-out" means for a label-free method.** This PINN never trains on labelled solution
> values — its loss is the PDE residual at collocation points. So "held-out" does not mean unseen
> labels; it means a different evaluation set: a regular 100 x 100 grid that shares no points with the
> uniform-random collocation set, at α values the training-time validation never used. The
> interpolation slice is genuinely in-distribution (training samples α continuously over the band);
> only the OOD slice is a regime training never covered. The two thresholds are separate because the
> two claims are different.

A model is promoted **only if both** clear their thresholds: in-distribution mean rel-L2 `< 1e-2` **and**
OOD mean rel-L2 `< 5e-2`. The gate exits non-zero on failure so the terminal can branch on it.
The thresholds were set from the measured baseline and weak results rather than from a downstream
requirement — in a real team they would come from an SLA or a downstream tolerance and be versioned
alongside the model.

<table>
<tr><th>✅ Baseline – PASS</th><th>❌ Weak config – FAIL</th></tr>
<tr><td>

<p align="center"><img src="docs/screenshots/azure-baseline-gate-job-pass.png" alt="Azure gate job passing" width="800"></p>

</td><td>

<p align="center"><img src="docs/screenshots/azure-weak-gate-job-fail.png" alt="Azure gate job failing" width="800"></p>

</td></tr>
<tr><td>

`20 000` epochs → in-dist **2.48e-04**, OOD **6.09e-03**.
Both clear the bar with >8× margin → **registered**.

</td><td>

`--epochs 300 --num-collocation 150` → in-dist **5.62e-02**,
OOD **1.68e-01**. The log reads
*"GATE FAILED – not registering"* → **nothing promoted**.

</td></tr>
</table>

The model shipped to the browser ([frontend/public/pinn_model.json](frontend/public/pinn_model.json))
carries a `provenance` block with its own locally measured gate result:
in-dist **2.48e-04**, OOD **6.09e-03**, against the same thresholds. It **is** registered v2 — the
same checkpoint, re-measured locally against the same gate, with metrics that match the registry's
figures above.

### 3c. The Model Registry

Only gate-passing models are registered, each tagged with its metrics and the run that produced it – so the
registry doubles as an audit trail.

<p align="center">
  <img src="docs/screenshots/azure-baseline-model-versions-tab.png" alt="Model versions tab in the Azure ML registry" width="800">
</p>

*`pinn-heat` versions 1 and 2 – both `baseline`. The failing weak run created **no** version; the gap is the
gate doing its job.*

<p align="center">
  <img src="docs/screenshots/azure-baseline-model-v2-properties.png" alt="Registered model properties showing per-alpha metrics and source run id" width="800">
</p>

*Every promotion carries its evidence: `mean_rel_l2`, `mean_rel_l2_ood`, per-`α` errors, the thresholds it
cleared, `passed: True`, and `source_run_id` linking back to the producing run.*

### 3d. The live endpoint (deploy → test → tear down)

The registered model is served as a managed online REST endpoint, using a **dedicated inference environment**
(the training image has no HTTP scoring server – reusing it would fail to deploy after a slow provision). The
scoring script ([python/mlops/score.py](python/mlops/score.py)) accepts both a point list
`{"inputs": [[x,t,α], ...]}` and a grid request `{"grid": {"alpha", "nx", "nt"}}`. It enforces a
serving input policy: `α` is rejected outside the band `[0.005, 0.15]`, a grid is capped at
`nx*nt ≤ 250_000` points and a point list at 50 000 rows, any `α` outside the trained `[0.01, 0.1]`
range is flagged `"ood": true` in the response, and a `{"health": ...}` request returns a status echo.
Validation failures return 4xx (400 for a malformed or out-of-policy request, 413 for one that is too
large), not a 200 with an error body.

<p align="center">
  <img src="docs/screenshots/azure-live-endpoint-overview.png" alt="Deployed endpoint details page" width="800">
</p>

*`pinn-heat-endpoint` – Succeeded, key auth, 100% traffic to a single `Standard_DS2_v2` instance, REST API endpoint URL online*

<p align="center">
  <img src="docs/screenshots/azure-live-endpoint-response-grid.png" alt="Live REST response returning a solution field" width="400">
</p>

*A live grid request returns the full predicted field as JSON.*

<p align="center">
  <img src="docs/screenshots/azure-live-endpoint-deleted-confirmation.png" alt="Confirmation the endpoint was deleted" width="800">
</p>

***Then torn down.*** Cost discipline is part of the deliverable – the happy path leaves nothing billing.

The scoring path is exercised offline before any cloud provision by a Docker smoke test
([python/scripts/docker_smoke.ps1](python/scripts/docker_smoke.ps1)) that builds the inference
conda env, rebuilds the model from the committed JSON, and times 50 point requests. Measured
scoring latency inside that local container (`Standard_DS2_v2`-class base image on a laptop,
**not** a cloud round-trip): p50 ≈ 6.11 ms, p95 ≈ 6.97 ms.

---

## 4. Local-first – the same scripts run anywhere

The single highest-risk seam in any MLOps project is "works on my machine vs works in the cloud." Here it's
collapsed to one rule in `setup_mlflow` ([python/mlops/logging_utils.py](python/mlops/logging_utils.py)): if
`MLFLOW_TRACKING_URI` is already set (Azure injects it inside a job), honour it; otherwise fall back to a
local `./mlruns` directory. The **exact same** `train_entry.py` / `gate.py` run in both worlds.

So the whole pipeline – train, gate, even register – is validated locally before any `az ml job create`:

<table>
<tr><th>✅ Local gate – PASS</th><th>❌ Local gate – FAIL</th></tr>
<tr><td>

<p align="center"><img src="docs/screenshots/powershell-local-baseline-gate-pass.png" alt="Local baseline gate passing in PowerShell" width="800"></p>

</td><td>

<p align="center"><img src="docs/screenshots/powershell-local-weak-gate-fail.png" alt="Local weak gate failing in PowerShell" width="800"></p>

</td></tr>
</table>

```powershell
# Train a baseline locally (CPU, a few minutes), then gate it.
cd python
uv run --group mlops python mlops/train_entry.py --epochs 20000 --config-name baseline
uv run --group mlops python mlops/gate.py --model-dir outputs/<run-dir>
if ($LASTEXITCODE -ne 0) { Write-Error "Gate failed – model not promotable" }

# Reproduce the rejection: a deliberately weak config that should FAIL the gate.
uv run --group mlops python mlops/train_entry.py --epochs 300 --num-collocation 150 --config-name weak
uv run --group mlops python mlops/gate.py --model-dir outputs/<weak-run-dir>   # exits non-zero
```

---

## 5. Repository layout

```
PDE-solver/
├─ .github/           # CI (pytest + ruff + frontend build) and weekly gate/accuracy workflows
├─ python/
│  ├─ pinn/           # PINN core (installable package): model, physics (residual/loss), training, analytical solution
│  ├─ mlops/          # MLOps logic: train_entry, gate, test_set, serialization, score, logging_utils
│  ├─ scripts/        # parity-vector generation, Burgers refinement, Docker smoke test
│  ├─ figures/        # generated study plots (e.g. convergence.png)
│  └─ pytests/        # 60 tests – core + MLOps, all offline (Azure SDK mocked); 59 fast + 1 slow accuracy regression
├─ mlops/             # Azure ML assets: environment + job + endpoint + deployment YAML, runbook
├─ frontend/          # React + TypeScript web inference
└─ docs/              # screenshots and endpoint consumption examples
```

---

## 6. Engineering decisions & tradeoffs

The interesting parts of a project like this are the places where the obvious choice was wrong:

- **Hard-constraint ansatz over soft-loss BCs.** Baking the IC/BCs into the output structure made them exact
  *and* freed the optimiser to focus entirely on the interior residual – a large accuracy win over the
  weighted-penalty formulation, at the cost of an ansatz that's specific to this geometry.
- **The local↔cloud MLflow seam.** Built env-variable precedence *first*, so the cloud job needed
  zero Azure-specific code. This keeps everything in one codebase.
- **A dedicated inference environment.** Managed online deployments need an HTTP scoring server the training
  image doesn't carry. Discovering that *before* a 20–40 minute cloud provision (by smoke-testing the env in
  local Docker) is the entire point of the local-first discipline.
- **Equinox-native serialisation + source packaging.** Models persist as `.eqx` (+ an `architecture.json`
  skeleton). Because `eqx.tree_deserialise_leaves` rebuilds from the *live* class, the model source must be
  importable at scoring time – so the deployment uploads `python/` and `score.py` does the same `sys.path`
  bootstrap the rest of the package uses.
- **One metric definition, everywhere.** The gate's relative L2 is the *same* `relative_l2_error` the training
  loop reports – so "passes the gate" means exactly the same thing as "looked good in training." JAX returns
  arrays, not floats, so every metric is `float()`-cast before it touches JSON or the registry SDK.
- **Float32 vs gate margin.** JAX is float32 by default, so `mean_rel_l2` can wobble in its last digits across
  Windows-x86 (dev) and Linux (Azure). Negligible against a 1e-2 gate *because the baseline clears it with >8×
  margin* – thresholds were deliberately set well clear of the measured baseline, not within drift distance.

---

## 7. Running it yourself

**Local (no Azure needed):** the commands are in [Run it](#run-it) at the top. The slow accuracy
regression test runs weekly rather than in the fast suite. To inspect runs, metrics and artifacts
after training:

```powershell
cd python
mlflow ui
```

**Azure ML:** the full deploy/teardown runbook (env registration, job submission, registry promotion,
endpoint serving) lives in [mlops/README.md](mlops/README.md).

---

## 8. Status & honesty notes

- The Azure pipeline is **terminal-driven by design** – job submission is via the Azure ML CLI/SDK, not
  GitHub Actions. What GitHub Actions *does* cover: a push/PR **CI** workflow runs the offline test suite
  (Azure mocked) plus ruff lint plus the frontend lint/build, and a scheduled **weekly** workflow retrains
  the deliberately-weak config and fails the build if the gate ever accepts it – so the rejection path stays
  provably alive, not just asserted once.
- The online endpoint shown above was **deleted after the screenshots** – it is not running and not billing.
- The "weak config" is a real, documented run, not a mock: it trains, it's evaluated by the identical gate,
  and it's rejected. The failing path is a first-class part of the demonstration, not an afterthought.
- **The Python → JSON → browser/endpoint numerical seam is pinned by golden-vector parity tests.** A float64
  reference forward pass over the exported model JSON is checked against both the in-browser TypeScript forward
  pass (to 1e-9) and the JAX scoring endpoint (to 1e-4), so a refactor on either side that changes the maths
  fails the build rather than silently drifting.
- **The scoring endpoint is input-bounded**, not a raw model call: it rejects `α` outside `[0.005, 0.15]`, caps
  grid requests at `nx*nt ≤ 250_000` and point lists at 50 000 rows, returns 4xx for requests it rejects,
  flags out-of-training-range `α` in the response, and answers a health echo (see §3d).
- **Azure has not been re-provisioned since the code was packaged as an installable `pinn` package.** Rather
  than pay for another cloud round-trip, the scoring path is re-verified offline by the Docker smoke test
  (builds the inference env, rebuilds the model from the committed JSON, exercises `score.init`/`run` and the
  health route, and times requests) – the same local-first discipline the pipeline is built on.

### What a production version would add

This is a portfolio pipeline: the promotion **decision** and its evidence, with the surrounding
platform deliberately out of scope. A production system would add:

- **Triggering.** Training runs are submitted from a terminal. A real system triggers on a schedule,
  on a data or code change, or on a drift signal — as an Azure ML pipeline job or a GitHub Actions
  workflow with an OIDC federated credential.
- **Monitoring and alerting.** No request logging, latency/error SLOs, input-distribution monitoring
  or drift detection on the endpoint. Application Insights plus Azure ML data collection would be the
  starting point.
- **Safe rollout and rollback.** A single `blue` deployment at 100% traffic, referencing the model as
  `@latest`. Production needs a pinned model version, blue/green or canary traffic splitting, and a
  one-command rollback.
- **Versioned data and reproducible environments.** There is no dataset here — collocation points are
  sampled from a seed — so there is nothing to version. A data-driven model would need a registered,
  versioned data asset and a lineage link from model to data version.
- **Identity instead of keys.** The endpoint uses key auth. Managed identity plus Azure RBAC removes
  the shared secret.
- **Enforcement, not convention.** The gate blocks registration because the script is written that
  way — anyone with `az ml model create` can bypass it. Enforcement belongs in a pipeline job with a
  conditional step, plus RBAC that denies direct registry writes.
