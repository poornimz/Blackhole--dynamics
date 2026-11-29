# Black Hole Dynamics & Neural ODE Relativistic Corrections

This repository/script combines **black hole astrophysics** with **Scientific Machine Learning (SciML)** in Julia (`BlackHoleDynamics.jl`). Using a **Universal Differential Equation (UDE)** approach, it learns general-relativistic corrections to Newtonian orbital mechanics directly from gravitational-wave strain time series and forecasts both trajectories and waveforms beyond the training horizon.

---

## Table of Contents

1. [Astrophysical Background: Black Hole Dynamics](#astrophysical-background-black-hole-dynamics)
   - [Key Dynamical Regions](#key-dynamical-regions)
   - [Core Dynamical Regimes](#core-dynamical-regimes)
   - [Summary of Dynamical Processes](#summary-of-dynamical-processes)
2. [Code Overview: `BlackHoleDynamics.jl`](#code-overview-blackholedynamicsjl)
   - [Orbital Models](#orbital-models)
   - [Gravitational Waveform Pipeline](#gravitational-waveform-pipeline)
   - [Neural ODE Architecture & Training](#neural-ode-architecture--training)
   - [Evaluation & Forecasting](#evaluation--forecasting)
3. [Dependencies & Usage](#dependencies--usage)
4. [Implementation Notes](#implementation-notes)

---

## Astrophysical Background: Black Hole Dynamics

Black hole dynamics encompasses how black holes evolve in spacetime, how matter spirals into and is launched from them, and how binary black holes merge while radiating gravitational waves. In general relativity, a stationary astrophysical black hole is fully characterized by three observable parameters: **mass**, **spin (angular momentum)**, and **electric charge** (typically negligible in astrophysical settings).

### Key Dynamical Regions

- **Schwarzschild Radius ($r_s$):** The characteristic radius defining the event horizon scale for a non-rotating mass:
  $$r_s = \frac{2GM}{c^2}$$
- **ISCO (Innermost Stable Circular Orbit):** The smallest radius at which orbiting matter can maintain a stable circular path before plunging rapidly across the event horizon.
- **Photon Sphere:** The region where strong gravity bends light strongly enough that photons can travel in curved or unstable circular orbits.
- **Accretion Flow & Relativistic Jets:** Spiraling gas heats up as angular momentum is transported outward, while magnetic fields anchored in the spinning ergosphere or accretion disk can launch high-speed polar outflows.

### Core Dynamical Regimes

1. **Spacetime Geometry and Frame Dragging**  
   A non-rotating (Schwarzschild) black hole possesses a static event horizon—a one-way causal boundary beyond which future-directed light cones point inward. A rotating (Kerr) black hole adds an **ergosphere** outside the horizon where spacetime is dragged in the direction of rotation, forcing any object inside to co-rotate with the black hole.

2. **Accretion and Angular Momentum Transport**  
   Infalling gas typically carries angular momentum and forms a rotating accretion disk rather than falling radially. To cross inward past the ISCO, matter must shed angular momentum and energy via:
   - **Magnetorotational Instability (MRI):** Weak magnetic fields in ionized, differentially rotating disks amplify turbulence, creating effective viscosity that transports angular momentum outward and drives mass inward.
   - **Radiative Cooling and Outflows:** Viscous dissipation heats plasma to millions of kelvin in X-ray binaries and active galactic nuclei (AGN), radiating energy away or driving disk winds.

3. **Relativistic Jets and Magnetohydrodynamics (MHD)**  
   Some accreting black holes launch collimated relativistic jets along their spin axes at near-light speeds via:
   - **Blandford–Znajek Process:** Magnetic field lines threading a spinning black hole extract rotational energy directly from the ergosphere via frame dragging.
   - **Blandford–Payne Process:** Centrifugal forces along open magnetic field lines anchored in the rotating disk accelerate plasma outward.

4. **Binary Mergers and Gravitational Waves**  
   In a black hole binary, gravitational-wave emission removes orbital energy and angular momentum, shrinking the orbital separation through three phases:
   - **Inspiral:** The black holes spiral closer as gravitational-wave frequency and amplitude rise (*chirp*).
   - **Merger:** Horizons collide and coalesce into a single distorted black hole.
   - **Ringdown:** The remnant sheds shape deformations by emitting damped gravitational waves (*quasinormal modes*) until settling into a stationary Kerr state.

### Summary of Dynamical Processes

| Regime | Primary Driver | Observable Signature |
| :--- | :--- | :--- |
| **Accretion disk** | Differential rotation, turbulence, viscosity | Thermal optical/UV/X-ray emission, disk variability |
| **Relativistic jets** | Black hole spin, twisted magnetic fields | Collimated radio, X-ray, or gamma-ray outflows |
| **Binary coalescence** | General-relativistic orbital decay | Chirp, merger peak, and ringdown gravitational waves |
| **Horizon thermodynamics** | Quantum fields near the horizon | Hawking radiation (negligible for astrophysical masses) |

---

## Code Overview: `BlackHoleDynamics.jl`

`BlackHoleDynamics.jl` simulates a test particle orbiting a Schwarzschild black hole, computes the $(2,2)$ gravitational-wave strain from the trajectory, and trains a Neural ODE to recover relativistic orbital corrections starting from a Newtonian prior.

### Orbital Models

All orbital ODEs evolve the state vector $u = [\chi, \phi]^\top$ parameterized by `model_params = [p, M, e]` (semi-latus rectum $p$, mass $M$, eccentricity $e$):

1. **`NewtonianOrbitModel(u, model_params, t)`**  
   Baseline Keplerian/Newtonian evolution:
   $$\dot{\chi} = \dot{\phi} = \frac{(1 + e\cos\chi)^2}{M p^{3/2}}$$

2. **`RelativisticOrbitModel(u, model_params, t)`**  
   Exact Schwarzschild geodesic equations used to generate ground-truth data:
   $$\dot{\chi} = \frac{(p - 2 - 2e\cos\chi)(1 + e\cos\chi)^2 \sqrt{p - 6 - 2e\cos\chi}}{M p^2 \sqrt{(p - 2)^2 - 4e^2}}$$
   $$\dot{\phi} = \frac{(p - 2 - 2e\cos\chi)(1 + e\cos\chi)^2}{M p^{3/2} \sqrt{(p - 2)^2 - 4e^2}}$$

3. **`AbstractNNOrbitModel(u, model_params, t; NN, NN_params)`**  
   Universal Differential Equation combining the Newtonian baseline with a neural network correction conditioned on $\chi = u_1$:
   $$\begin{bmatrix}\dot{\chi} \\ \dot{\phi}\end{bmatrix} = \frac{(1 + e\cos\chi)^2}{M p^{3/2}} \odot \left(1 + \mathrm{NN}(\chi; \theta)\right)$$

### Gravitational Waveform Pipeline

Helper functions convert orbital coordinates into $(2,2)$-mode gravitational-wave strains:

- **`soln2orbit`**: Transforms $(\chi(t), \phi(t))$ (or 4-state $(\chi, \phi, p, e)$) into Cartesian coordinates $(x(t), y(t))$ via $r = \frac{p}{1 + e\cos\chi}$.
- **`orbit2tensor`**: Builds components of the trace-free quadrupole moment tensor $I_{ij}(t)$.
- **`d_dt` / `d2_dt2`**: Computes first and second time derivatives on uniform grids using central differences in the interior and 2nd-order one-sided stencils at the boundaries.
- **`h_22_quadrupole*` & `h_22_strain_*`**: Computes the $(2,2)$ mode polarizations $(h_+, h_\times)$ scaled by $\sqrt{\pi/5}$ for either one-body (`mass_ratio == 0`) or two-body (`0 < mass_ratio <= 1`, mapped via `one2two`) systems.
- **`compute_waveform`**: High-level wrapper returning $(h_+, h_\times)$ from an ODE solution.
- **`file2waveform` / `file2trajectory` / `interpolate_time_series`**: Utilities for reading and linearly interpolating external text files (`waveform.txt`, `trajectoryA.txt`) onto `tsteps`.

### Neural ODE Architecture & Training

- **Simulation Setup:**
  - `mass_ratio = 0.0` (test-particle limit)
  - Initial condition: `u0 = [π, 0.0]`
  - Parameters: `p = 100.0`, `M = 1.0`, `e = 0.5`
  - Time span: `tspan = (0.0f0, 6.0f4)`, `datasize = 250`, fixed-step `RK4()` with `dt = 100.0`
- **Network (`Lux.Chain`):**
  - Input feature transform: `x -> cos.(x)`
  - `Dense(1, 32, cos)` → `Dense(32, 32, cos)` → `Dense(32, 2)`
  - Weights are initialized near zero ($\sim 10^{-4}\mathcal{N}(0,1)$) so the model starts close to the Newtonian orbit, providing a strong physical prior.
- **Optimization:**
  - **Loss:** Sum of squared errors between the predicted and ground-truth $h_+$ waveform (`compute_waveform(...)[1]`).
  - **Automatic Differentiation:** `Optimization.AutoZygote()` via `SciMLSensitivity`.
  - **Two-Stage Optimizer:**
    1. `Adam(0.001f0)` for 100 iterations
    2. `BFGS(initial_stepnorm=0.01, linesearch=LineSearches.BackTracking())` for 20 iterations

### Evaluation & Forecasting

After training, the script compares **Truth** (`RelativisticOrbitModel`), **Prediction** (trained Neural ODE), and **Newtonian** (`NewtonianOrbitModel`):
1. **In-sample comparison** over `tspan = (0, 6e4)` for both $(x, y)$ orbits and $h_+$ waveforms.
2. **Out-of-sample forecasting** over an extended horizon (`factor = 5`, up to `t = 3.0e5`) to test long-term generalization of the learned relativistic corrections.

---

## Dependencies & Usage

### Julia Packages Used

- **SciML & Differential Equations:** `OrdinaryDiffEq`, `ModelingToolkit`, `DataDrivenDiffEq`, `SciMLSensitivity`, `DataDrivenSparse`
- **Optimization:** `Optimization`, `OptimizationOptimisers`, `OptimizationOptimJL`, `LineSearches`
- **Deep Learning & AD:** `Lux`, `Zygote`, `ComponentArrays`
- **Utilities & Plotting:** `LinearAlgebra`, `Statistics`, `Random`, `DelimitedFiles`, `StableRNGs`, `DataFrames`, `CSV`, `Plots`

### Running the Script

1. Ensure Julia and the required packages are installed in your environment:
   ```julia
   using Pkg
   Pkg.add([
       "OrdinaryDiffEq", "ModelingToolkit", "DataDrivenDiffEq",
       "SciMLSensitivity", "DataDrivenSparse", "Optimization",
       "OptimizationOptimisers", "OptimizationOptimJL", "ComponentArrays",
       "Lux", "Zygote", "Plots", "StableRNGs", "DataFrames", "CSV", "LineSearches"
   ])
