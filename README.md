# OpInfBurger

**Operator Inference (OpInf) through the lens of numerical linear algebra**: a numerical linear
algebra course project at BYU (Jack Hanni, Jackson Pond).

OpInf builds a reduced-order model (ROM) without access to the full model's operators. It
computes a POD basis from snapshots with the SVD, then fits the reduced operators by
(regularized) linear least squares. This project studies that least-squares problem on three
problems of increasing difficulty, around four questions:

1. **Recovery.** With clean data, does OpInf reproduce the intrusive (Galerkin) operators?
2. **Conditioning.** How does the condition number of the data matrix grow with the reduced
   dimension $r$, and what drives it?
3. **Regularization.** How should the Tikhonov parameter be chosen?
4. **Robustness.** How do noise and the choice of $r$ affect ROM predictions beyond the training data?

All models are **discrete in time**: OpInf fits the map from one reduced snapshot to the next, so
no time derivatives are needed.

The write-up is [`writeup/writeup.pdf`](writeup/writeup.pdf), and a manim slide deck is in
[`presentation/`](presentation/).

| Problem | Model form | Code | Main finding |
|---|---|---|---|
| Heat equation (1D) | Linear | `heat_flow/` (Python) | OpInf recovers Galerkin exactly; the ROM is stable for every $r$; noise shrinks the learned eigenvalues |
| Burgers' equation (1D) | Quadratic | `burgers/`, `analysis/` (Julia) | One trajectory makes the data matrix numerically rank-deficient; more initial conditions fix it |
| Einstein's equations (binary black hole, published SXS data) | Linear / quadratic | `einstein/` (Julia) | The ringdown is linear and its learned spectrum contains the Kerr quasinormal mode; the inspiral's chirp defeats a fixed model form |

## The problems

### Heat equation

$u_t = \nu u_{ww}$ on $[-12, 12]$ with zero Dirichlet boundaries and a tent initial condition,
discretized with centered differences ($J = 150$) and forward Euler, so $x_{k+1} = F x_k$ with
$F$ symmetric. The `HeatFlow` class in `heat_flow/heat_flow.py` simulates it, fits the ROM
$\hat x_{k+1} = \hat F \hat x_k$ with the POD basis of $X_0$, predicts beyond the training window
and animates the comparison.

**Findings:**
- With clean data OpInf returns the Galerkin operator $U_r^\top F U_r$, up to rounding of
  size $\kappa(\hat X_0)\,\epsilon$.
- That operator is symmetric with eigenvalues inside $F$'s, so the ROM decays monotonically
  for every $r$.
- Prediction error splits exactly into a projection part and a reduced-dynamics part. The
  projection part grows past the training window because the training basis stops fitting the
  solution.
- Noise in the snapshots acts as an implicit Tikhonov regularization: the learned operator is
  approximately $\hat F\,\Sigma_r^2(\Sigma_r^2 + K\eta^2 I)^{-1}$. Weak modes collapse and the ROM
  decays too fast, which suggests choosing $r$ so that $\sigma_r \gg \sqrt{K}\,\eta$.

### Burgers' equation

$u_t + u u_w = \nu u_{ww}$ on $[0, 1]$, with $u(w, 0) = \sin(\pi w)$, zero Dirichlet boundaries and
$\nu = 0.02$, discretized with centered differences on 201 points. It is stepped with the
**implicit midpoint rule** at $\Delta t = 0.01$, one step per snapshot. Its step has the same
quadratic form as the reduced model, so the only mismatch between data and model comes from the
projection.

**Findings** (details in [`analysis/README.md`](analysis/README.md)):
- **Recovery.** With re-projected data OpInf recovers Galerkin to about $10^{-13}$ for small $r$.
  Projected snapshots land $O(1)$ away, because of the closure error.
- **Conditioning.** The quadratic columns make $\kappa(D)$ reach $1.5\times10^{13}$ at $r = 6$
  and pass $1/\epsilon$ at $r = 7$. Near-dependence of the columns causes this, not their scaling.
- **Regularization.** Of GCV, the L-curve corner and a stability-based choice, only the
  stability-based $\lambda$ gives a bounded ROM for every $r$.
- **More data.** Training on four initial conditions lowers $\kappa(D)$ at $r = 15$ from
  $10^{25}$ to $10^{16}$, and the prediction error from $5.6\times10^{-4}$ to $9\times10^{-6}$.

### Einstein's field equations: a binary black hole merger (published data)

We don't solve Einstein's equations. The data is the published simulation **SXS:BBH:0305**
([doi:10.26138/SXS:BBH:0305](https://doi.org/10.26138/SXS:BBH:0305)), a GW150914-like merger. The
state is the real and imaginary parts of the 70 spin-weighted spherical-harmonic modes $h_{\ell m}$
with $2 \le \ell \le 8$ and $m \ne 0$, so $x \in \mathbb{R}^{140}$.

**Findings** (details in [`einstein/README.md`](einstein/README.md)):
- **Ringdown.** It is linear dynamics. The learned $\hat A$'s eigenvalue closest to the Kerr
  $(2,2,0)$ quasinormal mode matches it to 0.5–2.3 % for every $r$, and the match improves the
  later training starts after the merger.
- **Inspiral.** It chirps, which no linear model can represent. The quadratic model does best at
  $r = 6$ (prediction error 0.32) and blows up at $r = 10$, while $\kappa(D)$ grows from
  $5\times10^8$ to $4\times10^{11}$.

`einstein/README.md` starts with a crash course on modeling Einstein's equations and on what the
catalog publishes, for readers who know numerical PDEs but not general relativity.

## Layout

Each folder keeps its code at the top level and everything it generates in `output/`.

```
OpInfBurger/
├── README.md
├── writeup/                     the paper
│   ├── writeup.typ              source (Typst)
│   ├── writeup.pdf              compiled paper
│   ├── refs.bib                 bibliography
│   ├── linear_case.md           early draft of the heat section
│   └── figures/                 figures made for the paper
├── heat_flow/                   heat equation (Python)
│   ├── heat_flow.py             HeatFlow class: FOM, OpInf fit, prediction, animation
│   ├── compare.ipynb            studies: error vs dt / r / extension, projection error, noise
│   ├── heat_flow_fd.jl          early Julia prototype of the solver
│   └── *.mp4                    FOM vs ROM animations
├── burgers/                     Burgers' full-order model and reduced model (Julia)
│   ├── burgers_fd.jl            full-order solver (finite differences, implicit midpoint or RK4)
│   ├── opInf.jl                 OpInf reduced model for one choice of r and λ
│   ├── compare.jl               how far beyond training a ROM predicts, vs dt, r and extension
│   ├── integrator_experiment.jl which FOM integrators keep the discrete OpInf fit exact
│   ├── burgers_mol.jl           same PDE via MethodOfLines.jl (slow; kept for comparison)
│   └── output/                  snapshot data (burgers_data.jld2), figures, animations, logs
├── analysis/                    the four questions on Burgers' (Julia)
│   ├── common.jl                shared helpers: data matrix, Galerkin operators, solvers, ROM
│   ├── run_all.jl               runs every study and writes figures and results.txt
│   ├── compare_discrete.jl      continuous-time vs discrete-time OpInf
│   ├── README.md                results table
│   └── output/                  figures (q1_… to q6_…), results.txt, logs
├── einstein/                    OpInf on SXS:BBH:0305 (Julia, plus one Python download script)
│   ├── fetch_sxs.py             downloads the SXS data and exports plain HDF5
│   ├── opinf_sxs.jl             ringdown and inspiral experiments, QNM check
│   ├── waveform_tools.jl        shared loading and waveform helpers
│   ├── compare_discrete.jl      continuous-time vs discrete-time OpInf
│   ├── animate_sxs.jl           sky maps, QNM convergence, test particles, chirp audio
│   ├── animate_merger_3d.jl     3D merger animation
│   ├── animate_merger_3d_opinf.jl  true vs linear vs quadratic OpInf, in 3D
│   ├── export_inspiral_slide_data.jl  data for the presentation's inspiral slide
│   ├── README.md                crash course, data, method, results
│   ├── data/                    downloaded data (gitignored; recreate with fetch_sxs.py)
│   └── output/                  figures, animations and logs
├── presentation/                manim slide deck
│   ├── MANIM.md                 notes on building the deck
│   └── OpInf/
│       ├── opinf_heat.py        the scenes (Part0Title … Part10Questions)
│       ├── opinf.md             narration, one beat per visual beat
│       ├── opinf_presentation.html  the rendered deck (single file, offline)
│       ├── assets/              Einstein frames and figures used in the slides
│       └── slides/, media/      manim-slides and manim render output
└── docs/
    └── project_plan.html        original project plan
```

## Requirements

- **Julia ≥ 1.10** with `JLD2` and `Plots`:
  ```julia
  using Pkg; Pkg.add(["JLD2", "Plots"])
  ```
  `burgers/burgers_mol.jl` also needs `MethodOfLines`, `ModelingToolkit`, `OrdinaryDiffEq` and
  `OrdinaryDiffEqBDF`.
- **Python 3** with `numpy`, `scipy` and `matplotlib` for `heat_flow/`, plus `ffmpeg` for its
  animations. `einstein/fetch_sxs.py` also needs `sxs` and `h5py` (download step only).
- **Typst** to compile the paper.
- **manim CE 0.19 and manim-slides 5.6**, plus a TeX install, to rebuild the presentation.

## Usage

```bash
# Heat equation: open the notebook and run its cells
jupyter notebook heat_flow/compare.ipynb

# Burgers'
julia burgers/opInf.jl                   # reduced model; prints its error, writes burgers_rom.gif
julia burgers/burgers_fd.jl              # regenerate the snapshot data (a few seconds)
julia analysis/run_all.jl                # all Burgers' analyses, ≈ 2 min

# Einstein
python einstein/fetch_sxs.py             # download the SXS solution (once)
julia einstein/opinf_sxs.jl              # OpInf experiments, ≈ 1 min

# Paper
typst compile --root . writeup/writeup.typ
```

The Burgers' snapshot data and figures are in the repo, so `opInf.jl` runs straight after
cloning. To rebuild the presentation, see "Running it" in
[`presentation/MANIM.md`](presentation/MANIM.md).

### Changing the Burgers' problem

All settings live in `default_params` at the top of `burgers/burgers_fd.jl`: ν, domain, grid size
`N`, final time, snapshot spacing, initial condition, boundary values, integrator
(`:implicit_midpoint` or `:rk4`), output name and plot/GIF switches. To run a variant without
editing the file:

```julia
include("burgers/burgers_fd.jl")
out = run_burgers(merge(default_params, (ν = 0.01, N = 401, name = "nu0p01")))
```

The `name` prefix keeps outputs from different runs separate.

## Notes

- Keep `N ≳ 1/ν` for Burgers'; smaller ν gives steeper fronts and needs a finer grid.
- `burgers/output/` is tracked in git. If you rerun `burgers_fd.jl` with new parameters, commit
  the updated data and figures so they stay in sync with the code.
