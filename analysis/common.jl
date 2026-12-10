# Shared pieces for the OpInf analyses in docs/project_plan.html (questions 1–6).
#
# Everything here works on the Burgers' setup in ../burgers/burgers_fd.jl. The FOM is
#   du/dt = f(u) = A u + B(u, u),   A = ν D2 (interior rows),  B(u, u) = -u ⊙ (D1 u),
# with zero Dirichlet boundaries, so the reduced model has no constant term.
#
# Discrete time. The FOM is stepped with implicit midpoint, one step per snapshot:
#   (u_(k+1) - u_k)/Δt = f(m_k),   m_k = (u_k + u_(k+1))/2.
# The step relation is quadratic in the midpoint, so OpInf fits the same relation in reduced
# coordinates: rows of D are [m̂_kᵀ  c(m̂_k)ᵀ] and rows of R are (q̂_(k+1) - q̂_k)ᵀ/Δt, both from
# consecutive reduced snapshots only (no time derivatives). The learned ROM is stepped with
# implicit midpoint at the same Δt. (RK4 versions are kept for the continuous-time comparisons.)
#
# Notation follows analysis/README.md: V is the POD basis, Q̂ = VᵀU the reduced snapshots,
# D the data matrix, R the targets, O = [Â Ĥ] the operators, λ the Tikhonov parameter,
# r the ROM dimension.
#
# OpInf steps (the "OpInf step N" labels in this code refer to these):
#   1. Collect snapshots: solve (or load) the full-order model
#   2. POD basis: leading left singular vectors of the snapshot matrix
#   3. Project the data: reduced states q̂ = Vᵀq, their midpoints and difference quotients
#   4. Build the data matrix D (linear and quadratic terms) and the targets R
#   5. Solve the regularized least-squares problem for O = [Â Ĥ], including the choice of λ
#   6. Step the learned ROM, lift it back with V and measure the error

using LinearAlgebra, Printf, Random, Plots
include(joinpath(@__DIR__, "..", "burgers", "burgers_fd.jl"))   # solve_burgers, burgers_rhs!, implicit_midpoint_step, rk4_step!

const FIGDIR = joinpath(@__DIR__, "output")
mkpath(FIGDIR)

# ------------------------------------------------------------------ data
# OpInf step 1: collect snapshots (solve the full-order model)
"""
    burgers_data(; t_train = 2.0, t_end = 4.0, integrator = default_params.integrator)

Solve the FOM to `t_end` with default_params and split at `t_train`.
Returns (; xs, ts, U, dUdt, train_idx, dx, ν, t_train) where `train_idx` indexes the
training snapshots.
"""
function burgers_data(; t_train = 2.0, t_end = 4.0, integrator = default_params.integrator)
    p = merge(default_params, (t_max = t_end, integrator, make_plot = false, make_gif = false))
    xs, ts, U, dUdt, _ = solve_burgers(p)
    train_idx = findall(t -> t <= t_train + 1e-12, ts)
    return (; xs, ts, U, dUdt, train_idx, dx = xs[2] - xs[1], ν = p.ν, t_train)
end

# OpInf step 2: POD basis
"The first r left singular vectors of the snapshot matrix."
pod_basis(snapshots, r) = svd(snapshots).U[:, 1:r]

# ------------------------------------------------------------------ OpInf pieces
# OpInf step 4: quadratic terms of the data matrix
"The r(r+1)/2 distinct products q_i q_j (j ≤ i): q ⊗ q without the repeated entries."
compact_kron(q) = [q[i] * q[j] for i in eachindex(q) for j in 1:i]   # same order as ../burgers/opInf.jl

# OpInf step 4: size of the data matrix
n_quadratic_terms(r) = r * (r + 1) ÷ 2
# OpInf step 4: size of the data matrix
"Number of unknowns per row of O = number of columns of D."
n_unknowns(r) = r + n_quadratic_terms(r)

# OpInf step 4: data matrix D
"Data matrix D = [Q̂ᵀ  c(Q̂)ᵀ], one row per snapshot (`Q̂` has one snapshot per column)."
data_matrix(Q̂) = hcat(Q̂', reduce(vcat, [compact_kron(q̂)' for q̂ in eachcol(Q̂)]))

# OpInf step 5: unpack the solved operators O = [Â Ĥ]
"Split O = [Â Ĥ] into (Â, Ĥ)."
split_operators(O, r) = (O[:, 1:r], O[:, r+1:end])

# OpInf step 3: the discrete-time data from consecutive reduced snapshots
"Midpoints (q̂_k + q̂_(k+1))/2 of consecutive columns: the states the implicit-midpoint step evaluates f at."
midpoints(Q̂) = (Q̂[:, 1:end-1] + Q̂[:, 2:end]) / 2

"Difference quotients (q̂_(k+1) - q̂_k)/Δt of consecutive columns: the targets of the discrete-time fit."
difference_quotients(Q̂, dt) = (Q̂[:, 2:end] - Q̂[:, 1:end-1]) / dt

"""
Discrete-time OpInf problem for reduced snapshots Q̂ (one per column, spacing dt):
D = data matrix of the midpoints, R = difference quotients (one row per consecutive pair).
"""
discrete_problem(Q̂, dt) = (data_matrix(midpoints(Q̂)), Matrix(difference_quotients(Q̂, dt)'))

# Continuous-time comparisons only: time derivatives from finite differences of the reduced data
"Second-order centered time derivative of the columns of X (one-sided at the ends)."
function fd_time_derivative(X, dt)
    dXdt = similar(X)
    dXdt[:, 2:end-1] = (X[:, 3:end] - X[:, 1:end-2]) / (2dt)
    dXdt[:, 1]   = (-3X[:, 1] + 4X[:, 2] - X[:, 3]) / (2dt)
    dXdt[:, end] = (3X[:, end] - 4X[:, end-1] + X[:, end-2]) / (2dt)
    return dXdt
end

# ------------------------------------------------------------------ intrusive operators
# Not an OpInf step: the intrusive Galerkin operators below are the ground truth used to
# check OpInf (they need the full-order model's operators, which OpInf never uses).
"Centered first difference at interior nodes (boundary entries zero)."
function centered_difference(a, dx)
    result = zero(a)
    @inbounds for i in 2:length(a)-1
        result[i] = (a[i+1] - a[i-1]) / (2dx)
    end
    return result
end

"Symmetric bilinear form with B(u, u) = -u ⊙ D1 u (interior rows)."
burgers_bilinear(a, b, dx) = -(a .* centered_difference(b, dx) .+ b .* centered_difference(a, dx)) ./ 2

"""
    galerkin_operators(V, ν, dx) -> (Â, Ĥ)

Intrusive POD-Galerkin operators of the FD semi-discretization, with Ĥ in the
same compact ordering as `compact_kron`. Used only as the reference answer that
OpInf should recover.
"""
function galerkin_operators(V, ν, dx)
    n_points, r = size(V)
    A_times_V = similar(V)
    for j in 1:r          # A v is the diffusion part of burgers_rhs!, done directly
        v = V[:, j]
        Av = zero(v)
        @inbounds for i in 2:n_points-1
            Av[i] = ν * (v[i+1] - 2v[i] + v[i-1]) / dx^2
        end
        A_times_V[:, j] = Av
    end
    Â = V' * A_times_V
    Ĥ = zeros(r, n_quadratic_terms(r))
    column = 0
    for i in 1:r, j in 1:i
        column += 1
        symmetry_factor = i == j ? 1.0 : 2.0     # q_i q_j appears twice in q ⊗ q when i ≠ j
        Ĥ[:, column] = symmetry_factor * (V' * burgers_bilinear(V[:, i], V[:, j], dx))
    end
    return Â, Ĥ
end

# ------------------------------------------------------------------ least-squares solvers
# All solve  min ‖D Oᵀ − R‖²_F + λ‖O‖²_F  and return O (r × n_unknowns).
# OpInf step 5: least-squares solve by the normal equations
"Normal equations, solved by Cholesky. Throws if DᵀD + λI is not numerically positive definite."
solve_normal(D, R, λ = 0.0) = (cholesky(Symmetric(D' * D + λ * I)) \ (D' * R))'

# OpInf step 5: least-squares solve by Householder QR
"Householder QR (no pivoting) of D, or of [D; √λ I] when λ > 0."
function solve_qr(D, R, λ = 0.0)
    n_cols = size(D, 2)
    if λ > 0
        D_stacked = [D; Matrix(sqrt(λ) * I, n_cols, n_cols)]
        R_stacked = [R; zeros(n_cols, size(R, 2))]
    else
        D_stacked, R_stacked = D, R
    end
    qr_D = qr(D_stacked)
    return (UpperTriangular(qr_D.R) \ (qr_D.Q' * R_stacked)[1:n_cols, :])'
end

# OpInf step 5: least-squares solve by the SVD
"""
Tikhonov via the SVD of D (filter factors σ/(σ² + λ)). λ = 0 gives the pseudoinverse
solution, dropping singular values below the usual rank tolerance. Pass `svd_D` to reuse
one factorization across many λ.
"""
function solve_svd(D, R, λ = 0.0; svd_D = svd(D))
    σ = svd_D.S
    if λ == 0
        rank_tolerance = eps() * σ[1] * length(σ)
        inverse_factors = [s > rank_tolerance ? 1 / s : 0.0 for s in σ]
    else
        inverse_factors = σ ./ (σ .^ 2 .+ λ)
    end
    return (svd_D.V * (inverse_factors .* (svd_D.U' * R)))'
end

# OpInf step 5: choose λ (runs step 6 for each candidate)
"""
    select_lambda_stability(D, R, Q̂, ts, train_idx, λ_grid; svd_D = svd(D), growth = 1.5,
                            integrate = integrate_rom)

Stability-based choice (in the spirit of McQuarrie, Huang & Willcox 2021): among
λ whose ROM stays finite and within `growth`·max|Q̂_train| over the whole time
span `ts` (training and beyond), pick the one with the smallest reduced-state
error on the training window. Uses training data only. `integrate` steps the ROM
(implicit midpoint by default; integrate_rom_rk4 for the continuous-time comparisons).
Returns (λ, O, train_err); λ = NaN if no candidate is stable.
"""
function select_lambda_stability(D, R, Q̂, ts, train_idx, λ_grid; svd_D = svd(D), growth = 1.5,
                                 integrate = integrate_rom)
    r = size(Q̂, 1)
    max_abs = growth * maximum(abs, Q̂)
    best_λ, best_O, best_err = NaN, fill(NaN, r, n_unknowns(r)), Inf
    for λ in λ_grid
        O = solve_svd(D, R, λ; svd_D)
        Â, Ĥ = split_operators(O, r)
        Q = integrate(Â, Ĥ, Q̂[:, 1], ts; max_abs)
        if any(isnan, Q)          # blew up or left the bound: not a candidate
            continue
        end
        train_err = norm(Q[:, train_idx] - Q̂) / norm(Q̂)
        if train_err < best_err
            best_λ, best_O, best_err = λ, O, train_err
        end
    end
    return best_λ, best_O, best_err
end

# OpInf step 6: error measure
relative_error(A, B) = norm(A - B) / norm(B)

# ------------------------------------------------------------------ ROM integration
"Jacobian of compact_kron at q: one row per product q_i q_j (j ≤ i)."
function compact_kron_jacobian(q)
    r = length(q)
    jacobian = zeros(n_quadratic_terms(r), r)
    row = 0
    for i in 1:r, j in 1:i
        row += 1
        jacobian[row, i] += q[j]
        jacobian[row, j] += q[i]
    end
    return jacobian
end

# OpInf step 6: step the learned ROM
"""
    integrate_rom(Â, Ĥ, q0, ts; max_abs = Inf) -> Q

Implicit midpoint for dq̂/dt = Â q̂ + Ĥ c(q̂), one step per interval of `ts` (the same step
the operators were fitted to). Stops (rest NaN) if the state is non-finite or exceeds `max_abs`
in max-norm.
"""
function integrate_rom(Â, Ĥ, q0, ts; max_abs = Inf)
    Q = fill(NaN, length(q0), length(ts))
    q = copy(q0)
    Q[:, 1] .= q
    rom_f(x) = Â * x + Ĥ * compact_kron(x)
    rom_jacobian(x) = Â + Ĥ * compact_kron_jacobian(x)
    for n in 1:length(ts)-1
        q = implicit_midpoint_step(q, ts[n+1] - ts[n], rom_f, rom_jacobian)
        blew_up = !all(isfinite, q) || maximum(abs, q) > max_abs
        if blew_up
            return Q
        end
        Q[:, n+1] .= q
    end
    return Q
end

# Continuous-time comparisons only
"""
    integrate_rom_rk4(Â, Ĥ, q0, ts; substeps = 10, max_abs = Inf) -> Q

RK4 with `substeps` steps per output interval. Stops (rest NaN) if the state is
non-finite or exceeds `max_abs` in max-norm.
"""
function integrate_rom_rk4(Â, Ĥ, q0, ts; substeps = 10, max_abs = Inf)
    r = length(q0)
    Q = fill(NaN, r, length(ts))
    q = copy(q0)
    Q[:, 1] .= q
    rom_rhs!(dq, x) = (dq .= Â * x .+ Ĥ * compact_kron(x))
    k1, k2, k3, k4, stage = (similar(q) for _ in 1:5)
    for n in 1:length(ts)-1
        dt = (ts[n+1] - ts[n]) / substeps
        for _ in 1:substeps
            rk4_step!(q, dt, rom_rhs!, k1, k2, k3, k4, stage)
        end
        blew_up = !all(isfinite, q) || maximum(abs, q) > max_abs
        if blew_up
            return Q
        end
        Q[:, n+1] .= q
    end
    return Q
end

# OpInf step 6: integrate the ROM selected in step 5
"""
Trajectory of the ROM chosen by `select_lambda_stability`: integrate O from q0, or all NaN
if no λ was stable (λ = NaN).
"""
function integrate_selected_rom(λ, O, q0, ts; integrate = integrate_rom)
    r = length(q0)
    if isnan(λ)
        return fill(NaN, r, length(ts))
    end
    return integrate(split_operators(O, r)..., q0, ts)
end

# OpInf step 6: lift with V and measure the error
"Relative Frobenius error of the lifted ROM over the columns `idx` (Inf if it blew up)."
function rom_error(V, Q, U, idx)
    if any(isnan, view(Q, :, idx))
        return Inf
    end
    return norm(V * Q[:, idx] - U[:, idx]) / norm(U[:, idx])
end

# OpInf step 2 (diagnostic): the best error possible in the POD basis
"Relative error of the POD projection V Vᵀ U over the columns `idx` (best possible in this basis)."
pod_projection_error(V, U, idx) = norm(V * (V' * U[:, idx]) - U[:, idx]) / norm(U[:, idx])

# ------------------------------------------------------------------ plotting helpers
# Not an OpInf step: plotting.
default(fontfamily = "sans-serif", linewidth = 2, framestyle = :box, grid = true,
        legendfontsize = 8, guidefontsize = 10, titlefontsize = 10, size = (640, 420), dpi = 150)

"Values ready for a log-scale axis: non-positive or non-finite entries become NaN (gaps)."
for_log_plot(values; floor = 1e-17) = [isfinite(x) && x > 0 ? max(x, floor) : NaN for x in values]

"Save a figure to analysis/output/ and print where it went."
function savefig_here(plt, name)
    path = joinpath(FIGDIR, name)
    savefig(plt, path)
    println("  figure → ", relpath(path, dirname(@__DIR__)))
    return path
end
