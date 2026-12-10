# Which FOM time integrator should the Burgers study use, so that OpInf stays exact?
#
# For the quadratic FOM dx/dt = f(x) = A x + H(x ⊗ x) (the finite-difference Burgers' model of
# burgers_fd.jl: ν = 0.02, N = 201, u0 = sin(πx), zero Dirichlet), three integrators have a step
# relation that is linear in the unknown operators, so OpInf can match it exactly:
#
#   forward Euler     (x_{k+1} - x_k)/Δt = f(x_k)          regress on [x̂_k,      c(x̂_k)]
#   backward Euler    (x_{k+1} - x_k)/Δt = f(x_{k+1})      regress on [x̂_{k+1},  c(x̂_{k+1})]
#   implicit midpoint (x_{k+1} - x_k)/Δt = f(m_k)          regress on [m̂_k,      c(m̂_k)],  m = (x_k + x_{k+1})/2
#
# Every step is saved, so the relation holds exactly between consecutive snapshots. For each
# integrator we report operator recovery (re-projected data, and plain projected FOM data),
# κ(D), and ROM accuracy (λ by a stability criterion on training data; the ROM is stepped with
# the same integrator). The continuous-time OpInf on RK4 data (analysis/run_all.jl, Q5a, exact
# derivatives) is the baseline.
#
# Run:  julia burgers/integrator_experiment.jl
# Writes burgers/output/integrator_experiment_log.txt
#
# Comments of the form "OpInf step N" refer to the steps listed at the top of analysis/common.jl.

include(joinpath(@__DIR__, "..", "analysis", "common.jl"))   # OpInf pieces, solve_burgers, burgers_rhs!

const T_TRAIN = 2.0
const T_END = 4.0
const R_VALUES = 2:2:18
const LAMBDA_GRID = 10.0 .^ range(-12, 2, length = 29)
const LOG_PATH = joinpath(@__DIR__, "output", "integrator_experiment_log.txt")
const LOG = open(LOG_PATH, "w")

"Print to the terminal and to the log file."
function report(parts...)
    println(parts...)
    println(LOG, parts...)
    flush(LOG)
end

const NU = default_params.ν
const N_POINTS = default_params.N
const XS = collect(range(default_params.x_min, default_params.x_max, length = N_POINTS))
const DX = XS[2] - XS[1]

# ---------------------------------------------------------------- full-order model
"Burgers' right-hand side f(u) (boundary entries zero)."
burgers_f(u) = burgers_rhs!(similar(u), u, NU, DX)

"Jacobian of burgers_f at u (burgers_jacobian of burgers_fd.jl at this problem's ν and dx)."
burgers_jacobian(u) = burgers_jacobian(u, NU, DX)

# ---------------------------------------------------------------- one step of each integrator
# newton and implicit_midpoint_step come from ../burgers/burgers_fd.jl (via common.jl)

forward_euler_step(x, dt, f, jacobian) = x + dt * f(x)

function backward_euler_step(x, dt, f, jacobian)
    G(y) = y - x - dt * f(y)
    jacobian_of_G(y) = I - dt * jacobian(y)
    return newton(G, jacobian_of_G, x + dt * f(x))
end


"""
Run `n_steps` of `step` from x0. Returns one state per column; if the state blows up
(non-finite, or max |x| > max_abs) the remaining columns stay NaN.
"""
function simulate(step, x0, dt, n_steps, f, jacobian; max_abs = Inf)
    states = fill(NaN, length(x0), n_steps + 1)
    x = copy(x0)
    states[:, 1] = x
    for k in 1:n_steps
        x = step(x, dt, f, jacobian)
        blew_up = !all(isfinite, x) || maximum(abs, x) > max_abs
        if blew_up
            return states
        end
        states[:, k+1] = x
    end
    return states
end

"""
Integrator description: its step function, and the state each step relation evaluates f at
(the regressor state), given the states before and after the step.
"""
const INTEGRATORS = Dict(
    "forward Euler"     => (step = forward_euler_step,     regressor_state = (before, after) -> before),
    "backward Euler"    => (step = backward_euler_step,    regressor_state = (before, after) -> after),
    "implicit midpoint" => (step = implicit_midpoint_step, regressor_state = (before, after) -> (before + after) / 2),
)

# ---------------------------------------------------------------- reduced model
# compact_kron_jacobian comes from analysis/common.jl
rom_f(Â, Ĥ) = q -> Â * q + Ĥ * compact_kron(q)
rom_jacobian(Â, Ĥ) = q -> Â + Ĥ * compact_kron_jacobian(q)

# ---------------------------------------------------------------- one experiment
"""
Generate the integrator's FOM trajectory on [0, T_END] with step dt (every step saved).
Returns the times, the trajectory and the training column indices.
"""
function fom_trajectory(integrator, dt)                         # OpInf step 1
    n_steps = round(Int, T_END / dt)
    x0 = sin.(π .* XS)
    x0[1] = x0[end] = 0.0
    states = simulate(integrator.step, x0, dt, n_steps, burgers_f, burgers_jacobian)
    times = collect(range(0, T_END, length = n_steps + 1))
    train_idx = findall(times .<= T_TRAIN + 1e-12)
    return (; times, states, train_idx)
end

"""
OpInf data for one r: POD basis from the training snapshots, the data matrix built from the
regressor states of consecutive pairs, and two right-hand sides: the difference quotients of
the projected FOM data, and re-projected data U_rᵀ f(U_r s) at the same regressor states.
"""
function opinf_data(integrator, trajectory, dt, r)
    U_train = trajectory.states[:, trajectory.train_idx]
    U_r = pod_basis(U_train, r)                                     # OpInf step 2
    Q̂ = U_r' * U_train                                              # OpInf step 3
    before, after = Q̂[:, 1:end-1], Q̂[:, 2:end]
    regressor = integrator.regressor_state(before, after)
    D = data_matrix(regressor)                                      # OpInf step 4
    R_projected = Matrix(((after - before) / dt)')
    R_reprojected = Matrix(reduce(hcat, [U_r' * burgers_f(U_r * s) for s in eachcol(regressor)])')
    return (; U_r, Q̂, D, R_projected, R_reprojected)
end

"""
Stability-based λ (as select_lambda_stability in analysis/common.jl, but stepping the ROM with
the integrator itself): among λ whose ROM stays finite and within 1.5 max|Q̂_train| up to
T_END, the one with the smallest reduced training error. Returns (λ, O) or (NaN, nothing).
"""
function choose_lambda_stability(integrator, data, dt, n_steps, r)  # OpInf step 5
    svd_D = svd(data.D)
    max_abs = 1.5 * maximum(abs, data.Q̂)
    n_train = size(data.Q̂, 2)
    best_λ, best_O, best_err = NaN, nothing, Inf
    for λ in LAMBDA_GRID
        O = solve_svd(data.D, data.R_projected, λ; svd_D)
        Â, Ĥ = split_operators(O, r)
        Q = simulate(integrator.step, data.Q̂[:, 1], dt, n_steps, rom_f(Â, Ĥ), rom_jacobian(Â, Ĥ); max_abs)
        if any(isnan, Q)
            continue
        end
        train_err = norm(Q[:, 1:n_train] - data.Q̂) / norm(data.Q̂)
        if train_err < best_err
            best_λ, best_O, best_err = λ, O, train_err
        end
    end
    return best_λ, best_O
end

"Relative Frobenius error of the lifted ROM against the FOM over the columns idx (Inf if NaN)."
function lifted_error(U_r, Q, U, idx)
    if any(isnan, view(Q, :, idx))
        return Inf
    end
    return norm(U_r * Q[:, idx] - U[:, idx]) / norm(U[:, idx])
end

"Run all r for one integrator and step; returns per-r named tuples and logs a table."
function run_integrator(name, dt)
    integrator = INTEGRATORS[name]
    trajectory = fom_trajectory(integrator, dt)
    U = trajectory.states
    n_steps = size(U, 2) - 1
    predict_idx = (trajectory.train_idx[end] + 1):size(U, 2)
    n_pairs = length(trajectory.train_idx) - 1
    report(@sprintf("\n== %s, Δt = %g  (%d training pairs) ==", name, dt, n_pairs))
    report(@sprintf("%4s %10s %14s %14s %10s %11s %11s", "r", "κ(D)", "recov reproj", "recov proj",
                    "λ", "train err", "pred err"))
    rows = []
    for r in R_VALUES
        if n_unknowns(r) >= n_pairs
            continue
        end
        data = opinf_data(integrator, trajectory, dt, r)
        O_galerkin = hcat(galerkin_operators(data.U_r, NU, DX)...)
        recovery_reprojected = relative_error(Matrix(solve_qr(data.D, data.R_reprojected)), O_galerkin)
        recovery_projected = relative_error(Matrix(solve_qr(data.D, data.R_projected)), O_galerkin)
        κ = cond(data.D)
        λ, O = choose_lambda_stability(integrator, data, dt, n_steps, r)
        if isnan(λ)
            Q = fill(NaN, r, n_steps + 1)
        else
            Â, Ĥ = split_operators(O, r)
            Q = simulate(integrator.step, data.Q̂[:, 1], dt, n_steps, rom_f(Â, Ĥ), rom_jacobian(Â, Ĥ))   # OpInf step 6
        end
        train_err = lifted_error(data.U_r, Q, U, trajectory.train_idx)
        predict_err = lifted_error(data.U_r, Q, U, predict_idx)
        report(@sprintf("%4d %10.2e %14.2e %14.2e %10.1e %11.2e %11.2e", r, κ, recovery_reprojected,
                        recovery_projected, λ, train_err, predict_err))
        push!(rows, (; r, κ, recovery_reprojected, recovery_projected, λ, train_err, predict_err, Q, U_r = data.U_r))
    end
    return (; name, dt, trajectory, rows)
end

"Relative error of an integrator's FOM trajectory against the RK4 reference, at shared times."
function fom_error_vs_reference(trajectory, reference)
    errors_squared, reference_squared = 0.0, 0.0
    for (k, t) in enumerate(reference.ts)
        column = findfirst(abs.(trajectory.times .- t) .< 1e-9)
        if column === nothing
            continue
        end
        errors_squared += norm(trajectory.states[:, column] - reference.U[:, k])^2
        reference_squared += norm(reference.U[:, k])^2
    end
    return sqrt(errors_squared / reference_squared)
end

"‖x‖ of the FOM and of the lifted ROM at a few times (does the ROM decay like the FOM?)."
function energy_report(result, r)
    row = result.rows[findfirst(row -> row.r == r, result.rows)]
    pieces = String[]
    for t in (0.0, 1.0, 2.0, 3.0, 4.0)
        k = findfirst(abs.(result.trajectory.times .- t) .< 1e-9)
        fom_norm = norm(result.trajectory.states[:, k])
        rom_norm = any(isnan, row.Q[:, k]) ? NaN : norm(row.U_r * row.Q[:, k])
        push!(pieces, @sprintf("t=%g: %.3f/%.3f", t, fom_norm, rom_norm))
    end
    report(@sprintf("  ‖x‖ FOM/ROM, r = %d:  ", r), join(pieces, "   "))
end

best_row(result) = result.rows[argmin([row.predict_err for row in result.rows])]

# ---------------------------------------------------------------- main
reference = burgers_data(t_train = T_TRAIN, t_end = T_END, integrator = :rk4)   # RK4, saved every 0.01
report("Burgers' ν = $NU, N = $N_POINTS; train t ≤ $T_TRAIN, predict to $T_END. ",
       "Recovery is the relative error of the learned [Â Ĥ] (QR, λ = 0) against the continuous Galerkin operators.")

# baseline: continuous-time OpInf on the RK4 data with projected exact derivatives (run_all.jl, Q5a)
report("\n== baseline: continuous time, RK4 data, projected exact derivatives (Q5a) ==")
report(@sprintf("%4s %11s %11s", "r", "train err", "pred err"))
baseline_lambda_grid = 10.0 .^ range(-12, 2, length = 57)
predict_idx_reference = (reference.train_idx[end] + 1):length(reference.ts)
baseline_rows = []
for r in R_VALUES
    U_train = reference.U[:, reference.train_idx]
    U_r = pod_basis(U_train, r)
    Q̂ = U_r' * U_train
    D = data_matrix(Q̂)
    R_exact = Matrix((U_r' * reference.dUdt[:, reference.train_idx])')
    λ, O, _ = select_lambda_stability(D, R_exact, Q̂, reference.ts, reference.train_idx, baseline_lambda_grid;
                                      integrate = integrate_rom_rk4)
    Q = integrate_selected_rom(λ, O, Q̂[:, 1], reference.ts; integrate = integrate_rom_rk4)
    train_err = rom_error(U_r, Q, reference.U, reference.train_idx)
    predict_err = rom_error(U_r, Q, reference.U, predict_idx_reference)
    report(@sprintf("%4d %11.2e %11.2e", r, train_err, predict_err))
    push!(baseline_rows, (; r, train_err, predict_err))
end

results = [
    run_integrator("forward Euler", 4e-4),
    run_integrator("backward Euler", 0.01),
    run_integrator("implicit midpoint", 0.01),
    run_integrator("implicit midpoint", 0.005),
    run_integrator("implicit midpoint", 0.02),
    run_integrator("backward Euler", 0.005),
]

report("\n== FOM accuracy against the RK4 reference (relative Frobenius over shared times) ==")
for result in results
    report(@sprintf("  %-18s Δt = %-7g %.2e", result.name, result.dt, fom_error_vs_reference(result.trajectory, reference)))
end

report("\n== energy: ‖x‖ of FOM and lifted ROM ==")
for result in results
    report("$(result.name), Δt = $(result.dt)")
    energy_report(result, 6)
end

report("\n== summary: best prediction error (r) ==")
baseline_best = baseline_rows[argmin([row.predict_err for row in baseline_rows])]
report(@sprintf("  %-34s %.2e (r = %d)", "continuous, RK4 data (baseline)", baseline_best.predict_err, baseline_best.r))
for result in results
    best = best_row(result)
    report(@sprintf("  %-34s %.2e (r = %d)", "$(result.name), Δt = $(result.dt)", best.predict_err, best.r))
end
close(LOG)
