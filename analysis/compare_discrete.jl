# Continuous-time vs discrete-time OpInf on Burgers' equation (the setup of run_all.jl).
#
# Continuous time (as in run_all.jl, Q5a): fit dq̂/dt = Â q̂ + Ĥ c(q̂) to (a) projected exact FOM
# derivatives or (b) finite differences of the reduced snapshots, then integrate with RK4.
# Discrete time: fit q̂_(k+1) = Â q̂_k + Ĥ c(q̂_k) to the next reduced snapshot, then iterate the map
# directly at the snapshot spacing. No time derivatives are needed, but the true map from one
# snapshot to the next (many RK4 substeps of a quadratic ODE) is not exactly quadratic, so the
# discrete model is only approximate and should get worse as the snapshot spacing grows.
#
# λ is chosen for both by the same stability criterion (select_lambda_stability's rule: among λ
# whose ROM stays finite and within 1.5·max|q̂_train| over the whole time span, take the smallest
# reduced training error), using training data only.
#
# Run:  julia analysis/compare_discrete.jl        Writes output/compare_discrete_log.txt
#
# Comments of the form "OpInf step N" refer to the steps listed at the top of common.jl.

include(joinpath(@__DIR__, "common.jl"))

const COMPARE_LOG = open(joinpath(FIGDIR, "compare_discrete_log.txt"), "w")
const R_VALUES = 2:2:18
const LAMBDA_GRID = 10.0 .^ range(-12, 2, length = 57)       # as in run_all.jl
const SPACING_STRIDES = (1, 2, 5)                            # snapshot spacing 0.01, 0.02, 0.05

"Print to the terminal and to compare_discrete_log.txt."
function report(parts...)
    println(parts...)
    println(COMPARE_LOG, parts...)
    flush(COMPARE_LOG)
end

# ---------------------------------------------------------------- discrete-time OpInf pieces
# OpInf step 6 (discrete time): iterate the learned map
"""
Iterate q̂_(k+1) = Â q̂_k + Ĥ c(q̂_k) for `n_steps` steps from `q0`. Stops (remaining columns NaN)
if the state is non-finite or exceeds `max_abs` in max-norm, like integrate_rom.
"""
function iterate_discrete_rom(Â, Ĥ, q0, n_steps; max_abs = Inf)
    Q = fill(NaN, length(q0), n_steps + 1)
    q = copy(q0)
    Q[:, 1] .= q
    for k in 1:n_steps
        q = Â * q + Ĥ * compact_kron(q)
        blew_up = !all(isfinite, q) || maximum(abs, q) > max_abs
        if blew_up
            return Q
        end
        Q[:, k+1] .= q
    end
    return Q
end

# OpInf step 5 (discrete time): the stability criterion of select_lambda_stability, with the map
# iterated instead of integrated
"""
Among λ whose discrete ROM stays finite and within `growth`·max|Q̂| for `n_steps` steps, pick the
one with the smallest reduced-state error on the training snapshots. Returns (λ, O); λ = NaN if
no candidate is stable.
"""
function select_lambda_discrete(D, R, Q̂, n_steps, λ_grid; growth = 1.5)
    r = size(Q̂, 1)
    svd_D = svd(D)
    max_abs = growth * maximum(abs, Q̂)
    n_train = size(Q̂, 2)
    best_λ, best_O, best_err = NaN, fill(NaN, r, n_unknowns(r)), Inf
    for λ in λ_grid
        O = solve_svd(D, R, λ; svd_D)
        Q = iterate_discrete_rom(split_operators(O, r)..., Q̂[:, 1], n_steps; max_abs)
        if any(isnan, Q)          # blew up or left the bound: not a candidate
            continue
        end
        train_err = norm(Q[:, 1:n_train] - Q̂) / norm(Q̂)
        if train_err < best_err
            best_λ, best_O, best_err = λ, O, train_err
        end
    end
    return best_λ, best_O
end

# ---------------------------------------------------------------- data
data = burgers_data(integrator = :rk4)                        # OpInf step 1 (RK4 data, as before the switch)
(; ts, U, dUdt, train_idx) = data
dt = ts[2] - ts[1]
predict_idx = (train_idx[end]+1):length(ts)                   # as in run_all.jl
report("Continuous-time vs discrete-time OpInf, Burgers ν = $(data.ν), N = $(size(U, 1)), ",
       "train t ≤ $(data.t_train) ($(length(train_idx)) snapshots), predict to t = $(ts[end])")
report("Errors: lifted ROM vs FOM, relative Frobenius (rom_error); Inf = no stable λ or blew up.\n")

# ---------------------------------------------------------------- 1. same snapshot spacing (0.01)
report("== Snapshot spacing 0.01: continuous (exact derivatives, FD derivatives) vs discrete ==")
report(@sprintf("%4s | %9s %10s %10s | %9s %10s %10s | %9s %10s %10s", "r",
                "λ exact", "train", "predict", "λ FD", "train", "predict", "λ disc", "train", "predict"))
summary = Dict(key => (Inf, 0) for key in (:exact, :fd, :disc))
U_train = U[:, train_idx]
for r in R_VALUES
    if n_unknowns(r) >= length(train_idx) - 1                  # underdetermined for the discrete fit
        continue
    end
    V = pod_basis(U_train, r)                                  # OpInf step 2
    Q̂ = V' * U_train                                           # OpInf step 3
    D = data_matrix(Q̂)                                         # OpInf step 4
    row = Any[r]
    for (key, R) in ((:exact, Matrix((V' * dUdt[:, train_idx])')), (:fd, Matrix(fd_time_derivative(Q̂, dt)')))
        λ, O, _ = select_lambda_stability(D, R, Q̂, ts, train_idx, LAMBDA_GRID; integrate = integrate_rom_rk4)   # OpInf step 5
        Q = integrate_selected_rom(λ, O, Q̂[:, 1], ts; integrate = integrate_rom_rk4)                           # OpInf step 6
        train_err, predict_err = rom_error(V, Q, U, train_idx), rom_error(V, Q, U, predict_idx)
        push!(row, λ, train_err, predict_err)
        if predict_err < summary[key][1]
            summary[key] = (predict_err, r)
        end
    end
    # discrete time: rows q̂_k, targets q̂_(k+1)
    λ, O = select_lambda_discrete(data_matrix(Q̂[:, 1:end-1]), Matrix(Q̂[:, 2:end]'), Q̂, length(ts) - 1, LAMBDA_GRID)
    Q = isnan(λ) ? fill(NaN, r, length(ts)) : iterate_discrete_rom(split_operators(O, r)..., Q̂[:, 1], length(ts) - 1)
    train_err, predict_err = rom_error(V, Q, U, train_idx), rom_error(V, Q, U, predict_idx)
    push!(row, λ, train_err, predict_err)
    if predict_err < summary[:disc][1]
        summary[:disc] = (predict_err, r)
    end
    report(@sprintf("%4d | %9.1e %10.2e %10.2e | %9.1e %10.2e %10.2e | %9.1e %10.2e %10.2e", row...))
end

# ---------------------------------------------------------------- 2. coarser snapshot spacing
report("\n== Effect of the snapshot spacing: discrete vs continuous with FD derivatives (both non-intrusive) ==")
report(@sprintf("%8s %4s %8s | %9s %10s %10s | %9s %10s %10s", "spacing", "r", "snaps", "λ FD", "train", "predict",
                "λ disc", "train", "predict"))
for stride in SPACING_STRIDES
    sub_ts_idx = 1:stride:length(ts)                           # every stride-th snapshot, 0 to 4
    sub_ts = ts[sub_ts_idx]
    sub_U = U[:, sub_ts_idx]
    sub_train = findall(t -> t <= data.t_train + 1e-12, sub_ts)
    sub_predict = (sub_train[end]+1):length(sub_ts)
    sub_U_train = sub_U[:, sub_train]
    spacing = sub_ts[2] - sub_ts[1]
    for r in R_VALUES
        if n_unknowns(r) >= length(sub_train) - 1
            continue
        end
        V = pod_basis(sub_U_train, r)
        Q̂ = V' * sub_U_train
        λ_fd, O_fd, _ = select_lambda_stability(data_matrix(Q̂), Matrix(fd_time_derivative(Q̂, spacing)'),
                                                Q̂, sub_ts, sub_train, LAMBDA_GRID; integrate = integrate_rom_rk4)
        Q_fd = integrate_selected_rom(λ_fd, O_fd, Q̂[:, 1], sub_ts; integrate = integrate_rom_rk4)
        λ_disc, O_disc = select_lambda_discrete(data_matrix(Q̂[:, 1:end-1]), Matrix(Q̂[:, 2:end]'), Q̂,
                                                length(sub_ts) - 1, LAMBDA_GRID)
        Q_disc = isnan(λ_disc) ? fill(NaN, r, length(sub_ts)) :
                 iterate_discrete_rom(split_operators(O_disc, r)..., Q̂[:, 1], length(sub_ts) - 1)
        report(@sprintf("%8.2f %4d %8d | %9.1e %10.2e %10.2e | %9.1e %10.2e %10.2e", spacing, r, length(sub_train),
                        λ_fd, rom_error(V, Q_fd, sub_U, sub_train), rom_error(V, Q_fd, sub_U, sub_predict),
                        λ_disc, rom_error(V, Q_disc, sub_U, sub_train), rom_error(V, Q_disc, sub_U, sub_predict)))
    end
end

report("\n== Summary at spacing 0.01: best prediction error (and its r) ==")
for (key, label) in ((:exact, "continuous, exact derivatives"), (:fd, "continuous, FD derivatives"),
                     (:disc, "discrete time"))
    report(@sprintf("%-30s %10.2e (r = %d)", label, summary[key]...))
end
close(COMPARE_LOG)
