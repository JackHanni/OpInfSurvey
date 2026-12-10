# Continuous-time vs discrete-time OpInf on the SXS:BBH:0305 strain.
#
# Continuous time (as in opinf_sxs.jl): fit dx̂/dt = Â x̂ (+ Ĥ c(x̂)) to the time derivatives of the
# reduced snapshots, then integrate with RK4.
# Discrete time: fit x̂_(k+1) = Â x̂_k (+ Ĥ c(x̂_k)) to the next reduced snapshot, then iterate the map
# directly at the snapshot spacing Δt = 0.5 M. No time derivatives are needed.
#
# Both use the same POD basis, the same data-matrix rows, the same train/predict windows, and the same
# λ selection (fit on the first 75 % of the training window, keep the λ whose ROM best forecasts the
# last 25 %). For the ringdown, the eigenvalues μ of the discrete Â are converted to continuous-time
# rates with λ = log(μ) / Δt (principal branch) before comparing with the Kerr QNM.
#
# Run:  julia einstein/compare_discrete.jl        Writes output/compare_discrete_log.txt
#
# Comments of the form "OpInf step N" refer to the steps listed at the top of opinf_sxs.jl.

include("opinf_sxs.jl")   # load_sxs, data_matrix, solve_least_squares, choose_lambda, fit_operators, ...

# ---------------------------------------------------------------- continuous-time OpInf
# opinf_sxs.jl now fits discrete-time models; this comparison keeps its own copy of the
# continuous-time formulation (targets = time derivatives, ROM integrated with RK4).

"Right-hand side x̂ ↦ Â x̂ (+ Ĥ (x̂ ⊗ x̂)) of a learned model, with O = [Â Ĥ]."
function rom_rhs(O, r, quadratic)
    Â = O[:, 1:r]
    if !quadratic
        return x̂ -> Â * x̂
    end
    Ĥ = O[:, r+1:end]
    return x̂ -> Â * x̂ + Ĥ * compact_kron(x̂)
end

"RK4 from `x0` over `times`, `substeps` steps per interval; columns stay NaN after a blow-up."
function integrate_ode(rhs, x0, times; substeps = 5, max_norm = Inf)
    states = fill(NaN, length(x0), length(times))
    x = copy(x0)
    states[:, 1] = x
    for k in 2:length(times)
        dt = (times[k] - times[k-1]) / substeps
        for _ in 1:substeps
            k1 = rhs(x); k2 = rhs(x + dt/2*k1); k3 = rhs(x + dt/2*k2); k4 = rhs(x + dt*k3)
            x = x + dt/6*(k1 + 2k2 + 2k3 + k4)
        end
        blew_up = !all(isfinite, x) || norm(x) >= max_norm
        if blew_up
            return states
        end
        states[:, k] = x
    end
    return states
end

"Learn O = [Â Ĥ] of dx̂/dt = Â x̂ (+ Ĥ c(x̂)) from the snapshots in `snapshot_idx` and their time derivatives."
function continuous_fit_operators(V, X, dXdt, snapshot_idx, quadratic, λ)
    D = data_matrix(V' * X[:, snapshot_idx], quadratic)
    R = (V' * dXdt[:, snapshot_idx])'
    return solve_least_squares(D, R, λ)
end

"Choose λ for the continuous-time model from the training window only (fit on 75 %, forecast the last 25 %)."
function continuous_choose_lambda(V, X, dXdt, t, train_idx, r, quadratic, λ_grid)
    n_fit = round(Int, 0.75 * length(train_idx))
    fit_idx     = train_idx[1:n_fit]
    holdout_idx = train_idx[n_fit:end]
    max_norm = 10 * maximum(norm.(eachcol(V' * X[:, train_idx])))
    best_err, best_λ = Inf, λ_grid[1]
    for λ in λ_grid
        O = continuous_fit_operators(V, X, dXdt, fit_idx, quadratic, λ)
        reduced_rom = integrate_ode(rom_rhs(O, r, quadratic), V' * X[:, fit_idx[1]],
                                    t[fit_idx[1]:holdout_idx[end]]; max_norm)
        holdout_err = relative_error(V * reduced_rom[:, n_fit:end], X[:, holdout_idx])
        if holdout_err < best_err
            best_err, best_λ = holdout_err, λ
        end
    end
    return best_λ
end

const COMPARE_LOG = open(joinpath(OUTDIR, "compare_discrete_log.txt"), "w")

"Print to the terminal and to compare_discrete_log.txt."
function report(parts...)
    println(parts...)
    println(COMPARE_LOG, parts...)
    flush(COMPARE_LOG)
end

# ---------------------------------------------------------------- discrete-time OpInf pieces
# OpInf steps 3–5 (discrete time): project, build D from x̂_k and R from x̂_(k+1), solve for O
"Learn O = [Â Ĥ] of the map x̂_(k+1) = Â x̂_k (+ Ĥ c(x̂_k)) from the consecutive snapshots in `snapshot_idx`."
function fit_discrete_operators(V, X, snapshot_idx, quadratic, λ)
    reduced = V' * X[:, snapshot_idx]
    D = data_matrix(reduced[:, 1:end-1], quadratic)
    R = Matrix(reduced[:, 2:end]')
    return solve_least_squares(D, R, λ)
end

# OpInf step 6 (discrete time): iterate the learned map
"""
Iterate the learned map `n_steps` times from `x0`. Returns the states, one per column. If the state
blows up (non-finite or norm ≥ `max_norm`), the iteration stops and the remaining columns stay NaN.
"""
function iterate_map(step, x0, n_steps; max_norm = Inf)
    states = fill(NaN, length(x0), n_steps + 1)
    x = copy(x0)
    states[:, 1] = x
    for k in 1:n_steps
        x = step(x)
        blew_up = !all(isfinite, x) || norm(x) >= max_norm
        if blew_up
            return states
        end
        states[:, k+1] = x
    end
    return states
end

# OpInf step 5 (discrete time): choose λ, exactly as choose_lambda does for continuous time
"Choose λ for the discrete-time model from the training window only (fit on 75 %, forecast the last 25 %)."
function choose_lambda_discrete(V, X, train_idx, r, quadratic, λ_grid)
    n_fit = round(Int, 0.75 * length(train_idx))
    fit_idx     = train_idx[1:n_fit]
    holdout_idx = train_idx[n_fit:end]
    max_norm = 10 * maximum(norm.(eachcol(V' * X[:, train_idx])))

    best_err, best_λ = Inf, λ_grid[1]
    for λ in λ_grid
        O = fit_discrete_operators(V, X, fit_idx, quadratic, λ)
        n_steps = holdout_idx[end] - fit_idx[1]
        reduced_rom = iterate_map(rom_rhs(O, r, quadratic), V' * X[:, fit_idx[1]], n_steps; max_norm)
        # reduced_rom starts at the first training snapshot, so columns n_fit:end are holdout_idx
        holdout_err = relative_error(V * reduced_rom[:, n_fit:end], X[:, holdout_idx])
        if holdout_err < best_err
            best_err, best_λ = holdout_err, λ
        end
    end
    return best_λ
end

"Discrete-time eigenvalues μ of Â converted to continuous-time rates λ = log(μ) / Δt."
continuous_rates(O, r, dt) = log.(complex.(eigvals(O[:, 1:r]))) ./ dt

closest_to(values, target) = values[argmin(abs.(values .- target))]

# ---------------------------------------------------------------- one comparison
"""
For each r, fit the continuous-time model (as run_experiment does) and the discrete-time model on
`train_idx`, run both over the training and prediction windows, and return one record per r.
"""
function compare_models(name, t, X, dXdt, train_idx, predict_idx, r_values, quadratic)
    model = quadratic ? "quadratic" : "linear"
    report("\n== $name, $model model ==")
    report(@sprintf("%4s | %9s %10s %10s | %9s %10s %10s", "r", "λ cont", "train", "predict",
                    "λ disc", "train", "predict"))
    pod_modes = svd(X[:, train_idx]).U
    window_idx = train_idx[1]:predict_idx[end]
    n_train = length(train_idx)
    max_norm = 10 * maximum(norm.(eachcol(X[:, window_idx])))
    window_errors(X_rom) = (relative_error(X_rom[:, 1:n_train], X[:, train_idx]),
                            relative_error(X_rom[:, n_train:end], X[:, train_idx[end]:predict_idx[end]]))
    records = []
    for r in r_values
        if n_unknowns(r, quadratic) >= n_train - 1      # underdetermined for the discrete fit
            continue
        end
        V = pod_modes[:, 1:r]                                                    # OpInf step 2
        x0 = V' * X[:, train_idx[1]]

        λ_cont = continuous_choose_lambda(V, X, dXdt, t, train_idx, r, quadratic, LAMBDA_GRID)
        O_cont = continuous_fit_operators(V, X, dXdt, train_idx, quadratic, λ_cont)
        X_cont = V * integrate_ode(rom_rhs(O_cont, r, quadratic), x0, t[window_idx]; max_norm)
        train_cont, predict_cont = window_errors(X_cont)

        λ_disc = choose_lambda_discrete(V, X, train_idx, r, quadratic, LAMBDA_GRID)
        O_disc = fit_discrete_operators(V, X, train_idx, quadratic, λ_disc)
        X_disc = V * iterate_map(rom_rhs(O_disc, r, quadratic), x0, length(window_idx) - 1; max_norm)
        train_disc, predict_disc = window_errors(X_disc)

        report(@sprintf("%4d | %9.1e %10.2e %10.2e | %9.1e %10.2e %10.2e", r, λ_cont, train_cont, predict_cont,
                        λ_disc, train_disc, predict_disc))
        push!(records, (; r, O_cont, O_disc, predict_cont, predict_disc))
    end
    return records
end

best_record(records, key) = records[argmin([getproperty(record, key) for record in records])]

# ---------------------------------------------------------------- main
t, X, dXdt, ell, m = load_sxs()
dt = t[2] - t[1]
n_modes = length(ell)
row_h22 = findfirst((ell .== 2) .& (m .== 2))
t_peak = t[argmax(hypot.(X[row_h22, :], X[n_modes + row_h22, :]))]
time_window(t_start, t_end) = findall(t_start .<= t .<= t_end)
qnm = kerr_qnm_220()
report("Continuous-time vs discrete-time OpInf, SXS:BBH:0305, Δt = $dt M, t_peak = $t_peak M")
report("Errors: relative 2-norm over all $(2n_modes) components; 'predict' includes the last training snapshot, as in opinf_sxs.jl.")

ringdown_train   = time_window(t_peak + 20, t_peak + 50)
ringdown_predict = time_window(t_peak + 50.5, t_peak + 80)
ringdown_linear    = compare_models("Ringdown", t, X, dXdt, ringdown_train, ringdown_predict, 2:2:20, false)
ringdown_quadratic = compare_models("Ringdown", t, X, dXdt, ringdown_train, ringdown_predict, 2:2:8, true)

report("\nRingdown, linear model: learned eigenvalue closest to the Kerr QNM ($(round(qnm, digits = 4)))")
report(@sprintf("%4s | %22s %10s | %22s %10s", "r", "continuous", "rel diff", "discrete → log(μ)/Δt", "rel diff"))
for record in ringdown_linear
    eig_cont = closest_to(eigvals(record.O_cont[:, 1:record.r]), qnm)
    eig_disc = closest_to(continuous_rates(record.O_disc, record.r, dt), qnm)
    report(@sprintf("%4d | %10.4f %+.4fi %10.2e | %10.4f %+.4fi %10.2e", record.r,
                    real(eig_cont), imag(eig_cont), abs(eig_cont - qnm) / abs(qnm),
                    real(eig_disc), imag(eig_disc), abs(eig_disc - qnm) / abs(qnm)))
end

report("\nRingdown start-time sweep, linear model, 30 M training window: relative difference to the Kerr QNM")
report(@sprintf("%14s | %12s %12s | %12s %12s", "start − t_peak", "cont r = 2", "disc r = 2", "cont r = 16", "disc r = 16"))
for offset in 0:5:30
    train_idx = time_window(t_peak + offset, t_peak + offset + 30)
    pod_modes = svd(X[:, train_idx]).U
    differences = Float64[]
    for r in (2, 16)
        V = pod_modes[:, 1:r]
        λ_cont = continuous_choose_lambda(V, X, dXdt, t, train_idx, r, false, LAMBDA_GRID)
        eig_cont = closest_to(eigvals(continuous_fit_operators(V, X, dXdt, train_idx, false, λ_cont)[:, 1:r]), qnm)
        λ_disc = choose_lambda_discrete(V, X, train_idx, r, false, LAMBDA_GRID)
        eig_disc = closest_to(continuous_rates(fit_discrete_operators(V, X, train_idx, false, λ_disc), r, dt), qnm)
        push!(differences, abs(eig_cont - qnm) / abs(qnm), abs(eig_disc - qnm) / abs(qnm))
    end
    report(@sprintf("%14d | %12.2e %12.2e | %12.2e %12.2e", offset, differences...))
end

inspiral_train   = time_window(3300, 3500)
inspiral_predict = time_window(3500.5, 3600)
inspiral_linear    = compare_models("Inspiral", t, X, dXdt, inspiral_train, inspiral_predict, 2:2:12, false)
inspiral_quadratic = compare_models("Inspiral", t, X, dXdt, inspiral_train, inspiral_predict, 2:2:10, true)

report("\n== Summary: best prediction error (and its r) ==")
report(@sprintf("%-22s | %18s | %18s", "experiment", "continuous", "discrete"))
for (label, records) in (("ringdown, linear", ringdown_linear), ("ringdown, quadratic", ringdown_quadratic),
                         ("inspiral, linear", inspiral_linear), ("inspiral, quadratic", inspiral_quadratic))
    best_cont = best_record(records, :predict_cont)
    best_disc = best_record(records, :predict_disc)
    report(@sprintf("%-22s | %10.2e (r = %2d) | %10.2e (r = %2d)", label,
                    best_cont.predict_cont, best_cont.r, best_disc.predict_disc, best_disc.r))
end
close(COMPARE_LOG)
