# How far beyond its training window can an OpInf ROM of Burgers' equation predict?
# The same comparisons as heat_flow/compare.ipynb, for the Burgers' setup in burgers_fd.jl.
#
# Like the heat-flow study, every ROM is trained on t ∈ [0, 1] and then run forward from the last
# training snapshot for an "extension" of 0.5 to 10 times the training window; the error is
# measured against the full-order model over that extension. Writes to burgers/output/:
#   compare_dt_extension.png  error vs snapshot spacing dt and extension length (r = 15)
#   compare_r_extension.png   error vs r and extension length: whole extension, and its last time
#   compare_r.mp4             full model vs ROMs with r = 3, 10, 15, 25
#
# Differences from the heat-flow study, because Burgers' equation is nonlinear:
#   - the ROM is quadratic, (q̂_(k+1) - q̂_k)/dt = Â m̂_k + Ĥ c(m̂_k) with m̂_k the midpoint, the
#     implicit-midpoint step relation of the full model (which is stepped once per snapshot, so
#     dt is both the snapshot spacing and the FOM time step, as in the heat-flow study);
#   - with one trajectory the quadratic least-squares problem is badly conditioned (κ(D) ~ 1e24 at
#     r = 15), so λ is chosen by the stability criterion of analysis/common.jl, from training
#     data only. ROMs that blow up are shown in gray.
#
# Run:  julia burgers/compare.jl     (≈ a few minutes)
#
# Comments of the form "OpInf step N" refer to the steps listed at the top of analysis/common.jl.

include(joinpath(@__DIR__, "..", "analysis", "common.jl"))   # OpInf pieces, solve_burgers

const OUTPUT_DIR = joinpath(@__DIR__, "output")
const TRAIN_TIME = 1.0                                   # training window [0, TRAIN_TIME]
const EXTENSION_FACTORS = range(0.5, 10, length = 20)    # extension length / training window
const MAX_EXTENSION = TRAIN_TIME * maximum(EXTENSION_FACTORS)
const LAMBDA_GRID = 10.0 .^ range(-12, 2, length = 29)
# snapshot spacings that divide both 1 and 11, roughly log-spaced from 1e-3 to 5e-2
const SNAPSHOT_SPACINGS = 1 ./ [1000, 500, 250, 200, 125, 100, 50, 40, 25, 20]

"""
Full-order solution on [0, TRAIN_TIME + MAX_EXTENSION] with snapshots every `snapshot_spacing`,
split into the training snapshots and the extension (which starts at the last training snapshot).
"""
function burgers_snapshots(snapshot_spacing)
    # OpInf step 1: collect snapshots
    params = merge(default_params, (t_max = TRAIN_TIME + MAX_EXTENSION, save_dt = snapshot_spacing,
                                    make_plot = false, make_gif = false))
    solution = solve_burgers(params)
    n_train = round(Int, TRAIN_TIME / snapshot_spacing) + 1
    return (; xs = solution.xs, ts = solution.ts,
            U_train = solution.U[:, 1:n_train],
            U_extension = solution.U[:, n_train:end],
            t_extension = solution.ts[n_train:end])
end

"""
Fit a quadratic OpInf ROM of dimension r to the training snapshots and run it over the whole
extension, starting from the projected last training snapshot. Returns the ROM's full-state
prediction (all NaN if no λ gave a stable ROM; NaN from the time it blew up otherwise) and λ.
"""
function extension_prediction(snapshots, r)
    U_train = snapshots.U_train
    if size(U_train, 2) < r          # not enough snapshots for an r-dimensional POD basis
        return fill(NaN, size(snapshots.U_extension)), NaN
    end
    snapshot_spacing = snapshots.ts[2] - snapshots.ts[1]
    train_times = snapshots.ts[1:size(U_train, 2)]

    V = pod_basis(U_train, r)                                    # OpInf step 2
    Q̂ = V' * U_train                                             # OpInf step 3
    D, R = discrete_problem(Q̂, snapshot_spacing)                 # OpInf steps 3–4
    λ, O, _ = select_lambda_stability(D, R, Q̂, train_times,      # OpInf step 5
                                      eachindex(train_times), LAMBDA_GRID)
    if isnan(λ)
        return fill(NaN, size(snapshots.U_extension)), λ
    end
    Â, Ĥ = split_operators(O, r)
    max_abs = 10 * maximum(abs, Q̂)                               # blow-up guard
    Q_extension = integrate_rom(Â, Ĥ, V' * U_train[:, end],      # OpInf step 6
                                snapshots.t_extension; max_abs)
    return V * Q_extension, λ
end

"""
Relative error of the prediction over the first `extension_factor` training windows of the
extension (Jackson's `extension_error`): over all those times, or at the last one only.
NaN if the ROM blew up before then.
"""
function extension_error(prediction, truth, snapshot_spacing, extension_factor; last_time_only = false)
    n_steps = round(Int, extension_factor * TRAIN_TIME / snapshot_spacing)
    columns = last_time_only ? (n_steps + 1:n_steps + 1) : (1:n_steps + 1)
    predicted = prediction[:, columns]
    if any(isnan, predicted)
        return NaN
    end
    return norm(predicted - truth[:, columns]) / norm(truth[:, columns])
end

"Heatmap of log₁₀ of a relative-error matrix; NaN (ROM blew up) shows as gray."
function log_error_heatmap(xs, ys, errors; kwargs...)
    return heatmap(xs, ys, log10.(errors); c = :viridis, clims = (-3.5, 0.5),
                   colorbar_title = "log₁₀ relative error", background_color_inside = :gray60,
                   kwargs...)
end

mkpath(OUTPUT_DIR)

# ---------------------------------------------------------------- 1. error vs dt and extension
println("1/3 error vs snapshot spacing and extension length (r = 15)")
errors_dt = fill(NaN, length(SNAPSHOT_SPACINGS), length(EXTENSION_FACTORS))
for (i, snapshot_spacing) in enumerate(SNAPSHOT_SPACINGS)
    snapshots = burgers_snapshots(snapshot_spacing)
    prediction, λ = extension_prediction(snapshots, 15)
    for (j, factor) in enumerate(EXTENSION_FACTORS)
        errors_dt[i, j] = extension_error(prediction, snapshots.U_extension, snapshot_spacing, factor)
    end
    @printf("  dt = %.4f  (%4d training snapshots)  λ = %.1e  error after 1, 10 windows: %.2e, %.2e\n",
            snapshot_spacing, size(snapshots.U_train, 2), λ, errors_dt[i, 2], errors_dt[i, end])
end
plt = log_error_heatmap(EXTENSION_FACTORS, SNAPSHOT_SPACINGS, errors_dt; yscale = :log10,
                        xlabel = "extension length (multiples of the training window)",
                        ylabel = "snapshot spacing dt",
                        title = "Burgers OpInf (r = 15): extension error", size = (750, 480))
# above this spacing there are fewer consecutive pairs than unknowns per row of O (underdetermined)
underdetermined_spacing = TRAIN_TIME / n_unknowns(15)
hline!(plt, [underdetermined_spacing]; c = :white, ls = :dash, lw = 2,
       label = "above: fewer snapshots than unknowns", legend = :bottomleft,
       legend_background_color = :gray25, legend_font_color = :white)
savefig(plt, joinpath(OUTPUT_DIR, "compare_dt_extension.png"))
println("  → compare_dt_extension.png")

# ---------------------------------------------------------------- 2. error vs r and extension
const R_VALUES = 2:2:30
const FIXED_SPACING = 0.002          # 500 training pairs: enough rows for r = 30 (495 unknowns)
println("2/3 error vs r and extension length (dt = $FIXED_SPACING)")
snapshots = burgers_snapshots(FIXED_SPACING)
errors_r_window = fill(NaN, length(R_VALUES), length(EXTENSION_FACTORS))
errors_r_last = fill(NaN, length(R_VALUES), length(EXTENSION_FACTORS))
predictions_by_r = Dict{Int, Matrix{Float64}}()
for (i, r) in enumerate(R_VALUES)
    prediction, λ = extension_prediction(snapshots, r)
    predictions_by_r[r] = prediction
    for (j, factor) in enumerate(EXTENSION_FACTORS)
        errors_r_window[i, j] = extension_error(prediction, snapshots.U_extension, FIXED_SPACING, factor)
        errors_r_last[i, j] = extension_error(prediction, snapshots.U_extension, FIXED_SPACING, factor;
                                              last_time_only = true)
    end
    @printf("  r = %2d  λ = %.1e  error over 1, 10 windows: %.2e, %.2e\n",
            r, λ, errors_r_window[i, 2], errors_r_window[i, end])
end
window_panel = log_error_heatmap(EXTENSION_FACTORS, R_VALUES, errors_r_window;
                                 xlabel = "extension length (training windows)", ylabel = "r",
                                 title = "whole extension window")
last_time_panel = log_error_heatmap(EXTENSION_FACTORS, R_VALUES, errors_r_last;
                                    xlabel = "extension length (training windows)", ylabel = "r",
                                    title = "last time of the extension only")
plt = plot(window_panel, last_time_panel; layout = (1, 2), size = (1200, 480), margin = 5Plots.mm,
           plot_title = "Burgers OpInf (dt = $FIXED_SPACING): error vs r and extension length")
savefig(plt, joinpath(OUTPUT_DIR, "compare_r_extension.png"))
println("  → compare_r_extension.png")

# ---------------------------------------------------------------- 3. animation: FOM vs ROMs
println("3/3 compare_r.mp4")
animation_r_values = (3, 10, 15, 25)
for r in animation_r_values
    if !haskey(predictions_by_r, r)
        predictions_by_r[r] = first(extension_prediction(snapshots, r))
    end
end
# training window (identical for all: the FOM data) followed by each model's extension
full_truth = hcat(snapshots.U_train, snapshots.U_extension[:, 2:end])
full_rom(r) = hcat(snapshots.U_train, predictions_by_r[r][:, 2:end])
all_times = vcat(snapshots.ts[1:size(snapshots.U_train, 2)], snapshots.t_extension[2:end])
frame_stride = 25                    # every 25th snapshot: 0.05 time units per frame
u_low, u_high = extrema(full_truth)
padding = 0.1 * (u_high - u_low)

animation = @animate for k in 1:frame_stride:length(all_times)
    phase = all_times[k] <= TRAIN_TIME ? "training window" : "extension"
    plt = plot(snapshots.xs, full_truth[:, k]; c = :black, lw = 3, label = "full model",
               xlabel = "x", ylabel = "u", ylims = (u_low - padding, u_high + padding),
               title = @sprintf("Burgers: full model vs OpInf ROMs,  t = %.2f  (%s)", all_times[k], phase))
    for r in animation_r_values
        # with one trajectory, regularization makes the r ≥ 10 ROMs (nearly) identical
        label = r >= 10 ? "ROM r = $r (r ≥ 10 overlap)" : "ROM r = $r"
        plot!(plt, snapshots.xs, full_rom(r)[:, k]; lw = 1.5, ls = :dash, label)
    end
    plt
end
mp4(animation, joinpath(OUTPUT_DIR, "compare_r.mp4"); fps = 20)
println("  → compare_r.mp4")
