# Export the inspiral waveforms for the presentation slide (presentation/OpInf/opinf_heat.py).
#
# Fits the same discrete-time linear and quadratic r = 6 OpInf ROMs as the inspiral experiment in opinf_sxs.jl
# (train on [3300, 3500] M, predict to 3600 M, λ chosen from the training window) and writes, for
# every time in the window: the true Re h22, both ROMs' Re h22, and both ROMs' relative error over
# all 140 state components.
#
# Run:  julia einstein/export_inspiral_slide_data.jl
# Writes presentation/OpInf/assets/einstein/inspiral_r6.csv

include("opinf_sxs.jl")   # load_sxs, run_experiment, relative_error_per_time

const OUTPUT_FILE = joinpath(HERE, "..", "presentation", "OpInf", "assets", "einstein", "inspiral_r6.csv")
const R_SLIDE = 6

t, X, _, ell, m = load_sxs()
n_modes = length(ell)
row_h22 = findfirst((ell .== 2) .& (m .== 2))
time_window(t_start, t_end) = findall(t_start .<= t .<= t_end)
train_idx   = time_window(3300, 3500)
predict_idx = time_window(3500.5, 3600)
window_idx  = train_idx[1]:predict_idx[end]

linear_rom    = only(run_experiment("Inspiral", t, X, train_idx, predict_idx, [R_SLIDE], false))
quadratic_rom = only(run_experiment("Inspiral", t, X, train_idx, predict_idx, [R_SLIDE], true))

linear_error    = relative_error_per_time(linear_rom.X_rom, X[:, window_idx])
quadratic_error = relative_error_per_time(quadratic_rom.X_rom, X[:, window_idx])

open(OUTPUT_FILE, "w") do io
    println(io, "# Inspiral of SXS:BBH:0305, OpInf r = $R_SLIDE; training ends at t = $(t[train_idx[end]]) M")
    println(io, "# columns: t (M), Re h22 true, Re h22 linear ROM, Re h22 quadratic ROM, ",
            "relative error linear, relative error quadratic (over all $(2n_modes) state components)")
    for (k, time_idx) in enumerate(window_idx)
        println(io, join((t[time_idx], X[row_h22, time_idx], linear_rom.X_rom[row_h22, k],
                          quadratic_rom.X_rom[row_h22, k], linear_error[k], quadratic_error[k]), ","))
    end
end
println("wrote $OUTPUT_FILE ($(length(window_idx)) rows); prediction errors: linear ",
        round(linear_rom.predict_err, sigdigits = 3), ", quadratic ", round(quadratic_rom.predict_err, sigdigits = 3))
