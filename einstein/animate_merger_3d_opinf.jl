# Three-panel 3D animation: the true SXS:BBH:0305 wave (left), the linear OpInf prediction (middle)
# and the quadratic OpInf prediction (right), all with discrete-time OpInf as in opinf_sxs.jl.
#
# No single OpInf model covers the whole signal, so each OpInf panel switches models at
# t_peak + 20 M, using the same experiments as opinf_sxs.jl:
#   until t_peak + 20 M:  ROMs (r = 6) trained on the inspiral, t ∈ [3300, 3500] M, then run on
#                         through merger, which neither can reproduce: the linear one drifts out
#                         of phase, the quadratic one tracks the chirp longer but blows up;
#   from  t_peak + 20 M:  ROMs trained on the ringdown, t_peak + [20, 50] M (linear r = 20,
#                         quadratic r = 8), started from the true state at t_peak + 20.
# Before 3300 M (where the inspiral ROMs start) the OpInf panels show the true data. Once a ROM
# diverges (non-finite, or 50 % larger than the true state at the same time) it is drawn as no wave
# at all (a flat plane), and the caption says when it diverged.
# OpInf models only the wave, so every panel draws the simulation's black holes for reference.
# See animate_merger_3d.jl for how the wave surface is drawn.
#
# Writes einstein/output/merger_3d_opinf.mp4.
# Run:  julia einstein/animate_merger_3d_opinf.jl [number of worker processes, default 6]

include("animate_merger_3d.jl")   # wave surface, black holes, draw_frame, crop settings

const INSPIRAL_TRAIN = (3300.0, 3500.0)
const INSPIRAL_R = 6
const RINGDOWN_TRAIN_AFTER_PEAK = (20.0, 50.0)
const RINGDOWN_R = (linear = 20, quadratic = 8)
const COMPARE_UNTIL_AFTER_PEAK = 80.0
const PANEL_WIDTH = 694                 # each cropped panel is scaled to this width (3 panels = 2082 px, even for H.264)

time_window(t_start, t_end) = findall(t_start .<= t .<= t_end)

# OpInf steps 2–6: fit a ROM on train_idx and predict to t_stop
"""
Fit an OpInf ROM on `train_idx` (λ chosen from the training window only, as in opinf_sxs.jl)
and step it from the first training snapshot to `t_stop`.
Returns the time indices covered and the ROM's full-state prediction there.
"""
function rom_prediction(train_idx, r, quadratic, t_stop)
    V = svd(X[:, train_idx]).U[:, 1:r]
    λ = choose_lambda(V, X, train_idx, r, quadratic, LAMBDA_GRID)
    O = fit_operators(V, X, train_idx, quadratic, λ)
    covered = train_idx[1]:findlast(t .<= t_stop)
    max_norm = 10 * maximum(norm.(eachcol(X)))
    X_rom = V * iterate_rom(rom_step(O, r, quadratic), V' * X[:, train_idx[1]], length(covered) - 1; max_norm)
    return covered, X_rom
end

const DIVERGENCE_FACTOR = 1.5   # a ROM state this many times larger than the truth counts as diverged

"""
Replace a ROM prediction by zeros (no wave) from the first state that is non-finite or more than
DIVERGENCE_FACTOR times the norm of the true state at the same time. Returns the time it diverged
(Inf if it never did).
"""
function zero_after_divergence!(X_rom, covered)
    diverged(k) = !all(isfinite, X_rom[:, k]) || norm(X_rom[:, k]) > DIVERGENCE_FACTOR * norm(X[:, covered[k]])
    blow_up_column = findfirst(diverged, axes(X_rom, 2))
    if blow_up_column === nothing
        return Inf
    end
    X_rom[:, blow_up_column:end] .= 0
    return t[covered[blow_up_column]]
end

X = load_sxs().X
t_switch = t_peak + RINGDOWN_TRAIN_AFTER_PEAK[1]
t_compare_end = t_peak + COMPARE_UNTIL_AFTER_PEAK
inspiral_train = time_window(INSPIRAL_TRAIN...)
ringdown_train = time_window((t_peak .+ RINGDOWN_TRAIN_AFTER_PEAK)...)

"""
One OpInf panel: the model's version of the whole history (true data before the inspiral ROM
starts, then the inspiral ROM, then the ringdown ROM; same layout as X), its modes for drawing,
and when each of its ROMs blew up.
"""
function opinf_history(quadratic)
    ringdown_r = quadratic ? RINGDOWN_R.quadratic : RINGDOWN_R.linear
    inspiral_covered, inspiral_X = rom_prediction(inspiral_train, INSPIRAL_R, quadratic, t_switch)
    ringdown_covered, ringdown_X = rom_prediction(ringdown_train, ringdown_r, quadratic, t_compare_end)
    inspiral_blow_up = zero_after_divergence!(inspiral_X, inspiral_covered)
    ringdown_blow_up = zero_after_divergence!(ringdown_X, ringdown_covered)
    X_model = copy(X)
    X_model[:, inspiral_covered] = inspiral_X
    X_model[:, ringdown_covered] = ringdown_X
    return (; quadratic, ringdown_r, X_model, modes = complex_modes(X_model), inspiral_blow_up, ringdown_blow_up)
end

linear_panel = opinf_history(false)
quadratic_panel = opinf_history(true)

comparison_frames = frames_by_phase(t, h22, INSPIRAL_TRAIN[1], t_compare_end, PHASE_STEP)
comparison_clocks = t[comparison_frames]

"Short status of one OpInf panel at time index k: which ROM, training or prediction, its error or blow-up."
function panel_status(panel, k)
    τ = t[k]
    name = panel.quadratic ? "quadratic" : "linear"
    if τ < t_switch
        blow_up, in_training = panel.inspiral_blow_up, τ <= INSPIRAL_TRAIN[2]
    else
        blow_up, in_training = panel.ringdown_blow_up, τ <= t_peak + RINGDOWN_TRAIN_AFTER_PEAK[2]
    end
    if τ >= blow_up
        return @sprintf("%s: diverged at t - t_peak = %+.0f M", name, blow_up - t_peak)
    end
    error = norm(panel.X_model[:, k] - X[:, k]) / norm(X[:, k])
    window = in_training ? "training" : "prediction"
    return @sprintf("%s: %s, error %.0f %%", name, window, 100error)
end

"Which pair of ROMs is active at time τ, for the caption."
function active_models(τ)
    if τ < t_switch
        return "inspiral models (r = $INSPIRAL_R)"
    end
    return "ringdown models (linear r = $(RINGDOWN_R.linear), quadratic r = $(RINGDOWN_R.quadratic))"
end

"Crop the three panels, label them, put them side by side and add the caption, with ffmpeg."
function combine_panels(panel_pngs, labels, out_png, caption)
    caption_file = out_png * ".txt"
    write(caption_file, caption)
    crop = "crop=$(CROP.w):$(CROP.h):$(CROP.x):$(CROP.y),scale=$(PANEL_WIDTH):-2"
    label(text) = "drawtext=text='$text':fontcolor=white:fontsize=24:x=(w-text_w)/2:y=h-40"
    filter = join(["[$(i-1)]$crop,$(label(labels[i]))[p$i]" for i in 1:3], ";") * ";" *
             "[p1][p2][p3]hstack=inputs=3,pad=iw:ih+80:0:80," *
             "drawtext=textfile=$(caption_file):fontcolor=white:fontsize=20:line_spacing=6:x=16:y=10:expansion=none"
    inputs = reduce(vcat, [["-i", png] for png in panel_pngs])
    run(`ffmpeg -y -v error $inputs -filter_complex $filter $out_png`)
end

"Render comparison frames worker_id, worker_id + n_workers, ... into `frame_dir`."
function render_comparison_frames(worker_id, n_workers, frame_dir)
    panel_pngs = [joinpath(frame_dir, "$(name)_worker$(worker_id).png") for name in ("true", "linear", "quadratic")]
    labels = ["True (SXS simulation)", "OpInf linear", "OpInf quadratic"]
    n_frames = length(comparison_clocks)
    for frame_number in worker_id:n_workers:n_frames
        k = comparison_frames[frame_number]
        clock = t[k]
        savefig(draw_frame(clock, frame_number, n_frames), panel_pngs[1])
        savefig(draw_frame(clock, frame_number, n_frames; modes = linear_panel.modes), panel_pngs[2])
        savefig(draw_frame(clock, frame_number, n_frames; modes = quadratic_panel.modes), panel_pngs[3])
        caption = @sprintf("t - t_peak = %+6.1f M    %s    OpInf: %s\n", clock - t_peak, stage_at(clock), active_models(clock)) *
                  panel_status(linear_panel, k) * "     |     " * panel_status(quadratic_panel, k) *
                  "     (black holes from the simulation in every panel)"
        combine_panels(panel_pngs, labels, joinpath(frame_dir, @sprintf("frame_%04d.png", frame_number)), caption)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) == 4 && ARGS[1] == "--worker"
        render_comparison_frames(parse(Int, ARGS[2]), parse(Int, ARGS[3]), ARGS[4])
    else
        n_workers = isempty(ARGS) ? 6 : parse(Int, ARGS[1])
        println("Rendering $(length(comparison_clocks)) three-panel frames with $n_workers processes, ",
                "t − t_peak ∈ [$(comparison_clocks[1] - t_peak), $(comparison_clocks[end] - t_peak)] M; ",
                "OpInf switches models at t_peak + $(RINGDOWN_TRAIN_AFTER_PEAK[1]) M")
        for panel in (linear_panel, quadratic_panel)
            println("  ", panel.quadratic ? "quadratic" : "linear", ": inspiral ROM diverged at t − t_peak = ",
                    panel.inspiral_blow_up - t_peak, " M; ringdown ROM at ", panel.ringdown_blow_up - t_peak, " M")
        end
        frame_dir = mktempdir()
        julia = Base.julia_cmd()
        workers = [run(`$julia $(@__FILE__) --worker $id $n_workers $frame_dir`; wait = false) for id in 1:n_workers]
        foreach(wait, workers)
        video = joinpath(OUTDIR, "merger_3d_opinf.mp4")
        run(`ffmpeg -y -v error -framerate $VIDEO_FPS -i $(joinpath(frame_dir, "frame_%04d.png"))
                 -c:v libx264 -pix_fmt yuv420p -crf 20 $video`)
        rm(frame_dir; recursive = true)
        println("  → merger_3d_opinf.mp4 ($(round(length(comparison_clocks) / VIDEO_FPS, digits = 1)) s at $VIDEO_FPS fps)")
    end
end
