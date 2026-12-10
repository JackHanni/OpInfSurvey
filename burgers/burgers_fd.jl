# 1D viscous Burgers' equation, hand-written finite differences
#
#   u_t + u u_x = ν u_xx,   x ∈ [x_min, x_max],  t ∈ [0, t_max]
#   u(x, 0) = u0(x),   u(x_min, t) = uL,   u(x_max, t) = uR
#
# Space: 2nd-order centered differences.  Time: implicit midpoint, one step per snapshot, so
# that consecutive snapshots satisfy (x_(k+1) - x_k)/Δt = f((x_k + x_(k+1))/2) exactly and the
# discrete-time OpInf fit can match the step relation exactly. Explicit RK4 (CFL-limited substeps)
# is kept as `integrator = :rk4` for the continuous-time comparison scripts.
# Change the problem by editing `default_params` below, or from another script:
#
#   include("burgers_fd.jl")
#   out = run_burgers(merge(default_params, (ν = 0.01, N = 401, name = "nu0p01")))
#
# Run directly with:  julia burgers_fd.jl

using JLD2, Plots, LinearAlgebra

# ------------------------------------------------------------------ parameters
const default_params = (
    ν       = 0.02,                 # viscosity
    x_min   = 0.0,
    x_max   = 1.0,
    N       = 201,                  # grid points incl. boundaries (keep N ≳ 1/ν)
    t_max   = 2.0,                  # final time
    save_dt = 0.01,                 # snapshot spacing
    u0      = x -> sin(π * x),      # initial condition
    uL      = 0.0,                  # Dirichlet BC at x_min
    uR      = 0.0,                  # Dirichlet BC at x_max
    integrator = :implicit_midpoint, # :implicit_midpoint (step = save_dt) or :rk4 (CFL-limited substeps)
    cfl     = 0.4,                  # RK4 only: safety factor on the explicit time-step limit
    outdir  = joinpath(@__DIR__, "output"),   # where outputs go
    name    = "burgers",            # output file prefix
    make_plot = true,
    make_gif  = true,
    gif_fps   = 30,
)

# ------------------------------------------------------------------ spatial operator
# OpInf step 1 (full-order model); also gives the exact time derivatives used in step 3
"""
    burgers_rhs!(du, u, ν, dx)

Semi-discrete right-hand side du/dt at interior nodes. Boundary conditions are
Dirichlet, so du = 0 there.
"""
function burgers_rhs!(du, u, ν, dx)
    n_points = length(u)
    du[1] = 0.0
    du[n_points] = 0.0
    @inbounds for i in 2:n_points-1
        advection = u[i] * (u[i+1] - u[i-1]) / (2dx)
        diffusion = ν * (u[i+1] - 2u[i] + u[i-1]) / dx^2
        du[i] = -advection + diffusion
    end
    return du
end

"""
    burgers_jacobian(u, ν, dx)

Jacobian of the semi-discrete right-hand side at u: tridiagonal, boundary rows zero.
"""
function burgers_jacobian(u, ν, dx)
    n_points = length(u)
    lower = zeros(n_points - 1)      # entry (i, i-1)
    diagonal = zeros(n_points)
    upper = zeros(n_points - 1)      # entry (i, i+1)
    for i in 2:n_points-1
        diagonal[i] = -2ν / dx^2 - (u[i+1] - u[i-1]) / (2dx)
        upper[i] = ν / dx^2 - u[i] / (2dx)
        lower[i-1] = ν / dx^2 + u[i] / (2dx)
    end
    return Tridiagonal(lower, diagonal, upper)
end

# ------------------------------------------------------------------ time integration
# Used in OpInf step 1 (full-order model) and step 6 (integrating the ROM)
"Solve G(y) = 0 by Newton's method from y0; `jacobian_of_G(y)` gives dG/dy."
function newton(G, jacobian_of_G, y0; tolerance = 1e-13, max_iterations = 30)
    y = copy(y0)
    for _ in 1:max_iterations
        residual = G(y)
        if norm(residual) <= tolerance * (1 + norm(y))
            return y
        end
        y = y - jacobian_of_G(y) \ residual
        if !all(isfinite, y)
            return y
        end
    end
    return y
end

"""
    implicit_midpoint_step(x, dt, f, jacobian)

One implicit-midpoint step of dx/dt = f(x): the y with (y - x)/dt = f((x + y)/2), by Newton
from a forward-Euler guess. `jacobian(z)` is the Jacobian of f at z. The method is A-stable and
conserves quadratic invariants, and keeps the step relation quadratic in the midpoint.
"""
function implicit_midpoint_step(x, dt, f, jacobian)
    G(y) = y - x - dt * f((x + y) / 2)
    jacobian_of_G(y) = I - (dt / 2) * jacobian((x + y) / 2)
    return newton(G, jacobian_of_G, x + dt * f(x))
end

"""
    rk4_step!(u, dt, rhs!, k1, k2, k3, k4, stage)

One classical RK4 step of du/dt = rhs!(du, u), updating `u` in place. `k1`–`k4` and `stage`
are preallocated work arrays the size of `u`, so the step does not allocate.
"""
function rk4_step!(u, dt, rhs!, k1, k2, k3, k4, stage)
    rhs!(k1, u);     @. stage = u + dt/2 * k1
    rhs!(k2, stage); @. stage = u + dt/2 * k2
    rhs!(k3, stage); @. stage = u + dt   * k3
    rhs!(k4, stage); @. u    += dt/6 * (k1 + 2k2 + 2k3 + k4)
    return u
end

# OpInf step 1: collect snapshots
"""
    solve_burgers(p) -> (; xs, ts, U, dUdt, dt)

U[:, k] is the solution at ts[k]; dUdt[:, k] is the exact semi-discrete time
derivative there; dt is the time step used (= save_dt for implicit midpoint).
"""
function solve_burgers(p)
    xs = collect(range(p.x_min, p.x_max, length = p.N))
    dx = xs[2] - xs[1]

    u = p.u0.(xs)
    u[1], u[end] = p.uL, p.uR

    # For Burgers with Dirichlet BCs, max|u| never exceeds its initial/boundary value.
    max_speed = max(maximum(abs, u), abs(p.uL), abs(p.uR), eps())

    # centered advection oscillates if the cell Péclet number max_speed·dx/ν exceeds 2
    peclet = max_speed * dx / p.ν
    if peclet > 2
        n_needed = ceil(Int, max_speed * (p.x_max - p.x_min) / (2p.ν)) + 1
        @warn "Cell Péclet number $(round(peclet, digits=2)) > 2: expect oscillations near steep fronts. Increase N (≳ $n_needed)."
    end

    n_intervals = round(Int, p.t_max / p.save_dt)
    if !isapprox(n_intervals * p.save_dt, p.t_max; rtol = 1e-10)
        error("t_max must be a multiple of save_dt")
    end
    if p.integrator == :implicit_midpoint
        steps_per_snapshot = 1         # every step is a snapshot
    elseif p.integrator == :rk4
        # explicit stability: diffusion dt ≤ dx²/(2ν), advection dt ≤ dx/max|u|
        dt_stable = min(dx^2 / (2p.ν), dx / max_speed)
        steps_per_snapshot = ceil(Int, p.save_dt / (p.cfl * dt_stable))
    else
        error("unknown integrator $(p.integrator)")
    end
    dt = p.save_dt / steps_per_snapshot

    ts   = collect(range(0.0, p.t_max, length = n_intervals + 1))
    U    = zeros(p.N, n_intervals + 1)
    dUdt = zeros(p.N, n_intervals + 1)
    rhs!(du, v) = burgers_rhs!(du, v, p.ν, dx)
    f(v) = burgers_rhs!(similar(v), v, p.ν, dx)
    jacobian(v) = burgers_jacobian(v, p.ν, dx)
    k1, k2, k3, k4, stage = (similar(u) for _ in 1:5)

    U[:, 1] .= u
    rhs!(view(dUdt, :, 1), u)
    for n in 1:n_intervals
        if p.integrator == :implicit_midpoint
            u = implicit_midpoint_step(u, dt, f, jacobian)
        else
            for _ in 1:steps_per_snapshot
                rk4_step!(u, dt, rhs!, k1, k2, k3, k4, stage)
            end
        end
        if !all(isfinite, u)
            error("solution blew up at t = $(ts[n+1])")
        end
        U[:, n+1] .= u
        rhs!(view(dUdt, :, n+1), u)
    end
    return (; xs, ts, U, dUdt, dt)
end

# ------------------------------------------------------------------ outputs
# OpInf step 1: save the snapshots for the later steps
"Save the solution to `<name>_data.jld2`, plus a snapshot plot and a GIF if requested."
function save_outputs(p, xs, ts, U, dUdt, dt)
    mkpath(p.outdir)
    datafile = joinpath(p.outdir, "$(p.name)_data.jld2")
    jldsave(datafile; xs, ts, U, dUdt,
            ν = p.ν, N = p.N, dt, save_dt = p.save_dt, uL = p.uL, uR = p.uR)
    println("saved data      → ", datafile)

    if p.make_plot
        snapshot_idx = round.(Int, range(1, length(ts), length = 11))
        plt = plot(xs, U[:, snapshot_idx], xlabel = "x", ylabel = "u",
                   label = permutedims(["t = $(round(ts[k], digits = 2))" for k in snapshot_idx]))
        pngfile = joinpath(p.outdir, "$(p.name)_snapshots.png")
        savefig(plt, pngfile)
        println("saved plot      → ", pngfile)
    end

    if p.make_gif
        u_min, u_max = extrema(U)
        padding = 0.05 * max(u_max - u_min, eps())
        animation = @animate for k in eachindex(ts)
            plot(xs, U[:, k], xlabel = "x", ylabel = "u", legend = false,
                 ylims = (u_min - padding, u_max + padding),
                 title = "Burgers, ν = $(p.ν),  t = $(round(ts[k], digits = 2))")
        end
        giffile = joinpath(p.outdir, "$(p.name).gif")
        gif(animation, giffile, fps = p.gif_fps)
    end
    return datafile
end

# OpInf step 1: solve and save
"""
    run_burgers(p = default_params)

Solve, save data/plot/gif, and return a NamedTuple of results.
"""
function run_burgers(p = default_params)
    solve_seconds = @elapsed solution = solve_burgers(p)
    (; xs, ts, U, dUdt, dt) = solution
    println("solved: N = $(p.N), ν = $(p.ν), dt = $(round(dt, sigdigits = 3)), ",
            "$(length(ts)) snapshots in $(round(solve_seconds, digits = 3)) s")
    save_outputs(p, xs, ts, U, dUdt, dt)
    return solution
end

# run only when executed as a script, not when include()d
if abspath(PROGRAM_FILE) == @__FILE__
    run_burgers()
end
