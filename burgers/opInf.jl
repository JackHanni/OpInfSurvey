# Operator Inference ROM for the Burgers' data written by burgers_fd.jl.
#
# The full model is stepped with implicit midpoint, one step per snapshot, so consecutive
# snapshots satisfy (x_(k+1) - x_k)/Δt = f(m_k) with m_k = (x_k + x_(k+1))/2. This script fits the
# same step relation in an r-dimensional POD basis,
#   (q̂_(k+1) - q̂_k)/Δt = Â m̂_k + Ĥ c(m̂_k),
# by Tikhonov-regularized least squares (normal equations), steps the ROM with implicit midpoint
# and writes output/burgers_rom.gif.
#
# Run:  julia burgers/opInf.jl     (after julia burgers/burgers_fd.jl)
#
# OpInf steps (the "OpInf step N" labels in this code refer to these):
#   1. Collect snapshots: solve (or load) the full-order model
#   2. POD basis: leading left singular vectors of the snapshot matrix
#   3. Project the data: reduced states q̂ = Vᵀq, their midpoints and difference quotients
#   4. Build the data matrix D (linear and quadratic terms) and the targets R
#   5. Solve the regularized least-squares problem for O = [Â Ĥ], including the choice of λ
#   6. Step the learned ROM, lift it back with V and measure the error

using LinearAlgebra, JLD2
include("burgers_fd.jl")   # implicit_midpoint_step

# OpInf step 1: load the snapshots written by burgers_fd.jl
datafile = joinpath(@__DIR__, "output", "burgers_data.jld2")
@load datafile xs ts U ν
Δt = ts[2] - ts[1]         # snapshot spacing = the full model's time step

r = 15                     # ROM dimension
λ = 1e-4                   # Tikhonov regularization parameter
# OpInf step 2: POD basis
V = svd(U).U[:, 1:r]
# OpInf step 3: project the snapshots, then midpoints and difference quotients of consecutive pairs
Q̂ = V' * U                                           # reduced snapshots, one per column
M̂ = (Q̂[:, 1:end-1] + Q̂[:, 2:end]) / 2               # midpoints m̂_k
difference_quotients = (Q̂[:, 2:end] - Q̂[:, 1:end-1]) / Δt

# OpInf step 4: quadratic terms of the data matrix
"The r(r+1)/2 distinct products q_i q_j (j ≤ i): q ⊗ q without the repeated entries."
compact_kron(q) = [q[i] * q[j] for i in eachindex(q) for j in 1:i]

# OpInf step 4: data matrix D = [M̂ᵀ  c(M̂)ᵀ] (one row per consecutive pair) and targets R
D = [M̂' reduce(vcat, [compact_kron(m̂)' for m̂ in eachcol(M̂)])]
R = difference_quotients'
# OpInf step 5: regularized least squares
O = ((D' * D + λ * I(size(D, 2))) \ (D' * R))'     # normal equations; O = [Â Ĥ]
Â = O[:, 1:r]
Ĥ = O[:, r+1:end]

# OpInf step 6: step the ROM with implicit midpoint, lift it back with V and measure the error
"Jacobian of compact_kron at q (for Newton's method inside the implicit-midpoint step)."
function compact_kron_jacobian(q)
    jacobian = zeros(length(q) * (length(q) + 1) ÷ 2, length(q))
    row = 0
    for i in eachindex(q), j in 1:i
        row += 1
        jacobian[row, i] += q[j]
        jacobian[row, j] += q[i]
    end
    return jacobian
end
rom_f(q) = Â * q + Ĥ * compact_kron(q)
rom_jacobian(q) = Â + Ĥ * compact_kron_jacobian(q)
Q = zeros(r, length(ts))
Q[:, 1] = Q̂[:, 1]
for n in 1:length(ts)-1
    Q[:, n+1] = implicit_midpoint_step(Q[:, n], Δt, rom_f, rom_jacobian)
end
U_rom = V * Q
println("relative error: ", norm(U_rom - U) / norm(U))

# Not an OpInf step: animation.
# Animation: full model vs ROM
u_min, u_max = extrema(U)
padding = 0.05 * max(u_max - u_min, eps())
max_abs_error = [norm(U[:, k] - U_rom[:, k], Inf) for k in eachindex(ts)]
animation = @animate for k in eachindex(ts)
    plot(xs, U[:, k], label = "full model", xlabel = "x", ylabel = "u",
         ylims = (u_min - padding, u_max + padding),
         title = "Burgers, r = $r,  t = $(round(ts[k], digits = 2)),  ‖res‖∞ = $(round(max_abs_error[k], sigdigits = 3))")
    plot!(xs, U_rom[:, k], label = "OpInf ROM", linestyle = :dash)
end
gif(animation, joinpath(@__DIR__, "output", "burgers_rom.gif"), fps = 30)
