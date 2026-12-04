using JLD2, Plots

const default_params = (
    f = x -> max(1-x^2, 0),
    x0 = -12,
    xf = 12,
    t0 = 0,
    tf = 1,
)

function compute(J, M)
    x = collect(range(-12, 12, length=J+1))

    dx, dt = (xf - x0) / J, (tf - t0) / M
    lam = dt / dx^2

    U0 = default_params.f.(x)
    

end