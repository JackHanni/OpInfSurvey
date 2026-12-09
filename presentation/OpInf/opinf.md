# 1. Explaining the snapshot matrix and the SVD

1. **Show heat simulation**Here's a metal bar with a bump of heat in the model, governed by the heat equation. *click* Over ten seconds the heat spreads out and leaks through the ends.
2. **Build snapshot matrix**To learn about it, we can discretize by chopping the bar into 25 cells, so we're just tracking 25 states. *click* Each moment in time becomes one column, and fifty of them make this snapshot matrix X.
3. **Show equation**Each column is one time step after the one before it, so $X_1 = F X_0$, where $F$ is a symmetric tridiagonal matrix that encodes the heat equation. We want a smaller system. *click* So we take the SVD of $X_0$, and keep only the first five singular vectors.
4. **Show basis functions**
   These five columns of U_r are smooth shapes, and every snapshot is almost exactly a combination of them. We can track just the coefficients on these basis instead of each of 25 states.

# 2. The fitting step

1. **Projection**Project the equation onto that basis: multiply by $U_r^T$, slip in $U_r U_r^T$, and the 25-by-25 problem collapses to a 5-by-5 one, $\tilde{X_1^T} = \hat{F} \tilde{X_0}$, where the $\hat{F}$ is called the Galerkin projection.
2. **Operator inference**If we don't know the original dynamics, then $\hat{F}$ is the unknown. Transpose, and each column of $\hat{F}$ is its own ordinary least-squares fit, all against the same data matrix $\tilde{X_0}^T$. With noiseless data, we recover exactly the Galerkin projection.
3. **Train vs test**We "train" or reduce from the first ten seconds, then let it run to fifty. With r=5 the ROM stays close-ish to the full model, but each reduced struggles to capture shapes not in the training window, like fat tails.
4. **Quadratic term**
   For nonlinear dynamics, we can add a quadratic term: stack $\tilde{X_0}^T$ with its Kronecker product, and it's the same least-squares solve, just with more unknowns.

# 3. Einstein equations

1. **Show the equation** Now for something much harder: Einstein's field equations. This is a system of 10 coupled nonlinear PDEs that determine how matter and energy curve spacetime.
2. **Show the merger** This is a published simulation of a binary black hole merger, like the ones LIGO detects.
3. **Show linear and quadratic fit; same form as before** From the simulation we take the gravitational wave as seen from every direction in the sky. Each time step becomes a column of our snapshot matrix, just like the heat equation, and $X_1$ is just $X_0$ shifted by one step. *click* Then it's the same recipe as for heat: take the SVD, project, and solve least squares for the operators. Once with a linear model, and once with a quadratic term.
4. **Three-panel video** Here's the true wave next to both models. The linear one stays bounded but drifts out of phase. The quadratic one follows the chirp longer, then diverges before the merger.
5. **Inspiral trace** Up close, we see that the linear model can't follow the chirp even inside its training window, because a fixed linear map can't speed up. The quadratic model tracks it well, then falls behind.
6. **Error vs r** Adding modes doesn't help the linear model at all. For the quadratic one, more modes make the least-squares problem badly ill-conditioned, and by r = 10 it blows up. The real problem is the form: in these variables the chirp's speed-up isn't a quadratic function of the state, so no choice of quadratic operators can capture it. Changing variables, for example to the wave's amplitude and frequency, would make the dynamics simple again.
7. **Ringdown works**
   After the merger, the final black hole rings down like a struck bell. A linear model captures the ringing: the frequency hidden in its learned operator matches general relativity within about 2%. The match gets better the later we start training, which tells us the signal becomes linear shortly after the merger.
