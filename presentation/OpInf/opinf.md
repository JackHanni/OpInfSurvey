# 1. Explaining the snapshot matrix and the SVD
1. **Show heat simulation**  
   Here's a metal bar with a bump of heat in the model, governed by the heat equation. *click* Over ten seconds the heat spreads out and leaks through the ends.

2. **Build snapshot matrix**  
   To learn about it, we can discretize by chopping the bar into 25 cells, so we're just tracking 25 states. *click* Each moment in time becomes one column, and fifty of them make this snapshot matrix X.

3. **Show equation**  
    Each column is one time step after the one before it, so $X_1 = F X_0$, where $F$ is a symmetric tridiagonal matrix that encodes the heat equation. We want a smaller system. *click* So we take the SVD of $X_0$, and keep only the first five singular vectors.

4. **Show basis functions**  
    These five columns of U_r are smooth shapes, and every snapshot is almost exactly a combination of them. We can track just the coefficients on these basis instead of each of 25 states.

# 2. The fitting step
1. **Projection**  
   Project the equation onto that basis: multiply by $U_r^T$, slip in $U_r U_r^T$, and the 25-by-25 problem collapses to a 5-by-5 one, $\tilde{X_1^T} = \hat{F} \tilde{X_0}$, where the $\hat{F}$ is called the Galerkin projection.
2. **Operator inference**  
    If we don't know the original dynamics, then $\hat{F}$ is the unknown. Transpose, and each column of $\hat{F}$ is its own ordinary least-squares fit, all against the same data matrix $\tilde{X_0}^T$. With noiseless data, we recover exactly the Galerkin projection.
3. **Train vs test**  
    We "train" or reduce from the first ten seconds, then let it run to fifty. With r=5 the ROM stays close-ish to the full model, but each reduced struggles to capture shapes not in the training window, like fat tails.
4. **Quadratic term**  
    For nonlinear dynamics, we can add a quadratic term: stack $\tilde{X_0}^T$ with its Kronecker product, and it's the same least-squares solve, just with more unknowns.

# 3. Einstein equations
1. **Show the equations**  
    Now for something much harder: Einstein's field equations. In empty space they reduce to G_μν = 0, a nonlinear system of PDEs for the shape of spacetime itself. Solving them for two black holes took the field decades.

2. **Show the merger**  
    This is a published simulation from the SXS catalog: two black holes, similar to the first pair LIGO ever detected, spiral together and merge. We don't solve anything here, we just take the gravitational waves they give off, 140 numbers per time step, and construct our snapshots.

3. **Show linear and quadratic fit; same form as before**  
    The process is exactly the one we used for heat. Stack the snapshots, take the SVD, project, and solve for the operators. Once with a linear model, once with a quadratic term, with the same Kronecker trick as before."

4. **Inspiral comparison**  
    On the inspiral, the linear model fails no matter how many modes we give it. The signal speeds up and grows as it goes, and no fixed linear map can do that. The quadratic model gets much closer. Push it too far, though, and the least-squares problem becomes badly ill-conditioned and the prediction blows up. That's why regularization matters.

5. **Ringdown works**  
    After the merger, the final black hole rings down like a struck bell. Here even the linear model works. The ringing frequency hiding in its learned operator matches the one general relativity predicts to within about 2%, learned from data alone.