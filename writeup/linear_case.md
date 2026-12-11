We begin by considering a noise-free case for a reduced-order modeling problem
that can be solved with a straightforward linear solve. We consider the 1D heat
equation, given by

$$
U_t = kU_{xx}
$$

We generate our ground-truth data numerically via forward euler:

$$
x_{k+1} = x_{k} + \Delta t A x_{k} = Fx_k
$$

for $F = (I + \Delta t A)$. $A$ is constructed such that $Ax_{k,i}$
approximates the second spatial derivative at that point via central
difference:

$$
x_{ww}(w_i, t) \approx \frac{x(w_{i+1}) - 2x(w_i) + x(w_{i-1})}{\Delta x^2}
\quad \text{so} \quad
A = \frac{1}{\Delta x^2}
\begin{bmatrix}
-2 & 1 & 0 & \cdots & 0 \\
1 & -2 & 1 & \ddots & \vdots \\
0 & \ddots & \ddots & \ddots & 0 \\
\vdots & \ddots & 1 & -2 & 1 \\
0 & \cdots & 0 & 1 & -2
\end{bmatrix}
$$

Thus our "true" heat equation is a given symmetric linear map $F$, which is a stable discretization since [lambda condition].

Let $X$ refer to the snapshot matrix where each column-vector represents the temperature at each state
at a given time, and each row is a single state over time. We name two distinct matrices that are each submatrices of $X$: $X_0 = X_{1:n, 1:n-1}$ and $X_1 = X_{1:n, 2:n}$, so $X_1 = FX_0$.

However, for Operator Inference, we assume we do not know $F$ and are to infer a reduced model from the 
snapshot data matrix $X$ alone. The first step is Proper Orthogonal Decomposition (POD)

$$
X_0 = U_r\Sigma_rV_r^T + U_\perp \Sigma_{\perp} V_{\perp}^T
\quad \text{and} \quad
\tilde{X_0} = U_r^TX_0 = \Sigma_rV_r^T
\quad \text{and} \quad
\tilde{X_1} = U_r^TX_1
$$

The goal of operator inference is to fit $\hat{F}$ such that $\hat{F} = \min_{\hat{F}} \|\hat{F}\tilde{X_0} - \tilde{X_1}\|$, which is a solution to the least squares problem $\tilde{X_1} = \hat{F}\tilde{X_0}$ or, transposed, $\tilde{X_0}^T\hat{F}^T = \tilde{X_1}^T$. This is a size-n linear solve.

![Sketch of the reduced least-squares problem](figures/opinf_lstsq.svg)

*Each column of $\tilde{X}_1^T$ is fit as $\tilde{X}_0^T$ times the
corresponding column of $\hat{F}^T$.*

**Relationship of $\hat{F}$ to Galerkin projection given $F$** Note that from $\tilde{X_1} = \hat{F}\tilde{X_0}, the solution is given in closed form by 

$$
\begin{align*}
\hat{F} &= \tilde{X_1}\tilde{X_0}^+ \text{ for } \tilde{X_0}^+ \text{ the pseudoinverse of } \tilde{X_0} \\
&= U_r^TX_1V_r\Sigma_r^{-1} \text{ since } \tilde{X_1} = U_r^TX_1 \text{ and } \tilde{X_0} = V_r\Sigma_r \\
&= U_r^TFX_0Vr\Sigma^{-1} \text{ since } X_1 = FX_0 \\
&= U_r^TF(U_r\Sigma_rV_r^T + U_{\perp}\Sigma_{\perp}V_{\perp}^T)V_r\Sigma_r^{-1} \\
&= U_r^TFU_r\Sigma_rV_r^TV_r\Sigma_r^{-1} + Ur^TFU_{\perp}\Sigma_{\perp}V_{\perp}^TV_r\Sigma_r^{-1} \\
&= U_r^T F U_r \text{, which is the intrusive Galerkin projection given F.}
\end{align*}
$$

Thus, with exact data, Operator Inference recovers the Galerkin projection.

**Truncation error** By Eckhert-Young, $\|X_0 - U_rU_r^TX_0\| = \sigma_{r+1}$

**Conditioning of $X \rightarrow U_r$** By Wedin's / Davis-Kahan, the $\sin \Theta$ Theorem gives $\|\sin \Theta \| \leq \frac{\|E\|}{\sigma_r - \sigma_{r+1}}$, so it is inversely proportional to the singular-value gap.

![Effect of the singular-value gap on subspace error](figures/sin_theta.svg)


**Conditioning of $\tilde{X_0} \rightarrow \hat{F}$** Least squares with $\tilde{X_0} = V_r\Sigma_r = U_r^T X_0$, $\kappa(X_0) = \frac{\sigma_1}{\sigma_r}$, and the residual is $0$. 
- Central tradeoff: increasing r shrings $\sigma_r+1$, but grows $\frac{\sigma_1}{\sigma_r}$
- For the heat equation, $\sigma_i$ decay fast, so it bites early.
![Effect of the singular-value gap on subspace error](figures/sin_theta.svg)
**Stability of algorithms** Lapack SVD is backwards stable, so combined with conditioning, forward error \appro \frac{\epsilon_{mach}\|X_0\|}{\sigma_r - \sigma_{r+1}}

**Extension** It is straightforward to split up error by splitting the space into two via an orthogonal projector.

$$ 
\begin{align}
x_k - U_r \tilde{x_k} &= (I - U_rU_r^T)x_k + U_rU_r^Tx_k - U_r\tilde{x_k} \\
&= (I - U_rU_r^T)x_k + U_r(U_r^T x_k - \tilde{x_k})
\end{align}
$$

**Bias from noise** We are interested in how noise injected into the snapshot matrix $X$ affects the fit operator $\hat{F}$. Let $X^~$ be $X + N$ where each entry of N is i.i.d. from $N(0, \sigma)$. Then there are two steps where noise enters: 1) From the calculation of the basis $U_r^~$, which comes from the SVD of $X^~$, so the subspace tilts, and 2) from the regression step, as the reduced least squares problem $Q_1^~ = \hat{F}Q_0^~$ is noisy on both sides, for $Q^~ = U_r^TX^~$ (switching notation because we can't do a hat and a tilde). We examine the error that enters via the regression step.

$$
\begin{align}
\text{We have } 
\end{align}
$$

TODO:
- Consider noise bias from noisy snapshot X.
- Re-order things to a sensible order.
- Discuss geometric interpretation of error decomposition.
- Figures: Geometric interpretation sum and decaying eigenvalues (plot or table)
- Short note to discuss trade-off for choosing r. Larger means less projection error but more error from noise. Maybe inject noise and redo heat map thing.
- Make notation make sense
