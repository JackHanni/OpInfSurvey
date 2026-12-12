// Operator Inference writeup.
//
// Compile from the repository root:
//   typst compile --root . writeup/writeup.typ

// ------------------------------------------------------------------ settings
#set document(title: "Operator Inference through the Lens of Numerical Linear Algebra")
#set page(paper: "us-letter", margin: 1in, numbering: "1")
#set text(font: "New Computer Modern", size: 11pt)
#set par(justify: true)
#set heading(numbering: "1.1")
#set math.equation(numbering: "(1)")
#show figure.caption: set text(size: 9.5pt)
#set figure(placement: auto)

// Red marker for parts still to write. Search for "TODO" to find them all.
#let todo(body) = text(fill: red.darken(15%))[*TODO:* #body]

// ------------------------------------------------------------------ title
#align(center)[
  #text(size: 17pt, weight: "bold")[
    Operator Inference through the Lens of \ Numerical Linear Algebra
  ]
  #v(0.6em)
  Jack Hanni, Jackson Pond \
  Numerical Linear Algebra project, BYU \
  #datetime.today().display("[month repr:long] [day], [year]")
]

#v(1em)

// ================================================================== 1
= Introduction

High-fidelity simulations of partial differential equations are computationally expensive, and many applications
(design, control, uncertainty quantification) need the same model evaluated many times. A
reduced-order model (ROM) projects the full-order model (FOM) onto a low-dimensional subspace of the solution vector space.
The classical way to build one
is _intrusive_: project the FOM's _operators_ onto the subspace (Galerkin projection). This needs
access to those operators, which commercial or legacy codes rarely expose.

Operator Inference @peherstorfer2016 @kramer2024 avoids this requirement. It postulates the form of the
reduced model, for example linear plus quadratic, and fits its operators to the ROM snapshot data
by linear least squares. The method is therefore only as good as that least-squares problem, and
this project studies it from the point of view of numerical linear algebra:

+ *Recovery.* With clean data, does OpInf reproduce the intrusive operators (obtained by Galerkin projection)?
+ *Conditioning.* How does the condition number of the data matrix grow with the reduced
  dimension $r$, and what drives it?
+ *Regularization.* How should the Tikhonov (regularization) parameter be chosen?
+ *Robustness.* How do noise and the choice of $r$ affect ROM predictions beyond the training data?

We start with the heat equation (@sec:heat), a linear problem where the OpInf model form is exact
and errors can be traced to the projection alone. We then answer these questions on Burgers'
equation (@sec:burgers), whose quadratic nonlinearity makes the least-squares problem much harder,
and finally test the method on a much harder problem: a published solution of Einstein's
equations for two merging black holes (@sec:einstein).

// ================================================================== 2
= Operator Inference <sec:opinf>

== Reduced basis
Let $x_k in RR^n$ be the FOM state at time step $k$ and collect $K$ snapshots in
$X = [x_1, dots, x_K] in RR^(n times K)$, split into the matrices of current and next states,
$X_0 = [x_1, dots, x_(K-1)]$ and $X_1 = [x_2, dots, x_K]$. The ROM basis
$U_r in RR^(n times r)$ is formed by the first $r$ left singular vectors of $X$. By the
Eckart--Young theorem, it is the best rank-$r$ subspace for the snapshots in the Frobenius norm,
with projection error $norm(X - U_r U_r^top X)_F^2 = display(sum_(i > r)) sigma_i^2$. The reduced state is
$hat(x) = U_r^top x in RR^r$, and the reduced data are $hat(X)_0 = U_r^top X_0$ and
$hat(X)_1 = U_r^top X_1$.

== Learning the reduced operators
OpInf chooses the form of the reduced model: a sum of known functions of $hat(x)$, each multiplied
by an unknown operator, for example $hat(F) hat(x)$ for a linear model. The unknown operators are
collected in $hat(O)$ and fitted to the reduced snapshot data by least squares,
$
  min_(hat(O)) norm(D hat(O)^top - R)_F^2 + lambda norm(hat(O))_F^2,
$ <eq:ls>
where row $k$ of the data matrix $D$ holds the model's terms evaluated at the $k$-th reduced
snapshot, and row $k$ of $R$ holds what the model should produce there. All our models are
discrete in time, so $R$ is built from consecutive reduced states (@sec:heat and @sec:burgers)
and no time derivatives are needed.

The term with $lambda >= 0$ is Tikhonov regularization @hansen1998. It is needed
when the unregularized problem has no unique or no reliable solution: when $D$ is underdetermined
(wide, with fewer snapshots than unknowns, $K < p$), or when it is ill-conditioned (numerically
rank-deficient, $kappa(D) epsilon gt.tilde 1$). Otherwise $lambda = 0$.

The operators enter linearly, so this is a linear least-squares problem even when the model is
nonlinear in $hat(x)$, and it never uses the FOM's operators, so OpInf is non-intrusive. The
squared Frobenius norm splits into $r$ independent least-squares problems
$min_(hat(o)) norm(D hat(o)^top - b)_2$, one per row of $hat(O)$. We solve them by Householder QR or the SVD of
$mat(D; sqrt(lambda) I)$ rather than the normal equations, which square $kappa(D)$ @trefethen1997.

// ================================================================== 3
= Heat diffusion <sec:heat>

We begin by considering a reduced-order modeling problem that can be solved
with a straightforward linear solve. We consider the 1D heat equation, given by
$
  u_t = nu u_(w w),
$
where $w$ is the spatial coordinate ($x$ is the discrete state). We generate our ground-truth data
numerically via forward Euler:
$
  x_(k+1) = x_k + nu Delta t A x_k = F x_k
$
for $F = (I + nu Delta t A)$. $A$ is constructed such that $(A x_k)_i$ approximates the second spatial
derivative at $w_i$ via central differences:
$
  u_(w w)(w_i, t) approx (u(w_(i+1)) - 2 u(w_i) + u(w_(i-1))) / (Delta w^2)
  quad "so" quad
  A = 1 / (Delta w^2) mat(
    -2, 1, 0, dots.c, 0;
    1, -2, 1, dots.down, dots.v;
    0, dots.down, dots.down, dots.down, 0;
    dots.v, dots.down, 1, -2, 1;
    0, dots.c, 0, 1, -2
  ).
$
Thus our "true" heat equation is a given symmetric linear map $F$, which is a stable
discretization since $(nu Delta t) / (Delta w^2) <= 1/2$.

The snapshots of @sec:opinf then satisfy $X_1 = F X_0$. We assume we do not know $F$ and infer a
reduced model from the snapshots alone. For heat we compute $U_r$ from $X_0$ rather than all of
$X$, so that the recovery result below is exact. Its SVD splits as
$
  X_0 = U_r Sigma_r V_r^top + U_perp Sigma_perp V_perp^top,
$
so $hat(X)_0 = Sigma_r V_r^top$. Because the full model is linear, the reduced model is the
linear map $hat(x)_(k+1) = hat(F) hat(x)_k$, and OpInf fits it by solving @eq:ls with
$D = hat(X)_0^top$, $R = hat(X)_1^top$, $hat(O) = hat(F)$ and $lambda = 0$, that is,
$min_G norm(G hat(X)_0 - hat(X)_1)_F$.

*Recovery.* Note that the least squares solution to $hat(X)_1 = hat(F) hat(X)_0$ is
$
  hat(F) &= hat(X)_1 hat(X)_0^+
    && "for" hat(X)_0^+ "the pseudoinverse of" hat(X)_0 \
  &= U_r^top X_1 V_r Sigma_r^(-1)
    && "since" hat(X)_1 = U_r^top X_1 "and" hat(X)_0^+ = V_r Sigma_r^(-1) \
  &= U_r^top F X_0 V_r Sigma_r^(-1)
    && "since" X_1 = F X_0 \
  &= U_r^top F (U_r Sigma_r V_r^top + U_perp Sigma_perp V_perp^top) V_r Sigma_r^(-1) \
  &= U_r^top F U_r Sigma_r V_r^top V_r Sigma_r^(-1)
    + U_r^top F U_perp Sigma_perp V_perp^top V_r Sigma_r^(-1) \
  &= U_r^top F U_r
    && "since" V_r^top V_r = I "and" V_perp^top V_r = 0,
$
which is the intrusive Galerkin projection given $F$. Thus, with exact data, Operator Inference recovers the Galerkin projection from projected snapshots because the model is linear and the $U_perp$ term drops out.

*Conditioning.* There are two steps for which to consider conditioning. First, 
$X -> U_r$. Since the subspace which $U_r$ defines comes from the SVD of $X_0$, adding noise to $X$ "tilts" the subspace which $U_r$ spans. 
By the $sin Theta$ theorem of Wedin and Davis--Kahan,
$
  norm(sin Theta) lt.tilde norm(E) / (sigma_r - sigma_(r+1)),
$
where $E$ is the perturbation $tilde(X) = X + E$, so the subspace error is bounded by a quantity inversely proportional to the singular-value gap.

Secondly, we consider the conditioning of the linear solve, $hat(X)_0 -> hat(F)$. Least squares with
$hat(X)_0 = Sigma_r V_r^top = U_r^top X_0$ gives $kappa(hat(X)_0) = sigma_1 / sigma_r$. 

Note that increasing $r$ shrinks $sigma_(r+1)$, but increases $sigma_1 / sigma_r$. This is a central tradeoff when choosing what $r$ to use.

*ROM stability.* We now consider the stability of the ROM solution. The ROM is given by $hat(x)_(k+1) = hat(F) hat(x)_k$, so $hat(x)_k = hat(F)^k hat(x)_0$. The ROM is stable if $norm(hat(x)_k)$ can't grow. Ideally it should shrink every step like the real heat equation does.

By definition of the induced 2-norm, 
$
  norm(hat(x)_(k+1)) <= norm(hat(F))_2 norm(hat(x)_k) ==> norm(hat(x)_k) <= norm(hat(F))_2^k norm(hat(x)_0)
$
So the ROM solution is stable if $norm(hat(F))_2 <= 1$. Since $hat(F) = U_r^top F U_r$ is symmetric, it has an orthonormal eigenbasis, and so $norm(hat(F))_2 = max_i |lambda_i|$. Therefore $max_i |lambda_i(hat(F))| <= 1$ is sufficient to show that the ROM solution is stable. We show that this holds.

Let $lambda$ be an eigenvalue of $hat(F)$ with unit eigenvector $y in RR^r$. Then 
$
  lambda = y^top hat(F) y = y^top U_r^top F U_r y = z^top F z " for " z = U_r y " , with " norm(z) = norm(U_r y) = norm(y) = 1
$
Then, if $a$ gives the coordinates of $z$ in the eigenbasis of $F$ and $mu_j$ are the eigenvalues of $F$, then $z^top F z = sum_j mu_j a_j^2$, which is a weighted average of $F$'s eigenvalues, with weights $a_j^2 >= 0$ summing to one, since $z$ is a unit vector and $F$, being symmetric, has an orthonormal eigenbasis. Therefore $mu_(min)(F) <= lambda <= mu_(max)(F)$. By the stability condition $nu Delta t \/ Delta w^2 <= 1 \/ 2$, the eigenvalues of $F$ lie in $(-1, 1)$, so the eigenvalues of $hat(F)$ lie in the same range.

Putting it all together,

$
  norm(hat(x)_(k+1)) <= norm(hat(F))_2 norm(hat(x)_k)
= max_i |lambda_i(hat(F))| norm(hat(x)_k) <= max_j |mu_j| norm(hat(x)_k) < norm(hat(x)_k)
$

Thus, with clean data, the heat ROM decays monotonically for *every* $r$ and every initial state. A stable symmetric FOM always gives a stable ROM under Galerkin projection, which noiseless OpInf recovers.

*Prediction beyond training.* On the extension, prediction error of the ROM decomposes cleanly into two terms, where $X$ now holds the extension snapshots:
$
  norm(X - X_"ROM")^2 = norm(X - U_r U_r^top X)^2 + norm(U_r U_r^top X - X_"ROM")^2
$

Geometrically, the difference between a FOM snapshot $x_k$ and its projection $U_r U_r^top x_k$
is orthogonal to the subspace spanned by the columns of $U_r$. The ROM prediction $U_r hat(x)_k$
lies in that subspace by construction, so the difference between the projected point and the ROM
prediction lies in it too. Thus the two differences form the legs of a right triangle with the
total error as its hypotenuse, and the equation above holds for each snapshot by the Pythagorean
theorem. Summing over the columns gives it in the Frobenius norm.

The projection error grows in the extension because the basis that was optimal for projecting the training snapshot matrix is not necessarily optimal for projecting the extended snapshot (@fig:proj-error).

#figure(
  image("figures/proj_error.png", width: 100%),
  caption: [Relative projection error of a sliding 151-snapshot window onto the training basis and
    onto a basis from the extension's SVD ($r = 5$).],
) <fig:proj-error>

*Noise.* We consider the effect of noise in $X$ on the fit $hat(F)$. Let $tilde(X) = X + E$, where $X$ is the noiseless snapshot matrix and the entries of $E$ are i.i.d. from $cal(N)(0, eta^2)$. Then there are two steps whereby noise enters $hat(F)$: 1) From the calculation of the basis $tilde(U)_r$, which comes from the SVD of $tilde(X)$, so the subspace tilts, and 2) from the regression step, as the reduced least squares problem $tilde(Q)_1 = tilde(F)tilde(Q)_0$ is noisy on both sides, for $tilde(Q) = U_r^top tilde(X)$. We examine the error that enters via the regression step, and use the untilted basis $U_r$.

We have $tilde(Q)_1 = tilde(F) tilde(Q)_0$. So $tilde(F) = tilde(Q)_1 tilde(Q)_0^top (tilde(Q)_0 tilde(Q)_0^top)^(-1)$ via the pseudo-inverse of $tilde(Q)_0$. By expanding and applying Slutsky's Theorem, we see that $tilde(F) approx hat(F) Sigma_r^2(Sigma_r^2 + K eta^2 I)^(-1)$. This means mode $i$ in the reduced evolution gets scaled by $frac(sigma_i^2, sigma_i^2 + K eta^2)$, so small modes collapse. This is essentially an undesired Tikhonov regularization that causes the ROM to decay too quickly and the error compounds over steps. It has a small effect on modes where $sigma_i >> sqrt(K) eta$, so it gives the rule to choose $r$ so that $sigma_r >> sqrt(K) eta$.
@tab:noise-evals compares the predicted and measured eigenvalues, and @fig:noisy-traj shows the
effect on prediction.

#figure(
  table(
    columns: 4,
    align: (center, right, right, right),
    stroke: none,
    table.hline(),
    table.header([Mode], [Clean], [Noisy (mean $plus.minus$ sd)], [Predicted]),
    table.hline(stroke: 0.5pt),
    [1], [0.9999], [$0.9996 plus.minus 0.00003$], [0.9996],
    [2], [0.9987], [$0.9962 plus.minus 0.0001$], [0.9962],
    [3], [0.9959], [$0.9790 plus.minus 0.0008$], [0.9790],
    [4], [0.9902], [$0.7852 plus.minus 0.0106$], [0.7904],
    [5], [0.9561], [$0.3619 plus.minus 0.0310$], [0.3612],
    table.hline(),
  ),
  caption: [Eigenvalues of $hat(F)$ from clean data, of $tilde(F)$ over 30 noise draws, and of
    the prediction $hat(F) Sigma_r^2 (Sigma_r^2 + K eta^2 I)^(-1)$ ($r = 5$, $eta = 0.01$, clean
    basis).],
) <tab:noise-evals>

#figure(
  image("figures/noisy_noiseless_trajectories.png", width: 90%),
  caption: [State norm of the FOM and of ROMs fit to clean and noisy snapshots ($r = 5$,
    $eta = 0.01$; the noisy ROM's basis is also computed from noisy data), both started from the
    clean final training state.],
) <fig:noisy-traj>

= Burgers' equation <sec:burgers>

Burgers' equation introduces a quadratic nonlinearity into the heat equation, given by
$
  u_t + u u_w = nu u_(w w).
$
The new term $u u_w$ is nonlinear advection: it transports the solution and steepens it into a
front, while the viscous term $nu u_(w w)$ damps it. It is a simple model for turbulence.
We generate our ground-truth data numerically by stepping the semi-discrete model
$
  dot(x) = f(x) = nu A x + H(x times.o x)
$
with the implicit midpoint rule (the reason for this choice is given after the recovery result),
$
  (x_(k+1) - x_k) / (Delta t) = f(m_k), quad m_k = (x_k + x_(k+1)) / 2,
$ <eq:midpoint>
with $Delta t = 0.01$, saving every step, so that $x_(k+1) = F(x_k)$ with $F$ defined implicitly by
@eq:midpoint. $A$ is the matrix of @sec:heat, so $nu A$ approximates $nu u_(w w)$, and $H$ is
constructed such that $(-H(x times.o x))_i$ approximates the product of $u$ and its first spatial
derivative at $w_i$ via central differences:
$
  u u_w(w_i, t) approx u(w_i, t) (u(w_(i+1), t) - u(w_(i-1), t)) / (2 Delta w).
$

*Reduced model.* Galerkin projection of @eq:midpoint gives a reduced step relation of the same
quadratic form,
$
  (hat(x)_(k+1) - hat(x)_k) / (Delta t) = hat(A) hat(m)_k + hat(H) (hat(m)_k times.o hat(m)_k),
  quad hat(A) = nu U_r^top A U_r, quad hat(H) = U_r^top H (U_r times.o U_r),
$ <eq:rom>
where $hat(m)_k = (hat(x)_k + hat(x)_(k+1)) slash 2$. OpInf keeps the form of @eq:rom but does not
use $A$ or $H$. Because $hat(m) times.o hat(m)$ repeats each product $hat(m)_i hat(m)_j$ twice, we
use the $r(r+1)/2$ distinct products, written $c(hat(m))$. The least-squares problem @eq:ls then has
one row per pair of consecutive snapshots,
$
  D = mat(hat(m)_1^top, c(hat(m)_1)^top; dots.v, dots.v; hat(m)_(K-1)^top, c(hat(m)_(K-1))^top),
  quad R = 1 / (Delta t) mat((hat(x)_2 - hat(x)_1)^top; dots.v; (hat(x)_K - hat(x)_(K-1))^top),
  quad hat(O) = [hat(A) med hat(H)],
$
so $D in RR^((K-1) times p)$ has $p = r + display(r(r+1)/2)$ columns, and its size and conditioning change
quickly with $r$.

*Recovery.* Does OpInf return the Galerkin operators of @eq:rom? We compare two choices of targets $R$:
- _Projected snapshots_ (what OpInf uses): $(hat(x)_(k+1) - hat(x)_k) slash Delta t$, which by
  @eq:midpoint equals $U_r^top f(m_k)$.
- _Re-projected data_ (a check that needs $f$, so it is intrusive): $U_r^top f(U_r hat(m)_k)$, that is, $f$ evaluated at
  the midpoint's projection onto the basis.
We empirically see that with re-projected data, OpInf recovers the Galerkin operators to $10^(-13)$ for $r <= 3$. With
projected snapshots, it lands $O(1)$ away (@fig:burgers, left).

_Why._ Substitute $x = U_r hat(m)$ into $f(x) = nu A x + H (x times.o x)$ and multiply by $U_r^top$.
Using $(U_r hat(m)) times.o (U_r hat(m)) = (U_r times.o U_r)(hat(m) times.o hat(m))$, we see
$
  U_r^top f(U_r hat(m))
  = underbrace(nu U_r^top A U_r, hat(A)) hat(m) + underbrace(U_r^top H (U_r times.o U_r), hat(H)) (hat(m) times.o hat(m)),
$
with $hat(A)$, $hat(H)$ the Galerkin operators of @eq:rom. So row $k$ of the re-projected $R$ equals
the Galerkin model applied to row $k$ of $D$, that is, $R = D hat(O)_"Gal"^top$ exactly. The
Galerkin operators therefore give zero residual in @eq:ls (with $lambda = 0$), the smallest
possible, and if $D$ has full column rank the minimizer is unique, so OpInf returns them, up to
rounding of size $kappa(D) epsilon$ @trefethen1997.

Projected snapshots instead give rows $U_r^top f(m_k)$, with $f$ evaluated at the true midpoint
rather than at its projection $U_r U_r^top m_k = U_r hat(m)_k$. The difference (the closure error)
is not of the form $hat(A) hat(m)_k + hat(H)(hat(m)_k times.o hat(m)_k)$, so no operators fit it
exactly, and the least-squares solution moves away from Galerkin.

*Note: Choice of integrator.* The argument above used @eq:midpoint to write the projected snapshots
as $U_r^top f(m_k)$, so that their only mismatch with the model is the closure error. This needs
the full model's step to have the same quadratic form as @eq:rom. One RK4 step of a quadratic $f$
has degree 16 in $x_k$, so with RK4 data a quadratic fit would also absorb a time-discretization
mismatch. In practice the integrator behind the data is unknown and the form is only approximate,
but to test recovery we choose implicit midpoint, which matches exactly using only consecutive
snapshots and $Delta t$. It is also A-stable, so $Delta t$ is set by accuracy. A continuous-time fit
to RK4 data predicts with error $4 times 10^(-2)$; the discrete fit reaches $5 times 10^(-4)$.

*Conditioning.* For heat, $kappa(D) = sigma_1 slash sigma_r$. The quadratic columns make Burgers'
$kappa(D)$ grow much faster: $1.5 times 10^(13)$ at $r = 6$, against $sigma_1 slash sigma_6 =
1.7 times 10^3$ for the linear columns alone, and past $1 slash epsilon$ at $r = 7$ (@fig:burgers, right).

Part of the conditioning is due to scaling, since products of small reduced coordinates give even smaller columns,
but these contributions are small.
By scaling every column to unit norm and computing $kappa(D) = 4.4 times 10^(10)$ at
$r = 6$, we see that the near linear dependence of the columns is the main contributor to poor conditioning.
Once $kappa(D) gt.tilde 1 slash epsilon$, $D$ is
numerically rank-deficient @trefethen1997, so the data no longer determines the operators.

This is also why
the solver matters since at $r = 5$, $kappa(D) = 1.7 times 10^(10)$, so $kappa(D^top D) = kappa(D)^2$
already exceeds $1 slash epsilon$ and Cholesky on the normal equations fails.

*Regularization.* With the SVD $D = sum_i sigma_i u_i w_i^top$, the normal equations
$(D^top D + lambda I) hat(o) = D^top b$ of @eq:ls give, for one column $b$ of $R$,
$
  hat(o)_lambda = sum_i f_i (u_i^top b) / sigma_i w_i, quad f_i = sigma_i^2 / (sigma_i^2 + lambda).
$
The filter factors $f_i$ are close to $1$ for $sigma_i >> sqrt(lambda)$ and close to $0$ for
$sigma_i << sqrt(lambda)$, so even $lambda = 10^(-12)$ matters when $kappa(D) = 10^(25)$ by
removing the directions that rounding has made meaningless.

We compare three ways to choose
$lambda$:
- _Generalized cross-validation_ (GCV) @golub1979 minimizes
  $G(lambda) = norm(D hat(O)_lambda^top - R)_F^2 slash (n - sum_i f_i)^2$ w.r.t. $lambda$, where $n = K - 1$ is the
  number of rows of $D$ and $sum_i f_i$ is the effective number of parameters. It approximates
  leave-one-out cross-validation using only the SVD of $D$.
- The _L-curve corner_ @hansen1992 is the point of maximum curvature of
  $(log norm(D hat(O)_lambda^top - R)_F, log norm(hat(O)_lambda)_F)$, the trade-off between fit and size.
- The _stability-based_ choice @mcquarrie2021 steps the ROM for each $lambda$ and, among those that
  stay bounded to $t = 4$, takes the smallest training error.
GCV and the L-curve look only at the regression; the stability choice looks at the ROM it produces.
@fig:lambda-rules compares them for every $r$. Only the stability choice gives a bounded ROM for
every $r$. GCV picks the smallest $lambda$ on our grid for $r >= 5$, and for $3 <= r <= 10$
(except $r = 7$) its ROM blows up or has error above $1$. The L-curve corner fails over the same
range, then settles at $lambda = 1.8 times 10^(-3)$ for $r >= 11$, which over-regularizes
($4.5 times 10^(-2)$). For $r >= 11$, GCV matches the stability choice (at $r = 15$,
$4.4 times 10^(-4)$ against $5.6 times 10^(-4)$). Even the stability choice stalls at
$3$--$5 times 10^(-2)$ for $5 <= r <= 10$.

#figure(
  image("/analysis/output/q4_selection_rules_vs_r.png"),
  caption: [The three rules for choosing $lambda$, for each $r$. Left: prediction error on
    $2 < t <= 4$ (gaps: the ROM blew up). Right: the $lambda$ each rule picks.],
) <fig:lambda-rules>

*ROM stability.* Only the stability choice keeps the ROM bounded for every $r$
(@fig:lambda-rules). Multiplying @eq:rom by $2 Delta t hat(m)_k^top$ gives
$
  norm(hat(x)_(k+1))^2 - norm(hat(x)_k)^2
  &= (hat(x)_(k+1) - hat(x)_k)^top (hat(x)_(k+1) + hat(x)_k) \
  &= (Delta t (hat(A) hat(m)_k + hat(H) (hat(m)_k times.o hat(m)_k)))^top (2 hat(m)_k) \
  &= 2 Delta t hat(m)_k^top hat(A) hat(m)_k + 2 Delta t hat(m)_k^top hat(H) (hat(m)_k times.o hat(m)_k).
$
(The second line substitutes @eq:rom for $hat(x)_(k+1) - hat(x)_k$ and $2 hat(m)_k$ for
$hat(x)_(k+1) + hat(x)_k$; the third uses $a^top b = b^top a$.)

So the norm decreases for any
$Delta t$ if $hat(m)^top hat(A) hat(m) < 0$ for all $hat(m) != 0$ and the quadratic term vanishes.
To check the first condition we cannot use the eigenvalues of $hat(A)$: it is not symmetric, and a
matrix with negative eigenvalues can still have $hat(m)^top hat(A) hat(m) > 0$ for some $hat(m)$.
Instead, since $hat(m)^top hat(A) hat(m) = 1/2 hat(m)^top (hat(A) + hat(A)^top) hat(m)$, the
condition holds exactly when the real symmetric matrix $hat(A) + hat(A)^top$ is negative definite,
which its real eigenvalues show. Galerkin does not satisfy both since the learned $hat(A) + hat(A)^top$
has an eigenvalue of $+0.64$ at $r = 15$, so stability is not guaranteed.

*More data.* We trained the operator on a snapshot matrix containing data from the same training
window from four different simulations with different initial conditions. This lowers $kappa(D)$ at $r = 15$
from $1.3 times 10^(25)$ to $4.5 times 10^(16)$, and the prediction error from
$5.6 times 10^(-4)$ to $9 times 10^(-6)$ on the original simulation.
(Initial conditions: $u_0 = sin(pi w) + c sin(2 pi w)$, $c in {0, 0.5, -0.5, 0.25}$.)

#figure(
  grid(
    columns: 2,
    gutter: 1em,
    image("/analysis/output/q1_operator_recovery.png"),
    image("/analysis/output/q2_conditioning.png"),
  ),
  caption: [Left: error of the learned operators against Galerkin, for re-projected and projected
    snapshot data. Right: $kappa(D)$ against $r$.],
) <fig:burgers>

= Einstein's Field Equations <sec:einstein>
We tried the Operator Inference approach on Einstein's Field Equations, aiming to learn a reduced-order
model only from published simulation data. The chosen simulation was of a binary black hole merger @sxs0305 @boyle2019.
We tried a linear and a quadratic reduced-order model.
The first phase of the simulation is called the inspiral wherein the black holes are spiraling inward 
toward each other. The second phase is called the ringdown, wherein the merged black hole settles into
a stable configuration.

*Data.* The simulation gives the gravitational-wave strain $h(t, theta, phi)$ on the sky, expanded
in spin-weighted spherical harmonics,
$
  h(t, theta, phi) = sum_(ell = 2)^infinity sum_(m = -ell)^ell h_(ell m)(t) attach(Y, bl: -2, br: ell m)(theta, phi).
$
Our state is the real and imaginary parts of the 70 coefficients $h_(ell m)(t)$ with $2 <= ell <= 8$ and $m != 0$, so $x in RR^140$. Because the harmonics are orthonormal, $norm(x)_2$
is the $L^2$ norm of $h$ over the sky. Time is in units of the total mass $M$ ($G = c = 1$), the
snapshot spacing is $Delta t = 0.5 M$, and $t_"peak"$ is the time of peak $|h_(22)|$. We do not have
the full model, only its snapshots, so there are no Galerkin operators to compare against.

*Models.* As for heat, the models are discrete in time with next-state targets: linear,
$hat(x)_(k+1) = hat(A) hat(x)_k$, and quadratic, $hat(x)_(k+1) = hat(A) hat(x)_k + hat(H) c(hat(x)_k)$.
We choose $lambda$ by hold-out: fit on the first 75% of the training window and keep the $lambda$
that best predicts the last 25%.

*Ringdown.* We train on $t - t_"peak" in [20, 50] M$ (61 snapshots) and predict to $80 M$. The linear
model reaches a prediction error of $9.6 times 10^(-2)$ at $r = 20$ ($kappa(D) = 1.9 times 10^3$). The
quadratic model reaches $9.5 times 10^(-2)$ at $r = 8$, but with $kappa(D) = 1.2 times 10^(13)$. The
eigenvalues $mu$ of the linear $hat(A)$ give continuous-time rates $log(mu) slash Delta t$, and the one
closest to the black hole's fundamental ringing frequency (the Kerr $(2,2,0)$ quasinormal mode
@berti2006, $-0.0858 + 0.5584 i$) matches it to within 0.5--2.3% for every $r$
(@fig:einstein, left). The match improves the later the training window starts: at $r = 16$ it is
15% for a window starting at the peak and 0.8% for one starting $30 M$ after it.


*Inspiral.* We train on $t - t_"peak" in [-392.5, -192.5] M$ (401 snapshots) and predict to
$-92.5 M$. The linear model has prediction error about $0.95$ for every $r$. The quadratic model does
best at $r = 6$ ($0.32$), gets worse at $r = 8$ ($0.74$), and blows up at $r = 10$, while $kappa(D)$
grows from $5 times 10^8$ to $4 times 10^(11)$ (@fig:einstein, right). At $r = 6$
(@fig:inspiral-h22) the quadratic model follows the true signal through training and the first
cycle after it, then loses amplitude; the linear model drifts out of phase within the first cycle.

#figure(
  grid(
    columns: 2,
    gutter: 1em,
    image("/einstein/output/ringdown_spectrum.png"),
    image("/einstein/output/inspiral_error_vs_r.png"),
  ),
  caption: [Left: continuous-time rates $log(mu) slash Delta t$ of the learned ringdown $hat(A)$
    ($r = 16$) and the Kerr quasinormal mode (stars). Right: inspiral prediction error against $r$
    (the quadratic model blew up at $r = 10$).],
) <fig:einstein>

*Why the ringdown is linear.* After the merger, the remnant is a single perturbed black hole, and
small perturbations obey the linearized field equations. Their solutions are sums of damped
oscillations $e^(lambda t)$, which is exactly what $hat(x)_(k+1) = hat(A) hat(x)_k$ produces, with
eigenvalues $mu = e^(lambda Delta t)$. So the linear form is the right one, and the quadratic terms
add nothing but ill-conditioning. A window that starts closer to the peak includes the nonlinear
transient of the merger, which is why the frequency match gets worse.

*Why a fixed model form fails for the inspiral.* Iterating a linear map gives each mode a fixed
frequency and growth rate. The inspiral instead chirps as the orbit shrinks, meaning the frequency and
amplitude both grow rapidly at leading order like $(t_c - t)^(-3 slash 8)$ and $(t_c - t)^(-1 slash 4)$, with
$t_c$ the merger time @maggiore2008. A linear model cannot produce this, and a quadratic one can only approximate
it over a short window before it drifts.

#figure(
  image("/einstein/output/inspiral_h22_waveform.png", width: 85%),
  caption: [Inspiral, $r = 6$: $"Re" h_(22)$ of the true signal and of the linear and quadratic
    models, over the training window and past it (dashed line).],
) <fig:inspiral-h22>

*Conditioning of the quadratic fit.* The conditioning story is similar to Burgers. One trajectory, and
$p = r + r(r+1) slash 2$ columns that are all smooth functions of $t$. The hold-out method chooses
$lambda = 10^(-12)$ for $r >= 6$, so the fit is barely regularized while $kappa(D)$ grows from
$5 times 10^8$ to $4 times 10^(11)$. Iterating a quadratic operator can make the state blow up, as it does at
$r = 10$.

*What could make it work.* A change of variables can make the chirp simple: at leading order
$omega^(-8 slash 3)$ decreases linearly in $t$ @maggiore2008, so in amplitude and frequency variables a
low-order model could be exact. Training on several simulations (other mass ratios and spins)
would reduce $kappa(D)$, as more initial conditions did for Burgers. Constraining $hat(H)$ to be
energy-preserving and stepping with implicit midpoint, as we did for Burgers, may also help bound the state.

#pagebreak()
#bibliography("refs.bib", style: "ieee")
