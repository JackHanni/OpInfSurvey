// Project writeup: Operator Inference through the lens of numerical linear algebra.
//
// Compile from the repository root, so figures in analysis/ and einstein/ can be found:
//   typst compile --root . writeup/main.typ
// (Figure paths starting with "/" are relative to that root.)

// ------------------------------------------------------------------ settings
#set document(title: "Operator Inference through the Lens of Numerical Linear Algebra")
#set page(paper: "us-letter", margin: 1in, numbering: "1")
#set text(font: "New Computer Modern", size: 11pt)
#set par(justify: true)
#set heading(numbering: "1.1")
#set math.equation(numbering: "(1)")
#show figure.caption: set text(size: 9.5pt)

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
+ *Solvers.* How do the normal equations, Householder QR and the SVD compare as the problem
  becomes ill-conditioned?
+ *Regularization.* How should the Tikhonov (regularization) parameter be chosen?
+ *Robustness.* How do noise and the choice of $r$ affect FOM predictions beyond the training data?

We start with the heat equation (@sec:heat), a linear problem where the OpInf model form is exact
and errors can be traced to the projection alone. We then answer these questions on Burgers'
equation (@sec:burgers), whose quadratic nonlinearity makes the least-squares problem much harder,
explain the answers with standard results on least squares (@sec:theory), and finally test the
method on a much harder problem: a published solution of Einstein's equations for two merging
black holes (@sec:einstein).

// ================================================================== 2
= Operator Inference <sec:opinf>

== Reduced basis
Let $x(t) in RR^n$ be the FOM state and collect $K$ snapshots in
$X = [x(t_1), dots, x(t_K)] in RR^(n times K)$. The ROM basis
$V in RR^(n times r)$ is formed by the first $r$ left singular vectors of $X$. By the
Eckart--Young theorem, it is the best rank-$r$ subspace for the snapshots in the Frobenius norm,
with projection error $norm(X - V V^top X)_F^2 = display(sum_(i > r)) sigma_i^2$. The reduced state is
$hat(x) = V^top x in RR^r$.

== Reduced model
For a FOM with a quadratic nonlinearity, $dot(x) = A x + H (x times.o x)$, Galerkin
projection gives a reduced model of the same form,
$
  dot(hat(x)) = hat(A) hat(x) + hat(H) (hat(x) times.o hat(x)),
  quad hat(A) = V^top A V, quad hat(H) = V^top H (V times.o V).
$ <eq:rom>
OpInf keeps the form of @eq:rom but does not use $A$ or $H$, hence it is non-intrusive. Because
$hat(x) times.o hat(x)$ repeats each product $hat(x)_i hat(x)_j$ twice, we use the
$r(r+1)/2$ distinct products, written $c(hat(x))$.

The ROM time derivatives $dot(hat(x))_k$ can be obtained by projecting the FOM time derivatives, $V^top f(x_k)$, or from finite differences of the reduced snapshots. The former requires access to the FOM $dot(x)$ snapshots, and results in unresolved-scale error which makes the least-squares problem inconsistent. The latter needs only the snapshots, but numerical differentiation adds an $O(Delta t^2)$ truncation error and $O(1/(Delta t))$ noise amplification. 

== The least-squares problem
Given reduced snapshots $hat(x)_k = V^top x(t_k)$ and their time derivatives
$dot(hat(x))_k$, OpInf solves
$
  min_(hat(O)) norm(D hat(O)^top - R)_F^2 + lambda norm(hat(O))_F^2,
  quad D = mat(hat(x)_1^top, c(hat(x)_1)^top; dots.v, dots.v; hat(x)_K^top, c(hat(x)_K)^top),
  quad R = mat(dot(hat(x))_1^top; dots.v; dot(hat(x))_K^top),
$ <eq:ls>
for $hat(O) = [hat(A) med hat(H)]$. The data matrix $D in RR^(K times p)$ has
$p = r + r(r+1)/2$ columns, so its size and conditioning change quickly with $r$. The problem
splits into $r$ independent least-squares problems $min_x norm(D x - b)_2$, one per row of
$hat(O)$, and it is enough to analyze one.

// ================================================================== 3
= Heat diffusion <sec:heat>

#todo[heat diffusion section]

// ================================================================== 4
= Burgers' equation <sec:burgers>

We solve the viscous Burgers' equation
$
  u_t + u u_x = nu u_(x x), quad x in [0, 1], quad u(x, 0) = sin(pi x), quad u(0, t) = u(1, t) = 0,
$
with $nu = 0.02$, using second-order centered differences on $n = 201$ grid points and explicit
RK4 in time integration. The discrete model is of the form $dot(x) = A x + H(x times.o x)$. We train on
$t in [0, 2]$ ($K = 201$ snapshots) and test predictions on $2 < t <= 4$.

// #todo[figure: FOM solution snapshots (burgers/output/burgers_snapshots.png) and singular value decay of $X$]

- *Recovery.* With re-projected data, OpInf recovers the Galerkin operators to $10^(-14)$ for
  $r <= 3$ and $10^(-5)$ at $r = 6$, and fails from $r = 7$ (@fig:burgers, left). With projected
  FOM derivatives, the closure error moves the operators $O(1)$ away from Galerkin.
- *Conditioning.* $kappa(D)$ passes $1 slash epsilon$ at $r = 7$ and reaches $2 times 10^(29)$ at
  $r = 18$, far beyond $(sigma_1 slash sigma_r)^2$: along a single trajectory the columns of $D$
  are nearly dependent (@fig:burgers, right).
- *Solvers.* QR and SVD errors follow $epsilon kappa$. The normal equations lose twice as many
  digits, and Cholesky fails for $r >= 6$.
- *Regularization.* At $r = 15$ the stability-based $lambda$ predicts best (error
  $4 times 10^(-2)$), the L-curve is close, and GCV fails (error $4.7$).
- *Robustness.* OpInf levels off at $10^(-3)$ training and $4 times 10^(-2)$ prediction error for
  $r >= 6$, while Galerkin keeps improving. Noise up to $10^(-4)$ has no effect.
- *More data.* Training on four initial conditions lowers $kappa(D)$ by $10^3$ to $10^(11)$ and the
  prediction error at $r = 15$ to $10^(-5)$.

The bottleneck is the information in the training data, not the solver.

#figure(
  grid(
    columns: 2,
    gutter: 1em,
    image("/analysis/output/q1_operator_recovery.png"),
    image("/analysis/output/q2_conditioning.png"),
  ),
  caption: [Left: error of the learned operators against the intrusive ones, for three sources
    of time-derivative data. Right: $kappa(D)$ against $r$.],
) <fig:burgers>

// ================================================================== 5
= Numerical linear algebra of the least-squares problem <sec:theory>

We write $kappa = kappa(D) = sigma_max (D) slash sigma_min (D)$, let $epsilon approx 1.1 times 10^(-16)$
be the unit roundoff, $theta$ the angle between $b$ and $"range"(D)$, and
$eta = (norm(D) norm(x)) / norm(D x)$. We assume $D$ has full column rank, which needs $K >= p$; in
our experiments $K = 201$ and $p <= 189$. The following standard results are quoted from Trefethen
and Bau @trefethen1997.

#figure(
  table(
    columns: (auto, 1fr, auto),
    align: (center, left, center),
    stroke: none,
    table.hline(),
    table.header([], [*Result*], [*Reference*]),
    table.hline(stroke: 0.5pt),
    [T1], [Conditioning of least squares:
      $kappa_(b -> x) = kappa / (eta cos theta)$,
      $kappa_(D -> x) = kappa + (kappa^2 tan theta) / eta$], [Thm 18.1],
    [T2], [Householder QR and the SVD solve are backward stable for least squares], [Lecs. 16, 19],
    [T3], [Forward error $lt.tilde$ condition number $times$ backward error], [Lec. 15],
    [T4], [$kappa(D^top D) = kappa^2$; the normal equations are not backward stable for least squares], [Lec. 19],
    [T5], [The distance from $D$ to the nearest rank-deficient matrix is $sigma_min (D)$], [Thm 5.8],
    table.hline(),
  ),
  caption: [Results used in the analysis. #todo[check theorem numbers against the book]],
) <tab:toolbox>

Combining T1--T3, a backward-stable solver has forward error
$
  norm(tilde(x) - x) / norm(x) lt.tilde (kappa + (kappa^2 tan theta) / eta) epsilon,
$ <eq:forward>
while the normal equations give $O(kappa^2 epsilon)$ even when $theta = 0$ (T4).

== Numerical rank
By T5, $D$ lies within $sigma_min$ of a rank-deficient matrix, and rounding its entries already
perturbs it by about $epsilon sigma_max$. Once $kappa gt.tilde 1 / epsilon approx 10^(16)$, $D$ is
numerically rank-deficient: the data no longer determine the operators, and @eq:forward gives
errors of order one. What OpInf needs is $kappa epsilon << 1$.

== Consistent data remove the $kappa^2$ term
#todo[prove that re-projected data lie in $"range"(D)$ ($theta = 0$), because the reduced Galerkin
model is exactly quadratic in $hat(x)$. Then @eq:forward reduces to $O(kappa epsilon)$, so any
$kappa^2$ behaviour seen with these data comes from the algorithm.]

== Projected derivatives and the closure error
#todo[with projected FOM derivatives, the residual is the closure error
$V^top f(x) - V^top f(V V^top x)$, so $theta > 0$ and the $kappa^2 tan theta$ term is active.
Compute $tan theta = norm(b - D x) / norm(D x)$ for a few $r$.]

== Tikhonov regularization
The regularized problem in @eq:ls is ordinary least squares with the stacked matrix
$D_lambda = mat(D; sqrt(lambda) I)$. Since $D_lambda^top D_lambda = D^top D + lambda I$, its
singular values are $sqrt(sigma_i^2 + lambda)$ and
$
  kappa(D_lambda) = sqrt((sigma_max^2 + lambda) / (sigma_min^2 + lambda))
  <= sqrt(1 + sigma_max^2 / lambda).
$
The price is bias. With the SVD $D = U Sigma W^top$, the regularized solution is
$
  x_lambda = sum_(i=1)^p (sigma_i^2) / (sigma_i^2 + lambda) dot (u_i^top b) / sigma_i w_i,
$
which agrees with $x$ in directions with $sigma_i^2 >> lambda$ and is shrunk to zero where
$sigma_i^2 << lambda$.
#todo[bound $norm(x - x_lambda)$ and connect to the plateau in @sec:burgers]

// ================================================================== 6
= Application: a binary black-hole merger <sec:einstein>

== Data
We apply OpInf to the published numerical-relativity simulation SXS:BBH:0305
@boyle2019 @sxs0305, a GW150914-like merger of two spinning black holes. We do not solve
Einstein's equations ourselves. The catalog publishes the gravitational-wave strain at infinity,
expanded in spin-weighted spherical harmonics,
$
  h(t, theta, phi) = sum_(ell >= 2) sum_(|m| <= ell) h_(ell m)(t) med attach(Y, bl: -2, br: ell m) (theta, phi),
$
and our state is $x(t) = [op("Re") h_(ell m); op("Im") h_(ell m)] in RR^(140)$ for the 70 modes
with $ell <= 8$ and $m != 0$. Because the harmonics are orthonormal, $norm(x)$ is the $L^2$ norm of
$h$ on the sphere. Time is in units of the total mass $M$ ($G = c = 1$); for a $65 M_⊙$
binary, $1 M approx 0.32$ ms. The $m = 0$ modes are left out: after merger they are dominated by
the gravitational-wave memory, a permanent offset that would swamp every norm.

#todo[short paragraph on the three phases (inspiral, merger, ringdown) and why the ringdown is
linear]

== Models
We fit two OpInf models in an $r$-dimensional POD basis of each training window: a linear one and a
quadratic one,
$
  dot(hat(x)) = hat(A) hat(x)
  quad "and" quad
  dot(hat(x)) = hat(A) hat(x) + hat(H) c(hat(x)),
  quad hat(A) in RR^(r times r), quad hat(H) in RR^(r times r(r+1) slash 2),
$ <eq:sxs-models>
with $r$ and $r + r(r+1) slash 2$ unknowns per row of $hat(O)$ respectively. Both are fitted to two
windows of the signal (times relative to the peak of $|h_(22)|$ at $t_"peak" = 3692.5 M$):
- *ringdown:* train on $t_"peak" + [20, 50] M$, predict $t_"peak" + (50, 80] M$;
- *inspiral:* train on $[3300, 3500] M$, predict $(3500, 3600] M$.
In each, $lambda$ is chosen from the training window only: fit on its first $75 %$ and pick the
$lambda$ whose ROM best forecasts the last $25 %$. The time derivatives come from differentiating
a spline through the published strain.

== Ringdown: a linear model recovers the black hole's ringing frequency
After merger the remnant is a perturbed Kerr black hole, and perturbation theory says the signal
is a sum of damped sinusoids, the quasinormal modes (QNMs),
$
  h_(ell m)(t) approx sum_n C_(ell m n) e^((-omega_(I,n) + i omega_(R,n)) t).
$
Each term satisfies $dot(h) = (-omega_I + i omega_R) h$, which in the real coordinates
$(op("Re") h, op("Im") h)$ is the linear system
$
  d / (d t) mat(op("Re") h; op("Im") h) = mat(-omega_I, -omega_R; omega_R, -omega_I) mat(op("Re") h; op("Im") h),
$ <eq:qnm-block>
with eigenvalues $-omega_I plus.minus i omega_R$. So the linear model in @eq:sxs-models has the
right form, and the eigenvalues of $hat(A)$ should contain the QNM frequencies. Trained on $t_"peak" + [20, 50] M$, OpInf predicts to
$t_"peak" + 80 M$ with error $0.10$ at $r = 20$. The eigenvalue of $hat(A)$ closest to the
$(2, 2, 0)$ Kerr QNM, $omega = -0.0858 plus.minus 0.5584 i$ from the fits of Berti et al.
@berti2006, agrees to within $2.5 %$ ($r = 2$) and $2.0 %$ ($r = 16$). Sliding the training window
later improves the agreement steadily, from about $15 %$ when training starts at the peak to
$0.8 %$ when it starts $30 M$ after (@fig:qnm): the signal becomes linear ringing over roughly
$20$--$30 M$.

#figure(
  image("/einstein/output/ringdown_qnm.png", width: 95%),
  caption: [Left: eigenvalues of the learned $hat(A)$ ($r = 16$) and the Kerr QNM. Right: relative
    difference between the closest eigenvalue and the QNM against the start of the training window.],
) <fig:qnm>

== Inspiral: the model form must match the physics
During the inspiral the frequency and amplitude rise (the "chirp"). A linear model cannot fit even
the training window, since a linear system has fixed frequencies. The quadratic model at $r = 6$
fits training to $0.8 %$ and predicts about half a cycle of $h_(22)$ accurately, then falls behind
the accelerating chirp, reaching $39 %$ error over the prediction window; for $r >= 8$ it overfits
($kappa(D) >= 4 times 10^(10)$) and blows up.

The reason is the form of the dynamics. Write $h_(22) = a e^(-i Phi)$ with frequency
$omega = dot(Phi)$. To leading (Newtonian) order the chirp obeys
$
  dot(omega) = k omega^(11 slash 3), quad a prop omega^(2 slash 3),
$
for a constant $k > 0$ set by the masses. Eliminating $a$ and $omega$ gives an equation for $h_(22)$
alone,
$
  dot(h)_(22) = (-i omega + 2 / 3 k omega^(8 slash 3)) h_(22), quad omega prop |h_(22)|^(3 slash 2),
$ <eq:chirp>
whose right-hand side contains $|h_(22)|^(3 slash 2)$ and $|h_(22)|^4$. That is not polynomial
in $(op("Re") h_(22), op("Im") h_(22))$, so neither model in @eq:sxs-models has the right form:
the linear model has fixed frequencies, and the quadratic one can only approximate @eq:chirp over
a short time. A lifting to new variables, such as the amplitude and frequency, would be needed.

#figure(
  grid(
    columns: 2,
    gutter: 0.6em,
    image("/writeup/figures/merger_3d_inspiral.png"),
    image("/writeup/figures/merger_3d_ringdown.png"),
  ),
  caption: [Stills from the 3D visualization (`einstein/animate_merger_3d.jl`): the simulation's
    black holes and the strain $h_+$ in the orbital plane at the retarded time, during the inspiral
    (left) and the ringdown (right). Wave height is exaggerated.],
) <fig:merger3d>

#figure(
  image("/writeup/figures/merger_3d_opinf_comparison.png", width: 100%),
  caption: [True strain (left) and OpInf (right), $41 M$ after the peak. The ringdown model
    reproduces the inner ripples; the outer rings, which show earlier times, lack the merger burst
    that the inspiral model could not produce.],
) <fig:opinf3d>

The data matrix tells the same story as for Burgers': one trajectory and a quadratic model give
$kappa(D)$ of $10^8$--$10^(12)$ already at $r = 6$--$8$.

// ================================================================== 7
= Conclusions

- With consistent data and small $r$, OpInf recovers the intrusive operators to near machine
  precision, and backward-stable solvers (QR, SVD) achieve the $O(kappa epsilon)$ accuracy that
  least-squares theory predicts. The normal equations square the condition number and break down
  for moderate $r$.
- The bottleneck is the information content of the training data, not the solver. A single
  trajectory makes the data matrix numerically rank-deficient by $r = 7$ for Burgers' equation;
  past $kappa approx 1 / epsilon$ no backward-stable solver can recover the operators. Several
  initial conditions fix this.
- Regularization trades conditioning for bias. A stability-based choice of $lambda$ works well;
  GCV fails because the "noise" is deterministic closure error.
- On a real binary black-hole merger, OpInf works when the physics matches the model form: a
  linear model of the ringdown recovers the Kerr quasinormal-mode frequency to within one percent.
  When it does not, as in the chirping inspiral, no regression can compensate.

#todo[future work: separate regularization of $hat(A)$ and $hat(H)$; lifted variables for the
inspiral; the PDEs on the roadmap (KdV, Navier--Stokes, NLS)]

#bibliography("refs.bib", style: "ieee")
