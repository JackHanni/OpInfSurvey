// The first two sections of the writeup (Introduction, Operator Inference) on their own.
// Copied from main.typ on 2026-12-05; the references to later sections are plain text here.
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
+ *Regularization.* How should the Tikhonov (regularization) parameter be chosen?
+ *Robustness.* How do noise and the choice of $r$ affect FOM predictions beyond the training data?

We start with the heat equation (@sec:heat), a linear problem where the OpInf model form is exact
and errors can be traced to the projection alone. We then answer these questions on Burgers'
equation (Section 4), whose quadratic nonlinearity makes the least-squares problem much harder,
explain the answers with standard results on least squares (Section 5), and finally test the
method on a much harder problem: a published solution of Einstein's equations for two merging
black holes (Section 6).

// ================================================================== 2
= Operator Inference <sec:opinf>

== Reduced basis
Let $x(t) in RR^n$ be the FOM state and collect $K$ snapshots in
$X = [x(t_1), dots, x(t_K)] in RR^(n times K)$. The ROM basis
$U_r in RR^(n times r)$ is formed by the first $r$ left singular vectors of $X$. By the
Eckart--Young theorem, it is the best rank-$r$ subspace for the snapshots in the Frobenius norm,
with projection error $norm(X - U_r U_r^top X)_F^2 = display(sum_(i > r)) sigma_i^2$. The reduced state is
$hat(x) = U_r^top x in RR^r$.

== Learning the reduced operators
OpInf chooses the form of the reduced model: a sum of known functions of $hat(x)$, each multiplied
by an unknown operator, for example $hat(F) hat(x)$ for a linear model. The unknown operators are
collected in $hat(O)$ and fitted to the reduced snapshot data by least squares,
$
  min_(hat(O)) norm(D hat(O)^top - R)_F^2 + lambda norm(hat(O))_F^2,
$ <eq:ls>
where row $k$ of the data matrix $D$ holds the model's terms evaluated at the $k$-th reduced
snapshot, and row $k$ of $R$ holds what the model should produce there (built from the next
reduced state, @sec:heat and @sec:burgers).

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

We begin by considering a noise-free case for a reduced-order modeling problem that can be solved
with a straightforward linear solve. We consider the 1D heat equation, given by
$
  u_t = k u_(w w),
$
where $w$ is the spatial coordinate ($x$ is the discrete state). We generate our ground-truth data
numerically via forward Euler:
$
  x_(k+1) = x_k + Delta t A x_k = F x_k
$
for $F = (I + Delta t A)$. $A$ is constructed such that $(A x_k)_i$ approximates the second spatial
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
discretization since #todo[lambda condition].

With the $K$ snapshots of @sec:opinf, we split $X$ into the matrices of current and next states,
$X_0 = [x_1, dots, x_(K-1)]$ and $X_1 = [x_2, dots, x_K]$, so that $X_1 = F X_0$. We assume we do
not know $F$ and infer a reduced model from the snapshots alone. We use the POD basis $U_r$ of
@sec:opinf, computed from $X_0$, whose SVD splits as
$
  X_0 = U_r Sigma_r V_r^top + U_perp Sigma_perp V_perp^top,
$
and the reduced data are $hat(X)_0 = U_r^top X_0 = Sigma_r V_r^top$ and $hat(X)_1 = U_r^top X_1$.

Because the full model is linear and discrete in time, the reduced model is the linear map
$hat(x)_(k+1) = hat(F) hat(x)_k$, and OpInf fits it by least squares,
$
  hat(F) = op("arg min", limits: #true)_(hat(F)) norm(hat(F) hat(X)_0 - hat(X)_1)_F.
$
Because the model is discrete in time, no time derivatives are needed. Transposed, it reads
$hat(X)_0^top hat(F)^top = hat(X)_1^top$, which splits as in @sec:opinf into $r$ least-squares
problems, one per column of $hat(F)^top$, each with $r$ unknowns (@fig:opinf-lstsq).

#figure(
  image("figures/opinf_lstsq.svg", width: 80%),
  caption: [The least-squares problem for the discrete-time model: each column of
    $hat(X)_1^top$ is fit as $hat(X)_0^top$ times the corresponding column of $hat(F)^top$.],
) <fig:opinf-lstsq>

*Relationship of $hat(F)$ to Galerkin projection given $F$.* Note that from
$hat(X)_1 = hat(F) hat(X)_0$, the solution is given in closed form by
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
which is the intrusive Galerkin projection given $F$. Thus, with exact data, Operator Inference
recovers the Galerkin projection.

*Truncation error.* In the spectral norm, the Eckart--Young bound of @sec:opinf reads
$norm(X_0 - U_r U_r^top X_0)_2 = sigma_(r+1)$.

*Conditioning of $X -> U_r$.* By the $sin Theta$ theorem of Wedin and Davis--Kahan,
$
  norm(sin Theta) <= norm(E) / (sigma_r - sigma_(r+1)),
$
so the subspace error is inversely proportional to the singular-value gap.

#figure(
  image("figures/sin_theta.svg", width: 80%),
  caption: [Effect of the singular-value gap on subspace error.],
) <fig:sin-theta>

*Conditioning of $hat(X)_0 -> hat(F)$.* Least squares with
$hat(X)_0 = Sigma_r V_r^top = U_r^top X_0$, $kappa(hat(X)_0) = sigma_1 / sigma_r$, and the
residual is $0$.
- Central tradeoff: increasing $r$ shrinks $sigma_(r+1)$, but grows $sigma_1 / sigma_r$.
- For the heat equation, the $sigma_i$ decay fast, so it bites early.

*Stability of algorithms.* The LAPACK SVD is backward stable, so combined with the conditioning,
the forward error is $approx (epsilon_"mach" norm(X_0)) / (sigma_r - sigma_(r+1))$.

*Extension.* Let $tilde(x)_k$ be the ROM state predicted at step $k$. It is straightforward to split
up the error by splitting the space into two via the orthogonal projector $U_r U_r^top$:
$
  x_k - U_r tilde(x)_k
  &= (I - U_r U_r^top) x_k + U_r U_r^top x_k - U_r tilde(x)_k \
  &= (I - U_r U_r^top) x_k + U_r (U_r^top x_k - tilde(x)_k).
$

#todo[compare $hat(F)$ learned from noisy data (inject $eta$ noise) to the Galerkin projector. When
$hat(F)$ is symmetric, like $F$, what guarantees do we have about boundedness of the error? What do
we lose when $hat(F)$ gets perturbed, or when it isn't symmetric?]

#todo[value of symmetrizing?]

#todo[describe the error in the extension in terms of mismatched bases, in regimes where the
training bases are no longer sufficient.]

#todo[experiments: GAD-type decomposition of the above relation for the extension, showing where
the error comes from; also under noise injection.]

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

*Conditioning.* $kappa(D)$ is $1.5 times 10^(13)$ at $r = 6$ and passes $1 slash epsilon$ at $r = 7$
(@fig:burgers, right), so $D$ is numerically rank-deficient even though it is tall.

_Proof._ The argument has two parts: why $kappa(D)$ is large, and why that makes $D$ numerically
rank-deficient.

+ _Lower bounds._ For any unit vectors $e_i, e_j$, $sigma_max (D) >= norm(D e_j)$ and
  $sigma_min (D) <= norm(D e_i)$, so $kappa(D)$ is at least the ratio of the largest to the smallest
  column norm of $D$. By the same argument applied to $D v$ with $v$ supported on the linear
  columns, $kappa(D)$ is at least $kappa$ of the linear block $hat(M)^top$, whose singular values are
  close to the snapshot singular values, so $kappa(D) gt.tilde sigma_1 slash sigma_r$. The quadratic
  columns spread the scales further: column $hat(m)_i hat(m)_j$ scales like $sigma_i sigma_j$, which
  suggests $kappa(D) approx (sigma_1 slash sigma_r)^2$.
+ _Near dependence._ The measured $kappa(D)$ is far larger than that ($1.5 times 10^(13)$ against
  $(sigma_1 slash sigma_6)^2 = 2.9 times 10^6$ at $r = 6$), and scaling every column to unit norm
  still leaves $4.4 times 10^(10)$. So the columns are nearly linearly dependent, not just badly
  scaled. With one trajectory, every column is a smooth function of the single parameter $t$, much
  like the columns of a Vandermonde matrix.
+ _Numerical rank._ By the Eckart--Young theorem, the smallest perturbation $E$ that makes $D + E$
  rank-deficient has $norm(E)_2 = sigma_min (D)$. Storing $D$ in floating point already perturbs
  every entry by a relative $epsilon$, so $norm(E)_2 approx epsilon sigma_max (D)$. Once
  $sigma_min (D) lt.tilde epsilon sigma_max (D)$, that is $kappa(D) gt.tilde 1 slash epsilon$, a
  perturbation the size of rounding can make $D$ rank-deficient: the data no longer determine the
  operator in the direction of the smallest singular vector. $square$

This is why the solver matters here: with $kappa(D) = 1.7 times 10^(10)$ already at $r = 5$,
Cholesky on the normal equations fails, since forming $D^top D$ squares the condition number past
$1 slash epsilon$.

*Regularization.* With the SVD $D = sum_i sigma_i u_i w_i^top$, the normal equations
$(D^top D + lambda I) hat(o) = D^top b$ of @eq:ls give, for one column $b$ of $R$,
$
  hat(o)_lambda = sum_i f_i (u_i^top b) / sigma_i w_i, quad f_i = sigma_i^2 / (sigma_i^2 + lambda).
$
The filter factors $f_i$ are close to $1$ for $sigma_i >> sqrt(lambda)$ and close to $0$ for
$sigma_i << sqrt(lambda)$, so even $lambda = 10^(-12)$ matters when $kappa(D) = 10^(25)$: it
discards the directions that rounding has made meaningless. We compare three ways to choose
$lambda$:
- _Generalized cross-validation_ (GCV) @golub1979 minimizes
  $G(lambda) = norm(D hat(O)_lambda^top - R)_F^2 slash (n - sum_i f_i)^2$, where $n = K - 1$ is the
  number of rows of $D$ and $sum_i f_i$ is the effective number of parameters. It approximates
  leave-one-out cross-validation using only the SVD of $D$.
- The _L-curve corner_ @hansen1992 is the point of maximum curvature of
  $(log norm(D hat(O)_lambda^top - R)_F, log norm(hat(O)_lambda)_F)$, the trade-off between fit and size.
- The _stability-based_ choice @mcquarrie2021 steps the ROM for each $lambda$ and, among those that
  stay bounded to $t = 4$, takes the smallest training error.
GCV and the L-curve look only at the regression; the stability choice looks at the ROM it produces.
For $5 <= r <= 10$ the prediction error stalls at $3$--$5 times 10^(-2)$ for every $lambda$. At
$r = 15$, the stability choice ($lambda approx 10^(-12)$) and GCV both predict to about
$5 times 10^(-4)$, while the L-curve corner ($lambda = 1.8 times 10^(-3)$) over-regularizes
($4.5 times 10^(-2)$).

*ROM stability.* Every $lambda$ we tried gives a ROM that stays bounded to $t = 4$. Implicit midpoint
satisfies
$
  norm(hat(x)_(k+1))^2 - norm(hat(x)_k)^2
  = 2 Delta t (hat(m)_k^top hat(A) hat(m)_k + hat(m)_k^top hat(H) (hat(m)_k times.o hat(m)_k)),
$
which follows from multiplying @eq:rom by $2 hat(m)_k^top$. So the energy decreases for any $Delta t$
if $hat(A) + hat(A)^top$ is negative definite and $hat(H)$ conserves energy. At $r = 15$, Galerkin
nearly satisfies both; the learned operators satisfy neither ($hat(A) + hat(A)^top$ has an eigenvalue of
$+0.64$), so the boundedness is empirical.

*More data.* Training on four initial conditions lowers $kappa(D)$ at $r = 15$ by $10^9$ to
$4.5 times 10^(16)$, and the prediction error from $5.6 times 10^(-4)$ to $9 times 10^(-6)$.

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

#bibliography("refs.bib", style: "ieee")
