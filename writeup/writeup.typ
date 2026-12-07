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
+ *Solvers.* How do the normal equations, Householder QR and the SVD compare as the problem
  becomes ill-conditioned?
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
not know $F$ and infer a reduced model from the snapshots alone. We use the POD basis $V$ of
@sec:opinf, computed from $X_0$, whose SVD splits as
$
  X_0 = V Sigma_r W^top + V_perp Sigma_perp W_perp^top,
$
and the reduced data are $hat(X)_0 = V^top X_0 = Sigma_r W^top$ and $hat(X)_1 = V^top X_1$.

Because the full model is linear and discrete in time, the reduced model is the linear map
$hat(x)_(k+1) = hat(F) hat(x)_k$, and OpInf fits it by least squares,
$
  hat(F) = op("arg min", limits: #true)_(hat(F)) norm(hat(F) hat(X)_0 - hat(X)_1)_F.
$
Unlike the continuous-time model of @sec:opinf, this needs no time derivatives. Transposed, it reads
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
  &= V^top X_1 W Sigma_r^(-1)
    && "since" hat(X)_1 = V^top X_1 "and" hat(X)_0^+ = W Sigma_r^(-1) \
  &= V^top F X_0 W Sigma_r^(-1)
    && "since" X_1 = F X_0 \
  &= V^top F (V Sigma_r W^top + V_perp Sigma_perp W_perp^top) W Sigma_r^(-1) \
  &= V^top F V Sigma_r W^top W Sigma_r^(-1)
    + V^top F V_perp Sigma_perp W_perp^top W Sigma_r^(-1) \
  &= V^top F V
    && "since" W^top W = I "and" W_perp^top W = 0,
$
which is the intrusive Galerkin projection given $F$. Thus, with exact data, Operator Inference
recovers the Galerkin projection.

*Truncation error.* In the spectral norm, the Eckart--Young bound of @sec:opinf reads
$norm(X_0 - V V^top X_0)_2 = sigma_(r+1)$.

*Conditioning of $X -> V$.* By the $sin Theta$ theorem of Wedin and Davis--Kahan,
$
  norm(sin Theta) <= norm(E) / (sigma_r - sigma_(r+1)),
$
so the subspace error is inversely proportional to the singular-value gap.

#figure(
  image("figures/sin_theta.svg", width: 80%),
  caption: [Effect of the singular-value gap on subspace error.],
) <fig:sin-theta>

*Conditioning of $hat(X)_0 -> hat(F)$.* Least squares with
$hat(X)_0 = Sigma_r W^top = V^top X_0$, $kappa(hat(X)_0) = sigma_1 / sigma_r$, and the
residual is $0$.
- Central tradeoff: increasing $r$ shrinks $sigma_(r+1)$, but grows $sigma_1 / sigma_r$.
- For the heat equation, the $sigma_i$ decay fast, so it bites early.

*Stability of algorithms.* The LAPACK SVD is backward stable, so combined with the conditioning,
the forward error is $approx (epsilon_"mach" norm(X_0)) / (sigma_r - sigma_(r+1))$.

*Extension.* Let $tilde(x)_k$ be the ROM state predicted at step $k$. It is straightforward to split
up the error by splitting the space into two via the orthogonal projector $V V^top$:
$
  x_k - V tilde(x)_k
  &= (I - V V^top) x_k + V V^top x_k - V tilde(x)_k \
  &= (I - V V^top) x_k + V (V^top x_k - tilde(x)_k).
$

#todo[compare $hat(F)$ learned from noisy data (inject $eta$ noise) to the Galerkin projector. When
$hat(F)$ is symmetric, like $F$, what guarantees do we have about boundedness of the error? What do
we lose when $hat(F)$ gets perturbed, or when it isn't symmetric?]

#todo[value of symmetrizing?]

#todo[describe the error in the extension in terms of mismatched bases, in regimes where the
training bases are no longer sufficient.]

#todo[experiments: GAD-type decomposition of the above relation for the extension, showing where
the error comes from; also under noise injection.]

#bibliography("refs.bib", style: "ieee")
