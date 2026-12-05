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

We start with the heat equation (Section 3), a linear problem where the OpInf model form is exact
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

#bibliography("refs.bib", style: "ieee")
