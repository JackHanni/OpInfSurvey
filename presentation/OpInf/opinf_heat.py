"""OpInf, visually: heat bar -> snapshot matrix -> SVD -> reduced basis.

Built as four independently-runnable checkpoint slides (per this repo's
checkpoint workflow); each `PartN` rebuilds the previous part's ending
state in its own `setup_partN()` so it renders standalone. Each part's
animation methods only use `self.*` attributes, so a later combined class
can call them back-to-back and skip the setups.

    cd OpInf
    ../venv/bin/manim -pql --disable_caching opinf_heat.py Part1HeatBar
"""

from manim import *
from manim_slides import Slide

config.background_color = BLACK

# ---------------------------------------------------------------------------
# Physics: u_t = kappa u_xx on [-5, 5], u(+-5) = 0, u(x, 0) = max(1 - x^2, 0).
# Solved exactly by a sine series (no time-stepping error, any t is cheap).
# ---------------------------------------------------------------------------
L_DOMAIN = 10.0
KAPPA = 0.1
T_FINAL = 10.0
N_MODES = 400
N_FINE = 300          # display resolution of the "continuous" bar
N_CELLS = 25          # discretization
N_SNAP = 50           # snapshots
R = 5                 # reduced rank

_xq = np.linspace(-5, 5, 4001)
_f0 = np.maximum(1 - _xq**2, 0)
_n = np.arange(1, N_MODES + 1)
_B = (2 / L_DOMAIN) * np.trapezoid(
    _f0[None, :] * np.sin(_n[:, None] * np.pi * (_xq[None, :] + 5) / L_DOMAIN), _xq, axis=1
)
_LAM = (_n * np.pi / L_DOMAIN) ** 2
X_FINE = -5 + (np.arange(N_FINE) + 0.5) * L_DOMAIN / N_FINE
X_CELL = -5 + (np.arange(N_CELLS) + 0.5) * L_DOMAIN / N_CELLS
_S = np.sin(np.outer(X_FINE + 5, _n) * np.pi / L_DOMAIN)


def u_fine(t):
    return _S @ (_B * np.exp(-KAPPA * _LAM * t))


def u_cells(t):
    # cell averages of the fine solution (N_FINE / N_CELLS = 20 per cell)
    return u_fine(t).reshape(N_CELLS, -1).mean(axis=1)


T_SNAP = np.linspace(0, T_FINAL, N_SNAP)
NK = N_SNAP - 1                     # columns of X_0 / X_1

# Snapshots come from an explicit finite-difference step x_{k+1} = F x_k
# (F symmetric tridiagonal), so X_1 = F X_0 holds exactly.  Starting from
# the cell averages of the initial condition, it stays within ~0.003 of
# the exact cell averages used by the continuous bar, i.e. invisible.
DT = T_FINAL / NK
DX = L_DOMAIN / N_CELLS
LAM_FD = KAPPA * DT / DX**2
F_FD = (np.eye(N_CELLS) * (1 - 2 * LAM_FD)
        + np.eye(N_CELLS, k=1) * LAM_FD + np.eye(N_CELLS, k=-1) * LAM_FD)


def fd_run(x0, steps):
    out = np.empty((len(x0), steps + 1))
    out[:, 0] = x0
    for k in range(steps):
        out[:, k + 1] = F_FD @ out[:, k]
    return out


SNAP = fd_run(u_cells(0), NK)                                   # N_CELLS x N_SNAP
X0_DATA, X1_DATA = SNAP[:, :-1], SNAP[:, 1:]


def snap_at(t):
    """Discrete state at continuous time t (linear between FD snapshots)."""
    s = np.clip(t / DT, 0, NK)
    k = min(int(np.floor(s)), NK - 1)
    a = s - k
    return SNAP[:, k] * (1 - a) + SNAP[:, k + 1] * a


U_FULL, S_VALS, VT_FULL = np.linalg.svd(X0_DATA)               # SVD of X_0
# sign convention: largest-magnitude entry of each left singular vector > 0
for _k in range(N_CELLS):
    if U_FULL[np.argmax(np.abs(U_FULL[:, _k])), _k] < 0:
        U_FULL[:, _k] *= -1
        VT_FULL[_k, :] *= -1
SIGMA_FULL = np.zeros((N_CELLS, NK))
SIGMA_FULL[:N_CELLS, :N_CELLS] = np.diag(S_VALS)

# reduced quantities
UR = U_FULL[:, :R]
XT0 = UR.T @ X0_DATA                 # \tilde X_0   (r x NK)
XT1 = UR.T @ X1_DATA                 # \tilde X_1
FHAT = UR.T @ F_FD @ UR              # \hat F       (r x r)
XT_SCALE = max(np.abs(XT0).max(), np.abs(XT1).max())
KRON = np.einsum("ik,jk->ijk", XT0, XT0).reshape(R * R, NK)   # column-wise x (x) x

# FOM vs ROM extrapolation (Part 7): train on [0, T_FINAL], run to T_EXT
EXT_FACTOR = 5
T_EXT = T_FINAL * EXT_FACTOR
N_EXT = NK * EXT_FACTOR
FOM_EXT = fd_run(SNAP[:, 0], N_EXT)
ROM_RS = [2, 3, 5]


def rom_run(r):
    Ur = U_FULL[:, :r]
    A0, A1 = Ur.T @ X0_DATA, Ur.T @ X1_DATA
    Fh = np.linalg.lstsq(A0.T, A1.T, rcond=None)[0].T            # OpInf linear solve
    q = Ur.T @ SNAP[:, 0]
    out = [Ur @ q]
    for _ in range(N_EXT):
        q = Fh @ q
        out.append(Ur @ q)
    return np.array(out).T


ROM_EXT = {r: rom_run(r) for r in ROM_RS}

# ---------------------------------------------------------------------------
# One colormap for everything: inferno for v >= 0, a cool ramp for v < 0,
# black at zero.  The (all-positive) heat data looks exactly like inferno;
# signed SVD factors stay readable.
# ---------------------------------------------------------------------------
_POS = np.array([[0, 0, 4], [50, 10, 94], [120, 28, 109], [188, 55, 84],
                 [237, 105, 37], [251, 182, 26], [252, 255, 164]], float) / 255
_NEG = np.array([[0, 0, 4], [12, 30, 90], [25, 80, 170], [60, 150, 220],
                 [170, 225, 250]], float) / 255


def _ramp(stops, v):
    v = np.clip(v, 0, 1) * (len(stops) - 1)
    i = np.minimum(np.floor(v).astype(int), len(stops) - 2)
    a = (v - i)[..., None]
    return stops[i] * (1 - a) + stops[i + 1] * a


def cmap_rgb(v):
    """v in [-1, 1] (array) -> rgb floats in [0, 1]."""
    v = np.asarray(v, float)
    return np.where((v >= 0)[..., None], _ramp(_POS, v), _ramp(_NEG, -v))


def cmap(v):
    return ManimColor.from_rgb(cmap_rgb(float(v)))


def heat_colors(values):
    return [ManimColor.from_rgb(c) for c in cmap_rgb(values)]


def norm_signed(A):
    return A / np.abs(A).max()


def sigma_display(A):
    """log scale for singular values: sigma/sigma_1 in [1e-5, 1] -> [0, 1]."""
    out = np.zeros_like(A)
    nz = A > 0
    out[nz] = np.clip(1 + np.log10(A[nz] / S_VALS[0]) / 5, 0, 1)
    return out


MODE_COLORS = [BLUE_C, GREEN_C, PINK, TEAL_C, PURPLE_B]

# ---------------------------------------------------------------------------
# Layout constants
# ---------------------------------------------------------------------------
BAR_W, BAR_H = 12.0, 0.7
BAR_TOP_Y = 3.0                      # bar center once moved up (part 2)
MAT_CW, MAT_CH = 0.2, 0.19           # snapshot-matrix cell size in part 2
MAT_LEFT, MAT_TOP = -6.0, 2.05
C_SVD = 0.09                         # square cell size in part 3
C_RED = 0.15                         # cell size of reduced factors
C_BASIS_W, C_BASIS_H = 0.55, 0.2     # cell size of U_r in part 4


def cell_grid(values, cw, ch, top_left, stroke=0.0):
    """VGroup of columns, each a VGroup of rows, of colored rectangles.
    values: (rows, cols) already in colormap units [-1, 1]."""
    rows, cols = values.shape
    x0, y0 = top_left[0], top_left[1]
    columns = VGroup()
    for j in range(cols):
        col = VGroup()
        for i in range(rows):
            r = Rectangle(width=cw * 1.01, height=ch * 1.01, stroke_width=stroke)
            r.set_fill(cmap(values[i, j]), opacity=1)
            r.move_to([x0 + (j + 0.5) * cw, y0 - (i + 0.5) * ch, 0])
            col.add(r)
        columns.add(col)
    return columns


def heat_image(values, cell):
    """Nearest-neighbour ImageMobject heatmap; values in [-1, 1]."""
    rgb = (cmap_rgb(values) * 255).astype(np.uint8)
    rgba = np.concatenate([rgb, np.full(rgb.shape[:2] + (1,), 255, np.uint8)], axis=2)
    img = ImageMobject(rgba)
    img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    img.stretch_to_fit_height(values.shape[0] * cell)
    img.stretch_to_fit_width(values.shape[1] * cell)
    return img


def outline(mob, color=GRAY_B, width=1.5, buff=0.0):
    return SurroundingRectangle(mob, buff=buff, color=color, stroke_width=width, corner_radius=0)


class OpInfBase(Slide):
    skip_reversing = True

    # ---------------- shared builders ----------------
    def build_bar(self, t0=0.0, center=ORIGIN):
        """Fine (300-strip) heat bar driven by self.t_tracker."""
        self.t_tracker = ValueTracker(t0)
        dx = BAR_W / N_FINE
        strips = VGroup(*[
            Rectangle(width=dx * 1.05, height=BAR_H, stroke_width=0)
            .move_to([-BAR_W / 2 + (k + 0.5) * dx, 0, 0])
            for k in range(N_FINE)
        ])

        def upd(m):
            for r, c in zip(m, heat_colors(u_fine(self.t_tracker.get_value()))):
                r.set_fill(c, opacity=1)

        upd(strips)
        strips.add_updater(upd)
        self.bar_strips = strips
        self.bar_outline = Rectangle(width=BAR_W, height=BAR_H, color=GRAY_B, stroke_width=2)
        self.bar = VGroup(strips, self.bar_outline).move_to(center)

        t_lbl = MathTex("t =", font_size=34)
        t_num = DecimalNumber(t0, num_decimal_places=2, font_size=34)
        self.t_label = VGroup(t_lbl, t_num)

        def upd_label(m):
            t_num.set_value(self.t_tracker.get_value())
            t_num.next_to(t_lbl, RIGHT, buff=0.15)
            m.next_to(self.bar_outline, UP, buff=0.15).align_to(self.bar_outline, RIGHT)

        upd_label(self.t_label)
        self.t_label.add_updater(upd_label)

    def build_blocks(self):
        """N_CELLS-cell discrete bar, colors driven by self.t_tracker."""
        cw = BAR_W / N_CELLS
        blocks = VGroup(*[
            Rectangle(width=cw, height=BAR_H, stroke_width=0)
            .move_to(self.bar_outline.get_left() + RIGHT * (k + 0.5) * cw)
            for k in range(N_CELLS)
        ])

        def upd(m):
            for r, c in zip(m, heat_colors(snap_at(self.t_tracker.get_value()))):
                r.set_fill(c, opacity=1)

        upd(blocks)
        blocks.add_updater(upd)
        self.blocks = blocks
        self.block_lines = VGroup(*[
            Line(self.bar_outline.get_left() + RIGHT * k * cw + UP * BAR_H / 2,
                 self.bar_outline.get_left() + RIGHT * k * cw + DOWN * BAR_H / 2,
                 stroke_width=2, color=WHITE)
            for k in range(1, N_CELLS)
        ]).set_z_index(3)
        self.bar_outline.set_z_index(3)

    def snapshot_column(self, k):
        col = cell_grid(SNAP[:, [k]], MAT_CW, MAT_CH, [MAT_LEFT + k * MAT_CW, MAT_TOP])[0]
        return col

    def frozen_blocks(self):
        """A static copy of the discrete bar (no updaters), stroked like the bar cells."""
        fb = self.blocks.copy().clear_updaters()
        for r in fb:
            r.clear_updaters()
        return fb

    def blocks_at(self, k):
        """Static copy of the discrete bar showing snapshot k's state."""
        fb = self.frozen_blocks()
        for r, c in zip(fb, heat_colors(SNAP[:, k])):
            r.set_fill(c, opacity=1)
        return fb

    # ---------------- SVD layout ----------------
    def svd_layout(self):
        """Positions for part 3: X on top, '= U Sigma V^T' below (top-aligned)."""
        c = C_SVD
        x_w, x_h = NK * c, N_CELLS * c
        row_top = 1.1
        eq_x = -6.3
        u_left = eq_x + 0.45
        s_left = u_left + N_CELLS * c + 0.35
        v_left = s_left + NK * c + 0.35
        return dict(
            x_center=np.array([s_left + x_w / 2, 3.65 - x_h / 2, 0]),
            u_tl=np.array([u_left, row_top, 0]),
            s_tl=np.array([s_left, row_top, 0]),
            v_tl=np.array([v_left, row_top, 0]),
            eq_pos=np.array([eq_x, row_top - N_CELLS * c / 2, 0]),
        )

    def place_tl(self, mob, tl):
        mob.move_to(tl + np.array([mob.width / 2, -mob.height / 2, 0]))
        return mob

    def build_svd_images(self):
        lay = self.svd_layout()
        c = C_SVD
        Un = norm_signed(U_FULL)
        Vn = norm_signed(VT_FULL)
        Sn = sigma_display(SIGMA_FULL)
        # split every factor into kept / discarded pieces up front, so the
        # reduction step can fade exactly the discarded parts.
        self.u_keep = self.place_tl(heat_image(Un[:, :R], c), lay["u_tl"])
        self.u_drop = self.place_tl(heat_image(Un[:, R:], c), lay["u_tl"] + RIGHT * R * c)
        self.s_keep = self.place_tl(heat_image(Sn[:R, :R], c), lay["s_tl"])
        self.s_drop_right = self.place_tl(heat_image(Sn[:R, R:], c), lay["s_tl"] + RIGHT * R * c)
        self.s_drop_bottom = self.place_tl(heat_image(Sn[R:, :], c), lay["s_tl"] + DOWN * R * c)
        self.v_keep = self.place_tl(heat_image(Vn[:R, :], c), lay["v_tl"])
        self.v_drop = self.place_tl(heat_image(Vn[R:, :], c), lay["v_tl"] + DOWN * R * c)

        def box(tl, rows, cols, color=GRAY_B, width=1.5):
            r = Rectangle(width=cols * c, height=rows * c, color=color, stroke_width=width)
            return self.place_tl(r, tl)

        self.u_box = box(lay["u_tl"], N_CELLS, N_CELLS)
        self.s_box = box(lay["s_tl"], N_CELLS, NK, color=WHITE, width=2.5)
        self.v_box = box(lay["v_tl"], NK, NK)
        for b in (self.u_box, self.s_box, self.v_box):
            b.set_z_index(4)
        self.eq_sign = MathTex("=", font_size=48).move_to(lay["eq_pos"])
        self.u_lbl = MathTex("U", font_size=36).next_to(self.u_box, DOWN, buff=0.2)
        self.s_lbl = MathTex(r"\Sigma", font_size=36).next_to(self.s_box, DOWN, buff=0.2)
        self.v_lbl = MathTex("V^{\\top}", font_size=36).next_to(self.v_box, RIGHT, buff=0.2).align_to(self.v_box, UP)

    def reduced_layout(self):
        c = C_RED
        top = 1.2
        eq_x = -5.6
        u_left = eq_x + 0.5
        s_left = u_left + R * c + 0.35
        v_left = s_left + R * c + 0.35
        return dict(
            u_tl=np.array([u_left, top, 0]),
            s_tl=np.array([s_left, top, 0]),
            v_tl=np.array([v_left, top, 0]),
            eq_pos=np.array([eq_x, top - N_CELLS * c / 2, 0]),
        )

    def scaled_to(self, mob, rows, cols, c, tl, ch=None):
        t = mob.copy()
        t.stretch_to_fit_height(rows * (ch or c)).stretch_to_fit_width(cols * c)
        return self.place_tl(t, tl)


    # ---------------- generic equation-building helpers ----------------
    @staticmethod
    def hrow(widths, gaps, cx=0.0):
        """Left x of each item in a centered horizontal row."""
        total = sum(widths) + sum(gaps)
        x = cx - total / 2
        lefts = []
        for i, w in enumerate(widths):
            lefts.append(x)
            x += w + (gaps[i] if i < len(gaps) else 0)
        return lefts

    def cells_at(self, values, cw, ch, left, cy, box_color=GRAY_B, box_width=1.5):
        """Cell-grid matrix (vertically centered on cy) + outline, as (cells, box)."""
        rows, cols = values.shape
        cells = cell_grid(values, cw, ch, [left, cy + rows * ch / 2])
        box = Rectangle(width=cols * cw, height=rows * ch, color=box_color, stroke_width=box_width)
        box.move_to([left + cols * cw / 2, cy, 0]).set_z_index(4)
        return cells, box

    def image_at(self, values, c, left, cy, box_color=GRAY_B, box_width=1.5):
        rows, cols = values.shape
        img = heat_image(values, c).move_to([left + cols * c / 2, cy, 0])
        box = Rectangle(width=cols * c, height=rows * c, color=box_color, stroke_width=box_width)
        box.move_to(img).set_z_index(4)
        return img, box

    def f_image_at(self, c, left, cy):
        """F: black, gray diagonal, white sub/super-diagonals (not the heat colormap)."""
        n = N_CELLS
        rgba = np.zeros((n, n, 4), np.uint8)
        rgba[..., 3] = 255
        idx = np.arange(n)
        rgba[idx, idx, :3] = 120
        rgba[idx[:-1], idx[:-1] + 1, :3] = 255
        rgba[idx[1:], idx[1:] - 1, :3] = 255
        img = ImageMobject(rgba)
        img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        img.stretch_to_fit_height(n * c).stretch_to_fit_width(n * c)
        img.move_to([left + n * c / 2, cy, 0])
        box = Rectangle(width=n * c, height=n * c, color=GRAY_B, stroke_width=1.5).move_to(img).set_z_index(4)
        return img, box

    @staticmethod
    def label_above(mob, tex, y, font_size=34, **kw):
        return MathTex(tex, font_size=font_size, **kw).move_to([mob.get_center()[0], y, 0])

    @staticmethod
    def squash_into(src, tgt):
        """Shrink/stretch src onto tgt's footprint while fading it out."""
        return (src.animate.stretch_to_fit_width(max(tgt.width, 1e-3))
                .stretch_to_fit_height(max(tgt.height, 1e-3)).move_to(tgt).set_opacity(0))

    @staticmethod
    def transposed_cells(values, cw, ch, left, cy):
        """Cell grid of values.T, flattened in the SAME order as the flattened
        grid of `values` (cell (i, j) <-> transposed cell (j, i)), so a
        Transform sends every entry to its transposed position."""
        rows, cols = values.shape
        tg = cell_grid(values.T, cw, ch, [left, cy + cols * ch / 2])   # tg[i] is column i of V^T
        return VGroup(*[tg[i][j] for j in range(cols) for i in range(rows)])

    @staticmethod
    def flat(cells):
        return VGroup(*[c for col in cells for c in col])

    @staticmethod
    def flip(mob):
        """Transpose-by-flip: 180 deg turn about the matrix's main diagonal."""
        return Rotate(mob, PI, axis=np.array([1.0, -1.0, 0.0]))


# ===========================================================================
# Part 0: title slide
# ===========================================================================
class Part0Title(OpInfBase):
    def construct(self):
        title = Tex("Reduced Order Modeling and Operator Inference", font_size=54)
        authors = Tex("Jack Hanni and Jackson Pond", font_size=36, color=GRAY_A)
        VGroup(title, authors).arrange(DOWN, buff=0.6)
        self.play(FadeIn(title), run_time=1.0)
        self.play(FadeIn(authors), run_time=0.8)
        self.wait(0.3)


# ===========================================================================
# Narration for sections 1 and 2 (Parts 1-8), ~90 s together, ~45 s each.
#
# Section 1: heat data -> snapshots -> SVD (Parts 1-4)
#  P1  "Here's a metal bar with a bump of heat in the middle, governed by the
#       heat equation. [click] Over ten seconds the heat spreads out and leaks
#       away through the ends."
#  P2  "To learn from it, we chop the bar into 25 cells, so the state is just
#       25 numbers. [clicks] Each moment in time becomes one column, and fifty
#       of them make the snapshot matrix X."
#  P3  "Each column is one time step after the one before it, so X_1 = F X_0,
#       where F is the dynamics we pretend not to know. [clicks] Take the SVD of
#       X_0, and keep only the first five singular vectors."
#  P4  "These five columns of U_r are smooth shapes, and every snapshot is
#       almost exactly a combination of them."
#
# Section 2: learning the reduced model (Parts 5-8)
#  P5  "Project the equation onto that basis: multiply by U_r transpose, slip in
#       U_r U_r^T, and the 25-by-25 problem collapses to a 5-by-5 one,
#       X~_1 = F^ X~_0."
#  P6  "F^ is the unknown. Transpose, and each column of F^T is its own ordinary
#       least-squares fit, all against the same data matrix X~_0^T."
#  P7  "Train on the first ten seconds, then let it run to fifty. With r = 5 the
#       ROM stays close to the full model; with fewer modes it drifts."
#  P8  "For nonlinear dynamics, add a quadratic term: stack X~_0 with its
#       Kronecker product, and it's the same least-squares solve, just with
#       more unknowns."
# ===========================================================================


# ===========================================================================
# Part 1: the continuous heat bar
# ===========================================================================
class Part1HeatBar(OpInfBase):
    def construct(self):
        self.part1()

    def part1(self):
        self.build_bar(0.0)
        self.number_line = NumberLine(
            x_range=[-5, 5, 1], length=BAR_W, include_numbers=True, font_size=26,
            stroke_width=2, color=GRAY_B,
        ).next_to(self.bar, DOWN, buff=0.2)
        title = Tex("Heat equation: ", r"$u_t = \kappa\, u_{xx}$", font_size=40).to_edge(UP, buff=0.6)
        ic = MathTex(r"u(x, 0) = \max(1 - x^2,\, 0)", font_size=34).next_to(self.number_line, DOWN, buff=0.5)
        self.p1_text = VGroup(title, ic)

        self.play(FadeIn(self.bar), FadeIn(self.number_line), FadeIn(self.t_label))
        self.play(FadeIn(title), Write(ic))
        self.next_slide()

        # 10 s of simulation, shown at 2x speed.
        self.play(self.t_tracker.animate.set_value(T_FINAL), run_time=5, rate_func=linear)
        self.wait(0.3)


# ===========================================================================
# Part 2: discretize + build the snapshot matrix
# ===========================================================================
class Part2Snapshots(OpInfBase):
    def construct(self):
        self.setup_part2()
        self.part2()

    def setup_part2(self):
        """Rebuild Part 1's final frame."""
        self.build_bar(T_FINAL)
        self.number_line = NumberLine(
            x_range=[-5, 5, 1], length=BAR_W, include_numbers=True, font_size=26,
            stroke_width=2, color=GRAY_B,
        ).next_to(self.bar, DOWN, buff=0.2)
        title = Tex("Heat equation: ", r"$u_t = \kappa\, u_{xx}$", font_size=40).to_edge(UP, buff=0.6)
        ic = MathTex(r"u(x, 0) = \max(1 - x^2,\, 0)", font_size=34).next_to(self.number_line, DOWN, buff=0.5)
        self.p1_text = VGroup(title, ic)
        self.add(self.bar, self.number_line, self.t_label, self.p1_text)
        self.wait(0.1)

    def part2(self):
        # --- rewind, move bar to top --------------------------------------
        self.play(self.t_tracker.animate.set_value(0), run_time=1.5)
        self.play(
            FadeOut(self.p1_text), FadeOut(self.number_line),
            self.bar.animate.move_to(UP * BAR_TOP_Y),
            run_time=1.2,
        )
        self.next_slide()

        # --- discretize: fine strips take on their cell's average -----------
        self.build_blocks()
        target = self.bar_strips.copy().clear_updaters()
        per = N_FINE // N_CELLS
        for k, r in enumerate(target):
            r.set_fill(self.blocks[k // per].get_fill_color(), opacity=1)
        self.bar_strips.clear_updaters()
        self.play(
            Transform(self.bar_strips, target),
            LaggedStart(*[Create(l) for l in self.block_lines], lag_ratio=0.05),
            run_time=1.5,
        )
        # swap fine strips for the N_CELLS (visually identical) blocks
        self.remove(self.bar_strips)
        self.add(self.blocks, self.block_lines, self.bar_outline)
        self.next_slide()

        # --- first column: x(t_0) ------------------------------------------
        self.mat_outline = Rectangle(
            width=N_SNAP * MAT_CW, height=N_CELLS * MAT_CH, color=GRAY_B, stroke_width=1.5
        )
        self.mat_outline.move_to([MAT_LEFT + N_SNAP * MAT_CW / 2, MAT_TOP - N_CELLS * MAT_CH / 2, 0])
        self.mat_outline.set_z_index(3)
        self.snap_cols = []
        col0 = self.snapshot_column(0)
        # One click builds the whole matrix: two slow columns, then accelerating.
        self.play(Create(self.mat_outline), run_time=0.6)
        self.play(ReplacementTransform(self.frozen_blocks(), col0, path_arc=-0.6), run_time=1.3)
        self.snap_cols.append(col0)

        # --- one step forward, then copy -----------------------------------
        self.play(self.t_tracker.animate.set_value(T_SNAP[1]), run_time=0.7)
        col1 = self.snapshot_column(1)
        self.play(ReplacementTransform(self.frozen_blocks(), col1, path_arc=-0.6), run_time=1.0)
        self.snap_cols.append(col1)

        # --- three more: step the bar to t_k, then fly a copy into column k
        for k in range(2, 5):
            self.play(self.t_tracker.animate.set_value(T_SNAP[k]), run_time=0.45, rate_func=linear)
            col = self.snapshot_column(k)
            self.play(ReplacementTransform(self.frozen_blocks(), col), run_time=0.45)
            self.snap_cols.append(col)

        # --- the rest, rapid: each beat steps the bar AND flies that state's
        # column at once (the flying copy is built directly from u(t_k), so it
        # doesn't depend on the bar having finished its step).
        for k in range(5, N_SNAP):
            col = self.snapshot_column(k)
            self.play(
                self.t_tracker.animate.set_value(T_SNAP[k]),
                ReplacementTransform(self.blocks_at(k), col),
                run_time=0.1, rate_func=linear,
            )
            self.snap_cols.append(col)
        self.X = VGroup(*self.snap_cols)
        self.add(self.X)   # consolidate: purge independent top-level duplicates

        self.x_label = MathTex(rf"X \in \mathbb{{R}}^{{{N_CELLS} \times {N_SNAP}}}", font_size=38).next_to(
            self.mat_outline, DOWN, buff=0.3
        )
        self.play(Write(self.x_label))
        self.wait(0.3)


# ===========================================================================
# Part 3: X_1 = F X_0, then SVD of X_0, then reduced SVD (r = 5)
# ===========================================================================
class Part3SVD(OpInfBase):
    def construct(self):
        self.setup_part3()
        self.part3()

    def setup_part3(self):
        """Rebuild Part 2's final frame."""
        self.build_bar(T_FINAL)
        self.bar.move_to(UP * BAR_TOP_Y)
        self.build_blocks()
        self.remove(self.bar_strips)
        self.mat_outline = Rectangle(
            width=N_SNAP * MAT_CW, height=N_CELLS * MAT_CH, color=GRAY_B, stroke_width=1.5
        )
        self.mat_outline.move_to([MAT_LEFT + N_SNAP * MAT_CW / 2, MAT_TOP - N_CELLS * MAT_CH / 2, 0])
        self.mat_outline.set_z_index(3)
        self.X = VGroup(*[self.snapshot_column(k) for k in range(N_SNAP)])
        self.x_label = MathTex(rf"X \in \mathbb{{R}}^{{{N_CELLS} \times {N_SNAP}}}", font_size=38).next_to(
            self.mat_outline, DOWN, buff=0.3
        )
        self.add(self.blocks, self.block_lines, self.bar_outline, self.t_label,
                 self.mat_outline, self.X, self.x_label)
        self.wait(0.1)

    def part3(self):
        c = C_SVD
        # --- bar out, X up (small) -------------------------------------------
        self.blocks.clear_updaters()
        self.t_label.clear_updaters()
        self.play(FadeOut(VGroup(self.blocks, self.block_lines, self.bar_outline, self.t_label)),
                  FadeOut(self.x_label))
        X_full = VGroup(self.X, self.mat_outline)
        self.play(
            X_full.animate.stretch_to_fit_width(N_SNAP * c).stretch_to_fit_height(N_CELLS * c)
            .move_to([0, 3.7 - N_CELLS * c / 2, 0]),
            run_time=1.5,
        )
        x_name = MathTex("X", font_size=40).next_to(self.mat_outline, LEFT, buff=0.3)
        self.play(FadeIn(x_name))
        self.next_slide()

        # --- X_1 = F X_0: columns 1.. and ..-2 of X fly down -----------------
        cy = -0.9
        L = self.hrow([NK * c, N_CELLS * c, NK * c], [0.8, 0.12])
        x1_cells, x1_box = self.cells_at(X1_DATA, c, c, L[0], cy)
        f_img, f_box = self.f_image_at(c, L[1], cy)
        x0_cells, x0_box = self.cells_at(X0_DATA, c, c, L[2], cy)
        eq = MathTex("=", font_size=44).move_to([(L[0] + NK * c + L[1]) / 2, cy, 0])
        ly = cy + N_CELLS * c / 2 + 0.35
        lbl_x1 = self.label_above(x1_box, "X_1", ly)
        lbl_f = self.label_above(f_box, "F", ly)
        lbl_x0 = self.label_above(x0_box, "X_0", ly)
        self.play(TransformFromCopy(VGroup(*self.X[1:]), x1_cells), Create(x1_box), FadeIn(lbl_x1), run_time=1.6)
        self.play(TransformFromCopy(VGroup(*self.X[:-1]), x0_cells), Create(x0_box), FadeIn(lbl_x0), run_time=1.6)
        self.play(Write(eq), FadeIn(f_img), Create(f_box), Write(lbl_f))
        self.next_slide()

        # --- the same SVD, now of X_0 --------------------------------------------
        lay = self.svd_layout()
        self.play(FadeOut(VGroup(X_full, x_name, x1_cells, x1_box, lbl_x1, eq, f_box, lbl_f)),
                  FadeOut(f_img))
        x0_grp = VGroup(x0_cells, x0_box)
        tgt = x0_grp.copy().move_to(lay["x_center"])
        name_tgt = MathTex("X_0", font_size=40).next_to(tgt, LEFT, buff=0.3)
        self.play(Transform(x0_grp, tgt), Transform(lbl_x0, name_tgt), run_time=1.3)
        self.X, self.mat_outline, self.x_name = x0_cells, x0_box, lbl_x0
        self.next_slide()

        self.build_svd_images()
        u_parts = Group(self.u_keep, self.u_drop, self.u_box)
        s_parts = Group(self.s_keep, self.s_drop_right, self.s_drop_bottom, self.s_box)
        v_parts = Group(self.v_keep, self.v_drop, self.v_box)
        self.play(Write(self.eq_sign))
        self.play(LaggedStart(
            AnimationGroup(FadeIn(u_parts, shift=0.2 * DOWN), Write(self.u_lbl)),
            AnimationGroup(FadeIn(s_parts, shift=0.2 * DOWN), Write(self.s_lbl)),
            AnimationGroup(FadeIn(v_parts, shift=0.2 * DOWN), Write(self.v_lbl)),
            lag_ratio=0.6), run_time=3)
        self.next_slide()

        # --- reduced SVD, r = 5 -------------------------------------------------
        hl_kw = dict(color=YELLOW, stroke_width=3, buff=0.0, corner_radius=0)
        hls = VGroup(
            SurroundingRectangle(self.u_keep, **hl_kw),
            SurroundingRectangle(self.s_keep, **hl_kw),
            SurroundingRectangle(self.v_keep, **hl_kw),
        ).set_z_index(5)   # stay above the fading pieces (animated mobjects paint on top)
        r_note = MathTex("r = 5", font_size=40, color=YELLOW).next_to(self.s_box, DOWN, buff=0.75)
        self.play(LaggedStart(*[Create(h) for h in hls], lag_ratio=0.3), Write(r_note), run_time=1.5)
        self.play(
            FadeOut(Group(self.u_drop, self.s_drop_right, self.s_drop_bottom, self.v_drop)),
            FadeOut(VGroup(self.u_lbl, self.s_lbl, self.v_lbl)),
            run_time=1.2,
        )

        rl = self.reduced_layout()
        cr = C_RED
        new_u = self.scaled_to(self.u_keep, N_CELLS, R, cr, rl["u_tl"])
        new_s = self.scaled_to(self.s_keep, R, R, cr, rl["s_tl"])
        new_v = self.scaled_to(self.v_keep, R, NK, cr, rl["v_tl"])
        new_ub = outline(new_u)
        new_sb = outline(new_s, color=WHITE, width=2.5)
        new_vb = outline(new_v)
        approx = MathTex(r"\approx", font_size=48).move_to(rl["eq_pos"])
        # yellow highlights out quickly FIRST, so they don't linger over the resize
        self.play(FadeOut(hls), FadeOut(r_note), run_time=0.3)
        self.play(
            Transform(self.u_keep, new_u), Transform(self.s_keep, new_s), Transform(self.v_keep, new_v),
            Transform(self.u_box, new_ub), Transform(self.s_box, new_sb), Transform(self.v_box, new_vb),
            Transform(self.eq_sign, approx),
            run_time=1.8,
        )
        self.ur_lbl = MathTex("U_r", font_size=36).next_to(self.u_box, DOWN, buff=0.2)
        self.sr_lbl = MathTex(r"\Sigma_r", font_size=36).next_to(self.s_box, DOWN, buff=0.2)
        self.vr_lbl = MathTex("V_r^{\\top}", font_size=36).next_to(self.v_box, DOWN, buff=0.2)
        self.play(Write(self.ur_lbl), Write(self.sr_lbl), Write(self.vr_lbl))
        self.wait(0.3)


# ===========================================================================
# Part 4: the 5 columns of U_r as a new basis
# ===========================================================================
class Part4Basis(OpInfBase):
    def construct(self):
        self.setup_part4()
        self.part4()

    def setup_part4(self):
        """Rebuild Part 3's final frame."""
        lay = self.svd_layout()
        c = C_SVD
        self.X = cell_grid(X0_DATA, c, c, lay["x_center"] + np.array([-NK * c / 2, N_CELLS * c / 2, 0]))
        self.mat_outline = outline(self.X)
        self.x_name = MathTex("X_0", font_size=40).next_to(self.mat_outline, LEFT, buff=0.3)
        self.build_svd_images()
        rl = self.reduced_layout()
        cr = C_RED
        self.u_keep = self.scaled_to(self.u_keep, N_CELLS, R, cr, rl["u_tl"])
        self.s_keep = self.scaled_to(self.s_keep, R, R, cr, rl["s_tl"])
        self.v_keep = self.scaled_to(self.v_keep, R, NK, cr, rl["v_tl"])
        self.u_box = outline(self.u_keep)
        self.s_box = outline(self.s_keep, color=WHITE, width=2.5)
        self.v_box = outline(self.v_keep)
        self.eq_sign = MathTex(r"\approx", font_size=48).move_to(rl["eq_pos"])
        self.ur_lbl = MathTex("U_r", font_size=36).next_to(self.u_box, DOWN, buff=0.2)
        self.sr_lbl = MathTex(r"\Sigma_r", font_size=36).next_to(self.s_box, DOWN, buff=0.2)
        self.vr_lbl = MathTex("V_r^{\\top}", font_size=36).next_to(self.v_box, DOWN, buff=0.2)
        self.add(self.X, self.mat_outline, self.x_name, self.eq_sign,
                 self.u_keep, self.s_keep, self.v_keep, self.u_box, self.s_box, self.v_box,
                 self.ur_lbl, self.sr_lbl, self.vr_lbl)
        self.wait(0.1)

    # shared with Part 5's setup
    def basis_grid(self):
        tl = np.array([-6.4, N_CELLS * C_BASIS_H / 2 - 0.3, 0])
        return cell_grid(norm_signed(U_FULL)[:, :R], C_BASIS_W, C_BASIS_H, tl)

    def basis_col_labels(self, cells):
        return VGroup(*[
            MathTex(f"u_{i + 1}", font_size=34, color=MODE_COLORS[i]).next_to(cells[i], UP, buff=0.2)
            for i in range(R)
        ])

    def basis_axes(self):
        ymax = 0.6
        axes = Axes(
            x_range=[-5, 5, 1], y_range=[-ymax, ymax, 0.3], x_length=7.8, y_length=5.2,
            axis_config={"stroke_color": GRAY_B, "stroke_width": 2, "tip_height": 0.18, "tip_width": 0.14},
            x_axis_config={"numbers_to_include": [-5, 0, 5], "font_size": 26},
            y_axis_config={"numbers_to_include": [-0.6, 0, 0.6], "font_size": 24,
                           "decimal_number_config": {"num_decimal_places": 1}},
        ).move_to([2.1, -0.3, 0])
        x_lbl = MathTex("x", font_size=32).next_to(axes.x_axis.get_end(), RIGHT, buff=0.15)
        return axes, x_lbl

    def basis_curve(self, axes, i):
        vals = U_FULL[:, i]
        pts = [axes.c2p(X_CELL[j], vals[j]) for j in range(N_CELLS)]
        dots = VGroup(*[Dot(p, radius=0.06, color=MODE_COLORS[i]) for p in pts])
        line = VMobject(color=MODE_COLORS[i], stroke_width=3).set_points_as_corners(pts)
        return line, dots

    def part4(self):
        # swap the U_r image for an identical grid of cells (so each entry can fly)
        Un = norm_signed(U_FULL)
        ur_cells = cell_grid(Un[:, :R], C_RED, C_RED, self.u_keep.get_corner(UL))
        self.remove(self.u_keep)
        self.add(ur_cells, self.u_box)

        # --- everything else out, U_r to the left, bigger -----------------
        self.play(FadeOut(Group(
            self.X, self.mat_outline, self.x_name, self.eq_sign, self.s_keep, self.v_keep,
            self.s_box, self.v_box, self.ur_lbl, self.sr_lbl, self.vr_lbl,
        )))
        grid_target = self.basis_grid()
        box_target = outline(grid_target)
        self.play(Transform(ur_cells, grid_target), Transform(self.u_box, box_target), run_time=1.5)
        col_lbls = self.basis_col_labels(ur_cells)
        self.play(FadeIn(col_lbls))

        axes, x_lbl = self.basis_axes()
        self.play(Create(axes), FadeIn(x_lbl))
        self.next_slide()

        # --- one click plots all five singular vectors, overlapping ----------
        # Each: highlight its column, its entries fly to the plot as points,
        # the curve draws through them, the highlight fades.  ScaleInPlace (not
        # .animate) so each scale target is computed when its step starts, not
        # when the Succession is built.
        # Flying copies start as exact copies sitting on their cells (so they're
        # invisible until they move); the final dots are swapped in afterwards.
        seqs, curves, fliers = [], [], VGroup()
        for i in range(R):
            hl = SurroundingRectangle(ur_cells[i], color=MODE_COLORS[i], buff=0.04, stroke_width=4,
                                      corner_radius=0)
            line, dots = self.basis_curve(axes, i)
            flies = VGroup(*[ur_cells[i][j].copy() for j in range(N_CELLS)])
            fliers.add(flies)
            seqs.append(Succession(
                AnimationGroup(Create(hl), ScaleInPlace(col_lbls[i], 1.25), run_time=0.3),
                LaggedStart(*[Transform(fl, dots[j].copy()) for j, fl in enumerate(flies)],
                            lag_ratio=0.05, run_time=0.8),
                AnimationGroup(Create(line), FadeOut(hl), ScaleInPlace(col_lbls[i], 1 / 1.25), run_time=0.4),
            ))
            curves.append(VGroup(line, dots))
        self.play(LaggedStart(*seqs, lag_ratio=0.45))
        self.remove(fliers)
        self.add(*curves)
        self.wait(0.3)
        self.ur_cells, self.col_lbls, self.axes, self.x_lbl, self.curves = ur_cells, col_lbls, axes, x_lbl, curves


# ===========================================================================
# Part 5: project X_1 = F X_0 onto U_r  ->  \tilde X_1 = \hat F \tilde X_0
# ===========================================================================
C_PROJ = 0.055        # cell size of the long projected equation
C_TILDE = 0.1         # cell size of \tilde X_1 = \hat F \tilde X_0
TILDE_CY = -0.3


class Part5Reduce(Part4Basis):
    def construct(self):
        self.setup_part5()
        self.part5()

    def setup_part5(self):
        """Rebuild Part 4's final frame."""
        self.ur_cells = self.basis_grid()
        self.u_box = outline(self.ur_cells)
        self.col_lbls = self.basis_col_labels(self.ur_cells)
        self.axes, self.x_lbl = self.basis_axes()
        self.curves = [VGroup(*self.basis_curve(self.axes, i)) for i in range(R)]
        self.add(self.ur_cells, self.u_box, self.col_lbls, self.axes, self.x_lbl, *self.curves)
        self.wait(0.1)

    def tilde_equation(self):
        """The reduced equation (cell grids); shared with the setup of Part 6."""
        c, cy = C_TILDE, TILDE_CY
        L = self.hrow([NK * c, R * c, NK * c], [0.8, 0.12])
        xt1 = self.cells_at(XT1 / XT_SCALE, c, c, L[0], cy)
        fh = self.cells_at(FHAT / np.abs(FHAT).max(), c, c, L[1], cy)
        xt0 = self.cells_at(XT0 / XT_SCALE, c, c, L[2], cy)
        eq = MathTex("=", font_size=44).move_to([(L[0] + NK * c + L[1]) / 2, cy, 0])
        ly = cy + R * c / 2 + 0.4
        lbls = VGroup(self.label_above(xt1[1], r"\tilde{X}_1", ly),
                      self.label_above(fh[1], r"\hat{F}", ly),
                      self.label_above(xt0[1], r"\tilde{X}_0", ly))
        return xt1, fh, xt0, eq, lbls

    def part5(self):
        c, cy = C_PROJ, -1.2
        Un_r = norm_signed(U_FULL)[:, :R]
        # --- plot out, U_r to the top; X_1 = F X_0 appears with room for U_r's
        cu = 0.1
        top_cells, top_box = self.cells_at(Un_r, cu, cu, -R * cu / 2, 3.7 - N_CELLS * cu / 2)
        ur_name = MathTex("U_r", font_size=38).next_to(top_box, LEFT, buff=0.3)
        self.play(FadeOut(VGroup(self.axes, self.x_lbl, *self.curves, self.col_lbls)),
                  Transform(self.ur_cells, top_cells), Transform(self.u_box, top_box), FadeIn(ur_name),
                  run_time=1.5)

        W = [N_CELLS * c, NK * c, N_CELLS * c, N_CELLS * c, R * c, N_CELLS * c, NK * c]
        L = self.hrow(W, [0.08, 0.8, 0.08, 0.08, 0.08, 0.08])
        x1_img, x1_box = self.image_at(X1_DATA, c, L[1], cy)
        f_img, f_box = self.f_image_at(c, L[3], cy)
        x0_img, x0_box = self.image_at(X0_DATA, c, L[6], cy)
        eq = MathTex("=", font_size=44).move_to([(L[1] + W[1] + L[2]) / 2, cy, 0])
        ly = cy + N_CELLS * c / 2 + 0.35
        l_x1 = self.label_above(x1_box, "X_1", ly)
        l_f = self.label_above(f_box, "F", ly)
        l_x0 = self.label_above(x0_box, "X_0", ly)
        self.play(FadeIn(Group(x1_img, x1_box, f_img, f_box, x0_img, x0_box)), Write(eq),
                  Write(VGroup(l_x1, l_f, l_x0)))
        self.next_slide()

        # --- four copies of U_r fly to their slots; three then flip (transpose)
        slots_T = [0, 2, 5]
        copies, boxes, u_lbls = {}, {}, {}
        anims = []
        for k in slots_T:
            # untransposed copy centered on the slot, so the flip lands it exactly
            cx = L[k] + N_CELLS * c / 2
            tgt = cell_grid(Un_r, c, c, [cx - R * c / 2, cy + N_CELLS * c / 2])
            anims.append(TransformFromCopy(self.ur_cells, tgt))
            copies[k] = tgt
            boxes[k] = Rectangle(width=N_CELLS * c, height=R * c, color=GRAY_B, stroke_width=1.5) \
                .move_to([L[k] + N_CELLS * c / 2, cy, 0]).set_z_index(4)
            u_lbls[k] = self.label_above(boxes[k], r"U_r^{\top}", ly)
        s4 = cell_grid(Un_r, c, c, [L[4], cy + N_CELLS * c / 2])
        anims.append(TransformFromCopy(self.ur_cells, s4))
        copies[4] = s4
        boxes[4] = Rectangle(width=R * c, height=N_CELLS * c, color=GRAY_B, stroke_width=1.5) \
            .move_to([L[4] + R * c / 2, cy, 0]).set_z_index(4)
        u_lbls[4] = self.label_above(boxes[4], "U_r", ly)
        self.play(LaggedStart(*anims, lag_ratio=0.2), run_time=2.0)
        self.play(*[self.flip(copies[k]) for k in slots_T], run_time=1.4)
        self.play(*[Create(boxes[k]) for k in boxes], *[Write(u_lbls[k]) for k in u_lbls])
        self.next_slide()

        # --- collapse the products: U_r^T X_1, U_r^T F U_r, U_r^T X_0 -----------
        xt1, fh, xt0, eq2, lbls2 = self.tilde_equation()
        groups = [
            ([copies[0], boxes[0], x1_img, x1_box], xt1, [u_lbls[0], l_x1], lbls2[0]),
            ([copies[2], boxes[2], f_img, f_box, copies[4], boxes[4]], fh, [u_lbls[2], l_f, u_lbls[4]], lbls2[1]),
            ([copies[5], boxes[5], x0_img, x0_box], xt0, [u_lbls[5], l_x0], lbls2[2]),
        ]
        anims = []
        for pieces, (cells, box), old_l, new_l in groups:
            anims.append(AnimationGroup(
                *[self.squash_into(p, box) for p in pieces],
                FadeIn(cells), FadeIn(box),
                ReplacementTransform(VGroup(*old_l), new_l),
            ))
        self.play(FadeOut(VGroup(self.ur_cells, self.u_box, ur_name)), Transform(eq, eq2),
                  LaggedStart(*anims, lag_ratio=0.35), run_time=2.6)
        for pieces, *_ in groups:
            self.remove(*pieces)
        self.wait(0.3)
        self.xt1, self.fh, self.xt0, self.tilde_eq, self.tilde_lbls = xt1, fh, xt0, eq, lbls2


# ===========================================================================
# Part 6: learn \hat F by a linear solve (transpose, split columns, arcs)
# ===========================================================================
T_TOP = 2.3                 # top edge of the transposed system
T_CW, T_CH = 0.3, 0.09      # cell size of the transposed tall matrices
T_GAP = 0.3                 # gap between split columns


class Part6Solve(Part5Reduce):
    def construct(self):
        self.setup_part6()
        self.part6()

    def setup_part6(self):
        """Rebuild Part 5's final frame."""
        self.xt1, self.fh, self.xt0, self.tilde_eq, self.tilde_lbls = self.tilde_equation()
        self.add(*self.xt1, *self.fh, *self.xt0, self.tilde_eq, self.tilde_lbls)
        self.wait(0.1)

    def part6(self):
        (xt1c, xt1b), (fhc, fhb), (xt0c, xt0b) = self.xt1, self.fh, self.xt0
        # --- \hat F unknown ---------------------------------------------------
        q = MathTex("?", font_size=36).move_to(fhb)
        self.play(FadeOut(fhc), FadeIn(q))
        self.next_slide()

        # --- transpose everything: \tilde X_1^T = \tilde X_0^T \hat F^T --------
        g1, g0 = VGroup(xt1c, xt1b), VGroup(xt0c, xt0b)
        self.play(self.flip(g1), self.flip(g0), FadeOut(self.tilde_lbls), FadeOut(q), run_time=1.6)

        tall_h = NK * T_CH
        x1_right = -1.35
        x1_left = x1_right - R * T_CW
        x0_left = -0.45
        f_left = 1.35
        cy_tall = T_TOP - tall_h / 2
        xt1T, xt1Tb = self.cells_at((XT1 / XT_SCALE).T, T_CW, T_CH, x1_left, cy_tall)
        xt0T, xt0Tb = self.cells_at((XT0 / XT_SCALE).T, T_CW, T_CH, x0_left, cy_tall)
        fT_box = Rectangle(width=R * T_CW, height=R * T_CW, color=GRAY_B, stroke_width=1.5) \
            .move_to([f_left + R * T_CW / 2, T_TOP - R * T_CW / 2, 0]).set_z_index(4)
        qT = MathTex("?", font_size=56).move_to(fT_box)
        eqT = MathTex("=", font_size=44).move_to([(x1_right + x0_left) / 2, cy_tall, 0])
        lb_y = T_TOP - tall_h - 0.4
        l1 = MathTex(r"\tilde{X}_1^{\top}", font_size=36).move_to([xt1Tb.get_x(), lb_y, 0])
        l0 = MathTex(r"\tilde{X}_0^{\top}", font_size=36).move_to([xt0Tb.get_x(), lb_y, 0])
        lf = MathTex(r"\hat{F}^{\top}", font_size=36).next_to(fT_box, DOWN, buff=0.3)
        self.play(
            g1.animate.stretch_to_fit_width(R * T_CW).stretch_to_fit_height(tall_h).move_to(xt1Tb),
            g0.animate.stretch_to_fit_width(R * T_CW).stretch_to_fit_height(tall_h).move_to(xt0Tb),
            Transform(fhb, fT_box), Transform(self.tilde_eq, eqT),
            run_time=1.6,
        )
        # swap to freshly built (identical-looking) grids whose columns are real groups
        self.remove(g1, g0)
        self.add(xt1T, xt1Tb, xt0T, xt0Tb)
        self.play(FadeIn(qT), Write(VGroup(l1, l0, lf)))
        self.next_slide()

        # --- space out the columns of \tilde X_1^T and \hat F^T -----------------
        step = T_CW + T_GAP
        x1_new_left = x1_right - R * T_CW - (R - 1) * T_GAP
        col_boxes_1 = VGroup(*[
            Rectangle(width=T_CW, height=tall_h, color=GRAY_B, stroke_width=1.5)
            .move_to([x1_new_left + k * step + T_CW / 2, cy_tall, 0]).set_z_index(4)
            for k in range(R)
        ])
        col_boxes_f = VGroup(*[
            Rectangle(width=T_CW, height=R * T_CW, color=GRAY_B, stroke_width=1.5)
            .move_to([f_left + k * step + T_CW / 2, fT_box.get_y(), 0]).set_z_index(4)
            for k in range(R)
        ])
        qs = VGroup(*[MathTex("?", font_size=30).move_to(b) for b in col_boxes_f])
        self.play(
            *[xt1T[k].animate.shift(RIGHT * (x1_new_left + k * step - (x1_left + k * T_CW))) for k in range(R)],
            ReplacementTransform(xt1Tb, col_boxes_1),
            ReplacementTransform(fhb, col_boxes_f), ReplacementTransform(qT, qs),
            l1.animate.set_x(col_boxes_1.get_x()), lf.animate.set_x(col_boxes_f.get_x()),
            run_time=1.5,
        )
        self.next_slide()

        # --- arcs: column j of \tilde X_1^T  <->  column j of \hat F^T -------------
        arcs = VGroup(*[
            ArcBetweenPoints(col_boxes_1[k].get_top() + UP * 0.06, col_boxes_f[k].get_top() + UP * 0.06,
                             angle=-PI / 2, color=MODE_COLORS[k], stroke_width=3.5)
            for k in range(R)
        ])
        caption = Tex(r"$r$ independent least-squares solves, all with design matrix $\tilde{X}_0^{\top}$",
                      font_size=32).to_edge(DOWN, buff=0.35)
        self.play(
            LaggedStart(*[Create(a) for a in arcs], lag_ratio=0.25),
            *[col_boxes_1[k].animate.set_stroke(MODE_COLORS[k], width=2.5) for k in range(R)],
            *[col_boxes_f[k].animate.set_stroke(MODE_COLORS[k], width=2.5) for k in range(R)],
            run_time=2,
        )
        self.play(FadeIn(caption))
        self.wait(0.3)


# ===========================================================================
# Part 7: FOM vs OpInf ROMs (r = 2, 3, 5), trained on t in [0, 10]
# ===========================================================================
ROM_COLORS = {2: ORANGE, 3: GREEN_C, 5: BLUE_C}


class Part7Compare(OpInfBase):
    def construct(self):
        self.part7()

    def part7(self):
        axes = Axes(
            x_range=[-5, 5, 1], y_range=[0, 1, 0.25], x_length=10, y_length=4.8,
            axis_config={"stroke_color": GRAY_B, "stroke_width": 2, "tip_height": 0.18, "tip_width": 0.14},
            x_axis_config={"numbers_to_include": [-5, 0, 5], "font_size": 26},
            y_axis_config={"numbers_to_include": [0, 0.5, 1], "font_size": 24,
                           "decimal_number_config": {"num_decimal_places": 1}},
        ).move_to([-0.3, 0.15, 0])
        x_lbl = MathTex("x", font_size=32).next_to(axes.x_axis.get_end(), RIGHT, buff=0.15)
        u_lbl = MathTex("u", font_size=32).next_to(axes.y_axis.get_end(), UP, buff=0.1)
        title = Tex("Full model vs.\\ OpInf ROMs", font_size=40).to_edge(UP, buff=0.3)

        t = ValueTracker(0)
        series = [("FOM", FOM_EXT, WHITE, 7)] + [(r, ROM_EXT[r], ROM_COLORS[r], 3.5) for r in ROM_RS]
        xs = np.concatenate([[-5], X_CELL, [5]])

        def state(arr, tv):
            s = np.clip(tv / DT, 0, N_EXT)
            k = min(int(np.floor(s)), N_EXT - 1)
            a = s - k
            return arr[:, k] * (1 - a) + arr[:, k + 1] * a

        def make_curve(arr, col, w):
            return VMobject(stroke_color=col, stroke_width=w)

        curves = VGroup(*[make_curve(arr, col, w) for _, arr, col, w in series])

        def upd(m):
            tv = t.get_value()
            for crv, (_, arr, _, _) in zip(m, series):
                ys = np.concatenate([[0], state(arr, tv), [0]])
                crv.set_points_as_corners([axes.c2p(x, y) for x, y in zip(xs, ys)])

        upd(curves)
        curves.add_updater(upd)

        legend = VGroup(*[
            VGroup(Line(ORIGIN, RIGHT * 0.5, color=col, stroke_width=w),
                   Tex("full model" if name == "FOM" else f"ROM, $r={name}$", font_size=28))
            .arrange(RIGHT, buff=0.2)
            for name, _, col, w in series
        ]).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to(axes.c2p(3.4, 0.82))

        # timeline: training window [0, 10] vs prediction
        tl = NumberLine(x_range=[0, T_EXT, 10], length=9, include_numbers=True, font_size=24,
                        stroke_width=2, color=GRAY_B).move_to([-0.3, -3.05, 0])
        train = Line(tl.n2p(0), tl.n2p(T_FINAL), color=YELLOW, stroke_width=8)
        train_lbl = Tex("training data", font_size=26, color=YELLOW).next_to(train, UP, buff=0.12)
        pred_lbl = Tex("prediction", font_size=26, color=GRAY_A).next_to(
            Line(tl.n2p(T_FINAL), tl.n2p(T_EXT)), UP, buff=0.12)
        marker = Triangle(color=WHITE, fill_opacity=1, stroke_width=0).scale(0.09).rotate(PI)
        marker.add_updater(lambda m: m.next_to(tl.n2p(t.get_value()), UP, buff=0.02))
        t_txt = MathTex("t =", font_size=30)
        t_num = DecimalNumber(0, num_decimal_places=1, font_size=30)
        t_grp = VGroup(t_txt, t_num)

        def upd_t(m):
            t_num.set_value(t.get_value())
            t_num.next_to(t_txt, RIGHT, buff=0.12)
            m.next_to(tl, RIGHT, buff=0.35)

        upd_t(t_grp)
        t_grp.add_updater(upd_t)

        self.play(FadeIn(title), Create(axes), FadeIn(x_lbl, u_lbl))
        self.play(Create(curves[0]), FadeIn(legend), Create(tl), Create(train), FadeIn(train_lbl, pred_lbl),
                  FadeIn(marker), FadeIn(t_grp))
        self.add(curves)
        self.next_slide()

        self.play(t.animate.set_value(T_FINAL), run_time=3, rate_func=linear)
        self.play(t.animate.set_value(T_EXT), run_time=10, rate_func=linear)
        self.wait(0.3)


# ===========================================================================
# Part 8: quadratic models fit the same way (with a Kronecker product)
# ===========================================================================
class Part8Quadratic(OpInfBase):
    def construct(self):
        self.part8()

    def part8(self):
        model = MathTex(r"\tilde{x}_{k+1} = \hat{A}\,\tilde{x}_k + \hat{H}\,(\tilde{x}_k \otimes \tilde{x}_k)",
                        font_size=42).move_to([0, 3.35, 0])
        self.play(Write(model))
        self.next_slide()

        # --- block form: \tilde X_1 = [\hat A  \hat H] [\tilde X_0 ; \tilde X_0 (x) \tilde X_0]
        c = 0.07
        nD = R + R * R
        top = 0.9
        L = self.hrow([NK * c, nD * c, NK * c], [0.8, 0.12], cx=-0.7)
        cy5 = top - R * c / 2
        xt1, xt1b = self.cells_at(XT1 / XT_SCALE, c, c, L[0], cy5)
        a_box = Rectangle(width=R * c, height=R * c, color=GRAY_B, stroke_width=1.5) \
            .move_to([L[1] + R * c / 2, cy5, 0])
        h_box = Rectangle(width=R * R * c, height=R * c, color=GRAY_B, stroke_width=1.5) \
            .move_to([L[1] + R * c + R * R * c / 2, cy5, 0])
        qa = MathTex("?", font_size=24).move_to(a_box)
        qh = MathTex("?", font_size=30).move_to(h_box)
        d0, d0b = self.cells_at(XT0 / XT_SCALE, c, c, L[2], cy5)
        kcy = top - R * c - R * R * c / 2
        # signed sqrt for display only: x_1^2 dominates the raw Kronecker block
        kd = np.sign(KRON) * np.sqrt(np.abs(KRON) / np.abs(KRON).max())
        dk, dkb = self.cells_at(kd, c, c, L[2], kcy)
        eq = MathTex("=", font_size=44).move_to([(L[0] + NK * c + L[1]) / 2, cy5, 0])
        ly = top + 0.35
        l_x1 = self.label_above(xt1b, r"\tilde{X}_1", ly)
        l_a = self.label_above(a_box, r"\hat{A}", ly, font_size=30)
        l_h = self.label_above(h_box, r"\hat{H}", ly)
        side0 = MathTex(r"\tilde{X}_0", font_size=30).next_to(d0b, RIGHT, buff=0.2)
        sidek = MathTex(r"\tilde{X}_0 \otimes \tilde{X}_0", font_size=30).next_to(dkb, RIGHT, buff=0.2)
        self.play(FadeIn(xt1), Create(xt1b), Write(eq), Write(l_x1))
        self.play(Create(a_box), Create(h_box), FadeIn(qa, qh), Write(l_a), Write(l_h))
        self.play(FadeIn(d0), Create(d0b), Write(side0))
        self.play(FadeIn(dk), Create(dkb), Write(sidek))
        self.next_slide()

        # --- transposed least-squares form: \tilde X_1^T = D^T O^T ----------------
        gX = VGroup(xt1, xt1b)
        gO = VGroup(a_box, h_box)
        gD = VGroup(d0, d0b, dk, dkb)
        self.play(self.flip(gX), self.flip(gO), self.flip(gD),
                  FadeOut(VGroup(qa, qh, l_x1, l_a, l_h, side0, sidek)), run_time=1.6)
        cT = 0.09
        ttop = 2.45
        Lt = self.hrow([R * cT, nD * cT, R * cT], [0.8, 0.15], cx=0)
        def target(g, w_cells, h_cells, left):
            return g.copy().stretch_to_fit_width(w_cells * cT).stretch_to_fit_height(h_cells * cT) \
                .move_to([left + w_cells * cT / 2, ttop - h_cells * cT / 2, 0])
        tX, tD, tO = target(gX, R, NK, Lt[0]), target(gD, nD, NK, Lt[1]), target(gO, R, nD, Lt[2])
        eqT = MathTex("=", font_size=44).move_to([(Lt[0] + R * cT + Lt[1]) / 2, ttop - NK * cT / 2, 0])
        self.play(Transform(gX, tX), Transform(gD, tD), Transform(gO, tO), Transform(eq, eqT), run_time=1.6)
        qaT = MathTex("?", font_size=24).move_to(a_box)
        qhT = MathTex("?", font_size=34).move_to(h_box)
        lb_y = ttop - NK * cT - 0.45
        lX = MathTex(r"\tilde{X}_1^{\top}", font_size=34).move_to([tX.get_x(), lb_y, 0])
        lD = MathTex(r"\begin{bmatrix} \tilde{X}_0^{\top} & (\tilde{X}_0 \otimes \tilde{X}_0)^{\top} \end{bmatrix}",
                     font_size=30).move_to([tD.get_x(), lb_y, 0])
        lO = MathTex(r"\begin{bmatrix} \hat{A}^{\top} \\ \hat{H}^{\top} \end{bmatrix}", font_size=30) \
            .next_to(gO, DOWN, buff=0.25)
        caption = Tex(r"Same column-by-column least squares, now with $r + r^2$ unknowns per column",
                      font_size=30).to_edge(DOWN, buff=0.3)
        self.play(FadeIn(qaT, qhT), Write(lX), Write(lD), Write(lO))
        self.play(FadeIn(caption))
        self.wait(0.3)


# ===========================================================================
# Part 9 (section 3): OpInf on Einstein's equations, SXS:BBH:0305
#
# Uses rendered outputs from OpInfBurger/einstein/output, copied into
# OpInf/assets/einstein (frames extracted from the mp4s with ffmpeg, since
# manim can't play video). Paths are relative to this file, so they don't
# depend on the working directory.
#
# Narration (~90 s):
#  1. "Now for something much harder: Einstein's field equations. In empty space
#     they reduce to G_mu_nu = 0, a nonlinear system of PDEs for the shape of
#     spacetime itself."
#  2. "A published SXS simulation: two black holes, like the first pair LIGO
#     detected, spiral together and merge. We take the gravitational waves they
#     give off, 140 numbers per time step, as our snapshots."
#  3. "Same recipe as for heat: stack the snapshots, SVD, project, solve for the
#     operators. Once linear, once with the quadratic Kronecker term."
#  4. "On the inspiral the linear model fails at any r: the signal speeds up and
#     grows, and no fixed linear map can do that. The quadratic model gets much
#     closer, but pushed too far the least-squares problem becomes badly
#     ill-conditioned and the prediction blows up."
#  5. "After the merger the black hole rings down like a struck bell. Even the
#     linear model works here: the ringing frequency in its learned operator
#     matches general relativity's prediction to within about 2 %."
# ===========================================================================
from pathlib import Path
from PIL import Image

ASSETS = Path(__file__).resolve().parent / "assets" / "einstein"


def figure(name, width=None, height=None):
    img = ImageMobject(str(ASSETS / name))
    if width:
        img.width = width
    if height:
        img.height = height
    return img


class FramePlayer:
    """Plays a folder of extracted video frames inside a scene: an ImageMobject
    whose pixels are swapped from disk by an updater on a frame tracker."""

    def __init__(self, folder, fps=30):
        self.paths = sorted((ASSETS / folder).glob("*.jpg"))
        self.fps = fps
        self.duration = len(self.paths) / fps
        self.tracker = ValueTracker(0)
        self.mob = ImageMobject(self._load(0))
        self._shown = 0

        def upd(m):
            i = int(np.clip(self.tracker.get_value() * fps, 0, len(self.paths) - 1))
            if i != self._shown:
                m.pixel_array = self._load(i)
                self._shown = i

        self.mob.add_updater(upd)

    def _load(self, i):
        return np.array(Image.open(self.paths[i]).convert("RGBA"))

    def play_anim(self, rate=1.0):
        return self.tracker.animate(run_time=self.duration / rate, rate_func=linear).set_value(self.duration)



# --- numbers transcribed from OpInfBurger/einstein/output/sxs_log.txt -----------
# (discrete-time OpInf: x̂_(k+1) = Â x̂_k (+ Ĥ c(x̂_k)) at Δt = 0.5 M; QNM rates are log(μ)/Δt)
KERR_QNM = complex(-0.0858, 0.5584)
INSP_LIN = {2: 9.46e-1, 4: 9.48e-1, 6: 9.46e-1, 8: 9.46e-1, 10: 9.46e-1, 12: 9.46e-1}     # pred err
INSP_QUAD = {2: 9.57e-1, 4: 9.59e-1, 6: 3.19e-1, 8: 7.42e-1, 10: np.inf}
INSP_FLOOR = {2: 4.21e-2, 4: 2.99e-2, 6: 1.05e-2, 8: 3.41e-3, 10: 2.60e-3, 12: 2.30e-3}
RD_CLOSEST = {2: (-0.0865, 0.5455), 4: (-0.0832, 0.5465), 6: (-0.0837, 0.5474), 8: (-0.0779, 0.5572),
              10: (-0.0782, 0.5557), 12: (-0.0845, 0.5561), 14: (-0.0805, 0.5549), 16: (-0.0782, 0.5515),
              18: (-0.0787, 0.5515), 20: (-0.0789, 0.5510)}
SWEEP_START = [0, 5, 10, 15, 20, 25, 30]
SWEEP_R2 = [2.11e-1, 1.44e-1, 8.34e-2, 4.66e-2, 2.29e-2, 1.30e-2, 7.58e-3]
SWEEP_R16 = [1.49e-1, 8.72e-2, 5.10e-2, 3.12e-2, 1.82e-2, 1.22e-2, 7.87e-3]
LIN_COLOR, QUAD_COLOR = BLUE_C, ORANGE


def log_axes(x_range, y_exp_range, x_length, y_length, x_numbers):
    """Axes with a log10 y-axis (y_exp_range in exponents); c2p takes real y values."""
    ax = Axes(
        x_range=x_range, y_range=[y_exp_range[0], y_exp_range[1], 1], x_length=x_length, y_length=y_length,
        axis_config={"stroke_color": GRAY_B, "stroke_width": 2, "include_tip": False},
        x_axis_config={"numbers_to_include": x_numbers, "font_size": 26},
        y_axis_config={"scaling": LogBase(custom_labels=True), "include_numbers": True, "font_size": 26},
    )
    return ax


def marker_line(ax, xs, ys, color, shape="dot"):
    pts = [ax.c2p(x, y) for x, y in zip(xs, ys)]
    line = VMobject(stroke_color=color, stroke_width=3).set_points_as_corners(pts)
    if shape == "dot":
        marks = VGroup(*[Dot(p, radius=0.07, color=color) for p in pts])
    else:
        marks = VGroup(*[Square(0.14, color=color, fill_opacity=1, stroke_width=0).move_to(p) for p in pts])
    return VGroup(line, marks)


def legend(entries, font_size=26):
    rows = VGroup()
    for color, label, dashed in entries:
        ln = Line(ORIGIN, RIGHT * 0.5, color=color, stroke_width=3)
        if dashed:
            ln = DashedLine(ORIGIN, RIGHT * 0.5, color=color, stroke_width=3, dash_length=0.08)
        rows.add(VGroup(ln, Tex(label, font_size=font_size)).arrange(RIGHT, buff=0.2))
    return rows.arrange(DOWN, aligned_edge=LEFT, buff=0.15)


def error_vs_r_figure():
    """Manim remake of inspiral_error_vs_r.png."""
    ax = log_axes([1, 13, 2], [-3, 1], 8.5, 5.0, [2, 4, 6, 8, 10, 12]).move_to(UP * 0.35)
    x_lbl = MathTex("r", font_size=32).next_to(ax.x_axis, DOWN, buff=0.45)
    y_lbl = Tex("relative error (prediction)", font_size=26).rotate(PI / 2).next_to(ax.y_axis, LEFT, buff=0.75)
    title = Tex("Inspiral: prediction error vs.\\ $r$", font_size=36).next_to(ax, UP, buff=0.25)
    lin = marker_line(ax, list(INSP_LIN), list(INSP_LIN.values()), LIN_COLOR)
    rq = [r for r in INSP_QUAD if np.isfinite(INSP_QUAD[r])]
    quad = marker_line(ax, rq, [INSP_QUAD[r] for r in rq], QUAD_COLOR, "square")
    # blown-up quadratic ROMs: arrows off the top of the plot
    blow = VGroup()
    for r in [r for r in INSP_QUAD if not np.isfinite(INSP_QUAD[r])]:
        blow.add(Arrow(ax.c2p(r, 2.5), ax.c2p(r, 9.5), buff=0, color=QUAD_COLOR, stroke_width=4,
                       max_tip_length_to_length_ratio=0.35))
    last_finite = rq[-1]          # dashed link from the last finite quadratic point to the arrow
    blow.add(DashedLine(ax.c2p(last_finite, INSP_QUAD[last_finite]), blow[0].get_start(),
                        color=QUAD_COLOR, stroke_width=3))
    blow_lbl = Tex("blew up", font_size=26, color=QUAD_COLOR).next_to(blow[1], RIGHT, buff=0.15)
    floor = DashedVMobject(VMobject().set_points_as_corners(
        [ax.c2p(r, v) for r, v in INSP_FLOOR.items()]), num_dashes=40).set_stroke(GRAY_B, 2.5)
    leg = legend([(LIN_COLOR, "OpInf linear", False), (QUAD_COLOR, "OpInf quadratic", False),
                  (GRAY_B, "POD floor (training basis)", True)]).move_to(ax.c2p(9.6, 0.18))
    return dict(axes=VGroup(ax, x_lbl, y_lbl, title), lin=lin, quad=quad, blow=VGroup(blow, blow_lbl),
                floor=floor, legend=leg)


def qnm_figure():
    """Manim remake of ringdown_qnm.png (left panel: the logged closest eigenvalue for each r)."""
    # left: complex plane near the Kerr QNM
    # x is the decay rate -Re(lambda) > 0, so the y-axis sits on the left edge
    axL = Axes(x_range=[0, 0.15, 0.05], y_range=[0.4, 0.7, 0.1], x_length=5.4, y_length=4.2,
               axis_config={"stroke_color": GRAY_B, "stroke_width": 2, "include_tip": False, "font_size": 22,
                            "decimal_number_config": {"num_decimal_places": 2}},
               x_axis_config={"numbers_to_include": [0, 0.05, 0.1, 0.15]},
               y_axis_config={"numbers_to_include": [0.4, 0.5, 0.6, 0.7]},
               ).move_to([-3.4, 0.15, 0])
    xl = MathTex(r"\text{decay rate } -\mathrm{Re}\,\lambda", font_size=26).next_to(axL.x_axis, DOWN, buff=0.45)
    yl = Tex("Im (frequency)", font_size=24).rotate(PI / 2).next_to(axL.y_axis, LEFT, buff=0.7)
    tL = Tex("Learned eigenvalue closest to Kerr, $r = 2, \\dots, 20$", font_size=26).next_to(axL, UP, buff=0.25)
    rs = list(RD_CLOSEST)
    dots = VGroup(*[
        Dot(axL.c2p(-RD_CLOSEST[r][0], RD_CLOSEST[r][1]), radius=0.06,
            color=interpolate_color(ManimColor(BLUE_A), ManimColor(BLUE_E), i / (len(rs) - 1)))
        for i, r in enumerate(rs)
    ])
    star = Star(5, outer_radius=0.2, color=RED, fill_opacity=1, stroke_width=0).move_to(
        axL.c2p(-KERR_QNM.real, KERR_QNM.imag))
    star_lbl = Tex("Kerr (2,2,0)", font_size=24, color=RED).next_to(star, UP, buff=0.12)
    # right: relative difference vs training start
    axR = log_axes([0, 32, 5], [-3, 0], 5.4, 4.2, [0, 10, 20, 30]).move_to([3.6, 0.15, 0])
    xr = Tex("training start $-\\ t_{\\mathrm{peak}}$ ($M$)", font_size=24).next_to(axR.x_axis, DOWN, buff=0.45)
    yr = MathTex(r"|\lambda - \omega_{\mathrm{QNM}}| \,/\, |\omega_{\mathrm{QNM}}|", font_size=26) \
        .rotate(PI / 2).next_to(axR.y_axis, LEFT, buff=0.75)
    tR = Tex("Learned frequency vs.\\ training start", font_size=26).next_to(axR, UP, buff=0.25)
    r2 = marker_line(axR, SWEEP_START, SWEEP_R2, BLUE_C)
    r16 = marker_line(axR, SWEEP_START, SWEEP_R16, ORANGE, "square")
    legR = legend([(BLUE_C, "$r = 2$", False), (ORANGE, "$r = 16$", False)], font_size=24) \
        .move_to(axR.c2p(25, 0.3))
    return dict(left=VGroup(axL, xl, yl, tL), dots=dots, star=VGroup(star, star_lbl),
                right=VGroup(axR, xr, yr, tR), sweep=VGroup(r2, r16, legR))


# --- inspiral waveforms, exported by OpInfBurger/einstein/export_inspiral_slide_data.jl --------
# columns: t, Re h22 (true, linear r = 6, quadratic r = 6), relative error (linear, quadratic)
INSP_TRACE = np.loadtxt(ASSETS / "inspiral_r6.csv", delimiter=",", comments="#")
INSP_T_TRAIN_END = 3500.0


def inspiral_trace_figure():
    """Manim remake of inspiral_h22.png, built to be drawn live: waveforms on top, the error of
    each ROM below, both swept left to right by a shared time tracker."""
    t_data = INSP_TRACE[:, 0]
    t_start, t_end = t_data[0], t_data[-1]
    top = Axes(x_range=[t_start, t_end, 50], y_range=[-0.25, 0.25, 0.1], x_length=11, y_length=2.8,
               axis_config={"stroke_color": GRAY_B, "stroke_width": 2, "include_tip": False, "font_size": 22},
               x_axis_config={"numbers_to_include": []},
               y_axis_config={"numbers_to_include": [-0.2, 0, 0.2],
                              "decimal_number_config": {"num_decimal_places": 1}},
               ).move_to(UP * 1.75)
    bottom = log_axes([t_start, t_end, 50], [-3, 1], 11, 1.8,
                      [3300, 3350, 3400, 3450, 3500, 3550, 3600]).next_to(top, DOWN, buff=0.35)
    bottom.align_to(top, LEFT)
    y_top = MathTex(r"\mathrm{Re}\, h_{22}", font_size=28).rotate(PI / 2).next_to(top.y_axis, LEFT, buff=0.6)
    y_bot = Tex("relative error", font_size=24).rotate(PI / 2).next_to(bottom.y_axis, LEFT, buff=0.75)
    x_bot = Tex("$t$ ($M$)", font_size=26).next_to(bottom.x_axis, DOWN, buff=0.45)

    # training window: shaded band through both panels, and its end marked
    band_left, band_right = top.c2p(t_start, 0)[0], top.c2p(INSP_T_TRAIN_END, 0)[0]
    band_top, band_bottom = top.get_top()[1], bottom.c2p(t_start, 1e-3)[1]
    band = Rectangle(width=band_right - band_left, height=band_top - band_bottom, stroke_width=0,
                     fill_color=GRAY, fill_opacity=0.18).move_to(
        [(band_left + band_right) / 2, (band_top + band_bottom) / 2, 0])
    train_end = DashedLine([band_right, band_top, 0], [band_right, band_bottom, 0],
                           color=GRAY_B, stroke_width=2, dash_length=0.08)
    train_lbl = Tex("training", font_size=24, color=GRAY_A).next_to(band, UP, buff=0.08)
    pred_lbl = Tex("prediction", font_size=24, color=GRAY_A).move_to(
        [(band_right + top.c2p(t_end, 0)[0]) / 2, train_lbl.get_y(), 0])

    def full_curve(ax, ys, color, width):
        return VMobject(stroke_color=color, stroke_width=width).set_points_as_corners(
            [ax.c2p(t, y) for t, y in zip(t_data, ys)])

    # the true waveform is drawn thick and underneath, so it shows as a white edge where a ROM matches it
    waves = [full_curve(top, INSP_TRACE[:, 1], WHITE, 7),
             full_curve(top, INSP_TRACE[:, 2], LIN_COLOR, 3),
             full_curve(top, INSP_TRACE[:, 3], QUAD_COLOR, 3)]
    errors = [full_curve(bottom, np.clip(INSP_TRACE[:, 4], 1e-3, 10), LIN_COLOR, 3),
              full_curve(bottom, np.clip(INSP_TRACE[:, 5], 1e-3, 10), QUAD_COLOR, 3)]
    leg = legend([(WHITE, "true (SXS)", False), (LIN_COLOR, "OpInf linear, $r = 6$", False),
                  (QUAD_COLOR, "OpInf quadratic, $r = 6$", False)], font_size=24)
    leg.arrange(RIGHT, buff=1.1).next_to(top, UP, buff=0.45)     # wide gaps leave room for the live readouts
    leg.shift(LEFT * 0.4)
    return dict(axes=VGroup(top, bottom, y_top, y_bot, x_bot), band=VGroup(band, train_end, train_lbl, pred_lbl),
                legend=leg, top=top, bottom=bottom, waves=waves, errors=errors, t_range=(t_start, t_end))


class Part9Einstein(OpInfBase):
    def construct(self):
        self.part9()

    def caption(self, tex, font_size=30):
        return Tex(tex, font_size=font_size).to_edge(DOWN, buff=0.4)

    def inspiral_trace(self):
        """Two clicks: set up the axes, then sweep a 'now' line left to right while the true
        waveform, both ROMs and their errors are drawn up to it, with live error readouts in the
        legend. Returns everything on screen, for the caller to fade out."""
        f = inspiral_trace_figure()
        top, bottom = f["top"], f["bottom"]
        t_data = INSP_TRACE[:, 0]
        t_start, t_end = f["t_range"]
        now = ValueTracker(t_start)

        def fraction():
            return max((now.get_value() - t_start) / (t_end - t_start), 1e-4)

        # curves revealed up to the tracker (pointwise_become_partial, so the partial curve is exact)
        shown = VGroup()
        for full in f["waves"] + f["errors"]:
            part = full.copy().pointwise_become_partial(full, 0, 1e-4)
            part.add_updater(lambda m, full=full: m.pointwise_become_partial(full, 0, fraction()))
            shown.add(part)

        # glowing head dot on each curve
        def value_at(column):
            return np.interp(now.get_value(), t_data, INSP_TRACE[:, column])

        heads = VGroup()
        for ax, column, color in ((top, 1, WHITE), (top, 2, LIN_COLOR), (top, 3, QUAD_COLOR),
                                  (bottom, 4, LIN_COLOR), (bottom, 5, QUAD_COLOR)):
            glow = Dot(radius=0.16, color=color, fill_opacity=0.3)
            core = Dot(radius=0.06, color=color)
            head = VGroup(glow, core)

            def follow(m, ax=ax, column=column):
                value = value_at(column) if ax is top else np.clip(value_at(column), 1e-3, 10)
                m.move_to(ax.c2p(now.get_value(), value))

            head.add_updater(follow)
            heads.add(head)

        # 'now' line through both panels
        line_top, line_bottom = top.get_top()[1], bottom.c2p(t_start, 1e-3)[1]
        now_line = Line(UP, DOWN, color=GRAY_A, stroke_width=1.5)
        now_line.add_updater(lambda m: m.put_start_and_end_on(
            [top.c2p(now.get_value(), 0)[0], line_top, 0], [top.c2p(now.get_value(), 0)[0], line_bottom, 0]))

        # live error readouts next to the linear and quadratic legend entries
        readouts = VGroup()
        for legend_row, column, color in ((f["legend"][1], 4, LIN_COLOR), (f["legend"][2], 5, QUAD_COLOR)):
            number = DecimalNumber(100 * value_at(column), num_decimal_places=0, unit=r"\%",
                                   font_size=26, color=color).next_to(legend_row, RIGHT, buff=0.2)

            def update_number(m, legend_row=legend_row, column=column):
                m.set_value(100 * value_at(column))
                m.next_to(legend_row, RIGHT, buff=0.2)

            number.add_updater(update_number)
            readouts.add(number)

        cap = self.caption(r"Inspiral, $r = 6$: linear misses the chirp; quadratic tracks it, then drifts")
        self.play(Create(top.x_axis), Create(top.y_axis), Create(bottom.x_axis), Create(bottom.y_axis),
                  FadeIn(VGroup(*f["axes"][2:], *bottom[2:])), FadeIn(f["band"]), FadeIn(f["legend"]),
                  FadeIn(cap))
        self.next_slide()

        self.add(shown, now_line, heads)
        self.play(FadeIn(readouts, run_time=0.3))
        self.play(now.animate.set_value(t_end), run_time=6, rate_func=linear)
        self.wait(0.3)
        for mob in (*shown, now_line, *heads, *readouts):
            mob.clear_updaters()
        return Group(f["axes"], f["band"], f["legend"], shown, now_line, heads, readouts, cap)

    def part9(self):
        # --- 1. the equations ---------------------------------------------------
        title = Tex("Einstein's field equations", font_size=44).to_edge(UP, buff=0.5)
        efe = MathTex(r"G_{\mu\nu}", "=", r"8\pi\, T_{\mu\nu}", font_size=72).shift(UP * 0.4)
        defn = MathTex(r"G_{\mu\nu} = R_{\mu\nu} - \tfrac{1}{2} R\, g_{\mu\nu}", font_size=40) \
            .next_to(efe, DOWN, buff=0.7)
        self.play(FadeIn(title), Write(efe))
        self.play(FadeIn(defn, shift=0.2 * UP))
        self.next_slide()

        # --- 2. the merger ----------------------------------------------------------
        self.play(FadeOut(VGroup(title, efe, defn)))
        merger = FramePlayer("merger")
        merger.mob.width = 11.5
        merger.mob.move_to(UP * 0.35)
        cap2 = self.caption(r"A published simulation of two black holes merging")
        self.play(FadeIn(merger.mob), FadeIn(cap2))
        self.next_slide()
        self.play(merger.play_anim())
        self.wait(0.3)
        self.next_slide()

        # --- 3. same recipe: notation -------------------------------------------------
        merger.mob.clear_updaters()
        self.play(FadeOut(merger.mob), FadeOut(cap2))
        state = MathTex(r"x(t) = \begin{bmatrix} \mathrm{Re}\, h_{\ell m}(t) \\ \mathrm{Im}\, h_{\ell m}(t) \end{bmatrix}"
                        r"\in \mathbb{R}^{140}", font_size=40)
        snaps = MathTex(r"X_0 = \begin{bmatrix} x_1 & \cdots & x_k \end{bmatrix}, \qquad "
                        r"X_1 = \begin{bmatrix} x_2 & \cdots & x_{k+1} \end{bmatrix}",
                        font_size=40)
        lin = MathTex(r"\text{linear:}\quad \tilde{X}_1 \approx \hat{A}\, \tilde{X}_0", font_size=42)
        quad = MathTex(r"\text{quadratic:}\quad \tilde{X}_1 \approx "
                       r"\begin{bmatrix} \hat{A} & \hat{H} \end{bmatrix}"
                       r"\begin{bmatrix} \tilde{X}_0 \\ \tilde{X}_0 \otimes \tilde{X}_0 \end{bmatrix}", font_size=42)
        h_note = Tex(r"$h_{\ell m}$: gravitational-wave strain modes on the sky", font_size=28, color=GRAY_A)
        VGroup(state, h_note, snaps, lin, quad).arrange(DOWN, buff=0.45).move_to(UP * 0.1)
        h_note.shift(UP * 0.2)
        self.play(Write(state), FadeIn(h_note))
        self.play(Write(snaps))
        self.next_slide()
        self.play(Write(lin))
        self.play(Write(quad))
        self.next_slide()

        # --- 4. true vs OpInf video, then the inspiral: linear vs quadratic ----------------
        self.play(FadeOut(VGroup(state, h_note, snaps, lin, quad)))
        opinf = FramePlayer("opinf")
        opinf.mob.width = 13.6
        self.play(FadeIn(opinf.mob))
        self.next_slide()
        self.play(opinf.play_anim())
        self.wait(0.3)
        self.next_slide()

        opinf.mob.clear_updaters()
        self.play(FadeOut(opinf.mob))
        trace = self.inspiral_trace()
        self.next_slide()

        self.play(FadeOut(trace))
        f = error_vs_r_figure()
        cap5 = self.caption(r"Past $r = 6$ the quadratic fit is ill-conditioned; by $r = 10$ it blows up")
        self.play(Create(f["axes"][0]), FadeIn(f["axes"][1:]), FadeIn(f["legend"]))
        self.play(Create(f["floor"]), Create(f["lin"][0]), FadeIn(f["lin"][1]), run_time=1.5)
        self.play(Create(f["quad"][0]), FadeIn(f["quad"][1]), run_time=1.2)
        self.play(Create(f["blow"][0]), FadeIn(f["blow"][1]), FadeIn(cap5))
        self.next_slide()

        # --- 5. the payoff: ringdown frequency ------------------------------------------
        self.play(FadeOut(VGroup(*f.values())), FadeOut(cap5))
        q = qnm_figure()
        cap6 = self.caption(r"Ringdown: a learned eigenvalue of $\hat{A}$ is within $\approx 2\%$ of the Kerr frequency")
        self.play(Create(q["left"][0]), FadeIn(q["left"][1:]), FadeIn(q["star"]))
        self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in q["dots"]], lag_ratio=0.12), FadeIn(cap6), run_time=2)
        self.play(Create(q["right"][0]), FadeIn(q["right"][1:]))
        self.play(Create(q["sweep"][0][0]), FadeIn(q["sweep"][0][1]),
                  Create(q["sweep"][1][0]), FadeIn(q["sweep"][1][1]), FadeIn(q["sweep"][2]), run_time=1.8)
        self.wait(0.3)


# ===========================================================================
# Part 10: Questions?
# ===========================================================================
class Part10Questions(OpInfBase):
    def construct(self):
        q = Tex("Questions?", font_size=96)
        self.play(FadeIn(q), run_time=1.0)
        self.wait(0.5)
