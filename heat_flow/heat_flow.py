import numpy as np
import matplotlib.pyplot as plt
from scipy import sparse as sp
from scipy.sparse import linalg as spla
import matplotlib.animation as animation

def animate(Ss, xs, plot_title, ani_title, labels=None, ax=None):
    """
    Animate one or more snapshot matrices, each shape (len(xs), k): one column per timepoint."""
    if not isinstance(Ss, (list, tuple)):
        Ss = [Ss]
    labels = labels or [None] * len(Ss)

    for S in Ss:
        if S.shape[0] != len(xs):
            raise ValueError(f"snapshot matrix has {S.shape[0]} rows but xs has {len(xs)} points; "
                            "expected shape (len(xs), k) with time along columns")

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    n_frames = min(S.shape[1] for S in Ss)
    interval = 10000 / n_frames

    ax.set_title(plot_title)
    ax.set_xlabel('x')
    ax.set_ylabel('heat')

    lines = [ax.plot(xs, S[:, 0], label=lab)[0] for S, lab in zip(Ss, labels)]
    if any(labels):
        ax.legend()

    def update(t):
        for line, S in zip(lines, Ss):
            line.set_ydata(S[:, t])
        return lines

    ani = animation.FuncAnimation(fig, update, frames=n_frames, interval=interval, blit=True)
    ani.save(ani_title, writer="ffmpeg")
    return fig, ax, ani

class HeatFlow:
    """
    1D heat equation on [a, b] with zero Dirichlet boundary conditions, explicit Euler in time,
    with ROM and comparison.
    """

    def __init__(self, J, M, dt, f_init=lambda x: np.maximum(1 - x**2, 0), domain=(-12, 12)):
        """
        Initialize instance of HeatFlow(); save attributes, check lambda for stability,
        construct the discretized step matrix A, and construct snapshot matrix D.
        """
        self.J, self.M, self.dt = J, M, dt
        x0, xf = domain
        self.x = np.linspace(x0, xf, J+1)
        self.dx = (xf - x0) / J

        # Stability check
        self.lam = dt / self.dx**2
        if self.lam > 0.5:
            raise ValueError(f"unstable: dt/dx^2 = {self.lam:.3g} > 0.5")

        self.A = self._build_A()
        self.d0 = f_init(self.x)

        self.D = self.simulate(self.d0, M)

    def _build_A(self):
        J, lam = self.J, self.lam
        main = np.full(J+1, 1 - 2 * lam)
        main[[0, -1]] = 1

        lo, hi = np.full(J, lam), np.full(J, lam)
        lo[-1], hi[0] = 0, 0
        return sp.diags([lo, main, hi], [-1, 0, 1], format="csr")

    def simulate(self, d0, steps):
        """
        Integrate a 1d heat equation on the instance's domain (x0, xf) 
        with J space points and M time points, with dt-sized steps.

        Returns: 
            D: J+1 x M+1 snapshot matrix (states on rows, time on cols)
        """
        D = np.empty((len(d0), steps + 1))
        D[:, 0] = d0
        for k in range(steps):
            D[:, k + 1] = self.A @ D[:, k]
        return D


    def fit_rom(self, r):
        """
        Find POD basis, fit discrete OpInf map u_hat_{k+1} = F_hat u_hat_k,
        i.e. F_hat \approx (I + A), which assumes linearity.
        """
        U, s, Vt = np.linalg.svd(self.D[:, :-1], full_matrices=False)
        self.s, self.r = s, r

        self.Ur = U[:, :r]
        Dr = self.Ur.T @ self.D
  
        Dr1 = Dr[:, 1:]
        Dr0 = Dr[:, :-1]

        self.F_hat = np.linalg.lstsq(Dr0.T, Dr1.T, rcond=None)[0].T

        return self

    def predict(self, steps, u_start=None):
        """
        ROM prediction (in reduced basis) from u_start, which defaults from 
        last training snapshot. 

        Returns: 
            np.ndarray (J + 1, steps + 1)
        """
        u_start = self.D[:, -1] if u_start is None else u_start
        Xr = np.empty((self.r, steps + 1)); Xr[:, 0] = self.Ur.T @ u_start

        for k in range(steps):
            Xr[:, k + 1] = self.F_hat @ Xr[:, k]

        return self.Ur @ Xr

    def truth(self, steps):
        """
        FOM simulation from last training snapshot, with same J, dt, IC

        returns:
            np.ndarray (J + 1, steps + 1)
        """
        return self.simulate(self.D[:, -1], steps)

    def extension_error(self, steps, last_entry=False):
        """
        Computes error of window past training data. Optionally compares the entire
        window or just the final entry.
        """
        pred_evo, true_evo = self.predict(steps), self.truth(steps)
        pred, true = (pred_evo[:, -1], true_evo[:, -1]) if last_entry else (pred_evo, true_evo)

        return np.linalg.norm(pred - true) / np.linalg.norm(true)

    def compare(self, steps, filename="compare.mp4", title="FOM vs ROM prediction"):
        """
        Animates both FOM and ROM solutions to visualize discrepancy.
        """
        full_true = np.concatenate([self.D, self.truth(steps)[:, 1:]], axis=1)
        full_pred = np.concatenate([self.D, self.predict(steps)[:, 1:]], axis=1)

        return animate(Ss=[full_true, full_pred], 
                       xs=self.x, 
                       plot_title=title, 
                       ani_title=filename, 
                       labels=["FOM", f"ROM r={self.r}"])
        

        


