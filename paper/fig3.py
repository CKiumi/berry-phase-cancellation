"""Figure 3: Hadamard-test Berry-phase estimation with branch lifting.

The four-site open spiral Heisenberg chain uses J = B0 = 1, T = 30,
lambda = 0.6, alpha = 1.7, and the same 30-angle sweep as Figure 1.
All input states are exact ground states.

Each estimate first resolves the mod-2pi branch using the integer combination
-2*phi(T1) + 5*phi(2*T1) - 2*phi(4*T1), where phi is the forward overlap phase.
T1 = 15 is bump-randomized over 128 samples, with 200 Hadamard shots for each
real and imaginary component at each of the three nodes. The resulting
integer phases are combined by a circular mean.

The fine estimate uses five equal-width runtime strata and two Richardson
levels. At each node, forward and reverse real and imaginary overlaps each
use ten Hadamard shots. Their product phase is lifted onto the coarse branch,
then Richardson extrapolation and the weighted average over strata are applied.
Phases are extracted before averaging over runtimes.

Per run, coarse and fine estimates use 153600 and 600 Hadamard shots,
respectively. Plotted points average 24 independent runs; error bars show the
standard deviation of a single run, including shot noise and runtime sampling.
Exact amplitudes are precomputed on a 2048-point runtime grid. Results are
cached in cache/fig3.npz and matched against PARAMS.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Match the paper's (REVTeX / Computer Modern) fonts.
plt.rcParams.update({"text.usetex": True, "font.family": "serif",
                     "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
                     "font.size": 15, "axes.titlesize": 15, "axes.labelsize": 15,
                     "xtick.labelsize": 13, "ytick.labelsize": 13})

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from berry_cancellation.manybody import SpiralHeisenbergChain
from berry_cancellation.evolution import loop_amplitudes
from berry_cancellation.estimators import default_steps
from berry_cancellation.reference import wrap_to_pi

# Same problem as Fig. 1: the entangled spiral Heisenberg chain, same conditions.
N, J, B0 = 4, 1.0, 1.0
LAM, ALPHA = 0.6, 1.7
T = 30.0
N_THETA = 30
THETA_C = 0.4 * np.pi
K_GRID = 2048                    # runtime-grid points for the exact amplitudes
N_STRATA = 5                     # stratified runtimes per algorithm run (N in the paper)
S_SHOTS = 10                     # Hadamard shots per real/imag part per node (S in the paper)
R_A = 24                         # independent runs per angle (for the +-1 sigma bar)
# Integer coefficients cancel the dynamical and leading 1/T bulk phase terms.
# Independent, equal-variance node phase errors have noise multiplier sqrt(33).
COARSE_RATIOS = np.array([1.0, 2.0, 4.0])
COARSE_COEFFS = np.array([-2.0, 5.0, -2.0])
# Average the integer-ladder phases over bump-randomized coarse runtimes.
T1 = 15.0
N_COARSE, M_COARSE = 128, 200   # randomized coarse samples, Hadamard shots per sample-node
SEED = 0
PARAMS = dict(model="spiral-heisenberg", N=N, J=J, B0=B0,
              lam=LAM, alpha=ALPHA, t=T, n_theta=N_THETA,
              est="2R+bump-stratified", k_grid=K_GRID, n_strata=N_STRATA,
              s_shots=S_SHOTS, r_a=R_A,
              coarse="integer-ladder-124-randomized", t1=T1,
              n_coarse=N_COARSE, m_coarse=M_COARSE, seed=SEED)
CACHE = HERE / "cache" / "fig3.npz"


def cached_compute(path, params, fn):
    "Load {arrays} from path if its stored params match, else compute and store."
    if path.exists():
        z = np.load(path, allow_pickle=True)
        if z["__params__"].item() == params:
            print(f"loaded cache {path}")
            return {k: z[k] for k in z.files if k != "__params__"}
    data = fn()
    path.parent.mkdir(exist_ok=True)
    np.savez(path, __params__=np.array(params, dtype=object), **data)
    print(f"wrote cache {path}")
    return data


def amplitude_grid(model):
    """Exact survival amplitudes on the runtime grid, plus the coarse-ladder nodes.

    Returns ``zs`` -- the (forward, reverse) amplitude arrays on the X grid at the
    three Richardson runtime scales -- and ``zc_f`` -- the forward amplitudes at
    the integer-ladder coarse runtimes ``T1, 2 T1, 4 T1``.
    """
    X = np.linspace(1.0 - LAM, 1.0 + LAM, K_GRID)
    runtimes = np.concatenate([T * X, ALPHA * T * X, ALPHA**2 * T * X])
    steps = default_steps(ALPHA**2 * (1.0 + LAM) * T)
    zf, zr = loop_amplitudes(model, runtimes, steps)
    coarse_rt = np.concatenate([q * T1 * X for q in COARSE_RATIOS])
    zc_f, _ = loop_amplitudes(model, coarse_rt,
                              default_steps(COARSE_RATIOS.max() * (1.0 + LAM) * T1))
    zs = [(zf[l * K_GRID:(l + 1) * K_GRID], zr[l * K_GRID:(l + 1) * K_GRID])
          for l in range(3)]
    zc = [zc_f[l * K_GRID:(l + 1) * K_GRID] for l in range(len(COARSE_RATIOS))]
    return (zs, zc)


def hadamard_mean(z, m, rng):
    "Per-element mean of m single-shot Hadamard estimates; z shape (K,) -> (K,)."
    z = np.asarray(z)
    p_re = np.clip((1.0 + z.real) / 2.0, 0.0, 1.0)
    p_im = np.clip((1.0 + z.imag) / 2.0, 0.0, 1.0)
    b_re = 2.0 * (rng.random((m, z.size)) < p_re) - 1.0
    b_im = 2.0 * (rng.random((m, z.size)) < p_im) - 1.0
    return b_re.mean(0) + 1j * b_im.mean(0)


def coarse_estimate(zc, rng):
    "Randomized integer-ladder branch lift: mean over bump runtimes of the ladder."
    idx = bump_indices(N_COARSE, rng)                         # X_k ~ bump (grid-sampled)
    phi = [np.angle(hadamard_mean(z[idx], M_COARSE, rng)) for z in zc]
    theta_k = wrap_to_pi(sum(c * p for c, p in zip(COARSE_COEFFS, phi)))
    return float(np.angle(np.mean(np.exp(1j * theta_k))))     # circular mean, theta_B + O(T1^-2)


def lift(x_mod_pi, center):
    "Representative of x (defined mod pi) in the pi-interval centered at center."
    return x_mod_pi + np.pi * np.round((center - x_mod_pi) / np.pi)


def richardson_weights(m, alpha):
    "Recursive-Richardson weights w_{m,l}."
    x = alpha ** (-2.0 * np.arange(m + 1))
    w = np.empty(m + 1)
    for l in range(m + 1):
        others = np.delete(x, l)
        w[l] = np.prod(-others / (x[l] - others))
    return w


# Inverse CDF of the bump density on the X grid (for trial sampling).
_UG = np.linspace(-1.0 + 1e-12, 1.0 - 1e-12, K_GRID)
_PDF = np.exp(-1.0 / (1.0 - _UG**2))
_CDF = np.cumsum(_PDF)
_CDF /= _CDF[-1]


def bump_indices(n, rng):
    "n grid indices distributed as the C-infinity bump density."
    return np.searchsorted(_CDF, rng.random(n))


# Equal-width strata of [1-lam, 1+lam] (grid blocks of equal size): stratum weights
# p_j = bump mass of I_j, and the conditional CDF of the bump within each block.
_EDGES = np.linspace(0, K_GRID, N_STRATA + 1).astype(int)
_P_STRATA = np.array([_PDF[a:b].sum() for a, b in zip(_EDGES[:-1], _EDGES[1:])])
_P_STRATA /= _P_STRATA.sum()
_CDF_STRATA = [np.cumsum(_PDF[a:b]) / _PDF[a:b].sum()
               for a, b in zip(_EDGES[:-1], _EDGES[1:])]


def stratified_bump_indices(rng):
    """One grid index per stratum, X_j ~ bump conditioned on I_j; returns (idx, p).

    ``idx[j]`` is the sampled grid index in stratum j and ``p[j]`` = mu(I_j) the
    weight of that stratum, so that sum_j p[j] f(X_j) is unbiased for E_X[f].
    """
    idx = np.array([a + np.searchsorted(c, rng.random())
                    for a, c in zip(_EDGES[:-1], _CDF_STRATA)])
    return idx, _P_STRATA


W2 = richardson_weights(2, ALPHA)


def run_pipeline(grid, rng):
    """One full estimate: coarse lift + stratified runtimes + per-runtime Richardson.

    For every stratum j and Richardson node l the forward and reverse overlaps are
    estimated from S_SHOTS shots each (real and imaginary parts), the node phase
    arg(z_f z_r)/2 is lifted onto the coarse branch, the two-fold Richardson
    combination is formed per runtime, and the strata are averaged with weights p_j.
    """
    zs, zc = grid
    coarse = coarse_estimate(zc, rng)
    idx, p = stratified_bump_indices(rng)             # one X_j per stratum
    Theta = np.zeros(N_STRATA)                        # Richardson combination per runtime
    for l, (zf_l, zr_l) in enumerate(zs):
        zf = hadamard_mean(zf_l[idx], S_SHOTS, rng)   # S shots for Re, S for Im
        zr = hadamard_mean(zr_l[idx], S_SHOTS, rng)
        Theta += W2[l] * lift(np.angle(zf * zr) / 2.0, coarse)
    return float(np.sum(p * Theta))                   # compare mod 2 pi


def compute():
    thetas = np.linspace(0.15 * np.pi, 0.85 * np.pi, N_THETA)
    models = [SpiralHeisenbergChain(N=N, J=J, B0=B0, theta=float(th)) for th in thetas]

    with ProcessPoolExecutor(max_workers=10) as ex:
        grids = list(ex.map(amplitude_grid, models))

    rng = np.random.default_rng(SEED)
    analytic = np.array([m.berry_phase for m in models])

    # R_A independent full-pipeline runs per angle: the plotted point is their mean,
    # lifted onto the branch of the mean, and the +-1 sigma error bar is the spread
    # of a single run (std over the R_A runs).
    est_mean = np.empty(N_THETA)
    est_std = np.empty(N_THETA)
    for i, g in enumerate(grids):
        runs = np.array([run_pipeline(g, rng) for _ in range(R_A)])
        centered = analytic[i] + wrap_to_pi(runs - analytic[i])   # common branch
        est_mean[i] = centered.mean()
        est_std[i] = centered.std(ddof=1)
    return dict(thetas=thetas, analytic=analytic,
                est_mean=est_mean, est_std=est_std)


def main():
    d = cached_compute(CACHE, PARAMS, compute)
    thetas, analytic = d["thetas"], d["analytic"]
    twopi = 2.0 * np.pi

    dev = np.abs(wrap_to_pi(d["est_mean"] - analytic))
    print(f"  N={N_STRATA} stratified runtimes x S={S_SHOTS} shots/run, {R_A} runs/angle: "
          f"mean-dev median={np.median(dev):.2e}, "
          f"max={dev.max():.2e} rad; median 1-sigma={np.median(d['est_std']):.2e} rad")

    fig, (axA, axG) = plt.subplots(
        2, 1, figsize=(7.2, 6.2), sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1.0], "hspace": 0.08})

    # Full pipeline vs cone angle, canonical mod-2pi window, +-1 sigma error bars.
    th_f = np.linspace(thetas[0], thetas[-1], 400)
    models_f = [SpiralHeisenbergChain(N=N, J=J, B0=B0, theta=float(t)) for t in th_f]
    ana_f = np.array([m.berry_phase for m in models_f]) % twopi
    gap_f = np.array([m.gap for m in models_f])
    jump = np.abs(np.diff(ana_f)) > np.pi
    ana_f[1:][jump] = np.nan

    axA.plot(th_f, ana_f, "-", lw=2, color="0.4", label="analytic")
    axA.errorbar(thetas, d["est_mean"] % twopi, yerr=d["est_std"], fmt="D", ms=6,
                 color="C3", capsize=3, lw=1.2,
                 label="Hadamard-test algorithm\n"
                       rf"({N_STRATA:d} stratified runtimes $\times$ {S_SHOTS:d} shots, $\pm1\sigma$)")
    axA.set_ylim(0, twopi)
    axA.set_yticks([0, np.pi/2, np.pi, 3*np.pi/2, twopi],
                   [r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
    axA.set_ylabel(r"Berry phase $\theta_B$ mod $2\pi$  (rad)")
    axA.set_title(rf"Hadamard-test algorithm: spiral Heisenberg chain "
                  rf"($L={N}$ sites, $T={T:.0f}$)")
    axA.legend(fontsize=11, loc="lower left", frameon=True, framealpha=0.9,
               edgecolor="0.8", fancybox=False)
    axA.grid(True, alpha=0.2)

    # Bottom strip: the instantaneous gap Delta(theta) -- context for the error-bar
    # size (the deepest-gap angles fluctuate most).
    axG.plot(th_f, gap_f, "-", lw=1.8, color="C0")
    axG.fill_between(th_f, 0.0, gap_f, color="C0", alpha=0.12)
    axG.set_ylim(0.0, 0.47)
    axG.set_yticks([0.1, 0.2, 0.3, 0.4])
    axG.set_ylabel(r"gap $\Delta(\theta)$")
    axG.set_xticks([np.pi/6, np.pi/3, np.pi/2, 2*np.pi/3, 5*np.pi/6],
                   [r"$\pi/6$", r"$\pi/3$", r"$\pi/2$", r"$2\pi/3$", r"$5\pi/6$"])
    axG.set_xlabel(r"cone angle $\theta$")
    axG.grid(True, alpha=0.2)

    fig.tight_layout()
    path = HERE / "fig3.pdf"
    fig.savefig(path, bbox_inches="tight")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
