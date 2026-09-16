"""Figure 1: Berry-phase estimation on the four-site spiral Heisenberg chain.

Parameters: open boundaries, J = B0 = 1, bump window lambda = 0.6,
Richardson ratio alpha = 1.7, and random seed 0.

(a) Cone-angle sweep at T = 30 with 30 angles in [0.15*pi, 0.85*pi].
Randomized estimates use five equal-width strata and ten independent repeats;
error bars are single-estimate standard deviations. Overlap amplitudes are
computed exactly. Forward-reverse and Richardson estimates use the analytic
reference to resolve their mod-pi branches; runtime scaling uses raw outputs.

(b) An illustrative cancellation cascade at theta = 0.39*pi (gap about 0.36),
with 22 runtimes in [20, 200]. Randomized biases are deterministic quadratures
of the signed phase error. Grey lines indicate reference powers; finite-window
oscillations depend on the cone angle and runtime interval.

Results are cached in cache/fig1.npz and matched against PARAMS.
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
from berry_cancellation.estimators import (
    single_phase_error, forward_reverse_error, randomized_richardson_bias,
    runtime_scaling_theta_B, _recursive_richardson_error,
    _theta_B_forward_reverse, default_steps,
)
from berry_cancellation.reference import wrap_to_pi, wrap_to_half_pi

N, J, B0 = 4, 1.0, 1.0
# One randomization parameter set for both panels.
LAM, ALPHA = 0.6, 1.7
# Panel (a): small-runtime Berry-phase check. T = 30 keeps the whole sweep
# (deepest gap ~ 0.11) at T*Delta >~ 3.3, where the 2-Richardson estimate is on the
# curve everywhere; N = 5 stratified runtimes per estimate.
TCHK = 30.0
N_THETA = 30
THETA_LO, THETA_HI = 0.15 * np.pi, 0.85 * np.pi
# Panel (b) cascade angle: theta = 0.39 pi gives the cleanest cascade over a
# 10-angle sweep at this lambda -- the 2R curve holds its T^-6 slope with the
# smallest log-residual (gap Delta = 0.36).
THETA_C = 0.39 * np.pi
T_MIN, T_MAX, N_T = 20.0, 200.0, 22
N_SHOTS, SEED = 5, 0             # stratified runtimes per estimate (N in the paper)
R_REP = 10                       # independent stratified estimates per angle (for the +-1 sigma bar)
PARAMS = dict(N=N, J=J, B0=B0, lam=LAM, alpha=ALPHA, tchk=TCHK, n_theta=N_THETA,
              n_shots=N_SHOTS, n_rep=R_REP, seed=SEED, rs_alpha="hmax-scale",
              panel_a="rs+fr+1r+2r-stratified", theta_lo=THETA_LO, theta_hi=THETA_HI,
              theta_c=THETA_C, t_min=T_MIN, t_max=T_MAX, n_t=N_T)
CACHE = HERE / "cache" / "fig1.npz"


def sample_bump_stratified(n, lam, rng):
    """Stratified draw: one X per equal-width stratum of [1-lam, 1+lam]; returns (X, p).

    The window is cut into ``n`` intervals of equal width, ``p[j]`` is the bump mass
    of interval j and ``X[j]`` is drawn from the bump density conditioned on it, so
    that ``sum_j p[j] f(X[j])`` is unbiased for ``E_X[f]``.
    """
    ug = np.linspace(-1.0, 1.0, 4001)
    pdf = np.zeros_like(ug)
    ins = np.abs(ug) < 1.0
    pdf[ins] = np.exp(-1.0 / (1.0 - ug[ins] ** 2))
    edges = np.linspace(-1.0, 1.0, n + 1)
    X = np.empty(n)
    p = np.empty(n)
    for j in range(n):
        m = (ug >= edges[j]) & (ug <= edges[j + 1])
        u, w = ug[m], pdf[m]
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(u))])
        p[j] = cdf[-1]
        X[j] = 1.0 + lam * np.interp(rng.random() * cdf[-1], cdf, u)
    return X, p / p.sum()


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


def compute():
    thetas = np.linspace(THETA_LO, THETA_HI, N_THETA)
    models = [SpiralHeisenbergChain(N=N, J=J, B0=B0, theta=float(th)) for th in thetas]
    model = SpiralHeisenbergChain(N=N, J=J, B0=B0, theta=THETA_C)
    T = np.geomspace(T_MIN, T_MAX, N_T)
    steps = default_steps(T.max())

    with ProcessPoolExecutor(max_workers=10) as ex:
        # (a) per-model small-T estimates.
        fut_rs = [ex.submit(runtime_scaling_theta_B, m, TCHK) for m in models]
        fut_fr = [ex.submit(_theta_B_forward_reverse, m, np.array([TCHK]),
                            default_steps(TCHK)) for m in models]
        rng = np.random.default_rng(SEED)
        # R_REP independent stratified draws per angle, each N_SHOTS runtimes
        # (one per equal-width stratum) with weights p; all evaluated in one batch.
        draws = [[sample_bump_stratified(N_SHOTS, LAM, rng) for _ in range(R_REP)]
                 for _ in models]
        shots = [TCHK * np.concatenate([X for X, _ in dr]) for dr in draws]
        weights = [np.array([p for _, p in dr]) for dr in draws]   # (R_REP, N_SHOTS)
        fut_2r = [ex.submit(_recursive_richardson_error, m, r, ALPHA, 2,
                            default_steps(ALPHA**2 * r.max()))
                  for m, r in zip(models, shots)]
        fut_1r = [ex.submit(_recursive_richardson_error, m, r, ALPHA, 1,
                            default_steps(ALPHA * r.max()))
                  for m, r in zip(models, shots)]
        # (b) per-runtime cascade curves.  The O(T^-1) baseline is the naive
        # runtime-scaling reconstruction (same method as panel a), which the
        # forward-reverse + Richardson + bump cascade then beats.
        fut_rsb = [ex.submit(runtime_scaling_theta_B, model, float(t)) for t in T]
        fut_f = [ex.submit(forward_reverse_error, model, np.array([t]), steps) for t in T]
        fut_1 = [ex.submit(randomized_richardson_bias, model, np.array([t]),
                           alpha=ALPHA, lam=LAM, levels=1, dist="bump") for t in T]
        fut_2 = [ex.submit(randomized_richardson_bias, model, np.array([t]),
                           alpha=ALPHA, lam=LAM, levels=2, dist="bump") for t in T]
        rs_raw = np.array([f.result() for f in fut_rs])
        fr_raw = np.array([f.result()[0] for f in fut_fr])
        # Stratified estimates: sum_j p_j err_j per draw -> (N_THETA, R_REP) signed errors.
        mc_err = np.array([np.sum(w * f.result().reshape(R_REP, N_SHOTS), axis=1)
                           for f, w in zip(fut_2r, weights)])
        mc1_err = np.array([np.sum(w * f.result().reshape(R_REP, N_SHOTS), axis=1)
                            for f, w in zip(fut_1r, weights)])
        e_rs = np.abs(wrap_to_pi(np.array([f.result() for f in fut_rsb]) - model.berry_phase))
        e_fr = np.concatenate([f.result() for f in fut_f])
        e_b1 = np.concatenate([f.result() for f in fut_1])
        e_b2 = np.concatenate([f.result() for f in fut_2])

    analytic = np.array([2.0 * np.pi * float(np.real(m.psi0.conj() @ m.Sz_tot @ m.psi0))
                         for m in models])
    gaps = np.array([m.gap for m in models])
    return dict(thetas=thetas, analytic=analytic, gaps=gaps,
                rs_raw=rs_raw, fr_raw=fr_raw, mc_err=mc_err, mc1_err=mc1_err, T=T,
                e_rs=e_rs, e_fr=e_fr, e_b1=e_b1, e_b2=e_b2)


def main():
    d = cached_compute(CACHE, PARAMS, compute)
    thetas, analytic, T = d["thetas"], d["analytic"], d["T"]
    est_rs = analytic + wrap_to_pi(d["rs_raw"] - analytic)          # theta_B mod 2 pi
    est_fr = analytic + wrap_to_half_pi(d["fr_raw"] - analytic)     # theta_B mod pi
    est_2r = analytic + d["mc_err"].mean(axis=1)                    # mean of R_REP stratified estimates (mod pi)
    est_1r = analytic + d["mc1_err"].mean(axis=1)
    ihard = int(np.argmin(d["gaps"]))
    print(f"  T={TCHK:.0f}: runtime-scaling median dev={np.median(np.abs(est_rs - analytic)):.1e}, "
          f"FR median dev={np.median(np.abs(est_fr - analytic)):.1e}, "
          f"2R+bump (N={N_SHOTS} stratified) median dev={np.median(np.abs(est_2r - analytic)):.1e}")
    print(f"  deepest-gap angle theta/pi={thetas[ihard]/np.pi:.2f} (gap={d['gaps'][ihard]:.3f}): "
          f"2R dev={np.abs(est_2r-analytic)[ihard]:.1e}")
    print(f"  gap range over sweep: [{d['gaps'].min():.3f}, {d['gaps'].max():.3f}]")

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(14.8, 5.0))

    # (a) Berry phase vs cone angle at a small, cheap runtime.
    twopi = 2.0 * np.pi
    th_f = np.linspace(thetas[0], thetas[-1], 800)
    models_f = [SpiralHeisenbergChain(N=N, J=J, B0=B0, theta=float(t)) for t in th_f]
    ana_f = np.array([2.0 * np.pi * float(np.real(m.psi0.conj() @ m.Sz_tot @ m.psi0))
                      for m in models_f]) % twopi
    jump = np.abs(np.diff(ana_f)) > np.pi
    ana_f[1:][jump] = np.nan
    axA.plot(th_f, ana_f, "-", lw=2, color="0.4", label="analytic")
    axA.plot(thetas, d["rs_raw"] % twopi, "o", ms=6, color="C0",
             label="runtime scaling")
    axA.plot(thetas, est_fr % twopi, "s", ms=6, color="C1", label=r"forward--reverse")
    sig1 = d["mc1_err"].std(axis=1, ddof=1)      # +-1 sigma of a single stratified estimate
    axA.errorbar(thetas, est_1r % twopi, yerr=sig1, fmt="^", ms=6, color="C2",
                 capsize=3, lw=1.2,
                 label=rf"1 Richardson + bump ({N_SHOTS} stratified runtimes, $\pm1\sigma$)")
    sig = d["mc_err"].std(axis=1, ddof=1)
    axA.errorbar(thetas, est_2r % twopi, yerr=sig, fmt="D", ms=6, color="C3",
                 capsize=3, lw=1.2,
                 label=rf"2 Richardson + bump ({N_SHOTS} stratified runtimes, $\pm1\sigma$)")
    print(f"  single-estimate 1-sigma range (2R): [{sig.min():.1e}, {sig.max():.1e}] rad")
    axA.set_ylim(0, twopi)
    axA.set_yticks([0, np.pi/2, np.pi, 3*np.pi/2, twopi],
                   [r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
    axA.set_xticks([np.pi/6, np.pi/3, np.pi/2, 2*np.pi/3, 5*np.pi/6],
                   [r"$\pi/6$", r"$\pi/3$", r"$\pi/2$", r"$2\pi/3$", r"$5\pi/6$"])
    axA.set_xlabel(r"cone angle $\theta$")
    axA.set_ylabel(r"Berry phase $\theta_B$ mod $2\pi$  (rad)")
    axA.set_title(rf"(a) Berry phase at small $T={TCHK:.0f}$ "
                  rf"($\lambda={LAM:g}$, $\alpha={ALPHA:g}$)")
    # Estimator markers below the axes; the "analytic" reference curve inside.
    hA, lA = axA.get_legend_handles_labels()
    leg_est = axA.legend(hA[1:], lA[1:], fontsize=12, ncol=2, loc="upper center",
                         bbox_to_anchor=(0.5, -0.14), frameon=False)
    axA.add_artist(leg_est)
    axA.legend(hA[:1], lA[:1], fontsize=12, loc="lower left", frameon=True,
               framealpha=0.9, edgecolor="0.8", fancybox=False)
    axA.grid(True, alpha=0.2)

    # (b) error-cancellation cascade vs runtime.
    axB.loglog(T, d["e_rs"], "o-", ms=5, color="C0", label=r"runtime scaling")
    axB.loglog(T, d["e_fr"], "s-", ms=5, color="C1", label=r"forward--reverse")
    axB.loglog(T, d["e_b1"], "^-", ms=5, color="C2", label=r"1 Richardson + bump")
    axB.loglog(T, d["e_b2"], "D-", ms=5, color="C3", label=r"2 Richardson + bump")
    tail = T >= np.sqrt(T[0] * T[-1])
    for power, e, style in [(-1, d["e_rs"], ":"), (-2, d["e_fr"], "--"),
                            (-4, d["e_b1"], (0, (5, 1))), (-6, d["e_b2"], "-.")]:
        c = np.median(e[tail] / T[tail] ** power)
        axB.loglog(T, c * T ** power, color="0.55", lw=1.0, linestyle=style,
                   label=rf"$\propto T^{{{power}}}$")
    axB.set_xlabel("runtime $T$")
    axB.set_ylabel(r"bias  $|\mathbb{E}[\tilde\theta_B] - \theta_B|$  (rad)")
    axB.set_xlim(18.0, 230.0)
    gap_c = SpiralHeisenbergChain(N=N, J=J, B0=B0, theta=THETA_C).gap
    axB.set_title(rf"(b) cascade at $\theta={THETA_C/np.pi:g}\pi$ "
                  rf"($\Delta={gap_c:.2f}$, $\alpha={ALPHA:g}$, $\lambda={LAM:g}$)")
    # Estimator curves below the axes; the T^-n reference slopes inside.
    hB, lB = axB.get_legend_handles_labels()
    leg_curves = axB.legend(hB[:4], lB[:4], fontsize=12, ncol=2, loc="upper center",
                            bbox_to_anchor=(0.5, -0.14), frameon=False)
    axB.add_artist(leg_curves)
    axB.legend(hB[4:], lB[4:], fontsize=11, ncol=2, loc="lower left", frameon=True,
               framealpha=0.9, edgecolor="0.8", fancybox=False)
    axB.grid(True, which="both", alpha=0.2)

    fig.tight_layout()
    fig.subplots_adjust(wspace=0.24)   # ~1.5x the default gap between the two panels
    path = HERE / "fig1.pdf"
    fig.savefig(path, bbox_inches="tight")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
