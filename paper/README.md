# Paper figures

Run each script from the repository root:

```sh
uv run python paper/fig1.py
uv run python paper/fig2.py
uv run python paper/fig3.py
uv run pytest
```

Each script writes `figN.pdf` beside itself. Plotting requires LaTeX for
Computer Modern fonts. Numerical routines are in `berry_cancellation/`.
All figures use exact initial ground states.

## Figure 1: cancellation cascade

The model is an open four-site Heisenberg chain,

\[
H(s)=-\sum_i\mathbf B_i(s)\cdot\mathbf S_i
     +J\sum_{i=0}^{2}\mathbf S_i\cdot\mathbf S_{i+1},
\qquad \mathbf S_i=\boldsymbol\sigma_i/2,
\]

with `J = B0 = 1` and
\(\mathbf B_i(s)=B_0(\sin\theta\cos(2\pi s+2\pi i/4),
\sin\theta\sin(2\pi s+2\pi i/4),\cos\theta)\).
A rotating-frame matrix exponential gives the exact propagator.
For this even-site chain, the reference Berry phase is
\(2\pi\langle S^z_{\rm tot}\rangle_0\pmod{2\pi}\).

| Parameter | Value |
|---|---|
| Bump window half-width | `lambda = 0.6` |
| Richardson ratio | `alpha = 1.7` |
| Panel (a) base runtime | `T = 30` |
| Panel (a) cone angles | 30 points in `[0.15*pi, 0.85*pi]` |
| Runtime strata per estimate | 5, equal width with conditional bump sampling |
| Independent repeats per angle | 10 |
| Panel (b) cone angle | `theta = 0.39*pi` |
| Panel (b) runtimes | 22 logarithmically spaced points in `[20, 200]` |
| Random seed | 0 |

Panel (a) compares the runtime-scaling, forward–reverse, and randomized
Richardson estimates. Overlaps are evaluated exactly; its error bars describe
runtime sampling, not projective measurement noise. Points are means over ten
repeats, and bars are single-estimate standard deviations.

Panel (b) illustrates the cancellation cascade at the stated cone angle.
The randomized bias is evaluated by deterministic quadrature of the signed
phase error. Grey reference lines show the powers `T^-1`, `T^-2`, `T^-4`, and
`T^-6`; their prefactors are set from the tail data. Finite-window oscillations
and apparent slopes depend on the cone angle and runtime interval.

In Figures 1–2, the analytic reference resolves the mod-pi branches before
Richardson extrapolation. These panels test phase errors on the correct branch.
Runtime-scaling outputs are shown directly modulo `2*pi`. Figure 3 implements
branch resolution from sampled overlaps.

## Figure 2: endpoint and interior gap dependence

The spin-1/2 Hamiltonian is
\(H(s)=-\mathbf B(s)\cdot\boldsymbol\sigma/2\), with cone angle
\(\theta=0.4\pi\), azimuth \(2\pi s\), and magnitude
\(B(s)=1-a\sin^2(\pi s)\). The cases `a = 0` and `a = 0.4` have the same
endpoint gap 1 and interior minimum gaps 1 and 0.6, respectively.

There are 18 logarithmically spaced base runtimes in `[20, 400]`.
Panel (b) shows the single-evolution error; panel (c) uses one Richardson level
with `alpha = 2`. Panel (d) uses one Richardson level with `alpha = 1.75` and
uniform runtime randomization of half-width `lambda = 0.7`.

The uniform distribution gives decay order `M = 1`. The displayed leading
oscillatory bound is

\[
C\frac{\|\dot H(0)\|^2}{\Delta(0)^4\Delta_{\min}T^3},
\qquad
C=C_1L_{1,3}(\alpha)\approx12.1,
\]

where \(C_1=(1-\lambda)^{-2}/\lambda\) and
\(L_{1,3}(\alpha)=\sum_\ell |w_{1,\ell}|\alpha^{-3\ell}\).
This constant is computed without fitting. The plotted expression describes
the leading oscillatory contribution; the asymptotic theorem also contains
higher-order remainder terms. Panel (c) compares the two loops against the
same endpoint reference scale; their individual oscillations need not coincide.

Propagation uses the fourth-order Magnus method. Runtime averages use Simpson
quadrature with a grid adapted to the oscillation frequency. Time-step and
runtime-quadrature errors are separate convergence checks.

## Figure 3: sampled algorithm with branch lifting

The model and angle sweep are those of Figure 1. Fine estimates use `T = 30`,
`lambda = 0.6`, `alpha = 1.7`, and two Richardson levels.

The coarse estimate uses forward overlap phases in the integer combination

\[
\Theta_I=-2\varphi(T_1)+5\varphi(2T_1)-2\varphi(4T_1)\pmod{2\pi}.
\]

Here `T1 = 15` is itself bump-randomized. The integer phases are combined by a
circular mean. Integer coefficients cancel the dynamical and leading inverse-time
bulk phase terms without unwrapping individual node phases.

| Parameter | Value |
|---|---|
| Coarse runtime samples | 128 |
| Coarse shots per real/imaginary component per node | 200 |
| Fine runtime strata | 5 |
| Fine shots per real/imaginary component per direction per node | 10 |
| Fine Richardson nodes | 3 |
| Independent runs per angle | 24 |
| Runtime grid points | 2048 |
| Random seed | 0 |

For each fine node the phase `arg(z_f*z_r)/2` is lifted to the interval of width
pi centered on the coarse estimate. Richardson extrapolation is applied before
the weighted average over strata. Phases are extracted before runtime averaging.

The coarse and fine stages use 153,600 and 600 Hadamard shots per run,
respectively. Plotted points are means of 24 independent runs; error bars show
the standard deviation of a single run, including projective shot noise and
runtime sampling. The analytic reference is used for plotting and evaluating
errors, not for the algorithm's branch choice.

## Reproduction and conventions

- Parameters and random seeds are defined in each script. Expensive calculations
  use worker processes and are stored in `cache/figN.npz`.
- Caches are matched against `PARAMS`, not source-code hashes. Move a cache file
  aside to force regeneration after changing the physics implementation.
- `uv.lock` records dependencies. Record the repository commit with any results
  generated using modified parameters or code.
- Figures 1–2 evaluate overlaps directly. Figure 1(a) samples runtimes, while
  Figure 1(b) and Figure 2 evaluate randomized biases by deterministic quadrature.
  Figure 3 additionally samples projective Hadamard outcomes.
- The many-body propagator uses an exact rotating-frame matrix exponential.
  Its Berry phase is `2*pi*<Sz_tot> - N*pi` modulo `2*pi`; the endpoint correction
  is pi for odd site counts and zero for even site counts.
- Modulo conventions in the numerical helpers are `[-pi, pi)` and
  `[-pi/2, pi/2)`. Berry-phase sweep plots use `[0, 2*pi)`.
