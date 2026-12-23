# Mathematical method and change log

## v0.2.1 priority: loop-following first

`PipelineConfig.loop_following()` selects a constant ambient-speed geometric
clock. Let ell(theta)=|gamma'(theta)| and L=integral ell(theta) dtheta. Set
`clock_density=ell/L` and angular speed `s/(T*clock_density)`. On a regular
curve this gives ambient speed L/T. The existing density-based clock remains
the default of `CycleConfig()` and can be enabled as a later refinement.
Both clocks retain tangent motion and off-curve attraction. The reference
clock and empirical angular density are stored separately.

The neural model uses this reference clock in its positive, period-normalized
speed multiplier. In constant-speed mode its historical `flux` term is a
reference-speed prior, not a claim of empirical mass conservation. The loop-first
preset disables the sampling-density stationarity loss. Static graph OT is
retained; its heuristic duration uses cumulative reference-clock time.

Constant-speed fitting does not interpret density as residence time, so it is
allowed on stage-stratified data without sampling weights. Biological timing
still requires external evidence or a justified density correction.

The primary evaluator starts at observed cells, follows several cycles, checks
circulation and drift, and compares trajectory/data support in both directions.
It does not require matching biological labels, correct speed, or exact return
time. Speed and phase diagnostics remain available separately. A field following
its constructed spline is not proof that this spline is the biological cycle.

## Retained foundations

Symmetric k-nearest-neighbor graph; corrected effective resistance for Rips
persistence; H1 persistent cohomology and persistence diagrams; integer lifting,
harmonic smoothing and reduction modulo one; static entropic graph transport
with a forward angular barrier; inverse-density speed under constant flux;
neural refinement with kinetic, stationarity, alignment and cyclic terms.

## References

- Damrich, Berens & Kobak, *Persistent Homology for High-dimensional Data Based
  on Spectral Methods*, NeurIPS 2024. Supplied PDF, Sections 5-6, Eq. 1 and 6.
- de Silva & Vejdemo-Johansson, *Persistent Cohomology and Circular Coordinates*,
  supplied 2009 preprint, Sections 2.4-2.6. https://arxiv.org/abs/0905.4887

## Spectral topology

For unweighted symmetric adjacency A and degree matrix D, diagonalize
L_sym = I - D^(-1/2) A D^(-1/2). Write nontrivial eigenpairs as (mu_j,u_j).
The corrected embedding from Damrich et al., Eq. 6, is

    E_ij = u_j(i) (1-mu_j) / sqrt(mu_j * degree_i).

Use squared Euclidean distances between rows. Uncorrected resistance instead
uses 1/sqrt(mu_j). A common median rescaling only changes filtration units,
not simplex order. The squared-distance convention is retained; this is not
an ordinary Euclidean metric. All eigenvectors are used, not a 2-D substitute.

**Change:** the spectral formula avoids cancellation between degree corrections
and naive resistance. A test compares it to the combinatorial-Laplacian
pseudoinverse. Disconnected graphs raise rather than invent cross-component
distances.

Persistence uses at most 400 uniformly sampled landmarks by default. Indices
and seed are saved. This explicit approximation controls dense O(m^2) storage
and O(m^3) spectral work, but can miss rare regions. Increase the cap and compare
seeds. There is no silent filtration truncation.

## Circular coordinates

Choose a class by persistence rank and a scale strictly inside its finite
birth/death interval. Censored infinite deaths are rejected. The selected Rips
complex must be connected; isolated vertices do not receive arbitrary zero
angles. Adjust preprocessing or scale if this fails.

Center finite-field coefficients in Z and check d1(alpha)=0 on **every triangle**.
An invalid lift raises with guidance to change prime, class or scale. Integer
repair is not implemented or silently approximated. Solve

    min_f sum_edges w_e * (alpha_e + f_j-f_i)^2,
    theta_i = 2*pi * ((f_i-f_0) mod 1).

Unweighted smoothing from the paper is `edge_weighting="uniform"`. The existing
project's density weighting is retained as an option/default,
w_e=1/(degree_i+degree_j). **Correction:** multiply LSQR rows by sqrt(w), not w;
the old code squared the stated weights. Density weighting is a project
extension, not a theorem from the paper.

Non-landmark/new angles use local inverse-distance-weighted circular averages.
This interpolation is reported separately from persistent cohomology. Distant
queries or low circular concentration are flagged. A meaningful continuous
angle over all of R^D is not assumed.

## Curve and density

Retain a periodic cubic spline gamma(theta) through angularly binned means.
**Change:** periodically smooth bins before fitting to reduce derivative noise;
zero smoothing recovers unsmoothed bin means. Use a positive periodic von Mises
KDE with an explicit bandwidth in radians, plus a documented density floor.

For normalized angular density p, chosen period T and orientation s in {-1,+1},

    dtheta/dt = s/(T*p(theta)),
    v(gamma(theta)) = gamma'(theta)*dtheta/dt.

Angular density differs from density per arc length. Positive importance
weights can correct known selection bias. The matrix cannot identify unknown
selection probabilities. Constant flux ignores growth, division sources/sinks,
and cell-cycle exit. These remain assumptions, not inferred facts.

## Static graph transport: time units repaired

Balanced Sinkhorn transport uses spectral ground cost plus the existing convex
barrier favoring forward angular steps in (0,delta). Marginals are uniform over
observed landmarks. Marginal residual and allowed-forward mass are reported;
poor convergence raises. A soft barrier may permit backward/long steps.

For plan P, u_i=(row_normalize(P) X)_i-X_i. **Correction:** the velocity target
is u/dt, rather than treating displacement as velocity. Supply dt explicitly
or use the heuristic dt=T*E_P[forward cumulative-probability increment] from the
fitted density. This static plan does not solve dynamic Benamou-Brenier OT.

Project chord velocities onto the forward curve tangent for neural warm start,
preventing an inward on-cycle bias. Plan, displacement, dt and velocity remain
inspectable. Marginals still reflect observed sampling; importance weighting
of the static plan itself is not implemented.

## Neural refinement: structural change

The earlier unconstrained vector MLP remains in `velocity_ot`. The new model
learns a positive multiplier a_phi=exp(2*tanh(MLP(cos(theta),sin(theta)))). Let
Z=integral p(theta)/a_phi(theta) dtheta and set

    dtheta/dt = s*Z*a_phi(theta)/(T*p(theta)).

This keeps motion tangent, fixes orientation, and normalizes one revolution to
T by quadrature. It removes constant-speed scaling ambiguity. The network
adjusts relative speed; it cannot repair a bad loop. The multiplier is bounded
between exp(-2) and exp(2) before period normalization.

Off the curve, use nearest local spline projection and add
`-attraction/T*(x-gamma(theta))`. This is an assumed extension, piecewise
differentiable across projection branches. It may be ambiguous near self
intersections or far from the observed loop.

Retain kinetic action, localized time-average stationarity, angular alignment,
and cyclic closure. **Add** relative flux penalty

    mean_theta (Z*a_phi(theta)-1)^2.

With fixed geometry, alignment is mainly a diagnostic and redundant on the
exact loop. Period normalization and flux are the substantive new constraints.
Closure is **pointwise** to preserve seed identity, unlike distribution matching
which can exchange seeds. Winding is evaluated separately on dense trajectories.

Stationarity compares uniformly timed trajectories from a localized arc with
the observed, optionally importance-weighted distribution. No synthetic
transverse noise is added in this version. Noisy observations can compete with
the curve model; compare the baseline and residuals. Optional source/target
populations at a supplied duration give a temporal anchor. T is user-selected,
not automatically estimated from those populations.

**OT correction:** include KL entropy in each regularized OT value, use one fixed
spatial scale for all cross/self costs, then debias. The old code subtracted
cost-only values with independently normalized costs. New log-domain iterations
are differentiable; their numerical accuracy remains a tuning parameter.

## Interpretation

Winding, closure, flux and curve distance are internal diagnostics, not
independent biological validation. Baseline flux consistency holds by
construction. Validate phase/direction/speed against synthetic truth or
independent biological evidence. Repeat integration at a finer resolution when
fast segments may produce numerical phase aliasing.
