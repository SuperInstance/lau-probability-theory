# lau-probability-theory

Classical probability as computable objects: discrete and continuous
distributions behind one trait, conjugate Bayesian updates, z/t/chi-squared
tests, Gaussian and Clayton copulas, Metropolis–Hastings sampling, and
simulation checks of the limit theorems. Approximations are named as
approximations, with their error sources stated.

```toml
[dependencies]
lau-probability-theory = "0.1.1"
```

## Why it exists

What does this distribution predict, what should I believe after seeing
data, and is this sample consistent with that hypothesis — computed
from formulas, not looked up in tables? The negative space: no
multivariate distributions beyond two copulas, no automatic
differentiation, no Hamiltonian Monte Carlo, no time-series models, and
no guarantee that a constructor argument is validated (several panic,
some silently produce nonsense — see API guide). For entropy/channel
quantities use
[lau-information-theory](https://github.com/SuperInstance/lau-information-theory);
for descriptive statistics use
[flux-census](https://github.com/SuperInstance/flux-census). Production
statistical work should prefer a maintained crate such as `statrs`;
this crate's value is a small, readable, formula-level implementation
for agent systems.

## Theory

**Distributions.** `Distribution` trait: `pdf` (density or mass),
`cdf`, `mean`, `variance`, `sample(&mut rng)`, `mgf`. Discrete:
`Bernoulli`, `Binomial`, `Poisson`, `Geometric` (trials until first
success, support $\{1,2,\dots\}$), `Hypergeometric`. Continuous:
`Uniform`, `Normal`, `Exponential`, `Gamma` (shape/rate), `Beta`.
Special functions are implemented in-crate: Lanczos log-gamma,
regularised incomplete gamma/beta by series, normal CDF via the
Abramowitz–Stegun erf approximation (absolute error ≲ $1.5\times10^{-7}$
in erf, so CDF values are good to about 7 decimal digits, not machine
precision), inverse normal CDF by the Abramowitz–Stegun rational
approximation (error ≲ $4.5\times10^{-4}$ — adequate for quantiles to
3 decimals, not for tail work). `SampleStats::from_samples` uses the
sample variance (÷(n−1)), unlike flux-census's population variance.

**Bayesian updates (conjugate only).** Normal–normal:
posterior precision adds, $\sigma_{post}^{-2} = \sigma_{prior}^{-2} +
n\sigma_{like}^{-2}$, mean precision-weighted. Beta–binomial:
$\text{Beta}(\alpha,\beta)$ with $s$ successes and $f$ failures becomes
$\text{Beta}(\alpha+s, \beta+f)$; `predictive_success` is the posterior
mean $\alpha/(\alpha+\beta)$. Gamma–Poisson similarly. Credible
intervals invert the Beta CDF numerically. Non-conjugate posteriors are
the MCMC module's job, not these types'.

**Tests.** Two-sided throughout. `z_test`: known $\sigma$,
$z = (\bar x-\mu_0)/(\sigma/\sqrt n)$, $p = 2(1-\Phi(|z|))$.
`t_test`: unknown $\sigma$, df $= n-1$; the t CDF is exact via the
regularised beta for df ≤ 30 and **switches to the normal
approximation above 30** — a small discontinuity in $p$ at the switch
is inherited behaviour, stated here. `chi_squared_test`:
$\sum (o-e)^2/e$ with df $=$ categories $-1$ (no fitted-parameter
adjustment); length mismatch panics, expected counts of zero divide by
zero. `reject_null` is $p < \alpha$; `confidence_level` reports
$1-\alpha$. No multiple-comparison correction anywhere.

**Copulas.** Gaussian (correlation $\rho$, Kendall
$\tau = \frac2\pi\arcsin\rho$), Clayton ($\theta > 0$,
$\tau = \theta/(\theta+2)$), independence. CDFs and sampling; no
density, no fitting to data.

**MCMC.** `MetropolisHastings`: random-walk proposals
$N(x, \sigma_{prop}^2)$ against a caller-supplied log-density,
burn-in and thinning, acceptance-rate reporting, mean/variance/quantile
of retained samples. One chain, no adaptation, no convergence
diagnostics (no $\hat R$, no ESS): a badly scaled proposal silently
produces a badly mixed chain. The caller owns that judgement.

**Limit theorems.** `verify_clt`/`verify_lln` are simulations: sample
means from a distribution with a caller RNG and summarise. They
demonstrate, they do not prove; results vary with the RNG.
`ks_statistic` is the supremum distance between empirical and model CDF.

## Worked example

Beta(2,2) prior, 6 successes, 2 failures → Beta(8,4): mean $2/3$,
variance $32/(144\cdot13) \approx 0.01709$.

```rust
use lau_probability_theory::bayesian::beta_binomial_update;
use lau_probability_theory::continuous::Normal;
use lau_probability_theory::distributions::Distribution;
use lau_probability_theory::hypothesis_testing::z_test;

let post = beta_binomial_update(2.0, 2.0, 6, 8);
assert!((post.mean() - 2.0 / 3.0).abs() < 1e-12);
assert!((post.variance() - 32.0 / (144.0 * 13.0)).abs() < 1e-12);

let n = Normal::new(0.0, 1.0);
assert!((n.cdf(0.0) - 0.5).abs() < 1e-7);
assert!((n.pdf(0.0) - 0.3989422804014327).abs() < 1e-12);

let r = z_test(105.0, 100.0, 15.0, 100, 0.05); // z = 5/1.5 = 3.33
assert!((r.statistic - 10.0 / 3.0).abs() < 1e-12);
assert!(r.reject_null && r.p_value < 0.001);
```

## API guide

Modules: `distributions` (trait, `SampleStats`), `discrete`,
`continuous` (incl. special functions), `bayesian`,
`hypothesis_testing`, `copulas`, `mcmc`, `limit_theorems`,
`application` (belief/decision helpers). Items are **not** re-exported
at the crate root; import by module path.

Failure modes: `Normal::new`/`Exponential::new` panic on non-positive
scale; other constructors (e.g. `Beta`, `Gamma`, copulas) do not
validate — invalid parameters yield NaN densities rather than errors.
`standard_normal_inv` panics outside $\[0,1]$ and returns ±∞ at the
endpoints. Sampling takes `&mut impl rand::Rng`; reproducibility is the
caller's seeding responsibility.

## Honest limitations

- Approximation errors as stated in Theory; do not use the inverse
  normal CDF for extreme-tail quantiles.
- Series expansions for incomplete gamma/beta converge slowly for large
  parameters; accuracy degrades before it fails loudly.
- MCMC is a teaching-grade single chain.
- No multivariate normal, no regression, no survival analysis.

## Not this? Look next

- Need entropy, mutual information, channel capacity? Use
  [lau-information-theory](https://github.com/SuperInstance/lau-information-theory).
- Need a trust score table rather than a posterior? Use
  [flux-trust](https://github.com/SuperInstance/flux-trust) — and note
  its update is additive, not Bayesian, whatever older docs said.
- Need matrix decompositions for a covariance? Use
  [lau-matrix-analysis](https://github.com/SuperInstance/lau-matrix-analysis).

## Goes with

Recipe: prior belief (`BetaPosterior`) → observations → posterior mean
as a gate input for [flux-trust](https://github.com/SuperInstance/flux-trust)
or [plato-deadband](https://github.com/SuperInstance/plato-deadband)
channel confidence; sample summaries via `SampleStats` feed
[flux-census](https://github.com/SuperInstance/flux-census) populations.
Handoff types: `f64` parameters, `&mut impl Rng` for sampling.

## Help improve / expand

- Validate constructor parameters with `try_new` variants returning
  errors; existing panicking constructors keep their behaviour.
- Replace the df>30 normal switch in `t_cdf` with the beta form for all
  df; done when $p$-values are continuous across df = 30/31 in a test.
- A distribution whose `cdf` is not monotone on a sweep falsifies its
  implementation — submit the parameters and points.

## References

- Casella, G. & Berger, R. L. (2002). *Statistical Inference*, 2nd ed.
  Duxbury.
- Gelman, A. et al. (2013). *Bayesian Data Analysis*, 3rd ed. CRC.
  (Conjugate updates; MCMC caveats.)
- Abramowitz, M. & Stegun, I. A. (1964). *Handbook of Mathematical
  Functions*, §7.1, §26.2. (erf and inverse-normal approximations.)
- Nelsen, R. B. (2006). *An Introduction to Copulas*, 2nd ed. Springer.

MIT. Dependencies: `nalgebra`, `rand`, `rand_distr`, `serde`.
