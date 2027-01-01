//! Regression tests for faults in 0.1.0. Reference values come from numerical
//! integration, plain summation or closed forms, not from the code under test.
use lau_probability_theory::continuous::*;
use lau_probability_theory::copulas::GaussianCopula;
use lau_probability_theory::discrete::*;
use lau_probability_theory::distributions::Distribution;
use lau_probability_theory::hypothesis_testing::*;
use lau_probability_theory::mcmc::MetropolisHastings;

fn simpson(f: impl Fn(f64) -> f64, a: f64, b: f64) -> f64 {
    let n = 20_000;
    let h = (b - a) / n as f64;
    let inner: f64 = (1..n)
        .map(|i| f(a + i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 })
        .sum();
    (f(a) + inner + f(b)) * h / 3.0
}

fn random(seed: &mut u64) -> f64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (*seed >> 11) as f64 / (1u64 << 53) as f64
}

#[test]
fn beta_cdf_matches_integration() {
    let mut s = 1;
    for _ in 0..40 {
        // Shapes of at least 2 keep the density smooth enough for Simpson.
        let (a, b) = (2.0 + 30.0 * random(&mut s), 2.0 + 30.0 * random(&mut s));
        let x = random(&mut s);
        let d = Beta::new(a, b);
        let exact = simpson(|t| d.pdf(t), 0.0, x);
        assert!(
            (d.cdf(x) - exact).abs() < 1e-6,
            "{a} {b} {x} {} {exact}",
            d.cdf(x)
        );
    }
}

#[test]
fn gamma_cdf_and_t_cdf_match_integration() {
    let mut s = 2;
    for _ in 0..30 {
        let (k, x) = (3.0 + 300.0 * random(&mut s), 400.0 * random(&mut s));
        let d = Gamma::new(k, 1.0);
        let exact = simpson(|t| d.pdf(t), 0.0, x);
        assert!((d.cdf(x) - exact).abs() < 1e-6, "{k} {x}");

        let (df, t) = (1.0 + 40.0 * random(&mut s), 6.0 * random(&mut s) - 3.0);
        let c = (log_gamma((df + 1.0) / 2.0) - log_gamma(df / 2.0)).exp()
            / (df * std::f64::consts::PI).sqrt();
        let exact = 0.5
            + simpson(
                |u| c * (1.0 + u * u / df).powf(-(df + 1.0) / 2.0),
                0.0,
                t.abs(),
            )
            .copysign(t);
        assert!((t_cdf(t, df) - exact).abs() < 1e-6, "{df} {t}");
    }
}

#[test]
fn discrete_cdfs_match_summed_masses() {
    let mut s = 3;
    for _ in 0..200 {
        let n = (60.0 * random(&mut s)) as u64;
        let p = [0.0, 1.0, random(&mut s)][(3.0 * random(&mut s)) as usize];
        let k = (n as f64 * random(&mut s)) as u64;
        let b = Binomial::new(n, p);
        let sum: f64 = (0..=k).map(|i| b.pmf(i)).sum();
        assert!((b.cdf(k as f64) - sum).abs() < 1e-9, "{n} {p} {k}");
    }
}

#[test]
fn a_gross_misfit_is_rejected() {
    let r = chi_squared_test(&[1000.0, 0.0], &[500.0, 500.0], 0.05);
    assert!(r.p_value < 1e-100 && r.reject_null);
}

#[test]
fn gaussian_copula_at_the_medians() {
    for rho in [-0.9, -0.5, 0.0, 0.5, 0.9] {
        let exact = 0.25 + f64::asin(rho) / (2.0 * std::f64::consts::PI);
        let got = GaussianCopula::new(rho).cdf(0.5, 0.5);
        assert!((got - exact).abs() < 1e-6, "{rho} {got}");
    }
}

#[test]
fn uniform_mgf_and_zero_thinning() {
    let got = Uniform::new(0.0, 2.0).mgf(1.0);
    assert!((got - (2.0f64.exp() - 1.0) / 2.0).abs() < 1e-12);
    let mut mh = MetropolisHastings::new(1.0, 0, 0);
    mh.thin = 0;
    let r = mh.sample(|x| -x * x, 0.0, 10, &mut rand::thread_rng());
    assert!(r.samples.is_empty());
}
