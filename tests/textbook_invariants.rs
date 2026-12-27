use lau_probability_theory::bayesian::beta_binomial_update;
use lau_probability_theory::continuous::{standard_normal_cdf, Normal};
use lau_probability_theory::discrete::Binomial;
use lau_probability_theory::distributions::Distribution;

#[test]
fn beta_binomial_conjugacy() {
    let post = beta_binomial_update(2.0, 2.0, 6, 8);
    assert!((post.mean() - 2.0 / 3.0).abs() < 1e-12);
    assert!((post.predictive_success() - post.mean()).abs() < 1e-12);
}

#[test]
fn distribution_moments_and_cdf_monotonicity() {
    let b = Binomial::new(10, 0.3);
    assert!((b.mean() - 3.0).abs() < 1e-12);
    assert!((b.variance() - 2.1).abs() < 1e-12);
    let total: f64 = (0..=10).map(|k| b.pmf(k)).sum();
    assert!((total - 1.0).abs() < 1e-9);
    let n = Normal::standard();
    let mut prev = 0.0;
    for i in -40..=40 {
        let c = n.cdf(i as f64 / 10.0);
        assert!(c >= prev - 1e-9 && (0.0..=1.0).contains(&c));
        prev = c;
    }
    assert!((standard_normal_cdf(0.0) - 0.5).abs() < 1e-6);
}
