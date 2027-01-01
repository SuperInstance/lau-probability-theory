use crate::continuous::{standard_normal_cdf, standard_normal_inv, Normal};
use crate::distributions::Distribution;
use rand::Rng;
use serde::{Deserialize, Serialize};

/// Gaussian (normal) copula.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GaussianCopula {
    pub rho: f64,
}

impl GaussianCopula {
    pub fn new(rho: f64) -> Self {
        GaussianCopula { rho }
    }

    /// CDF of the Gaussian copula at (u, v).
    pub fn cdf(&self, u: f64, v: f64) -> f64 {
        if !(-1.0..=1.0).contains(&self.rho) || u.is_nan() || v.is_nan() {
            return f64::NAN;
        }
        if u <= 0.0 || v <= 0.0 {
            return 0.0;
        }
        if u >= 1.0 || v >= 1.0 {
            return u.min(v).min(1.0);
        }
        if self.rho == 1.0 {
            return u.min(v);
        }
        if self.rho == -1.0 {
            return (u + v - 1.0).max(0.0);
        }
        // Phi2(x, y; rho) = u v + the integral of the density over 0..rho,
        // taken in theta = asin(rho) by Simpson's rule.
        let x = standard_normal_inv(u);
        let y = standard_normal_inv(v);
        let f = |t: f64| {
            let (sin, cos) = t.sin_cos();
            (-(x * x + y * y - 2.0 * x * y * sin) / (2.0 * cos * cos)).exp()
        };
        const N: usize = 2000;
        let h = self.rho.asin() / N as f64;
        let mut sum = f(0.0) + f(h * N as f64);
        for i in 1..N {
            sum += f(i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
        }
        (u * v + sum * h / (6.0 * std::f64::consts::PI)).clamp(0.0, u.min(v))
    }

    /// Sample from the Gaussian copula.
    pub fn sample(&self, rng: &mut impl Rng) -> (f64, f64) {
        if !(-1.0..=1.0).contains(&self.rho) {
            return (f64::NAN, f64::NAN);
        }
        let z1 = Normal::standard().sample(rng);
        let z2 =
            self.rho * z1 + (1.0 - self.rho * self.rho).sqrt() * Normal::standard().sample(rng);
        (standard_normal_cdf(z1), standard_normal_cdf(z2))
    }

    /// Kendall's tau for Gaussian copula.
    pub fn kendall_tau(&self) -> f64 {
        (2.0 / std::f64::consts::PI) * self.rho.asin()
    }
}

/// Clayton copula.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClaytonCopula {
    pub theta: f64,
}

impl ClaytonCopula {
    pub fn new(theta: f64) -> Self {
        ClaytonCopula { theta }
    }

    /// CDF of the Clayton copula.
    pub fn cdf(&self, u: f64, v: f64) -> f64 {
        let t = self.theta;
        if !(t >= -1.0 && t.is_finite()) || u.is_nan() || v.is_nan() {
            return f64::NAN;
        }
        if u <= 0.0 || v <= 0.0 {
            return 0.0;
        }
        if u >= 1.0 || v >= 1.0 {
            return u.min(v).min(1.0);
        }
        if t == 0.0 {
            return u * v;
        } // Independence
        if t > 0.0 {
            // In logs, so that a large theta does not overflow.
            let (a, b) = (-t * u.ln(), -t * v.ln());
            let m = a.max(b);
            let base = m + ((a - m).exp() + (b - m).exp() - (-m).exp()).ln();
            return (-base / t).exp();
        }
        let base = u.powf(-t) + v.powf(-t) - 1.0;
        if base <= 0.0 {
            0.0
        } else {
            base.powf(-1.0 / t)
        }
    }

    /// Sample from the Clayton copula using conditional method.
    pub fn sample(&self, rng: &mut impl Rng) -> (f64, f64) {
        let t = self.theta;
        if !(t >= -1.0 && t.is_finite()) {
            return (f64::NAN, f64::NAN);
        }
        if t == 0.0 {
            return (rng.gen::<f64>(), rng.gen::<f64>());
        }
        // Both in (0, 1].
        let u: f64 = 1.0 - rng.gen::<f64>();
        let w: f64 = 1.0 - rng.gen::<f64>();
        if t == -1.0 {
            return (u, 1.0 - u);
        }
        let s = -t / (1.0 + t) * w.ln();
        let v = if t > 0.0 {
            // ln(1 + u^-t (e^s - 1)) without forming the large powers.
            let l = -t * u.ln() + s + (-(-s).exp_m1()).ln();
            let soft = l.max(0.0) + (-l.abs()).exp().ln_1p();
            (-soft / t).exp()
        } else {
            (1.0 + u.powf(-t) * s.exp_m1()).max(0.0).powf(-1.0 / t)
        };
        (u, v.clamp(0.0, 1.0))
    }

    /// Kendall's tau for Clayton copula.
    pub fn kendall_tau(&self) -> f64 {
        self.theta / (self.theta + 2.0)
    }
}

/// Independence copula (product copula).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndependenceCopula;

impl Default for IndependenceCopula {
    fn default() -> Self {
        Self::new()
    }
}

impl IndependenceCopula {
    pub fn new() -> Self {
        IndependenceCopula
    }
    pub fn cdf(&self, u: f64, v: f64) -> f64 {
        u.clamp(0.0, 1.0) * v.clamp(0.0, 1.0)
    }
    pub fn sample(&self, rng: &mut impl Rng) -> (f64, f64) {
        (rng.gen::<f64>(), rng.gen::<f64>())
    }
    pub fn kendall_tau(&self) -> f64 {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn test_independence_copula() {
        let cop = IndependenceCopula::new();
        assert_relative_eq!(cop.cdf(0.5, 0.5), 0.25);
        assert_relative_eq!(cop.cdf(0.0, 0.5), 0.0);
        assert_relative_eq!(cop.cdf(1.0, 1.0), 1.0);
    }

    #[test]
    fn test_clayton_copula_bounds() {
        let cop = ClaytonCopula::new(2.0);
        assert_relative_eq!(cop.cdf(0.0, 0.5), 0.0);
        assert_relative_eq!(cop.cdf(1.0, 1.0), 1.0, epsilon = 1e-6);
    }

    #[test]
    fn test_clayton_kendall_tau() {
        let cop = ClaytonCopula::new(2.0);
        assert_relative_eq!(cop.kendall_tau(), 0.5);
    }

    #[test]
    fn test_gaussian_kendall_tau() {
        let cop = GaussianCopula::new(0.0);
        assert_relative_eq!(cop.kendall_tau(), 0.0);
    }

    #[test]
    fn test_gaussian_copula_independence() {
        let cop = GaussianCopula::new(0.0);
        // When rho=0, C(u,v) ≈ u*v
        let val = cop.cdf(0.5, 0.5);
        assert!((val - 0.25).abs() < 0.05);
    }

    #[test]
    fn test_copula_samples_in_unit_square() {
        let mut rng = StdRng::seed_from_u64(42);
        let cop = GaussianCopula::new(0.5);
        for _ in 0..100 {
            let (u, v) = cop.sample(&mut rng);
            assert!((0.0..=1.0).contains(&u));
            assert!((0.0..=1.0).contains(&v));
        }
    }

    #[test]
    fn test_clayton_copula_samples_in_unit_square() {
        let mut rng = StdRng::seed_from_u64(42);
        let cop = ClaytonCopula::new(1.5);
        for _ in 0..100 {
            let (u, v) = cop.sample(&mut rng);
            assert!((0.0..=1.0).contains(&u));
            assert!((0.0..=1.0).contains(&v));
        }
    }
}
