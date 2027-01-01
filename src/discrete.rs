use crate::continuous::{incomplete_gamma, log_gamma, regularized_beta};
use crate::distributions::Distribution;
use rand::Rng;
use serde::{Deserialize, Serialize};

/// Bernoulli distribution: P(X=1) = p, P(X=0) = 1-p.
/// Most terms a sum or a sampling loop may take before giving up with NaN.
const MAX_STEPS: u64 = 10_000_000;

/// `x` as a count, if it is a non-negative integer.
fn integer_point(x: f64) -> Option<u64> {
    (x >= 0.0 && x.fract() == 0.0 && x < u64::MAX as f64).then_some(x as u64)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Bernoulli {
    pub p: f64,
}

impl Bernoulli {
    fn valid(&self) -> bool {
        (0.0..=1.0).contains(&self.p)
    }

    pub fn new(p: f64) -> Self {
        Bernoulli { p }
    }
}

impl Distribution for Bernoulli {
    fn pdf(&self, x: f64) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }

        if x == 1.0 {
            self.p
        } else if x == 0.0 {
            1.0 - self.p
        } else {
            0.0
        }
    }
    fn cdf(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if x < 0.0 {
            0.0
        } else if x < 1.0 {
            1.0 - self.p
        } else {
            1.0
        }
    }
    fn mean(&self) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        self.p
    }
    fn variance(&self) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        self.p * (1.0 - self.p)
    }
    fn sample(&self, rng: &mut impl Rng) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }

        if rng.gen::<f64>() < self.p {
            1.0
        } else {
            0.0
        }
    }
    fn mgf(&self, t: f64) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }

        1.0 - self.p + self.p * t.exp()
    }
}

/// Binomial distribution: number of successes in n trials.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Binomial {
    pub n: u64,
    pub p: f64,
}

impl Binomial {
    fn valid(&self) -> bool {
        (0.0..=1.0).contains(&self.p)
    }

    pub fn new(n: u64, p: f64) -> Self {
        Binomial { n, p }
    }

    fn log_factorial(k: u64) -> f64 {
        log_gamma(k as f64 + 1.0)
    }

    pub fn pmf(&self, k: u64) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        if k > self.n {
            return 0.0;
        }
        if self.p == 0.0 || self.p == 1.0 {
            let only = if self.p == 0.0 { 0 } else { self.n };
            return if k == only { 1.0 } else { 0.0 };
        }
        let log_comb =
            Self::log_factorial(self.n) - Self::log_factorial(k) - Self::log_factorial(self.n - k);
        (log_comb + (k as f64) * self.p.ln() + ((self.n - k) as f64) * (-self.p).ln_1p()).exp()
    }
}

impl Distribution for Binomial {
    fn pdf(&self, x: f64) -> f64 {
        match integer_point(x) {
            Some(k) => self.pmf(k),
            None if x.is_nan() => f64::NAN,
            None => 0.0,
        }
    }
    fn cdf(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if x < 0.0 {
            return 0.0;
        }
        if x >= self.n as f64 {
            return 1.0;
        }
        let k = x.floor();
        regularized_beta(1.0 - self.p, self.n as f64 - k, k + 1.0)
    }
    fn mean(&self) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        self.n as f64 * self.p
    }
    fn variance(&self) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        self.n as f64 * self.p * (1.0 - self.p)
    }
    fn sample(&self, rng: &mut impl Rng) -> f64 {
        match ::rand_distr::Binomial::new(self.n, self.p) {
            Ok(d) => ::rand_distr::Distribution::sample(&d, rng) as f64,
            Err(_) => f64::NAN,
        }
    }
    fn mgf(&self, t: f64) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        (1.0 - self.p + self.p * t.exp()).powf(self.n as f64)
    }
}

/// Poisson distribution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Poisson {
    pub lambda: f64,
}

impl Poisson {
    fn valid(&self) -> bool {
        self.lambda > 0.0 && self.lambda.is_finite()
    }

    pub fn new(lambda: f64) -> Self {
        Poisson { lambda }
    }

    pub fn pmf(&self, k: u64) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        let log_pmf = k as f64 * self.lambda.ln() - self.lambda - Self::log_factorial(k);
        log_pmf.exp()
    }

    fn log_factorial(k: u64) -> f64 {
        log_gamma(k as f64 + 1.0)
    }
}

impl Distribution for Poisson {
    fn pdf(&self, x: f64) -> f64 {
        match integer_point(x) {
            Some(k) => self.pmf(k),
            None if x.is_nan() => f64::NAN,
            None => 0.0,
        }
    }
    fn cdf(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if x < 0.0 {
            return 0.0;
        }
        incomplete_gamma(x.floor() + 1.0, self.lambda).1
    }
    fn mean(&self) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        self.lambda
    }
    fn variance(&self) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        self.lambda
    }
    fn sample(&self, rng: &mut impl Rng) -> f64 {
        match ::rand_distr::Poisson::new(self.lambda) {
            Ok(d) if self.valid() => ::rand_distr::Distribution::sample(&d, rng),
            _ => f64::NAN,
        }
    }
    fn mgf(&self, t: f64) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }

        (self.lambda * (t.exp() - 1.0)).exp()
    }
}

/// Geometric distribution: number of trials until first success.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Geometric {
    pub p: f64,
}

impl Geometric {
    fn valid(&self) -> bool {
        self.p > 0.0 && self.p <= 1.0
    }

    pub fn new(p: f64) -> Self {
        Geometric { p }
    }

    pub fn pmf(&self, k: u64) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        if k == 0 {
            return 0.0;
        }
        self.p * (1.0 - self.p).powf((k - 1) as f64)
    }
}

impl Distribution for Geometric {
    fn pdf(&self, x: f64) -> f64 {
        match integer_point(x) {
            Some(k) => self.pmf(k),
            None if x.is_nan() => f64::NAN,
            None => 0.0,
        }
    }
    fn cdf(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if x < 1.0 {
            return 0.0;
        }
        1.0 - (1.0 - self.p).powf(x.floor())
    }
    fn mean(&self) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        1.0 / self.p
    }
    fn variance(&self) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        (1.0 - self.p) / (self.p * self.p)
    }
    fn sample(&self, rng: &mut impl Rng) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        if self.p == 1.0 {
            return 1.0;
        }
        // Inverse of the CDF; u is in (0, 1].
        let u: f64 = 1.0 - rng.gen::<f64>();
        (u.ln() / (-self.p).ln_1p()).floor() + 1.0
    }
    fn mgf(&self, t: f64) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        let et = t.exp();
        let rest = (1.0 - self.p) * et;
        if rest >= 1.0 {
            return f64::INFINITY;
        }
        self.p * et / (1.0 - rest)
    }
}

/// Hypergeometric distribution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Hypergeometric {
    pub population: u64,
    pub successes: u64,
    pub draws: u64,
}

impl Hypergeometric {
    fn valid(&self) -> bool {
        self.successes <= self.population && self.draws <= self.population
    }

    pub fn new(population: u64, successes: u64, draws: u64) -> Self {
        Hypergeometric {
            population,
            successes,
            draws,
        }
    }

    fn log_comb(n: u64, k: u64) -> f64 {
        if k > n {
            return f64::NEG_INFINITY;
        }
        log_gamma(n as f64 + 1.0) - log_gamma(k as f64 + 1.0) - log_gamma((n - k) as f64 + 1.0)
    }

    pub fn pmf(&self, k: u64) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        if k > self.draws || k > self.successes {
            return 0.0;
        }
        let num = Self::log_comb(self.successes, k)
            + Self::log_comb(self.population - self.successes, self.draws - k);
        let den = Self::log_comb(self.population, self.draws);
        (num - den).exp()
    }
}

impl Distribution for Hypergeometric {
    fn pdf(&self, x: f64) -> f64 {
        match integer_point(x) {
            Some(k) => self.pmf(k),
            None if x.is_nan() => f64::NAN,
            None => 0.0,
        }
    }
    fn cdf(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if x < 0.0 {
            return 0.0;
        }
        let top = self.draws.min(self.successes);
        if x >= top as f64 {
            return 1.0;
        }
        let k = x.floor() as u64;
        if k > MAX_STEPS {
            return f64::NAN;
        }
        (0..=k).map(|i| self.pmf(i)).sum::<f64>().min(1.0)
    }
    fn mean(&self) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        if self.population == 0 {
            return 0.0;
        }

        self.draws as f64 * self.successes as f64 / self.population as f64
    }
    fn variance(&self) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        if self.population <= 1 {
            return 0.0;
        }

        let n = self.draws as f64;
        let k = self.successes as f64;
        let m = self.population as f64;
        n * (k / m) * ((m - k) / m) * ((m - n) / (m - 1.0))
    }
    fn sample(&self, rng: &mut impl Rng) -> f64 {
        if !self.valid() || self.draws > MAX_STEPS {
            return f64::NAN;
        }
        let mut successes_drawn = 0u64;
        let mut remaining_successes = self.successes;
        let mut remaining_population = self.population;
        for _ in 0..self.draws {
            if rng.gen::<f64>() < remaining_successes as f64 / remaining_population as f64 {
                successes_drawn += 1;
                remaining_successes -= 1;
            }
            remaining_population -= 1;
        }
        successes_drawn as f64
    }
    fn mgf(&self, _t: f64) -> f64 {
        // No simple closed form for hypergeometric MGF
        f64::NAN
    }
}
