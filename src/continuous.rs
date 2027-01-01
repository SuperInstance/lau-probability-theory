use crate::distributions::Distribution;
use rand::Rng;
use serde::{Deserialize, Serialize};

/// Continuous Uniform distribution on \[a, b\].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Uniform {
    pub a: f64,
    pub b: f64,
}

impl Uniform {
    pub fn new(a: f64, b: f64) -> Self {
        Uniform { a, b }
    }
}

impl Distribution for Uniform {
    fn pdf(&self, x: f64) -> f64 {
        if !(self.a < self.b && (self.b - self.a).is_finite()) {
            return f64::NAN;
        }

        if x < self.a || x > self.b {
            0.0
        } else {
            1.0 / (self.b - self.a)
        }
    }
    fn cdf(&self, x: f64) -> f64 {
        if !(self.a < self.b && (self.b - self.a).is_finite()) {
            return f64::NAN;
        }

        if x <= self.a {
            0.0
        } else if x >= self.b {
            1.0
        } else {
            (x - self.a) / (self.b - self.a)
        }
    }
    fn mean(&self) -> f64 {
        if !(self.a < self.b && (self.b - self.a).is_finite()) {
            return f64::NAN;
        }
        (self.a + self.b) / 2.0
    }
    fn variance(&self) -> f64 {
        if !(self.a < self.b && (self.b - self.a).is_finite()) {
            return f64::NAN;
        }
        (self.b - self.a).powi(2) / 12.0
    }
    fn sample(&self, rng: &mut impl Rng) -> f64 {
        if !(self.a < self.b && (self.b - self.a).is_finite()) {
            return f64::NAN;
        }

        self.a + rng.gen::<f64>() * (self.b - self.a)
    }
    fn mgf(&self, t: f64) -> f64 {
        if !(self.a < self.b && (self.b - self.a).is_finite()) {
            return f64::NAN;
        }

        if t == 0.0 {
            return 1.0;
        }
        // e^{ta} (e^{t(b-a)} - 1) / (t (b-a))
        let w = t * (self.b - self.a);
        (t * self.a).exp() * w.exp_m1() / w
    }
}

/// Normal (Gaussian) distribution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Normal {
    pub mu: f64,
    pub sigma: f64,
}

impl Normal {
    pub fn new(mu: f64, sigma: f64) -> Self {
        Normal { mu, sigma }
    }

    pub fn standard() -> Self {
        Normal {
            mu: 0.0,
            sigma: 1.0,
        }
    }
}

impl Distribution for Normal {
    fn pdf(&self, x: f64) -> f64 {
        if !(self.mu.is_finite() && self.sigma > 0.0 && self.sigma.is_finite()) {
            return f64::NAN;
        }

        let z = (x - self.mu) / self.sigma;
        (-0.5 * z * z).exp() / (self.sigma * (2.0 * std::f64::consts::PI).sqrt())
    }
    fn cdf(&self, x: f64) -> f64 {
        if !(self.mu.is_finite() && self.sigma > 0.0 && self.sigma.is_finite()) {
            return f64::NAN;
        }

        standard_normal_cdf((x - self.mu) / self.sigma)
    }
    fn mean(&self) -> f64 {
        if !(self.mu.is_finite() && self.sigma > 0.0 && self.sigma.is_finite()) {
            return f64::NAN;
        }
        self.mu
    }
    fn variance(&self) -> f64 {
        if !(self.mu.is_finite() && self.sigma > 0.0 && self.sigma.is_finite()) {
            return f64::NAN;
        }
        self.sigma * self.sigma
    }
    fn sample(&self, rng: &mut impl Rng) -> f64 {
        if !(self.mu.is_finite() && self.sigma > 0.0 && self.sigma.is_finite()) {
            return f64::NAN;
        }

        let u1: f64 = 1.0 - rng.gen::<f64>();
        let u2: f64 = rng.gen();
        let z0 = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        self.mu + self.sigma * z0
    }
    fn mgf(&self, t: f64) -> f64 {
        if !(self.mu.is_finite() && self.sigma > 0.0 && self.sigma.is_finite()) {
            return f64::NAN;
        }

        (self.mu * t + 0.5 * self.sigma * self.sigma * t * t).exp()
    }
}

/// Exponential distribution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Exponential {
    pub lambda: f64,
}

impl Exponential {
    pub fn new(lambda: f64) -> Self {
        Exponential { lambda }
    }
}

impl Distribution for Exponential {
    fn pdf(&self, x: f64) -> f64 {
        if !(self.lambda > 0.0 && self.lambda.is_finite()) {
            return f64::NAN;
        }

        if x < 0.0 {
            0.0
        } else {
            self.lambda * (-self.lambda * x).exp()
        }
    }
    fn cdf(&self, x: f64) -> f64 {
        if !(self.lambda > 0.0 && self.lambda.is_finite()) {
            return f64::NAN;
        }

        if x < 0.0 {
            0.0
        } else {
            1.0 - (-self.lambda * x).exp()
        }
    }
    fn mean(&self) -> f64 {
        if !(self.lambda > 0.0 && self.lambda.is_finite()) {
            return f64::NAN;
        }
        1.0 / self.lambda
    }
    fn variance(&self) -> f64 {
        if !(self.lambda > 0.0 && self.lambda.is_finite()) {
            return f64::NAN;
        }
        1.0 / (self.lambda * self.lambda)
    }
    fn sample(&self, rng: &mut impl Rng) -> f64 {
        if !(self.lambda > 0.0 && self.lambda.is_finite()) {
            return f64::NAN;
        }

        -(1.0 - rng.gen::<f64>()).ln() / self.lambda
    }
    fn mgf(&self, t: f64) -> f64 {
        if !(self.lambda > 0.0 && self.lambda.is_finite()) {
            return f64::NAN;
        }

        if t >= self.lambda {
            return f64::INFINITY;
        }
        self.lambda / (self.lambda - t)
    }
}

/// Gamma distribution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gamma {
    pub shape: f64,
    pub rate: f64,
}

impl Gamma {
    pub fn new(shape: f64, rate: f64) -> Self {
        Gamma { shape, rate }
    }
}

impl Distribution for Gamma {
    fn pdf(&self, x: f64) -> f64 {
        if !(self.shape > 0.0 && self.rate > 0.0 && self.shape.is_finite() && self.rate.is_finite())
        {
            return f64::NAN;
        }

        let (k, rate) = (self.shape, self.rate);
        if x < 0.0 || x == f64::INFINITY {
            return 0.0;
        }
        if x == 0.0 {
            return if k < 1.0 {
                f64::INFINITY
            } else if k == 1.0 {
                rate
            } else {
                0.0
            };
        }
        (k * rate.ln() + (k - 1.0) * x.ln() - rate * x - log_gamma(k)).exp()
    }
    fn cdf(&self, x: f64) -> f64 {
        if !(self.shape > 0.0 && self.rate > 0.0 && self.shape.is_finite() && self.rate.is_finite())
        {
            return f64::NAN;
        }

        if x <= 0.0 {
            return 0.0;
        }
        // Regularized lower incomplete gamma function
        regularized_gamma_p(self.shape, self.rate * x)
    }
    fn mean(&self) -> f64 {
        if !(self.shape > 0.0 && self.rate > 0.0 && self.shape.is_finite() && self.rate.is_finite())
        {
            return f64::NAN;
        }
        self.shape / self.rate
    }
    fn variance(&self) -> f64 {
        if !(self.shape > 0.0 && self.rate > 0.0 && self.shape.is_finite() && self.rate.is_finite())
        {
            return f64::NAN;
        }
        self.shape / (self.rate * self.rate)
    }
    fn sample(&self, rng: &mut impl Rng) -> f64 {
        if !(self.shape > 0.0 && self.rate > 0.0 && self.shape.is_finite() && self.rate.is_finite())
        {
            return f64::NAN;
        }

        // Marsaglia and Tsang's method for shape >= 1
        if self.shape >= 1.0 {
            let d = self.shape - 1.0 / 3.0;
            let c = 1.0 / (9.0 * d).sqrt();
            loop {
                let mut x: f64;
                let mut v: f64;
                loop {
                    x = Normal::standard().sample(rng);
                    v = 1.0 + c * x;
                    if v > 0.0 {
                        break;
                    }
                }
                v = v * v * v;
                let u: f64 = rng.gen();
                if u < 1.0 - 0.0331 * x * x * x * x {
                    return d * v / self.rate;
                }
                if u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
                    return d * v / self.rate;
                }
            }
        } else {
            // For shape < 1, use the relation: Gamma(k) = Gamma(k+1) * U^(1/k)
            let g = Gamma::new(self.shape + 1.0, self.rate);
            let val = g.sample(rng);
            val * rng.gen::<f64>().powf(1.0 / self.shape)
        }
    }
    fn mgf(&self, t: f64) -> f64 {
        if !(self.shape > 0.0 && self.rate > 0.0 && self.shape.is_finite() && self.rate.is_finite())
        {
            return f64::NAN;
        }

        if t >= self.rate {
            return f64::INFINITY;
        }
        (self.rate / (self.rate - t)).powf(self.shape)
    }
}

/// Beta distribution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Beta {
    pub alpha: f64,
    pub beta: f64,
}

impl Beta {
    pub fn new(alpha: f64, beta: f64) -> Self {
        Beta { alpha, beta }
    }
}

impl Distribution for Beta {
    fn pdf(&self, x: f64) -> f64 {
        if !(self.alpha > 0.0 && self.beta > 0.0 && self.alpha.is_finite() && self.beta.is_finite())
        {
            return f64::NAN;
        }

        let (a, b) = (self.alpha, self.beta);
        if !(0.0..=1.0).contains(&x) {
            return if x.is_nan() { f64::NAN } else { 0.0 };
        }
        // 0 * ln 0 is taken as 0 so that the end points are right.
        let term = |e: f64, v: f64| if e == 0.0 { 0.0 } else { e * v.ln() };
        (term(a - 1.0, x) + term(b - 1.0, 1.0 - x) + log_gamma(a + b) - log_gamma(a) - log_gamma(b))
            .exp()
    }
    fn cdf(&self, x: f64) -> f64 {
        if !(self.alpha > 0.0 && self.beta > 0.0 && self.alpha.is_finite() && self.beta.is_finite())
        {
            return f64::NAN;
        }

        if x <= 0.0 {
            return 0.0;
        }
        if x >= 1.0 {
            return 1.0;
        }
        regularized_beta(x, self.alpha, self.beta)
    }
    fn mean(&self) -> f64 {
        if !(self.alpha > 0.0 && self.beta > 0.0 && self.alpha.is_finite() && self.beta.is_finite())
        {
            return f64::NAN;
        }
        self.alpha / (self.alpha + self.beta)
    }
    fn variance(&self) -> f64 {
        if !(self.alpha > 0.0 && self.beta > 0.0 && self.alpha.is_finite() && self.beta.is_finite())
        {
            return f64::NAN;
        }

        let ab = self.alpha + self.beta;
        self.alpha * self.beta / (ab * ab * (ab + 1.0))
    }
    fn sample(&self, rng: &mut impl Rng) -> f64 {
        if !(self.alpha > 0.0 && self.beta > 0.0 && self.alpha.is_finite() && self.beta.is_finite())
        {
            return f64::NAN;
        }

        let x = Gamma::new(self.alpha, 1.0).sample(rng);
        let y = Gamma::new(self.beta, 1.0).sample(rng);
        x / (x + y)
    }
    fn mgf(&self, _t: f64) -> f64 {
        // No simple closed form
        f64::NAN
    }
}

/// Log-gamma function (Stirling-based for large values, Lanczos for small).
#[allow(clippy::excessive_precision, clippy::needless_range_loop)] // published Lanczos table
pub fn log_gamma(x: f64) -> f64 {
    if x <= 0.0 {
        return f64::NAN;
    }
    if x < 0.5 {
        return std::f64::consts::PI.ln()
            - (std::f64::consts::PI * x).sin().ln()
            - log_gamma(1.0 - x);
    }
    let z = x - 1.0;
    let g = 7.0;
    let coef = [
        0.999_999_999_999_809_9,
        676.5203681218851,
        -1259.1392167224028,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507343278686905,
        -0.13857109526572012,
        9.984_369_578_019_572e-6,
        1.5056327351493116e-7,
    ];
    let mut s = coef[0];
    for (i, c) in coef.iter().enumerate().skip(1) {
        s += c / (z + i as f64);
    }
    let t = z + g + 0.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + s.ln()
}

/// Gamma function.
pub fn gamma_fn(x: f64) -> f64 {
    log_gamma(x).exp()
}

/// Beta function B(a, b) = Gamma(a)*Gamma(b)/Gamma(a+b).
pub fn beta_fn(a: f64, b: f64) -> f64 {
    (log_gamma(a) + log_gamma(b) - log_gamma(a + b)).exp()
}

/// Regularized incomplete gamma function P(a, x) via series expansion.
pub fn regularized_gamma_p(a: f64, x: f64) -> f64 {
    if !(a > 0.0 && a.is_finite()) || x.is_nan() {
        return f64::NAN;
    }
    incomplete_gamma(a, x).0
}

/// Regularized incomplete beta function via series.
pub fn regularized_beta(x: f64, a: f64, b: f64) -> f64 {
    if !(a > 0.0 && b > 0.0 && a.is_finite() && b.is_finite()) || x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let front =
        (a * x.ln() + b * (-x).ln_1p() + log_gamma(a + b) - log_gamma(a) - log_gamma(b)).exp();
    // The continued fraction converges quickly on one side of the mean.
    if x < (a + 1.0) / (a + b + 2.0) {
        front * beta_fraction(x, a, b) / a
    } else {
        1.0 - front * beta_fraction(1.0 - x, b, a) / b
    }
}

/// Standard normal CDF.
pub fn standard_normal_cdf(x: f64) -> f64 {
    // erfc(|x|/sqrt 2) = Q(1/2, x^2/2), which keeps small tails accurate.
    if x.is_nan() {
        return f64::NAN;
    }
    let tail = 0.5 * incomplete_gamma(0.5, 0.5 * x * x).1;
    if x < 0.0 {
        tail
    } else {
        1.0 - tail
    }
}

/// Inverse standard normal (quantile) via rational approximation.
pub fn standard_normal_inv(p: f64) -> f64 {
    if !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    if p == 0.5 {
        return 0.0;
    }

    let (tail, flip) = if p < 0.5 { (p, true) } else { (1.0 - p, false) };

    let t = (-2.0 * tail.ln()).sqrt();
    let c0 = 2.515517;
    let c1 = 0.802853;
    let c2 = 0.010328;
    let d1 = 1.432788;
    let d2 = 0.189269;
    let d3 = 0.001308;

    let mut x = t - (c0 + c1 * t + c2 * t * t) / (1.0 + d1 * t + d2 * t * t + d3 * t * t * t);
    // Refine the rational start with Halley steps on the lower tail.
    x = -x.abs();
    for _ in 0..3 {
        let err = standard_normal_cdf(x) - tail;
        let u = err * (2.0 * std::f64::consts::PI).sqrt() * (0.5 * x * x).exp();
        if !u.is_finite() {
            break;
        }
        x -= u / (1.0 + 0.5 * x * u);
    }
    if !flip {
        x = -x;
    }
    x
}

const EPS: f64 = 1e-15;
const TINY: f64 = 1e-300;
const MAX_TERMS: usize = 100_000;

/// (P(a, x), Q(a, x)): the regularised lower and upper incomplete gamma
/// functions, each computed without subtracting from one where it is small.
pub(crate) fn incomplete_gamma(a: f64, x: f64) -> (f64, f64) {
    if x <= 0.0 {
        return (0.0, 1.0);
    }
    if x == f64::INFINITY {
        return (1.0, 0.0);
    }
    let front = (a * x.ln() - x - log_gamma(a)).exp();
    if x < a + 1.0 {
        let (mut term, mut sum, mut d) = (1.0 / a, 1.0 / a, a);
        for _ in 0..MAX_TERMS {
            d += 1.0;
            term *= x / d;
            sum += term;
            if term < sum * EPS {
                let p = front * sum;
                return (p, 1.0 - p);
            }
        }
    } else {
        // Lentz's method for the continued fraction of Q.
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / TINY;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..MAX_TERMS {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = 1.0 / nonzero(an * d + b);
            c = nonzero(b + an / c);
            h *= d * c;
            if (d * c - 1.0).abs() < EPS {
                let q = front * h;
                return (1.0 - q, q);
            }
        }
    }
    (f64::NAN, f64::NAN)
}

fn nonzero(v: f64) -> f64 {
    if v.abs() < TINY {
        TINY
    } else {
        v
    }
}

fn beta_fraction(x: f64, a: f64, b: f64) -> f64 {
    let mut c = 1.0;
    let mut d = 1.0 / nonzero(1.0 - (a + b) * x / (a + 1.0));
    let mut h = d;
    for m in 1..MAX_TERMS {
        let m = m as f64;
        let even = m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m));
        let odd = -(a + m) * (a + b + m) * x / ((a + 2.0 * m) * (a + 2.0 * m + 1.0));
        let mut delta = 1.0;
        for an in [even, odd] {
            d = 1.0 / nonzero(1.0 + an * d);
            c = nonzero(1.0 + an / c);
            delta = d * c;
            h *= delta;
        }
        if (delta - 1.0).abs() < 4.0 * EPS {
            return h;
        }
    }
    f64::NAN
}
