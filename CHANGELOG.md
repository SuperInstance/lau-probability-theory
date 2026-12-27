# Changelog

## 0.2.0

- Beta, Binomial, t and incomplete gamma values are correct. Large chi-squared statistics are rejected; they used to give p = 1.
- The Gaussian copula CDF, the Uniform MGF and end-point probability masses are correct.
- Invalid parameters and input give NaN or no samples instead of numbers, panics or endless loops.
- `chi_squared_test` needs observed and expected totals to agree. A test that used different totals was corrected.
- Breaking: `ContinuousBelief::observe` returns `bool` and keeps the belief when it cannot update.
- Removed the unused `nalgebra` dependency.
