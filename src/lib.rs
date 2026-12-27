pub mod distributions;
pub mod discrete;
pub mod continuous;
pub mod limit_theorems;
pub mod bayesian;
pub mod hypothesis_testing;
pub mod copulas;
pub mod mcmc;
pub mod application;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
