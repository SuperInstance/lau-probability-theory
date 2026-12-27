pub mod application;
pub mod bayesian;
pub mod continuous;
pub mod copulas;
pub mod discrete;
pub mod distributions;
pub mod hypothesis_testing;
pub mod limit_theorems;
pub mod mcmc;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
