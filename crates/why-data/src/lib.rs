#![warn(
    rust_2018_idioms,
    missing_docs,
    missing_debug_implementations,
    unused_extern_crates,
    warnings
)]

//! Causal inference on causal diagrams and structural causal models, ported
//! from the algorithms of the Causal AI book.
//!
//! Most of the crate works on a causal diagram, an [`Admg`] (acyclic directed
//! mixed graph): directed edges for direct causes, bidirected edges for
//! unobserved confounding. Build one edge by edge and ask it questions:
//!
//! ```
//! use why_data::graph::dseparation::Admg;
//! use why_data::graph::{backdoor, identification};
//!
//! // The front-door graph: X and Y are confounded, M mediates the effect.
//! let mut g = Admg::new();
//! g.directed("X", "M");
//! g.directed("M", "Y");
//! g.bidirected("X", "Y");
//!
//! // No set of observed covariates closes the back door from X to Y...
//! assert!(backdoor::list_admissible_sets(&g, &["X"], &["Y"], &[])?.is_empty());
//! // ...but the effect is still identifiable, by the front-door formula.
//! let estimand = identification::identify(&g, &["X"], &["Y"])?;
//! assert_eq!(estimand.to_string(), "sum_{m} P(m | x) sum_{x'} P(x') P(y | x', m)");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Modules
//!
//! | Module | Book |
//! | --- | --- |
//! | [`graph`] | d-separation, back-door, do-calculus and ID (chapters 2 and 4), C-INFER (chapter 5), σ-calculus |
//! | [`scm`] | symbolic structural causal models over discrete variables, with interventions and counterfactual worlds (chapter 2) |
//! | [`fairness`], [`explain`] | causal fairness analysis and causal explanations (chapter 6) |
//! | [`crl`] | causal reinforcement learning and causal game theory (chapters 8 and 9) |
//! | [`transport`] | transportability of statistical quantities (chapter 11) |
//! | [`generalize`] | generalization of interventional and counterfactual quantities (chapter 12) |
//! | [`ncm`] | neural causal models built by hand; training is in the `why-ncm` crate (chapter 13) |
//! | [`ascm`] | image counterfactuals (chapter 14) |
//! | [`abstraction`] | causal abstractions (chapter 15) |
//! | [`discovery`] | structure learning from one or several domains (chapters 16 and 17) |
//! | [`representation`] | causal representation learning (chapter 18) |
//! | [`parametric`] | identification in linear and monotone models (chapter 19) |
//! | [`hierarchy`] | graphical models for the three layers of the causal hierarchy (chapter 20) |
//! | [`types`] | small shared types, such as [`Assignment`](types::Assignment) |
//!
//! Each module's documentation lists the book's definitions and algorithms
//! it implements, and where it departs from the text.
//!
//! # Naming
//!
//! Names follow the book's notation, so some have single-letter words:
//! [`is_d_separated`](graph::dseparation::Admg::is_d_separated), [`c_components`](graph::dseparation::Admg::c_components),
//! [`Cgma::m_id`](parametric::Cgma::m_id).
//!
//! [`Admg`]: graph::dseparation::Admg

// Documented by its own `//!` header.
pub mod abstraction;
// Documented by its own `//!` header.
pub mod ascm;
// Documented by its own `//!` header.
pub mod crl;
// Documented by its own `//!` header.
pub mod discovery;
// Documented by its own `//!` header.
pub mod explain;
// Documented by its own `//!` header.
pub mod fairness;
// Documented by its own `//!` header.
pub mod generalize;
/// Causal diagrams and the identification algorithms that run on them.
pub mod graph;
// Documented by its own `//!` header.
pub mod hierarchy;
// Documented by its own `//!` header.
pub mod ncm;
// Documented by its own `//!` header.
pub mod parametric;
// Documented by its own `//!` header.
pub mod representation;
// Documented by its own `//!` header, which is where the intra-doc links
// resolve from; an outer `///` here would shadow it and break them.
pub mod scm;
// Documented by its own `//!` header.
pub mod transport;
/// Small types shared across modules.
pub mod types;
