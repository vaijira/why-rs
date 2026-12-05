#![warn(
    rust_2018_idioms,
    missing_docs,
    missing_debug_implementations,
    unused_extern_crates,
    warnings
)]

//! Parsers for causal diagram formats.
//!
//! | Module | Format | Output |
//! | --- | --- | --- |
//! | [`dagitty`] | the [dagitty](https://www.dagitty.net/) graph syntax | a [`Dagitty`](dagitty::Dagitty) of plain nodes and edges, for the caller to turn into whatever graph it needs |
//! | [`fusion`] | the section format of the Causal AI book (`<NODES>`, `<EDGES>`, `<TASK>`, `<QUERY>`, `<INTERVENTIONS>`) | a [`Document`](fusion::Document) whose graph is a `why_data` [`Admg`](why_data::graph::dseparation::Admg), ready for its algorithms |
//!
//! Each reports malformed input as its own module's `ParseError`.
//!
//! ```
//! use why_data::graph::backdoor;
//! use why_parser::fusion;
//!
//! let doc = fusion::parse("
//! <NODES>
//! X
//! Y
//! Z
//!
//! <EDGES>
//! Z -> X
//! Z -> Y
//! X -> Y
//!
//! <TASK>
//! treatment: X
//! outcome: Y
//! adjusted: Z
//! ")?;
//! let (x, y, z) = doc.query().expect("the file has a <TASK>");
//! assert!(backdoor::satisfies(&doc.graph, &x, &y, &z)?);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

// Documented by its own `//!` header, which is where the intra-doc links
// resolve from; an outer `///` here would shadow it and break them.
pub mod dagitty;
// Documented by its own `//!` header, which is where the intra-doc links
// resolve from; an outer `///` here would shadow it and break them.
pub mod fusion;
