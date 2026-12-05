//! Causal AI book, chapter 4 section 4.4 — C-INFER and causal factor trees.
//!
//! Runs [`why_data::graph::cinfer`] on the section's three canonical graphs
//! and on a surrogate experiment, printing the q-tree, each d-tree and the
//! estimand. The asserted estimands are the ones the section derives.
//!
//! Run with:
//!
//! ```sh
//! cargo run -p why-data --example chapter4_cinfer
//! ```

use why_data::graph::cinfer::{CInferError, Input, Query, c_infer};
use why_data::graph::dseparation::Admg;

fn main() {
    front_door();
    back_door();
    not_identifiable();
    surrogate_experiment();
}

/// Prints every tree of an identification attempt and returns the estimand.
fn run(graph: &Admg, query: &Query, inputs: &[Input]) -> Option<String> {
    match c_infer(graph, query, inputs) {
        Ok(derivation) => {
            println!("  q-tree:\n{}", indent(&derivation.query_tree.to_string()));
            for (input, tree) in inputs.iter().zip(&derivation.input_trees) {
                println!("  d-tree for {input}:\n{}", indent(&tree.to_string()));
            }
            println!("  {query} = {}", derivation.estimand);
            Some(derivation.estimand.to_string())
        }
        Err(CInferError::NotIdentifiable {
            query_tree,
            input_trees,
            unmapped,
        }) => {
            println!("  q-tree:\n{}", indent(&query_tree.to_string()));
            for (input, tree) in inputs.iter().zip(&input_trees) {
                println!("  d-tree for {input}:\n{}", indent(&tree.to_string()));
            }
            let names: Vec<String> = unmapped.iter().map(ToString::to_string).collect();
            println!("  FAIL: no input yields {}", names.join(", "));
            None
        }
        Err(error) => panic!("{error}"),
    }
}

fn indent(text: &str) -> String {
    text.lines()
        .map(|line| format!("    {line}"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn front_door() {
    println!("\n=== Front door: X -> Z -> Y, X <-> Y ===");
    let mut graph = Admg::new();
    graph.directed("X", "Z");
    graph.directed("Z", "Y");
    graph.bidirected("X", "Y");
    let estimand = run(&graph, &Query::new(&["X"], &["Y"]), &[Input::observational()]);
    assert_eq!(
        estimand.as_deref(),
        Some("sum_{z} P(z | x) sum_{x'} P(x') P(y | x', z)")
    );
}

fn back_door() {
    println!("\n=== Back door: Z -> X, Z -> Y, X -> Y ===");
    let mut graph = Admg::new();
    graph.directed("Z", "X");
    graph.directed("Z", "Y");
    graph.directed("X", "Y");
    let estimand = run(&graph, &Query::new(&["X"], &["Y"]), &[Input::observational()]);
    assert_eq!(estimand.as_deref(), Some("sum_{z} P(y | z, x) P(z)"));
}

fn not_identifiable() {
    println!("\n=== Not identifiable: X <-> Z, Z -> Y, X -> Y, X <-> Y ===");
    let mut graph = Admg::new();
    graph.directed("Z", "Y");
    graph.directed("X", "Y");
    graph.bidirected("X", "Z");
    graph.bidirected("X", "Y");
    let estimand = run(&graph, &Query::new(&["X"], &["Y"]), &[Input::observational()]);
    assert!(estimand.is_none());
    println!("  Q[Y] sits in the district {{X, Y, Z}} of an ancestral set: a hedge.");
}

fn surrogate_experiment() {
    println!("\n=== Surrogate experiment: Z -> X -> Y, X <-> Z <-> Y ===");
    let mut graph = Admg::new();
    graph.directed("Z", "X");
    graph.directed("X", "Y");
    graph.bidirected("X", "Z");
    graph.bidirected("Z", "Y");
    let query = Query::new(&["X"], &["Y"]);
    assert!(run(&graph, &query, &[Input::observational()]).is_none());
    println!("\n  ...and again with an experiment on Z added:");
    let estimand = run(
        &graph,
        &query,
        &[Input::observational(), Input::experimental(&["Z"])],
    );
    assert_eq!(estimand.as_deref(), Some("P(y | x, do(z))"));
}
