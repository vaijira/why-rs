//! Causal AI book, chapter 4 part 1 — the back-door criterion.
//!
//! A migration of `ch4 (part 1).ipynb`, plus the nine-variable diagram from
//! `4-12.ipynb`, to [`why_data::graph::backdoor`].
//!
//! The notebook builds graphs from a `<NODES>/<EDGES>` text block and renders
//! them with graphviz; here they are built programmatically and the diagram is
//! printed as an edge list.
//!
//! Run with:
//!
//! ```sh
//! cargo run -p why-data --example chapter4_part1
//! ```

use why_data::graph::backdoor::{self, Estimand};
use why_data::graph::dseparation::{Admg, EdgeKind};

/// Prints a diagram the way the notebook's `<EDGES>` block writes it.
fn print_graph(name: &str, graph: &Admg) {
    println!("  {name}:");
    let mut edges: Vec<String> = graph
        .edges()
        .map(|(from, to, kind)| {
            let arrow = match kind {
                EdgeKind::Directed => "->",
                EdgeKind::Bidirected => "--",
            };
            format!("    {from} {arrow} {to}")
        })
        .collect();
    edges.sort();
    println!("{}", edges.join("\n"));
}

fn show_sets(sets: &[Vec<String>]) {
    if sets.is_empty() {
        println!("    (none — the effect is not identifiable by adjustment)");
        return;
    }
    for set in sets {
        if set.is_empty() {
            println!("    {{}}  (the empty set)");
        } else {
            println!("    {{{}}}", set.join(", "));
        }
    }
}

fn main() {
    definition_4_2_2();
    example_4_4();
    figure_4_12();
    not_migrated();
}

/// Definition 4.2.2 — the criterion itself, on the smallest graph that shows
/// each of its two conditions doing work.
fn definition_4_2_2() {
    println!("\n=== Definition 4.2.2 — the back-door criterion ===");

    // Condition 2: a confounder must be adjusted for.
    let mut graph = Admg::new();
    graph.directed("Z", "X");
    graph.directed("Z", "Y");
    graph.directed("X", "Y");
    print_graph("confounded triangle", &graph);
    println!(
        "    Z = {{}}   admissible? {}",
        backdoor::satisfies(&graph, &["X"], &["Y"], &[]).unwrap()
    );
    println!(
        "    Z = {{Z}}  admissible? {}",
        backdoor::satisfies(&graph, &["X"], &["Y"], &["Z"]).unwrap()
    );
    assert!(!backdoor::satisfies(&graph, &["X"], &["Y"], &[]).unwrap());
    assert!(backdoor::satisfies(&graph, &["X"], &["Y"], &["Z"]).unwrap());

    // Condition 1: a descendant of X is barred even when it would block a path.
    let mut graph = Admg::new();
    graph.directed("X", "M");
    graph.directed("M", "Y");
    graph.directed("Z", "X");
    graph.directed("Z", "Y");
    print_graph("\n  mediator M on the causal path", &graph);
    println!(
        "    Z = {{Z, M}} admissible? {}   <- M is a descendant of X",
        backdoor::satisfies(&graph, &["X"], &["Y"], &["Z", "M"]).unwrap()
    );
    println!(
        "    Z = {{Z}}    admissible? {}",
        backdoor::satisfies(&graph, &["X"], &["Y"], &["Z"]).unwrap()
    );
    assert!(!backdoor::satisfies(&graph, &["X"], &["Y"], &["Z", "M"]).unwrap());
    assert!(backdoor::satisfies(&graph, &["X"], &["Y"], &["Z"]).unwrap());
}

/// Example 4.4 — SAT results. The book's `Z1` is the school `District`, `Z2`
/// the family's monthly `Income`, `X` the type of `School`, `Y` the `Sat`
/// result. The district administration wants
/// `P(sat | do(school), District = district)`, a district-specific effect.
fn example_4_4() {
    println!("\n=== Example 4.4 — SAT results, conditional back-door ===");

    let mut graph = Admg::new();
    graph.directed("District", "School");
    graph.directed("Income", "District");
    graph.directed("Income", "Sat");
    graph.directed("School", "Sat");
    graph.bidirected("District", "Income");
    graph.bidirected("School", "District");
    print_graph("G4", &graph);

    // The query is specific to District, so every admissible set must contain it.
    println!("\n  admissible sets containing District:");
    let sets = backdoor::list_admissible_sets(&graph, &["School"], &["Sat"], &["District"]).unwrap();
    show_sets(&sets);
    assert_eq!(sets, vec![vec!["District".to_string(), "Income".to_string()]]);

    println!(
        "\n  District alone is not enough: {}",
        backdoor::satisfies(&graph, &["School"], &["Sat"], &["District"]).unwrap()
    );
    println!("  the back door School <-> District <-> Income -> Sat stays open until Income joins.");

    // Theorem 4.2.5, the W-specific adjustment, with W = {District} and Z = {Income}.
    let estimand = Estimand::new(&graph, &["School"], &["Sat"], &["Income"], &["District"])
        .unwrap()
        .expect("District with Income is admissible");
    println!("\n  estimand:");
    println!("    {estimand}");
    println!("    latex: {}", estimand.to_latex());
    assert_eq!(
        estimand.to_string(),
        "P(sat | do(school), district) = sum_{income} P(sat | school, income, district) P(income | district)"
    );
}

/// Notebook `4-12.ipynb` — the same question on a nine-variable diagram, where
/// the answer is no longer obvious by inspection.
fn figure_4_12() {
    println!("\n=== Figure 4.12 — listing every admissible set ===");

    let mut graph = Admg::new();
    for (cause, effect) in [
        ("X", "Z1"),
        ("X", "Z4"),
        ("Z1", "Y"),
        ("Z2", "X"),
        ("Z2", "Z5"),
        ("Z3", "Y"),
        ("Z4", "Z3"),
        ("Z5", "Y"),
        ("Z6", "Z2"),
        ("Z6", "Z5"),
        ("Z7", "Z5"),
        ("Z7", "Y"),
    ] {
        graph.directed(cause, effect);
    }
    graph.bidirected("X", "Z6");
    graph.bidirected("Z6", "Z7");
    print_graph("G (14 edges)", &graph);

    let descendants = graph.descendants_of(&["X"]).unwrap();
    println!("\n  De(X) = {{{}}}  — barred by condition 1", descendants.join(", "));

    let sets = backdoor::list_admissible_sets(&graph, &["X"], &["Y"], &[]).unwrap();
    println!("\n  {} admissible sets, smallest first:", sets.len());
    show_sets(&sets);

    assert!(!sets.is_empty(), "the effect should be identifiable");
    for set in &sets {
        let refs: Vec<&str> = set.iter().map(String::as_str).collect();
        assert!(backdoor::satisfies(&graph, &["X"], &["Y"], &refs).unwrap());
        assert!(!set.is_empty(), "X and Y are confounded through Z6");
    }

    // The adjustment formula for the smallest one.
    let smallest: Vec<&str> = sets[0].iter().map(String::as_str).collect();
    let estimand = Estimand::new(&graph, &["X"], &["Y"], &smallest, &[])
        .unwrap()
        .expect("the listed set is admissible");
    println!("\n  estimand using the smallest set:");
    println!("    {estimand}");
}

/// What this example does not cover, stated rather than left as a silent gap.
fn not_migrated() {
    println!("\n=== Not migrated ===");
    println!(
        "  - parseGraph's <NODES>/<EDGES>/<TASK> text format: graphs here are\n  \
         \x20 built programmatically. That parser belongs in why-parser.\n  \
         - plot_causal_diagram: graphviz rendering has no equivalent yet."
    );
}
