//! The Causal AI book's notebook graphs, parsed from their original text.
//!
//! Every block below is copied from a notebook cell, so this shows the whole
//! path: the book's own file format in, an answer out. Where the book says
//! what its variables stand for, the one-letter names are replaced by those
//! words; the doc comment on each block gives the book's letters.
//!
//! Run with:
//!
//! ```sh
//! cargo run -p why-parser --example notebook_graphs
//! ```

use why_data::graph::{backdoor, identification};
use why_parser::fusion;

/// Example 2.15 / 2.16 — d-separation, with the task carried in the file.
/// Climate (C), Sprinkler (S), Rain (R), Wet (W) and Slippery (L).
const GRAPH_G1: &str = r"
<NODES>
Climate
Sprinkler
Rain
Wet
Slippery

<EDGES>
Climate -> Sprinkler
Climate -> Rain
Sprinkler -> Wet
Rain -> Wet
Wet -> Slippery

<TASK>
treatment: Rain
outcome: Slippery
adjusted: Wet
";

/// Example 2.17 — the non-Markovian variant, where `--` is a latent confounder.
/// Same variables as [`GRAPH_G1`].
const GRAPH_G3: &str = r"
<NODES>
Sprinkler
Rain
Wet
Slippery

<EDGES>
Sprinkler -- Rain
Sprinkler -> Wet
Rain -> Wet
Wet -> Slippery

<TASK>
treatment: Sprinkler
outcome: Slippery
adjusted:
";

/// Example 4.4 — the SAT diagram. The book's Z1 is the school District, Z2
/// the family's Income, X the type of School and Y the Sat result.
const GRAPH_G4: &str = r"
<NODES>
School
Sat
District
Income

<EDGES>
District -> School
Income -> District
Income -> Sat
School -> Sat
District -- Income
School -- District
";

/// The napkin, from the end of chapter 4.
const NAPKIN: &str = r"
<NODES>
W
Z
X
Y

<EDGES>
W -> Z
Z -> X
X -> Y
W -- X
W -- Y
";

fn main() {
    d_separation();
    non_markovian();
    back_door();
    napkin();
    errors();
}

fn d_separation() {
    println!("\n=== Example 2.16 — d-separation, task read from the file ===");
    let doc = fusion::parse(GRAPH_G1).expect("G1 parses");
    let (treatment, outcome, adjusted) = doc.query().expect("the file has a <TASK>");
    println!("  treatment {treatment:?}, outcome {outcome:?}, adjusted {adjusted:?}");

    let separated = doc.graph.is_d_separated(&treatment, &outcome, &adjusted).expect("valid query");
    println!("  ({} _||_ {} | {}) is {separated}", treatment[0], outcome[0], adjusted[0]);
    assert!(separated);

    for path in doc.graph.paths(treatment[0], outcome[0], &adjusted).expect("valid query") {
        let status = match &path.blocked_by {
            Some(blocker) => format!("blocked: {blocker}"),
            None => "open".to_string(),
        };
        println!("    {path}   [{status}]");
    }
}

fn non_markovian() {
    println!("\n=== Example 2.17 — `--` is a latent confounder, not an undirected edge ===");
    let doc = fusion::parse(GRAPH_G3).expect("G3 parses");
    let (treatment, outcome, adjusted) = doc.query().expect("the file has a <TASK>");

    // A bidirected edge carries no ancestry: Rain is not an ancestor of Sprinkler.
    println!("  An(Rain) = {:?}", doc.graph.ancestors_of(&["Rain"]).unwrap());
    assert_eq!(doc.graph.ancestors_of(&["Rain"]).unwrap(), vec!["Rain"]);

    println!("  paths from {} to {}:", treatment[0], outcome[0]);
    for path in doc.graph.paths(treatment[0], outcome[0], &adjusted).expect("valid query") {
        println!("    {path}");
    }
    assert!(!doc.graph.is_d_separated(&treatment, &outcome, &adjusted).unwrap());
}

fn back_door() {
    println!("\n=== Example 4.4 — admissible sets from the parsed diagram ===");
    let doc = fusion::parse(GRAPH_G4).expect("G4 parses");
    println!("  variables: {:?}", doc.graph.variables());

    let sets = backdoor::list_admissible_sets(&doc.graph, &["School"], &["Sat"], &["District"])
        .expect("valid query");
    println!("  admissible sets containing District: {sets:?}");
    assert_eq!(sets, vec![vec!["District".to_string(), "Income".to_string()]]);

    let estimand = backdoor::Estimand::new(&doc.graph, &["School"], &["Sat"], &["Income"], &["District"])
        .expect("valid query")
        .expect("admissible");
    println!("  {estimand}");
}

fn napkin() {
    println!("\n=== The napkin — identified straight from the file ===");
    let doc = fusion::parse(NAPKIN).expect("the napkin parses");
    let estimand = identification::identify(&doc.graph, &["X"], &["Y"]).expect("identifiable");
    println!("  P(y | do(x)) = {estimand}");
    assert_eq!(
        estimand.to_string(),
        "[sum_{w} P(w) P(x, y | w, z)] / [sum_{w} P(w) P(x | w, z)]"
    );
}

fn errors() {
    println!("\n=== Errors carry the line they were found on ===");
    for bad in [
        "<NODES>\nX\n<TYPO>\n",
        "<NODES>\nX\nX\n<EDGES>\n",
        "<NODES>\nX\n<EDGES>\nX -> Q\n",
        "<NODES>\nX\nY\n<EDGES>\nX => Y\n",
    ] {
        let error = fusion::parse(bad).expect_err("should not parse");
        println!("  {error}");
    }
}
