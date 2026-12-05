//! Chapter 16: structural learning.
//!
//! Walks through the chapter, asserting each result:
//!
//! 1. MAGs (Alg. 53, Ex. 16.4) and PAGs: FCI learns Fig. 16.5(d) from the
//!    independences of Fig. 16.5(a) (Ex. 16.7), with B -> C visible and
//!    D -> C not (Lemma 16.1.4).
//! 2. Known interventions: I-FCI on Ex. 16.14 learns that X causes W and Y
//!    but not Z, and that X and Y are confounded. FCI cannot learn this.
//! 3. Unknown interventions: Ψ-FCI on Ex. 16.24, and Fig. 16.16's contrast
//!    between known and unknown targets (Ex. 16.15).
//! 4. Learning from samples: FCI with G-tests on simulated data.
//!
//! The figures give no edge lists; the diagrams are reconstructed from the
//! worked examples. The book's companion Python has no chapter 16 code.
//! Run with `cargo run -p why-data --example chapter16_discovery`.

use why_data::discovery::{
    AugmentedOracle, DataTests, GraphOracle, Invariance, fci, i_fci, i_markov_equivalent, mag,
    psi_fci, psi_markov_equivalent,
};
use why_data::fairness::Dataset;
use why_data::graph::dseparation::Admg;
use why_data::scm::{Dist, Model, expr};

fn graph(directed: &[(&str, &str)], bidirected: &[(&str, &str)]) -> Admg {
    let mut diagram = Admg::new();
    for (from, to) in directed {
        diagram.directed(from, to);
    }
    for (from, to) in bidirected {
        diagram.bidirected(from, to);
    }
    diagram
}

fn part1() {
    println!("== 1. MAGs and PAGs (Exs. 16.4, 16.7) ==");
    let diagram = graph(&[("A", "B"), ("B", "C"), ("C", "D")], &[("B", "D")]);
    let ancestral_graph = mag(&diagram, &["A", "B", "C", "D"]).unwrap();
    println!("Ex. 16.4, MAG of A -> B -> C -> D with B <-> D: {ancestral_graph}");
    assert_eq!(
        ancestral_graph.edges(),
        ["A --> B", "A --> D", "B --> C", "B --> D", "C --> D"]
    );

    let diagram = graph(&[("A", "B"), ("D", "B"), ("B", "C")], &[("D", "C")]);
    let names = ["A", "B", "C", "D"];
    println!("Fig. 16.5(a): {}", mag(&diagram, &names).unwrap());
    let pag = fci(&names, &mut GraphOracle::new(diagram)).unwrap();
    println!(
        "FCI (Ex. 16.7): {pag}; B -> C visible: {}, D -> C visible: {}",
        pag.is_visible("B", "C").unwrap(),
        pag.is_visible("D", "C").unwrap()
    );
    assert_eq!(pag.edges(), ["A o-> B", "B --> C", "B <-o D", "C <-- D"]);
}

fn part2() {
    println!("\n== 2. Known interventions: I-FCI (Ex. 16.14) ==");
    let diagram = graph(&[("X", "Y"), ("Z", "Y"), ("X", "W")], &[("X", "Y")]);
    let names = ["W", "X", "Y", "Z"];
    let targets: [&[&str]; 2] = [&[], &["X"]];
    let mut oracle = AugmentedOracle::new(diagram.clone(), &targets).unwrap();
    println!(
        "invariances: P(Z) = P_X(Z) {}, P(W | X) = P_X(W | X) {}, P(Y | X) = P_X(Y | X) {}",
        oracle.invariant(0, 1, "Z", &[]).unwrap(),
        oracle.invariant(0, 1, "W", &["X"]).unwrap(),
        oracle.invariant(0, 1, "Y", &["X"]).unwrap()
    );
    let ipag = i_fci(&names, &targets, &mut oracle).unwrap();
    let pag = fci(&names, &mut GraphOracle::new(diagram)).unwrap();
    println!("I-FCI: {ipag}");
    println!("FCI from P(V) alone: {pag}");
    assert_eq!(
        ipag.edges(),
        ["F1 --> X", "F1 --> Y", "W <-- X", "X --> Y", "Y <-o Z"]
    );
}

fn part3() {
    println!("\n== 3. Unknown interventions: Ψ-FCI (Ex. 16.24, Fig. 16.16) ==");
    let diagram = graph(
        &[("Z", "X"), ("X", "Y"), ("Z", "Y"), ("Y", "W")],
        &[("X", "W")],
    );
    let mut oracle = AugmentedOracle::new(diagram, &[&[], &["X"]]).unwrap();
    let pag = psi_fci(&["W", "X", "Y", "Z"], &mut oracle).unwrap();
    println!("Ψ-FCI on Ex. 16.24 (targets hidden from the learner): {pag}");
    assert!(pag.edges().contains(&"Y <-- Z".to_string()));

    let diagram_1 = graph(&[("X", "Y")], &[("X", "Y")]);
    let diagram_2 = graph(&[("Y", "X")], &[]);
    let psi = psi_markov_equivalent(&diagram_1, &[&[], &["X"]], &diagram_2, &[&[], &["X", "Y"]]).unwrap();
    let known = i_markov_equivalent(&diagram_1, &diagram_2, &[&[], &["X"]]).unwrap();
    println!(
        "Ex. 16.15: X -> Y, X <-> Y under ⟨∅, X⟩ vs Y -> X under ⟨∅, XY⟩: Ψ-equivalent {psi}; with the targets known to be ⟨∅, X⟩, I-equivalent {known}"
    );
    assert!(psi && !known);
    let targets: [&[&str]; 2] = [&[], &["X"]];
    let mut oracle = AugmentedOracle::new(diagram_1.clone(), &targets).unwrap();
    let names = ["X", "Y"];
    println!(
        "Fig. 16.16: Ψ-FCI {}; I-FCI {}; FCI {}",
        psi_fci(&names, &mut oracle).unwrap(),
        i_fci(&names, &targets, &mut oracle).unwrap(),
        fci(&names, &mut GraphOracle::new(diagram_1)).unwrap()
    );
}

fn part4() {
    println!("\n== 4. Learning from samples ==");
    let var = expr::var;
    let model = Model::new(
        [
            ("A".to_string(), var("UA")),
            ("D".to_string(), expr::or([var("L"), var("UD")])),
            (
                "B".to_string(),
                expr::or([expr::and([var("A"), var("D")]), var("UB")]),
            ),
            (
                "C".to_string(),
                expr::or([expr::and([var("B"), var("UC1")]), expr::and([var("L"), var("UC2")])]),
            ),
        ],
        [
            ("UA".to_string(), Dist::Bernoulli(0.3)),
            ("L".to_string(), Dist::Bernoulli(0.4)),
            ("UD".to_string(), Dist::Bernoulli(0.2)),
            ("UB".to_string(), Dist::Bernoulli(0.15)),
            ("UC1".to_string(), Dist::Bernoulli(0.8)),
            ("UC2".to_string(), Dist::Bernoulli(0.5)),
        ],
    )
    .unwrap();
    let names = ["A", "B", "C", "D"];
    let all = model.world(model.observational()).world().variables().to_vec();
    let columns: Vec<usize> = names
        .iter()
        .map(|name| all.iter().position(|variable| variable == name).unwrap())
        .collect();
    let mut state = 16u64;
    let mut uniform = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut mixed = state;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((mixed ^ (mixed >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    for sample_size in [500, 5_000, 20_000] {
        let rows: Vec<Vec<String>> = model
            .world(model.observational())
            .sample(sample_size, &mut uniform)
            .unwrap()
            .into_iter()
            .map(|row| columns.iter().map(|&column| row[column].as_int().to_string()).collect())
            .collect();
        let data = Dataset::from_records(names, rows).unwrap();
        let pag = fci(&names, &mut DataTests::g_test(&[&data], 0.01)).unwrap();
        println!("FCI with G-tests (α = 0.01) on {sample_size:>6} samples of Fig. 16.5's model: {pag}");
        if sample_size == 20_000 {
            assert_eq!(pag.edges(), ["A o-> B", "B --> C", "B <-o D", "C <-- D"]);
        }
    }
}

fn main() {
    part1();
    part2();
    part3();
    part4();
}
