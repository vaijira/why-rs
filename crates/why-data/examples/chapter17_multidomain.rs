//! Chapter 17: multi-domain structural learning.
//!
//! Walks through the chapter, asserting each result:
//!
//! 1. Augmented selection diagrams (Exs. 17.12-17.15): which F-nodes and
//!    S-node edges each mix of observational and interventional data
//!    yields.
//! 2. MD-Markov invariances and equivalence (Exs. 17.16, 17.17, 17.20), and
//!    the duality of domains and interventions with observations alone
//!    (Thm 17.4.1).
//! 3. MD-PC (Ex. 17.23): the causal chain and what differs between two
//!    hospitals, learned from observations in one and trials in the other.
//! 4. Why domains are not interventions (Ex. 17.27): pooling two domains'
//!    observations (MDIX) makes I-FCI orient an edge backwards, while MD-FCI
//!    gets it right, both from exact tables.
//!
//! The figures give no edge lists; the diagrams are reconstructed from the
//! worked examples. The book's companion Python has no chapter 17 code.
//! Run with `cargo run -p why-data --example chapter17_multidomain`.

use why_data::discovery::{
    AugmentedOracle, DataTests, Invariance, Regime, SelectionOracle, augment_selection, i_fci,
    md_fci, md_markov_equivalent, md_pc,
};
use why_data::fairness::Dataset;
use why_data::graph::dseparation::Admg;
use why_data::scm::{Dist, Model, Value, WorldId, expr};

fn chain() -> Admg {
    let mut graph = Admg::new();
    graph.directed("X", "Y");
    graph.directed("Y", "Z");
    graph
}

fn part1() {
    println!("== 1. Augmented selection diagrams (Exs. 17.12-17.15) ==");
    let selection_nodes: [(usize, usize, &[&str]); 1] = [(0, 1, &["X"])];
    let cases: [(&str, Vec<Regime<'_>>); 4] = [
        ("⟨{}¹, {}²⟩", vec![(0, &[], true), (1, &[], true)]),
        ("⟨{}¹, {Y}²⟩", vec![(0, &[], true), (1, &["Y"], true)]),
        ("⟨{Z}¹, {Y}²⟩", vec![(0, &["Z"], true), (1, &["Y"], true)]),
        (
            "⟨{}¹, {Y}², {Z}²⟩",
            vec![(0, &[], true), (1, &["Y"], true), (1, &["Z"], true)],
        ),
    ];
    for (name, setup) in cases {
        let (_, f_nodes, s_nodes) = augment_selection(&chain(), &selection_nodes, &setup).unwrap();
        let f_node_text: Vec<String> = f_nodes
            .iter()
            .map(|node| format!("{} -> {{{}}}", node.name, node.targets.join(", ")))
            .collect();
        println!(
            "{name:<20} F-nodes: [{}]; S12 -> {{{}}}",
            f_node_text.join("; "),
            s_nodes[0].targets.join(", ")
        );
    }
}

fn part2() {
    println!("\n== 2. Invariances and equivalence (Exs. 17.16-17.20, Thm 17.4.1) ==");
    let graph = chain();
    let selection_nodes: [(usize, usize, &[&str]); 1] = [(0, 1, &["Y"])];
    let setup: [(usize, &[&str], bool); 3] = [(0, &[], true), (0, &["Z"], true), (1, &[], true)];
    let mut oracle = SelectionOracle::new(graph.clone(), &selection_nodes, &setup).unwrap();
    println!(
        "P¹(Y) = P¹_Z(Y): {}; P¹_Z(Y | X, Z) = P²(Y | X, Z): {}",
        oracle.invariant(0, 1, "Y", &[]).unwrap(),
        oracle.invariant(1, 2, "Y", &["X", "Z"]).unwrap()
    );
    let none: [(usize, usize, &[&str]); 0] = [];
    let equivalent = md_markov_equivalent(&graph, &selection_nodes, &setup, &graph, &none, &setup).unwrap();
    println!("with and without S12 -> Y MD-Markov equivalent (Ex. 17.20): {equivalent}");
    assert!(!equivalent);
    // Thm 17.4.1: two domains' observations behave like ⟨∅, {Y}⟩.
    let mut md_oracle = SelectionOracle::new(graph.clone(), &selection_nodes, &[(0, &[], true), (1, &[], true)]).unwrap();
    let mut psi = AugmentedOracle::new(graph, &[&[], &["Y"]]).unwrap();
    let mut agree = true;
    for (variable, conditioning) in [
        ("X", vec![]),
        ("Y", vec!["X"]),
        ("Z", vec!["Y"]),
        ("Z", vec![]),
    ] {
        agree &= md_oracle.invariant(0, 1, variable, &conditioning).unwrap() == psi.invariant(0, 1, variable, &conditioning).unwrap();
    }
    println!("observational domains agree with interventions on the S-node's children: {agree}");
    assert!(agree);
}

fn part3() {
    println!("\n== 3. MD-PC (Ex. 17.23) ==");
    let mut graph = Admg::new();
    graph.directed("X", "Z");
    graph.directed("Z", "Y");
    let selection_nodes: [(usize, usize, &[&str]); 1] = [(0, 1, &["X"])];
    let setup: [(usize, &[&str], bool); 3] = [(0, &[], true), (1, &["Y"], true), (1, &["Z"], true)];
    let mut oracle = SelectionOracle::new(graph, &selection_nodes, &setup).unwrap();
    let pdag = md_pc(&["X", "Y", "Z"], &setup, &mut oracle).unwrap();
    println!("observations in hospital 1, trials on Y and Z in hospital 2:\n  {pdag}");
    assert!(pdag.edges().contains(&"S12 --> X".to_string()));
}

fn table(model: &Model, world: WorldId, vars: &[&str]) -> Dataset {
    let probabilities = model.world(world).probability_table(Some(vars)).unwrap();
    let rows: Vec<Vec<String>> = probabilities
        .rows
        .iter()
        .map(|(row, _)| row.iter().map(|value: &Value| value.as_int().to_string()).collect())
        .collect();
    let weights = probabilities.rows.iter().map(|(_, probability)| *probability).collect();
    Dataset::from_records(vars.iter().copied(), rows)
        .unwrap()
        .with_weights(weights)
        .unwrap()
}

fn part4() {
    println!("\n== 4. Pooling domains is unsound (Ex. 17.27) ==");
    let var = expr::var;
    let model = |p_x: f64| {
        Model::new(
            [
                ("X".to_string(), var("UX")),
                (
                    "Y".to_string(),
                    expr::or([expr::and([var("X"), var("UY1")]), var("UY2")]),
                ),
            ],
            [
                ("UX".to_string(), Dist::Bernoulli(p_x)),
                ("UY1".to_string(), Dist::Bernoulli(0.7)),
                ("UY2".to_string(), Dist::Bernoulli(0.2)),
            ],
        )
        .unwrap()
    };
    let names = ["X", "Y"];
    // The lab (domain 1) and the hospital (domain 2) differ in X's mechanism.
    let lab = model(0.3);
    let mut trial = model(0.3);
    let soft = trial
        .intervene_with(&[(
            "Y",
            expr::or([expr::and([var("X"), var("UY1")]), expr::not(var("UY2"))]),
        )])
        .unwrap();
    let hospital = model(0.7);
    let lab_data = table(&lab, lab.observational(), &names);
    let lab_trial_data = table(&trial, soft, &names);
    let hospital_data = table(&hospital, hospital.observational(), &names);
    let rows: Vec<Vec<String>> = [&lab_data, &hospital_data]
        .iter()
        .flat_map(|dataset| {
            (0..dataset.len()).map(|row| {
                names
                    .iter()
                    .map(|name| dataset.value(name, row).unwrap().to_string())
                    .collect::<Vec<_>>()
            })
        })
        .collect();
    let weights: Vec<f64> = [&lab_data, &hospital_data]
        .iter()
        .flat_map(|dataset| dataset.weights().unwrap().iter().map(|weight| weight / 2.0))
        .collect();
    let pooled = Dataset::from_records(names, rows)
        .unwrap()
        .with_weights(weights)
        .unwrap();
    let wrong = i_fci(
        &names,
        &[&[], &["Y"]],
        &mut DataTests::exact(&[&pooled, &lab_trial_data], 1e-9),
    )
    .unwrap();
    println!("I-FCI on the pooled observations and the lab trial: {wrong}");
    let setup: [(usize, &[&str], bool); 3] = [(0, &[], true), (0, &["Y"], true), (1, &[], true)];
    let right = md_fci(
        &names,
        &setup,
        &mut DataTests::exact(&[&lab_data, &lab_trial_data, &hospital_data], 1e-9),
    )
    .unwrap();
    println!("MD-FCI with the domains kept apart:              {right}");
    assert!(wrong.edges().contains(&"X <-- Y".to_string()));
    assert!(right.edges().contains(&"X --> Y".to_string()));
}

fn main() {
    part1();
    part2();
    part3();
    part4();
}
