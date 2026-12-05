//! Chapter 18: causal representation learning.
//!
//! Runs CRID (Algorithm 65) on the chapter's examples and on the settings
//! of its experiments (Sec. 18.6), asserting what the book claims:
//!
//! 1. ΔV and ΔQ sets (Exs. 18.14-18.18).
//! 2. Ex. 18.38: observations in two domains, an intervention on V3 and a
//!    marginal one on V2, step by step.
//! 3. Sec. 18.6's chain, collider and non-Markovian settings.
//!
//! Learning the representations themselves (Sec. 18.6's neural proxies and
//! their MCC scores) is not reproduced; CRID is the chapter's algorithm and
//! it is graphical. The book's companion Python has no chapter 18 code. Run
//! with `cargo run -p why-data --example chapter18_representation`.

use why_data::graph::dseparation::Admg;
use why_data::representation::{crid, delta_q, delta_v};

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
    println!("== 1. Changed variables and ΔQ sets (Exs. 18.14-18.18) ==");
    let diagram = graph(&[("V2", "V1"), ("V2", "V3")], &[]);
    println!(
        "V1 <- V2 -> V3, σ(V3) vs observation: ΔV = {:?}, ΔQ = {:?}",
        delta_v(&diagram, &[], (0, &[]), (0, &["V3"])).unwrap(),
        delta_q(&diagram, &[], (0, &[]), (0, &["V3"])).unwrap()
    );
    let diagram = graph(&[], &[("V1", "V3")]);
    println!(
        "V1 <-> V3, σ(V3): ΔQ = {:?} (nothing is invariant)",
        delta_q(&diagram, &[], (0, &[]), (0, &["V3"])).unwrap()
    );
    let diagram = graph(&[("V1", "V2"), ("V2", "V3"), ("V3", "V4")], &[("V2", "V3")]);
    println!(
        "V1 -> V2 -> V3 -> V4, V2 <-> V3, σ(V2): ΔQ = {:?}",
        delta_q(&diagram, &[], (0, &[]), (0, &["V2"])).unwrap()
    );
}

fn part2() {
    println!("\n== 2. CRID on Ex. 18.38 ==");
    let diagram = graph(&[("V1", "V2"), ("V2", "V3")], &[("V1", "V2")]);
    let selection_nodes: [(usize, usize, &[&str]); 1] = [(0, 1, &["V3"])];
    let three = crid(&diagram, &selection_nodes, &[(0, &[]), (1, &[]), (1, &["V3"])]).unwrap();
    println!("⟨{{}}¹, {{}}², {{V3}}²⟩:           {three}");
    let four = crid(&diagram, &selection_nodes, &[(0, &[]), (1, &[]), (1, &["V3"]), (0, &["V2!"])]).unwrap();
    println!("plus a marginal σ on V2 in domain 1: {four}");
    assert_eq!(
        four.edges(),
        ["V1^ <- {V1}", "V2^ <- {V2}", "V3^ <- {V2, V3}"]
    );
}

fn part3() {
    println!("\n== 3. The settings of Sec. 18.6 ==");
    let chain = graph(&[("V1", "V2"), ("V2", "V3")], &[]);
    let selection_nodes: [(usize, usize, &[&str]); 1] = [(0, 1, &["V3"])];
    let chain_crid = crid(&chain, &selection_nodes, &[(0, &[]), (1, &[]), (0, &["V3"])]).unwrap();
    println!("chain, ⟨{{}}¹, {{}}², {{V3}}¹⟩:            {chain_crid}");
    assert!(chain_crid.identifiable(&["V3"], &["V1"]).unwrap());
    let chain_sigma_crid = crid(
        &chain,
        &selection_nodes,
        &[(0, &[]), (1, &[]), (0, &["V3"]), (0, &["V2!"])],
    )
    .unwrap();
    println!("chain, plus σ(∅) on V2:                {chain_sigma_crid}");
    assert!(chain_sigma_crid.identifiable(&["V2"], &["V1", "V3"]).unwrap());

    let collider = graph(&[("V1", "V2"), ("V3", "V2")], &[]);
    let mut pairwise_nodes: Vec<(usize, usize, &[&str])> = Vec::new();
    for first_domain in 0..5 {
        for second_domain in first_domain + 1..5 {
            pairwise_nodes.push((first_domain, second_domain, &["V1", "V3"]));
        }
    }
    let obs: Vec<(usize, &[&str])> = (0..5).map(|domain| (domain, &[] as &[&str])).collect();
    let collider_crid = crid(&collider, &pairwise_nodes, &obs).unwrap();
    println!("collider, observations in 5 domains:   {collider_crid}");
    assert!(collider_crid.identifiable(&["V1", "V3"], &["V2"]).unwrap());

    let non_markovian = graph(&[("V1", "V2"), ("V2", "V3"), ("V3", "V4")], &[("V2", "V3")]);
    let non_markovian_crid = crid(&non_markovian, &[], &[(0, &[]), (0, &["V3!"]), (0, &["V3!"])]).unwrap();
    println!("non-Markovian, two σ(∅) on V3:         {non_markovian_crid}");
    assert!(non_markovian_crid.identifiable(&["V3"], &["V1", "V2", "V4"]).unwrap());
}

fn main() {
    part1();
    part2();
    part3();
}
