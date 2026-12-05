//! Chapter 12: generalization and robustness across the PCH.
//!
//! Walks through the chapter's worked examples, asserting each result:
//!
//! 1. Generalizing experiments by adjustment (Sec. 12.1): the
//!    tr-adjustment of Exs. 12.1–12.2, IsEAdmissible (Algorithm 40) on
//!    Fig. 12.3, and the transport formula estimated from simulated data.
//! 2. Policy transportability by C-INFER (Sec. 12.1.2, Algorithm 41): the
//!    trees and estimands of Exs. 12.11, 12.13 and 12.14.
//! 3. Counterfactual transportability (Sec. 12.2): the natural direct effect
//!    of Ex. 12.15 and the effect of treatment on the treated of Ex. 12.20.
//!
//! Some figures are not given as edge lists; the graphs here are
//! reconstructed from the text around them. The book's companion Python has
//! no chapter 12 code.
//!
//! Run with `cargo run -p why-data --example chapter12_generalize`.

use why_data::generalize::{
    DomainInput, PolicyQuery, ctf_tr, e_adjustment_order, find_tr_adjustment, is_e_admissible,
    sigma_tr, tr_adjustment,
};
use why_data::graph::cinfer::counterfactual::CtfQuery;
use why_data::graph::dseparation::Admg;
use why_data::transport::{Dataset, Domain, EmpiricalDistributions, Regime, SelectionDiagram};

fn diagram(directed: &[(&str, &str)], bidirected: &[(&str, &str)]) -> Admg {
    let mut graph = Admg::new();
    for (from, to) in directed {
        graph.directed(from, to);
    }
    for (from, to) in bidirected {
        graph.bidirected(from, to);
    }
    graph
}

/// A small deterministic generator, so the example needs no dependency.
struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut mixed = self.0;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((mixed ^ (mixed >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn coin(&mut self, probability: f64) -> i64 {
        i64::from(self.unit() < probability)
    }
}

fn sample(header: &[&str], count: usize, seed: u64, mut row: impl FnMut(&mut Rng) -> Vec<i64>) -> Dataset {
    let mut rng = Rng(seed);
    let rows: Vec<Vec<String>> = (0..count)
        .map(|_| row(&mut rng).into_iter().map(|value| value.to_string()).collect())
        .collect();
    Dataset::from_records(header.iter().copied(), rows).unwrap()
}

fn adjustment() {
    println!("1. Generalizing experiments by adjustment");

    // Ex. 12.1 (Fig. 12.1(a)): an RCT in LA, ages differing in NYC. The book's
    // Z is `Age`, X the `Exposure` and Y the `Outcome`.
    let graph = diagram(&[("Age", "Exposure"), ("Age", "Outcome"), ("Exposure", "Outcome")], &[]);
    let selection = SelectionDiagram::new(graph).with_source("LA", &["Age"]).unwrap();
    let estimand = tr_adjustment(&selection, "LA", &["Exposure"], &["Outcome"], &["Age"]).unwrap();
    println!("  Eq. 12.3:  P*(outcome | do(exposure)) = {estimand}");
    assert_eq!(estimand.to_string(), "sum_{age} P^LA(outcome | age; do(exposure)) P^*(age)");

    // Estimate it: the LA trial randomizes the exposure, NYC is older and
    // observational. The outcome's mechanism is shared, so the truth is 0.2 + 0.3 + 0.3·0.6 = 0.68.
    let los_angeles = sample(&["Age", "Exposure", "Outcome"], 40_000, 1, |rng| {
        let age = rng.coin(0.3);
        let exposure = rng.coin(0.5);
        vec![age, exposure, rng.coin(0.2 + 0.3 * exposure as f64 + 0.3 * age as f64)]
    });
    let nyc = sample(&["Age", "Exposure", "Outcome"], 40_000, 2, |rng| {
        let age = rng.coin(0.6);
        let exposure = rng.coin(0.2 + 0.6 * age as f64);
        vec![age, exposure, rng.coin(0.2 + 0.3 * exposure as f64 + 0.3 * age as f64)]
    });
    let dists = EmpiricalDistributions::new()
        .with(Domain::source("LA").under(Regime::new().atomic(&["Exposure"])), &los_angeles)
        .with(Domain::Target, &nyc);
    let est = estimand.evaluate(&dists, &[("Exposure", "1"), ("Outcome", "1")]).unwrap();
    println!("  plug-in estimate of P*(Outcome = 1 | do(Exposure = 1)) = {est:.4} (truth 0.68)");
    assert!((est - 0.68).abs() < 0.02);

    // Ex. 12.2 (Fig. 12.2): the effect of an `Antidepressant` (X) on
    // `Suicidality` (Y), with baseline `Risk` (B) and `Demographics` (E).
    let graph = diagram(&[("Risk", "Antidepressant"), ("Risk", "Suicidality"), ("Demographics", "Antidepressant"), ("Demographics", "Suicidality"), ("Antidepressant", "Suicidality")], &[]);
    let selection = SelectionDiagram::new(graph).with_source("FDA", &["Demographics"]).unwrap();
    let estimand = tr_adjustment(&selection, "FDA", &["Antidepressant"], &["Suicidality"], &["Risk", "Demographics"]).unwrap();
    println!("  Eq. 12.4:  P*(suicidality | do(antidepressant)) = {estimand}");
    assert_eq!(estimand.to_string(), "sum_{demographics, risk} P^FDA(suicidality | risk, demographics; do(antidepressant)) P^*(risk, demographics)");
    let smallest = find_tr_adjustment(&selection, "FDA", &["Antidepressant"], &["Suicidality"]).unwrap();
    println!("  smallest tr-admissible set: {smallest:?}");
    assert_eq!(smallest, Some(vec!["Demographics".to_string()]));

    // Fig. 12.3, reconstructed from Eqs. 12.7–12.14.
    let directed = [("X1", "Z1"), ("Z1", "Z2"), ("X2", "Z3"), ("Z3", "Z4"), ("X1", "Y"), ("X2", "Y")];
    let latent = [("Z2", "Y"), ("Z4", "Y")];
    let fig_b = diagram(&directed, &latent);
    let mut fig_a = fig_b.clone();
    fig_a.directed("X1", "Z2");
    fig_a.directed("X2", "Z4");
    fig_a.bidirected("Z2", "Z4");
    let covariates = ["Z1", "Z2", "Z3", "Z4"];
    let order = e_adjustment_order(&fig_b, &["X1", "X2"], &["Y"], &covariates).unwrap();
    println!("  Fig. 12.3(b): e-adjustment order {order:?}");
    assert!(order.is_some());
    assert!(!is_e_admissible(&fig_a, &["X1", "X2"], &["Y"], &covariates).unwrap());
    println!("  Fig. 12.3(a): no order");
}

fn policies() {
    println!("2. Policy transportability by C-INFER");

    // Ex. 12.11 (Fig. 12.8).
    let graph = diagram(&[("X", "Z"), ("Z", "Y")], &[("X", "Y")]);
    let selection = SelectionDiagram::new(graph)
        .with_source("1", &["X", "Y"])
        .unwrap()
        .with_source("2", &["X", "Z"])
        .unwrap();
    let do_x = Regime::new().atomic(&["X"]);
    let inputs = [
        DomainInput::new(Domain::source("1"), do_x.clone()),
        DomainInput::new(Domain::source("2"), do_x.clone()),
    ];
    let transported = sigma_tr(&selection, &PolicyQuery::new(&["Y"], do_x), &inputs).unwrap();
    println!("  Ex. 12.11, Eq. 12.53: {}", transported.estimand);
    assert_eq!(transported.estimand.to_string(), "sum_{z} P^1(z; do(x)) P^2(y | z; do(x))");
    for (index, tree) in transported.input_trees.iter().enumerate() {
        println!("  d-tree for {}:", inputs[index]);
        for line in tree.to_string().lines() {
            println!("    {line}");
        }
    }

    // Ex. 12.13 (Fig. 12.13): a sequential protocol from two hospitals.
    let graph = diagram(
        &[("X1", "Z"), ("X1", "X2"), ("Z", "X2"), ("X1", "Y"), ("X2", "Y"), ("Z", "Y")],
        &[],
    );
    let selection = SelectionDiagram::new(graph)
        .with_source("1", &["Y"])
        .unwrap()
        .with_source("2", &["Z"])
        .unwrap();
    let target = Regime::new().policy("X1", &[]).policy("X2", &["X1", "Z"]);
    let inputs = [
        DomainInput::new(Domain::source("1"), Regime::new().atomic(&["X1", "X2"])),
        DomainInput::new(Domain::source("2"), Regime::new().policy("X2", &["X1", "Z"])),
    ];
    let transported = sigma_tr(&selection, &PolicyQuery::new(&["Y"], target), &inputs).unwrap();
    println!("  Ex. 12.13, Eq. 12.66: {}", transported.estimand);
    print!("{}", indent(&transported.query_tree.to_string()));

    // Ex. 12.14 (Fig. 12.14): the loan policy σ_X = P̂(x | r). Ex. 12.8 names
    // the variables: credit history W, the borrowable percentage X of the
    // property's value, its characteristics R, the principal Z and whether the
    // loan is repaid on time, Y.
    let graph = diagram(
        &[("Credit", "Percentage"), ("Percentage", "Principal"), ("Property", "Principal"), ("Principal", "Repaid")],
        &[("Property", "Repaid"), ("Property", "Credit"), ("Credit", "Percentage"), ("Credit", "Principal")],
    );
    let selection = SelectionDiagram::new(graph)
        .with_source("1", &["Credit"])
        .unwrap()
        .with_source("2", &["Property"])
        .unwrap();
    let inputs = [
        DomainInput::observational(Domain::Target),
        DomainInput::new(Domain::source("1"), Regime::new().policy("Principal", &["Percentage", "Property"])),
        DomainInput::new(Domain::source("2"), Regime::new().policy("Credit", &[])),
    ];
    let query = PolicyQuery::new(&["Repaid"], Regime::new().policy("Percentage", &["Property"]));
    let transported = sigma_tr(&selection, &query, &inputs).unwrap();
    println!("  Ex. 12.14, Eq. 12.75: {}", transported.estimand);
    assert_eq!(
        transported.estimand.to_string(),
        "sum_{percentage, principal, property} P̂(percentage | property) \
         P^2(principal | property, percentage; σ_{Credit}) \
         sum_{credit, percentage'} P^1(property, credit, percentage'; σ_{Principal}) \
         P^1(repaid | property, credit, percentage', principal; σ_{Principal})"
    );
    assert!(sigma_tr(&selection, &query, &inputs[..1]).is_err());
    println!("  (P*(V) alone does not transport it)");
}

fn counterfactuals() {
    println!("3. Counterfactual transportability");

    // Ex. 12.15 (Fig. 12.15): the natural direct effect of compulsory
    // `Schooling` (X) on `Wellbeing` (Y) other than through `Income` (Z), US vs
    // Australia.
    let graph = diagram(&[("Schooling", "Income"), ("Income", "Wellbeing"), ("Schooling", "Wellbeing")], &[("Schooling", "Income")]);
    let selection = SelectionDiagram::new(graph).with_source("AU", &["Wellbeing"]).unwrap();
    let inputs = [
        DomainInput::observational(Domain::Target),
        DomainInput::new(Domain::source("AU"), Regime::new().atomic(&["Schooling"])),
    ];
    for text in ["P(wellbeing_{schooling', Income_schooling})", "P(wellbeing_{schooling, Income_schooling})"] {
        let query = CtfQuery::parse(selection.graph(), text).unwrap();
        let transported = ctf_tr(&selection, &query, &inputs).unwrap();
        println!("  Ex. 12.15: {text} = {}", transported.estimand);
    }

    // Ex. 12.20 (Fig. 12.19): the ETT from a scholarship program, on the
    // variables of Ex. 12.16: college `Degree` (X), `Occupation` (W),
    // `Socioeconomic` factors (Z) and `Earnings` (Y).
    let graph = diagram(
        &[("Socioeconomic", "Degree"), ("Socioeconomic", "Earnings"), ("Degree", "Occupation"), ("Degree", "Earnings"), ("Occupation", "Earnings")],
        &[("Socioeconomic", "Degree"), ("Occupation", "Earnings")],
    );
    let selection = SelectionDiagram::new(graph)
        .with_source("1", &["Socioeconomic"])
        .unwrap()
        .with_source("2", &["Occupation"])
        .unwrap();
    let inputs = [
        DomainInput::new(Domain::source("1"), Regime::new().policy("Degree", &[])),
        DomainInput::observational(Domain::source("2")),
    ];
    let query = CtfQuery::parse(selection.graph(), "P(earnings_degree | degree')").unwrap();
    let transported = ctf_tr(&selection, &query, &inputs).unwrap();
    println!("  Ex. 12.20: P*(earnings_degree | degree') = {}", transported.estimand);
    print!("{}", indent(&transported.query_tree.to_string()));
}

fn indent(text: &str) -> String {
    text.lines().map(|line| format!("    {line}\n")).collect()
}

fn main() {
    adjustment();
    policies();
    counterfactuals();
}
