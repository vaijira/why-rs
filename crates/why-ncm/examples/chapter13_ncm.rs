//! Chapter 13: causal generative models (neural causal models).
//!
//! Walks through the chapter's worked examples, asserting each result:
//!
//! 1. NCMs built by hand from step units (Sec. 13.1.2.5), evaluated
//!    exactly. They show that fitting `P(V)` does not pin down `P(b_d)`
//!    (Ex. 13.6, Corol. 13.1.5), and that every G-NCM fitting `P(V)` agrees
//!    once the effect is identifiable (Ex. 13.10). The same holds one layer
//!    up (Exs. 13.15, 13.16).
//! 2. Neural identification by training two G-NCMs to push the query up
//!    and down while fitting the data: Algorithm 44 on the bow and
//!    front-door graphs, and Algorithm 46 (NeuralID) for the natural direct
//!    effect and the probability of sufficiency.
//! 3. Algorithm 45: identify symbolically with C-INFER, then estimate with
//!    a fitted G-NCM.
//! 4. The implicit NCM (Algorithms 48–49) on a Markovian model.
//!
//! The book's companion Python has no chapter 13 code; the numbers are the
//! book's.
//!
//! Run with `cargo run -p why-ncm --example chapter13_ncm`. Training takes
//! a minute or two.

use why_data::fairness::Dataset;
use why_data::graph::cinfer::counterfactual::CtfQuery;
use why_data::graph::dseparation::Admg;
use why_data::ncm::{StepNcm, Unit, and, at_least, below, noise, not, or, parent};
use why_ncm::{Experiment, Kind, NcmConfig, Objective, fit, neural_id, symbolic_then_neural};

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

/// A weighted table over binary `header`, rows in binary counting order.
fn table(header: &[&str], weights: &[f64]) -> Dataset {
    let width = header.len();
    let rows: Vec<Vec<String>> = (0..1usize << width)
        .map(|row| {
            (0..width)
                .map(|column| ((row >> (width - 1 - column)) & 1).to_string())
                .collect()
        })
        .collect();
    Dataset::from_records(header.iter().copied(), rows)
        .unwrap()
        .with_weights(weights.to_vec())
        .unwrap()
}

fn query(diagram: &Admg, text: &str) -> CtfQuery {
    CtfQuery::parse(diagram, text).unwrap()
}

fn exact(ncm: &StepNcm, diagram: &Admg, text: &str, values: &[(&str, &str)]) -> f64 {
    ncm.probability(&query(diagram, text), values).unwrap()
}

fn hand_built() {
    println!("1. NCMs built from step units");
    let bow = graph(&[("Diet", "Pressure")], &[("Diet", "Pressure")]);
    let (noise_diet, noise_pressure, parent_diet) = (|| noise("UDiet"), || noise("UPressure"), || parent("Diet"));
    let model = |confounded: bool, pressure_unit: Unit| {
        let scope: &[&str] = if confounded { &["Diet", "Pressure"] } else { &["Diet"] };
        StepNcm::new()
            .noise("UDiet", scope)
            .noise("UPressure", &["Pressure"])
            .mechanism("Diet", at_least(noise_diet(), 112.0 / 256.0))
            .mechanism("Pressure", pressure_unit)
    };
    // Ex. 13.5 names the variables: `Diet` (D), blood `Pressure` (B) and, from
    // Ex. 13.10, `Sodium` intake (S).
    // Ex. 13.6: three G-constrained NCMs of the diet study, Eqs. 13.46,
    // 13.52 and 13.55. All induce Table 13.3.
    let fits = [
        (
            "M̂1 (no confounding)",
            model(
                false,
                or([
                    and([not(parent_diet()), at_least(noise_pressure(), 34.0 / 112.0)]),
                    and([parent_diet(), at_least(noise_pressure(), 90.0 / 144.0)]),
                ]),
            ),
            54.0 / 144.0,
        ),
        (
            "M̂3 (maximizes the effect)",
            model(
                true,
                or([
                    and([parent_diet(), below(noise_pressure(), 34.0 / 112.0), below(noise_diet(), 112.0 / 256.0)]),
                    and([at_least(noise_pressure(), 34.0 / 112.0), below(noise_diet(), 112.0 / 256.0)]),
                    and([
                        parent_diet(),
                        below(noise_pressure(), 54.0 / 144.0),
                        at_least(noise_diet(), 112.0 / 256.0),
                    ]),
                ]),
            ),
            166.0 / 256.0,
        ),
        (
            "M̂4 (minimizes the effect)",
            model(
                true,
                or([
                    and([
                        not(parent_diet()),
                        at_least(noise_pressure(), 34.0 / 112.0),
                        below(noise_diet(), 112.0 / 256.0),
                    ]),
                    and([
                        parent_diet(),
                        below(noise_pressure(), 54.0 / 144.0),
                        at_least(noise_diet(), 112.0 / 256.0),
                    ]),
                ]),
            ),
            54.0 / 256.0,
        ),
    ];
    for (name, ncm, want) in &fits {
        let fit = exact(ncm, &bow, "P(diet, pressure)", &[("Diet", "1"), ("Pressure", "1")]);
        let effect = exact(ncm, &bow, "P(pressure_diet)", &[("Diet", "1"), ("Pressure", "1")]);
        println!("  Ex. 13.6 {name}: P(diet, pressure) = {fit:.4}, P(pressure_diet) = {effect:.4}");
        assert!((fit - 54.0 / 256.0).abs() < 1e-12);
        assert!((effect - want).abs() < 1e-12);
        assert!(ncm.is_g_constrained(&bow).unwrap());
    }

    // Ex. 13.10: sodium mediates, and the effect becomes identifiable;
    // the NCM of Eq. 13.80 gets it right without knowing M*.
    let (noise_shared, noise_sodium, parent_sodium) = (|| noise("UDietPressure"), || noise("USodium"), || parent("Sodium"));
    let ncm = StepNcm::new()
        .noise("UDietPressure", &["Diet", "Pressure"])
        .noise("USodium", &["Sodium"])
        .mechanism("Diet", at_least(noise_shared(), 112.0 / 256.0))
        .mechanism(
            "Sodium",
            or([
                and([not(parent_diet()), at_least(noise_sodium(), 0.25)]),
                and([parent_diet(), at_least(noise_sodium(), 0.75)]),
            ]),
        )
        .mechanism(
            "Pressure",
            or([
                and([
                    not(parent_sodium()),
                    at_least(noise_shared(), 52.0 / 256.0),
                    below(noise_shared(), 112.0 / 256.0),
                ]),
                and([not(parent_sodium()), at_least(noise_shared(), 220.0 / 256.0)]),
                and([
                    parent_sodium(),
                    at_least(noise_shared(), 28.0 / 256.0),
                    below(noise_shared(), 112.0 / 256.0),
                ]),
                and([parent_sodium(), at_least(noise_shared(), 148.0 / 256.0)]),
            ]),
        );
    let front = graph(&[("Diet", "Sodium"), ("Sodium", "Pressure")], &[("Diet", "Pressure")]);
    let effect = exact(&ncm, &front, "P(pressure_diet)", &[("Diet", "1"), ("Pressure", "1")]);
    println!("  Ex. 13.10: P(pressure_diet) = {effect:.5} (Eq. 13.79: 15/32)");
    assert!((effect - 0.46875).abs() < 1e-12);

    // Ex. 13.16: a new `Drug` (X) and the patient's `Survival` (Y). Two fits of
    // P(V) and P(V_x) with opposite probabilities of sufficiency.
    let (noise_drug, noise_survival, parent_drug) = (|| noise("UDrug"), || noise("USurvival"), || parent("Drug"));
    let base = || {
        StepNcm::new()
            .noise("UDrug", &["Drug"])
            .noise("USurvival", &["Survival"])
            .mechanism("Drug", below(noise_drug(), 0.5))
    };
    let ncm_1 = base().mechanism("Survival", below(noise_survival(), 0.5));
    let ncm_2 = base().mechanism(
        "Survival",
        or([
            and([parent_drug(), below(noise_survival(), 0.5)]),
            and([not(parent_drug()), at_least(noise_survival(), 0.5)]),
        ]),
    );
    let drug_graph = graph(&[("Drug", "Survival")], &[]);
    let values = [("Drug", "1"), ("Drug'", "0"), ("Survival", "1"), ("Survival'", "0")];
    let (ps1, ps2) = (
        exact(&ncm_1, &drug_graph, "P(survival_drug | drug', survival')", &values),
        exact(&ncm_2, &drug_graph, "P(survival_drug | drug', survival')", &values),
    );
    println!("  Ex. 13.16: PS = {ps1} under M̂1, {ps2} under M̂2");
    assert_eq!((ps1, ps2), (0.0, 1.0));

    // Algorithm 48: rejection sampling agrees with the exact value.
    let est = ncm_2
        .estimate(&query(&drug_graph, "P(survival_drug | drug', survival')"), &values, 20_000, 1)
        .unwrap();
    println!("  Algorithm 48 on M̂2: {est:.3}");
    assert!((est - 1.0).abs() < 1e-12);
}

fn neural() {
    println!("2. Neural identification (Algorithms 44 and 46)");
    let config = NcmConfig::default();
    let bow = graph(&[("Diet", "Pressure")], &[("Diet", "Pressure")]);
    let diet = Experiment::observational(table(&["Diet", "Pressure"], &[34.0, 78.0, 90.0, 54.0]));
    let effect = Objective::new(query(&bow, "P(pressure_diet)"), &[("Diet", "1"), ("Pressure", "1")]).unwrap();
    let result = neural_id(&bow, &effect, std::slice::from_ref(&diet), &config).unwrap();
    println!(
        "  Ex. 13.9 (bow): min {:.3}, max {:.3}: {}",
        result.min,
        result.max,
        if result.identifiable { "ID" } else { "FAIL" }
    );
    println!("    (any fit lies in the natural bounds [0.211, 0.648])");
    assert!(!result.identifiable);

    let front = graph(&[("Diet", "Sodium"), ("Sodium", "Pressure")], &[("Diet", "Pressure")]);
    let sodium = Experiment::observational(table(
        &["Diet", "Sodium", "Pressure"],
        &[13.0, 15.0, 21.0, 63.0, 81.0, 27.0, 9.0, 27.0],
    ));
    let result = neural_id(&front, &effect, std::slice::from_ref(&sodium), &config).unwrap();
    println!(
        "  Ex. 13.10 (front door): min {:.3}, max {:.3}, estimate {:.3} (truth 0.469)",
        result.min,
        result.max,
        result.estimate.unwrap()
    );
    assert!((result.estimate.unwrap() - 0.46875).abs() < 0.03);

    // Ex. 13.15: the natural direct effect of `Race` (R) on getting the `Job`
    // (J) other than through `Education` (E), from Table 13.5.
    let diagram = graph(&[("Race", "Education"), ("Race", "Job"), ("Education", "Job")], &[("Race", "Education")]);
    let header = ["Race", "Education", "Job"];
    let data = [
        Experiment::observational(table(&header, &[1.0, 3.0, 3.0, 9.0, 9.0, 3.0, 1.0, 3.0])),
        Experiment::interventional(
            &["Race"],
            table(&header, &[4.0, 12.0, 4.0, 12.0, 0.0, 0.0, 0.0, 0.0]),
        ),
        Experiment::interventional(
            &["Race"],
            table(&header, &[0.0, 0.0, 0.0, 0.0, 18.0, 6.0, 2.0, 6.0]),
        ),
    ];
    let nde = Objective::difference(
        query(&diagram, "P(job_{race, Education_{race'}})"),
        query(&diagram, "P(job_{race'})"),
        &[("Race", "1"), ("Race'", "0"), ("Job", "1")],
    ).unwrap();
    let result = neural_id(&diagram, &nde, &data, &config).unwrap();
    println!(
        "  Ex. 13.15: NDE min {:.3}, max {:.3}, estimate {:.3} (Eq. 13.137: -0.25)",
        result.min,
        result.max,
        result.estimate.unwrap()
    );
    assert!((result.estimate.unwrap() + 0.25).abs() < 0.03);

    // Ex. 13.16: the probability of sufficiency from P(V) and P(V_x).
    let drug_graph = graph(&[("Drug", "Survival")], &[]);
    let uniform = || table(&["Drug", "Survival"], &[1.0; 4]);
    let data = [
        Experiment::observational(uniform()),
        Experiment::interventional(&["Drug"], uniform()),
    ];
    let sufficiency = Objective::new(
        query(&drug_graph, "P(survival_drug | drug', survival')"),
        &[("Drug", "1"), ("Drug'", "0"), ("Survival", "1"), ("Survival'", "0")],
    ).unwrap();
    let result = neural_id(&drug_graph, &sufficiency, &data, &config).unwrap();
    println!("  Ex. 13.16: PS min {:.3}, max {:.3}: FAIL", result.min, result.max);
    assert!(!result.identifiable);

    println!("3. Symbolic identification, neural estimation (Algorithm 45)");
    assert!(
        symbolic_then_neural(&bow, &effect, &[diet], &config)
            .unwrap()
            .is_none()
    );
    println!("  bow: FAIL before any training");
    let (value, _) = symbolic_then_neural(&front, &effect, &[sodium], &config)
        .unwrap()
        .unwrap();
    println!("  front door: {value:.3}");
    assert!((value - 0.46875).abs() < 0.03);
}

fn implicit() {
    println!("4. The implicit NCM (Algorithms 48 and 49)");
    let diagram = graph(&[("X", "Y")], &[]);
    let data = Experiment::observational(table(&["X", "Y"], &[0.48, 0.12, 0.12, 0.28]));
    let config = NcmConfig {
        kind: Kind::Implicit,
        ..NcmConfig::default()
    };
    let model = fit(&diagram, &[data], &config).unwrap();
    let estimate = model
        .estimate(&query(&diagram, "P(y_x)"), &[("X", "1"), ("Y", "1")], 20_000, 1)
        .unwrap();
    println!("  P(y_x) = {estimate:.3} (truth 0.7, = P(y | x) without confounding)");
    assert!((estimate - 0.7).abs() < 0.05);
}

fn main() {
    hand_built();
    neural();
    implicit();
}
