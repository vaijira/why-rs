//! Chapter 19: parametric identification, linear and monotonic.
//!
//! Walks through the chapter, asserting each result:
//!
//! 1. Linear SCMs: regression is biased under confounding (Exs. 19.1-19.2),
//!    and the single-door, back-door, conditional-instrument and
//!    instrumental-set criteria recover the true coefficients
//!    (Exs. 19.16-19.21, 19.28).
//! 2. Monotonicity: LATE in the IV graph (Ex. 19.34), and the
//!    sex-on-income example of Sec. 19.7.6.2, where the (z, m)-specific
//!    effect is identified once X -> M is monotone and differs from the
//!    naive (z, m)-TV.
//!
//! The book's companion Python has no chapter 19 code. Run with
//! `cargo run -p why-data --example chapter19_parametric`.

use std::collections::BTreeMap;

use why_data::fairness::Dataset;
use why_data::graph::dseparation::Admg;
use why_data::parametric::{
    Cgma, Event, LinearScm, Sign, back_door, conditional_instrument, generic_rank,
    instrumental_set, single_door,
};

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

fn close(left: f64, right: f64) -> bool {
    (left - right).abs() < 1e-9
}

fn part1() {
    println!("== 1. Linear SCMs ==");
    // Ex. 19.2: confounding biases the regression slope. X is the amount of
    // `Medicine` taken, Y the `Antibodies` in the body.
    let bow = graph(&[("Medicine", "Antibodies")], &[("Medicine", "Antibodies")]);
    let scm = LinearScm::new(&bow, &[("Medicine", "Antibodies", 0.5)], &[], &[("Medicine", "Antibodies", 0.3)]).unwrap();
    let covariance = scm.covariance();
    println!(
        "bow: λ_xy = 0.5 but regressing Antibodies on Medicine gives {:.2}; single door: {:?}",
        covariance.regression("Antibodies", "Medicine", &[]).unwrap(),
        single_door(&bow, "Medicine", "Antibodies").unwrap()
    );

    // Ex. 19.16: W is the single door.
    let diagram = graph(
        &[("W", "X"), ("W", "Y"), ("X", "Y")],
        &[("X", "T"), ("T", "Y")],
    );
    let scm = LinearScm::new(
        &diagram,
        &[("W", "X", 0.8), ("W", "Y", -0.6), ("X", "Y", 0.4)],
        &[],
        &[("X", "T", 0.2), ("T", "Y", 0.3)],
    )
    .unwrap();
    let single_door_set = single_door(&diagram, "X", "Y").unwrap().unwrap();
    let beta = scm.covariance().regression("Y", "X", &["W"]).unwrap();
    println!("Ex. 19.16: single door {single_door_set:?}, β_{{yx.w}} = {beta:.3} = λ_xy");
    assert!(close(beta, 0.4));

    // Ex. 19.17: the back door identifies the total effect.
    let diagram = graph(
        &[("S", "X"), ("S", "Y"), ("X", "W"), ("W", "Y"), ("X", "Y")],
        &[("S", "X"), ("W", "Y")],
    );
    let scm = LinearScm::new(
        &diagram,
        &[
            ("S", "X", 0.7),
            ("S", "Y", 0.5),
            ("X", "W", 0.6),
            ("W", "Y", 0.9),
            ("X", "Y", 0.3),
        ],
        &[],
        &[("S", "X", 0.2), ("W", "Y", 0.25)],
    )
    .unwrap();
    let back_door_set = back_door(&diagram, "X", "Y").unwrap().unwrap();
    let beta = scm.covariance().regression("Y", "X", &["S"]).unwrap();
    println!(
        "Ex. 19.17: back door {back_door_set:?}, β = {beta:.3} = δ_xy = λ_xw λ_wy + λ_xy = {:.3}",
        0.6 * 0.9 + 0.3
    );
    assert!(close(beta, 0.6 * 0.9 + 0.3));

    // Ex. 19.19: a conditional instrument.
    let diagram = graph(
        &[("W", "Z"), ("Z", "X"), ("X", "Y")],
        &[("X", "Y"), ("W", "Y")],
    );
    let scm = LinearScm::new(
        &diagram,
        &[("W", "Z", 0.9), ("Z", "X", 0.7), ("X", "Y", -0.4)],
        &[],
        &[("X", "Y", 0.3), ("W", "Y", 0.2)],
    )
    .unwrap();
    let (instrument, conditioning) = conditional_instrument(&diagram, "X", "Y").unwrap().unwrap();
    let covariance = scm.covariance();
    let conditioning_refs: Vec<&str> = conditioning.iter().map(String::as_str).collect();
    let est = covariance.regression("Y", &instrument, &conditioning_refs).unwrap() / covariance.regression("X", &instrument, &conditioning_refs).unwrap();
    println!("Ex. 19.19: instrument {instrument} given {conditioning:?}: λ_xy = {est:.3}");
    assert!(close(est, -0.4));

    // Exs. 19.20, 19.21, 19.28: instrumental sets and the flow-graph rank.
    let ex20 = graph(
        &[
            ("Z1", "X1"),
            ("Z1", "X2"),
            ("Z2", "X1"),
            ("Z2", "X2"),
            ("X1", "Y"),
            ("X2", "Y"),
        ],
        &[("X1", "Y"), ("X2", "Y")],
    );
    let ex21 = graph(
        &[
            ("Z1", "Z2"),
            ("Z2", "X1"),
            ("Z2", "X2"),
            ("X1", "Y"),
            ("X2", "Y"),
        ],
        &[("X1", "Y"), ("X2", "Y")],
    );
    let mut ex28 = ex21.clone();
    ex28.bidirected("Z2", "X2");
    for (name, diagram) in [
        ("Ex. 19.20", &ex20),
        ("Ex. 19.21", &ex21),
        ("Ex. 19.28", &ex28),
    ] {
        let rank = generic_rank(diagram, &["Z1", "Z2"], &["X1", "X2"]).unwrap();
        let (instruments, treatments) = instrumental_set(diagram, "Y").unwrap();
        println!("{name}: rank Σ_{{Z,X}} = {rank}; instrumental set {instruments:?} for {treatments:?}");
    }
}

fn part2() {
    println!("\n== 2. Monotonicity ==");
    // Sec. 19.7.6.2: Z age, X sex, M education, Y income.
    let p_noise = [[0.25, 0.5, 0.25], [0.5, 0.3, 0.2]];
    let p_income = [[[0.1, 0.8], [0.9, 0.6]], [[0.4, 0.9], [0.1, 0.8]]];
    let education_of = |sex: u8, noise: usize| u8::from(noise == 0) + sex * u8::from(noise == 1);
    let mut joint: BTreeMap<[u8; 4], f64> = BTreeMap::new();
    for age in 0..2usize {
        for sex in 0..2u8 {
            for (noise, noise_probability) in p_noise[age].iter().enumerate() {
                let education = education_of(sex, noise);
                let p_income_1 = p_income[age][usize::from(sex)][usize::from(education)];
                for income in 0..2u8 {
                    *joint.entry([age as u8, sex, education, income]).or_insert(0.0) +=
                        0.25 * noise_probability * if income == 1 { p_income_1 } else { 1.0 - p_income_1 };
                }
            }
        }
    }
    let rows: Vec<Vec<String>> = joint
        .keys()
        .map(|key| key.iter().map(u8::to_string).collect())
        .collect();
    let data = Dataset::from_records(["Age", "Sex", "Education", "Income"], rows)
        .unwrap()
        .with_weights(joint.values().copied().collect())
        .unwrap();
    let diagram = graph(
        &[("Age", "Education"), ("Age", "Income"), ("Sex", "Education"), ("Sex", "Income"), ("Education", "Income")],
        &[],
    );
    let cgma = Cgma::new(&diagram, &[("Sex", "Education", Sign::Positive)]).unwrap();
    let total_effect = cgma.m_id(&[("Income", &[("Sex", 1)], 1)], &[], &data).unwrap()
        - cgma.m_id(&[("Income", &[("Sex", 0)], 1)], &[], &data).unwrap();
    println!(
        "total effect of sex on income: {total_effect:.3} (the book reports 0.175 from a sample; exactly 0.205)"
    );
    assert!(close(total_effect, 0.205));
    for age in 0..2u8 {
        for education in 0..2u8 {
            let given: [Event<'_>; 2] = [("Age", &[], age), ("Education", &[], education)];
            let te_zm = cgma.m_id(&[("Income", &[("Sex", 1)], 1)], &given, &data).unwrap()
                - cgma.m_id(&[("Income", &[("Sex", 0)], 1)], &given, &data).unwrap();
            let total_variation = p_income[usize::from(age)][1][usize::from(education)] - p_income[usize::from(age)][0][usize::from(education)];
            println!("  age = {age}, education = {education}: (z, m)-TE = {te_zm:+.3}, naive (z, m)-TV = {total_variation:+.3}");
        }
    }
    let plain = Cgma::new(&diagram, &[]).unwrap();
    let refused = plain.m_id(
        &[("Income", &[("Sex", 1)], 1)],
        &[("Age", &[], 1), ("Education", &[], 1)],
        &data,
    );
    println!("without Sex -> Education monotone: {}", refused.unwrap_err());

    // LATE in the IV graph (Ex. 19.34): the compliers' share is the Wald
    // denominator.
    let iv_graph = graph(&[("Z", "X"), ("X", "Y")], &[("X", "Y")]);
    let iv_cgma = Cgma::new(&iv_graph, &[("Z", "X", Sign::Positive)]).unwrap();
    let rows = [
        ["0", "0", "0"],
        ["0", "1", "1"],
        ["1", "1", "1"],
        ["1", "0", "0"],
    ];
    let piv = Dataset::from_records(["Z", "X", "Y"], rows)
        .unwrap()
        .with_weights(vec![0.4, 0.1, 0.35, 0.15])
        .unwrap();
    let compliers = iv_cgma.m_id(
        &[("X", &[("Z", 0)], 0), ("X", &[("Z", 1)], 1)],
        &[],
        &piv,
    )
    .unwrap();
    println!(
        "IV graph: share of compliers P(X_z0 = 0, X_z1 = 1) = {compliers:.2} = P(x1 | z1) − P(x1 | z0)"
    );
    assert!(close(compliers, 0.5));
}

fn main() {
    part1();
    part2();
}
