//! Chapter 6, Task 3: fair decision-making in the outcome-control setting.
//!
//! Ports the cancer-surgery examples (Ex. 6.31, 6.32, 6.35) and checks the
//! numbers the book reports:
//!
//!   X ← U_X                         x0 = male, x1 = female, P(x1) = 0.5
//!   W ← X + (−1)^X √U_W             illness severity, men more severe
//!   Y ← 1(U_Y + W·D/3 − W/5 > 0.5)  2-year survival
//!
//! so the degree of benefit is `Δ(x, w) = w/3` (Eqs. 6.448–6.449). It then
//! shows Causal Benefit Fairness on the professional-development example
//! (Ex. 6.34) and the canonical-type bounds (Prop. 6.1.40).
//!
//! Run with `cargo run -p why-data --example chapter6_decisions`.

use why_data::fairness::{
    Dataset, Sfm, benefit_fairness, canonical_type_bounds, estimate, estimate_benefit,
    utilitarian_benefit_fairness,
};

struct Lcg(u64);
impl Lcg {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn main() {
    const SAMPLES: usize = 100_000;
    let mut rng = Lcg(6);
    let mut records = Vec::with_capacity(SAMPLES);
    let mut delta = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let female = rng.unit() < 0.5;
        let noise = rng.unit().sqrt();
        let severity = if female { 1.0 - noise } else { noise };
        // Historical decisions were randomised, so Δ is estimable from them.
        let treated_before = rng.unit() < 0.5;
        let alive = rng.unit() + severity * f64::from(u8::from(treated_before)) / 3.0 - severity / 5.0 > 0.5;
        records.push([
            if female { "female" } else { "male" }.to_string(),
            // Severity in tenths: a categorical mediator for the estimators.
            format!("{}", (severity * 10.0).floor().min(9.0)),
            u8::from(treated_before).to_string(),
            u8::from(alive).to_string(),
        ]);
        delta.push(severity / 3.0);
    }
    let data = Dataset::from_records(["sex", "severity", "d_hist", "alive"], records).unwrap();

    // Algorithm 17 with budget 50%: treat W > 1/2, i.e. Δ > 1/6 (Ex. 6.31).
    let algorithm_17 = benefit_fairness(&data, "sex", "male", "female", &delta, 0.5).unwrap();
    println!("Algorithm 17 (budget 50%)");
    println!(
        "  threshold Δ > {:.4} (W > {:.3})   P(d) = {:.3}",
        algorithm_17.thresholds[0],
        3.0 * algorithm_17.thresholds[0],
        algorithm_17.rate
    );
    println!(
        "  P(d | male) = {:.3}   P(d | female) = {:.3}   disparity {:+.3}",
        algorithm_17.rates[0],
        algorithm_17.rates[1],
        algorithm_17.disparity()
    );
    assert!((algorithm_17.thresholds[0] - 1.0 / 6.0).abs() < 0.005);
    assert!((algorithm_17.disparity() + 0.5).abs() < 0.01, "book: −50%");

    // Ex. 6.32: decompose the disparity. The policy reads only severity,
    // so it is entirely indirect.
    let with_d = data.clone().with_column("d", algorithm_17.column()).unwrap();
    let sfm = Sfm::new("sex", Vec::<String>::new(), ["severity"], "d");
    let measures = estimate(&with_d, &sfm, "male", "female").unwrap();
    println!(
        "  P(d|x1) − P(d|x0) = {:+.3} = DE {:+.3} + IE {:+.3} − SE {:+.3}",
        measures.tv, measures.de_sym, measures.ie_sym, measures.se
    );
    // Not exactly zero: the sample threshold (W > 0.499…) falls just inside
    // the [0.4, 0.5) severity bin, so within that bin the decision is not
    // constant.
    assert!(measures.de_sym.abs() < 0.005 && measures.se == 0.0);
    assert!((measures.ie_sym + 0.5).abs() < 0.01, "book: 0% + −50% + 0%");

    // Algorithm 18 with a maximum disparity of 20% (Ex. 6.35).
    let algorithm_18 = utilitarian_benefit_fairness(&data, "sex", "male", "female", &delta, 0.5, 0.2).unwrap();
    println!("\nAlgorithm 18 (budget 50%, M = 20%)");
    println!(
        "  δ(male) = {:.3}   δ(female) = {:.3}   (book: 0.21, 0.12)",
        algorithm_18.thresholds[0], algorithm_18.thresholds[1]
    );
    println!(
        "  P(d | male) = {:.3}   P(d | female) = {:.3}   P(d) = {:.3}   (book: 60%, 40%, 50%)",
        algorithm_18.rates[0], algorithm_18.rates[1], algorithm_18.rate
    );
    println!(
        "  E[Δ·d]: {:.4} vs {:.4} under Algorithm 17",
        algorithm_18.expected_benefit, algorithm_17.expected_benefit
    );
    assert!((algorithm_18.thresholds[0] - 0.21).abs() < 0.01 && (algorithm_18.thresholds[1] - 0.12).abs() < 0.01);
    assert!((algorithm_18.rates[0] - 0.6).abs() < 0.01 && (algorithm_18.rates[1] - 0.4).abs() < 0.01);
    assert!((algorithm_18.disparity().abs() - 0.2).abs() < 1e-6);
    assert!(algorithm_18.expected_benefit <= algorithm_17.expected_benefit);

    // The benefit estimated from the randomised historical decisions gives
    // nearly the same allocation (it only sees severity in tenths).
    let est = estimate_benefit(
        &data,
        &Sfm::new("sex", Vec::<String>::new(), ["severity"], "alive"),
        "d_hist",
        "0",
        "1",
    )
    .unwrap();
    let algorithm_17_estimated = benefit_fairness(&data, "sex", "male", "female", &est, 0.5).unwrap();
    println!(
        "\nWith Δ estimated from historical decisions: P(d|male) = {:.3}, P(d|female) = {:.3}",
        algorithm_17_estimated.rates[0], algorithm_17_estimated.rates[1]
    );
    assert!((algorithm_17_estimated.disparity() - algorithm_17.disparity()).abs() < 0.05);

    // Ex. 6.34, Causal Benefit Fairness: the course helps men more
    // (Δ = β + αX) purely through societal bias. Removing the X-specific term
    // from the benefit before Algorithm 17 equalises the allocation.
    let (alpha, beta) = (0.1, 0.2);
    let mut rows = Vec::new();
    let mut biased = Vec::new();
    let mut fair = Vec::new();
    for person in 0..10_000 {
        let male = person % 2 == 1;
        rows.push([if male { "male" } else { "female" }]);
        biased.push(beta + alpha * f64::from(u8::from(male)));
        fair.push(beta);
    }
    let staff = Dataset::from_records(["sex"], rows).unwrap();
    let biased_policy = benefit_fairness(&staff, "sex", "female", "male", &biased, 0.3).unwrap();
    let fair_policy = benefit_fairness(&staff, "sex", "female", "male", &fair, 0.3).unwrap();
    println!("\nEx. 6.34 (budget 30%)");
    println!(
        "  benefit β + αX:   P(d | female) = {:.2}, P(d | male) = {:.2}",
        biased_policy.rates[0], biased_policy.rates[1]
    );
    println!(
        "  fair benefit β:   P(d | female) = {:.2}, P(d | male) = {:.2}  (boundary p = {:.2})",
        fair_policy.rates[0], fair_policy.rates[1], fair_policy.boundary_probability[0]
    );
    assert!((biased_policy.rates[1] - 0.6).abs() < 1e-9 && biased_policy.rates[0] == 0.0);
    assert!((fair_policy.rates[0] - 0.3).abs() < 1e-9 && (fair_policy.rates[1] - 0.3).abs() < 1e-9);

    // Prop. 6.1.40 for a patient with severity 0.75: m1 = 1/2 + 2w/15,
    // m0 = 1/2 − w/5. Monotonicity holds in this SCM, so the true complier
    // share is the lower bound m1 − m0 = Δ = w/3.
    let severity = 0.75;
    let bounds = canonical_type_bounds(0.5 + 2.0 * severity / 15.0, 0.5 - severity / 5.0);
    println!("\nCanonical types at w = 0.75: compliers in [{:.3}, {:.3}], defiers in [{:.3}, {:.3}]",
        bounds.complier.0, bounds.complier.1, bounds.defier.0, bounds.defier.1);
    assert!((bounds.complier.0 - severity / 3.0).abs() < 1e-12 && bounds.defier.0 == 0.0);
}
