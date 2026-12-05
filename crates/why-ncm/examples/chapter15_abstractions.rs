//! Chapter 15: causal abstractions.
//!
//! Walks through the chapter, asserting each result:
//!
//! 1. Q-τ consistency (Ex. 15.5): a high-level model can match `M_L` on
//!    layer 1 and miss on layer 2. The abstract invariance condition decides
//!    whether a clustering can work at all (Exs. 15.6-15.7), and Algorithm 51
//!    builds `M_H` when it holds (Ex. 15.8).
//! 2. Abstract identification (Exs. 15.9-15.10): the same query is τ-ID or
//!    not depending on the clusters, decided by C-INFER on the C-DAG
//!    (Thm 15.3.2) and by Algorithm 52 with NCMs (Corol. 15.3.3).
//! 3. The nutrition study (Sec. 15.5.1): the effect of an unhealthy dish on
//!    being overweight, identified by the front door of the C-DAG and
//!    estimated from sampled low-level data.
//!
//! The book's companion Python has no chapter 15 code; the numbers are the
//! book's. Run with `cargo run -p why-ncm --example chapter15_abstractions`.

use why_data::abstraction::{
    Abstraction, HighLevel, Term, abstract_estimate, abstract_identify, abstract_invariance,
    construct, layer_consistency, low_level, q_consistency,
};
use why_data::fairness::Dataset;
use why_data::graph::cinfer::Input;
use why_data::graph::cinfer::counterfactual::CtfQuery;
use why_data::graph::dseparation::Admg;
use why_data::scm::{Dist, Model, expr};
use why_ncm::{Experiment, NcmConfig, Objective, neural_abstract_id};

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

/// `M_L` of Ex. 15.5, a cancer drug given in two doses. The book's A and B
/// are taking the `FirstDose` and the `SecondDose`, Y is `Recovery` and R a
/// `Wealth`y background; `UWealth` is its U_RY, shared with `Recovery`.
fn drug() -> Model {
    let var = expr::var;
    Model::new(
        [
            ("Wealth".to_string(), var("UWealth")),
            ("FirstDose".to_string(), expr::xor(var("Wealth"), var("UFirstDose"))),
            (
                "SecondDose".to_string(),
                expr::xor(expr::and([var("Wealth"), var("FirstDose")]), var("USecondDose")),
            ),
            (
                "Recovery".to_string(),
                expr::xor(expr::and([var("FirstDose"), var("SecondDose"), var("UWealth")]), var("URecovery")),
            ),
        ],
        [
            ("UWealth".to_string(), Dist::Bernoulli(0.5)),
            ("UFirstDose".to_string(), Dist::Bernoulli(0.2)),
            ("USecondDose".to_string(), Dist::Bernoulli(0.2)),
            ("URecovery".to_string(), Dist::Bernoulli(0.1)),
        ],
    )
    .unwrap()
}

fn drug_tau(with_wealth: bool) -> Abstraction {
    let both = |values: &[&str]| if values == ["1", "1"] { "1" } else { "0" }.to_string();
    let abstraction = Abstraction::new()
        .cluster("BothDoses", &["FirstDose", "SecondDose"], both)
        .unwrap()
        .keep("Recovery")
        .unwrap();
    if with_wealth { abstraction.keep("Wealth").unwrap() } else { abstraction }
}

fn drug_graph() -> Admg {
    graph(
        &[("Wealth", "FirstDose"), ("Wealth", "SecondDose"), ("FirstDose", "SecondDose"), ("FirstDose", "Recovery"), ("SecondDose", "Recovery")],
        &[("Wealth", "Recovery")],
    )
}

/// `P(V)` of a structural model as a weighted data set.
fn observational(model: &Model, vars: &[&str]) -> Dataset {
    let table = model
        .world(model.observational())
        .probability_table(Some(vars))
        .unwrap();
    let rows: Vec<Vec<String>> = table
        .rows
        .iter()
        .map(|(row, _)| row.iter().map(|value| value.as_int().to_string()).collect())
        .collect();
    let weights = table.rows.iter().map(|(_, probability)| *probability).collect();
    Dataset::from_records(vars.iter().copied(), rows)
        .unwrap()
        .with_weights(weights)
        .unwrap()
}

fn part1() {
    println!("== 1. Q-τ consistency and Algorithm 51 (Exs. 15.5-15.8) ==");
    let var = expr::var;
    let tau = drug_tau(false);
    let mut low = drug();
    // M_H of Eq. 15.33 equates correlation with causation. Its X is the
    // cluster of both doses.
    let mut naive = Model::new(
        [
            ("BothDoses".to_string(), var("UBothDoses")),
            (
                "Recovery".to_string(),
                expr::or([
                    expr::and([expr::not(var("BothDoses")), var("URecovery0")]),
                    expr::and([var("BothDoses"), var("URecovery1")]),
                ]),
            ),
        ],
        [
            ("UBothDoses".to_string(), Dist::Bernoulli(0.34)),
            ("URecovery0".to_string(), Dist::Bernoulli(0.1)),
            ("URecovery1".to_string(), Dist::Bernoulli(0.852941)),
        ],
    )
    .unwrap();
    let layer1 = layer_consistency(&mut low, &mut naive, &tau, 1, 1e-6).unwrap();
    let layer2 = layer_consistency(&mut low, &mut naive, &tau, 2, 1e-6).unwrap();
    let effect = [Term::new(&[("FirstDose", "1"), ("SecondDose", "1")], &[("Recovery", "1")]).unwrap()];
    let (low_effect, high_effect) = q_consistency(&mut low, &mut naive, &tau, &effect).unwrap();
    println!(
        "Eq. 15.33's M_H: L1-τ consistent {}, L2-τ consistent {}; P(Recovery_(FirstDose=1,SecondDose=1) = 1) = {low_effect:.3} vs P(Recovery_(BothDoses=1) = 1) = {high_effect:.3}",
        layer1.holds, layer2.holds
    );
    assert!(layer1.holds && !layer2.holds && close(low_effect, 0.5));

    // Exs. 15.6-15.7: total cholesterol breaks the AIC, the difference not. A
    // poor `Diet` (X) causes `HeartDisease` (Y) through HDL and LDL, clustered
    // into `Cholesterol` (C).
    let mut chol = Model::new(
        [
            ("Diet".to_string(), var("UDiet")),
            ("HDL".to_string(), expr::xor(var("Diet"), var("UHDL"))),
            ("LDL".to_string(), expr::xor(var("Diet"), var("ULDL"))),
            (
                "HeartDisease".to_string(),
                expr::xor(expr::and([var("LDL"), expr::not(var("HDL"))]), var("UHeartDisease")),
            ),
        ],
        [
            ("UDiet".to_string(), Dist::Bernoulli(0.5)),
            ("UHDL".to_string(), Dist::Bernoulli(0.1)),
            ("ULDL".to_string(), Dist::Bernoulli(0.1)),
            ("UHeartDisease".to_string(), Dist::Bernoulli(0.1)),
        ],
    )
    .unwrap();
    for (name, combine) in [
        (
            "TC = HDL + LDL",
            (|hdl: i32, ldl: i32| hdl + ldl) as fn(i32, i32) -> i32,
        ),
        ("Z = LDL - HDL", |hdl, ldl| ldl - hdl),
    ] {
        let abstraction = Abstraction::new()
            .keep("Diet")
            .unwrap()
            .cluster("Cholesterol", &["HDL", "LDL"], move |values| {
                combine(values[0].parse().unwrap(), values[1].parse().unwrap()).to_string()
            })
            .unwrap()
            .keep("HeartDisease")
            .unwrap();
        match abstract_invariance(&mut chol, &abstraction).unwrap() {
            Some(violation) => println!("{name}: the AIC fails ({violation})"),
            None => {
                let mut high = construct(chol.clone(), abstraction.clone()).unwrap();
                let consistency = layer_consistency(&mut chol, &mut high, &abstraction, 3, 1e-12).unwrap();
                println!(
                    "{name}: the AIC holds; Algorithm 51's M_H is L3-τ consistent: {}",
                    consistency.holds
                );
                assert!(consistency.holds);
            }
        }
    }

    // Ex. 15.8.
    let mut built = construct(drug(), tau.clone()).unwrap();
    let joint = built
        .joint(&tau, &[vec![("BothDoses".into(), "1".into())]])
        .unwrap();
    let probability: f64 = joint
        .iter()
        .filter(|(key, _)| key[1] == "1")
        .map(|(_, probability)| probability)
        .sum();
    println!("Algorithm 51 on Ex. 15.5: P(Recovery_(BothDoses=1) = 1) = {probability:.3} (Eq. 15.65)");
    assert!(close(probability, 0.5));
}

fn part2() {
    println!("\n== 2. Abstract identification (Exs. 15.9-15.10) ==");
    let low_data = observational(&drug(), &["Wealth", "FirstDose", "SecondDose", "Recovery"]);
    let diagram = drug_graph();
    for with_wealth in [false, true] {
        let tau = drug_tau(with_wealth);
        let cdag = tau.cdag(&diagram).unwrap();
        let query = CtfQuery::parse(&cdag, "P(recovery_bothdoses)").unwrap();
        let name = if with_wealth {
            "C = {BothDoses, Recovery, Wealth}"
        } else {
            "C = {BothDoses, Recovery}"
        };
        let symbolic = abstract_identify(&diagram, &tau, &query, &[Input::observational()]);
        let objective = Objective::new(query.clone(), &[("BothDoses", "1"), ("Recovery", "1")]).unwrap();
        let config = NcmConfig {
            epochs: if with_wealth { 3000 } else { 1000 },
            ..NcmConfig::default()
        };
        let neural = neural_abstract_id(
            &diagram,
            &tau,
            &objective,
            &[Experiment::observational(low_data.clone())],
            &config,
        )
        .unwrap();
        match symbolic {
            Ok(identified) => {
                let probability =
                    abstract_estimate(&diagram, &tau, &query, &[("BothDoses", "1"), ("Recovery", "1")], &low_data).unwrap();
                println!(
                    "{name}: τ-ID, P(Recovery_(BothDoses=1) = 1) = {} = {probability:.3}; Algorithm 52: [{:.3}, {:.3}]",
                    identified.estimand, neural.min, neural.max
                );
                assert!(close(probability, 0.5) && neural.identifiable);
            }
            Err(_) => {
                println!(
                    "{name}: not τ-ID (C-INFER); Algorithm 52's models span [{:.3}, {:.3}], where M1 and M2 give 0.95 and 0.29",
                    neural.min, neural.max
                );
                assert!(!neural.identifiable);
            }
        }
    }
}

/// Draws from a uniform on [0, 1), SplitMix64.
struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut mixed = self.0;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (mixed ^ (mixed >> 31)) as f64 / u64::MAX as f64
    }
}

fn part3() {
    println!("\n== 3. The nutrition study (Sec. 15.5.1) ==");
    let var = expr::var;
    let int = expr::int;
    let uniform = |states: usize| Dist::Categorical(vec![1.0 / states as f64; states]);
    let unhealthy = || expr::ge(var("Dish"), int(4));
    let calories = || {
        expr::add(
            expr::add(expr::mul(int(4), var("Carbs")), expr::mul(int(9), var("Fat"))),
            expr::mul(int(4), var("Protein")),
        )
    };
    // Ex. 15.3's variables: the `Restaurant` (R), the `Dish` (D), its `Carbs`
    // (C), `Fat` (F) and `Protein` (P), and the patron's `Bmi` (B). The
    // abstraction's DH, Z and BH are `Unhealthy`, high `Calories` and
    // `Overweight`; `UPreference` (U_H) decides how often a dish is unhealthy.
    // Four restaurants shape both the dish and the patron's BMI. Dishes
    // 4-7 are unhealthy and richer in carbohydrates and fat; BMI reads the
    // calories only through whether they reach 58.
    let mut low = Model::new(
        [
            ("Restaurant".to_string(), var("URestaurant")),
            (
                "Dish".to_string(),
                expr::add(
                    var("UDish"),
                    expr::mul(
                        int(4),
                        expr::lt(var("UPreference"), expr::add(int(2), expr::mul(int(2), var("Restaurant")))),
                    ),
                ),
            ),
            (
                "Carbs".to_string(),
                expr::add(expr::add(int(2), expr::mul(int(3), unhealthy())), var("UCarbs")),
            ),
            (
                "Fat".to_string(),
                expr::add(expr::add(int(1), expr::mul(int(2), unhealthy())), var("UFat")),
            ),
            ("Protein".to_string(), expr::add(int(2), var("UProtein"))),
            (
                "Bmi".to_string(),
                expr::add(
                    expr::add(int(20), expr::mul(int(3), expr::ge(calories(), int(58)))),
                    expr::add(var("Restaurant"), var("UBmi")),
                ),
            ),
        ],
        [
            ("URestaurant".to_string(), uniform(4)),
            ("UPreference".to_string(), uniform(10)),
            ("UDish".to_string(), uniform(4)),
            ("UCarbs".to_string(), uniform(4)),
            ("UFat".to_string(), uniform(2)),
            ("UProtein".to_string(), uniform(5)),
            ("UBmi".to_string(), uniform(3)),
        ],
    )
    .unwrap();
    let diagram = graph(
        &[
            ("Restaurant", "Dish"),
            ("Restaurant", "Bmi"),
            ("Dish", "Carbs"),
            ("Dish", "Fat"),
            ("Dish", "Protein"),
            ("Carbs", "Bmi"),
            ("Fat", "Bmi"),
            ("Protein", "Bmi"),
        ],
        &[],
    );
    let tau = Abstraction::new()
        .cluster("Unhealthy", &["Dish"], |values| {
            u8::from(values[0].parse::<i64>().unwrap() >= 4).to_string()
        })
        .unwrap()
        .cluster("Calories", &["Carbs", "Fat", "Protein"], |values| {
            let amounts: Vec<i64> = values.iter().map(|text| text.parse().unwrap()).collect();
            u8::from(4 * amounts[0] + 9 * amounts[1] + 4 * amounts[2] >= 58).to_string()
        })
        .unwrap()
        .cluster("Overweight", &["Bmi"], |values| {
            u8::from(values[0].parse::<i64>().unwrap() >= 25).to_string()
        })
        .unwrap();
    let cdag = tau.cdag(&diagram).unwrap();

    // The truth, P(Overweight_(Dish=4) = 1), from the low-level model.
    let truth = low_level(&mut low, &tau, &[Term::new(&[("Dish", "4")], &[("Overweight", "1")]).unwrap()]).unwrap();
    // 5000 sampled patrons.
    let mut rng = Rng(15);
    let vars = ["Restaurant", "Dish", "Carbs", "Fat", "Protein", "Bmi"];
    let rows: Vec<Vec<String>> = low
        .world(low.observational())
        .sample(5000, || rng.unit())
        .unwrap()
        .into_iter()
        .map(|row| row.iter().map(|value| value.as_int().to_string()).collect())
        .collect();
    let all = low.world(low.observational()).world().variables().to_vec();
    let positions: Vec<usize> = vars
        .iter()
        .map(|variable| all.iter().position(|name| name == variable).unwrap())
        .collect();
    let rows: Vec<Vec<String>> = rows
        .into_iter()
        .map(|row| positions.iter().map(|&index| row[index].clone()).collect())
        .collect();
    // The restaurant is not recorded in the study's data.
    let data = Dataset::from_records(vars, rows).unwrap();

    let query = CtfQuery::parse(&cdag, "P(overweight_{unhealthy})").unwrap();
    let values = [("Unhealthy", "1"), ("Overweight", "1")];
    let front_door = abstract_estimate(&diagram, &tau, &query, &values, &data).unwrap();
    let high = tau.transform(&data).unwrap();
    let count = |predicate: &dyn Fn(usize) -> bool| (0..high.len()).filter(|&row_index| predicate(row_index)).count() as f64;
    let naive = count(&|row_index| high.value("Unhealthy", row_index) == Some("1") && high.value("Overweight", row_index) == Some("1"))
        / count(&|row_index| high.value("Unhealthy", row_index) == Some("1"));
    let objective = Objective::new(query, &values).unwrap();
    let neural = neural_abstract_id(
        &diagram,
        &tau,
        &objective,
        &[Experiment::observational(data)],
        &NcmConfig {
            epochs: 3000,
            ..NcmConfig::default()
        },
    )
    .unwrap();
    println!("C-DAG over Unhealthy, Calories, Overweight: the front door (Restaurant is projected into Unhealthy <-> Overweight)");
    println!(
        "P(Overweight_(Unhealthy=1) = 1): truth {truth:.3}; front door on τ(data) {front_door:.3}; Algorithm 52 [{:.3}, {:.3}] (τ-ID: {}); naive P(Overweight = 1 | Unhealthy = 1) = {naive:.3}",
        neural.min, neural.max, neural.identifiable
    );
    assert!((front_door - truth).abs() < 0.03);
    assert!(neural.identifiable && (neural.estimate.unwrap() - truth).abs() < 0.05);
    assert!((naive - truth).abs() > 0.05);
}

fn main() {
    part1();
    part2();
    part3();
}
