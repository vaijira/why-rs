//! Chapter 8: reinforcement learning through causal lenses.
//!
//! Ports the worked examples of Sec. 8.1–8.2 and checks the numbers the book
//! reports. It covers the DTR planning, IPW and DP of Ex. 8.6, 8.16 and 8.17,
//! the failure of NUC in Ex. 8.18, and the sequential back-door without NUC
//! of Ex. 8.23–8.25. It ends with a smaller run of Experiments 8.1 and 8.2
//! (RCT vs UCB). There is no companion notebook for this chapter.
//!
//! Run with `cargo run -p why-data --example chapter8_crl`.

use why_data::crl::{
    Rollout,
    Assumptions, Cdm, Dataset, Deterministic, PolicySpace, Rct, Regime, Reward, State, Task, Ucb,
    dp, ipw, optimize, rct_optimal_trials, rct_regret_bound, sequential_backdoor,
    ucb_regret_bound,
};
use why_data::scm::{Dist, Model, expr};

fn check(label: &str, got: f64, want: f64, tol: f64) {
    println!("  {label:<44} {got:.4}   (book: {want})");
    assert!((got - want).abs() <= tol, "{label}: {got} vs {want}");
}

fn sigma(logit: f64) -> f64 {
    1.0 / (1.0 + (-logit).exp())
}

/// The exact P(S1, X1, S2, X2, Y) of the DTR in Eq. 8.2 with α = 0
/// (Table 8.5). Ex. 8.1 gives the variables their meaning: the patient's
/// `Condition` (S1), the `InitialTreatment` (X1), whether they are a
/// `Responder` (S2), the `SecondaryTreatment` (X2) and days of `Abstinence` (Y). Y's extra logistic noise U5 (Eq. 8.80) makes
/// P(Y = 1 | k) = ∫₀¹ σ(3u − 3k) du.
fn dtr_table() -> Dataset {
    let p_y = |score: f64| ((1.0 + (3.0 - 3.0 * score).exp()).ln() - (1.0 + (-3.0 * score).exp()).ln()) / 3.0;
    let bern = |probability: f64, value: u8| if value == 1 { probability } else { 1.0 - probability };
    let mut records = Vec::new();
    let mut weights = Vec::new();
    for bits in 0..32u8 {
        let [state_1, action_1, state_2, action_2, outcome] = [4, 3, 2, 1, 0].map(|bit| (bits >> bit) & 1);
        let as_f64 = |value: u8| f64::from(value);
        let score = as_f64(state_1) + as_f64(action_1) + as_f64(state_1) * as_f64(action_1) - as_f64(action_2) + as_f64(state_2) * as_f64(action_2) - as_f64(action_1) * as_f64(action_2);
        weights.push(
            0.5 * bern(sigma(3.0 * as_f64(state_1)), action_1)
                * bern(sigma(0.1 + 0.1 * as_f64(state_1) + 0.1 * as_f64(action_1)), state_2)
                * bern(sigma(3.0 * as_f64(state_2)), action_2)
                * bern(p_y(score), outcome),
        );
        records.push([state_1, action_1, state_2, action_2, outcome].map(|value| value.to_string()));
    }
    Dataset::from_records(["Condition", "InitialTreatment", "Responder", "SecondaryTreatment", "Abstinence"], records)
        .unwrap()
        .with_weights(weights)
        .unwrap()
}

fn main() {
    let abstinence = Reward::total(["Abstinence"]);
    let full = PolicySpace::new([("InitialTreatment", &["Condition"][..]), ("SecondaryTreatment", &["Condition", "InitialTreatment", "Responder"])]).unwrap();

    println!("Ex. 8.6: planning in the DTR, Π = {full}");
    let data = dtr_table();
    let plan = optimize(&data, &full, &abstinence).unwrap();
    println!("{}\n", plan.q[0]);
    println!("{}\n", plan.q[1]);
    println!("π* =\n{}\n", plan.policy);
    // Exactly 0.67574; the book sums its rounded Q-values.
    check("E_π*[Abstinence]", plan.value, 0.6758, 1e-4);

    println!("\nEx. 8.16–8.17: evaluating π = (InitialTreatment ← 0, SecondaryTreatment ← 1) off-policy");
    let policy = Deterministic(|action: &str, _: &State<'_>| if action == "InitialTreatment" { "0" } else { "1" }.to_string());
    check("IPW (Thm 8.2.1)", ipw(&data, &full, &abstinence, &policy).unwrap(), 0.6757, 1e-4);
    check("DP (Thm 8.2.2)", dp(&data, &full, &abstinence, &policy).unwrap().value, 0.6757, 1e-4);

    let reward = Reward::total(["Y"]);
    println!("\nEx. 8.18: the confounded bandit X ← U < 0.8, Y ← U < 0.4 − 0.1·X");
    let bandit = Model::new(
        [
            ("X".to_string(), expr::lt(expr::var("U"), expr::int(8))),
            (
                "Y".to_string(),
                expr::lt(expr::var("U"), expr::sub(expr::int(4), expr::var("X"))),
            ),
        ],
        [("U".to_string(), Dist::Categorical(vec![0.1; 10]))],
    )
    .unwrap();
    let mut mab = Cdm::new(bandit, PolicySpace::bandit("X"), reward.clone()).unwrap();
    for violation in mab.nuc().unwrap().violations {
        println!("  NUC fails: {violation}");
    }
    let arm0 = Deterministic(|_: &str, _: &State<'_>| "0".to_string());
    let obs = mab.observational_data().unwrap();
    check("IPW E_{X←0}[Y] from P(X, Y)", ipw(&obs, mab.space(), &reward, &arm0).unwrap(), 0.0, 1e-12);
    check("true E_{X←0}[Y]", mab.evaluate(&arm0).unwrap(), 0.4, 1e-12);
    let exp = mab.interventional_data(&mab.uniform()).unwrap();
    check(
        "IPW E_{X←0}[Y] from P_UNIF(X, Y) (Lem. 8.2.3)",
        ipw(&exp, mab.space(), &reward, &arm0).unwrap(),
        0.4,
        1e-12,
    );

    println!("\nEx. 8.23–8.25: sequential back-door without NUC");
    // Eq. 8.119 prints Y ← S1 ⊕ X1 ⊕ U3; Tables 8.7–8.8 need S1 ⊕ X2 ⊕ U3.
    let rare = || Dist::Bernoulli(0.1);
    let fair = || Dist::Bernoulli(0.5);
    let var = expr::var;
    let model = Model::new(
        [
            ("S1".to_string(), var("U1")),
            ("X1".to_string(), expr::xor(var("U1"), var("U4"))),
            ("S2".to_string(), expr::xor(expr::xor(var("S1"), var("X1")), var("U2"))),
            ("X2".to_string(), expr::xor(var("U2"), var("U5"))),
            ("Y".to_string(), expr::xor(expr::xor(var("S1"), var("X2")), var("U3"))),
        ],
        [
            ("U1".to_string(), rare()),
            ("U2".to_string(), rare()),
            ("U3".to_string(), rare()),
            ("U4".to_string(), fair()),
            ("U5".to_string(), fair()),
        ],
    )
    .unwrap();
    let space = PolicySpace::new([("X1", &["S1"][..]), ("X2", &["S1"])]).unwrap();
    let mut cdm = Cdm::new(model, space.clone(), reward.clone()).unwrap();
    for violation in cdm.nuc().unwrap().violations {
        println!("  NUC fails: {violation}");
    }
    let report = sequential_backdoor(&cdm.diagram(), &space, &["Y"]).unwrap();
    for stage in &report.stages {
        println!(
            "  ({} ⊥ Y | {{{}}}) in G_(X̲, π…): {}",
            stage.action,
            stage.conditioning.join(", "),
            stage.holds
        );
    }
    assert!(report.holds());
    let policy = Deterministic(|action: &str, state: &State<'_>| match action {
        "X1" => state["S1"].to_string(),
        _ => if &state["S1"] == "1" { "0" } else { "1" }.to_string(),
    });
    let obs = cdm.observational_data().unwrap();
    check("E_π[Y] in M*", cdm.evaluate(&policy).unwrap(), 0.9, 1e-12);
    check("IPW from P(V)", ipw(&obs, &space, &reward, &policy).unwrap(), 0.9, 1e-12);
    check("DP from P(V)", dp(&obs, &space, &reward, &policy).unwrap().value, 0.9, 1e-12);

    let task = Task::new(Regime::See, Assumptions::Diagram(cdm.diagram()), space, reward.clone());
    let learned = task.run(&mut cdm, Rollout { episodes: 20_000, seed: 1 }).unwrap();
    println!(
        "  Algorithm 19 from 20 000 observations, justified by {}:",
        learned.justification
    );
    println!("{}", learned.plan.policy);
    check("  its estimated value", learned.plan.value, 0.9, 0.02);

    println!("\nExperiments 8.1–8.2, smaller: RCT vs UCB, Δ = 0.1, T = 5000, 20 runs");
    let horizon = 5000;
    let runs = 20;
    let arms = [("0", 0.4), ("1", 0.3)];
    let gaps = [0.0, 0.1];
    let n_star = rct_optimal_trials(0.1, horizon);
    println!("  Eq. 8.101: N* = {n_star} (natural log; the book's 878 uses log₁₀)");
    for trial_count in [100, 300, 500, 900] {
        let mut regret = 0.0;
        for seed in 0..runs {
            let run = Rct { trials: trial_count }
                .run(&mut mab, &PolicySpace::bandit("X"), &reward, Rollout { episodes: horizon, seed })
                .unwrap();
            regret += run.pseudo_regret(&arms).unwrap()[horizon - 1];
        }
        println!(
            "  RCT N = {trial_count:>3}: mean regret {:>6.1}   (Thm 8.2.4 bound {:.1})",
            regret / runs as f64,
            rct_regret_bound(&gaps, trial_count, horizon)
        );
    }
    let mut regret = 0.0;
    for seed in 0..runs {
        regret += Ucb.run(&mut mab, "X", &reward, Rollout { episodes: horizon, seed }).unwrap().pseudo_regret(&arms).unwrap()[horizon - 1];
    }
    let regret = regret / runs as f64;
    println!(
        "  UCB:        mean regret {regret:>6.1}   (Thm 8.2.5 bound {:.1})",
        ucb_regret_bound(&gaps, horizon)
    );
    assert!(regret < ucb_regret_bound(&gaps, horizon));
}
