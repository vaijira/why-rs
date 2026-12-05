//! Chapter 9: causal reinforcement learning tasks.
//!
//! Walks through the four CRL tasks and causal game theory, checking the
//! numbers the book reports:
//!
//! 1. Causal offline-to-online learning (Sec. 9.2): natural bounds
//!    (Table 9.2), UCB+ against UCB and UCB− (Experiments 9.1–9.2), and the
//!    sequential bounds of Table 9.3.
//! 2. Where to intervene (Sec. 9.3): Ex. 9.5's POMISes.
//! 3. Counterfactual decision-making (Sec. 9.4): the greedy casino
//!    (Tables 9.6–9.7, Ex. 9.12), Ctf-UCB against UCB (Experiment 9.7), and
//!    the inventory MDP of Ex. 9.15.
//! 4. Causal imitation learning (Sec. 9.5): behavioural cloning with and
//!    without confounding (Exs. 9.18–9.20) and causal MWAL (Ex. 9.24).
//! 5. Causal game theory (Sec. 9.6): the causal prisoner's dilemma
//!    (Fig. 9.36, Table 9.15) and its causal Nash equilibrium.
//!
//! The book's companion Python has no chapter 9 code.
//!
//! Run with `cargo run -p why-data --example chapter9_crl`.

use why_data::crl::{
    Rollout,
    ActionSpace, Cdm, CausalGame, CtfBandit, CtfMdp, CtfUcb, Dataset, Environment, PolicySpace,
    Reward, StageVars, Ucb, UcbPlus, UcbTransfer, behavioral_cloning,
    causal_bounds, causal_mwal, diagram, ett, imitation_backdoor, natural_bounds, optimize, pomis,
};
use rssn::symbolic::core::Expr;
use why_data::scm::{Dist, Model, expr};

fn check(label: &str, got: f64, want: f64, tol: f64) {
    println!("  {label:<52} {got:.4}   (book: {want})");
    assert!((got - want).abs() <= tol, "{label}: {got} vs {want}");
}

fn model(equations: Vec<(&str, Expr)>, noises: Vec<(&str, Dist)>) -> Model {
    Model::new(
        equations.into_iter().map(|(name, equation)| (name.to_string(), equation)),
        noises.into_iter().map(|(name, distribution)| (name.to_string(), distribution)),
    )
    .unwrap()
}

fn sigma(logit: f64) -> f64 {
    1.0 / (1.0 + (-logit).exp())
}

/// The exact P(S1, X1, S2, X2, Y) of the DTR of Eq. 8.2 with confounding
/// α₁, α₂, integrating U ~ Unif(0, 1) by Simpson's rule. The variables are
/// named as in Ex. 8.1: `Condition` (S1), `InitialTreatment` (X1),
/// `Responder` (S2), `SecondaryTreatment` (X2) and `Abstinence` (Y).
fn dtr_table(alpha1: f64, alpha2: f64) -> Dataset {
    let bern = |probability: f64, value: u8| if value == 1 { probability } else { 1.0 - probability };
    let steps = 2000;
    let mut records = Vec::new();
    let mut weights = Vec::new();
    for bits in 0..32u8 {
        let [state_1, action_1, state_2, action_2, outcome] = [4, 3, 2, 1, 0].map(|bit| (bits >> bit) & 1);
        let as_f64 = |value: u8| f64::from(value);
        let score = as_f64(state_1) + as_f64(action_1) + as_f64(state_1) * as_f64(action_1) - as_f64(action_2) + as_f64(state_2) * as_f64(action_2) - as_f64(action_1) * as_f64(action_2);
        let integrand = |confounder: f64| {
            bern(sigma(3.0 * as_f64(state_1) + alpha1 * confounder), action_1)
                * bern(sigma(3.0 * as_f64(state_2) + alpha2 * confounder), action_2)
                * bern(sigma(3.0 * confounder - 3.0 * score), outcome)
        };
        let step = 1.0 / steps as f64;
        let mut integral = integrand(0.0) + integrand(1.0);
        for step_index in 1..steps {
            integral += if step_index % 2 == 1 { 4.0 } else { 2.0 } * integrand(step_index as f64 * step);
        }
        integral *= step / 3.0;
        weights.push(0.5 * bern(sigma(0.1 + 0.1 * as_f64(state_1) + 0.1 * as_f64(action_1)), state_2) * integral);
        records.push([state_1, action_1, state_2, action_2, outcome].map(|value| value.to_string()));
    }
    Dataset::from_records(["Condition", "InitialTreatment", "Responder", "SecondaryTreatment", "Abstinence"], records)
        .unwrap()
        .with_weights(weights)
        .unwrap()
}

fn task1() {
    println!("\n=== Task 1: causal offline-to-online learning (Sec. 9.2) ===");
    let reward = Reward::total(["Recovery"]);
    // Ex. 7.1 in tenths: X ← U < 8, Y ← U < 4 − dX, where X is the
    // `Treatment` and Y the patient's `Recovery`.
    let mab = |delta_tenths: i64| {
        let scm = model(
            vec![
                ("Treatment", expr::lt(expr::var("U"), expr::int(8))),
                (
                    "Recovery",
                    expr::lt(expr::var("U"), expr::sub(expr::int(4), expr::mul(expr::int(delta_tenths), expr::var("Treatment")))),
                ),
            ],
            vec![("U", Dist::Categorical(vec![0.1; 10]))],
        );
        Cdm::new(scm, PolicySpace::bandit("Treatment"), reward.clone()).unwrap()
    };

    println!("Table 9.2 (Δ = 0.1): natural bounds from P(Treatment, Recovery)");
    let cdm = mab(1);
    let table_bounds = natural_bounds(&cdm.observational_data().unwrap(), "Treatment", &reward).unwrap();
    check("r_0 = E[Y|0]P(0) + 1 − P(0)", table_bounds[0].upper, 0.8, 1e-9);
    check("l_1 = E[Y|1]P(1) = 0.4 − Δ", table_bounds[1].lower, 0.3, 1e-9);
    check("r_1 = 0.6 − Δ", table_bounds[1].upper, 0.5, 1e-9);

    println!("Experiments 9.1–9.2: cumulative regret after 3000 episodes, 5000 observations");
    for delta_tenths in [3, 1] {
        let mut env = mab(delta_tenths);
        let mut rng = 7u64;
        let mut unit = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 11) as f64 / (1u64 << 53) as f64
        };
        let rows: Vec<Vec<String>> = (0..5000).map(|_| env.observe(&mut unit).unwrap()).collect();
        let obs = Dataset::from_records(env.variables(), rows).unwrap();
        let bounds = natural_bounds(&obs, "Treatment", &reward).unwrap();
        let arms = [("0", 0.4), ("1", 0.4 - delta_tenths as f64 / 10.0)];
        let mut total = [0.0; 3];
        for seed in 0..10 {
            let runs = [
                Ucb.run(&mut env, "Treatment", &reward, Rollout { episodes: 3000, seed }).unwrap(),
                UcbPlus { bounds: bounds.clone() }.run(&mut env, "Treatment", &reward, Rollout { episodes: 3000, seed }).unwrap(),
                UcbTransfer { observational: obs.clone() }.run(&mut env, "Treatment", &reward, Rollout { episodes: 3000, seed }).unwrap(),
            ];
            for (sum, run) in total.iter_mut().zip(&runs) {
                *sum += run.pseudo_regret(&arms).unwrap().last().unwrap() / 10.0;
            }
        }
        println!(
            "  Δ = 0.{delta_tenths}: UCB {:7.2}   UCB+ {:7.2}   UCB− {:7.2}",
            total[0], total[1], total[2]
        );
        if delta_tenths == 3 {
            assert!(total[1] * 5.0 < total[0]);
        }
    }

    // The labels use Table 9.3's letters; `dtr_table` maps them to names.
    println!("Table 9.3 (α₁ = 3, α₂ = −3): sequential causal bounds");
    let space = PolicySpace::new([("InitialTreatment", &["Condition"][..]), ("SecondaryTreatment", &["Condition", "InitialTreatment", "Responder"])]).unwrap();
    let abstinence = Reward::total(["Abstinence"]);
    let bounds = causal_bounds(&dtr_table(3.0, -3.0), &space, &abstinence).unwrap();
    let transition = bounds.transition(1, &["0", "1", "0"]).unwrap();
    check("l for P_{X1=1}(S2=0 | S1=0)", transition.lower, 0.3534, 5e-5);
    check("r for P_{X1=1}(S2=0 | S1=0)", transition.upper, 0.5683, 5e-5);
    let reward_bounds = bounds.reward(&["1", "1", "0", "0"]).unwrap();
    check("r for E_{X1=1,X2=0}[Y | S1=1, S2=0]", reward_bounds.upper, 0.2417, 5e-5);
    let plan = optimize(&dtr_table(0.0, 0.0), &space, &abstinence).unwrap();
    let policy_range = bounds.policy_bounds(&plan.policy).unwrap();
    println!(
        "  optimal value {:.4} lies in its bounds [{:.4}, {:.4}]",
        plan.value, policy_range.lower, policy_range.upper
    );
    assert!(policy_range.contains(plan.value, 1e-9));
}

fn task2() {
    println!("\n=== Task 2: where to intervene (Sec. 9.3) ===");
    // Ex. 9.5: X1 ← U1, X2 ← X1 ⊕ U2, Y ← X2 ⊕ U2.
    let scm = model(
        vec![
            ("X1", expr::var("U1")),
            ("X2", expr::xor(expr::var("X1"), expr::var("U2"))),
            ("Y", expr::xor(expr::var("X2"), expr::var("U2"))),
        ],
        vec![("U1", Dist::Bernoulli(0.5)), ("U2", Dist::Bernoulli(0.5))],
    );
    let sets = pomis(&diagram(&scm), &["X1", "X2"], "Y").unwrap();
    println!("  POMISes of Fig. 9.8(a): {sets:?} (∅ and {{X1, X2}} are never needed)");
    let reward = Reward::total(["Y"]);
    for (set, want) in [(vec!["X1"], 1.0), (vec!["X2"], 0.5), (vec!["X1", "X2"], 0.5)] {
        let space = PolicySpace::new(set.iter().map(|variable| (*variable, &[] as &[&str]))).unwrap();
        let best = Cdm::new(scm.clone(), space, reward.clone()).unwrap().optimal().unwrap().value;
        check(&format!("max E[Y | do({})]", set.join(", ")), best, want, 1e-12);
    }
}

fn task3() {
    println!("\n=== Task 3: counterfactual decision-making (Sec. 9.4) ===");
    // The greedy casino, Table 9.6a, rates in tenths; X ← UD ⊕ UB (see the
    // crate docs on Eq. 9.98). UD is whether the gambler is drunk, UB whether
    // the machine is blinking.
    let lit = |name: &str, positive: bool| if positive { expr::var(name) } else { expr::not(expr::var(name)) };
    let mut rate = expr::int(0);
    for (bits, tenths) in [(0u8, 1), (1, 5), (2, 5), (3, 1), (4, 4), (5, 2), (6, 2), (7, 4)] {
        let cell = expr::and([lit("UDrunk", bits & 4 != 0), lit("UBlinking", bits & 2 != 0), lit("X", bits & 1 != 0)]);
        rate = expr::add(rate, expr::mul(expr::int(tenths), cell));
    }
    let casino = model(
        vec![
            ("X", expr::xor(expr::var("UDrunk"), expr::var("UBlinking"))),
            ("Y", expr::lt(expr::var("UY"), rate)),
        ],
        vec![
            ("UDrunk", Dist::Bernoulli(0.5)),
            ("UBlinking", Dist::Bernoulli(0.5)),
            ("UY", Dist::Categorical(vec![0.1; 10])),
        ],
    );
    let reward = Reward::total(["Y"]);
    let ett_table = ett(&casino, "X", &reward).unwrap();
    check("E[Y | X = x] (Table 9.6b)", ett_table.observational()[0], 0.15, 1e-12);
    check("E_x[Y] (Table 9.6b)", ett_table.interventional()[0], 0.3, 1e-12);
    check("E[Y_{X←1} | X = 0] (Table 9.7)", ett_table.values[0][1], 0.45, 1e-12);
    check("E_π[Y], π ≜ X ← ¬X′ (Ex. 9.12)", ett_table.optimal().1, 0.45, 1e-12);

    let mut env = CtfBandit::new(casino.clone(), "X", reward.clone()).unwrap();
    let ctf = CtfUcb.run(&mut env, Rollout { episodes: 2000, seed: 1 }).unwrap();
    let ctf_regret = ctf.pseudo_regret(&ett_table).unwrap()[1999];
    let mut cdm = Cdm::new(casino, PolicySpace::bandit("X"), reward.clone()).unwrap();
    let ucb = Ucb.run(&mut cdm, "X", &reward, Rollout { episodes: 2000, seed: 1 }).unwrap();
    let ucb_regret = 0.15 * ucb.actions.len() as f64;
    println!("  Experiment 9.7, 2000 episodes: Ctf-UCB regret {ctf_regret:.1}, UCB {ucb_regret:.1}");
    assert!(ctf_regret < 0.2 * ucb_regret);

    // Eq. 7.4: the inventory MDP of Ex. 7.2, one stage. S is the `Stock`,
    // X the `Purchase`, Y the day's `Profit`, and S2 the next day's stock.
    let stage = model(
        vec![
            ("Stock", expr::var("UStock")),
            ("Purchase", expr::xor(expr::var("Stock"), expr::var("U1"))),
            (
                "Profit",
                expr::xor(expr::xor(expr::var("Stock"), expr::var("Purchase")), expr::xor(expr::var("U1"), expr::var("U3"))),
            ),
            (
                "NextStock",
                expr::xor(expr::or([expr::var("Stock"), expr::var("Purchase")]), expr::xor(expr::var("U1"), expr::var("U2"))),
            ),
        ],
        vec![
            ("UStock", Dist::Bernoulli(0.5)),
            ("U1", Dist::Bernoulli(0.9)),
            ("U2", Dist::Bernoulli(0.1)),
            ("U3", Dist::Bernoulli(0.1)),
        ],
    );
    let mdp = CtfMdp::from_stage_model(
        &stage,
        StageVars {
            state: "Stock",
            action: "Purchase",
            reward: "Profit",
            next_state: "NextStock",
        },
    )
    .unwrap();
    let solution = mdp.value_iteration(0.9, 1e-12).unwrap();
    check("Ex. 9.15: value of π* ≜ Purchase ← ¬Purchase′", solution.value, 9.0, 1e-9);
    let experimental = mdp.experimental_value_iteration(0.9, 1e-12).unwrap();
    check("Ex. 8.5: best experimental policy Purchase ← Stock", experimental.value, 8.2, 1e-9);
    // Table 9.11 prints 1 for Q*(s, x′, x′); the Bellman equation gives 8.2.
    println!("  Q*(s, x′, x′) = {:.4} (Table 9.11 prints 1)", solution.q[0][0][0]);
}

fn task4() {
    println!("\n=== Task 4: causal imitation learning (Sec. 9.5) ===");
    let reward = Reward::total(["Distance"]);
    let space = PolicySpace::bandit("Acceleration");
    // Ex. 9.17: X ← U, Y ← X, P(U = 1) = 0.9, where X is the following car's
    // `Acceleration` and Y its `Distance` to the car in front.
    let clean = model(
        vec![("Acceleration", expr::var("U")), ("Distance", expr::var("Acceleration"))],
        vec![("U", Dist::Bernoulli(0.9))],
    );
    let cdm = Cdm::new(clean, space.clone(), reward.clone()).unwrap();
    let obs = cdm.observational_data().unwrap();
    let cloned = behavioral_cloning(&obs, &space).unwrap();
    check("Ex. 9.18: E_{π_BC}[Distance] = E[Distance]", cdm.evaluate(&cloned).unwrap(), 0.9, 1e-12);
    let identity: &dyn Fn(&[f64]) -> f64 = &|features| features[0];
    let irl = causal_mwal(&obs, &space, &["Distance"], &[identity]).unwrap();
    check("Ex. 9.24: ν* of inverse RL", irl.value, -0.1, 1e-12);
    check("Ex. 9.24: E_{π_IRL}[Distance]", cdm.evaluate(&irl.mixture[0].1).unwrap(), 1.0, 1e-12);

    // Ex. 9.20: X ← ¬U, Y ← X ⊕ U, where U is the front car's `Deceleration`.
    let confounded = model(
        vec![("Acceleration", expr::not(expr::var("Deceleration"))), ("Distance", expr::xor(expr::var("Acceleration"), expr::var("Deceleration")))],
        vec![("Deceleration", Dist::Bernoulli(0.5))],
    );
    let cdm = Cdm::new(confounded, space.clone(), reward).unwrap();
    let cloned = behavioral_cloning(&cdm.observational_data().unwrap(), &space).unwrap();
    check("Ex. 9.20: E_{π_BC}[Distance] under confounding", cdm.evaluate(&cloned).unwrap(), 0.5, 1e-12);
    let report = imitation_backdoor(&cdm.diagram(), &space, &["Distance"]).unwrap();
    println!("  imitation backdoor holds: {} ({:?})", report.holds(), report.stages[0].condition);
}

fn task5() {
    println!("\n=== Causal game theory (Sec. 9.6) ===");
    // The causal prisoner's dilemma, scenario M2, payoffs in tenths.
    let lit = |name: &str, positive: bool| if positive { expr::var(name) } else { expr::not(expr::var(name)) };
    let table = [
        ((0, 0, 0, 0), (-14, -14)),
        ((0, 0, 0, 1), (-10, -10)),
        ((0, 0, 1, 0), (-140, 0)),
        ((0, 0, 1, 1), (-80, 0)),
        ((0, 1, 0, 0), (-10, -10)),
        ((0, 1, 0, 1), (0, 0)),
        ((0, 1, 1, 0), (0, 0)),
        ((0, 1, 1, 1), (0, -30)),
        ((1, 0, 0, 0), (0, -140)),
        ((1, 0, 0, 1), (0, 0)),
        ((1, 0, 1, 0), (0, 0)),
        ((1, 0, 1, 1), (0, -80)),
        ((1, 1, 0, 0), (0, -80)),
        ((1, 1, 0, 1), (-30, 0)),
        ((1, 1, 1, 0), (-80, 0)),
        ((1, 1, 1, 1), (0, 0)),
    ];
    let (mut payoff_1, mut payoff_2) = (expr::int(0), expr::int(0));
    for ((action_1, noise_1, action_2, noise_2), (tenths_1, tenths_2)) in table {
        let cell = || expr::and([lit("X1", action_1 == 1), lit("U1", noise_1 == 1), lit("X2", action_2 == 1), lit("U2", noise_2 == 1)]);
        payoff_1 = expr::add(payoff_1, expr::mul(expr::int(tenths_1), cell()));
        payoff_2 = expr::add(payoff_2, expr::mul(expr::int(tenths_2), cell()));
    }
    let cpd = model(
        vec![
            ("X1", expr::var("U1")),
            ("X2", expr::var("U2")),
            ("Y1", payoff_1),
            ("Y2", payoff_2),
        ],
        vec![("U1", Dist::Bernoulli(0.4)), ("U2", Dist::Bernoulli(0.4))],
    );
    let game = CausalGame::from_model(&cpd, [("X1", "Y1"), ("X2", "Y2")]).unwrap();
    let bimatrix = &game.layered.game;
    check("Fig. 9.36: u₁ when both follow instinct", bimatrix.payoffs[0][0].0 / 10.0, -2.4, 0.05);
    check("Fig. 9.36: u₁ at the standard NE (do(1), do(1))", bimatrix.payoffs[2][2].0 / 10.0, -1.9, 0.05);
    let cne = game.causal_nash((ActionSpace::L3, ActionSpace::L3)).unwrap();
    let mut table = cne.selection.clone();
    for cell in table.payoffs.iter_mut().flatten() {
        *cell = (cell.0 / 10.0, cell.1 / 10.0);
    }
    println!("PCH layer selection game (Table 9.15):\n{table}");
    let (rows, cols) = cne.selection_equilibrium.support();
    println!(
        "  layers chosen: {} / {}",
        cne.selection.rows[rows[0]], cne.selection.cols[cols[0]]
    );
    check("CNE payoff u₁ (both play X = 1 − X′)", cne.equilibrium.payoff.0 / 10.0, 0.0, 1e-9);
}

fn main() {
    task1();
    task2();
    task3();
    task4();
    task5();
}
