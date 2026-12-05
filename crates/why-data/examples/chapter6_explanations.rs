//! Chapter 6, section 6.2: explaining events with counterfactual (L3)
//! Shapley values, against SHAP (L1) and do-Shapley (L2).
//!
//! Reproduces the book's examples and asserts the values it reports:
//! rain & sprinkler (Ex. 6.38-6.39), watering plants (Ex. 6.37), shark
//! attacks (Ex. 6.40), the flu shot (Ex. 6.41) and lightning in two regions
//! (Ex. 6.43). There is no notebook for this section; the numbers come from
//! the text.
//!
//! Run with `cargo run -p why-data --example chapter6_explanations`.

use rssn::symbolic::core::Expr;
use why_data::explain::Explainer;
use why_data::scm::{Dist, Model, Value, expr};

const TRUE: Value = Value::Bool(true);
const FALSE: Value = Value::Bool(false);

fn model(equations: Vec<(&str, Expr)>, noises: Vec<(&str, Dist)>) -> Model {
    Model::new(
        equations.into_iter().map(|(name, equation)| (name.to_string(), equation)),
        noises.into_iter().map(|(name, distribution)| (name.to_string(), distribution)),
    )
    .unwrap()
}

fn compare(title: &str, explainer: &mut Explainer) -> [Vec<f64>; 3] {
    let shap = explainer.shap_l1().unwrap();
    let do_shapley = explainer.do_shapley_l2().unwrap();
    let counterfactual_shapley = explainer.l3_shapley().unwrap();
    println!("{title}");
    println!("  {:<10} {:>9} {:>9} {:>9}", "", "SHAP L1", "do-SV L2", "L3 SV");
    for (index, variable) in explainer.explanatory().iter().enumerate() {
        println!("  {variable:<10} {:>+9.4} {:>+9.4} {:>+9.4}", shap.values[index], do_shapley.values[index], counterfactual_shapley.values[index]);
    }
    println!("  {:<10} {:>+9.4} {:>+9.4} {:>+9.4}   (L3 total = NTE(X, Y | e))\n", "total", shap.total, do_shapley.total, counterfactual_shapley.total);
    [shap.values, do_shapley.values, counterfactual_shapley.values]
}

fn main() {
    let var = expr::var;

    // Ex. 6.36-6.39: neither rain nor sprinkler is a but-for cause of the wet
    // grass, yet together they are; L3 gives each 1/8.
    let rain = model(
        vec![("rain", var("u1")), ("sprinkler", var("u2")), ("wet", expr::or([var("rain"), var("sprinkler")]))],
        vec![("u1", Dist::Bernoulli(0.5)), ("u2", Dist::Bernoulli(0.5))],
    );
    let mut explainer = Explainer::new(
        &rain,
        "wet",
        &[("rain", TRUE), ("sprinkler", TRUE), ("wet", TRUE)],
        &["rain", "sprinkler"],
    )
    .unwrap();
    println!(
        "Rain & sprinkler GDEs: GDE_∅(rain) = {:.4}, GDE_sprinkler(rain) = {:.4}  (book: 0, 1/4)",
        explainer.gde("rain", &[]).unwrap(),
        explainer.gde("rain", &["sprinkler"]).unwrap()
    );
    let [_, _, counterfactual_shapley] = compare("Ex. 6.39  Why is the grass wet?", &mut explainer);
    assert!((counterfactual_shapley[0] - 0.125).abs() < 1e-12 && (counterfactual_shapley[1] - 0.125).abs() < 1e-12);

    // Ex. 6.37: two units only. Univariate and saturated NTEs are all zero;
    // the pair (Alice, Bob) is what mattered.
    let plants = model(
        vec![
            ("alice", var("u")),
            ("bob", var("u")),
            ("charlie", expr::not(var("u"))),
            ("alive", expr::or([var("alice"), var("bob"), var("charlie")])),
        ],
        vec![("u", Dist::Bernoulli(0.5))],
    );
    let mut explainer = Explainer::new(
        &plants,
        "alive",
        &[("alice", TRUE), ("bob", TRUE), ("charlie", FALSE), ("alive", TRUE)],
        &["alice", "bob", "charlie"],
    )
    .unwrap();
    let pair = explainer.nte(&["alice", "bob"]).unwrap();
    let all = explainer.nte(&["alice", "bob", "charlie"]).unwrap();
    println!(
        "Ex. 6.37  Watering plants: NTE(alice) = {:.2}, NTE(all) = {all:.2}, NTE(alice, bob) = {pair:.2}  (book: 0, 0, 1/2)\n",
        explainer.nte(&["alice"]).unwrap()
    );
    assert!((pair - 0.5).abs() < 1e-12 && all.abs() < 1e-12);

    // Ex. 6.40: shark attacks share a cause with ice-cream sales but cannot
    // affect profits. SHAP credits them; L3 does not (admissibility).
    let sharks = model(
        vec![("sharks", var("u")), ("sales", var("u")), ("profit", var("sales"))],
        vec![("u", Dist::Bernoulli(0.5))],
    );
    let mut explainer = Explainer::new(
        &sharks,
        "profit",
        &[("sharks", TRUE), ("sales", TRUE), ("profit", TRUE)],
        &["sharks", "sales"],
    )
    .unwrap();
    let [shap, _, counterfactual_shapley] = compare("Ex. 6.40  Why were profits high?", &mut explainer);
    assert!((shap[0] - 0.25).abs() < 1e-12 && counterfactual_shapley[0].abs() < 1e-12);

    // Ex. 6.41: Alice had the shot and still got the flu. The shot never
    // harms, so it cannot explain her illness, but L1 and L2 say 0.81.
    let type_is = |index: i64| expr::eq(var("type"), expr::int(index));
    let flu = model(
        vec![
            ("shot", var("ushot")),
            (
                "healthy",
                expr::or([
                    expr::and([var("shot"), expr::or([type_is(1), type_is(3)])]),
                    expr::and([expr::not(var("shot")), expr::or([type_is(2), type_is(3)])]),
                ]),
            ),
        ],
        vec![
            ("ushot", Dist::Bernoulli(0.1)),
            // (Y0, Y1) = (0,0), (0,1), (1,0), (1,1)
            ("type", Dist::Categorical(vec![0.09, 0.90, 0.0, 0.01])),
        ],
    );
    let mut explainer = Explainer::new(&flu, "healthy", &[("shot", TRUE), ("healthy", FALSE)], &["shot"]).unwrap();
    let [shap, do_shapley, counterfactual_shapley] = compare("Ex. 6.41  Why did Alice get the flu despite the shot?", &mut explainer);
    assert!((shap[0] - 0.81).abs() < 1e-9 && (do_shapley[0] - 0.81).abs() < 1e-9 && counterfactual_shapley[0].abs() < 1e-12);

    // Ex. 6.43: the same fire, explained in two regions. Dry ground is rare
    // in the rainforest, so there it carries more of the explanation.
    for (region, p_dry) in [("rainforest", 0.05), ("desert", 0.95)] {
        let fire = model(
            vec![("lightning", var("u1")), ("dry", var("u2")), ("fire", expr::and([var("lightning"), var("dry")]))],
            vec![("u1", Dist::Bernoulli(0.01)), ("u2", Dist::Bernoulli(p_dry))],
        );
        let mut explainer = Explainer::new(
            &fire,
            "fire",
            &[("lightning", TRUE), ("dry", TRUE), ("fire", TRUE)],
            &["lightning", "dry"],
        )
        .unwrap();
        let gde = explainer.gde("dry", &[]).unwrap();
        println!("Ex. 6.43  {region}: GDE_∅(dry) = {gde:.4}  (book: ≈ {:.2})", 1.0 - p_dry);
        assert!((gde - (1.0 - p_dry)).abs() < 1e-9);
        compare(&format!("          Why was there a fire in the {region}?"), &mut explainer);
    }
}
