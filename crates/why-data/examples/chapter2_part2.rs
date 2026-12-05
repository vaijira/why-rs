//! Causal AI book, chapter 2 part 2 — "Causal Diagram and Conditional
//! Independence".
//!
//! A migration of `chapter2_part2.ipynb`. Examples 2.10 to 2.13 use
//! [`why_data::scm`], and every probability printed is asserted against the
//! value the Python notebook produces. Examples 2.15 to 2.18 use
//! [`why_data::graph::dseparation`] in place of the notebook's
//! `listDSeparationPaths`, printing the same split into connected and separated
//! paths; the graphviz rendering has no equivalent here.
//!
//! The three graph structures — chain, fork, collider — are the point of the
//! chapter, so each of the first group also prints the causal diagram that
//! [`why_data::scm`] derives from the equations, per Definition 2.4.1.
//!
//! Run with:
//!
//! ```sh
//! cargo run -p why-data --example chapter2_part2
//! ```

use why_data::graph::dseparation::Admg;
use why_data::scm::{Dist, Model, Value, WorldRef, expr};

const TRUE: Value = Value::Bool(true);
const FALSE: Value = Value::Bool(false);

fn approx(left: f64, right: f64) -> bool {
    (left - right).abs() < 1e-9
}

fn show(label: &str, got: f64, expected: f64) {
    assert!(
        approx(got, expected),
        "{label}: got {got}, notebook says {expected}"
    );
    println!("  {label} = {got:.4}");
}

/// Definition 2.4.1 — the causal diagram of an SCM: a vertex per variable, and
/// an edge `V_j -> V_i` whenever `V_j` is an argument of `f_i`. `scm` builds
/// this from the free variables of each equation, so it comes for free.
fn print_diagram(world: WorldRef<'_>) {
    let mut edges: Vec<String> = world
        .world()
        .edges()
        .map(|(from, to)| format!("{from} -> {to}"))
        .collect();
    edges.sort();
    println!("  causal diagram: {}", edges.join(", "));
}

/// Two independent events multiply; dependent ones do not. Reports which.
fn report_factorisation(joint: f64, first: f64, second: f64) {
    let product = first * second;
    if approx(joint, product) {
        println!("  joint {joint:.4} == {first:.4} * {second:.4} = {product:.4}  -> independent");
    } else {
        println!("  joint {joint:.4} != {first:.4} * {second:.4} = {product:.4}  -> dependent");
    }
}

fn main() {
    example_2_10();
    example_2_11();
    example_2_12();
    example_2_13();
    example_2_14();
    example_2_15();
    example_2_16();
    example_2_17();
    example_2_18();
}

/// Example 2.10 — causal chain `X -> Z -> Y`. X and Y are dependent.
fn example_2_10() {
    println!("\n=== Example 2.10 — causal chain (M1) ===");

    let bern = || Dist::Bernoulli(0.5);
    let model = Model::new(
        [
            ("x".to_string(), expr::var("ux")),
            (
                "z".to_string(),
                expr::and([expr::var("x"), expr::not(expr::var("uz"))]),
            ),
            ("y".to_string(), expr::and([expr::var("z"), expr::var("uy")])),
        ],
        [
            ("uz".to_string(), bern()),
            ("ux".to_string(), bern()),
            ("uy".to_string(), bern()),
        ],
    )
    .expect("M1 is well formed");

    println!("{model}");
    let world = model.world(model.observational());
    print_diagram(world);

    let joint = world.query(&[("x", TRUE), ("y", TRUE)], &[]).expect("query");
    let prob_x = world.query(&[("x", TRUE)], &[]).expect("query");
    let prob_y = world.query(&[("y", TRUE)], &[]).expect("query");
    show("P(x = 1, y = 1)", joint, 0.125_000_000_000_000_03);
    show("P(x = 1)", prob_x, 0.500_000_000_000_000_1);
    show("P(y = 1)", prob_y, 0.125_000_000_000_000_03);
    report_factorisation(joint, prob_x, prob_y);
}

/// Example 2.11 — common cause `X <- Z -> Y`. Conditioning on the fork's centre
/// makes X and Y independent.
fn example_2_11() {
    println!("\n=== Example 2.11 — common cause (M2) ===");

    let bern = || Dist::Bernoulli(0.5);
    let model = Model::new(
        [
            ("z".to_string(), expr::var("uz")),
            (
                "x".to_string(),
                expr::and([expr::var("z"), expr::not(expr::var("ux"))]),
            ),
            ("y".to_string(), expr::and([expr::var("z"), expr::var("uy")])),
        ],
        [
            ("uz".to_string(), bern()),
            ("ux".to_string(), bern()),
            ("uy".to_string(), bern()),
        ],
    )
    .expect("M2 is well formed");

    println!("{model}");
    let world = model.world(model.observational());
    print_diagram(world);

    let joint = world.query(&[("x", TRUE), ("y", TRUE)], &[("z", TRUE)]).expect("query");
    let prob_x = world.query(&[("x", TRUE)], &[("z", TRUE)]).expect("query");
    let prob_y = world.query(&[("y", TRUE)], &[("z", TRUE)]).expect("query");
    show("P(x = 1, y = 1 | z = 1)", joint, 0.25);
    show("P(x = 1 | z = 1)", prob_x, 0.5);
    show("P(y = 1 | z = 1)", prob_y, 0.5);
    report_factorisation(joint, prob_x, prob_y);
}

/// Example 2.12 — common effect `X -> Z <- Y`. X and Y are independent until
/// the collider is conditioned on, which opens the path.
fn example_2_12() {
    println!("\n=== Example 2.12 — common effect / collider (M3) ===");

    let bern = || Dist::Bernoulli(0.5);
    let model = Model::new(
        [
            ("x".to_string(), expr::var("ux")),
            ("y".to_string(), expr::var("uy")),
            // Z := !Y & (!X | U_z)
            (
                "z".to_string(),
                expr::and([
                    expr::not(expr::var("y")),
                    expr::or([expr::not(expr::var("x")), expr::var("uz")]),
                ]),
            ),
        ],
        [
            ("uz".to_string(), bern()),
            ("ux".to_string(), bern()),
            ("uy".to_string(), bern()),
        ],
    )
    .expect("M3 is well formed");

    println!("{model}");
    let world = model.world(model.observational());
    print_diagram(world);

    println!("\nUnconditioned:");
    let joint = world.query(&[("x", TRUE), ("y", TRUE)], &[]).expect("query");
    let prob_x = world.query(&[("x", TRUE)], &[]).expect("query");
    let prob_y = world.query(&[("y", TRUE)], &[]).expect("query");
    show("P(x = 1, y = 1)", joint, 0.250_000_000_000_000_06);
    show("P(x = 1)", prob_x, 0.500_000_000_000_000_1);
    show("P(y = 1)", prob_y, 0.500_000_000_000_000_1);
    report_factorisation(joint, prob_x, prob_y);

    println!("\nConditioning on the collider z = 0:");
    let joint = world.query(&[("x", TRUE), ("y", TRUE)], &[("z", FALSE)]).expect("query");
    let prob_x = world.query(&[("x", TRUE)], &[("z", FALSE)]).expect("query");
    let prob_y = world.query(&[("y", TRUE)], &[("z", FALSE)]).expect("query");
    show("P(x = 1, y = 1 | z = 0)", joint, 0.4);
    show("P(x = 1 | z = 0)", prob_x, 0.600_000_000_000_000_1);
    show("P(y = 1 | z = 0)", prob_y, 0.8);
    report_factorisation(joint, prob_x, prob_y);
}

/// Example 2.13 — collider extended with a descendant `W`. Conditioning on a
/// descendant of a collider opens the path too.
fn example_2_13() {
    println!("\n=== Example 2.13 — collider with a descendant (M4) ===");

    let bern = || Dist::Bernoulli(0.5);
    let model = Model::new(
        [
            ("x".to_string(), expr::var("ux")),
            ("y".to_string(), expr::var("uy")),
            (
                "z".to_string(),
                expr::and([
                    expr::not(expr::var("y")),
                    expr::or([expr::not(expr::var("x")), expr::var("uz")]),
                ]),
            ),
            // W := (U_w & !Z) | (!U_w & Z), i.e. Z xor U_w
            (
                "w".to_string(),
                expr::or([
                    expr::and([expr::var("uw"), expr::not(expr::var("z"))]),
                    expr::and([expr::not(expr::var("uw")), expr::var("z")]),
                ]),
            ),
        ],
        [
            ("uz".to_string(), bern()),
            ("ux".to_string(), bern()),
            ("uy".to_string(), bern()),
            ("uw".to_string(), Dist::Bernoulli(0.1)),
        ],
    )
    .expect("M4 is well formed");

    println!("{model}");
    let world = model.world(model.observational());
    print_diagram(world);

    println!("\nConditioning on w = 1, a descendant of the collider z:");
    let joint = world.query(&[("x", TRUE), ("y", TRUE)], &[("w", TRUE)]).expect("query");
    let prob_x = world.query(&[("x", TRUE)], &[("w", TRUE)]).expect("query");
    let prob_y = world.query(&[("y", TRUE)], &[("w", TRUE)]).expect("query");
    show("P(x = 1, y = 1 | w = 1)", joint, 0.062_500_000_000_000_01);
    show("P(x = 1 | w = 1)", prob_x, 0.375);
    show("P(y = 1 | w = 1)", prob_y, 0.125_000_000_000_000_03);
    report_factorisation(joint, prob_x, prob_y);
}

/// The notebook's second "Example 2.13" — `Z := !(X xor Y)`, where knowing the
/// collider makes X fully determine Y.
fn example_2_14() {
    println!("\n=== Example 2.13 (second) — deterministic collider (M5) ===");

    let model = Model::new(
        [
            ("x".to_string(), expr::var("ux")),
            ("y".to_string(), expr::var("uy")),
            // Z := !((X & !Y) | (!X & Y))
            (
                "z".to_string(),
                expr::not(expr::or([
                    expr::and([expr::var("x"), expr::not(expr::var("y"))]),
                    expr::and([expr::not(expr::var("x")), expr::var("y")]),
                ])),
            ),
        ],
        [
            ("ux".to_string(), Dist::Bernoulli(0.5)),
            ("uy".to_string(), Dist::Bernoulli(0.5)),
        ],
    )
    .expect("M5 is well formed");

    println!("{model}");
    let world = model.world(model.observational());
    print_diagram(world);

    show(
        "P(y = 1 | x = 1, z = 1)",
        world.query(&[("y", TRUE)], &[("x", TRUE), ("z", TRUE)]).expect("query"),
        1.0,
    );
    show(
        "P(y = 1 | z = 1)",
        world.query(&[("y", TRUE)], &[("z", TRUE)]).expect("query"),
        0.5,
    );
    println!("  knowing x on top of z pins y down completely");
}

/// The Markovian graph of figure 2.16. The book writes its variables as
/// Climate (C), Sprinkler (S), Rain (R), Wet (W) and Slippery (L).
fn fig_2_16() -> Admg {
    let mut graph = Admg::new();
    graph.directed("Climate", "Sprinkler");
    graph.directed("Climate", "Rain");
    graph.directed("Sprinkler", "Wet");
    graph.directed("Rain", "Wet");
    graph.directed("Wet", "Slippery");
    graph
}

/// Prints every path between `source` and `target`, split the way the notebook's
/// `listDSeparationPaths` splits them, then the verdict.
fn report_paths(graph: &Admg, source: &str, target: &str, adjusted: &[&str]) {
    let paths = graph.paths(source, target, adjusted).expect("valid query");
    let (open, blocked): (Vec<_>, Vec<_>) = paths.iter().partition(|path| path.is_open());

    println!("  adjusted: {{{}}}", adjusted.join(", "));
    println!("  connected paths ({}):", open.len());
    for path in &open {
        println!("    {path}");
    }
    println!("  separated paths ({}):", blocked.len());
    for path in &blocked {
        let why = path.blocked_by.as_ref().expect("a blocked path has a blocker");
        println!("    {path}    [{why}]");
    }

    let separated = graph.is_d_separated(&[source], &[target], adjusted).expect("valid query");
    println!(
        "  ({source} _||_ {target} | Z) is {}",
        if separated { "TRUE — d-separated" } else { "FALSE — d-connected" }
    );
    // The two routines must never disagree: one enumerates paths, the other
    // never builds one.
    assert_eq!(separated, open.is_empty());
}

/// Example 2.15 — paths between Sprinkler and Wet, nothing adjusted. They are adjacent,
/// so no set could separate them.
fn example_2_15() {
    println!("\n=== Example 2.15 — d-separation ===");
    let graph = fig_2_16();
    report_paths(&graph, "Sprinkler", "Wet", &[]);
}

/// Example 2.16 — paths between Rain and Slippery, adjusting for Wet. Wet is a
/// non-collider on both, so both close.
fn example_2_16() {
    println!("\n=== Example 2.16 — d-separation (2) ===");
    let graph = fig_2_16();
    println!("Without adjustment:");
    report_paths(&graph, "Rain", "Slippery", &[]);
    println!("Adjusting for Wet:");
    report_paths(&graph, "Rain", "Slippery", &["Wet"]);
}

/// Example 2.17 — the non-Markovian variant, where Sprinkler and Rain share an
/// unobserved common cause written `Sprinkler <-> Rain`.
fn example_2_17() {
    println!("\n=== Example 2.17 — d-separation in non-Markovian models ===");
    let mut graph = Admg::new();
    graph.bidirected("Sprinkler", "Rain");
    graph.directed("Sprinkler", "Wet");
    graph.directed("Rain", "Wet");
    graph.directed("Wet", "Slippery");
    report_paths(&graph, "Sprinkler", "Slippery", &[]);
}

/// Example 2.18 — figure 2.17, where *no* set d-separates X from Y. Rather than
/// assert the textbook's claim, this searches every subset of the remaining
/// variables and shows the search comes up empty.
fn example_2_18() {
    println!("\n=== Example 2.18 — no admissible set exists ===");
    let mut graph = Admg::new();
    graph.directed("X", "W");
    graph.directed("T", "X");
    graph.directed("T", "Z");
    graph.directed("W", "Z");
    graph.directed("Z", "Y");
    graph.directed("R", "Y");
    graph.directed("Y", "S");
    graph.bidirected("W", "Y");

    report_paths(&graph, "X", "Y", &[]);

    println!("\nThe textbook says Z = {{T}} blocks everything but X -> W -> Z -> Y:");
    report_paths(&graph, "X", "Y", &["T"]);

    // Exhaustive search over every subset of V \ {X, Y}.
    let candidates = ["T", "W", "Z", "R", "S"];
    let mut found: Vec<String> = Vec::new();
    for mask in 0..(1u32 << candidates.len()) {
        let subset: Vec<&str> = candidates
            .iter()
            .enumerate()
            .filter(|(index, _)| mask & (1 << index) != 0)
            .map(|(_, name)| *name)
            .collect();
        if graph.is_d_separated(&["X"], &["Y"], &subset).expect("valid query") {
            found.push(format!("{{{}}}", subset.join(", ")));
        }
    }
    println!(
        "\n  searched all {} subsets of {{{}}}: {} d-separate X from Y",
        1u32 << candidates.len(),
        candidates.join(", "),
        if found.is_empty() { "none".to_string() } else { found.join(", ") }
    );
    assert!(
        found.is_empty(),
        "no set should d-separate X from Y in figure 2.17"
    );
}
