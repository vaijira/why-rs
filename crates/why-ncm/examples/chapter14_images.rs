//! Chapter 14: image-based representations and generation.
//!
//! Walks through the chapter's worked examples, asserting each result:
//!
//! 1. Augmented SCMs over a 4-pixel image (Exs. 14.2-14.9), computed
//!    exactly. Models that fit `P(V, I)` disagree on how an image edits
//!    (Corol. 14.2.1, Thm 14.2.2). F-ctf queries reduce to the generative
//!    level (Def. 14.3.1, Lemma 14.3.1), and their optimal bounds pick out
//!    the ctf-consistent models (Def. 14.3.2).
//! 2. The optimal bounds of the colored-MNIST tasks (Sec. 14.4, Figs.
//!    14.8-14.12), with the true values inside.
//! 3. Algorithm 50 (ANCM) on rendered face images: it fits `P(V)`, its
//!    F-ctf query lies within the bounds, and its edits keep the gender.
//!    A Markovian proxy (the diagram without `F <-> Y`, as DEAR assumes)
//!    and a ceteris-paribus edit both fail Def. 14.3.2.
//! 4. Algorithm 50 on rendered digits from the MNIST backdoor model, on
//!    Task 1: editing a red 3 with a bar into a 6.
//!
//! The book's companion Python has no chapter 14 code; the numbers are the
//! book's. Run with `cargo run -p why-ncm --example chapter14_images`.

use why_data::ascm::{Ascm, Interval, ctf_consistency, optimal_bounds, total_variation};
use why_data::fairness::Dataset;
use why_data::graph::cinfer::counterfactual::CtfQuery;
use why_data::graph::dseparation::Admg;
use why_data::scm::{Dist, Model, Value, expr};
use why_ncm::{AncmConfig, ImageData, ancm};

const TRUE: Value = Value::Bool(true);
const FALSE: Value = Value::Bool(false);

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

fn query(diagram: &Admg, text: &str) -> CtfQuery {
    CtfQuery::parse(diagram, text).unwrap()
}

fn close(left: f64, right: f64) -> bool {
    (left - right).abs() < 1e-9
}

fn show(bounds: Interval) -> String {
    format!("[{:.4}, {:.4}]", bounds.lower, bounds.upper)
}

fn bits(text: &str) -> Vec<Value> {
    text.chars().map(|character| Value::Bool(character == '1')).collect()
}

/// Ex. 14.2's faces with Ex. 14.6's 4-pixel image (Eq. 14.12). The book's F
/// is `Gender`, Y `Age` (1 = old), H `Gray` hair and I1-I4 the image's
/// pixels. `variant` picks `Gray`'s mechanism: `*` (Eq. 14.3), `'` (Eq. 14.5)
/// or `3` (Eq. 14.9).
fn faces(variant: char) -> Ascm {
    let var = expr::var;
    let gray_equation = match variant {
        '*' => expr::xor(
            expr::and([expr::not(var("Age")), var("UGray1")]),
            expr::and([var("Age"), var("UGray2")]),
        ),
        '\'' => expr::xor(
            expr::and([expr::not(var("UAge")), var("UGray1")]),
            expr::and([var("UAge"), var("UGray2")]),
        ),
        _ => expr::or([expr::and([expr::not(var("Age")), var("UGray1")]), var("UGray2")]),
    };
    let p_gray1 = if variant == '3' { 0.25 } else { 0.4 };
    let model = Model::new(
        [
            ("Gender".to_string(), expr::xor(var("UGender"), var("UAge"))),
            ("Age".to_string(), var("UAge")),
            ("Gray".to_string(), gray_equation),
            (
                "Pixel1".to_string(),
                expr::xor(expr::xor(var("Age"), var("Gray")), var("UImage")),
            ),
            ("Pixel2".to_string(), expr::xor(var("Age"), var("UImage"))),
            ("Pixel3".to_string(), expr::xor(var("Gender"), var("Gray"))),
            ("Pixel4".to_string(), var("UImage")),
        ],
        [
            ("UGender".to_string(), Dist::Bernoulli(0.4)),
            ("UAge".to_string(), Dist::Bernoulli(0.4)),
            ("UGray1".to_string(), Dist::Bernoulli(p_gray1)),
            ("UGray2".to_string(), Dist::Bernoulli(0.2)),
            ("UImage".to_string(), Dist::Bernoulli(0.3)),
        ],
    )
    .unwrap();
    Ascm::new(model, &["Gender", "Age", "Gray"], &["Pixel1", "Pixel2", "Pixel3", "Pixel4"]).unwrap()
}

/// The MNIST models of Eqs. 14.30-14.38, at the generative level plus a
/// one-pixel-per-factor image. The book's D is the `Digit`, C its `Color`
/// (1 = red) and B whether it has a `Bar` on top. `Color` draws its Bernoulli
/// from `UColor` on 0..100.
fn mnist(frontdoor: bool) -> Ascm {
    let var = expr::var;
    let (p_u1, p_u2, p_u3) = if frontdoor {
        (0.9, 0.8, 0.7)
    } else {
        (0.8, 0.9, 0.75)
    };
    let (color_equation, big) = if frontdoor {
        (
            expr::lt(
                var("UColor"),
                expr::sub(expr::int(95), expr::mul(expr::int(10), var("Digit"))),
            ),
            expr::lt(var("UDigit"), expr::int(4)),
        )
    } else {
        (
            expr::lt(
                var("UColor"),
                expr::add(expr::int(5), expr::mul(expr::int(10), var("UDigit"))),
            ),
            expr::ge(var("Digit"), expr::int(5)),
        )
    };
    let bar_equation = expr::and([
        expr::or([expr::xor(big, var("U1")), expr::xor(var("Color"), var("U2"))]),
        var("U3"),
    ]);
    let model = Model::new(
        [
            ("Digit".to_string(), var("UDigit")),
            ("Color".to_string(), color_equation),
            ("Bar".to_string(), bar_equation),
            ("DigitPixel".to_string(), var("Digit")),
            ("ColorPixel".to_string(), var("Color")),
            ("BarPixel".to_string(), var("Bar")),
        ],
        [
            ("UDigit".to_string(), Dist::Categorical(vec![0.1; 10])),
            ("UColor".to_string(), Dist::Categorical(vec![0.01; 100])),
            ("U1".to_string(), Dist::Bernoulli(p_u1)),
            ("U2".to_string(), Dist::Bernoulli(p_u2)),
            ("U3".to_string(), Dist::Bernoulli(p_u3)),
        ],
    )
    .unwrap();
    Ascm::new(model, &["Digit", "Color", "Bar"], &["DigitPixel", "ColorPixel", "BarPixel"]).unwrap()
}

fn part1() {
    println!("== 1. Augmented SCMs (Exs. 14.2-14.9) ==");
    let mut star = faces('*');
    let observed = star.observational().unwrap();
    println!("Table 14.1, P(Gender, Age, Gray):");
    for row_index in 0..observed.len() {
        let row: Vec<&str> = ["Gender", "Age", "Gray"]
            .iter()
            .map(|name| observed.value(name, row_index).unwrap())
            .collect();
        println!("  {} {:.3}", row.join(" "), observed.weights().unwrap()[row_index]);
    }

    // Exs. 14.3 and 14.5: same P(V), different edits.
    let counterfactual_query = |ascm: &mut Ascm| {
        ascm.counterfactual(
            &[("Age", FALSE)],
            &[("Gender", FALSE), ("Gray", TRUE)],
            &[("Gender", FALSE), ("Age", TRUE), ("Gray", FALSE)],
        )
        .unwrap()
    };
    let (mut prime, mut three) = (faces('\''), faces('3'));
    for ascm in [&prime, &three] {
        let distance = total_variation(&observed, &ascm.observational().unwrap(), &["Gender", "Age", "Gray"]).unwrap();
        assert!(distance < 1e-12);
    }
    let (star_value, prime_value, three_value) = (counterfactual_query(&mut star), counterfactual_query(&mut prime), counterfactual_query(&mut three));
    println!(
        "P(Gender_(Age=0) = 0, Gray_(Age=0) = 1 | Gender = 0, Age = 1, Gray = 0): M* {star_value:.2}, M' {prime_value:.2}, M(3) {three_value:.2}"
    );
    assert!(close(star_value, 0.4) && close(prime_value, 0.0) && close(three_value, 0.25));

    // Fig. 14.5 and Eqs. 14.14, 14.16, 14.20.
    let ctf = star.image_counterfactual(&[("Age", FALSE)]).unwrap();
    println!("P(I, I_(Age=0)) has {} image pairs, e.g.", ctf.rows.len());
    for (factual, counterfactual) in [("0000", "0000"), ("0001", "1101"), ("1110", "0010")] {
        println!("  {factual} -> {counterfactual}: {:.5}", ctf.probability(&bits(factual), &bits(counterfactual)));
    }
    let (factual, counterfactual) = (bits("0001"), bits("1101"));
    let pixel = ctf.feature_of(|pixels| pixels[0].as_bool(), &factual, &counterfactual);
    let parity = ctf.feature_of(
        |pixels| pixels[0].as_bool() ^ pixels[1].as_bool() ^ pixels[2].as_bool(),
        &factual,
        &counterfactual,
    );
    let lemma = star
        .joint_counterfactual(&[("Age", FALSE)], &[("Gender", FALSE)], &[("Gender", FALSE)])
        .unwrap();
    println!(
        "F-ctf with W = Pixel1: {pixel:.2}; W = Pixel1 xor Pixel2 xor Pixel3 = Gender: {parity:.2}; P(Gender = 0, Gender_(Age=0) = 0): {lemma:.2}"
    );
    assert!(close(pixel, 0.08) && close(parity, 0.52) && close(lemma, 0.52));

    // Ex. 14.9.
    let diagram = graph(&[("Age", "Gray")], &[("Gender", "Age")]);
    let values = [("Gender", "0"), ("Age", "1"), ("Age'", "0"), ("Gray", "0"), ("Gray'", "1")];
    let ctf_query = query(&diagram, "P(gender_{age'}, gray'_{age'} | gender, age, gray)");
    let bounds = optimal_bounds(&diagram, &observed, &ctf_query, &values).unwrap();
    println!(
        "Ex. 14.9 optimal bounds {}: M* (0.4) and M(3) (0.25) are ctf-consistent, M' (0) is not",
        show(bounds)
    );
    assert!(close(bounds.lower, 0.25) && close(bounds.upper, 0.5));
    let prime_value = optimal_bounds(
        &diagram,
        &observed,
        &query(&diagram, "P(gender_{age'} | gender, age)"),
        &[("Gender", "0"), ("Age", "1"), ("Age'", "0")],
    )
    .unwrap();
    println!(
        "with W = {{Gender, Age}}, P(Gender_(Age=0) = 0 | Gender = 0, Age = 1) is bounded by {}",
        show(prime_value)
    );
    assert!(close(prime_value.lower, 1.0));
}

fn part2() {
    println!("\n== 2. Colored MNIST bounds (Sec. 14.4) ==");
    let int = Value::Int;
    let mut backdoor = mnist(false);
    let observed = backdoor.observational().unwrap();
    let diagram = graph(&[("Digit", "Bar"), ("Color", "Bar")], &[("Digit", "Color")]);
    let base = [("Digit", "6"), ("Digit'", "3"), ("Color", "1"), ("Bar", "1")];
    let keep = optimal_bounds(&diagram, &observed, &query(&diagram, "P(color_{digit}, bar_{digit} | digit', color, bar)"), &base).unwrap();
    let mut values = base.to_vec();
    values.push(("Bar'", "0"));
    let drop = optimal_bounds(&diagram, &observed, &query(&diagram, "P(color_{digit}, bar'_{digit} | digit', color, bar)"), &values).unwrap();
    let truth = backdoor
        .counterfactual(
            &[("Digit", int(6))],
            &[("Color", TRUE), ("Bar", TRUE)],
            &[("Digit", int(3)), ("Color", TRUE), ("Bar", TRUE)],
        )
        .unwrap();
    println!(
        "Task 1, red 3 with a bar -> 6: keeps the bar {} (truth {truth:.3}), loses it {}",
        show(keep),
        show(drop)
    );
    assert!((keep.upper - 0.34).abs() < 0.005 && (drop.lower - 0.66).abs() < 0.005);
    let task2_bounds = optimal_bounds(
        &diagram,
        &observed,
        &query(&diagram, "P(digit_{bar'}, color_{bar'} | digit, color, bar)"),
        &[("Digit", "1"), ("Color", "0"), ("Bar", "1"), ("Bar'", "0")],
    )
    .unwrap();
    println!(
        "Task 2, green 1 loses its bar, digit and color kept: {}",
        show(task2_bounds)
    );
    assert!(close(task2_bounds.lower, 1.0));

    let mut frontdoor = mnist(true);
    let observed = frontdoor.observational().unwrap();
    let diagram = graph(&[("Digit", "Color"), ("Color", "Bar")], &[("Digit", "Bar")]);
    let base = [("Digit", "2"), ("Digit'", "7"), ("Color", "0"), ("Bar", "1")];
    let green_bar = optimal_bounds(&diagram, &observed, &query(&diagram, "P(color_{digit}, bar_{digit} | digit', color, bar)"), &base).unwrap();
    let mut values = base.to_vec();
    values.push(("Bar'", "0"));
    let green_none = optimal_bounds(&diagram, &observed, &query(&diagram, "P(color_{digit}, bar'_{digit} | digit', color, bar)"), &values).unwrap();
    let mut values = base.to_vec();
    values.push(("Color'", "1"));
    let red = optimal_bounds(&diagram, &observed, &query(&diagram, "P(color'_{digit} | digit', color, bar)"), &values).unwrap();
    let truth = frontdoor
        .counterfactual(
            &[("Digit", int(2))],
            &[("Color", FALSE), ("Bar", TRUE)],
            &[("Digit", int(7)), ("Color", FALSE), ("Bar", TRUE)],
        )
        .unwrap();
    println!(
        "Task 3, green 7 with a bar -> 2: green with bar {} (truth {truth:.3}), green without {}, red {}",
        show(green_bar),
        show(green_none),
        show(red)
    );
    assert!(
        close(green_bar.upper, 1.0 / 3.0)
            && close(green_none.upper, 0.0)
            && close(red.lower, 2.0 / 3.0)
    );
    let values = [("Digit", "4"), ("Color", "1"), ("Color'", "0"), ("Bar", "0"), ("Bar'", "1")];
    let bar = optimal_bounds(&diagram, &observed, &query(&diagram, "P(digit_{color'}, bar'_{color'} | digit, color, bar)"), &values).unwrap();
    let truth = frontdoor
        .counterfactual(
            &[("Color", FALSE)],
            &[("Digit", int(4)), ("Bar", TRUE)],
            &[("Digit", int(4)), ("Color", TRUE), ("Bar", FALSE)],
        )
        .unwrap();
    println!(
        "Task 4, red 4 without a bar -> green, gains a bar: {} (truth {truth:.3})",
        show(bar)
    );
    assert!((bar.lower - 0.12).abs() < 0.005 && truth >= bar.lower);
}

/// Draws from a uniform on [0, 1), SplitMix64.
struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut mixed = self.0;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((mixed ^ (mixed >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }

    fn normal(&mut self) -> f32 {
        let (first, second) = (f64::from(self.unit()).max(1e-12), f64::from(self.unit()));
        ((-2.0 * first.ln()).sqrt() * (std::f64::consts::TAU * second).cos()) as f32
    }
}

/// Renders labelled factors as pixels: each factor lights one pixel per
/// level, the unlabelled `extra` bits light more, and a brightness
/// `t ∈ [0.6, 1]` scales everything and gets a pixel of its own.
fn render(levels: &[(usize, usize)], extra: &[bool], rng: &mut Rng) -> Vec<f32> {
    let brightness = 0.6 + 0.4 * rng.unit();
    let mut clean = Vec::new();
    for &(level, size) in levels {
        clean.extend((0..size).map(|index| f32::from(u8::from(index == level))));
    }
    clean.extend(extra.iter().map(|flag| f32::from(u8::from(*flag))));
    clean.push(1.0);
    clean.iter().map(|pixel| pixel * brightness + 0.03 * rng.normal()).collect()
}

/// The labels a rendered image shows: the brightest pixel of each block.
fn read(image: &[f32], sizes: &[usize]) -> Vec<String> {
    let mut offset = 0;
    sizes
        .iter()
        .map(|&size| {
            let block = &image[offset..offset + size];
            offset += size;
            let best = (0..size)
                .max_by(|left, right| block[*left].total_cmp(&block[*right]))
                .unwrap();
            best.to_string()
        })
        .collect()
}

fn part3() {
    println!("\n== 3. Algorithm 50 (ANCM) on face images ==");
    let mut rng = Rng(7);
    let (mut rows, mut images) = (Vec::new(), Vec::new());
    for _ in 0..2000 {
        let mut bern = |probability: f32| rng.unit() < probability;
        let (noise_f, noise_y, noise_h1, noise_h2, smile) = (bern(0.4), bern(0.4), bern(0.4), bern(0.2), bern(0.5));
        let (f_value, y_value) = (noise_f ^ noise_y, noise_y);
        let h_value = if y_value { noise_h2 } else { noise_h1 };
        let levels = [f_value, y_value, h_value].map(usize::from);
        rows.push(levels.map(|level| level.to_string()).to_vec());
        images.push(render(
            &[(levels[0], 2), (levels[1], 2), (levels[2], 2)],
            &[smile],
            &mut rng,
        ));
    }
    let data = ImageData::new(
        Dataset::from_records(["Gender", "Age", "Gray"], rows).unwrap(),
        images,
    )
    .unwrap();
    let truth = faces('*').observational().unwrap();
    let query_values = [("Gender", "0"), ("Age", "1"), ("Age'", "0"), ("Gray", "0"), ("Gray'", "1")];

    for (name, diagram) in [
        ("G of Fig. 14.3", graph(&[("Age", "Gray")], &[("Gender", "Age")])),
        ("Markovian G (no Gender <-> Age)", {
            let mut diagram = graph(&[("Age", "Gray")], &[]);
            diagram.add_node("Gender");
            diagram
        }),
    ] {
        let model = ancm(&diagram, &data, &AncmConfig::default()).unwrap();
        let fitted = model.ncm().distribution(8192, 1).unwrap();
        // The bounds come from the true diagram either way.
        let g_true = graph(&[("Age", "Gray")], &[("Gender", "Age")]);
        let ctf_query = query(&g_true, "P(gender_{age'}, gray'_{age'} | gender, age, gray)");
        let value = model
            .ncm()
            .estimate(&query(&diagram, "P(gender_{age'}, gray'_{age'} | gender, age, gray)"), &query_values, 8192, 2)
            .unwrap();
        let consistency = ctf_consistency(&g_true, &truth, &fitted, &ctf_query, &query_values, value, 0.05).unwrap();
        println!(
            "{name}: TV(P, P^) = {:.3}, F-ctf {:.3} vs bounds {} -> ctf-consistent: {}",
            consistency.fit,
            consistency.value,
            show(consistency.bounds),
            consistency.consistent
        );
        if name.starts_with("G of") {
            assert!(consistency.consistent);
            let (mut kept, mut aged) = (0, 0);
            for (index, image) in data.images().iter().take(200).enumerate() {
                let edit = model.edit(image, None, &[("Age", "0")], index as u64).unwrap();
                let shown = read(&edit.edited_image[..6], &[2, 2, 2]);
                kept += usize::from(shown[0] == data.labels().value("Gender", index).unwrap());
                aged += usize::from(shown[1] == "0");
            }
            println!("  editing 200 images to look older: gender kept in {kept}, older in {aged}");
            assert!(kept >= 190 && aged >= 190);
        } else {
            assert!(!consistency.consistent);
        }
    }
    // A ceteris-paribus edit changes Age and nothing else, so the hair never
    // turns gray: its F-ctf value is 0 (Ex. 14.9).
    let diagram = graph(&[("Age", "Gray")], &[("Gender", "Age")]);
    let ctf_query = query(&diagram, "P(gender_{age'}, gray'_{age'} | gender, age, gray)");
    let consistency = ctf_consistency(&diagram, &truth, &truth, &ctf_query, &query_values, 0.0, 0.05).unwrap();
    println!(
        "ceteris paribus: F-ctf 0 -> ctf-consistent: {}",
        consistency.consistent
    );
    assert!(!consistency.consistent);
}

fn part4() {
    println!("\n== 4. Algorithm 50 on MNIST-backdoor digits, Task 1 ==");
    let mut rng = Rng(11);
    let (mut rows, mut images) = (Vec::new(), Vec::new());
    for _ in 0..6000 {
        let digit = (rng.unit() * 10.0) as usize % 10;
        let is_red = rng.unit() < 0.05 + 0.1 * digit as f32;
        let (noise_1, noise_2, noise_3) = (rng.unit() < 0.8, rng.unit() < 0.9, rng.unit() < 0.75);
        let has_bar = (((digit >= 5) ^ noise_1) || (is_red ^ noise_2)) && noise_3;
        let thick = rng.unit() < 0.5;
        rows.push(vec![
            digit.to_string(),
            u8::from(is_red).to_string(),
            u8::from(has_bar).to_string(),
        ]);
        images.push(render(
            &[(digit, 10), (usize::from(is_red), 2), (usize::from(has_bar), 2)],
            &[thick],
            &mut rng,
        ));
    }
    let data = ImageData::new(
        Dataset::from_records(["Digit", "Color", "Bar"], rows).unwrap(),
        images,
    )
    .unwrap();
    let diagram = graph(&[("Digit", "Bar"), ("Color", "Bar")], &[("Digit", "Color")]);
    let model = ancm(
        &diagram,
        &data,
        &AncmConfig {
            epochs: 30,
            ..AncmConfig::default()
        },
    )
    .unwrap();
    let truth = mnist(false).observational().unwrap();
    let fitted = model.ncm().distribution(8192, 1).unwrap();
    let ctf_query = query(&diagram, "P(color_{digit}, bar_{digit} | digit', color, bar)");
    let values = [("Digit", "6"), ("Digit'", "3"), ("Color", "1"), ("Bar", "1")];
    let value = model.ncm().estimate(&ctf_query, &values, 8192, 2).unwrap();
    let consistency = ctf_consistency(&diagram, &truth, &fitted, &ctf_query, &values, value, 0.05).unwrap();
    println!(
        "TV(P, P^) = {:.3}; P^(Color_(Digit=6) = 1, Bar_(Digit=6) = 1 | Digit = 3, Color = 1, Bar = 1) = {:.3} vs bounds {} -> ctf-consistent: {}",
        consistency.fit,
        consistency.value,
        show(consistency.bounds),
        consistency.consistent
    );
    assert!(consistency.consistent);
    // Edit every red 3 with a bar in the data into a 6.
    let (mut edit_count, mut red, mut lost) = (0, 0, 0);
    for (index, image) in data.images().iter().enumerate() {
        let shown_now: Vec<&str> = ["Digit", "Color", "Bar"]
            .iter()
            .map(|variable| data.labels().value(variable, index).unwrap())
            .collect();
        if shown_now != ["3", "1", "1"] {
            continue;
        }
        // Labels go in the model's (topological) order.
        let labels: Vec<&str> = model
            .variables()
            .iter()
            .map(|variable| data.labels().value(variable, index).unwrap())
            .collect();
        // Ten abductions per image.
        for draw in 0..10u64 {
            let edit = model
                .edit(image, Some(&labels), &[("Digit", "6")], index as u64 * 10 + draw)
                .unwrap();
            let shown = read(&edit.edited_image[..14], &[10, 2, 2]);
            assert_eq!(shown[0], "6");
            edit_count += 1;
            red += usize::from(shown[1] == "1");
            lost += usize::from(shown[2] == "0");
        }
    }
    println!(
        "{edit_count} edits of red 3s with a bar into 6s: {red} stay red, {lost} lose the bar ({:.3}; the model's own value is {:.3})",
        lost as f64 / edit_count as f64,
        1.0 - value
    );
    assert_eq!(red, edit_count);
    // Abduction reproduces the generative level's counterfactual
    // (Lemma 14.3.1). The value itself can sit a little past the exact
    // bound: about 210 rows show a red 3, so P(Bar | Digit, Color) is fitted only to
    // a few hundredths, and Def. 14.3.2 is checked within 0.05.
    assert!((lost as f64 / edit_count as f64 - (1.0 - value)).abs() < 0.03);
}

fn main() {
    part1();
    part2();
    part3();
    part4();
}
