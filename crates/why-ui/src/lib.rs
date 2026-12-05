#![warn(
    rust_2018_idioms,
    missing_docs,
    missing_debug_implementations,
    unused_extern_crates,
    warnings
)]

//! The why-rs web app: a WASM front end, built with `dominator`, that
//! draws a causal diagram and its variables. [`main_js`] is the entry point
//! the generated JavaScript calls on load.

mod app;
mod bounds;
mod css;
mod model;
mod model_data_section;
mod section_header;
mod svgedge;
mod svggraph;
mod svgvertex;
mod variable_section;

use app::App;
use css::set_default_stylesheets;
use wasm_bindgen::prelude::*;

#[wasm_bindgen(start)]
/// Main entry point for why-rs app
pub fn main_js() -> Result<(), JsValue> {
    #[cfg(debug_assertions)]
    console_error_panic_hook::set_once();

    wasm_logger::init(
        wasm_logger::Config::new(log::Level::Debug), //.module_prefix(env!("CARGO_PKG_NAME")),
    );

    set_default_stylesheets();

    let app = App::new();

    dominator::replace_dom(
        &dominator::body().parent_node().unwrap(),
        &dominator::body(),
        App::render(&app),
    );

    Ok(())
}
