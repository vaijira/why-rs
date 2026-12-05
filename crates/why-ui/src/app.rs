use std::sync::Arc;

use dominator::{clone, events, html, with_node, Dom};
use futures_signals::signal::SignalExt;
use web_sys::HtmlElement;
use why_parser::dagitty;

use crate::bounds::{Bounds, ContainerCoordinates};
use crate::css::{
    BODY_CLASS, LEFT_LEGEND_DIV_CLASS, MAIN_CLASS, MENU_DIV_CLASS, RIGHT_LEGEND_DIV_CLASS,
    SVG_DIV_CLASS,
};
use crate::model::UiGraph;
use crate::model_data_section::ModelDataSection;
use crate::svggraph::{SvgGraph, DEFAULT_GRAPH};
use crate::variable_section::VariableSection;

pub struct App {
    svg_graph: Arc<SvgGraph>,
}

impl App {
    pub fn new() -> Arc<Self> {
        let doc = match dagitty::parse(DEFAULT_GRAPH) {
            Ok(doc) => doc,
            Err(err) => panic!("Unable to parse default graph, error: {}", err),
        };

        Arc::new(Self {
            svg_graph: SvgGraph::new(UiGraph::from_dagitty(&doc)),
        })
    }

    fn left_side_tag(this: &Arc<Self>) -> Dom {
        let variable_section = VariableSection::new();
        html!("div", {
            .class(&*LEFT_LEGEND_DIV_CLASS)
            .child(VariableSection::render(&variable_section, &this.svg_graph))
        })
    }

    fn right_side_tag(this: &Arc<Self>) -> Dom {
        let model_data_section = ModelDataSection::new();
        html!("div", {
            .class(&*RIGHT_LEGEND_DIV_CLASS)
            .child(ModelDataSection::render(&model_data_section, &this.svg_graph))
        })
    }

    fn aside_tag(this: &Arc<Self>) -> Dom {
        html!(
            "aside", {
            .children(&mut [
                Self::left_side_tag(&this.clone()),
                Self::right_side_tag(this),
            ])
            }
        )
    }

    /// Stores where the SVG container starts in page coordinates, so pointer
    /// events (which are reported in page coordinates) can be translated into
    /// coordinates relative to the container.
    fn update_container_coordinates(this: &Arc<Self>, element: &HtmlElement) {
        let rect = element.get_bounding_client_rect();
        let (scroll_x, scroll_y) = web_sys::window()
            .map(|w| {
                (
                    w.scroll_x().unwrap_or(0.0),
                    w.scroll_y().unwrap_or(0.0),
                )
            })
            .unwrap_or((0.0, 0.0));

        // `client_left`/`client_top` are the border widths, the SVG is laid out
        // inside the padding box.
        let left = (rect.left() + scroll_x).round() as i32 + element.client_left();
        let top = (rect.top() + scroll_y).round() as i32 + element.client_top();

        log::debug!("Container coordinates left:{} top:{}", left, top);
        *this.svg_graph.container.lock_mut() = Some(ContainerCoordinates::new(top, left));
    }

    fn resize(this: &Arc<Self>, element: &HtmlElement) {
        let h = element.offset_height() - 4;
        let w = element.offset_width() - 4;
        log::debug!("Resizing new height:{} width:{}", h, w);
        Self::update_container_coordinates(this, element);
        *this.svg_graph.bounds.lock_mut() =
            Bounds::calculate_bounds(&this.svg_graph.graph.lock_ref(), h, w);
    }

    fn main_tag(this: &Arc<Self>) -> Dom {
        html!("main", {
            .class(&*MAIN_CLASS)
            .children(&mut [
                html!("div", {
                    .class(&*MENU_DIV_CLASS)
                }),
                html!("div" => HtmlElement, {
                   .class(&*SVG_DIV_CLASS)
                   .child_signal(this.svg_graph.bounds.signal().map(
                        clone!(this => move |_| {
                             log::debug!("Rerendering graph");
                             Some(SvgGraph::render(&this.svg_graph))
                         })
                    ))
                    .with_node!(element => {
                        .after_inserted(clone!(this  => move |_| {
                            Self::resize(&this, &element)
                        }))
                    })
                    .with_node!(element => {
                        .global_event(clone!(this => move |_: events::Resize| {
                            Self::resize(&this, &element)
                        }))
                    })
                })
            ])

        })
    }

    pub fn render(this: &Arc<Self>) -> Dom {
        html!("body", {
            .class(&*BODY_CLASS)
            .children(&mut [
                Self::main_tag(&this.clone()),
                Self::aside_tag(this),
            ])
        })
    }
}
