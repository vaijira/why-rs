//! The graph the UI edits: a petgraph graph whose weights hold the reactive
//! (`Mutable`) state the SVG views observe. Built from a parsed
//! [`Dagitty`] document and written back to dagitty text by `Display`.

use std::collections::HashMap;
use std::fmt::{self, Display};
use std::sync::Arc;

use futures_signals::signal::Mutable;
use petgraph::graph::{EdgeIndex, Graph, NodeIndex};
use petgraph::visit::EdgeRef;
use petgraph::{Directed, Undirected};
use why_data::types::Point;
use why_parser::dagitty::{Dagitty, EdgeType, VertexType};

/// A directed or undirected graph, as the dagitty keyword says.
#[derive(Debug)]
pub(crate) enum CausalGraph<N, E> {
    Dag(Graph<N, E, Directed>),
    Ungraph(Graph<N, E, Undirected>),
}

impl<N, E> CausalGraph<N, E> {
    fn add_node(&mut self, n: N) -> NodeIndex {
        match self {
            Self::Dag(g) => g.add_node(n),
            Self::Ungraph(g) => g.add_node(n),
        }
    }

    fn add_edge(&mut self, left: NodeIndex, right: NodeIndex, e: E) -> EdgeIndex {
        match self {
            Self::Dag(g) => g.add_edge(left, right, e),
            Self::Ungraph(g) => g.add_edge(left, right, e),
        }
    }

    /// The edges incident to `n`.
    pub(crate) fn edges(&self, n: NodeIndex) -> Vec<EdgeIndex> {
        match self {
            Self::Dag(g) => g.edges(n).map(|e| e.id()).collect(),
            Self::Ungraph(g) => g.edges(n).map(|e| e.id()).collect(),
        }
    }

    pub(crate) fn remove_node(&mut self, n: NodeIndex) -> Option<N> {
        match self {
            Self::Dag(g) => g.remove_node(n),
            Self::Ungraph(g) => g.remove_node(n),
        }
    }
}

pub(crate) type UiGraph = CausalGraph<Arc<NodeInfo>, Arc<EdgeInfo>>;

impl UiGraph {
    /// Builds the graph of a dagitty document. Nodes without a `pos` sit at
    /// the origin; edges naming a variable with no node statement are
    /// dropped, since there is nowhere to draw them.
    pub(crate) fn from_dagitty(doc: &Dagitty) -> Self {
        let mut g = if doc.kind.is_directed() {
            CausalGraph::Dag(Graph::new())
        } else {
            CausalGraph::Ungraph(Graph::new_undirected())
        };
        let mut index = HashMap::new();
        for node in &doc.nodes {
            let pos = node.position.unwrap_or(Point::new(0.0, 0.0));
            let info = NodeInfo::new(&node.id, pos.x(), pos.y(), node.vertex_type());
            index.insert(node.id.as_str(), g.add_node(Arc::new(info)));
        }
        for edge in &doc.edges {
            if let (Some(&a), Some(&b)) = (index.get(edge.from.as_str()), index.get(edge.to.as_str())) {
                g.add_edge(a, b, Arc::new(EdgeInfo::new(edge.position, edge.edge_type)));
            }
        }
        g
    }
}

/// Node information to represent a vertex.
#[derive(Clone, Debug)]
pub(crate) struct NodeInfo {
    /// Node identifier.
    pub(crate) id: String,
    /// Node layout position.
    pub(crate) layout_pos: Mutable<Point<f64>>,
    /// Vertex type.
    pub(crate) vertex_type: Mutable<VertexType>,
    /// Vertex path html id
    pub(crate) vertex_path_id: Mutable<String>,
}

impl NodeInfo {
    const DEFAULT_HTML_PATH_ID_PREFIX: &'static str = "node_path_id_";

    fn new(id: &str, layout_pos_x: f64, layout_pos_y: f64, vertex_type: VertexType) -> Self {
        NodeInfo {
            id: id.to_string(),
            layout_pos: Mutable::new(Point::new(layout_pos_x, layout_pos_y)),
            vertex_type: Mutable::new(vertex_type),
            vertex_path_id: Mutable::new(format!("{}{}", Self::DEFAULT_HTML_PATH_ID_PREFIX, id)),
        }
    }
}

impl Display for NodeInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if *self.vertex_type.lock_ref() == VertexType::Plain {
            write!(f, r#"{} [pos="{}"]"#, self.id, self.layout_pos.get())
        } else {
            write!(
                f,
                r#"{} [{},pos="{}"]"#,
                self.id,
                self.vertex_type.get(),
                self.layout_pos.get()
            )
        }
    }
}

/// Edge information to represent an edge.
#[derive(Debug)]
pub(crate) struct EdgeInfo {
    /// Edge layout position.
    pub(crate) layout_pos: Mutable<Option<Point<f64>>>,
    /// Edge type.
    pub(crate) edge_type: Mutable<EdgeType>,
}

impl EdgeInfo {
    fn new(layout_pos: Option<Point<f64>>, edge_type: EdgeType) -> Self {
        EdgeInfo {
            layout_pos: Mutable::new(layout_pos),
            edge_type: Mutable::new(edge_type),
        }
    }
}

impl Display for EdgeInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self.layout_pos.lock_ref() {
            Some(pos) => write!(f, " [pos={}]", pos),
            None => Ok(()),
        }
    }
}

impl Display for UiGraph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fn write_graph<Ty: petgraph::EdgeType>(
            f: &mut fmt::Formatter<'_>,
            g: &Graph<Arc<NodeInfo>, Arc<EdgeInfo>, Ty>,
        ) -> fmt::Result {
            for node in g.node_weights() {
                writeln!(f, "{node}")?;
            }
            for edge in g.edge_references() {
                writeln!(
                    f,
                    "{} {} {}{}",
                    g[edge.source()].id,
                    edge.weight().edge_type.get().operator(),
                    g[edge.target()].id,
                    edge.weight()
                )?;
            }
            Ok(())
        }

        match self {
            CausalGraph::Dag(g) => {
                f.write_str("dag {\n")?;
                write_graph(f, g)?;
            }
            CausalGraph::Ungraph(g) => {
                f.write_str("graph {\n")?;
                write_graph(f, g)?;
            }
        }
        f.write_str("}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::svggraph::DEFAULT_GRAPH;

    #[test]
    fn default_graph_round_trips_to_dagitty_text() {
        let doc = why_parser::dagitty::parse(DEFAULT_GRAPH).unwrap();
        let g = UiGraph::from_dagitty(&doc);
        assert_eq!(
            g.to_string(),
            r#"dag {
A [selected,pos="-2.2,-1.52"]
B [pos="1.4,-1.46"]
D [outcome,pos="1.4,1.621"]
E [exposure,pos="-2.2,1.597"]
Z [adjusted,pos="-0.3,-0.082"]
A -> E
A -> Z [pos=-0.791,-1.045]
B -> D
B -> Z [pos=0.68,-0.496]
E -> D
}"#
        );
    }

    #[test]
    fn each_edge_is_written_with_its_own_operator() {
        let doc = why_parser::dagitty::parse("dag { A; B; C; A <-> B; B -- C; A -> C }").unwrap();
        let g = UiGraph::from_dagitty(&doc);
        assert_eq!(
            g.to_string(),
            "dag {\nA [pos=\"0,0\"]\nB [pos=\"0,0\"]\nC [pos=\"0,0\"]\nA <-> B\nB -- C\nA -> C\n}"
        );
    }

    #[test]
    fn edges_to_undeclared_nodes_are_dropped() {
        let doc = why_parser::dagitty::parse("graph { A; A -- B }").unwrap();
        let g = UiGraph::from_dagitty(&doc);
        assert_eq!(g.to_string(), "graph {\nA [pos=\"0,0\"]\n}");
    }
}
