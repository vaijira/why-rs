//! The [dagitty](https://www.dagitty.net/) graph format.
//!
//! [`parse`] reads a dagitty document into a [`Dagitty`]: the graph kind, the
//! node statements and the edges, as plain data. It builds no graph, so the
//! caller picks the representation it needs.
//!
//! ```
//! use why_parser::dagitty::{self, EdgeType, GraphKind, VertexType};
//!
//! # fn main() -> Result<(), dagitty::ParseError> {
//! let doc = dagitty::parse(
//!     r#"dag {
//!         X [exposure, pos="0,0"]
//!         Y [outcome]
//!         X -> Y
//!     }"#,
//! )?;
//! assert_eq!(doc.kind, GraphKind::Dag);
//! assert_eq!(doc.nodes[0].vertex_type, VertexType::Exposure);
//! assert_eq!(doc.nodes[1].position, None);
//! assert_eq!(doc.edges[0].edge_type, EdgeType::Directed);
//! assert_eq!((doc.edges[0].from.as_str(), doc.edges[0].to.as_str()), ("X", "Y"));
//! # Ok(())
//! # }
//! ```

use std::fmt;
use std::str::FromStr;

use pest::Parser;
use pest::error::{Error as PestError, ErrorVariant, LineColLocation};
use pest::iterators::Pair;
use why_data::types::Point;

use grammar::{DagittyGrammar, Rule};

/// The generated parser. Private, so neither it nor its `Rule` enum is part
/// of the public API.
mod grammar {
    #[derive(pest_derive::Parser)]
    #[grammar = "dagitty/dagitty.pest"]
    pub(super) struct DagittyGrammar;
}

/// The role dagitty gives a vertex.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VertexType {
    /// A variable with no role attribute.
    Plain,
    /// Adjusted vertex,
    Adjusted,
    /// Exposure vertex
    Exposure,
    /// Outcome vertex
    Outcome,
    /// Selected vertex
    Selected,
    /// Unobserved vertex
    Unobserved,
}

impl fmt::Display for VertexType {
    /// Writes the attribute dagitty uses for this type; nothing for
    /// [`VertexType::Plain`].
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            VertexType::Plain => "",
            VertexType::Adjusted => "adjusted",
            VertexType::Exposure => "exposure",
            VertexType::Outcome => "outcome",
            VertexType::Selected => "selected",
            VertexType::Unobserved => "unobserved",
        })
    }
}

/// The kind of an edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EdgeType {
    /// `->` (or `<-`, with the endpoints swapped).
    Directed,
    /// `<->`: a latent common cause.
    Bidirected,
    /// `--`, and the PAG edges with circle marks (`@->`, `--@`, `@-@`, `@--`
    /// are read as their mark-free forms).
    Undirected,
}

impl EdgeType {
    /// The operator dagitty writes for this kind of edge.
    #[must_use]
    pub fn operator(self) -> &'static str {
        match self {
            Self::Directed => "->",
            Self::Bidirected => "<->",
            Self::Undirected => "--",
        }
    }
}

/// The graph keyword that opens a dagitty document.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GraphKind {
    /// `dag`
    Dag,
    /// `digraph`
    Digraph,
    /// `graph`
    Graph,
    /// `mag`
    Mag,
    /// `pdag`
    Pdag,
    /// `pag`
    Pag,
}

impl GraphKind {
    /// Whether the graph is a directed one (`dag` or `digraph`).
    #[must_use]
    pub fn is_directed(self) -> bool {
        matches!(self, Self::Dag | Self::Digraph)
    }
}

/// A node statement.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Node {
    /// The identifier, as written (quotes included, if any).
    pub id: String,
    /// The role given by the node's attributes.
    pub vertex_type: VertexType,
    /// The `pos` attribute, if present.
    pub position: Option<Point<f64>>,
}

/// An edge. A chain such as `A -> B -> C` gives one edge per arrow.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Edge {
    /// The tail. For `<-` the operands are swapped, so this is always the
    /// cause of a directed edge.
    pub from: String,
    /// The head.
    pub to: String,
    /// The kind of edge.
    pub edge_type: EdgeType,
    /// The `pos` attribute of the edge statement, if present. Every edge of a
    /// chain shares it.
    pub position: Option<Point<f64>>,
}

/// A parsed dagitty document.
///
/// Edges may name variables that have no node statement; dagitty declares
/// those implicitly, and the caller decides what to do with them.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Dagitty {
    /// Whether the document starts with `strict`.
    pub strict: bool,
    /// The graph keyword.
    pub kind: GraphKind,
    /// The optional name after the keyword, as written.
    pub name: Option<String>,
    /// The node statements, in document order.
    pub nodes: Vec<Node>,
    /// The edges, in document order.
    pub edges: Vec<Edge>,
    /// Global `key = value` statements, as written.
    pub options: Vec<(String, String)>,
}

impl FromStr for Dagitty {
    type Err = ParseError;

    /// Same as [`parse`].
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        parse(s)
    }
}

/// A dagitty document that could not be parsed.
///
/// Its [`Display`](fmt::Display) output points at the offending text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    inner: Box<PestError<Rule>>,
}

impl ParseError {
    fn new(inner: PestError<Rule>) -> Self {
        Self {
            inner: Box::new(inner),
        }
    }

    fn at(pair: &Pair<'_, Rule>, message: String) -> Self {
        Self::new(PestError::new_from_span(
            ErrorVariant::CustomError { message },
            pair.as_span(),
        ))
    }

    /// The 1-based line and column where the problem starts.
    #[must_use]
    pub fn line_col(&self) -> (usize, usize) {
        match self.inner.line_col {
            LineColLocation::Pos(p) | LineColLocation::Span(p, _) => p,
        }
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.inner.fmt(f)
    }
}

impl std::error::Error for ParseError {}

/// Parses a dagitty document.
///
/// # Errors
///
/// Returns a [`ParseError`] if `input` does not follow the dagitty grammar or
/// a `pos` attribute is not of the form `"x,y"` with numeric `x` and `y`.
///
/// # Example
///
/// ```
/// use why_parser::dagitty;
///
/// # fn main() -> Result<(), dagitty::ParseError> {
/// let doc = dagitty::parse("graph { A -- B; B -- C }")?;
/// assert!(!doc.kind.is_directed());
/// assert_eq!(doc.edges.len(), 2);
/// assert!(doc.nodes.is_empty());
///
/// assert!(dagitty::parse(r#"dag { A [pos="1"] }"#).is_err());
/// # Ok(())
/// # }
/// ```
pub fn parse(input: &str) -> Result<Dagitty, ParseError> {
    let graph = DagittyGrammar::parse(Rule::dagitty_graph, input)
        .map_err(ParseError::new)?
        .next()
        .expect("a successful parse yields the dagitty_graph pair");

    let mut doc = Dagitty {
        strict: false,
        kind: GraphKind::Dag,
        name: None,
        nodes: Vec::new(),
        edges: Vec::new(),
        options: Vec::new(),
    };
    for pair in graph.into_inner() {
        match pair.as_rule() {
            Rule::STRICT => doc.strict = true,
            Rule::GRAPHTYPE => doc.kind = graph_kind(pair.as_str()),
            Rule::IDENTIFIER => doc.name = Some(pair.as_str().to_string()),
            Rule::stmt_list => parse_stmts(pair, &mut doc)?,
            rule => unreachable!("dagitty_graph has no {rule:?} child"),
        }
    }
    Ok(doc)
}

/// The grammar matches the keyword case-insensitively.
fn graph_kind(keyword: &str) -> GraphKind {
    match keyword.to_ascii_lowercase().as_str() {
        "dag" => GraphKind::Dag,
        "digraph" => GraphKind::Digraph,
        "graph" => GraphKind::Graph,
        "mag" => GraphKind::Mag,
        "pdag" => GraphKind::Pdag,
        "pag" => GraphKind::Pag,
        other => unreachable!("GRAPHTYPE matched {other}"),
    }
}

/// `stmt_list` nests as `stmt ~ ";"? ~ stmt_list`; walk it iteratively.
fn parse_stmts(mut list: Pair<'_, Rule>, doc: &mut Dagitty) -> Result<(), ParseError> {
    loop {
        let mut inner = list.into_inner();
        let Some(stmt) = inner.next() else {
            return Ok(());
        };
        let stmt = stmt
            .into_inner()
            .next()
            .expect("stmt has exactly one child");
        match stmt.as_rule() {
            Rule::node_stmt => doc.nodes.push(parse_node(stmt)?),
            Rule::edge_stmt => parse_edges(stmt, &mut doc.edges)?,
            Rule::global_option => {
                let (key, value) = id_eq(
                    stmt.into_inner()
                        .next()
                        .expect("global_option wraps an id_eq"),
                );
                doc.options.push((key.to_string(), value.to_string()));
            }
            rule => unreachable!("stmt has no {rule:?} child"),
        }
        list = inner.next().expect("a stmt is followed by a stmt_list");
    }
}

/// The two identifiers of an `id_eq`.
fn id_eq(pair: Pair<'_, Rule>) -> (&str, &str) {
    let mut inner = pair.into_inner();
    let key = inner.next().expect("id_eq has a key").as_str();
    let value = inner.next().expect("id_eq has a value").as_str();
    (key, value)
}

/// The identifier inside a `node_id`.
fn node_id(pair: Pair<'_, Rule>) -> &str {
    pair.into_inner()
        .next()
        .expect("node_id wraps an IDENTIFIER")
        .as_str()
}

/// Flattens the nested `attr_list`/`a_list` pairs into `(key, value)`, with
/// no value for a bare flag such as `exposure`.
fn attributes(pair: Pair<'_, Rule>) -> Vec<(&str, Option<Pair<'_, Rule>>)> {
    let mut out = Vec::new();
    let mut stack = vec![pair];
    while let Some(p) = stack.pop() {
        match p.as_rule() {
            Rule::attr_list | Rule::a_list => {
                let children: Vec<_> = p.into_inner().collect();
                stack.extend(children.into_iter().rev());
            }
            Rule::id_eq => {
                let mut inner = p.into_inner();
                let key = inner.next().expect("id_eq has a key").as_str();
                out.push((key, inner.next()));
            }
            Rule::IDENTIFIER => out.push((p.as_str(), None)),
            _ => {}
        }
    }
    out
}

/// Parses a `pos` value, `"x,y"`.
fn position(value: Option<Pair<'_, Rule>>, attr: &Pair<'_, Rule>) -> Result<Point<f64>, ParseError> {
    let Some(value) = value else {
        return Err(ParseError::at(attr, "`pos` needs a value \"x,y\"".into()));
    };
    let text = value.as_str().trim_matches('"');
    text.split_once(',')
        .and_then(|(x, y)| Some(Point::new(x.trim().parse().ok()?, y.trim().parse().ok()?)))
        .ok_or_else(|| {
            ParseError::at(
                &value,
                format!("`pos` must be \"x,y\" with numeric coordinates, not {text:?}"),
            )
        })
}

fn parse_node(stmt: Pair<'_, Rule>) -> Result<Node, ParseError> {
    let mut inner = stmt.into_inner();
    let id = node_id(inner.next().expect("node_stmt starts with a node_id"));
    let mut vertex_type = VertexType::Plain;
    let mut pos = None;
    if let Some(attrs) = inner.next() {
        let whole = attrs.clone();
        for (key, value) in attributes(attrs) {
            match key {
                "adjusted" | "a" => vertex_type = VertexType::Adjusted,
                "source" | "exposure" | "e" => vertex_type = VertexType::Exposure,
                "outcome" | "target" | "o" => vertex_type = VertexType::Outcome,
                "selected" | "s" => vertex_type = VertexType::Selected,
                "latent" | "l" | "unobserved" | "u" => vertex_type = VertexType::Unobserved,
                "pos" => pos = Some(position(value, &whole)?),
                _ => {}
            }
        }
    }
    Ok(Node {
        id: id.to_string(),
        vertex_type,
        position: pos,
    })
}

fn parse_edges(stmt: Pair<'_, Rule>, edges: &mut Vec<Edge>) -> Result<(), ParseError> {
    let mut inner = stmt.into_inner();
    let mut left = node_id(inner.next().expect("edge_stmt starts with a node_id"));
    let mut rhs = Some(inner.next().expect("edge_stmt has an edge_rhs"));
    let mut pos = None;
    if let Some(attrs) = inner.next() {
        let whole = attrs.clone();
        for (key, value) in attributes(attrs) {
            if key == "pos" {
                pos = Some(position(value, &whole)?);
            }
        }
    }

    while let Some(r) = rhs {
        let mut parts = r.into_inner();
        let op = parts.next().expect("edge_rhs starts with an edgeop").as_str();
        let right = node_id(parts.next().expect("edgeop is followed by a node_id"));
        let (from, to, edge_type) = match op {
            "@->" | "->" => (left, right, EdgeType::Directed),
            "<-@" | "<-" => (right, left, EdgeType::Directed),
            "<->" => (left, right, EdgeType::Bidirected),
            "--@" | "--" | "@-@" | "@--" => (left, right, EdgeType::Undirected),
            other => unreachable!("edgeop matched {other}"),
        };
        edges.push(Edge {
            from: from.to_string(),
            to: to.to_string(),
            edge_type,
            position: pos,
        });
        left = right;
        rhs = parts.next();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE_DAG_STR: &str = r#"dag {
A [selected,pos="-2.200,-1.520"]
B [pos="1.400,-1.460"]
D [outcome,pos="1.400,1.621"]
E [exposure,pos="-2.200,1.597"]
Z [adjusted,pos="-0.300,-0.082"]
A -> E
A -> Z [pos="-0.791,-1.045"]
B -> D
B -> Z [pos="0.680,-0.496"]
E -> D
}"#;

    #[test]
    fn test_parsing_default_graph() {
        let doc = parse(BASE_DAG_STR).unwrap();
        assert_eq!(doc.kind, GraphKind::Dag);
        assert!(!doc.strict);
        assert_eq!(doc.name, None);
        assert_eq!(5, doc.nodes.len());
        assert_eq!(5, doc.edges.len());
        assert_eq!(doc.nodes[0].vertex_type, VertexType::Selected);
        assert_eq!(doc.nodes[0].position, Some(Point::new(-2.2, -1.52)));
        assert_eq!(doc.nodes[1].vertex_type, VertexType::Plain);
        assert_eq!(doc.edges[0].position, None);
        assert_eq!(doc.edges[1].position, Some(Point::new(-0.791, -1.045)));
    }

    #[test]
    fn test_attributes() {
        let mut pairs =
            DagittyGrammar::parse(Rule::attr_list, r#"[selected,pos="-2.200,-1.520"][o]"#).unwrap();
        let attrs: Vec<(&str, Option<&str>)> = attributes(pairs.next().unwrap())
            .into_iter()
            .map(|(k, v)| (k, v.map(|p| p.as_str())))
            .collect();
        assert_eq!(
            attrs,
            [
                ("selected", None),
                ("pos", Some("\"-2.200,-1.520\"")),
                ("o", None)
            ]
        );
    }

    #[test]
    fn test_edge_chains_and_reversed_arrows() {
        let doc = parse(r#"dag { A -> B <- C -- D <-> E [pos="1,2"] }"#).unwrap();
        let edges: Vec<_> = doc
            .edges
            .iter()
            .map(|e| (e.from.as_str(), e.to.as_str(), e.edge_type, e.position))
            .collect();
        let p = Some(Point::new(1.0, 2.0));
        assert_eq!(
            edges,
            [
                ("A", "B", EdgeType::Directed, p),
                ("C", "B", EdgeType::Directed, p),
                ("C", "D", EdgeType::Undirected, p),
                ("D", "E", EdgeType::Bidirected, p),
            ]
        );
    }

    #[test]
    fn test_keyword_case_name_and_options() {
        let doc = parse(r#"STRICT DAG g { bb="0,0,1,1" A }"#).unwrap();
        assert!(doc.strict);
        assert_eq!(doc.kind, GraphKind::Dag);
        assert_eq!(doc.name.as_deref(), Some("g"));
        assert_eq!(doc.options, [("bb".to_string(), "\"0,0,1,1\"".to_string())]);
        assert_eq!(doc.nodes.len(), 1);
    }

    #[test]
    fn test_malformed_positions_are_errors() {
        for bad in [r#"dag { A [pos="3"] }"#, r#"dag { A [pos="x,1"] }"#, r#"dag { A -> B [pos="é"] }"#] {
            let err = parse(bad).unwrap_err();
            assert_eq!(err.line_col().0, 1, "{bad}");
            assert!(err.to_string().contains("pos"), "{err}");
        }
    }

    #[test]
    fn test_syntax_error_location() {
        let err = parse("dag {\n A [pos=] }").unwrap_err();
        assert_eq!(err.line_col().0, 2);
        assert!("dag { A }".parse::<Dagitty>().is_ok());
    }
}
