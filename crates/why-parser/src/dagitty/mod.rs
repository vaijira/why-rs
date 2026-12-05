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
//! assert_eq!(doc.nodes[0].vertex_type(), VertexType::Exposure);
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

/// The kind of an edge. `@` is dagitty's circle mark: an endpoint whose
/// mark is undetermined, as in a PAG.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EdgeType {
    /// `->` (or `<-`, with the endpoints swapped).
    Directed,
    /// `<->`: a latent common cause.
    Bidirected,
    /// `--`.
    Undirected,
    /// `@->` (or `<-@`, with the endpoints swapped): a circle at `from`, an
    /// arrowhead at `to`.
    PartDirected,
    /// `@--` (or `--@`, with the endpoints swapped): a circle at `from`, a
    /// tail at `to`.
    PartUndirected,
    /// `@-@`: circles at both ends.
    Unspecified,
}

impl EdgeType {
    /// The operator dagitty writes for this kind of edge.
    #[must_use]
    pub fn operator(self) -> &'static str {
        match self {
            Self::Directed => "->",
            Self::Bidirected => "<->",
            Self::Undirected => "--",
            Self::PartDirected => "@->",
            Self::PartUndirected => "@--",
            Self::Unspecified => "@-@",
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
    /// Every role the node's attributes give it, each once, in the order
    /// written. Empty for a plain variable. dagitty allows several, such as
    /// `[exposure, latent]`.
    pub roles: Vec<VertexType>,
    /// The `pos` attribute, if present.
    pub position: Option<Point<f64>>,
    /// The `label` attribute, unquoted.
    pub label: Option<String>,
    /// Every other attribute, in the order written: the key and the value,
    /// unquoted, or `None` for a bare flag. dagitty keeps these too.
    pub attributes: Vec<(String, Option<String>)>,
}

impl Node {
    /// The node's role where only one can be shown: the last one written, or
    /// [`VertexType::Plain`] if it has none.
    #[must_use]
    pub fn vertex_type(&self) -> VertexType {
        self.roles.last().copied().unwrap_or(VertexType::Plain)
    }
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
    /// chain shares it, as it shares the label and attributes.
    pub position: Option<Point<f64>>,
    /// The `label` attribute, unquoted.
    pub label: Option<String>,
    /// Every other attribute, as in [`Node::attributes`].
    pub attributes: Vec<(String, Option<String>)>,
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
    /// Global `key = value` statements and the attributes of `graph [...]`
    /// statements, in the order written, values as written.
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
/// Returns a [`ParseError`] if `input` does not follow the dagitty grammar,
/// a `pos` attribute is not of the form `"x,y"` with numeric `x` and `y`, a
/// variable is named `graph` or `node` (dagitty reserves both), or a
/// `graph [...]` statement has an attribute without a value.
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
/// assert!(dagitty::parse("dag { node -> A }").is_err());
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
            Rule::node_stmt => parse_node(stmt, doc)?,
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

/// The identifier inside a `node_id` that names a variable. dagitty refuses
/// `graph` and `node`, the DOT keywords for default attributes.
fn variable(pair: Pair<'_, Rule>) -> Result<&str, ParseError> {
    let span = pair.clone();
    let id = node_id(pair);
    if id == "graph" || id == "node" {
        return Err(ParseError::at(
            &span,
            format!("`{id}` cannot name a variable; use the `label` attribute instead"),
        ));
    }
    Ok(id)
}

/// An attribute value without its surrounding quotes and with `\"`
/// unescaped. Unquoted values are returned as written.
fn unquote(value: &str) -> String {
    match value.strip_prefix('"').and_then(|v| v.strip_suffix('"')) {
        Some(inner) => inner.replace("\\\"", "\""),
        None => value.to_string(),
    }
}

/// The attributes every statement shares: `pos`, `label`, and the rest.
#[derive(Default)]
struct Common {
    position: Option<Point<f64>>,
    label: Option<String>,
    attributes: Vec<(String, Option<String>)>,
}

impl Common {
    fn read(&mut self, key: &str, value: Option<Pair<'_, Rule>>, whole: &Pair<'_, Rule>) -> Result<(), ParseError> {
        match key {
            "pos" => self.position = Some(position(value, whole)?),
            "label" => self.label = Some(value.map_or_else(String::new, |v| unquote(v.as_str()))),
            _ => self
                .attributes
                .push((key.to_string(), value.map(|v| unquote(v.as_str())))),
        }
        Ok(())
    }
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

fn parse_node(stmt: Pair<'_, Rule>, doc: &mut Dagitty) -> Result<(), ParseError> {
    let mut inner = stmt.into_inner();
    let id_pair = inner.next().expect("node_stmt starts with a node_id");
    let attrs = inner.next();
    if node_id(id_pair.clone()) == "graph" {
        // `graph [k=v]` sets graph attributes, like a global `k=v`.
        for (key, value) in attrs.into_iter().flat_map(attributes) {
            let Some(value) = value else {
                return Err(ParseError::at(
                    &id_pair,
                    format!("graph attribute `{key}` needs a value"),
                ));
            };
            doc.options.push((key.to_string(), value.as_str().to_string()));
        }
        return Ok(());
    }
    let id = variable(id_pair)?;
    let mut roles = Vec::new();
    let mut common = Common::default();
    if let Some(attrs) = attrs {
        let whole = attrs.clone();
        for (key, value) in attributes(attrs) {
            let role = match key {
                "adjusted" | "a" => VertexType::Adjusted,
                "source" | "exposure" | "e" => VertexType::Exposure,
                "outcome" | "target" | "o" => VertexType::Outcome,
                "selected" | "s" => VertexType::Selected,
                "latent" | "l" | "unobserved" | "u" => VertexType::Unobserved,
                _ => {
                    common.read(key, value, &whole)?;
                    continue;
                }
            };
            if !roles.contains(&role) {
                roles.push(role);
            }
        }
    }
    doc.nodes.push(Node {
        id: id.to_string(),
        roles,
        position: common.position,
        label: common.label,
        attributes: common.attributes,
    });
    Ok(())
}

fn parse_edges(stmt: Pair<'_, Rule>, edges: &mut Vec<Edge>) -> Result<(), ParseError> {
    let mut inner = stmt.into_inner();
    let mut left = variable(inner.next().expect("edge_stmt starts with a node_id"))?;
    let mut rhs = Some(inner.next().expect("edge_stmt has an edge_rhs"));
    let mut common = Common::default();
    if let Some(attrs) = inner.next() {
        let whole = attrs.clone();
        for (key, value) in attributes(attrs) {
            common.read(key, value, &whole)?;
        }
    }

    while let Some(r) = rhs {
        let mut parts = r.into_inner();
        let op = parts.next().expect("edge_rhs starts with an edgeop").as_str();
        let right = variable(parts.next().expect("edgeop is followed by a node_id"))?;
        let (from, to, edge_type) = match op {
            "->" => (left, right, EdgeType::Directed),
            "<-" => (right, left, EdgeType::Directed),
            "<->" => (left, right, EdgeType::Bidirected),
            "--" => (left, right, EdgeType::Undirected),
            "@->" => (left, right, EdgeType::PartDirected),
            "<-@" => (right, left, EdgeType::PartDirected),
            "@--" => (left, right, EdgeType::PartUndirected),
            "--@" => (right, left, EdgeType::PartUndirected),
            "@-@" => (left, right, EdgeType::Unspecified),
            other => unreachable!("edgeop matched {other}"),
        };
        edges.push(Edge {
            from: from.to_string(),
            to: to.to_string(),
            edge_type,
            position: common.position,
            label: common.label.clone(),
            attributes: common.attributes.clone(),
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
        assert_eq!(doc.nodes[0].vertex_type(), VertexType::Selected);
        assert_eq!(doc.nodes[0].position, Some(Point::new(-2.2, -1.52)));
        assert_eq!(doc.nodes[1].vertex_type(), VertexType::Plain);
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
    fn test_circle_mark_edges_keep_their_marks() {
        let doc = parse("pag { A @-> B; C <-@ D; E @-- F; G --@ H; I @-@ J }").unwrap();
        let edges: Vec<_> = doc
            .edges
            .iter()
            .map(|e| (e.from.as_str(), e.to.as_str(), e.edge_type))
            .collect();
        assert_eq!(
            edges,
            [
                ("A", "B", EdgeType::PartDirected),
                ("D", "C", EdgeType::PartDirected),
                ("E", "F", EdgeType::PartUndirected),
                ("H", "G", EdgeType::PartUndirected),
                ("I", "J", EdgeType::Unspecified),
            ]
        );
        // Each kind writes back as an operator that parses to the same kind.
        for e in &doc.edges {
            let again = parse(&format!("pag {{ X {} Y }}", e.edge_type.operator())).unwrap();
            assert_eq!(again.edges[0].edge_type, e.edge_type);
        }
    }

    #[test]
    fn test_every_role_is_kept() {
        let doc = parse("dag { A [exposure, latent, e, pos=\"1,2\"] B }").unwrap();
        assert_eq!(doc.nodes[0].roles, [VertexType::Exposure, VertexType::Unobserved]);
        assert_eq!(doc.nodes[0].vertex_type(), VertexType::Unobserved);
        assert!(doc.nodes[1].roles.is_empty());
        assert_eq!(doc.nodes[1].vertex_type(), VertexType::Plain);
    }

    #[test]
    fn test_labels_and_other_attributes_are_kept() {
        let doc = parse(
            r#"dag { A [label="say \"hi\"", color=red, bold] A -> B [label=e1, beta="0.5"] }"#,
        )
        .unwrap();
        let a = &doc.nodes[0];
        assert_eq!(a.label.as_deref(), Some(r#"say "hi""#));
        assert_eq!(
            a.attributes,
            [("color".to_string(), Some("red".to_string())), ("bold".to_string(), None)]
        );
        let e = &doc.edges[0];
        assert_eq!(e.label.as_deref(), Some("e1"));
        assert_eq!(e.attributes, [("beta".to_string(), Some("0.5".to_string()))]);
    }

    #[test]
    fn test_graph_and_node_are_reserved() {
        for bad in ["dag { node }", "dag { node [exposure] }", "dag { A -> node }", "dag { graph -> A }"] {
            let err = parse(bad).unwrap_err();
            assert!(err.to_string().contains("cannot name a variable"), "{err}");
        }
        let doc = parse(r#"dag { graph [bb="0,0,1,1"] A }"#).unwrap();
        assert_eq!(doc.options, [("bb".to_string(), "\"0,0,1,1\"".to_string())]);
        assert_eq!(doc.nodes.len(), 1);
        assert!(parse("dag { graph [strict] }").is_err());
    }

    #[test]
    fn test_syntax_error_location() {
        let err = parse("dag {\n A [pos=] }").unwrap_err();
        assert_eq!(err.line_col().0, 2);
        assert!("dag { A }".parse::<Dagitty>().is_ok());
    }
}
