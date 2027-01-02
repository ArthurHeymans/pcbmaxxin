//! Shared CST S-expression navigation helpers over `kiutils_sexpr::Node`.

use kiutils_sexpr::{Atom, Node, Span};

pub fn node_span(node: &Node) -> Span {
    match node {
        Node::List { span, .. } | Node::Atom { span, .. } => *span,
    }
}

pub fn atom_str(node: &Node) -> Option<&str> {
    match node {
        Node::Atom {
            atom: Atom::Symbol(s) | Atom::Quoted(s),
            ..
        } => Some(s.as_str()),
        _ => None,
    }
}

pub fn list_head(node: &Node) -> Option<&str> {
    match node {
        Node::List { items, .. } => items.first().and_then(atom_str),
        _ => None,
    }
}

/// If `node` is a list whose head symbol/quoted atom equals `name`, return all its items
/// (including the head at index 0).
pub fn list<'a>(node: &'a Node, name: &str) -> Option<&'a [Node]> {
    let Node::List { items, .. } = node else {
        return None;
    };
    (items.first().and_then(atom_str) == Some(name)).then_some(items.as_slice())
}

/// If `node` is a list whose head equals `name`, return the argument slice `&items[1..]`.
pub fn list_args<'a>(node: &'a Node, name: &str) -> Option<&'a [Node]> {
    list(node, name).map(|items| &items[1..])
}

pub fn find_child<'a>(node: &'a Node, name: &str) -> Option<&'a Node> {
    let Node::List { items, .. } = node else {
        return None;
    };
    items.iter().find(|child| list_head(child) == Some(name))
}

pub fn find_child_span(node: &Node, name: &str) -> Option<Span> {
    find_child(node, name).map(node_span)
}

pub fn node_xy(node: &Node) -> Option<(f64, f64)> {
    let Node::List { items, .. } = node else {
        return None;
    };
    let x = items.get(1).and_then(atom_str)?.parse::<f64>().ok()?;
    let y = items.get(2).and_then(atom_str)?.parse::<f64>().ok()?;
    Some((x, y))
}

/// Iterate child list item slices whose head equals `head`.
pub fn children<'a>(nodes: &'a [Node], head: &'a str) -> impl Iterator<Item = &'a [Node]> {
    nodes.iter().filter_map(move |n| list(n, head))
}

/// Return the first atom argument of the first child list headed by `head`.
pub fn field<'a>(nodes: &'a [Node], head: &'a str) -> Option<&'a str> {
    nodes
        .iter()
        .find_map(|n| list_args(n, head)?.first().and_then(atom_str))
}
