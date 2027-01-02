//! `planar!`: decides from the written labels alone that a contraction
//! crosses no legs, and lowers it to constant `planar_contract` steps, or to
//! one `transpose` for a single tensor.
//!
//! The boundary of a tensor is its codomain labels followed by its domain
//! labels reversed, read as a cycle (TensorKit
//! `src/planar/analyzers.jl:get_possible_planar_indices`).

use proc_macro2::{Span, TokenStream};
use quote::{quote, quote_spanned};
use syn::ext::IdentExt;
use syn::spanned::Spanned;
use syn::{Error, Ident, Result};

use super::{Assign, Contraction, Labels, Macro, Notation, Operand, Product};

pub(super) fn expand(input: TokenStream) -> Result<TokenStream> {
    let Contraction { engine, notation } = syn::parse::Parser::parse2(
        |input: syn::parse::ParseStream| Contraction::parse(input, Macro::Planar),
        input,
    )?;
    let steps = steps(&notation)?;
    let operands = &notation.operands;
    let tensors = operands.iter().map(|operand| &operand.tensor);
    let conj = operands.iter().map(|operand| operand.conj);
    let written = operands.iter().map(|operand| operand.labels.legs());
    let names = operands.iter().map(Operand::name);
    let (call, destination) = match &notation.destination {
        Some((destination, assign)) => {
            let dest = match assign {
                Assign::Overwrite => quote!(Dest::overwrite),
                Assign::Add => quote!(Dest::accumulate),
                Assign::Subtract => quote!(subtract),
            };
            // A borrow error points at the tensor, not at the macro.
            let tensor = &destination.tensor;
            let out = quote_spanned!(tensor.span()=> (#tensor).__planar_destination());
            let (legs, name) = (destination.labels.legs(), destination.name());
            let dest = quote!((::symtn_network::__planar::#dest(#out), #legs, #name),);
            (quote!(contract_into), dest)
        }
        None if notation.output.is_some() => (quote!(contract), quote!()),
        // The rank-0 result's single element.
        None => (quote!(scalar), quote!()),
    };
    Ok(quote! {
        {
            use ::symtn_network::__planar::Operand as _;
            // No name is introduced here: the operand expressions see this scope.
            // The engine comes last, so an operand expression may use it.
            ::symtn_network::__planar::#call(
                [#((#tensors).__planar_operand()),*],
                [#(#conj),*],
                [#(#written),*],
                [#(#names),*],
                const { &[#(#steps),*] },
                #destination
                &mut *(#engine),
            )
        }
    })
}

/// A tensor's legs in boundary order, cut where its codomain ends: the domain
/// is `right` reversed.
#[derive(Clone, Default)]
struct Legs {
    left: Vec<String>,
    right: Vec<String>,
}

impl Legs {
    fn new(codomain: &[Ident], domain: &[Ident]) -> Self {
        let keys = |labels: &[Ident]| -> Vec<String> {
            labels
                .iter()
                .map(|label| label.unraw().to_string())
                .collect()
        };
        let mut right = keys(domain);
        right.reverse();
        Self {
            left: keys(codomain),
            right,
        }
    }

    fn of_labels(labels: &Labels) -> Self {
        let (codomain, domain) = labels.labels.split_at(labels.codomain_rank());
        Self::new(codomain, domain)
    }

    /// The legs of an operand as it is contracted; `conj` swaps codomain and
    /// domain.
    fn of_operand(operand: &Operand) -> Self {
        let (codomain, domain) = operand
            .labels
            .labels
            .split_at(operand.labels.codomain_rank());
        if operand.conj {
            Self::new(domain, codomain)
        } else {
            Self::new(codomain, domain)
        }
    }

    fn boundary(&self) -> Vec<String> {
        [&self.left[..], &self.right[..]].concat()
    }

    /// The labels in axis order, codomain then domain.
    fn axes(&self) -> Vec<&String> {
        self.left.iter().chain(self.right.iter().rev()).collect()
    }
}

/// Why two boundaries do not join without crossing legs.
enum Refusal {
    /// The shared labels are not adjacent on this boundary.
    Split(Side),
    /// Both boundaries meet them in an order that is not each other's reverse.
    Order,
}

#[derive(Clone, Copy)]
enum Side {
    Left,
    Right,
}

/// `cycle` read from each of its labels.
fn rotations(cycle: &[String]) -> impl Iterator<Item = Vec<String>> + '_ {
    (0..cycle.len().max(1)).map(|start| [&cycle[start..], &cycle[..start]].concat())
}

fn is_rotation(cycle: &[String], sequence: &[String]) -> bool {
    rotations(cycle).any(|rotation| rotation == sequence)
}

/// The labels of `x` that `y` has too, in `x`'s boundary order.
fn shared(x: &[String], y: &[String]) -> Vec<String> {
    x.iter()
        .filter(|label| y.contains(label))
        .cloned()
        .collect()
}

/// `boundary` as its arc of labels shared with `other`, then the open rest;
/// `None` when the shared labels are not one arc.
fn arc(boundary: &[String], other: &[String]) -> Option<(Vec<String>, Vec<String>)> {
    let shared = shared(boundary, other).len();
    rotations(boundary).find_map(|mut cycle| {
        let open = cycle.split_off(shared);
        let met = cycle.iter().all(|label| other.contains(label));
        met.then_some((cycle, open))
    })
}

/// The boundaries that two boundaries can join to without crossing legs,
/// TensorKit `possible_planar_complements`. What stays open is `x`'s rest and
/// then `y`'s.
///
/// Shared labels must be one arc of each, met in opposite order, and the join
/// is unique. Without one, the two may turn against each other freely.
fn join(x: &[String], y: &[String]) -> std::result::Result<Vec<Legs>, Refusal> {
    if shared(x, y).is_empty() {
        return Ok(rotations(x)
            .flat_map(|left| {
                rotations(y).map(move |right| Legs {
                    left: left.clone(),
                    right,
                })
            })
            .collect());
    }
    let (x_arc, left) = arc(x, y).ok_or(Refusal::Split(Side::Left))?;
    let (mut y_arc, right) = arc(y, x).ok_or(Refusal::Split(Side::Right))?;
    y_arc.reverse();
    // An arc that is a whole boundary has no first label.
    let opposite = if left.is_empty() || right.is_empty() {
        is_rotation(&x_arc, &y_arc)
    } else {
        x_arc == y_arc
    };
    if opposite {
        Ok(vec![Legs { left, right }])
    } else {
        Err(Refusal::Order)
    }
}

/// The place of `label` in `axes`.
fn axis(axes: &[&String], label: &String) -> usize {
    (axes.iter().position(|&other| other == label))
        .expect("the boundary checks leave no label without an axis")
}

/// The `ContractSpec` that contracts `x` with `y` onto `output`.
fn contract_spec(x: &Legs, y: &Legs, output: &Legs) -> TokenStream {
    let (x_axes, y_axes) = (x.axes(), y.axes());
    let (x_boundary, y_boundary) = (x.boundary(), y.boundary());
    let pairs = arc(&x_boundary, &y_boundary).map_or_else(Vec::new, |(pairs, _)| pairs);
    let lhs = pairs.iter().map(|label| axis(&x_axes, label));
    let rhs = pairs.iter().map(|label| axis(&y_axes, label));
    // Open legs are numbered over `x` and then `y`, in axis order.
    let open: Vec<&String> = (x_axes.iter().chain(&y_axes))
        .filter(|label| !pairs.contains(label))
        .copied()
        .collect();
    let codomain = output.left.iter().map(|label| axis(&open, label));
    let domain = (output.right.iter().rev()).map(|label| axis(&open, label));
    quote! {
        ::symtn_network::__planar::ContractSpec::new(
            &[#(#lhs),*], &[#(#rhs),*], &[#(#codomain),*], &[#(#domain),*],
        )
    }
}

const BOUNDARY_HINT: &str = "hint: the boundary of a tensor is its codomain labels, then its \
     domain labels in reverse, read as a circle; rotate an operand with `Tensor::transpose`, \
     or cross two legs explicitly with `Tensor::braid`";

/// A product with every boundary its tensor can have: one, unless a step
/// without a shared label leaves a choice that a later step or the left-hand
/// side makes.
struct Node {
    factors: Factors,
    candidates: Vec<Legs>,
    /// As written, for messages.
    name: String,
}

enum Factors {
    Operand(usize),
    Pair(Box<[Node; 2]>),
}

impl Node {
    fn new(product: &Product, operands: &[Operand]) -> Result<Self> {
        let (x, y) = match product {
            Product::Operand(index) => {
                let operand = &operands[*index];
                return Ok(Self {
                    factors: Factors::Operand(*index),
                    candidates: vec![Legs::of_operand(operand)],
                    name: operand.name(),
                });
            }
            Product::Pair(x, y) => (Self::new(x, operands)?, Self::new(y, operands)?),
        };
        let mut candidates = Vec::new();
        let mut refusal = Refusal::Order;
        for x_legs in &x.candidates {
            for y_legs in &y.candidates {
                match join(&x_legs.boundary(), &y_legs.boundary()) {
                    Ok(joined) => candidates.extend(joined),
                    Err(reason) => refusal = reason,
                }
            }
        }
        if candidates.is_empty() {
            return Err(crossing(&x, &y, refusal, operands));
        }
        let name = match y.factors {
            Factors::Operand(_) => format!("{} * {}", x.name, y.name),
            Factors::Pair(_) => format!("{} * ({})", x.name, y.name),
        };
        Ok(Self {
            factors: Factors::Pair(Box::new([x, y])),
            candidates,
            name,
        })
    }

    /// Appends the steps that compute this product with its legs laid out as
    /// `layout`, one of its boundaries, and returns the product's place among
    /// the inputs of later steps (`__planar::Step`).
    fn lower(&self, layout: &Legs, operands: usize, steps: &mut Vec<TokenStream>) -> usize {
        let [x, y] = match &self.factors {
            Factors::Operand(index) => return *index,
            Factors::Pair(pair) => &**pair,
        };
        let layout_boundary = layout.boundary();
        let reaches = |x_legs: &Legs, y_legs: &Legs| {
            join(&x_legs.boundary(), &y_legs.boundary()).is_ok_and(|joined| {
                (joined.iter()).any(|legs| is_rotation(&legs.boundary(), &layout_boundary))
            })
        };
        let (x_legs, y_legs) = (x.candidates.iter())
            .flat_map(|x_legs| y.candidates.iter().map(move |y_legs| (x_legs, y_legs)))
            .find(|(x_legs, y_legs)| reaches(x_legs, y_legs))
            .expect("`layout` is a rotation of a candidate, which a pair of candidates joined to");
        let lhs = x.lower(x_legs, operands, steps);
        let rhs = y.lower(y_legs, operands, steps);
        let spec = contract_spec(x_legs, y_legs, layout);
        steps.push(quote!(::symtn_network::__planar::Step::Contract(#lhs, #rhs, #spec)));
        operands + steps.len() - 1
    }

    fn boundaries(&self) -> String {
        boundaries(&self.candidates)
    }
}

fn boundaries(candidates: &[Legs]) -> String {
    let lists: Vec<_> = (candidates.iter())
        .map(|legs| format!("({})", legs.boundary().join(", ")))
        .collect();
    lists.join(" or ")
}

fn steps(notation: &Notation) -> Result<Vec<TokenStream>> {
    let product = Node::new(&notation.product, &notation.operands)?;
    let output = notation.output.as_ref();
    let layout = output.map(Legs::of_labels).unwrap_or_default();
    let boundary = layout.boundary();
    if !(product.candidates.iter()).any(|legs| is_rotation(&legs.boundary(), &boundary)) {
        return Err(Error::new_spanned(
            // Without labels there is nothing to rotate.
            output.and_then(|output| output.labels.first()),
            format!(
                "the left-hand side cannot be reached without crossing legs\n\
                 boundary of the open legs: {}\n\
                 boundary of the left-hand side: ({})\n\
                 hint: a boundary is the codomain labels, then the domain labels in reverse, \
                 read as a circle; write the labels in the order of the open legs, starting \
                 anywhere, with `;` anywhere",
                product.boundaries(),
                boundary.join(", ")
            ),
        ));
    }
    if let Factors::Operand(index) = product.factors {
        let axes = product.candidates[0].axes();
        let codomain = layout.left.iter().map(|label| axis(&axes, label));
        let domain = (layout.right.iter().rev()).map(|label| axis(&axes, label));
        return Ok(vec![quote! {
            ::symtn_network::__planar::Step::Transpose(#index, &[#(#codomain),*], &[#(#domain),*])
        }]);
    }
    let mut steps = Vec::new();
    product.lower(&layout, notation.operands.len(), &mut steps);
    Ok(steps)
}

/// The refusal of the step `x * y`, shown where `y` names the first shared
/// label.
fn crossing(x: &Node, y: &Node, refusal: Refusal, operands: &[Operand]) -> Error {
    let (x_boundary, y_boundary) = (x.candidates[0].boundary(), y.candidates[0].boundary());
    let met = shared(&x_boundary, &y_boundary);
    let quoted: Vec<_> = met.iter().map(|label| format!("`{label}`")).collect();
    let (x_name, y_name, met_list) = (&x.name, &y.name, quoted.join(", "));
    let reason = if x.candidates.len() * y.candidates.len() > 1 {
        format!(
            "planar! cannot contract `{x_name}` with `{y_name}` over {met_list} without crossing \
             legs: the boundary of `{x_name}` is {}, and that of `{y_name}` is {}",
            x.boundaries(),
            y.boundaries()
        )
    } else {
        match refusal {
            Refusal::Order => format!(
                "planar! cannot contract `{x_name}` with `{y_name}` without crossing legs: \
                 `{x_name}` meets {met_list} in this order, so `{y_name}` must meet them in \
                 reverse, but its boundary is {}",
                y.boundaries()
            ),
            Refusal::Split(side) => {
                let split = match side {
                    Side::Left => x,
                    Side::Right => y,
                };
                format!(
                    "the labels {met_list} shared by `{x_name}` and `{y_name}` are not next to \
                     each other on the boundary of `{}` {}, so the contraction crosses legs",
                    split.name,
                    split.boundaries()
                )
            }
        }
    };
    let order_hint = if operands.len() > 2 {
        "\nhint: tensors are contracted from left to right; write them in another order, or \
         contract some of them first with ( )"
    } else {
        ""
    };
    // `x` is written before `y`, so the later occurrence is `y`'s.
    let span = (operands.iter().rev())
        .flat_map(|operand| &operand.labels.labels)
        .find(|label| label.unraw() == met[0])
        .map_or_else(Span::call_site, Ident::span);
    Error::new(span, format!("{reason}\n{BOUNDARY_HINT}{order_hint}"))
}

#[cfg(test)]
mod tests;
