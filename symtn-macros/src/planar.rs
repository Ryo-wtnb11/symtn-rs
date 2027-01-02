//! `planar!`: decides from the written labels alone that a contraction
//! crosses no legs, and lowers it to constant `planar_contract` steps.
//!
//! The boundary of a tensor is its codomain labels followed by its domain
//! labels reversed, read as a cycle (TensorKit
//! `src/planar/analyzers.jl:get_possible_planar_indices`).

use proc_macro2::{Span, TokenStream};
use quote::quote;
use syn::ext::IdentExt;
use syn::{Error, Ident, Result};

use super::{Contraction, Labels, Macro, Notation, Operand};

pub(super) fn expand(input: TokenStream) -> Result<TokenStream> {
    let Contraction { engine, notation } = syn::parse::Parser::parse2(
        |input: syn::parse::ParseStream| Contraction::parse(input, Macro::Planar),
        input,
    )?;
    let steps = steps(&notation)?;
    let operands = &notation.operands;
    let tensors = operands.iter().map(|operand| &operand.tensor);
    let conj = operands.iter().map(|operand| operand.conj);
    let written = operands.iter().map(|operand| {
        let (split, labels) = (operand.labels.codomain_rank(), operand.labels.labels.len());
        quote!((#split, #labels))
    });
    let names = operands.iter().map(Operand::name);
    Ok(quote! {
        {
            use ::symtn_network::__planar::Operand as _;
            // No name is introduced here: the operand expressions see this scope.
            // The engine comes last, so an operand expression may use it.
            ::symtn_network::__planar::contract(
                [#((#tensors).__planar_operand()),*],
                [#(#conj),*],
                [#(#written),*],
                [#(#names),*],
                const { &[#(#steps),*] },
                &mut *(#engine),
            )
        }
    })
}

/// A tensor's legs in boundary order, cut where its codomain ends: the domain
/// is `right` reversed.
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

/// `cycle` read from `start`.
fn rotated(cycle: &[String], start: usize) -> Vec<String> {
    [&cycle[start..], &cycle[..start]].concat()
}

fn is_rotation(cycle: &[String], sequence: &[String]) -> bool {
    cycle.len() == sequence.len()
        && (cycle.is_empty() || (0..cycle.len()).any(|start| rotated(cycle, start) == sequence))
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
    (0..boundary.len()).find_map(|start| {
        let mut cycle = rotated(boundary, start);
        let open = cycle.split_off(shared);
        cycle
            .iter()
            .all(|label| other.contains(label))
            .then_some((cycle, open))
    })
}

/// Joins two boundaries over the labels they share, TensorKit
/// `possible_planar_complements`: the shared labels are one arc of each, met
/// in opposite order. What stays open is `x`'s rest, then `y`'s.
fn join(x: &[String], y: &[String]) -> std::result::Result<Legs, Refusal> {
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
        Ok(Legs { left, right })
    } else {
        Err(Refusal::Order)
    }
}

/// The `ContractSpec` that contracts `x` with `y` onto `output`.
fn contract_spec(x: &Legs, y: &Legs, output: &Legs) -> TokenStream {
    let (x_axes, y_axes) = (x.axes(), y.axes());
    let axis = |axes: &[&String], label: &String| axes.iter().position(|&other| other == label);
    let (x_boundary, y_boundary) = (x.boundary(), y.boundary());
    let pairs = arc(&x_boundary, &y_boundary).map_or_else(Vec::new, |(pairs, _)| pairs);
    let lhs = pairs.iter().filter_map(|label| axis(&x_axes, label));
    let rhs = pairs.iter().filter_map(|label| axis(&y_axes, label));
    // Open legs are numbered over `x` and then `y`, in axis order.
    let open: Vec<&String> = (x_axes.iter().chain(&y_axes))
        .filter(|label| !pairs.contains(label))
        .copied()
        .collect();
    let codomain = output.left.iter().filter_map(|label| axis(&open, label));
    let domain = (output.right.iter().rev()).filter_map(|label| axis(&open, label));
    quote! {
        ::symtn_network::__planar::ContractSpec::new(
            &[#(#lhs),*], &[#(#rhs),*], &[#(#codomain),*], &[#(#domain),*],
        )
    }
}

fn list(labels: &[String]) -> String {
    labels.join(", ")
}

fn quoted(labels: &[String]) -> String {
    let labels: Vec<_> = labels.iter().map(|label| format!("`{label}`")).collect();
    labels.join(", ")
}

/// Where `label` is written on `operand`.
fn span_of(operand: &Operand, label: &str) -> Span {
    (operand.labels.labels.iter())
        .find(|written| written.unraw() == label)
        .map_or_else(Span::call_site, Ident::span)
}

const BOUNDARY_HINT: &str = "hint: the boundary of a tensor is its codomain labels, then its \
     domain labels in reverse, read as a circle; rotate an operand with `Tensor::transpose`, \
     or cross two legs explicitly with `Tensor::braid`";

fn steps(notation: &Notation) -> Result<Vec<TokenStream>> {
    let (Some(output), [x, y]) = (&notation.output, &notation.operands[..]) else {
        return Err(Error::new_spanned(
            (notation.operands.get(2).or(notation.operands.first())).map(|operand| &operand.tensor),
            match notation.operands.len() {
                1 => {
                    "planar! contracts two tensors; hint: `Tensor::transpose` rotates the legs \
                     of one"
                }
                _ => {
                    "planar! takes exactly two tensors for now; hint: contract two of them \
                     first with their own `planar!`"
                }
            },
        ));
    };
    let (x_legs, y_legs) = (Legs::of_operand(x), Legs::of_operand(y));
    let (x_boundary, y_boundary) = (x_legs.boundary(), y_legs.boundary());
    let (x_name, y_name) = (x.name(), y.name());
    let met = shared(&x_boundary, &y_boundary);
    let Some(first) = met.first() else {
        return Err(Error::new_spanned(
            &y.tensor,
            format!(
                "`{x_name}` and `{y_name}` share no label, and planar! does not take an outer \
                 product yet; hint: `Tensor::otimes` is the product of two tensors"
            ),
        ));
    };
    let open = join(&x_boundary, &y_boundary).map_err(|refusal| {
        let message = match refusal {
            Refusal::Order => format!(
                "planar! cannot contract `{x_name}` with `{y_name}` without crossing legs: \
                 `{x_name}` meets {} in this order, so `{y_name}` must meet them in reverse, \
                 but its boundary is ({})",
                quoted(&met),
                list(&y_boundary)
            ),
            Refusal::Split(side) => {
                let (name, boundary) = match side {
                    Side::Left => (&x_name, &x_boundary),
                    Side::Right => (&y_name, &y_boundary),
                };
                format!(
                    "the labels {} shared by `{x_name}` and `{y_name}` are not next to each \
                     other on the boundary of `{name}` ({}), so the contraction crosses legs",
                    quoted(&met),
                    list(boundary)
                )
            }
        };
        Error::new(span_of(y, first), format!("{message}\n{BOUNDARY_HINT}"))
    })?;
    let requested = Legs::of_labels(output);
    if !is_rotation(&open.boundary(), &requested.boundary()) {
        return Err(output_refusal(output, &open.boundary()));
    }
    let spec = contract_spec(&x_legs, &y_legs, &requested);
    Ok(vec![
        quote!(::symtn_network::__planar::Step::new(0usize, 1usize, #spec)),
    ])
}

fn output_refusal(output: &Labels, open: &[String]) -> Error {
    Error::new_spanned(
        // `validate` paired every open label, so a mismatch has one to show.
        &output.labels[0],
        format!(
            "the left-hand side cannot be reached without crossing legs\n\
             boundary of the open legs: ({})\n\
             boundary of the left-hand side: ({})\n\
             hint: a boundary is the codomain labels, then the domain labels in reverse, read \
             as a circle; write the labels in the order of the open legs, starting anywhere, \
             with `;` anywhere",
            list(open),
            list(&Legs::of_labels(output).boundary())
        ),
    )
}

#[cfg(test)]
mod tests;
