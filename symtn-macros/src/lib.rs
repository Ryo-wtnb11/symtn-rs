#![forbid(unsafe_code)]

//! The `contract!` and `network!` index-notation macros. Use them through
//! their re-exports `symtn_network::contract!` and `symtn_network::network!`,
//! which document the notation; the expansions name `::symtn_network` by
//! absolute path. Both share one parser and one lowering of the notation to
//! its `Network`; `contract!` adds only the engine and the contraction call.

use std::collections::HashMap;

use proc_macro2::{Span, TokenStream};
use quote::{quote, ToTokens};
use syn::ext::IdentExt;
use syn::parse::{Parse, ParseStream};
use syn::{
    bracketed, parenthesized, token, Error, Expr, Ident, Index, Lit, LitFloat, Member, Result,
    Token,
};

/// Contracts a tensor network written in index notation; see
/// `symtn_network::contract!`.
#[proc_macro]
pub fn contract(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    expand(input.into())
        .unwrap_or_else(Error::into_compile_error)
        .into()
}

/// Builds the `Network` of an index-notation expression and borrows its
/// operands; see `symtn_network::network!`.
#[proc_macro]
pub fn network(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    expand_network(input.into())
        .unwrap_or_else(Error::into_compile_error)
        .into()
}

/// Which macro is parsing, for its error messages.
#[derive(Clone, Copy)]
enum Macro {
    Contract,
    Network,
}

impl Macro {
    fn name(self) -> &'static str {
        match self {
            Self::Contract => "contract!",
            Self::Network => "network!",
        }
    }

    /// How to bind the result instead of naming the left-hand side.
    fn binding_hint(self, name: &TokenStream) -> String {
        match self {
            Self::Contract => format!("`let {name} = contract!(&mut engine, [i; k] := …)?`"),
            Self::Network => "`let (network, operands) = network!([i; k] := …)`".to_owned(),
        }
    }
}

/// A written label list: every label, and the `;` position if one was written.
struct Labels {
    labels: Vec<Ident>,
    split: Option<usize>,
}

struct Operand {
    tensor: TokenStream,
    conj: bool,
    labels: Labels,
}

/// The index-notation expression both macros take: an optional left-hand
/// side and the product of operands.
struct Notation {
    output: Option<Labels>,
    operands: Vec<Operand>,
}

struct Contraction {
    /// The caller's engine or execution-context expression, evaluated once.
    engine: Expr,
    notation: Notation,
}

impl Parse for Labels {
    fn parse(input: ParseStream) -> Result<Self> {
        let mut labels = Vec::new();
        let mut split = None;
        while !input.is_empty() {
            if input.peek(Token![;]) {
                let semi: Token![;] = input.parse()?;
                if split.is_some() {
                    return Err(Error::new_spanned(semi, "a label list has at most one `;`"));
                }
                split = Some(labels.len());
            } else if input.peek(Ident::peek_any) {
                labels.push(input.call(Ident::parse_any)?);
                if input.peek(Token![,]) {
                    input.parse::<Token![,]>()?;
                }
            } else {
                return Err(input.error(
                    "a label is an identifier; labels are separated by `,` or spaces, \
                     and `;` separates codomain from domain",
                ));
            }
        }
        Ok(Self { labels, split })
    }
}

fn scalar_factor(span: Span, which: Macro) -> Error {
    Error::new(
        span,
        format!(
            "{} does not take scalar factors; \
             hint: scale the result with `TensorMap::scale`",
            which.name()
        ),
    )
}

impl Operand {
    fn parse(input: ParseStream, which: Macro) -> Result<Self> {
        if input.peek(Lit) || input.peek(Token![-]) {
            return Err(scalar_factor(input.span(), which));
        }
        let start = input.span();
        let (tensor, conj) = if input.peek(Ident) && input.peek2(token::Paren) && {
            let fork = input.fork();
            fork.parse::<Ident>()? == "conj"
        } {
            input.parse::<Ident>()?;
            let content;
            parenthesized!(content in input);
            (content.parse::<Expr>()?.into_token_stream(), true)
        } else if input.peek(token::Paren) {
            let content;
            parenthesized!(content in input);
            (content.parse::<Expr>()?.into_token_stream(), false)
        } else if input.peek(Ident::peek_any) {
            let mut tensor = input.call(Ident::parse_any)?.into_token_stream();
            while input.peek(Token![.]) {
                let dot: Token![.] = input.parse()?;
                if input.peek(LitFloat) {
                    // `t.0.0` lexes as `t`, `.`, the float `0.0`: two tuple
                    // indices, as rustc reads it.
                    let float: LitFloat = input.parse()?;
                    let indices = float
                        .to_string()
                        .split('.')
                        .map(|index| index.parse::<u32>().ok())
                        .collect::<Option<Vec<_>>>()
                        .filter(|indices| indices.len() == 2)
                        .ok_or_else(|| Error::new_spanned(&float, "expected a tuple index"))?;
                    let (first, second) = (
                        Index {
                            index: indices[0],
                            span: float.span(),
                        },
                        Index {
                            index: indices[1],
                            span: float.span(),
                        },
                    );
                    tensor.extend(quote!(#dot #first . #second));
                } else {
                    let member: Member = input.parse()?;
                    tensor.extend(quote!(#dot #member));
                }
            }
            if input.peek(token::Paren) || input.peek(Token![::]) {
                return Err(input.error(
                    "an operand is an identifier or a field chain; \
                     hint: put any other expression in parentheses, `(expr)[i; j]`",
                ));
            }
            (tensor, false)
        } else {
            return Err(input.error("expected an operand such as `a[i; j]`"));
        };
        if !input.peek(token::Bracket) {
            return Err(scalar_factor(start, which));
        }
        let content;
        bracketed!(content in input);
        if input.peek(token::Bracket) {
            return Err(Error::new(
                start,
                format!(
                    "an indexed expression is not an operand; hint: put it in \
                     parentheses, `({tensor}[{content}])[i; j]`"
                ),
            ));
        }
        Ok(Self {
            tensor,
            conj,
            labels: content.parse()?,
        })
    }
}

impl Parse for Contraction {
    fn parse(input: ParseStream) -> Result<Self> {
        let missing_engine = "contract! takes the caller's engine first; \
             hint: write `contract!(&mut engine, [i; k] := …)`";
        if input.peek(token::Bracket) {
            return Err(input.error(missing_engine));
        }
        let engine: Expr = input
            .parse()
            .map_err(|error| Error::new(error.span(), missing_engine))?;
        if !input.peek(Token![,]) {
            return Err(input.error(missing_engine));
        }
        input.parse::<Token![,]>()?;
        Ok(Self {
            engine,
            notation: Notation::parse(input, Macro::Contract)?,
        })
    }
}

impl Notation {
    fn parse(input: ParseStream, which: Macro) -> Result<Self> {
        if matches!(which, Macro::Network) {
            let fork = input.fork();
            if fork.parse::<Expr>().is_ok() && fork.peek(Token![,]) {
                return Err(input.error(
                    "network! takes no engine and runs nothing; hint: write \
                     `network!([i; k] := …)` and pass the engine to `Network::contract`",
                ));
            }
        }
        let output = if input.peek(token::Bracket) {
            let content;
            bracketed!(content in input);
            let output: Labels = content.parse()?;
            if input.peek(Token![+=]) {
                return Err(input.error(
                    "`+=` is not supported: a Network has no destination API; \
                     hint: create a new tensor with `:=`",
                ));
            }
            if input.peek(Token![:]) && input.peek2(Token![=]) {
                input.parse::<Token![:]>()?;
                input.parse::<Token![=]>()?;
            } else if input.peek(Token![=]) {
                return Err(input.error(
                    "`=` is not supported: a Network has no destination API; \
                     hint: create a new tensor with `:=`",
                ));
            } else {
                return Err(input.error("expected `:=` after the left-hand side"));
            }
            Some(output)
        } else {
            None
        };
        let mut operands = vec![Operand::parse(input, which)?];
        if output.is_none()
            && (input.peek(Token![:]) || input.peek(Token![=]) || input.peek(Token![+=]))
        {
            return Err(input.error(format!(
                "the output of {} has no name; hint: write {}",
                which.name(),
                which.binding_hint(&operands[0].tensor)
            )));
        }
        while !input.is_empty() {
            if input.peek(Token![*]) {
                input.parse::<Token![*]>()?;
                operands.push(Operand::parse(input, which)?);
            } else if input.peek(Token![+]) || input.peek(Token![-]) {
                return Err(input.error(format!(
                    "{} contracts one product, not a sum; \
                     hint: contract each term and add them with `TensorMap::axpby`",
                    which.name()
                )));
            } else {
                return Err(input.error("expected `*` between operands"));
            }
        }
        let notation = Self { output, operands };
        validate(&notation, which)?;
        Ok(notation)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Site {
    Operand(usize),
    Output,
}

/// Rejects every label structure `Network::new` rejects, so that the
/// expansion's runtime construction cannot fail.
fn validate(contraction: &Notation, which: Macro) -> Result<()> {
    let name = which.name();
    // Each label's occurrences, in order of first appearance.
    let mut order: Vec<String> = Vec::new();
    let mut sites = HashMap::<String, Vec<(Site, &Ident)>>::new();
    let operands = contraction
        .operands
        .iter()
        .enumerate()
        .map(|(i, operand)| (Site::Operand(i), &operand.labels));
    let output = contraction
        .output
        .iter()
        .map(|labels| (Site::Output, labels));
    for (site, labels) in operands.chain(output) {
        for label in &labels.labels {
            let key = label.unraw().to_string();
            let occurrences = sites.entry(key.clone()).or_insert_with(|| {
                order.push(key);
                Vec::new()
            });
            if site != Site::Output && occurrences.iter().any(|&(s, _)| s == site) {
                return Err(Error::new_spanned(
                    label,
                    format!(
                        "label `{label}` is repeated within one operand (an intra-operand \
                         trace), which {name} does not take; hint: trace it first with \
                         `TensorMap::trace_pairs`"
                    ),
                ));
            }
            occurrences.push((site, label));
        }
    }
    let scalar = contraction.output.is_none();
    for key in &order {
        let occurrences = &sites[key];
        let (_, first) = occurrences[0];
        match occurrences.as_slice() {
            [_, _, (_, third), ..] => {
                return Err(Error::new_spanned(
                    third,
                    format!(
                        "label `{third}` appears {} times (a hyperedge); a label joins \
                         exactly two legs: two operand legs (contracted) or one operand leg \
                         and the left-hand side (open), and a Network has no \
                         hyperedges; hint: give each contracted leg pair its own label",
                        occurrences.len()
                    ),
                ));
            }
            [(Site::Output, _), (Site::Output, second)] => {
                return Err(Error::new_spanned(
                    second,
                    format!("label `{second}` is repeated on the left-hand side"),
                ));
            }
            [(Site::Output, _)] => {
                return Err(Error::new_spanned(
                    first,
                    format!("left-hand-side label `{first}` appears on no operand"),
                ));
            }
            [_] if scalar => {
                return Err(Error::new_spanned(
                    first,
                    format!(
                        "label `{first}` is open, but {name} without a left-hand side \
                         contracts every label to a scalar; hint: pair the label, or \
                         write the open labels as `[..] :=`"
                    ),
                ));
            }
            [_] => {
                return Err(Error::new_spanned(
                    first,
                    format!(
                        "label `{first}` appears on one operand only: write it on the \
                         left-hand side (single-operand sums are not supported)"
                    ),
                ));
            }
            _ => {}
        }
    }
    Ok(())
}

fn label_strings(labels: &Labels) -> TokenStream {
    let names = labels.labels.iter().map(|label| label.unraw().to_string());
    quote!(::std::vec::Vec::<&'static str>::from([#(#names),*]))
}

/// The call site's `Network`, built once into a `static`:
/// `&'static Network`.
fn lower_network(notation: &Notation) -> TokenStream {
    let inputs = notation
        .operands
        .iter()
        .map(|operand| label_strings(&operand.labels));
    let conj = notation.operands.iter().map(|operand| operand.conj);
    // An operand written without `;` has every leg in the codomain.
    let splits = notation.operands.iter().map(|operand| {
        let labels = &operand.labels;
        labels.split.unwrap_or(labels.labels.len())
    });
    let (output, output_split) = match &notation.output {
        Some(labels) => (label_strings(labels), labels.split),
        None => (quote!(::std::vec::Vec::<&'static str>::new()), None),
    };
    let output_split = match output_split {
        Some(split) => quote!(::core::option::Option::Some(#split)),
        None => quote!(::core::option::Option::None),
    };
    quote! {
        {
            static __SYMTN_CONTRACT_NETWORK: ::std::sync::OnceLock<::symtn_network::Network> =
                ::std::sync::OnceLock::new();
            __SYMTN_CONTRACT_NETWORK.get_or_init(|| {
                ::symtn_network::Network::new(
                    [#(#inputs),*],
                    [#(#conj),*],
                    [#(#splits),*],
                    #output,
                    #output_split,
                )
                // The notation rejected at compile time every label
                // structure Network::new rejects (traces, hyperedges,
                // unpaired or unknown labels), and the splits and output
                // rank are derived from the written lists.
                .expect("the macro validated its label structure at compile time")
            })
        }
    }
}

/// The operands in written order, as `[&T; N]`; needs `NetworkOperand` in
/// scope.
fn lower_operands(notation: &Notation) -> TokenStream {
    let tensors = notation.operands.iter().map(|operand| &operand.tensor);
    quote!([#((#tensors).__contract_operand()),*])
}

fn expand_network(input: TokenStream) -> Result<TokenStream> {
    let notation = syn::parse::Parser::parse2(
        |input: ParseStream| Notation::parse(input, Macro::Network),
        input,
    )?;
    let network = lower_network(&notation);
    let operands = lower_operands(&notation);
    Ok(quote! {
        {
            use ::symtn_network::NetworkOperand as _;
            (#network, #operands)
        }
    })
}

fn expand(input: TokenStream) -> Result<TokenStream> {
    let Contraction { engine, notation } = syn::parse2(input)?;
    let network = lower_network(&notation);
    let operands = lower_operands(&notation);
    // No left-hand side: the rank-0 result's single element.
    let scalar = notation
        .output
        .is_none()
        .then(|| quote!(.and_then(|scalar| scalar.scalar(__symtn_engine).map_err(::core::convert::Into::into))));
    Ok(quote! {
        {
            use ::symtn_network::NetworkOperand as _;
            // Reborrowed, so a `&mut` engine or execution-context binding
            // stays usable after the call, and the scalar readback runs on the
            // same context (and its options) as the contraction.
            let __symtn_engine = &mut *(#engine);
            (#network).contract(__symtn_engine, &#operands)
                #scalar
        }
    })
}

#[cfg(test)]
mod tests;
