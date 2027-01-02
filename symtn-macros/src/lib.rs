#![forbid(unsafe_code)]

//! The `contract!`, `network!` and `planar!` index-notation macros. Use them
//! through their re-exports in `symtn_network`, which document the notation;
//! the expansions name `::symtn_network` by absolute path. All share one
//! parser. `contract!` and `network!` share one lowering of the notation to
//! its `Network`, to which `contract!` adds only the engine and the
//! contraction call; `planar!` lowers to pairwise planar contractions.

mod planar;

use std::collections::HashMap;

use proc_macro2::{Delimiter, Span, TokenStream, TokenTree};
use quote::{quote, quote_spanned, ToTokens};
use syn::ext::IdentExt;
use syn::parse::{Parse, ParseStream};
use syn::spanned::Spanned;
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

/// Contracts tensors written in index notation without crossing legs; see
/// `symtn_network::planar!`.
#[proc_macro]
pub fn planar(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    planar::expand(input.into())
        .unwrap_or_else(Error::into_compile_error)
        .into()
}

/// Which macro is parsing, for its error messages.
#[derive(Clone, Copy)]
enum Macro {
    Contract,
    Network,
    Planar,
}

impl Macro {
    fn name(self) -> &'static str {
        match self {
            Self::Contract => "contract!",
            Self::Network => "network!",
            Self::Planar => "planar!",
        }
    }

    /// How to bind the result instead of naming the left-hand side.
    fn binding_hint(self, name: &TokenStream) -> String {
        match self {
            Self::Network => "`let (network, operands) = network!([i; k] := …)`".to_owned(),
            Self::Contract | Self::Planar => format!(
                "`let {name} = {}(&mut engine, [i; k] := …)?` for a new tensor, or \
                 `{name}[i; k] = …` to write into an existing one",
                self.name()
            ),
        }
    }

    /// The refusal of `assign` after labels without a tensor, and of any
    /// destination in `network!`.
    fn no_destination(self, assign: Assign) -> String {
        let operator = assign.operator();
        match self {
            Self::Contract | Self::Planar => format!(
                "`{operator}` writes into an existing tensor, whose name goes before its labels: \
                 `c[i; k] {operator} …`; hint: create a new tensor with `:=`"
            ),
            Self::Network => format!(
                "network! runs nothing, so it cannot write into a tensor with `{operator}`; \
                 hint: write `:=` and pass the tensor to `Network::contract_into`, or use \
                 `contract!(&mut engine, c[i; k] {operator} …)`"
            ),
        }
    }
}

/// A written label list: every label, and the `;` position if one was written.
#[derive(Clone)]
struct Labels {
    labels: Vec<Ident>,
    split: Option<usize>,
}

impl Labels {
    /// Without `;`, every leg is in the codomain.
    fn codomain_rank(&self) -> usize {
        self.split.unwrap_or(self.labels.len())
    }

    /// The codomain rank and the label count, as the run-time check takes
    /// them.
    fn legs(&self) -> TokenStream {
        let (split, labels) = (self.codomain_rank(), self.labels.len());
        quote!((#split, #labels))
    }
}

struct Operand {
    tensor: TokenStream,
    conj: bool,
    labels: Labels,
}

/// How `contract!` and `planar!` write into an existing tensor.
#[derive(Clone, Copy)]
enum Assign {
    Overwrite,
    Add,
    Subtract,
}

impl Assign {
    fn peek(input: ParseStream) -> Option<Self> {
        if input.peek(Token![=]) {
            Some(Self::Overwrite)
        } else if input.peek(Token![+=]) {
            Some(Self::Add)
        } else if input.peek(Token![-=]) {
            Some(Self::Subtract)
        } else {
            None
        }
    }

    fn operator(self) -> &'static str {
        match self {
            Self::Overwrite => "=",
            Self::Add => "+=",
            Self::Subtract => "-=",
        }
    }

    fn parse(self, input: ParseStream) -> Result<()> {
        match self {
            Self::Overwrite => input.parse::<Token![=]>().map(drop),
            Self::Add => input.parse::<Token![+=]>().map(drop),
            Self::Subtract => input.parse::<Token![-=]>().map(drop),
        }
    }
}

/// The index-notation expression every macro takes: an optional left-hand
/// side and the product of operands.
struct Notation {
    output: Option<Labels>,
    /// The existing tensor to write into, whose labels are `output`; not in
    /// `network!`.
    destination: Option<(Operand, Assign)>,
    operands: Vec<Operand>,
    product: Product,
}

/// The written order of the operands: left to right, a product in parentheses
/// first. Only `planar!` takes parentheses, and a `Network` has no order.
enum Product {
    Operand(usize),
    Pair(Box<Product>, Box<Product>),
}

impl Product {
    /// A group followed by `[` is an operand. A group that writes labels is a
    /// product of its own. Every other factor without labels, in parentheses
    /// or not, is a scalar factor.
    fn factor(input: ParseStream, which: Macro, operands: &mut Vec<Operand>) -> Result<Self> {
        if matches!(which, Macro::Planar) && input.peek(token::Paren) {
            let ahead = input.fork();
            let content;
            parenthesized!(content in ahead);
            if !ahead.peek(token::Bracket) && writes_labels(content.parse()?) {
                let content;
                parenthesized!(content in input);
                let first = Self::factor(&content, which, operands)?;
                return first.times_rest(&content, which, operands);
            }
        }
        operands.push(Operand::parse(input, which)?);
        Ok(Self::Operand(operands.len() - 1))
    }

    /// Multiplies `self` by the factors that follow it in `input`.
    fn times_rest(
        mut self,
        input: ParseStream,
        which: Macro,
        operands: &mut Vec<Operand>,
    ) -> Result<Self> {
        while !input.is_empty() {
            if input.peek(Token![*]) {
                input.parse::<Token![*]>()?;
                let factor = Self::factor(input, which, operands)?;
                self = Self::Pair(Box::new(self), Box::new(factor));
            } else if input.peek(Token![+]) || input.peek(Token![-]) {
                return Err(input.error(format!(
                    "{} contracts one product, not a sum; \
                     hint: contract each term and add them with `Tensor::axpby`",
                    which.name()
                )));
            } else {
                return Err(input.error("expected `*` between operands"));
            }
        }
        Ok(self)
    }
}

/// Whether `tokens` has a label list, at any depth of parentheses. An index
/// such as `v[0]` is not one.
fn writes_labels(tokens: TokenStream) -> bool {
    tokens.into_iter().any(|token| match token {
        TokenTree::Group(group) => match group.delimiter() {
            Delimiter::Bracket => syn::parse2::<Labels>(group.stream()).is_ok(),
            Delimiter::Parenthesis => writes_labels(group.stream()),
            _ => false,
        },
        _ => false,
    })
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
    let yet = if matches!(which, Macro::Planar) {
        " yet"
    } else {
        ""
    };
    Error::new(
        span,
        format!(
            "{} does not take scalar factors{yet}; \
             hint: scale the result with `Tensor::scale`",
            which.name()
        ),
    )
}

impl Operand {
    /// The operand as written, for messages.
    fn name(&self) -> String {
        let mut name = self.tensor.to_string();
        for (spaced, written) in [(" . ", "."), (" [", "["), (" (", "("), (" ?", "?")] {
            name = name.replace(spaced, written);
        }
        if self.conj {
            format!("conj({name})")
        } else {
            name
        }
    }

    fn parse(input: ParseStream, which: Macro) -> Result<Self> {
        if input.peek(Lit) || input.peek(Token![-]) {
            return Err(scalar_factor(input.span(), which));
        }
        let start = input.span();
        let parenthesized = input.peek(token::Paren);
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
            if let (Macro::Contract | Macro::Planar, Some(assign)) = (which, Assign::peek(input)) {
                let operator = assign.operator();
                return Err(Error::new(
                    start,
                    format!(
                        "`{operator}` in {name} writes into a tensor with its labels, \
                         `c[i; k] {operator} …`; hint: for a scalar write \
                         `x {operator} {name}(&mut engine, …)?`",
                        name = which.name()
                    ),
                ));
            }
            return Err(scalar_factor(start, which));
        }
        if matches!(which, Macro::Planar) && !parenthesized && tensor.to_string() == "tau" {
            return Err(Error::new(
                start,
                "`tau` is reserved in planar! for the crossing of two legs, which it does not \
                 have yet; hint: cross legs with `Tensor::braid`, and write a tensor of that \
                 name as `(tau)[i; j]`",
            ));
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

impl Contraction {
    fn parse(input: ParseStream, which: Macro) -> Result<Self> {
        let name = which.name();
        let missing_engine = format!(
            "{name} takes the caller's engine first; \
             hint: write `{name}(&mut engine, [i; k] := …)`"
        );
        if input.peek(token::Bracket) {
            return Err(input.error(&missing_engine));
        }
        let engine: Expr = input
            .parse()
            .map_err(|error| Error::new(error.span(), &missing_engine))?;
        if !input.peek(Token![,]) {
            return Err(input.error(&missing_engine));
        }
        input.parse::<Token![,]>()?;
        Ok(Self {
            engine,
            notation: Notation::parse(input, which)?,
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
        let mut output = if input.peek(token::Bracket) {
            let content;
            bracketed!(content in input);
            let output: Labels = content.parse()?;
            if let Some(assign) = Assign::peek(input) {
                return Err(input.error(which.no_destination(assign)));
            }
            if input.peek(Token![:]) && input.peek2(Token![=]) {
                input.parse::<Token![:]>()?;
                input.parse::<Token![=]>()?;
            } else {
                return Err(input.error("expected `:=` after the left-hand side"));
            }
            Some(output)
        } else {
            None
        };
        let mut operands = Vec::new();
        let mut first = Product::factor(input, which, &mut operands)?;
        let mut destination = None;
        if let (None, Some(assign)) = (&output, Assign::peek(input)) {
            if matches!(which, Macro::Network) {
                return Err(input.error(which.no_destination(assign)));
            }
            // What was read as the first operand is the left-hand side.
            let Some(written) = operands.pop().filter(|_| operands.is_empty()) else {
                return Err(input.error(format!(
                    "the left-hand side of `{}` is one tensor, such as `c[i; k]`",
                    assign.operator()
                )));
            };
            if written.conj {
                return Err(Error::new_spanned(
                    &written.tensor,
                    format!(
                        "{} cannot write into `conj(..)`; hint: write into the tensor itself, \
                         and take `conj` of the operands",
                        which.name()
                    ),
                ));
            }
            assign.parse(input)?;
            output = Some(written.labels.clone());
            destination = Some((written, assign));
            first = Product::factor(input, which, &mut operands)?;
        }
        if output.is_none() && input.peek(Token![:]) {
            return Err(input.error(format!(
                "the output of {} has no name; hint: write {}",
                which.name(),
                which.binding_hint(&operands[0].tensor)
            )));
        }
        let product = first.times_rest(input, which, &mut operands)?;
        let notation = Self {
            output,
            destination,
            operands,
            product,
        };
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
                let hint = if matches!(which, Macro::Planar) {
                    " yet; hint: on a symmetric braiding, trace it first with \
                     `Tensor::trace_pairs`"
                } else {
                    "; hint: trace it first with `Tensor::trace_pairs`"
                };
                return Err(Error::new_spanned(
                    label,
                    format!(
                        "label `{label}` is repeated within one operand (an intra-operand \
                         trace), which {name} does not take{hint}"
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
                         and the left-hand side (open){}; hint: give each contracted leg pair \
                         its own label",
                        occurrences.len(),
                        if matches!(which, Macro::Planar) {
                            ""
                        } else {
                            ", and a Network has no hyperedges"
                        }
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
    let splits = notation
        .operands
        .iter()
        .map(|operand| operand.labels.codomain_rank());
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
            static __SYMTN_NETWORK: ::std::sync::OnceLock<::symtn_network::Network> =
                ::std::sync::OnceLock::new();
            __SYMTN_NETWORK.get_or_init(|| {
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

/// The operands in written order, as `[&T; N]`; needs `__macros::Operand` in
/// scope.
fn lower_operands(notation: &Notation) -> TokenStream {
    let tensors = notation.operands.iter().map(|operand| &operand.tensor);
    quote!([#((#tensors).__operand()),*])
}

/// The `Dest` argument, if the left-hand side is an existing tensor; needs `__macros::Operand` in scope.
fn lower_destination(notation: &Notation) -> Option<TokenStream> {
    let (destination, assign) = notation.destination.as_ref()?;
    let dest = match assign {
        Assign::Overwrite => quote!(Dest::overwrite),
        Assign::Add => quote!(Dest::accumulate),
        Assign::Subtract => quote!(subtract),
    };
    // A borrow error points at the tensor, not at the macro.
    let tensor = &destination.tensor;
    let out = quote_spanned!(tensor.span()=> (#tensor).__destination());
    Some(quote!(::symtn_network::__macros::#dest(#out)))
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
            use ::symtn_network::__macros::Operand as _;
            (#network, #operands)
        }
    })
}

fn expand(input: TokenStream) -> Result<TokenStream> {
    let Contraction { engine, notation } = syn::parse::Parser::parse2(
        |input: ParseStream| Contraction::parse(input, Macro::Contract),
        input,
    )?;
    let network = lower_network(&notation);
    let operands = lower_operands(&notation);
    let destination = lower_destination(&notation);
    let call = if destination.is_some() {
        quote!(contract_into)
    } else {
        quote!(contract)
    };
    let destination = destination.map(|dest| quote!(#dest,));
    // No left-hand side: the rank-0 result's single element.
    let scalar = notation
        .output
        .is_none()
        .then(|| quote!(.and_then(|scalar| scalar.scalar(__symtn_engine).map_err(::core::convert::Into::into))));
    Ok(quote! {
        {
            use ::symtn_network::__macros::Operand as _;
            // Reborrowed, so a `&mut` engine or execution-context binding
            // stays usable after the call, and the scalar readback runs on the
            // same context (and its options) as the contraction.
            let __symtn_engine = &mut *(#engine);
            (#network).#call(__symtn_engine, &#operands, #destination)
                #scalar
        }
    })
}

#[cfg(test)]
mod tests;
