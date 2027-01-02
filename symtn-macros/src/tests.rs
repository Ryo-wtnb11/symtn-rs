use super::*;

fn error(input: TokenStream) -> String {
    match expand(input) {
        Ok(_) => panic!("expected a compile error"),
        Err(error) => error.to_string(),
    }
}

/// The `Network::new` arguments of an expansion, whitespace-free.
fn network_args(input: TokenStream) -> String {
    let expanded = expand(input).unwrap().to_string().replace(' ', "");
    let start = expanded.find("Network::new(").unwrap() + "Network::new(".len();
    let end = expanded.find(").expect(").unwrap();
    expanded[start..end].to_owned()
}

#[test]
fn each_written_form_lowers_to_its_network_arguments() {
    let vec = "::std::vec::Vec::<&'staticstr>::";
    assert_eq!(
        network_args(quote!(&mut engine, [i; k] := a[i; j] * b[j; k])),
        format!(
            "[{vec}from([\"i\",\"j\"]),{vec}from([\"j\",\"k\"])],[false,false],\
             [1usize,1usize],{vec}from([\"i\",\"k\"]),::core::option::Option::Some(1usize),"
        )
    );
    // No `;`: every leg in the codomain; labels separated by spaces.
    assert_eq!(
        network_args(quote!(&mut engine, [a b c] := x[a i] * y[i; b, c])),
        format!(
            "[{vec}from([\"a\",\"i\"]),{vec}from([\"i\",\"b\",\"c\"])],[false,false],\
             [2usize,1usize],{vec}from([\"a\",\"b\",\"c\"]),::core::option::Option::None,"
        )
    );
    // No left-hand side: an empty output and the scalar accessor.
    let scalar = quote!(&mut engine, conj(psi)[p; l, r] * h[p; q] * psi[q; l, r]);
    assert_eq!(
        network_args(scalar.clone()),
        format!(
            "[{vec}from([\"p\",\"l\",\"r\"]),{vec}from([\"p\",\"q\"]),\
             {vec}from([\"q\",\"l\",\"r\"])],[true,false,false],[1usize,1usize,1usize],\
             {vec}new(),::core::option::Option::None,"
        )
    );
    assert!(expand(scalar)
        .unwrap()
        .to_string()
        .contains("scalar (__symtn_engine)"));
    let rank0 = expand(quote!(&mut engine, [] := a[i; j] * b[j; i]))
        .unwrap()
        .to_string();
    assert!(!rank0.contains("scalar (__symtn_engine)"));
}

#[test]
fn operands_are_identifiers_field_chains_or_parenthesized_expressions() {
    let expanded =
        expand(quote!(&mut engine, [i; k] := (svd.u)[i; s] * conj(w.get(0)?)[k; s] * x.0.y[]))
            .unwrap()
            .to_string()
            .replace(' ', "");
    assert!(expanded.contains(
        ".contract(__symtn_engine,&[(svd.u).__operand(),\
         (w.get(0)?).__operand(),(x.0.y).__operand()],)"
    ));
    assert!(network_args(quote!(&mut engine, [r#in] := r#type[r#in])).contains("\"in\""));
    let nested = expand(quote!(&mut engine, [i, k] := tup.0.0[i; j] * pair.1.2.u[j; k]))
        .unwrap()
        .to_string()
        .replace(' ', "");
    assert!(nested.contains("(tup.0.0).__operand(),(pair.1.2.u).__operand()"));
}

/// A destination builds the network of a new tensor.
#[test]
fn destination_forms() {
    let product = quote!(a[i; j] * b[j; k]);
    let new = network_args(quote!(&mut engine, [i; k] := #product));
    for (operator, dest) in [
        (quote!(=), "Dest::overwrite"),
        (quote!(+=), "Dest::accumulate"),
        (quote!(-=), "subtract"),
    ] {
        let input = quote!(&mut engine, (site.out)[i; k] #operator #product);
        assert_eq!(network_args(input.clone()), new);
        let expanded = expand(input).unwrap().to_string().replace(' ', "");
        let call = format!(
            ".contract_into(__symtn_engine,&[(a).__operand(),(b).__operand()],\
             ::symtn_network::__macros::{dest}((site.out).__destination()),)}}"
        );
        assert!(expanded.ends_with(&call), "{expanded}");
    }
}

#[test]
fn rejected_forms_name_their_hint() {
    let cases = [
        (quote!(&mut engine, [i] := a[i, j, j]), "trace_pairs"),
        (quote!(&mut engine, [] := a[i] * b[i] * c[i]), "hyperedge"),
        (
            quote!(&mut engine, [i] := a[i; j] * b[j] * c[i]),
            "hyperedge",
        ),
        (quote!(&mut engine, [i] := a[i] + b[i]), "axpby"),
        (quote!(&mut engine, [i] := a[i] - b[i]), "axpby"),
        (quote!(&mut engine, [i] := 2.0 * a[i]), "scale"),
        (quote!(&mut engine, [i] := alpha * a[i]), "scale"),
        (quote!(&mut engine, [i] := -a[i]), "scale"),
        (quote!(&mut engine, [i] := (s)), "scale"),
        (quote!(&mut engine, [i] = a[i]), "`c[i; k] = …`"),
        (quote!(&mut engine, [i] += a[i]), "`c[i; k] += …`"),
        (quote!(&mut engine, [i] := a.f(0)[i]), "parentheses"),
        (quote!(&mut engine, [i, i] := a[i] * b[j, j]), "trace_pairs"),
        (
            quote!(&mut engine, [i, i] := a[j] * b[j]),
            "repeated on the left-hand side",
        ),
        (quote!(&mut engine, [i, k] := a[i]), "appears on no operand"),
        (
            quote!(&mut engine, [] := a[i, j] * b[j]),
            "one operand only",
        ),
        (
            quote!(&mut engine, a[i, j] * b[j]),
            "contracts every label to a scalar",
        ),
        (quote!(&mut engine, [i] := a[i; ; j]), "at most one `;`"),
        (quote!(&mut engine, [i] := a[1]), "a label is an identifier"),
        (quote!(&mut engine, [i] - a[i]), "expected `:=`"),
        (quote!(&mut engine, [i] := a[i] / b[i]), "expected `*`"),
        (quote!(&mut engine, [i] := * a[i]), "expected an operand"),
        (quote!(&mut engine, [i; j] := w[0][i; j]), "`(w[0])[i; j]`"),
        (
            quote!(&mut engine, c[i; k] := a[i; j] * b[j; k]),
            "`let c = contract!(&mut engine, [i; k] := …)?`",
        ),
        (
            quote!([i; k] := a[i; j] * b[j; k]),
            "takes the caller's engine first",
        ),
        (
            quote!(&mut engine [i] := a[i]),
            "takes the caller's engine first",
        ),
    ];
    for (input, hint) in cases {
        let message = error(input.clone());
        assert!(message.contains(hint), "{input}: {message}");
    }
}

/// `network!` builds exactly the `Network` `contract!` builds from the same
/// notation, and returns it with the operands in written order.
#[test]
fn network_lowers_like_contract() {
    let forms = [
        quote!([i; k] := a[i; j] * b[j; k]),
        quote!([a b c] := x[a i] * y[i; b, c]),
        quote!(conj(psi)[p; l, r] * h[p; q] * psi[q; l, r]),
        quote!([] := (svd.u)[i; s] * conj(w.get(0)?)[i; s]),
    ];
    for form in forms {
        let network = expand_network(form.clone()).unwrap().to_string();
        let contract = network_args(quote!(&mut engine, #form));
        assert!(network.replace(' ', "").contains(&contract), "{form}");
        assert!(!network.contains("__symtn_engine"), "{form}");
    }
    let operands = expand_network(quote!([i; k] := (svd.u)[i; s] * conj(w.get(0)?)[k; s]))
        .unwrap()
        .to_string()
        .replace(' ', "");
    assert!(operands.ends_with(",[(svd.u).__operand(),(w.get(0)?).__operand()])}"));
}

#[test]
fn network_rejected_forms_name_network() {
    let cases = [
        (
            quote!(&mut engine, [i; k] := a[i; j] * b[j; k]),
            "network! takes no engine",
        ),
        (
            quote!(engine, [i; k] := a[i; j] * b[j; k]),
            "network! takes no engine",
        ),
        (quote!([i] := a[i, j, j]), "which network! does not take"),
        (quote!([i] := a[i] + b[i]), "network! contracts one product"),
        (
            quote!([i] := 2.0 * a[i]),
            "network! does not take scalar factors",
        ),
        (quote!(a[i, j] * b[j]), "network! without a left-hand side"),
        (quote!([i] += a[i]), "`Network::contract_into`"),
        (quote!(c[i] = a[i]), "`Network::contract_into`"),
        (
            quote!(c[i; k] := a[i; j] * b[j; k]),
            "`let (network, operands) = network!([i; k] := …)`",
        ),
    ];
    for (input, hint) in cases {
        let message = match expand_network(input.clone()) {
            Ok(_) => panic!("expected a compile error: {input}"),
            Err(error) => error.to_string(),
        };
        assert!(message.contains(hint), "{input}: {message}");
    }
}
