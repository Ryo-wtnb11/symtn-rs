use super::*;

/// The steps of an expansion as `(lhs, rhs, [contracted lhs, contracted rhs,
/// codomain, domain])`, written `lhs,rhs:[..][..][..][..]`.
fn steps_of(input: TokenStream) -> Vec<String> {
    let expanded = expand(input).unwrap().to_string().replace(' ', "");
    let (_, steps) = expanded
        .split_once("const{&[")
        .unwrap_or_else(|| panic!("{expanded}"));
    let (steps, _) = steps.split_once("]},&mut").unwrap();
    steps
        .split("::symtn_network::__planar::Step::new(")
        .skip(1)
        .map(|step| {
            step.replace(",::symtn_network::__planar::ContractSpec::new(", ":")
                .replace("usize", "")
                .replace([')', '&'], "")
                .replace("],", "]")
        })
        .collect()
}

/// The axis numbers of each spec are written by hand from the leg order of
/// the two operands.
#[test]
fn labels_to_spec() {
    let cases = [
        // The two-site bond term and the left environment of a DMRG sweep.
        (
            quote!(cx, [l, a; r, b] := h[a, b; c, d] * theta[l, c; r, d]),
            "0,1:[3,2][3,1][2,0][3,1]",
        ),
        (
            quote!(cx, [l, a; r, b] := left[l, a; m, c] * theta[m, c; r, b]),
            "0,1:[3,2][1,0][0,1][2,3]",
        ),
        (
            quote!(cx, [a, b, d; l, i] := h[a, b; c, d] * x[l, c; i]),
            "0,1:[2][1][0,1,2][3,4]",
        ),
        (
            quote!(cx, [c, a, b; x, y] := h[a, b; c, d] * x[d, y; x]),
            "0,1:[3][0][2,0,1][4,3]",
        ),
        // A `conj` operand is numbered as its adjoint, on either side.
        (
            quote!(cx, [ip, b; i, d] := conj(x)[l, a; ip] * z[a, b, d; l, i]),
            "0,1:[2,1][0,3][0,1][3,2]",
        ),
        (
            quote!(cx, [a, c; b] := x[a, k; l] * conj(y)[c, k; b, l]),
            "0,1:[1,2][3,1][0,2][1]",
        ),
        // The contracted arc wraps around the boundary (a, b, d, c).
        (
            quote!(cx, [b, d; r] := x[a, b; c, d] * y[a, c; r]),
            "0,1:[2,0][1,0][0,1][2]",
        ),
        // One operand fully contracted, then both; no `;` is all codomain.
        (
            quote!(cx, [; r] := x[a; b] * y[b, a; r]),
            "0,1:[0,1][1,0][][0]",
        ),
        (quote!(cx, [] := x[a, b] * y[; a, b]), "0,1:[0,1][0,1][][]"),
    ];
    for (input, spec) in cases {
        assert_eq!(steps_of(input.clone()), [spec], "{input}");
    }
}

#[test]
fn output_rotations() {
    // The open boundary is (l, c, r).
    let out = |output: TokenStream| quote!(cx, #output := x[l; m] * y[m, c; r]);
    for rotation in [
        quote!([l, c; r]),
        quote!([c; l, r]),
        quote!([r, l, c]),
        quote!([; r, c, l]),
    ] {
        assert!(expand(out(rotation.clone())).is_ok(), "{rotation}");
    }
    for crossed in [quote!([c, l; r]), quote!([l; c, r])] {
        assert!(expand(out(crossed.clone())).is_err(), "{crossed}");
    }
}

/// Every operand expression is written once, in order, and the engine after
/// them.
#[test]
fn operands_then_engine() {
    let expanded = expand(quote!(
        &mut engine,
        [i; k] := (svd.u)[i; s] * conj(w.get(0)?)[k; s]
    ))
    .unwrap()
    .to_string()
    .replace(' ', "");
    assert!(
        expanded.contains(
            "contract([(svd.u).__planar_operand(),(w.get(0)?).__planar_operand()],[false,true],\
             [(1usize,2usize),(1usize,2usize)],[\"svd.u\",\"conj(w.get(0)?)\"],const{&["
        ) && expanded.ends_with("]},&mut*(&mutengine),)}"),
        "{expanded}"
    );
}
