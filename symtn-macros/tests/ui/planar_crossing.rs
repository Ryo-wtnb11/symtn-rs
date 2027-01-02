use symtn_macros::planar;

fn main() {
    let _ = planar!(&mut engine, [a, b; l, r] := h[a, b; c, d] * theta[l, d; r, c]);
    let _ = planar!(&mut engine, [a, b; r] := x[a, c; e, b] * y[e, c; r]);
    let _ = planar!(&mut engine, [a, d; c] := x[a, b, c, d] * conj(y)[b;]);
    let _ = planar!(&mut engine, [a; n] := x[a, q; b] * gr[b, n; r] * o[r; q]);
    let _ = planar!(&mut engine, [a; e] := x[a; b] * y[c; d] * z[c, b, d; e]);
    let _ = planar!(&mut engine, [a, c; d, b] := x[a; b] * y[c; d]);
}
