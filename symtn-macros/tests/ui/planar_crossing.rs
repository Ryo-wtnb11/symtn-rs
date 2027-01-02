use symtn_macros::planar;

fn main() {
    let _ = planar!(&mut engine, [a, b; l, r] := h[a, b; c, d] * theta[l, d; r, c]);
    let _ = planar!(&mut engine, [a, b; r] := x[a, c; e, b] * y[e, c; r]);
    let _ = planar!(&mut engine, [a, d; c] := x[a, b, c, d] * conj(y)[b;]);
}
