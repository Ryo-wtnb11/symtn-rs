use symtn_macros::planar;

fn main() {
    let _ = planar!(&mut engine, [i; l] := a[i; j] * b[j; k] * c[k; l]);
    let _ = planar!(&mut engine, [i; l] := a[i; j] * (b[j; k] * c[k; l]));
    let _ = planar!(&mut engine, [i; k] := 2.0 * a[i; j] * b[j; k]);
    let _ = planar!(&mut engine, [i; k] := a[i; j] * b[j; k] + c[i; k]);
    let _ = planar!(&mut engine, [i; j] := a[i; j]);
    let _ = planar!(&mut engine, [i, k; l, j] := a[i; j] * b[k; l]);
    let _ = planar!(&mut engine, a[i; j] * b[j; i]);
    let _ = planar!(&mut engine, c[i; k] = a[i; j] * b[j; k]);
    let _ = planar!(&mut engine, c[i; k] += a[i; j] * b[j; k]);
    let _ = planar!(&mut engine, c[i; k] -= a[i; j] * b[j; k]);
    let _ = planar!(&mut engine, [i; k] = a[i; j] * b[j; k]);
    let _ = planar!(&mut engine, [a, b; c, d] := x[a, b; k, l] * tau[k, l; c, d]);
    let _ = planar!(&mut engine, [; k] := a[i, j; i] * b[j; k]);
}
