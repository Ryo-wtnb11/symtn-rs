use symtn_macros::planar;

fn main() {
    let _ = planar!(&mut engine, [i; k] := 2.0 * a[i; j] * b[j; k]);
    let _ = planar!(&mut engine, [i; k] := (x * y) * a[i; j] * b[j; k]);
    let _ = planar!(&mut engine, [i; k] := (v[0]) * a[i; j] * b[j; k]);
    let _ = planar!(&mut engine, [i; k] := a[i; j] * b[j; k] + c[i; k]);
    let _ = planar!(&mut engine, [i; k] := a[i; j] * (b[j; k] - c[j; k]));
    let _ = planar!(&mut engine, [i; j] := a[i; j]);
    let _ = planar!(&mut engine, c[i; k] = a[i; j] * b[j; k]);
    let _ = planar!(&mut engine, c[i; k] += a[i; j] * b[j; k]);
    let _ = planar!(&mut engine, c[i; k] -= a[i; j] * b[j; k]);
    let _ = planar!(&mut engine, [i; k] = a[i; j] * b[j; k]);
    let _ = planar!(&mut engine, [a, b; c, d] := x[a, b; k, l] * tau[k, l; c, d]);
    let _ = planar!(&mut engine, [; k] := a[i, j; i] * b[j; k]);
}
