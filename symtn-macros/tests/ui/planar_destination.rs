use symtn_macros::planar;

fn main() {
    let _ = planar!(&mut engine, [i; k] = a[i; j] * b[j; k]);
    let _ = planar!(&mut engine, [i; k] += a[i; j] * b[j; k]);
    let _ = planar!(&mut engine, conj(c)[k; i] = a[i; j] * b[j; k]);
    let _ = planar!(&mut engine, x -= a[i; j] * b[j; i]);
    let _ = planar!(&mut engine, (c[i; j] * d[j; k]) = a[i; j] * b[j; k]);
    let _ = planar!(&mut engine, c[l, i; r] += x[i, l; r]);
    let _ = planar!(&mut engine, c[i; j] -= a[i; j] * b[j; k]);
    let _ = planar!(&mut engine, c[i, k] = a[i; k] - b[i; k]);
}
