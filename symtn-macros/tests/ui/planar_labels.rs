use symtn_macros::planar;

fn main() {
    let _ = planar!([i; k] := a[i; j] * b[j; k]);
    let _ = planar!(&mut engine, c[i; k] := a[i; j] * b[j; k]);
    let _ = planar!(&mut engine, [i; j] := a[i; j] * b[j; k]);
    let _ = planar!(&mut engine, a[i; j] * b[j; k]);
}
