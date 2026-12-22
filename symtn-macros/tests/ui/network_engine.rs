use symtn_macros::network;

fn main() {
    let _ = network!(&mut engine, [i; k] := a[i; j] * b[j; k]);
}
