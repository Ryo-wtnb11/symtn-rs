use symtn_macros::{contract, network};

fn main() {
    let _ = contract!(&mut engine, [i; k] = a[i; j] * b[j; k]);
    let _ = contract!(&mut engine, conj(c)[k; i] += a[i; j] * b[j; k]);
    let _ = contract!(&mut engine, x -= a[i; j] * b[j; i]);
    let _ = network!(c[i; k] = a[i; j] * b[j; k]);
}
