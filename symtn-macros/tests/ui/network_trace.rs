use symtn_macros::network;

fn main() {
    let _ = network!([i] := a[i, j, j]);
}
