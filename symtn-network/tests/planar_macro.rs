//! `planar!`: what the expansion does with tensors and expressions. How
//! labels become axis numbers, and every compile error, are tested in
//! `symtn-macros`.

use symtn::error::OperationError;
use symtn::sector::{object, Anyon};
use symtn::{Complex64, ContractSpec, Dest, Engine, Error, GradedSpace, Tensor};
use symtn_network::planar;

use crate::errors::Rejection;
use crate::legs::{fz2_leg, su2_leg, u1_leg};
use crate::numerics::assert_nonzero_slices_close;

type T = Tensor<Anyon, Complex64>;

/// Two units and three tau.
fn leg() -> GradedSpace<Anyon> {
    GradedSpace::new(Anyon::fibonacci(), [(object(0), 2), (object(1), 3)]).unwrap()
}

fn tensor(engine: &mut dyn Engine, codomain: usize, domain: usize, seed: u64) -> T {
    let leg = leg();
    T::rand_with_seed(engine, vec![&leg; codomain], vec![&leg; domain], seed).unwrap()
}

fn assert_same(actual: &T, expected: &T) {
    assert_eq!(actual.codomain_rank(), expected.codomain_rank());
    assert_eq!(actual.dense_data().unwrap(), expected.dense_data().unwrap());
}

#[test]
fn anyonic_contraction_runs_planar_contract() {
    let engine = &mut symtn::CpuEngine::serial();
    let v = leg();
    let h = tensor(engine, 2, 2, 1);
    let theta = T::rand_with_seed(engine, [&v, &v], [&v, &v.dual().unwrap()], 2).unwrap();
    let next = planar!(engine, [l, a; r, b] := h[a, b; c, d] * theta[l, c; r, d]).unwrap();
    let spec = ContractSpec::new(&[3, 2], &[3, 1], &[2, 0], &[3, 1]);
    assert_same(&next, &h.planar_contract(engine, &theta, spec).unwrap());
}

#[test]
fn products_run_in_written_order() {
    let engine = &mut symtn::CpuEngine::serial();
    let (h, x) = (tensor(engine, 2, 2, 1), tensor(engine, 2, 1, 2));
    let bond = planar!(
        engine,
        [ip, b; i, d] := h[a, b; c, d] * x[l, c; i] * conj(x)[l, a; ip]
    );
    let hx = ContractSpec::new(&[2], &[1], &[0, 1, 2], &[3, 4]);
    let hx = h.planar_contract(engine, &x, hx).unwrap();
    let spec = ContractSpec::new(&[3, 0], &[1, 2], &[3, 0], &[2, 1]);
    let adjoint = x.adjoint(engine).unwrap();
    let expected = hx.planar_contract(engine, &adjoint, spec).unwrap();
    assert_same(&bond.unwrap(), &expected);
}

/// `x` and `y` share no label; `z` joins them. Contracting `y` with `z` first
/// has no such step.
#[test]
fn outer_product_step() {
    let engine = &mut symtn::CpuEngine::serial();
    let (v, dual) = (leg(), leg().dual().unwrap());
    let (x, y) = (tensor(engine, 1, 1, 1), tensor(engine, 1, 1, 2));
    let z = T::rand_with_seed(engine, [&v, &dual], [&v, &dual], 3).unwrap();
    let chain = planar!(engine, [a; e] := x[a; b] * y[c; d] * z[b, c; e, d]).unwrap();
    let yz = ContractSpec::new(&[0, 1], &[1, 3], &[0], &[1]);
    let yz = y.planar_contract(engine, &z, yz).unwrap();
    let expected = x.compose(engine, &yz).unwrap();
    let [got, want] = [&chain, &expected].map(|tensor| tensor.dense_data().unwrap());
    // An entry is linear in each factor.
    let terms = [&x, &y, &z].map(|tensor| tensor.dense_data().unwrap().len());
    let terms = terms.iter().product();
    assert_nonzero_slices_close("outer step", got, want, terms);
}

#[test]
fn no_left_hand_side_returns_the_scalar() {
    let engine = &mut symtn::CpuEngine::serial();
    let (o, ac) = (tensor(engine, 1, 1, 1), tensor(engine, 2, 1, 2));
    let value: Complex64 = planar!(engine, o[p; q] * ac[l, q; r] * conj(ac)[l, p; r]).unwrap();
    let o_ac = ContractSpec::new(&[1], &[1], &[0], &[1, 2]);
    let o_ac = o.planar_contract(engine, &ac, o_ac).unwrap();
    let all = ContractSpec::new(&[0, 2, 1], &[2, 0, 1], &[], &[]);
    let adjoint = ac.adjoint(engine).unwrap();
    let rank0 = o_ac.planar_contract(engine, &adjoint, all).unwrap();
    assert_eq!(value, rank0.scalar(engine).unwrap());
}

#[test]
fn written_legs_must_match_the_tensor() {
    let engine = &mut symtn::CpuEngine::serial();
    let (x, y) = (tensor(engine, 1, 2, 1), tensor(engine, 1, 1, 2));
    planar!(engine, [a; b, r] := x[a; b, k] * y[k; r]).unwrap();
    assert!(planar!(engine, [a, b; r] := x[a, b; k] * y[k; r])
        .is_invalid_argument("`x` puts 2 label(s) before `;` but the tensor's codomain rank is 1"));
    assert!(planar!(engine, [a; r] := x[a; k] * y[k; r])
        .is_invalid_argument("`x` has 2 labels but tensor rank 3"));
}

struct Site {
    tensor: T,
}

/// An operand may be any expression: a field, a nested `planar!`, a call that
/// uses the engine, or one whose `?` returns the caller's error. Each is
/// evaluated once, in written order.
#[test]
fn operand_expressions() {
    fn run(engine: &mut dyn Engine, site: &Site, more: &[T]) -> Option<T> {
        planar!(engine, [a; c] := conj(site.tensor)[k; a] * (more.first()?)[k; c]).ok()
    }
    let engine = &mut symtn::CpuEngine::serial();
    let (a, b) = (tensor(engine, 1, 1, 1), tensor(engine, 1, 1, 2));
    let bond = ContractSpec::new(&[1], &[0], &[0], &[1]);
    let adjoint = a.adjoint(engine).unwrap();
    let ab = adjoint.planar_contract(engine, &b, bond).unwrap();
    let site = Site { tensor: a };
    assert_same(&run(engine, &site, std::slice::from_ref(&b)).unwrap(), &ab);
    assert!(run(engine, &site, &[]).is_none());

    let mut order = Vec::new();
    let nested = planar!(
        engine,
        [a; d] := ({
            order.push("left");
            planar!(engine, [a; c] := conj(site.tensor)[k; a] * b[k; c]).unwrap()
        })[a; c] * ({
            order.push("right");
            b.adjoint(engine).unwrap()
        })[c; d]
    );
    let b_adjoint = b.adjoint(engine).unwrap();
    assert_same(
        &nested.unwrap(),
        &ab.planar_contract(engine, &b_adjoint, bond).unwrap(),
    );
    assert_eq!(order, ["left", "right"]);
}

/// An operand may have any name: the expansion introduces none of its own.
#[test]
#[allow(non_snake_case)]
fn operand_names() {
    let engine = &mut symtn::CpuEngine::serial();
    let (__SYMTN_STEPS, contract) = (tensor(engine, 1, 1, 1), tensor(engine, 1, 1, 2));
    let product = planar!(engine, [a; c] := __SYMTN_STEPS[a; b] * contract[b; c]).unwrap();
    assert_same(&product, &__SYMTN_STEPS.compose(engine, &contract).unwrap());
}

/// Writes a product with `=` over NaN, and with `+=` and `-=` onto random
/// values, in place, and compares with its new tensor and `axpby`.
macro_rules! check_destinations {
    ($engine:expr, $d:ty, [$($labels:tt)*], $($product:tt)*) => {{
        let what = stringify!($($product)*);
        let new = planar!($engine, [$($labels)*] := $($product)*).unwrap();
        let new = new.materialize($engine).unwrap();
        let (codomain, domain) = (new.codomain(), new.domain());
        let nan = |_: &_, _: &[usize]| <$d>::from(f64::NAN);
        let mut out = Tensor::<_, $d>::from_subblock_fn($engine, &codomain, &domain, nan).unwrap();
        planar!($engine, out[$($labels)*] = $($product)*).unwrap();
        assert_nonzero_slices_close(what, out.dense_data().unwrap(), new.dense_data().unwrap(), 8);

        let old = Tensor::<_, $d>::rand_with_seed($engine, &codomain, &domain, 9).unwrap();
        let one = <$d>::from(1.0);
        for alpha in [one, -one] {
            let mut out = old.scale($engine, one).unwrap();
            let payload = out.dense_data().unwrap().as_ptr();
            if alpha == one {
                planar!($engine, out[$($labels)*] += $($product)*).unwrap();
            } else {
                planar!($engine, out[$($labels)*] -= $($product)*).unwrap();
            }
            assert_eq!(out.dense_data().unwrap().as_ptr(), payload);
            let want = new.axpby($engine, alpha, &old, one).unwrap();
            let (got, want) = (out.dense_data().unwrap(), want.dense_data().unwrap());
            assert_nonzero_slices_close(what, got, want, 8);
        }
    }};
}

/// One, two and three factors, with parentheses and `conj`, on the leg `$leg`.
macro_rules! destination_test {
    ($name:ident, $d:ty, $leg:expr) => {
        #[test]
        fn $name() {
            let engine = &mut symtn::CpuEngine::serial();
            let v = &$leg;
            let x = Tensor::<_, $d>::rand_with_seed(engine, [v, v], [v], 1).unwrap();
            let h = Tensor::<_, $d>::rand_with_seed(engine, [v, v], [v, v], 2).unwrap();
            let y = Tensor::<_, $d>::rand_with_seed(engine, [v], [v], 3).unwrap();
            let id = Tensor::<_, $d>::isomorphism(engine, [v], [v]).unwrap();
            check_destinations!(engine, $d, [b; a, r], x[a, b; r]);
            check_destinations!(engine, $d, [r; a, b], conj(x)[a, b; r]);
            check_destinations!(engine, $d, [b; a, r], (x[a, b; r]));
            check_destinations!(engine, $d, [a, b, d; l, i], h[a, b; c, d] * x[l, c; i]);
            check_destinations!(engine, $d, [l, p; r, q], y[l; r] * id[p; q]);
            check_destinations!(
                engine,
                $d,
                [ip, b; i, d],
                h[a, b; c, d] * x[l, c; i] * conj(x)[l, a; ip]
            );
            check_destinations!(engine, $d, [d; l, p], conj(x)[l, p; a] * (y[b; a] * y[d; b]));
        }
    };
}

destination_test!(u1_destinations, f64, u1_leg(&[(-1, 2), (0, 3), (1, 1)]));
destination_test!(su2_destinations, f64, su2_leg(&[(0, 2), (1, 3)]));
destination_test!(
    fermionic_destinations,
    Complex64,
    fz2_leg(&[(false, 2), (true, 3)])
);
destination_test!(fibonacci_destinations, Complex64, leg());

/// The last step writes as `planar_contract_into` and `transpose_into` do, on
/// every call.
#[test]
fn destination_runs_the_into_operations() {
    let engine = &mut symtn::CpuEngine::serial();
    let (h, x) = (tensor(engine, 2, 2, 1), tensor(engine, 2, 1, 2));
    let spec = ContractSpec::new(&[2], &[1], &[0, 1, 2], &[3, 4]);
    let [mut out, mut expected] = [(); 2].map(|()| h.planar_contract(engine, &x, spec).unwrap());
    let [mut turned, mut by_hand] =
        [(); 2].map(|()| planar!(engine, [b; a, r] := x[a, b; r]).unwrap());
    for _ in 0..2 {
        planar!(engine, out[a, b, d; l, i] += h[a, b; c, d] * x[l, c; i]).unwrap();
        h.planar_contract_into(engine, &x, spec, Dest::accumulate(&mut expected))
            .unwrap();
        assert_same(&out, &expected);
        planar!(engine, turned[b; a, r] += x[a, b; r]).unwrap();
        x.transpose_into(engine, &[1], &[0, 2], Dest::accumulate(&mut by_hand))
            .unwrap();
        assert_same(&turned, &by_hand);

        planar!(engine, out[a, b, d; l, i] = h[a, b; c, d] * x[l, c; i]).unwrap();
        h.planar_contract_into(engine, &x, spec, Dest::overwrite(&mut expected))
            .unwrap();
        assert_same(&out, &expected);
        planar!(engine, turned[b; a, r] = x[a, b; r]).unwrap();
        x.transpose_into(engine, &[1], &[0, 2], Dest::overwrite(&mut by_hand))
            .unwrap();
        assert_same(&turned, &by_hand);
    }
}

#[test]
fn rank_zero_destination() {
    let engine = &mut symtn::CpuEngine::serial();
    let (a, b) = (tensor(engine, 1, 1, 1), tensor(engine, 1, 1, 2));
    let value = planar!(engine, a[i; j] * b[j; i]).unwrap();
    let mut s = planar!(engine, [] := a[i; j] * b[j; i]).unwrap();
    planar!(engine, s[] += a[i; j] * b[j; i]).unwrap();
    assert_eq!(s.scalar(engine).unwrap(), value + value);
}

/// What a single factor returns may share its operand's data or read it
/// lazily, and is then no destination; `materialize` and `scale` give a
/// tensor that is one.
#[test]
fn single_factor_result_as_destination() {
    let engine = &mut symtn::CpuEngine::serial();
    let y = tensor(engine, 1, 1, 1);
    let mut shared = planar!(engine, [a; b] := y[a; b]).unwrap();
    let mut lazy = planar!(engine, [b; a] := conj(y)[a; b]).unwrap();
    let refused = planar!(engine, shared[a; b] += y[a; b]);
    assert!(matches!(refused, Err(Error::DestinationShared)));
    let refused = planar!(engine, lazy[a; b] += y[a; b]);
    assert!(matches!(refused, Err(Error::UnsupportedDestination { .. })));
    for tensor in [shared, lazy] {
        let owned = tensor.materialize(engine).unwrap();
        let mut owned = owned.scale(engine, Complex64::new(1.0, 0.0)).unwrap();
        planar!(engine, owned[a; b] += y[a; b]).unwrap();
    }
}

/// A destination is a tensor, a mutable reference to one, or a place, and an
/// operand expression may read it before it is written.
#[test]
fn destination_places() {
    fn through_reference(engine: &mut dyn Engine, out: &mut T, a: &T, b: &T) {
        planar!(engine, out[i; k] = a[i; j] * b[j; k]).unwrap();
    }
    let engine = &mut symtn::CpuEngine::serial();
    let (a, b) = (tensor(engine, 1, 1, 1), tensor(engine, 1, 1, 2));
    let ab = a.compose(engine, &b).unwrap();
    let mut site = Site {
        tensor: a.zeros_like(engine).unwrap(),
    };
    through_reference(engine, &mut site.tensor, &a, &b);
    assert_same(&site.tensor, &ab);
    let mut sites = [site];
    planar!(
        engine,
        (sites[0].tensor)[i; k] = (sites[0].tensor.compose(engine, &a).unwrap())[i; j] * b[j; k]
    )
    .unwrap();
    let aba = ab.compose(engine, &a).unwrap();
    assert_same(&sites[0].tensor, &aba.compose(engine, &b).unwrap());
}

#[test]
fn refused_destination_is_unchanged() {
    let engine = &mut symtn::CpuEngine::serial();
    let (a, b) = (tensor(engine, 1, 1, 1), tensor(engine, 1, 1, 2));
    let space_mismatch = |result: Result<(), Error>| {
        matches!(result, Err(Error::Operation(operation))
            if matches!(*operation, OperationError::SpaceMismatch { .. }))
    };
    let tau = GradedSpace::new(Anyon::fibonacci(), [(object(1), 1)]).unwrap();
    let [original, mut out] =
        [(); 2].map(|()| T::rand_with_seed(engine, [&leg()], [&tau], 3).unwrap());
    assert!(space_mismatch(planar!(
        engine,
        out[i; l] += a[i; j] * b[j; k] * a[k; l]
    )));
    assert!(space_mismatch(planar!(engine, out[j; i] = a[i; j])));
    assert!(planar!(engine, out[i; k] -= a[i, j;] * b[j; k])
        .is_invalid_argument("`a` puts 2 label(s) before `;` but the tensor's codomain rank is 1"));
    // The destination's legs are checked by name before the first step.
    assert!(planar!(engine, out[i, l] = a[i; j] * b[j; k] * a[k; l])
        .is_invalid_argument("the destination `out` puts 2 label(s) before `;`"));
    assert!(planar!(engine, out[] = a[i; j] * b[j; i])
        .is_invalid_argument("the destination `out` has 0 labels but tensor rank 2"));
    assert_same(&out, &original);

    let mut shared = a.clone();
    let result = planar!(engine, shared[i; k] = a[i; j] * b[j; k]);
    assert!(matches!(result, Err(Error::DestinationShared)));
    assert_same(&shared, &a);
}
