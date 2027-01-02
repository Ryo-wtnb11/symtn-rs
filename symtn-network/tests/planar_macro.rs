//! `planar!`: what the expansion does with tensors and expressions. How
//! labels become axis numbers, and every compile error, are tested in
//! `symtn-macros`.

use symtn::sector::{object, Anyon};
use symtn::{Complex64, ContractSpec, Engine, GradedSpace, Tensor};
use symtn_network::planar;

use crate::errors::Rejection;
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
