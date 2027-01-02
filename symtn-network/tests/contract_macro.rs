//! `contract!`: every written form builds the same `Network` as the
//! equivalent `Network::new` call and returns the same result.
//!
//! "Same `Network`" is observed through the process's plan cache, whose key
//! hashes every `Network` field (labels, `conj`, splits, output, output
//! split): after the macro plans once (a miss), the equivalent
//! `Network::new` contraction is a hit and adds no entry. A `Network` that
//! differs only in its output split misses, which shows the check
//! discriminates.

use symtn::sector::charge;
use symtn::Engine;

use symtn::error::OperationError;
use symtn::sector::U1;
use symtn::{Complex64, Dest, Error, GradedSpace, Tensor};
use symtn_network::{contract, network, plan_cache, Network, NetworkOperand};

use crate::braiding_probe::{ProbeSector, RealBraidingProbe};
use crate::counting_alloc::measure_matching;
use crate::errors::Rejection;
use crate::legs::{fz2_leg, su2_leg_2_2_1};
use crate::numerics::assert_nonzero_slices_close;

/// Asserts the call ran exactly one more contraction through an existing
/// cached plan (`hit`) or through a new one.
fn assert_cache(before: (u64, u64), hit: bool) {
    let stats = plan_cache::stats();
    let expected = if hit {
        (before.0 + 1, before.1)
    } else {
        (before.0, before.1 + 1)
    };
    assert_eq!((stats.hits, stats.misses), expected);
}

fn counts() -> (u64, u64) {
    let stats = plan_cache::stats();
    (stats.hits, stats.misses)
}

struct Svd<T> {
    u: T,
}

/// `[i; k] := (svd.u)[i; s] * conj(w.first()?)[k; s]`: a parenthesized
/// field chain and a general expression whose `?` is the caller's.
fn parenthesized<T: NetworkOperand>(engine: &mut dyn Engine, svd: &Svd<T>, w: &[T]) -> Option<T> {
    contract!(engine, [i; k] := (svd.u)[i; s] * conj(w.first()?)[k; s]).ok()
}

macro_rules! forms {
    ($name:ident, $d:ty, $space:expr) => {
        #[test]
        fn $name() {
            let _cache = crate::plan_cache_serial();
            let engine = &mut symtn::CpuEngine::serial();
            let v = $space;
            let rand = |engine: &mut dyn Engine, codomain: &[&_], domain: &[&_], seed| {
                Tensor::<_, $d>::rand_with_seed(engine,
                    codomain.iter().copied(),
                    domain.iter().copied(),
                    seed,
                )
                .unwrap()
            };
            let a = rand(engine, &[&v], &[&v], 1);
            let b = rand(engine, &[&v], &[&v], 2);

            // `:=` with `;` on every list.
            let before = counts();
            let c = contract!(engine, [i; k] := a[i; j] * b[j; k]).unwrap();
            assert_cache(before, false);
            let before = counts();
            let expected = Network::new(
                [["i", "j"], ["j", "k"]],
                [false, false],
                [1, 1],
                ["i", "k"],
                Some(1),
            )
            .unwrap()
            .contract(engine, &[&a, &b])
            .unwrap();
            assert_cache(before, true);
            assert_eq!((c.codomain(), c.domain()), (expected.codomain(), expected.domain()));
            assert_eq!(c.dense_data().unwrap(), expected.dense_data().unwrap());

            // A nested tuple field chain (`0.0` lexes as one float) is the
            // same operand.
            let tup = ((a.clone(),),);
            let before = counts();
            let nested = contract!(engine, [i; k] := tup.0.0[i; j] * b[j; k]).unwrap();
            assert_cache(before, true);
            assert_eq!(nested.dense_data().unwrap(), expected.dense_data().unwrap());

            // An output without `;`: every output leg in the codomain;
            // labels separated by spaces build the same network.
            let x = rand(engine, &[&v], &[&v], 3);
            let y = rand(engine, &[&v], &[&v, &v], 4);
            let before = counts();
            let t = contract!(engine, [a, b, c] := x[a; i] * y[i; b, c]).unwrap();
            assert_cache(before, false);
            let before = counts();
            let spaced = contract!(engine, [a b c] := x[a; i] * y[i; b c]).unwrap();
            assert_cache(before, true);
            let all_codomain = |engine: &mut dyn Engine, output_split| {
                Network::new(
                    [vec!["a", "i"], vec!["i", "b", "c"]],
                    [false, false],
                    [1, 1],
                    ["a", "b", "c"],
                    output_split,
                )
                .unwrap()
                .contract(engine, &[&x, &y])
                .unwrap()
            };
            let before = counts();
            let expected = all_codomain(engine, None);
            assert_cache(before, true);
            assert_eq!((t.codomain_rank(), t.domain_rank()), (3, 0));
            assert_eq!(t.dense_data().unwrap(), expected.dense_data().unwrap());
            assert_eq!(spaced.dense_data().unwrap(), expected.dense_data().unwrap());
            // Negative control: an explicit output split is another network.
            let before = counts();
            all_codomain(engine, Some(3));
            assert_cache(before, false);

            // No left-hand side: the scalar, through the rank-0 tensor.
            let psi = rand(engine, &[&v], &[&v, &v], 5);
            let h = rand(engine, &[&v], &[&v], 6);
            let before = counts();
            let e: $d = contract!(engine, conj(psi)[p; l, r] * h[p; q] * psi[q; l, r]).unwrap();
            assert_cache(before, false);
            let before = counts();
            let expected = Network::new(
                [vec!["p", "l", "r"], vec!["p", "q"], vec!["q", "l", "r"]],
                [true, false, false],
                [1, 1, 1],
                Vec::<&str>::new(),
                None,
            )
            .unwrap()
            .contract(engine, &[&psi, &h, &psi])
            .unwrap();
            assert_cache(before, true);
            assert_eq!(e, expected.scalar(engine).unwrap());

            // `[] :=` keeps the rank-0 tensor; its network is the scalar's.
            let before = counts();
            let rank0 = contract!(engine, [] := conj(psi)[p; l, r] * h[p; q] * psi[q; l, r]).unwrap();
            assert_cache(before, true);
            assert_eq!(rank0.rank(), 0);
            assert_eq!(rank0.scalar(engine).unwrap(), e);

            // Operand expressions: a parenthesized field chain, a bare field
            // chain, and a `?` expression yielding a reference.
            let svd = Svd { u: a.clone() };
            let w = vec![b.clone()];
            let before = counts();
            let d = parenthesized(engine, &svd, &w).unwrap();
            assert_cache(before, false);
            let before = counts();
            let bare = contract!(engine, [i; k] := svd.u[i; s] * conj(w[0])[k; s]).unwrap();
            assert_cache(before, true);
            let before = counts();
            let expected = Network::new(
                [["i", "s"], ["k", "s"]],
                [false, true],
                [1, 1],
                ["i", "k"],
                Some(1),
            )
            .unwrap()
            .contract(engine, &[&a, &b])
            .unwrap();
            assert_cache(before, true);
            assert_eq!(d.dense_data().unwrap(), expected.dense_data().unwrap());
            assert_eq!(bare.dense_data().unwrap(), expected.dense_data().unwrap());

            // Every operand's split is checked at run time, before the plan
            // lookup: a misplaced `;`, and a list without `;` (all codomain)
            // on a tensor with a domain leg.
            let before = counts();
            let misplaced = contract!(engine, [i, k] := a[i, j;] * b[j; k]).unwrap_err();
            assert!(
                misplaced
                    .to_string()
                    .contains("operand 0 puts 2 label(s) before `;` but the tensor's codomain rank is 1"),
                "{misplaced}"
            );
            let unsplit = contract!(engine, [i; k] := a[i; j] * b[j, k]).unwrap_err();
            assert!(
                unsplit
                    .to_string()
                    .contains("operand 1 puts 2 label(s) before `;` but the tensor's codomain rank is 1"),
                "{unsplit}"
            );
            assert_eq!(counts(), before);
        }
    };
}

fn u1() -> GradedSpace<U1> {
    GradedSpace::new(U1, [(charge(-1), 1), (charge(0), 2), (charge(1), 3)]).unwrap()
}

forms!(u1_f64_forms_match_network_new, f64, u1());
forms!(su2_c64_forms_match_network_new, Complex64, su2_leg_2_2_1());

/// One operand as it is, permuted, conjugated and as a lazy adjoint, three
/// operands, a rank-0 result, and `Network::contract_into` with general
/// coefficients, on the leg `$leg`.
macro_rules! destination_test {
    ($name:ident, $d:ty, $leg:expr) => {
        #[test]
        fn $name() {
            let _cache = crate::plan_cache_serial();
            let engine = &mut symtn::CpuEngine::serial();
            let v = &$leg;
            let x = Tensor::<_, $d>::rand_with_seed(engine, [v, v], [v], 1).unwrap();
            let h = Tensor::<_, $d>::rand_with_seed(engine, [v, v], [v, v], 2).unwrap();
            check_destinations!(contract, engine, $d, [a, b; r], x[a, b; r]);
            check_destinations!(contract, engine, $d, [r, a; b], x[a, b; r]);
            check_destinations!(contract, engine, $d, [r; a, b], conj(x)[a, b; r]);
            check_destinations!(
                contract,
                engine,
                $d,
                [b, ip; i, d],
                h[a, b; c, d] * x[l, c; i] * conj(x)[l, a; ip]
            );
            check_destinations!(contract, engine, $d, [], x[a, b; r] * conj(x)[a, b; r]);
            let adjoint = x.adjoint(engine).unwrap();
            check_destinations!(contract, engine, $d, [r; a, b], adjoint[r; a, b]);

            let (alpha, beta) = (<$d>::from(0.75), <$d>::from(-1.5));
            let (network, operands) = network!([a, b; i] := h[a, b; c, d] * x[c, d; i]);
            let new = network.contract(engine, &operands).unwrap();
            let mut out = x.scale(engine, <$d>::from(1.0)).unwrap();
            network
                .contract_into(engine, &operands, Dest::scaled(&mut out, alpha, beta))
                .unwrap();
            let want = new.axpby(engine, alpha, &x, beta).unwrap();
            assert_nonzero_slices_close(
                "alpha and beta",
                out.dense_data().unwrap(),
                want.dense_data().unwrap(),
                8,
            );
        }
    };
}

destination_test!(u1_destinations, f64, u1());
destination_test!(su2_destinations, Complex64, su2_leg_2_2_1());
destination_test!(
    fermionic_destinations,
    Complex64,
    fz2_leg(&[(false, 2), (true, 3)])
);

/// `c[i; k] += a[i; j] * b[j; k]` under the bound that `symtn`'s
/// `TensorStore` names for `contract!`.
fn add_product<R, D, S>(
    engine: &mut dyn Engine,
    c: &mut Tensor<R, D, S>,
    a: &Tensor<R, D, S>,
    b: &Tensor<R, D, S>,
) -> Result<(), Error>
where
    Tensor<R, D, S>: NetworkOperand<Error = Error>,
{
    contract!(engine, c[i; k] += a[i; j] * b[j; k])
}

/// A destination form runs the plan of the new tensor, and once warm makes no
/// tensor for the result.
#[test]
fn destination_shares_the_plan_and_allocates_no_output() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::CpuEngine::serial();
    let [l, m, r] = [5, 7, 11].map(|dim| GradedSpace::new(U1, [(charge(0), dim)]).unwrap());
    let a = Tensor::<_, f64>::rand_with_seed(engine, [&l], [&m], 1).unwrap();
    let b = Tensor::<_, f64>::rand_with_seed(engine, [&m], [&r], 2).unwrap();
    let output = 5 * 11 * std::mem::size_of::<f64>();

    let before = counts();
    let mut c = contract!(engine, [i; k] := a[i; j] * b[j; k]).unwrap();
    assert_cache(before, false);
    let before = counts();
    contract!(engine, c[i; k] = a[i; j] * b[j; k]).unwrap();
    assert_cache(before, true);
    let before = counts();
    add_product(engine, &mut c, &a, &b).unwrap();
    assert_cache(before, true);

    let (result, new) = measure_matching(
        output..=output,
        || contract!(engine, [i; k] := a[i; j] * b[j; k]),
    );
    result.unwrap();
    assert!(new.matched_calls > 0);
    let (result, into) = measure_matching(
        output..=output,
        || contract!(engine, c[i; k] = a[i; j] * b[j; k]),
    );
    result.unwrap();
    assert_eq!(into.matched_calls, 0);
}

#[test]
fn refused_destination_is_unchanged() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::CpuEngine::serial();
    let (v, w) = (u1(), GradedSpace::new(U1, [(charge(0), 2)]).unwrap());
    let a = Tensor::<_, f64>::rand_with_seed(engine, [&v], [&v], 1).unwrap();
    let b = Tensor::<_, f64>::rand_with_seed(engine, [&v], [&v], 2).unwrap();
    let original = Tensor::<_, f64>::rand_with_seed(engine, [&v], [&w], 3).unwrap();
    let mut c = Tensor::<_, f64>::rand_with_seed(engine, [&v], [&w], 3).unwrap();

    // Before the plan lookup.
    let before = counts();
    assert!(contract!(engine, c[i, k] = a[i; j] * b[j; k])
        .is_invalid_argument("the destination puts 2 label(s) before `;`"));
    assert!(contract!(engine, c[] = a[i; j] * b[j; i])
        .is_invalid_argument("the destination has 0 labels but tensor rank 2"));
    assert_eq!(counts(), before);

    // By the last operation, after the first contraction or without one.
    let space_mismatch = |result: Result<(), Error>| {
        matches!(result, Err(Error::Operation(operation))
            if matches!(*operation, OperationError::SpaceMismatch { .. }))
    };
    assert!(space_mismatch(
        contract!(engine, c[i; l] += a[i; j] * b[j; k] * a[k; l])
    ));
    assert!(space_mismatch(contract!(engine, c[i; j] -= a[i; j])));
    assert_eq!(c.dense_data().unwrap(), original.dense_data().unwrap());

    let mut shared = a.clone();
    let result = contract!(engine, shared[i; k] = a[i; j] * b[j; k]);
    assert!(matches!(result, Err(Error::DestinationShared)));
    assert_eq!(shared.dense_data().unwrap(), a.dense_data().unwrap());
}

/// One operand in its own order needs no braiding, into a destination as into
/// a new tensor.
#[test]
fn anyonic_copy_into_a_destination() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::CpuEngine::serial();
    let v = &GradedSpace::new(RealBraidingProbe::<true>, [(ProbeSector, 2)]).unwrap();
    let x = Tensor::<_, f64>::rand_with_seed(engine, [v], [v], 1).unwrap();
    check_destinations!(contract, engine, f64, [i; j], x[i; j]);
}
