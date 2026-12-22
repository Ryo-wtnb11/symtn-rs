//! The specific heat of the 2D classical Ising model through a truncated
//! tensor renormalization group, differentiated at second order.

use std::f64::consts::PI;

use super::factor::{assert_oracle, Oracle, STRICT};
use super::*;
use crate::sector::{ZNFusionRule, ZNIrrep};

type Constant = TensorMap<ZNFusionRule, f64>;

/// TRG steps: `2⁸` sites, the last at weight `2⁻⁸`.
const STEPS: i32 = 8;

/// `lnZ` per site of TNRKit's TRG at bond dimension 8 from `T(β) = e^{2β} P
/// + e^{−2β} Q + R`, and the kept dimensions per sector of every bond, in
/// order. Each `n_k = T[1 2; 2 1]` is TNRKit's `finalize!` without `norm`
/// (asserted positive); `lnZ = Σ_k 2^{−k} ln n_k`.
fn trg_ln_z(
    s: &mut AdSession<'_>,
    beta: &AdScalar,
    [p, q, r]: &[Constant; 3],
) -> Result<(AdScalar, Vec<Vec<usize>>), Error> {
    let up = beta.mul(s, 2.0)?.exp(s)?;
    let down = beta.mul(s, -2.0)?.exp(s)?;
    let (p, q, r) = (
        s.constant(p)?.scale(s, &up)?,
        s.constant(q)?.scale(s, &down)?,
        s.constant(r)?,
    );
    let mut t = p.axpby(s, 1.0, &q, 1.0)?.axpby(s, 1.0, &r, 1.0)?;
    let trunc = Truncation::rank(8).and(Truncation::relative_inf_cutoff(1e-12)?);
    let (mut ln_z, mut kept) = (None::<AdScalar>, Vec::new());
    for k in 0..=STEPS {
        let n = t.permute(s, &[0, 1], &[3, 2])?.tr(s)?;
        assert!(s.value(&n)?.re > 0.0, "n_{k} is not positive");
        let inverse = n.recip(s)?;
        t = t.scale(s, &inverse)?;
        let term = n.ln(s)?.mul(s, 0.5_f64.powi(k))?;
        ln_z = Some(match ln_z {
            None => term,
            Some(sum) => sum.add(s, &term)?,
        });
        if k == STEPS {
            break;
        }
        let mut split = |s: &mut AdSession<'_>, rows: &[usize], cols: &[usize]| {
            let (f, found) = t.svd_trunc(s, rows, cols, &trunc)?;
            kept.push(found.selection.subspace().degeneracies().to_vec());
            let root = f.s.diagonal_pow(s, 0.5)?;
            Ok::<_, Error>((f.u.compose(s, &root)?, root.compose(s, &f.vh)?))
        };
        // `A (W S ← b)`, `B (b ← N E)`, `C (S E ← b')`, `D (b' ← W N)`.
        let (a, b) = split(s, &[0, 1], &[2, 3])?;
        let (c, d) = split(s, &[1, 3], &[0, 2])?;
        let spec = |lhs, rhs, codomain, domain| ContractSpec {
            lhs,
            rhs,
            codomain,
            domain,
        };
        // `X (B.b, D.b' ← D.N, B.N)` over `D.W–B.E`.
        let x = d.contract(s, &b, &spec(&[1], &[2], &[2, 0], &[1, 3]))?;
        // `Y (A.S, C.S ← C.b', A.b)` over `C.E–A.W`.
        let y = c.contract(s, &a, &spec(&[1], &[0], &[2, 0], &[1, 3]))?;
        t = x.contract(s, &y, &spec(&[2, 3], &[0, 1], &[0, 1], &[2, 3]))?;
    }
    Ok((ln_z.expect("at least one normalization"), kept))
}

/// Onsager's `∂lnZ/∂β` and `∂²lnZ/∂β²` per site of the square-lattice Ising
/// model, `J = 1`, with `K(κ)`, `E(κ)` by the arithmetic–geometric mean.
fn onsager(beta: f64) -> [f64; 2] {
    let (c, s) = ((2.0 * beta).cosh(), (2.0 * beta).sinh());
    let (kappa, kappa_p) = (2.0 * s / (c * c), 2.0 * (s / c).powi(2) - 1.0);
    let (mut a, mut b, mut cn) = (1.0_f64, (1.0 - kappa * kappa).sqrt(), kappa);
    let (mut sum, mut weight) = (0.0, 0.5);
    while cn.abs() > 1e-17 {
        sum += weight * cn * cn;
        (a, b, cn) = ((a + b) / 2.0, (a * b).sqrt(), (a - b) / 2.0);
        weight *= 2.0;
    }
    let big_k = PI / (2.0 * a);
    let big_e = big_k * (1.0 - sum);
    let coth = c / s;
    [
        coth * (1.0 + 2.0 / PI * kappa_p * big_k),
        2.0 / PI
            * coth
            * coth
            * (2.0 * big_k - 2.0 * big_e - (1.0 - kappa_p) * (PI / 2.0 + kappa_p * big_k)),
    ]
}

/// The 2D classical Ising model (`J = 1`, periodic) as TNRKit's ℤ₂ tensor
/// `T[W S; N E]` on `V = 0 ⊕ 1`: entries `2c²`, `2cs`, `2s²` (`c = cosh
/// β`, `s = sinh β`) where `n = 0, 2, 4` legs are odd, built as `e^{2β} P +
/// e^{−2β} Q + R` from the odd count so only tracked `exp`, `scale` and
/// `axpby` touch `β`. Eight steps of TNRKit's TRG: normalize by
/// `n = T[1 2; 2 1]`; split `T` twice by `svd_trunc` into `U√S | √S Vᴴ`
/// (rows `W S` and `S E`, the transposed split); contract the four halves to
/// the new `T`; `lnZ = Σ_k 2^{−k} ln n_k`. Two deviations: the truncation
/// also cuts values below `1e-12` of the largest (steps 1 and 3 are exactly
/// rank-deficient, and `√σ` has no derivative at zero; the kept values are
/// `O(1e-2)` or larger), and `n` is used without `norm` since it is positive.
/// The first-order `jvp` records no caution: its check judges only the
/// gauge reaching the kept vectors. The second-order passes read the compact
/// factors and caution on the spectrum the cut discards (zeros past the
/// rank, near-degenerate discarded values); oracle (a) checks the kept
/// factors' derivatives, so those cautions are not asserted.
///
/// `∂²lnZ/∂β²` by `jvp(jvp)`, `jvp(grad)` and `grad(grad)` at `β = 0.3` and
/// `0.6` (`β_c ≈ 0.4407`) against two oracles. (a) The Richardson central
/// difference of the AD first derivative of the same program, under the
/// workspace tolerance at `χ⁴ = 4096` terms and `4/STEP` conditioning
/// (`1.8e-9`, `3.5e-9`): `lnZ'` is not polynomial in the step, so the
/// Richardson remainder is real, about `1.8e-10` and `6.8e-11`, inside the
/// bound. It needs a kept set that does not change across the displaced
/// evaluations, which is asserted. (b) Onsager's closed form for the first
/// and second derivative within `1e-3` relative: truncation and finite-size
/// error of `χ = 8` at 256 sites, about `2e-4`; seven steps would miss by
/// `1e-2`. More steps add no physics and only push the degenerate
/// corner-double-line spectrum through the cut.
#[test]
fn trg_specific_heat() {
    let engine = &mut CpuEngine::serial();
    let (leg, runtime) = (z2_leg(1, 1), Runtime::new());
    let odd = ZNIrrep::new(1, 2).unwrap();
    let weights = [[0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [1.0, 0.0, -1.0]].map(|w| {
        Constant::from_subblock_fn(engine, &runtime, [&leg; 2], [&leg; 2], |trees, _| {
            let odd_legs = (trees.codomain_uncoupled().iter())
                .chain(trees.domain_uncoupled())
                .filter(|sector| **sector == odd)
                .count();
            w[odd_legs / 2]
        })
        .unwrap()
    });
    for beta_value in [0.3, 0.6] {
        let (first, seconds, kept) = AdRuntime::new()
            .unwrap()
            .session(engine, |s| {
                s.set_factorization_tol(STRICT)?;
                let beta = s.scalar_variable(beta_value)?;
                let (ln_z, kept) = trg_ln_z(s, &beta, &weights)?;
                let forward = s.jvp(&ln_z, &beta, &1.0)?;
                assert_eq!(s.cautions(), [], "jvp at β = {beta_value}");
                let reverse = s.grad(&ln_z, &beta)?;
                let seconds = [
                    s.jvp(&forward, &beta, &1.0)?,
                    s.jvp(&reverse, &beta, &1.0)?,
                    s.grad(&reverse, &beta)?,
                ];
                Ok::<_, Error>((
                    [s.value(&forward)?.re, s.value(&reverse)?.re],
                    seconds.map(|second| s.value(&second).unwrap().re),
                    kept,
                ))
            })
            .unwrap();
        let oracle = Oracle::central(richardson_scaled(|h| {
            let (derivative, displaced) = AdRuntime::new()
                .unwrap()
                .session(engine, |s| {
                    s.set_factorization_tol(STRICT)?;
                    let beta = s.scalar_variable(beta_value + h)?;
                    let (ln_z, kept) = trg_ln_z(s, &beta, &weights)?;
                    let forward = s.jvp(&ln_z, &beta, &1.0)?;
                    Ok::<_, Error>((s.value(&forward)?, kept))
                })
                .unwrap();
            assert_eq!(displaced, kept, "kept set at β = {beta_value} + {h}");
            derivative
        }));
        for (what, got) in ["jvp(jvp)", "jvp(grad)", "grad(grad)"]
            .into_iter()
            .zip(seconds)
        {
            assert_oracle(what, got, oracle, 4096, 4.0 / STEP);
        }
        let [want_first, want_second] = onsager(beta_value);
        for (what, got, want) in [
            ("jvp", first[0], want_first),
            ("grad", first[1], want_first),
        ]
        .into_iter()
        .chain(seconds.map(|got| ("second", got, want_second)))
        {
            let error = (got - want) / want;
            assert!(
                error.abs() <= 1e-3,
                "{what} at β = {beta_value}: {got} against Onsager {want} ({error:e})"
            );
        }
    }
}
