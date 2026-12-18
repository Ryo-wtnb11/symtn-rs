//! Tracked [`Network::contract`] and `contract!` against independent
//! oracles: central differences of the untracked network, read through
//! TensorKit's dimension-weighted inner product written out here from the
//! blocks and hand-coded quantum dimensions (U(1), `ℤ₂ᶠ × U(1)`: 1; SU(2):
//! `2j + 1`; SU(3): Weyl's formula); and the pairwise tracked contractions of
//! the plan the network ran, written out step by step.

use std::sync::Arc;

use symtn::sector::{
    FermionParityFusionRule, FermionParityIrrep, GroupId, LieGroupFusionRule, LieIrrep,
    ProductFusionRule, ProductSector, U1FusionRule, U1Irrep,
};
use symtn::typed::{AdRuntime, AdSession, Complex64, CpuEngine, GradedSpace, TensorRule, Tracked};

use super::*;
use crate::cost::DenseTensorInfo;
use crate::{contract, plan_cache_config, plan_cache_stats, slice_plan_for, GreedyDenseOptimizer};

/// The finite-difference step; every loss here is at most quadratic in the
/// step, so the central difference is exact up to rounding.
const STEP: f64 = 1e-3;

/// A payload dtype, widened to `Complex64` for the oracles.
trait Num: TensorScalar + Copy + Send + Sync + std::fmt::Debug + 'static {
    fn wide(self) -> Complex64;
    fn of_real(value: f64) -> Self;
}

impl Num for f64 {
    fn wide(self) -> Complex64 {
        Complex64::new(self, 0.0)
    }

    fn of_real(value: f64) -> Self {
        value
    }
}

impl Num for Complex64 {
    fn wide(self) -> Complex64 {
        self
    }

    fn of_real(value: f64) -> Self {
        Complex64::new(value, 0.0)
    }
}

/// The value of a derivative, which is tracked.
fn detached<R, D: TensorScalar>(
    derivative: Result<TensorMap<R, D, Tracked>, Error>,
    s: &AdSession<'_>,
) -> Result<TensorMap<R, D>, Error> {
    s.value(&derivative?)
}

/// `Σ_c dim(c) · Σ_ij conj(a_c[i,j]) b_c[i,j]`, TensorKit's `inner`.
fn tk_inner<R, D>(a: &TensorMap<R, D>, b: &TensorMap<R, D>, dim: fn(&R::Sector) -> f64) -> Complex64
where
    R: TensorRule<D>,
    D: Num,
{
    let mut total = Complex64::new(0.0, 0.0);
    for ((sector, x), (_, y)) in a.blocks().unwrap().zip(b.blocks().unwrap()) {
        let mut block = Complex64::new(0.0, 0.0);
        for row in 0..x.rows() {
            for col in 0..x.cols() {
                block += x.get(row, col).unwrap().wide().conj() * y.get(row, col).unwrap().wide();
            }
        }
        total += block * dim(&sector);
    }
    total
}

/// `|got - want| <= 1e-9 · max(1, |want|)`: rounding amplified by `1 / STEP`.
#[track_caller]
fn assert_close(what: &str, got: Complex64, want: Complex64) {
    let error = (got - want).norm();
    assert!(
        error <= 1e-9 * want.norm().max(1.0),
        "{what}: {got} against the oracle {want} (error {error:e})"
    );
}

#[track_caller]
fn assert_all_close<D: Num>(what: &str, got: &[D], want: &[D]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (&got, &want) in got.iter().zip(want) {
        assert_close(what, got.wide(), want.wide());
    }
}

/// The operands of [`four`] (`x`, `y`, `z`, `w`) on one leg `V`, the
/// cotangent `c` of its output, and the perturbation `delta` of `x`.
struct Fixture<R: TypedSectorAdmission, D> {
    x: TensorMap<R, D>,
    y: TensorMap<R, D>,
    z: TensorMap<R, D>,
    w: TensorMap<R, D>,
    c: TensorMap<R, D>,
    delta: TensorMap<R, D>,
    /// The perturbation directions: `1`, and `i` for a complex payload.
    phases: Vec<D>,
    dim: fn(&R::Sector) -> f64,
}

fn fixture<R, D>(
    engine: &mut CpuEngine,
    v: &GradedSpace<R>,
    phases: Vec<D>,
    dim: fn(&R::Sector) -> f64,
) -> Fixture<R, D>
where
    R: TensorRule<D>,
    D: Num,
{
    let runtime = Runtime::new();
    let mut rand = |codomain: &[&GradedSpace<R>], domain: &[&GradedSpace<R>], seed| {
        TensorMap::<R, D>::rand_with_seed(
            engine,
            &runtime,
            codomain.iter().copied(),
            domain.iter().copied(),
            seed,
        )
        .unwrap()
    };
    Fixture {
        x: rand(&[v], &[v, v], 1),
        y: rand(&[v], &[v], 2),
        z: rand(&[v], &[v], 3),
        w: rand(&[v, v], &[v], 4),
        c: rand(&[v], &[v], 5),
        delta: rand(&[v], &[v, v], 6),
        phases,
        dim,
    }
}

/// `[i; j] := x[i; k, l] * y[k; m] * z[l; n] * w[m, n; j]`: four operands,
/// three pairwise steps.
fn four() -> Network {
    Network::new(
        [
            vec!["i", "k", "l"],
            vec!["k", "m"],
            vec!["l", "n"],
            vec!["m", "n", "j"],
        ],
        [false; 4],
        [1, 1, 1, 2],
        vec!["i", "j"],
        Some(1),
    )
    .unwrap()
}

/// `conj(x)[p; l, r] * h[p; q] * x[q; l, r]`: the variable twice, once
/// through its adjoint.
fn expectation() -> Network {
    Network::new(
        [vec!["p", "l", "r"], vec!["p", "q"], vec!["q", "l", "r"]],
        [true, false, false],
        [1, 1, 1],
        Vec::<&str>::new(),
        None,
    )
    .unwrap()
}

impl<R, D> Fixture<R, D>
where
    R: TensorRule<D> + Send + Sync,
    R::Mode: NetworkModeDispatch<R, D>,
    D: Num,
{
    /// `x + step · phase · delta`.
    fn moved(&self, engine: &mut CpuEngine, step: f64, phase: D) -> TensorMap<R, D> {
        let factor = phase * D::of_real(step);
        self.x
            .axpby(engine, D::of_real(1.0), &self.delta, factor)
            .unwrap()
    }

    fn tangent(&self, engine: &mut CpuEngine, phase: D) -> TensorMap<R, D> {
        self.delta.scale(engine, phase).unwrap()
    }

    /// The untracked [`four`] of `x` with the fixture's other operands.
    fn four_of(&self, engine: &mut CpuEngine, x: &TensorMap<R, D>) -> TensorMap<R, D> {
        four()
            .contract(engine, &[x, &self.y, &self.z, &self.w])
            .unwrap()
    }

    /// The untracked [`expectation`] of `x` with `h = y`, through `contract!`.
    fn expectation_of(&self, engine: &mut CpuEngine, x: &TensorMap<R, D>) -> Complex64 {
        let h = &self.y;
        let value: D = contract!(engine, conj(x)[p; l, r] * h[p; q] * x[q; l, r]).unwrap();
        value.wide()
    }

    /// The VJP and JVP of tracked [`four`] toward `x`, through
    /// `Network::contract` (twice: a plan-cache hit keeps nothing of the
    /// first call) and through `contract!`, against central differences of
    /// the untracked network: `Re inner(vjp, φδ) = d Re inner(c, f(x))` and
    /// `jvp(φδ) = df(x)`; the tracked value is the untracked one bit for bit.
    fn check_four(&self, engine: &mut CpuEngine) {
        let tangents: Vec<_> = self
            .phases
            .iter()
            .map(|&p| self.tangent(engine, p))
            .collect();
        let net = four();
        let ad = AdRuntime::new().unwrap();
        let (values, vjps, jvps) = ad
            .session(engine, |s| {
                let x = s.variable(&self.x)?;
                let [y, z, w] = [&self.y, &self.z, &self.w].map(|t| s.constant(t).unwrap());
                let out = net.contract(s, &[&x, &y, &z, &w]).unwrap();
                let again = net.contract(s, &[&x, &y, &z, &w]).unwrap();
                let written =
                    contract!(s, [i; j] := x[i; k, l] * y[k; m] * z[l; n] * w[m, n; j]).unwrap();
                let vjps = [
                    detached(s.vjp(&out, &x, &self.c), s)?,
                    detached(s.vjp(&written, &x, &self.c), s)?,
                ];
                let jvps = tangents
                    .iter()
                    .map(|t| detached(s.jvp(&out, &x, t), s))
                    .collect::<Result<Vec<_>, _>>()?;
                let values = [s.value(&out)?, s.value(&again)?, s.value(&written)?];
                Ok::<_, Error>((values, vjps, jvps))
            })
            .unwrap();
        let untracked = self.four_of(engine, &self.x);
        for value in &values {
            assert_eq!(value.dense_data().unwrap(), untracked.dense_data().unwrap());
        }
        assert_eq!(vjps[0].dense_data().unwrap(), vjps[1].dense_data().unwrap());
        for ((&phase, tangent), jvp) in self.phases.iter().zip(&tangents).zip(&jvps) {
            let plus = self.moved(engine, STEP, phase);
            let plus = self.four_of(engine, &plus);
            let minus = self.moved(engine, -STEP, phase);
            let minus = self.four_of(engine, &minus);
            let half = D::of_real(0.5 / STEP);
            let difference = plus
                .axpby(engine, half, &minus, D::of_real(-0.5 / STEP))
                .unwrap();
            let want = tk_inner(&self.c, &difference, self.dim).re;
            let got = tk_inner(&vjps[0], tangent, self.dim).re;
            assert_close("vjp", Complex64::new(got, 0.0), Complex64::new(want, 0.0));
            assert_all_close(
                "jvp",
                jvp.dense_data().unwrap(),
                difference.dense_data().unwrap(),
            );
        }
    }

    /// The gradient of `Re ⟨x|h|x⟩` through `contract!` (the variable once
    /// conjugated, once plain) against central differences of the untracked
    /// expectation value.
    fn check_expectation(&self, engine: &mut CpuEngine) {
        let ad = AdRuntime::new().unwrap();
        let grad = ad
            .session(engine, |s| {
                let x = s.variable(&self.x)?;
                let h = s.constant(&self.y)?;
                let loss = contract!(s, conj(x)[p; l, r] * h[p; q] * x[q; l, r]).unwrap();
                detached(s.grad(&loss, &x), s)
            })
            .unwrap();
        for &phase in &self.phases {
            let plus = self.moved(engine, STEP, phase);
            let minus = self.moved(engine, -STEP, phase);
            let want = (self.expectation_of(engine, &plus).re
                - self.expectation_of(engine, &minus).re)
                / (2.0 * STEP);
            let got = tk_inner(&grad, &self.tangent(engine, phase), self.dim).re;
            assert_close("grad", Complex64::new(got, 0.0), Complex64::new(want, 0.0));
        }
    }

    /// The tracked network is its plan's pairwise tracked contractions and
    /// nothing else: the plan `Network::contract` ran (read back from the
    /// plan cache, whatever order the planner chose), written out as tracked
    /// `adjoint` of the `conj` operands, one tracked `contract` per step and
    /// the final `permute` of a zero-step plan, gives the same value and the
    /// same VJP or gradient bit for bit, for [`four`] and [`expectation`].
    /// Unsliced [`PlannedNetwork::execute`] of that plan, twice on one
    /// workspace (which keeps nothing of a tracked call), gives them too.
    fn check_pairwise(&self, engine: &mut CpuEngine) {
        let ad = AdRuntime::new().unwrap();
        let (network, pairwise, executed) = ad
            .session(engine, |s| {
                let x = s.variable(&self.x)?;
                let [y, z, w] = [&self.y, &self.z, &self.w].map(|t| s.constant(t).unwrap());
                let mut results = (Vec::new(), Vec::new());
                let four_operands = [&x, &y, &z, &w];
                let out = four().contract(s, &four_operands).unwrap();
                results.0.push(detached(s.vjp(&out, &x, &self.c), s)?);
                results.0.push(s.value(&out)?);
                let out = pairwise(s, &four(), &four_operands);
                results.1.push(detached(s.vjp(&out, &x, &self.c), s)?);
                results.1.push(s.value(&out)?);
                let optimizer = plan_cache_config(x.runtime()).optimizer;
                let cached =
                    crate::plancache::get_or_plan_network(&four(), &four_operands, &optimizer)
                        .unwrap();
                let workspace = &mut NetworkExecutionWorkspace::default();
                let mut executed = Vec::new();
                for _ in 0..2 {
                    let out = cached
                        .planned()
                        .execute(s, &four_operands, workspace)
                        .unwrap();
                    executed.push(detached(s.vjp(&out, &x, &self.c), s)?);
                    executed.push(s.value(&out)?);
                }

                let expectation_operands = [&x, &y, &x];
                let loss = expectation().contract(s, &expectation_operands).unwrap();
                let loss = loss.scalar(s)?;
                results.0.push(detached(s.grad(&loss, &x), s)?);
                let loss = pairwise(s, &expectation(), &expectation_operands);
                let loss = loss.scalar(s)?;
                results.1.push(detached(s.grad(&loss, &x), s)?);
                Ok::<_, Error>((results.0, results.1, executed))
            })
            .unwrap();
        for (network, pairwise) in network.iter().zip(&pairwise) {
            assert_eq!(
                network.dense_data().unwrap(),
                pairwise.dense_data().unwrap()
            );
        }
        for (index, executed) in executed.iter().enumerate() {
            assert_eq!(
                executed.dense_data().unwrap(),
                network[index % 2].dense_data().unwrap()
            );
        }
    }

    /// A zero-step network, `x` alone with its output order permuted, and
    /// its `conj` read in yet another order: the tracked value is the
    /// untracked network's, and the VJP and JVP match central
    /// differences (the steps are the tracked `adjoint` and the final
    /// `permute`).
    fn check_zero_step(&self, engine: &mut CpuEngine) {
        let permuted = Network::new(
            [vec!["p", "l", "r"]],
            [false],
            [1],
            vec!["r", "p", "l"],
            Some(2),
        )
        .unwrap();
        let conjugated = Network::new(
            [vec!["p", "l", "r"]],
            [true],
            [1],
            vec!["r", "p", "l"],
            Some(1),
        )
        .unwrap();
        for net in [permuted, conjugated] {
            // The untracked conj network returns a lazy adjoint.
            let of = |engine: &mut CpuEngine, x: &TensorMap<R, D>| {
                let out = net.contract(engine, &[x]).unwrap();
                out.materialize(engine).unwrap()
            };
            let untracked = of(engine, &self.x);
            let c = TensorMap::<R, D>::rand_with_seed(
                engine,
                self.x.runtime(),
                &untracked.codomain(),
                &untracked.domain(),
                7,
            )
            .unwrap();
            let tangents: Vec<_> = self
                .phases
                .iter()
                .map(|&p| self.tangent(engine, p))
                .collect();
            let ad = AdRuntime::new().unwrap();
            let (value, vjp, jvps) = ad
                .session(engine, |s| {
                    let x = s.variable(&self.x)?;
                    let out = net.contract(s, &[&x]).unwrap();
                    let jvps = tangents
                        .iter()
                        .map(|t| detached(s.jvp(&out, &x, t), s))
                        .collect::<Result<Vec<_>, _>>()?;
                    Ok::<_, Error>((s.value(&out)?, detached(s.vjp(&out, &x, &c), s)?, jvps))
                })
                .unwrap();
            // To rounding, not bit for bit: a tracked adjoint is recorded
            // materialized, so `conj` permutes the materialized adjoint where
            // the untracked network permutes a lazy one.
            assert_all_close(
                "value",
                value.dense_data().unwrap(),
                untracked.dense_data().unwrap(),
            );
            for ((&phase, tangent), jvp) in self.phases.iter().zip(&tangents).zip(&jvps) {
                let plus = self.moved(engine, STEP, phase);
                let plus = of(engine, &plus);
                let minus = self.moved(engine, -STEP, phase);
                let minus = of(engine, &minus);
                let difference = plus
                    .axpby(
                        engine,
                        D::of_real(0.5 / STEP),
                        &minus,
                        D::of_real(-0.5 / STEP),
                    )
                    .unwrap();
                let want = tk_inner(&c, &difference, self.dim).re;
                let got = tk_inner(&vjp, tangent, self.dim).re;
                assert_close("vjp", Complex64::new(got, 0.0), Complex64::new(want, 0.0));
                assert_all_close(
                    "jvp",
                    jvp.dense_data().unwrap(),
                    difference.dense_data().unwrap(),
                );
            }
        }
    }
}

/// The plan `Network::contract` ran on `tensors`, replayed as tracked
/// operations one step at a time.
fn pairwise<R, D>(
    s: &mut AdSession<'_>,
    network: &Network,
    tensors: &[&TensorMap<R, D, Tracked>],
) -> TensorMap<R, D, Tracked>
where
    R: TensorRule<D> + Send + Sync,
    R::Mode: NetworkModeDispatch<R, D>,
    D: Num,
{
    let optimizer = plan_cache_config(tensors[0].runtime()).optimizer;
    let cached = crate::plancache::get_or_plan_network(network, tensors, &optimizer).unwrap();
    let planned = cached.planned();
    assert!(
        planned.schedule.steps.len() >= 2,
        "the network contracts pairwise more than once"
    );
    let mut slots: Vec<Option<TensorMap<R, D, Tracked>>> =
        (0..planned.schedule.slot_count).map(|_| None).collect();
    for (index, &tensor) in tensors.iter().enumerate() {
        slots[index] = Some(if planned.conj[index] {
            tensor.adjoint(s).unwrap()
        } else {
            tensor.clone()
        });
    }
    for step in &planned.schedule.steps {
        let lhs = slots[step.lhs_slot].take().unwrap();
        let rhs = slots[step.rhs_slot].take().unwrap();
        let spec = ContractSpec {
            lhs: &step.lhs_contract_axes,
            rhs: &step.rhs_contract_axes,
            codomain: &step.codomain,
            domain: &step.domain,
        };
        slots[step.result_slot] = Some(lhs.contract(s, &rhs, &spec).unwrap());
    }
    let result = slots[planned.schedule.final_slot].take().unwrap();
    match &planned.schedule.final_permutation {
        Some((codomain, domain)) => result.permute(s, codomain, domain).unwrap(),
        None => result,
    }
}

fn u1_leg() -> GradedSpace<U1FusionRule> {
    GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [(-1, 2), (0, 3), (1, 2)].map(|(charge, n)| (U1Irrep::new(charge).unwrap(), n)),
    )
    .unwrap()
}

fn su2_leg() -> GradedSpace<LieGroupFusionRule<MultiplicityFreeAdmissionMode>> {
    let rule =
        LieGroupFusionRule::<MultiplicityFreeAdmissionMode>::new(GroupId::su(2).unwrap()).unwrap();
    let irrep = |doubled: i64| rule.category().irrep(&[doubled]).unwrap();
    let sectors = [(irrep(0), 2), (irrep(1), 2), (irrep(2), 1)];
    GradedSpace::try_new(Arc::new(rule.clone()), sectors).unwrap()
}

fn su2_dim(sector: &LieIrrep) -> f64 {
    sector.dynkin().next().unwrap() as f64 + 1.0
}

type Fz2U1 = ProductFusionRule<FermionParityFusionRule, U1FusionRule>;

/// `ℤ₂ᶠ × U(1)` with odd charged sectors: fermionic signs in every step's
/// supertrace twist and in the adjoint of a `conj` operand.
fn fermion_leg() -> GradedSpace<Fz2U1> {
    let rule = Arc::new(Fz2U1::try_new(FermionParityFusionRule::new(), U1FusionRule).unwrap());
    let sector = |odd: bool, charge| {
        let parity = if odd {
            FermionParityIrrep::ODD
        } else {
            FermionParityIrrep::EVEN
        };
        ProductSector::new(parity, U1Irrep::new(charge).unwrap())
    };
    GradedSpace::try_new(
        rule,
        [
            (sector(false, 0), 2),
            (sector(true, 1), 2),
            (sector(true, -1), 1),
        ],
    )
    .unwrap()
}

fn complex_phases() -> Vec<Complex64> {
    vec![Complex64::new(1.0, 0.0), Complex64::i()]
}

fn check_all<R>(engine: &mut CpuEngine, v: &GradedSpace<R>, dim: fn(&R::Sector) -> f64)
where
    R: TensorRule<f64> + TensorRule<Complex64> + Send + Sync,
    R::Mode: NetworkModeDispatch<R, f64> + NetworkModeDispatch<R, Complex64>,
{
    let real = fixture::<R, f64>(engine, v, vec![1.0], dim);
    real.check_four(engine);
    real.check_expectation(engine);
    real.check_pairwise(engine);
    real.check_zero_step(engine);
    let complex = fixture::<R, Complex64>(engine, v, complex_phases(), dim);
    complex.check_four(engine);
    complex.check_expectation(engine);
    complex.check_pairwise(engine);
    complex.check_zero_step(engine);
}

#[test]
fn network_derivatives_u1() {
    let engine = &mut CpuEngine::serial();
    check_all(engine, &u1_leg(), |_| 1.0);
}

/// SU(2): `dim(c)` differs across the coupled sectors each step maps
/// between, so a pullback in the flat payload metric fails here.
#[test]
fn network_derivatives_su2() {
    let engine = &mut CpuEngine::serial();
    check_all(engine, &su2_leg(), su2_dim);
}

#[test]
fn network_derivatives_fermionic() {
    let engine = &mut CpuEngine::serial();
    check_all(engine, &fermion_leg(), |_| 1.0);
}

/// SU(3) through checked Generic fusion, with multiplicity 2 in `8 ⊗ 8` and
/// the non-self-dual `3`, `3̄`.
#[cfg(feature = "cgc-gen")]
#[test]
fn network_derivatives_su3() {
    let rule =
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su(3).unwrap()).unwrap();
    let irrep = |labels: &[i64]| rule.category().irrep(labels).unwrap();
    let sectors = [
        (irrep(&[1, 1]), 1),
        (irrep(&[1, 0]), 2),
        (irrep(&[0, 1]), 1),
    ];
    let leg = GradedSpace::try_new(Arc::new(rule.clone()), sectors).unwrap();
    // Weyl: dim(p, q) = (p + 1)(q + 1)(p + q + 2) / 2.
    fn su3_dim(sector: &LieIrrep) -> f64 {
        let mut dynkin = sector.dynkin();
        let (p, q) = (dynkin.next().unwrap() as f64, dynkin.next().unwrap() as f64);
        (p + 1.0) * (q + 1.0) * (p + q + 2.0) / 2.0
    }
    let engine = &mut CpuEngine::serial();
    check_all(engine, &leg, su3_dim);
}

/// A sliced plan refuses tracked operands before anything (it accumulates
/// slices into one output in place, and a tracked value is immutable), and
/// a context that is not the session is refused before the plan lookup,
/// leaving the plan cache untouched.
#[test]
fn tracked_sliced_execution_refused() {
    let engine = &mut CpuEngine::serial();
    let f = fixture::<U1FusionRule, f64>(engine, &u1_leg(), vec![1.0], |_| 1.0);
    let net = four();
    let ad = AdRuntime::new().unwrap();
    let (operands, error) = ad
        .session(engine, |s| {
            let operands = [&f.x, &f.y, &f.z, &f.w].map(|t| s.variable(t).unwrap());
            let refs: Vec<_> = operands.iter().collect();
            let planned = net.plan(&refs, &GreedyDenseOptimizer).unwrap();
            let infos: Vec<_> = refs
                .iter()
                .map(|t| DenseTensorInfo::new(t.leg_dims().unwrap()))
                .collect();
            let ir = NetworkIR::from_labels(
                net.inputs
                    .iter()
                    .map(|labels| labels.iter().map(|l| l.as_str().into()).collect())
                    .collect(),
                vec!["i".into(), "j".into()],
            )
            .unwrap();
            let cost = DenseCostModel::from_network(&ir, &infos).unwrap();
            let slicing = slice_plan_for(&ir, planned.plan(), &cost, &["k".into()]);
            let sliced = net
                .plan(&refs, &SlicedPlan::new(planned.plan().clone(), slicing))
                .unwrap();
            assert!(sliced.slices().is_some());
            let error = sliced
                .execute(s, &refs, &mut NetworkExecutionWorkspace::default())
                .unwrap_err();
            Ok::<_, Error>((operands, error))
        })
        .unwrap();
    assert_eq!(
        error,
        Error::UnsupportedAutodiff {
            operation: "sliced PlannedNetwork::execute"
        }
    );
    let refs: Vec<_> = operands.iter().collect();
    let before = plan_cache_stats(refs[0].runtime());
    let error = net.contract(engine, &refs).unwrap_err();
    assert!(matches!(error, Error::InvalidArgument(_)), "{error:?}");
    let after = plan_cache_stats(refs[0].runtime());
    assert_eq!((after.hits, after.misses), (before.hits, before.misses));
}
