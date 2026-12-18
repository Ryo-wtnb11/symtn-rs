//! The whole-network bench fixtures: the two-site effective Hamiltonian
//! `heff` over U(1) and SU(2), and one fermionic PEPS boundary absorption
//! step `peps`, each at full degeneracy and as its degeneracy-1 twin.
//!
//! - `heff`: `GL[a',w1;a] M[s1',w2;w1,s1] M[s2',w3;w2,s2] GR[b;w3,b'] θ[a,s1,s2;b]`,
//!   over U(1) (spin-½ `P = {±1}`, Heisenberg MPO bond `W = {0:3, ±2:1}`,
//!   `V` charges −4..4) and SU(2) (`P = ½`, `W = {0:2, 1:1}`, `V` spins
//!   0..3). `D` is `V`'s total reduced dimension (multiplets for SU(2)),
//!   spread over the sectors with weight `exp(−x²/8)`, so block sizes differ.
//! - `peps`: `M[cl,u;u2,cr] A[d,r,p;l,u] A†[d2,r2,p;l2,u2]` over fZ2 ⊠ U(1),
//!   PEPS bond `Vp = {(0,0):2, (1,±1):1}`, `P = {(0,0):1, (1,1):1}`; `χ` is
//!   the boundary bond, spread over charges −3..3 (parity = charge mod 2).
//!
//! A builder returns the distinct tensors (`[GL, M, GR, θ]`, `[M, A]`); the
//! network's operands index them through [`HEFF_OPERANDS`] and
//! [`PEPS_OPERANDS`]. The random fill is a timing fixture, not a physical
//! state: the structure (sectors, block sizes, contraction order) is what is
//! measured.
#![allow(dead_code)]

use std::sync::Arc;

use super::su2::{su2_irrep, su2_rule, Su2Rule};
use symtn::sector::{
    FermionParityFusionRule, FermionParityIrrep, LieIrrep, ProductFusionRule, ProductSector,
    U1FusionRule, U1Irrep,
};
use symtn::typed::{CpuEngine, GradedSpace, Runtime, TensorMap};
use symtn_network::{
    ActivePair, ContractionPlan, ContractionStep, DenseContractionOptimizer, DenseCostModel,
    Network, NetworkIR,
};

pub type Fz2U1 = ProductFusionRule<FermionParityFusionRule, U1FusionRule>;

/// A given order as `(lhs, rhs)` tensor ids, taken as given through
/// [`ContractionPlan::from_active_pair_path`].
pub struct PathOrder(pub Vec<(usize, usize)>);

impl DenseContractionOptimizer for PathOrder {
    fn optimize(
        &self,
        ir: &NetworkIR,
        cost: &DenseCostModel,
    ) -> symtn_network::Result<Vec<ContractionStep>> {
        let n = ir.tensors().len();
        let mut active: Vec<usize> = (0..n).collect();
        let mut path = Vec::with_capacity(self.0.len());
        for (k, &(l, r)) in self.0.iter().enumerate() {
            let at = |id| active.iter().position(|&x| x == id).unwrap();
            path.push(ActivePair::new(at(l), at(r)));
            active.retain(|&x| x != l && x != r);
            active.push(n + k);
        }
        Ok(ContractionPlan::from_active_pair_path(ir, &path, cost)?
            .steps()
            .to_vec())
    }
}

/// `heff`'s operands as indices into the builder's tensors.
pub const HEFF_OPERANDS: [usize; 5] = [0, 1, 1, 2, 3];
/// `peps`'s operands as indices into the builder's tensors.
pub const PEPS_OPERANDS: [usize; 3] = [0, 1, 1];

/// `GL[a',w1;a] M[s1',w2;w1,s1] M[s2',w3;w2,s2] GR[b;w3,b'] θ[a,s1,s2;b]`.
pub fn heff_network() -> Network {
    Network::new(
        [
            vec!["a'", "w1", "a"],
            vec!["s1'", "w2", "w1", "s1"],
            vec!["s2'", "w3", "w2", "s2"],
            vec!["b", "w3", "b'"],
            vec!["a", "s1", "s2", "b"],
        ],
        [false; 5],
        [2, 2, 2, 1, 3],
        ["a'", "s1'", "s2'", "b'"],
        Some(3),
    )
    .unwrap()
}

/// `M[cl,u;u2,cr] A[d,r,p;l,u] A†[d2,r2,p;l2,u2]`, flat labels of `A` as
/// passed.
pub fn peps_network() -> Network {
    Network::new(
        [
            vec!["cl", "u", "u2", "cr"],
            vec!["d", "r", "p", "l", "u"],
            vec!["d2", "r2", "p", "l2", "u2"],
        ],
        [false, false, true],
        [2, 3, 3],
        ["cl", "l", "l2", "d", "d2", "cr", "r", "r2"],
        Some(5),
    )
    .unwrap()
}

/// Degeneracies summing to about `total` over `labels`, weight
/// `exp(−x²/8)`; all 1 when `unit`.
fn spread<S: Clone>(labels: &[(i32, S)], total: usize, unit: bool) -> Vec<(S, usize)> {
    let weight = |x: i32| (-(x * x) as f64 / 8.0).exp();
    let sum: f64 = labels.iter().map(|(x, _)| weight(*x)).sum();
    labels
        .iter()
        .map(|(x, s)| {
            let deg = if unit {
                1
            } else {
                ((total as f64 * weight(*x) / sum).round() as usize).max(1)
            };
            (s.clone(), deg)
        })
        .collect()
}

/// `[GL, M, GR, θ]` on bond `v`, physical `p`, MPO bond `w`.
fn heff_tensors<R>(
    cpu: &mut CpuEngine,
    rt: &Runtime,
    v: &GradedSpace<R>,
    p: &GradedSpace<R>,
    w: &GradedSpace<R>,
) -> Vec<TensorMap<R, f64>>
where
    TensorMap<R, f64>: RandWithSeed<R>,
{
    vec![
        TensorMap::rand(cpu, rt, &[v, w], &[v], 1),
        TensorMap::rand(cpu, rt, &[p, w], &[w, p], 2),
        TensorMap::rand(cpu, rt, &[v], &[w, v], 3),
        TensorMap::rand(cpu, rt, &[v, p, p], &[v], 4),
    ]
}

/// U(1) `heff` at bond dimension `d` (its twin when `unit`).
pub fn heff_u1(
    cpu: &mut CpuEngine,
    rt: &Runtime,
    d: usize,
    unit: bool,
) -> Vec<TensorMap<U1FusionRule, f64>> {
    let rule = Arc::new(U1FusionRule);
    let space =
        |pairs: Vec<(U1Irrep, usize)>| GradedSpace::try_new(Arc::clone(&rule), pairs).unwrap();
    let q = |x: i32| U1Irrep::new(x).unwrap();
    let p = space(vec![(q(1), 1), (q(-1), 1)]);
    let w = space(vec![(q(0), 3), (q(2), 1), (q(-2), 1)]);
    let labels: Vec<_> = (-4..=4).map(|x| (x, q(x))).collect();
    heff_tensors(cpu, rt, &space(spread(&labels, d, unit)), &p, &w)
}

/// SU(2) `heff` at bond dimension `d` in multiplets (its twin when `unit`).
pub fn heff_su2(
    cpu: &mut CpuEngine,
    rt: &Runtime,
    d: usize,
    unit: bool,
) -> Vec<TensorMap<Su2Rule, f64>> {
    let rule = Arc::new(su2_rule());
    let space =
        |pairs: Vec<(LieIrrep, usize)>| GradedSpace::try_new(Arc::clone(&rule), pairs).unwrap();
    let p = space(vec![(su2_irrep(1), 1)]);
    let w = space(vec![(su2_irrep(0), 2), (su2_irrep(2), 1)]);
    let labels: Vec<_> = (0..=6).map(|x| (x, su2_irrep(x as usize))).collect();
    heff_tensors(cpu, rt, &space(spread(&labels, d, unit)), &p, &w)
}

/// fZ2 ⊠ U(1) `peps` `[M, A]` at boundary bond `chi` (its twin when `unit`).
pub fn peps_fz2u1(
    cpu: &mut CpuEngine,
    rt: &Runtime,
    chi: usize,
    unit: bool,
) -> Vec<TensorMap<Fz2U1, f64>> {
    let rule = Arc::new(Fz2U1::try_new(FermionParityFusionRule::new(), U1FusionRule).unwrap());
    let s = |x: i32| {
        ProductSector::new(
            if x.rem_euclid(2) == 1 {
                FermionParityIrrep::ODD
            } else {
                FermionParityIrrep::EVEN
            },
            U1Irrep::new(x).unwrap(),
        )
    };
    let space = |pairs: Vec<(ProductSector<FermionParityIrrep, U1Irrep>, usize)>| {
        GradedSpace::try_new(Arc::clone(&rule), pairs).unwrap()
    };
    let p = space(vec![(s(0), 1), (s(1), 1)]);
    let labels: Vec<_> = (-3..=3).map(|x| (x, s(x))).collect();
    let x = space(spread(&labels, chi, unit));
    let vp = space(vec![
        (s(0), if unit { 1 } else { 2 }),
        (s(1), 1),
        (s(-1), 1),
    ]);
    vec![
        TensorMap::rand(cpu, rt, &[&x, &vp], &[&vp, &x], 5),
        TensorMap::rand(cpu, rt, &[&vp, &vp, &p], &[&vp, &vp], 6),
    ]
}

/// `rand_with_seed` over slices; a trait so the fixture builders stay
/// rule-generic without restating the facade's bounds.
trait RandWithSeed<R>: Sized {
    fn rand(
        cpu: &mut CpuEngine,
        rt: &Runtime,
        codomain: &[&GradedSpace<R>],
        domain: &[&GradedSpace<R>],
        seed: u64,
    ) -> Self;
}

macro_rules! impl_rand {
    ($($rule:ty),*) => {$(
        impl RandWithSeed<$rule> for TensorMap<$rule, f64> {
            fn rand(
                cpu: &mut CpuEngine,
                rt: &Runtime,
                codomain: &[&GradedSpace<$rule>],
                domain: &[&GradedSpace<$rule>],
                seed: u64,
            ) -> Self {
                TensorMap::rand_with_seed(
                    cpu,
                    rt,
                    codomain.iter().copied(),
                    domain.iter().copied(),
                    seed,
                )
                .unwrap()
            }
        }
    )*};
}
impl_rand!(U1FusionRule, Su2Rule, Fz2U1);
