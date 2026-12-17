//! Tracked `restrict_leg` and `embed_leg`: each pulls back through the other.

use super::*;

/// A selection of `leg` that drops its first sector, keeps the first and
/// last degeneracy positions of every other one, and so cuts a middle
/// position wherever a sector has three or more.
fn selection<R>(leg: &GradedSpace<R>) -> LegSelection<R>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorModeDispatch<R>,
{
    let pairs = leg
        .sectors()
        .unwrap()
        .into_iter()
        .zip(leg.degeneracies().iter().copied())
        .skip(1)
        .map(|(sector, n)| {
            let kept = if n > 1 { vec![0, n - 1] } else { vec![0] };
            (sector, kept)
        });
    LegSelection::try_new(leg, pairs).unwrap()
}

/// The fixture is `V ⊗ V ← V`. Restricting a codomain and the domain leg
/// at once pulls back through both embeddings; embedding one leg of the
/// restricted tensor pulls back through its restriction. Each is checked
/// by [`Case::check_transform`]: values and JVPs bit for bit the untracked
/// kernel's, the VJP bit for bit the other kernel's, central differences,
/// and `Re inner(T δ, y) = Re inner(δ, T† y)` in TensorKit's metric.
fn check_legs<R, D>(engine: &mut CpuEngine, case: Case<R, D>)
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorConstructionDispatch<R, D>
        + TypedAdjointSpace<R>
        + TypedSpaceModeDispatch<R>
        + TypedTensorRootDispatch<R>,
    D: TensorScalar + Numeric,
{
    let (codomain, domain) = (case.x.codomain()[0].clone(), case.x.domain()[0].clone());
    let (first, last) = (selection(&codomain), selection(&domain));
    let legs = [(0, &first), (2, &last)];
    case.check_transform(
        engine,
        |s, x| x.restrict_leg(s, &legs).unwrap(),
        |e, x| x.restrict_leg(e, &legs).unwrap(),
        |e, y| {
            y.embed_leg(e, 0, &first)
                .unwrap()
                .embed_leg(e, 2, &last)
                .unwrap()
        },
    );

    let mut restricted = case;
    for t in [
        &mut restricted.x,
        &mut restricted.cotangent,
        &mut restricted.delta,
    ] {
        *t = t.restrict_leg(engine, &[(2, &last)]).unwrap();
    }
    restricted.check_transform(
        engine,
        |s, x| x.embed_leg(s, 2, &last).unwrap(),
        |e, x| x.embed_leg(e, 2, &last).unwrap(),
        |e, y| y.restrict_leg(e, &[(2, &last)]).unwrap(),
    );
}

#[test]
fn leg_selection_derivatives_u1() {
    let engine = &mut CpuEngine::serial();
    let real = case(engine, u1_leg(), REAL_ALPHA, vec![1.0], |_| 1.0);
    check_legs(engine, real);
    let complex = case(engine, u1_leg(), COMPLEX_ALPHA, complex_phases(), |_| 1.0);
    let complex = dual_legs(engine, complex);
    check_legs(engine, complex);
}

#[test]
fn leg_selection_derivatives_su2() {
    let engine = &mut CpuEngine::serial();
    let real = case(engine, su2_leg(), REAL_ALPHA, vec![1.0], su2_dim);
    check_legs(engine, real);
    let complex = case(engine, su2_leg(), COMPLEX_ALPHA, complex_phases(), su2_dim);
    check_legs(engine, complex);
}

#[test]
fn leg_selection_derivatives_fermionic() {
    let engine = &mut CpuEngine::serial();
    let real = case(engine, fermion_leg(), REAL_ALPHA, vec![1.0], |_| 1.0);
    let real = dual_legs(engine, real);
    check_legs(engine, real);
    let complex = case(
        engine,
        fermion_leg(),
        COMPLEX_ALPHA,
        complex_phases(),
        |_| 1.0,
    );
    check_legs(engine, complex);
}

#[cfg(feature = "cgc-gen")]
#[test]
fn leg_selection_derivatives_su3() {
    let engine = &mut CpuEngine::serial();
    let (leg, dim) = su3_leg();
    let real = case(engine, leg.clone(), REAL_ALPHA, vec![1.0], dim);
    check_legs(engine, real);
    let complex = case(engine, leg, COMPLEX_ALPHA, complex_phases(), dim);
    check_legs(engine, complex);
}

/// A restriction of a permuted tracked tensor pulls back onto the
/// permuted layout and on through the permutation.
#[test]
fn restrict_after_permute_su2() {
    let engine = &mut CpuEngine::serial();
    let fixture = case(engine, su2_leg(), REAL_ALPHA, vec![1.0], su2_dim);
    let leg = fixture.x.codomain()[1].clone();
    let kept = selection(&leg);
    let legs = [(1, &kept)];
    let cotangent = fixture
        .cotangent
        .permute(engine, &[2, 0], &[1])
        .unwrap()
        .restrict_leg(engine, &legs)
        .unwrap();
    fixture.check_map(
        engine,
        &cotangent,
        |s, x| {
            x.permute(s, &[2, 0], &[1])
                .unwrap()
                .restrict_leg(s, &legs)
                .unwrap()
        },
        |e, x| {
            x.permute(e, &[2, 0], &[1])
                .unwrap()
                .restrict_leg(e, &legs)
                .unwrap()
        },
    );
}
