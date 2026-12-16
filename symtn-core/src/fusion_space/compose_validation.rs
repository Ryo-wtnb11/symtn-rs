use super::*;
use std::borrow::Cow;

/// The output descriptor of a contraction, after `validate_leg` accepted
/// every contracted pair `(lhs domain view, rhs codomain view, axes)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn tensorcontract_descriptor<'a, E>(
    lhs: OrientedFusionTreeHomSpace<'a>,
    rhs: OrientedFusionTreeHomSpace<'a>,
    lhs_contracting_axes: &[usize],
    rhs_contracting_axes: &[usize],
    output_axes: &[usize],
    dst_codomain_rank: usize,
    mut validate_leg: impl FnMut(
        OrientedLegView<'a>,
        OrientedLegView<'a>,
        (usize, usize),
    ) -> Result<(), E>,
) -> Result<HomSpaceDescriptor<'a>, E>
where
    E: From<CoreError>,
{
    if lhs_contracting_axes.len() != rhs_contracting_axes.len() {
        return Err(CoreError::DimensionMismatch {
            expected: lhs_contracting_axes.len(),
            actual: rhs_contracting_axes.len(),
        }
        .into());
    }

    let lhs_seen = validate_axis_subset_inline("lhs", lhs_contracting_axes, lhs.rank())?;
    let rhs_seen = validate_axis_subset_inline("rhs", rhs_contracting_axes, rhs.rank())?;
    let lhs_open_axes = lhs_seen.complement().collect::<SmallVec<[usize; 8]>>();
    let rhs_open_axes = rhs_seen.complement().collect::<SmallVec<[usize; 8]>>();
    let output_rank = lhs_open_axes.len() + rhs_open_axes.len();
    validate_permutation_inline(output_axes, output_rank)?;
    if dst_codomain_rank > output_rank {
        return Err(CoreError::StructureRankMismatch {
            expected: output_rank,
            actual: dst_codomain_rank,
        }
        .into());
    }

    let mut open_legs = SmallVec::<[OrientedLegView<'a>; 8]>::new();
    open_legs.extend(lhs_open_axes.iter().map(|&axis| {
        lhs.external_axis_leg_view(axis)
            .expect("validated axis belongs to the lhs")
    }));
    open_legs.extend(rhs_open_axes.iter().map(|&axis| {
        rhs.external_axis_leg_view(axis)
            .expect("validated axis belongs to the rhs")
    }));
    // Why not materialize two permuted operands and their composition: output
    // ordering observes only these final external views, and doing so would
    // repeat orientation arithmetic before the final HomSpace exists.
    let descriptor = HomSpaceDescriptor::new(
        output_axes[..dst_codomain_rank]
            .iter()
            .map(|&axis| open_legs[axis]),
        output_axes[dst_codomain_rank..]
            .iter()
            .map(|&axis| open_legs[axis].toggled()),
    );
    for (&lhs_axis, &rhs_axis) in lhs_contracting_axes.iter().zip(rhs_contracting_axes) {
        validate_leg(
            lhs.external_axis_leg_view(lhs_axis)
                .expect("validated axis belongs to the lhs")
                .toggled(),
            rhs.external_axis_leg_view(rhs_axis)
                .expect("validated axis belongs to the rhs"),
            (lhs_axis, rhs_axis),
        )?;
    }
    Ok(descriptor)
}

fn validate_axis_subset_inline(
    tensor: &'static str,
    axes: &[usize],
    rank: usize,
) -> Result<crate::axes::AxisMask, CoreError> {
    crate::axes::validate_axis_subset(axes, rank).map_err(|_| CoreError::InvalidAxisSet {
        tensor,
        axes: axes.to_vec(),
        rank,
    })
}

pub(crate) fn validate_permutation_inline(
    permutation: &[usize],
    rank: usize,
) -> Result<(), CoreError> {
    crate::axes::validate_permutation(permutation, rank).map_err(|_| {
        CoreError::InvalidPermutation {
            permutation: permutation.to_vec(),
            rank,
        }
    })
}

pub(super) fn validate_axis_selection(
    codomain_axes: &[usize],
    domain_axes: &[usize],
    rank: usize,
) -> Result<(), CoreError> {
    for &axis in codomain_axes.iter().chain(domain_axes) {
        if axis >= rank {
            let mut axes = Vec::with_capacity(codomain_axes.len() + domain_axes.len());
            axes.extend_from_slice(codomain_axes);
            axes.extend_from_slice(domain_axes);
            return Err(CoreError::InvalidPermutation {
                permutation: axes,
                rank,
            });
        }
    }
    Ok(())
}

/// `axes` are the external axes `(lhs, rhs)` being contracted; the error
/// reports each operand's external-axis flag, which is what callers see.
fn contracted_leg_duality_mismatch(
    (lhs_axis, rhs_axis): (usize, usize),
    lhs_domain_is_dual: bool,
    rhs_codomain_is_dual: bool,
) -> CoreError {
    CoreError::ContractedLegDualityMismatch {
        lhs_axis,
        rhs_axis,
        lhs_is_dual: !lhs_domain_is_dual,
        rhs_is_dual: rhs_codomain_is_dual,
    }
}

pub(crate) fn validate_composed_leg(
    lhs_domain: &SectorLeg,
    rhs_codomain: &SectorLeg,
    axes: (usize, usize),
) -> Result<(), CoreError> {
    if lhs_domain.is_dual() != rhs_codomain.is_dual() {
        return Err(contracted_leg_duality_mismatch(
            axes,
            lhs_domain.is_dual(),
            rhs_codomain.is_dual(),
        ));
    }
    // TensorKit parity: `A * B` requires `domain(A) == codomain(B)` as
    // spaces, so the stored legs must match verbatim (domain legs store the
    // domain space's own sectors; verified against TensorKit v0.16:
    // `rand(V ← V) * rand(V ← V)` works for V = U1Space(0=>1, 1=>1), a
    // sector set that is not dualization-closed, while `(V ← V) * (? ← V')`
    // is a SpaceMismatch).
    if lhs_domain.sectors().len() != rhs_codomain.sectors().len() {
        return Err(CoreError::DimensionMismatch {
            expected: lhs_domain.sectors().len(),
            actual: rhs_codomain.sectors().len(),
        });
    }
    for ((expected, expected_deg), (actual, actual_deg)) in
        lhs_domain.iter().zip(rhs_codomain.iter())
    {
        if expected != actual {
            return Err(CoreError::SectorMismatch { expected, actual });
        }
        if expected_deg != actual_deg {
            return Err(CoreError::LegDegeneracyMismatch {
                sector: expected,
                expected: expected_deg,
                actual: actual_deg,
            });
        }
    }
    Ok(())
}

/// The contracted-leg rule of every provider tier: `lhs_domain` and
/// `rhs_codomain` must materialize to the same leg. Flags and sector counts
/// are compared first; then each dualized view is materialized by
/// `dualize`, lhs first, and a stored view is borrowed. The provider is
/// asked exactly what materialization asks: one fill of a leg storage's
/// dual map per rule identity, nothing once that map is warm.
///
/// Why not prove equality lazily from `dual(s)` without materializing:
/// that leaves the dual map empty, so every later call asks the provider
/// again for every sector.
fn validate_contracted_leg<'a, E>(
    lhs_domain: OrientedLegView<'a>,
    rhs_codomain: OrientedLegView<'a>,
    axes: (usize, usize),
    mut dualize: impl FnMut(OrientedLegView<'a>) -> Result<SectorLeg, E>,
) -> Result<(), E>
where
    E: From<CoreError>,
{
    if lhs_domain.is_dual() != rhs_codomain.is_dual() {
        return Err(contracted_leg_duality_mismatch(
            axes,
            lhs_domain.is_dual(),
            rhs_codomain.is_dual(),
        )
        .into());
    }
    if lhs_domain.source.sectors().len() != rhs_codomain.source.sectors().len() {
        return Err(CoreError::DimensionMismatch {
            expected: lhs_domain.source.sectors().len(),
            actual: rhs_codomain.source.sectors().len(),
        }
        .into());
    }
    let mut leg = |view: OrientedLegView<'a>| -> Result<Cow<'a, SectorLeg>, E> {
        if view.dualize {
            dualize(view).map(Cow::Owned)
        } else {
            Ok(Cow::Borrowed(view.source))
        }
    };
    let lhs = leg(lhs_domain)?;
    let rhs = leg(rhs_codomain)?;
    validate_composed_leg(&lhs, &rhs, axes).map_err(Into::into)
}

/// [`validate_contracted_leg`] for a provider reached only through its
/// `identity` and sector dual: each leg is `(stored leg, read dualized)`, a
/// dualized leg is materialized through its storage's dual map, filled by
/// `dual_of` once per `identity`, and `not_injective` reports the smallest
/// sector two sectors dualize onto.
#[doc(hidden)]
pub fn validate_contracted_leg_by<E>(
    lhs_domain: (&SectorLeg, bool),
    rhs_codomain: (&SectorLeg, bool),
    axes: (usize, usize),
    identity: &RuleIdentity,
    mut dual_of: impl FnMut(SectorId) -> Result<SectorId, E>,
    not_injective: impl Fn(SectorId) -> E,
) -> Result<(), E>
where
    E: From<CoreError>,
{
    let view = |(source, dualize)| OrientedLegView { source, dualize };
    validate_contracted_leg(view(lhs_domain), view(rhs_codomain), axes, |view| {
        view.source.dual_by(identity, &mut dual_of, &not_injective)
    })
}

pub(crate) fn validate_oriented_composed_leg<R>(
    rule: &R,
    lhs_domain: OrientedLegView<'_>,
    rhs_codomain: OrientedLegView<'_>,
    axes: (usize, usize),
) -> Result<(), CoreError>
where
    R: FusionRule,
{
    validate_contracted_leg(lhs_domain, rhs_codomain, axes, |view| {
        Ok(view.materialize(rule))
    })
}

pub(super) fn validate_oriented_composed_leg_checked<R>(
    rule: &R,
    lhs_domain: OrientedLegView<'_>,
    rhs_codomain: OrientedLegView<'_>,
    axes: (usize, usize),
) -> Result<(), CheckedFusionSpaceError>
where
    R: CheckedFusionAlgebra,
{
    // Why not fall back to the infallible materializer: malformed-space error
    // detail must not turn a representability failure into an unwind.
    validate_contracted_leg(lhs_domain, rhs_codomain, axes, |view| {
        view.try_materialize(rule).map_err(Into::into)
    })
}

pub(super) fn validate_oriented_composed_leg_generic_checked<R>(
    rule: &R,
    lhs_domain: OrientedLegView<'_>,
    rhs_codomain: OrientedLegView<'_>,
    axes: (usize, usize),
) -> Result<(), CheckedGenericStructureError<R::Error>>
where
    R: CheckedGenericFusion,
{
    validate_contracted_leg(lhs_domain, rhs_codomain, axes, |view| {
        view.try_materialize_generic(rule)
    })
}
