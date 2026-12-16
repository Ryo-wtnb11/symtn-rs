use super::*;

/// Runtime and rule identity of a network's operands, the first check of
/// every preflight; the shared rule identity, `None` without operands.
pub(super) fn typed_operand_identity<R, D, S>(
    tensors: &[&TensorMap<R, D, S>],
) -> Result<Option<RuleIdentity>, FacadeError<R>>
where
    R: TypedSectorAdmission,
    R::Mode: NetworkModeDispatch<R, D>,
    D: TensorScalar,
    S: TensorStorage<D>,
{
    let Some(first) = tensors.first() else {
        return Ok(None);
    };
    let runtime = __network::runtime_identity(first.runtime());
    let identity = TypedSectorAdmission::typed_rule_identity(first.provider());
    for tensor in tensors.iter().skip(1) {
        match_operand_identity(&runtime, &identity, tensor)?;
    }
    Ok(Some(identity))
}

/// One operand against the runtime and rule identity of the first.
pub(super) fn match_operand_identity<R, D, S>(
    runtime: &RuntimeIdentity,
    identity: &RuleIdentity,
    tensor: &TensorMap<R, D, S>,
) -> Result<(), FacadeError<R>>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorModeDispatch<R>,
    S: TensorStorage<D>,
{
    if !runtime.matches(tensor.runtime()) {
        return Err(Error::RuntimeMismatch.into());
    }
    if *identity != TypedSectorAdmission::typed_rule_identity(tensor.provider()) {
        return Err(Error::RuleMismatch.into());
    }
    Ok(())
}

/// The metadata preflight of a network, run by [`Network::contract`] before
/// the plan lookup, lease or transfer and by every typed lowering: each
/// operand's written rank and `;` split, then every contracted leg against the
/// dual of its partner. The caller decides braiding and on the device
/// placement first.
///
/// Allocation-free and provider-query-free once each contracted leg's dual
/// map is warm, because a warm plan-cache hit runs it on every call and the
/// cache key holds no sectors: legs are borrowed from the operands and
/// compared through symtn-core's contracted-leg rule, which fills a leg
/// storage's dual map once per rule identity, and no label map is built.
///
/// `contracted` is the pairing [`Network::new`] resolved once (its
/// `contracted` field): for each operand and written axis, the earlier
/// `(operand, written axis)` with the same label. It makes the pass O(N) in
/// the total legs N, where rediscovering each partner by a scan would be
/// O(N²). `Network::new` rejects a label written twice on one operand, so
/// every pair spans two operands.
pub(super) fn network_operand_preflight<R, D, S, L, C>(
    tensors: &[&TensorMap<R, D, S>],
    inputs: &[impl AsRef<[L]>],
    conj: &[bool],
    splits: &[usize],
    contracted: &[C],
) -> Result<(), FacadeError<R>>
where
    R: TypedSectorAdmission,
    R::Mode: NetworkModeDispatch<R, D>,
    D: TensorScalar,
    S: TensorStorage<D>,
    L: PartialEq + std::fmt::Display,
    C: AsRef<[Option<(usize, usize)>]>,
{
    let identity = typed_operand_identity(tensors)?;
    for (index, &tensor) in tensors.iter().enumerate() {
        let labels = inputs[index].as_ref();
        if labels.len() != tensor.rank() {
            return Err(invalid(format!(
                "operand {index} has {} labels but tensor rank {}",
                labels.len(),
                tensor.rank()
            ))
            .into());
        }
        let split = splits[index];
        if split != tensor.codomain_rank() {
            return Err(invalid(format!(
                "operand {index} puts {split} label(s) before `;` but the tensor's codomain rank is {}",
                tensor.codomain_rank()
            ))
            .into());
        }
    }
    let (Some(first), Some(identity)) = (tensors.first(), identity) else {
        return Ok(());
    };
    // A lowered axis and its written axis are the same, except on a `conj`
    // operand, which is read through its adjoint: lowered axis `axis` is
    // written axis `(axis + codomain_rank) % rank`.
    let written_axis = |operand: usize, axis: usize| {
        let tensor = tensors[operand];
        if conj[operand] {
            (axis + tensor.codomain_rank()) % tensor.rank()
        } else {
            axis
        }
    };
    let lowered_axis = |operand: usize, written: usize| {
        let tensor = tensors[operand];
        if conj[operand] {
            (written + tensor.rank() - tensor.codomain_rank()) % tensor.rank()
        } else {
            written
        }
    };
    let label =
        |operand: usize, axis: usize| &inputs[operand].as_ref()[written_axis(operand, axis)];
    let leg = |operand: usize, axis: usize| lowered_leg(tensors, conj, operand, axis);
    // The cross-check of the pairing in debug builds: the partner a scan over
    // the earlier axes finds.
    let scan = |operand: usize, axis: usize| {
        let written = label(operand, axis);
        (0..=operand)
            .flat_map(|previous| {
                let end = if previous == operand {
                    axis
                } else {
                    tensors[previous].rank()
                };
                (0..end).map(move |previous_axis| (previous, previous_axis))
            })
            .find(|&(previous, previous_axis)| label(previous, previous_axis) == written)
    };
    for operand in 0..tensors.len() {
        for axis in 0..tensors[operand].rank() {
            let pair = contracted[operand].as_ref()[written_axis(operand, axis)]
                .map(|(previous, written)| (previous, lowered_axis(previous, written)));
            debug_assert!(
                pair == scan(operand, axis),
                "pairing {pair:?} of operand {operand} lowered axis {axis} \
                 disagrees with the label scan {:?}",
                scan(operand, axis)
            );
            let Some((previous_operand, previous_axis)) = pair else {
                continue;
            };
            let written = label(operand, axis);
            if !__network::network_legs_contract(
                first.provider(),
                &identity,
                leg(previous_operand, previous_axis)?,
                leg(operand, axis)?,
            )? {
                return Err(contracted_space_mismatch(
                    written,
                    (previous_operand, previous_axis),
                    (operand, axis),
                )
                .into());
            }
        }
    }
    Ok(())
}

/// Lowered axis `axis` of `operand`: the stored leg, and whether the lowered
/// leg is that leg's dual.
fn lowered_leg<'t, R, D, S>(
    tensors: &[&'t TensorMap<R, D, S>],
    conj: &[bool],
    operand: usize,
    axis: usize,
) -> Result<(&'t SectorLeg, bool), FacadeError<R>>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorModeDispatch<R>,
    S: TensorStorage<D>,
{
    let tensor = tensors[operand];
    let adjoint = conj[operand];
    let codomain_rank = tensor.codomain_rank();
    let source = if adjoint {
        (axis + codomain_rank) % tensor.rank()
    } else {
        axis
    };
    let stored = __network::network_source_leg(tensor, source)
        .ok_or_else(|| FacadeError::<R>::from(invalid(format!("operand {operand} has no leg"))))?;
    Ok((stored, (source >= codomain_rank) != adjoint))
}

/// The typed `contract`'s braiding admission (TensorKit `blas_contract!`
/// requires symmetric braiding; the checked Generic engine, Bosonic), decided
/// once for a network whose schedule contracts by the same owner and mode:
/// the same error the first contraction step would raise, without the
/// permutes, trace pre-step, sliced accumulator or plan lookup that would
/// otherwise run before it.
pub(super) fn admit_network_braiding<R, D, S>(
    tensors: &[&TensorMap<R, D, S>],
    contracts: bool,
) -> Result<(), FacadeError<R>>
where
    R: TypedSectorAdmission,
    R::Mode: NetworkModeDispatch<R, D>,
    D: TensorScalar,
    S: NetworkPayloadStorage<D>,
{
    let Some(first) = tensors.first().filter(|_| contracts) else {
        return Ok(());
    };
    let braiding = <R::Mode as NetworkModeDispatch<R, D>>::braiding_style(first.provider());
    symtn::typed::admit_braiding(symtn::typed::BraidingOp::Contraction, braiding)
        .map_err(|error| FacadeError::<R>::from(Error::from(error)))
}

/// Every contracted pair of a plan's schedule, in lowered coordinates, by the
/// leg rule [`network_operand_preflight`] applies: the check of
/// [`PlannedNetwork::execute`], which has no [`Network`] preflight.
pub(super) fn validate_typed_contracted_pairs<R, D, S>(
    tensors: &[&TensorMap<R, D, S>],
    conj: &[bool],
    pairs: &[InputLegPair],
    identity: &RuleIdentity,
) -> Result<(), FacadeError<R>>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorModeDispatch<R>,
    S: TensorStorage<D>,
{
    let Some(first) = tensors.first() else {
        return Ok(());
    };
    for (label, (lhs_slot, lhs_axis), (rhs_slot, rhs_axis)) in pairs {
        if !__network::network_legs_contract(
            first.provider(),
            identity,
            lowered_leg(tensors, conj, *lhs_slot, *lhs_axis)?,
            lowered_leg(tensors, conj, *rhs_slot, *rhs_axis)?,
        )? {
            return Err(contracted_space_mismatch(
                label,
                (*lhs_slot, *lhs_axis),
                (*rhs_slot, *rhs_axis),
            )
            .into());
        }
    }
    Ok(())
}

/// The leg-mismatch error of both checks of the contracted-leg rule, with
/// each leg as `(operand, lowered axis)`.
fn contracted_space_mismatch(
    label: impl std::fmt::Display,
    (lhs_operand, lhs_axis): (usize, usize),
    (rhs_operand, rhs_axis): (usize, usize),
) -> Error {
    invalid(format!(
        "space mismatch for contracted label `{label}` between operand {lhs_operand} leg {lhs_axis} and operand {rhs_operand} leg {rhs_axis}"
    ))
}

pub(super) fn typed_effective_spaces<R, D, S>(
    tensor: &TensorMap<R, D, S>,
    adjoint: bool,
) -> Result<Vec<GradedSpace<R>>, FacadeError<R>>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorModeDispatch<R>,
    D: TensorScalar,
    S: TensorStorage<D>,
{
    let (mut spaces, dualised) = if adjoint {
        (tensor.domain(), tensor.codomain())
    } else {
        (tensor.codomain(), tensor.domain())
    };
    spaces.extend(
        dualised
            .iter()
            .map(GradedSpace::dual)
            .collect::<Result<Vec<_>, _>>()?,
    );
    Ok(spaces)
}

pub(super) fn rotate<T: Clone>(items: &[T], split: usize) -> Vec<T> {
    items[split..]
        .iter()
        .chain(items[..split].iter())
        .cloned()
        .collect()
}
