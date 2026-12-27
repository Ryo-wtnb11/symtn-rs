//! Contraction and composition of stacked tensors.
//!
//! A stacked contraction is the eager contraction of one member with the
//! member axis as a dense stride: [`contract_stacks`] stages and routes one
//! member through the eager body, so the route comes from the process-wide
//! route cache and the scratch from the caller's engine, and the kernel
//! replays that route over every member. The kernel ([`StackContractExec`]) is
//! the one part that depends on the storage.

use super::*;
use crate::typed::checked_generic_contract::contract_resident_or_staged_multiplicity_free;
use crate::typed::{
    contract_or_compose_request, host_engine, ContractExec, ContractInput, ContractReplay,
    ContractSpec, Dest, Engines, ExecContext, TransformExecError,
};
use symtn_tensors::ContractDestinationInit;

/// The payload length of `members` members of `len` elements.
pub(in crate::typed) fn stacked_len<D>(len: usize, members: usize) -> Result<usize, Error> {
    let total = len
        .checked_mul(members)
        .ok_or_else(|| Error::InvalidArgument("stacked payload length overflows usize".into()))?;
    std::alloc::Layout::array::<D>(total)
        .map_err(|_| Error::InvalidArgument("stacked payload allocation overflows usize".into()))?;
    Ok(total)
}

/// The braiding admission of [`TensorMap::contract`].
fn admit_contraction<R, D, S>(stack: &StackedTensorMap<R, D, S>) -> Result<(), Error>
where
    R: MultiplicityFreeRigidSymbols,
{
    Ok(symtn_tensors::admit_braiding(
        symtn_tensors::BraidingOp::Contraction,
        stack.space.provider().braiding_style(),
    )?)
}

/// The member count of two operand stacks, which must agree.
pub(super) fn common_members<R, D, S>(
    lhs: &StackedTensorMap<R, D, S>,
    rhs: &StackedTensorMap<R, D, S>,
) -> Result<usize, Error> {
    if lhs.members != rhs.members {
        return Err(Error::InvalidArgument(
            "operand stacks have different member counts".into(),
        ));
    }
    Ok(lhs.members)
}

/// One member of `stack` as a contraction operand.
fn one_member<R, D, S>(stack: &StackedTensorMap<R, D, S>) -> ContractInput<'_, R> {
    ContractInput::Source(
        symtn_tensors::FusionSource::Direct(&stack.space),
        stack.member_len,
    )
}

/// Routes the contraction `spec` (a composition without one) of one member
/// of `lhs` with one of `rhs`, into `target`'s space when there is one, and
/// runs `kernel` on the route. Returns the output space.
fn contract_stacks<R, D, S, T>(
    engines: &mut Engines<'_>,
    lhs: &StackedTensorMap<R, D, S>,
    rhs: &StackedTensorMap<R, D, S>,
    spec: Option<ContractSpec<'_>>,
    target: Option<&BoundDynamicFusionMapSpace<R>>,
    kernel: impl FnOnce(&mut Engines<'_>, ContractReplay<'_, D, f64>) -> Result<T, TransformExecError>,
) -> Result<(BoundDynamicFusionMapSpace<R>, T), Error>
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
    D: TensorScalar,
    S: ContractExec<R, D>,
{
    let output_axes = spec.map(ContractSpec::output_axes);
    contract_resident_or_staged_multiplicity_free::<R, D, S, _, _>(
        engines,
        [one_member(lhs), one_member(rhs)],
        contract_or_compose_request(spec, &output_axes),
        target,
        || Ok(()),
        |engines, replay, ()| kernel(engines, replay),
    )
}

/// The member replay of a stacked contraction for one storage: the route is
/// planned and the shapes are checked, and `lhs` and `rhs` hold `members`
/// member-major members.
///
/// Why `pub(crate)`: a kernel skips the admission the typed body owns, and no
/// caller names this trait.
pub(crate) trait StackContractExec<R, D>: ContractExec<R, D> {
    /// The contraction of every member in a new buffer.
    fn contract_members_owned(
        engines: &mut Engines<'_>,
        replay: ContractReplay<'_, D, f64>,
        members: usize,
        lhs: &Self,
        rhs: &Self,
    ) -> Result<Self, TransformExecError>;

    /// `dst = alpha · contraction + beta · dst` for every member.
    #[allow(clippy::too_many_arguments)]
    fn contract_members_into(
        engines: &mut Engines<'_>,
        replay: ContractReplay<'_, D, f64>,
        members: usize,
        dst: &mut Self,
        lhs: &Self,
        rhs: &Self,
        alpha: D,
        beta: D,
    ) -> Result<(), TransformExecError>;
}

impl<R, D: TensorScalar> StackContractExec<R, D> for Vec<D> {
    fn contract_members_owned(
        engines: &mut Engines<'_>,
        replay: ContractReplay<'_, D, f64>,
        members: usize,
        lhs: &Self,
        rhs: &Self,
    ) -> Result<Self, TransformExecError> {
        let len = stacked_len::<D>(replay.destination_len, members)?;
        let mut output = symtn_tensors::zeroed_payload(len);
        let init = ContractDestinationInit::Zeroed;
        replay_members(
            engines,
            replay,
            members,
            &mut output,
            lhs,
            rhs,
            D::one(),
            init,
        )?;
        Ok(output)
    }

    fn contract_members_into(
        engines: &mut Engines<'_>,
        replay: ContractReplay<'_, D, f64>,
        members: usize,
        dst: &mut Self,
        lhs: &Self,
        rhs: &Self,
        alpha: D,
        beta: D,
    ) -> Result<(), TransformExecError> {
        let init = ContractDestinationInit::Axpby(beta);
        replay_members(engines, replay, members, dst, lhs, rhs, alpha, init)
    }
}

/// Replays a route over every member of two Host stacks, in the leased
/// context: `dst = alpha · op(lhs, rhs) + init(dst)`.
#[allow(clippy::too_many_arguments)]
fn replay_members<D: TensorScalar>(
    engines: &mut Engines<'_>,
    replay: ContractReplay<'_, D, f64>,
    members: usize,
    dst: &mut [D],
    lhs: &[D],
    rhs: &[D],
    alpha: D,
    init: ContractDestinationInit<D>,
) -> Result<(), TransformExecError> {
    replay
        .lease
        .context()
        .multiplicity_free_lane::<D>()?
        .execute_storage_contract_members_host(
            host_engine(engines),
            replay.resolution,
            (replay.destination, dst),
            (replay.lhs, lhs),
            (replay.rhs, rhs),
            members,
            alpha,
            init,
        )
        .map_err(TransformExecError::Replay)
}

#[allow(private_bounds)]
impl<R, D, S> StackedTensorMap<R, D, S>
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
    D: TensorScalar,
    S: StackContractExec<R, D>,
{
    /// Contracts every member of `self` with the same member of `other`:
    /// member `i` of the result is [`TensorMap::contract`] of the two members
    /// `i` with `spec`, to rounding. Axes, output order and twists are that
    /// method's.
    ///
    /// Every contraction that method takes over a symmetric braiding,
    /// fermionic ones with their twist signs included, is admitted: any legs,
    /// output order and split. An anyonic or missing braiding is refused, also
    /// when no leg crosses; [`Self::compose`] takes every braiding.
    ///
    /// # Cost
    ///
    /// The route is the one `TensorMap::contract` resolves, from the same
    /// structure cache ([`crate::cache`]), once per call whatever the member
    /// count. The GEMMs of all members are submitted together. One output
    /// buffer is allocated. The scratch (transformed operands and the core
    /// destination, proportional to the member count) stays in the caller's
    /// engine between calls while it fits the engine's limit
    /// ([`crate::scratch`]); beyond the limit it is allocated per call.
    ///
    /// Host: one member's GEMM job list is scratch too, whatever the member
    /// count. The engine keeps one per payload type, so alternating between
    /// two stacked contractions rebuilds it.
    ///
    /// CUDA: the member count and strides are arguments of every submission,
    /// so the submissions of a call do not grow with the member count. An
    /// operand or output transform is at most three kernel launches, whatever
    /// the number of blocks, and one GEMM per recoupling block for which a
    /// GEMM is the faster route; the core GEMMs are those of one eager call. A
    /// repeated call whose device state fits the engine's limit uploads
    /// nothing, downloads nothing and allocates its output alone; no call
    /// waits for the device.
    ///
    /// # Errors
    ///
    /// Those of [`TensorMap::contract`], and [`Error::InvalidArgument`] for
    /// stacks of different member counts, checked after the braiding.
    ///
    /// On CUDA, an operand or output transform can refuse a stack whose
    /// members each work alone: when one recoupling block that goes through a
    /// GEMM has more than `i32::MAX` elements over all members, the call is
    /// [`OperationError::Dense`] with
    /// [`DenseError::Unsupported`](symtn_dense::DenseError::Unsupported),
    /// before the destination is written (see `docs/backend_policy.md`).
    ///
    /// ```
    /// use symtn::sector::{charge, U1FusionRule};
    /// use symtn::{ContractSpec, Dest, GradedSpace, StackedTensorMap, TensorMap};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let v = GradedSpace::new(U1FusionRule, [(charge(0), 2), (charge(1), 1)])?;
    /// let a = [1, 2].map(|seed| TensorMap::<_, f64>::rand_with_seed(engine, [&v], [&v], seed));
    /// let [a0, a1] = a;
    /// let a = StackedTensorMap::pack(&[a0?, a1?])?;
    ///
    /// let swap = ContractSpec::new(&[1], &[0], &[1], &[0]);
    /// let mut out = a.contract(engine, &a, swap)?;
    /// let member = a.member(engine, 1)?;
    /// let eager = member.contract(engine, &member, swap)?;
    /// let difference = out.member(engine, 1)?.axpby(engine, 1.0, &eager, -1.0)?;
    /// assert!(difference.norm(engine)? < 1e-12);
    ///
    /// // The same into a kept stack.
    /// a.contract_into(engine, &a, swap, Dest::overwrite(&mut out))?;
    /// # Ok::<(), symtn::Error>(())
    /// ```
    pub fn contract(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        other: &Self,
        spec: ContractSpec<'_>,
    ) -> Result<Self, Error> {
        admit_contraction(self)?;
        self.contract_owned(&mut cx.engines(), other, Some(spec))
    }

    /// Composes every member of `self` with the same member of `other`:
    /// member `i` of the result is [`TensorMap::compose`] of the two members
    /// `i`, to rounding. No twist is applied, and every composition is
    /// admitted, whatever the braiding. Cost as for [`Self::contract`].
    ///
    /// # Errors
    ///
    /// Those of [`TensorMap::compose`], and [`Error::InvalidArgument`] for
    /// stacks of different member counts.
    pub fn compose(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        other: &Self,
    ) -> Result<Self, Error> {
        self.contract_owned(&mut cx.engines(), other, None)
    }

    fn contract_owned(
        &self,
        engines: &mut Engines<'_>,
        other: &Self,
        spec: Option<ContractSpec<'_>>,
    ) -> Result<Self, Error> {
        let members = common_members(self, other)?;
        let (space, storage) =
            contract_stacks(engines, self, other, spec, None, |engines, replay| {
                S::contract_members_owned(engines, replay, members, &self.storage, &other.storage)
            })?;
        self.with_space(space, storage)
    }

    /// `destination = alpha * self.contract(other, spec) + beta * destination`
    /// for every member ([`Dest`]), as [`TensorMap::contract_into`]:
    /// `destination` has the space of that result and the operands' member
    /// count, `beta == 0` never reads it, and a block no GEMM reaches becomes
    /// `beta * destination`. It admits the contractions of [`Self::contract`].
    ///
    /// A repeated call on a serial CPU engine or a CUDA engine allocates no
    /// payload while its scratch fits the engine's limit; see
    /// [`Self::contract`]. On CUDA, a `beta` other than 0 and 1 keeps a zero
    /// template in the engine, grown at a new largest fill.
    ///
    /// # Errors
    ///
    /// Those of [`TensorMap::contract_into`] that a stack can raise:
    /// `UnsupportedContractionBraiding`, [`Error::RuleMismatch`], the
    /// contraction's own errors, and `SpaceMismatch` for a destination of
    /// another space. [`Error::InvalidArgument`] for operands or a
    /// destination of different member counts. CUDA: also the refusals of
    /// [`Self::contract`], and [`Error::PlacementMismatch`] for a destination
    /// of another engine. The destination is unchanged after each of them,
    /// and unspecified after a backend error.
    pub fn contract_into(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        other: &Self,
        spec: ContractSpec<'_>,
        destination: Dest<'_, Self, D>,
    ) -> Result<(), Error> {
        let (destination, alpha, beta) = destination.into_parts();
        admit_contraction(self)?;
        let identity = self.space.space().rule_identity();
        if identity != other.space.space().rule_identity()
            || identity != destination.space.space().rule_identity()
        {
            return Err(Error::RuleMismatch);
        }
        let members = common_members(self, other)?;
        if destination.members != members {
            return Err(Error::InvalidArgument(
                "destination member count differs from operands".into(),
            ));
        }
        let StackedTensorMap { space, storage, .. } = destination;
        contract_stacks(
            &mut cx.engines(),
            self,
            other,
            Some(spec),
            Some(space),
            |engines, replay| {
                S::contract_members_into(
                    engines,
                    replay,
                    members,
                    storage,
                    &self.storage,
                    &other.storage,
                    alpha,
                    beta,
                )
            },
        )
        .map(drop)
    }
}

#[cfg(test)]
#[path = "contract_batch/compose_tests.rs"]
mod compose_tests;
#[cfg(test)]
#[path = "contract_batch_copy_c.rs"]
mod copy_c;
#[cfg(test)]
#[path = "contract_batch/fermionic_unit_tests.rs"]
mod fermionic_unit_tests;
#[cfg(test)]
#[path = "contract_batch_members.rs"]
mod members;

/// The route the methods replay for `spec` (a composition without one), and
/// the output space.
#[cfg(test)]
fn route<R, D>(
    engine: &mut dyn symtn_dense::Engine,
    lhs: &TensorMap<R, D>,
    rhs: &TensorMap<R, D>,
    spec: Option<ContractSpec<'_>>,
) -> (
    symtn_tensors::StorageContractResolution<f64>,
    BoundDynamicFusionMapSpace<R>,
)
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
    D: TensorScalar,
{
    let [lhs, rhs] = [lhs, rhs].map(|tensor| StackedTensorMap::pack(&[tensor]).unwrap());
    let (space, resolution) = contract_stacks(
        &mut engine.engines(),
        &lhs,
        &rhs,
        spec,
        None,
        |_, replay| Ok(replay.resolution.clone()),
    )
    .unwrap();
    (resolution, space)
}
