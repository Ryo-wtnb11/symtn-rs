//! Structure signatures: the key under which tensors can share one
//! stacked payload layout.
//!
//! Neither TensorKit nor QSpace has a batched path, so the signature is
//! defined by what symtn's eager operations read from an operand: the rule
//! authority, the logical hom space, the fusion-tree block structure and the
//! payload placement. The payload dtype is the type parameter `D` of every
//! consumer and is therefore checked by the compiler, not here.

use crate::typed::Engines;
use crate::typed::ExecContext;
use crate::typed::RecouplingCoefficientAction;
use crate::typed::{TransformExecError, TreeReplay};
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::sync::Arc;

use symtn_core::{
    BlockStructureContent, CheckedFusionAlgebra, CoupledSectorRegion, HomSpaceId,
    MultiplicityFreeRigidSymbols, Placement, RuleIdentity, SectorCodec, TensorStorage,
};
use symtn_matrixalgebra::{FactorScalar, HermitianTol};
#[cfg(test)]
use symtn_operations::stacked::{StackedDirectReplay, StackedStorageView, StackedStorageViewMut};
use symtn_tensors::{FusionOperand, OperationError};

#[cfg(feature = "cuda")]
use super::{dense_err, CudaFactorizationPayload, CudaPayload, CudaStorage};
use super::{
    owned_repr, require_restriction_set, restricted_space, restriction_runs,
    BoundDynamicFusionMapSpace, FactorExec, FactorizationScalar, FusionMode, GradedSpace,
    LegSelection, RealOf, SectorSpectrum, TensorMap, TensorScalar, TypedData, TypedSectorAdmission,
    TypedTensorBody, TypedTensorRepr, TypedTensorRootDispatch,
};
use crate::tensor_product::internal_layout_error;
use crate::Error;

#[path = "contract_batch.rs"]
mod contract_batch;
#[cfg(feature = "cuda")]
pub(in crate::typed) use contract_batch::{stacked_len, StackContractExec};

mod eig;
#[cfg(feature = "cuda")]
mod eig_cuda;
mod eigh;
#[cfg(feature = "cuda")]
mod exp_cuda;
mod factor;
#[cfg(feature = "cuda")]
mod factor_cuda;
mod matrix_functions;
#[cfg(feature = "cuda")]
mod matrix_functions_cuda;
mod pinv;
#[cfg(feature = "cuda")]
mod pinv_cuda;
mod qr;
mod routes;
mod svd;
mod values;
#[cfg(feature = "cuda")]
pub(super) mod values_cuda;
pub use eig::EigExec;
#[cfg(feature = "cuda")]
pub(in crate::typed) use factor::{StackPayloads, StackRoutes};
#[cfg(feature = "cuda")]
pub(in crate::typed) use factor_cuda::factor_routed;
pub use matrix_functions::{ExpExec, SolveExec};
pub use pinv::PinvExec;
#[cfg(feature = "cuda")]
pub(in crate::typed) use routes::routes;
pub use routes::RoutedOp;
pub use svd::StackTruncation;
pub use values::SpectraExec;

#[cfg(test)]
mod tests;

/// Content identity of a tensor's structure and placement.
///
/// Two signatures are equal exactly when the fusion-rule identity, the hom
/// space (every codomain and domain leg's sectors, degeneracies and dual
/// flags), the block structure content (fusion-tree blocks, their order and
/// dense offsets) and the placement are all equal. Equality never depends on
/// process-local intern ids, so it survives interner eviction,
/// `symtn::cache::clear` and oversized structures that bypass the interner.
///
/// The signature describes the logical structure only. It does not record
/// whether the payload is an owned dense buffer, a lazy adjoint or a compact
/// diagonal spectrum; a consumer that relies on the dense layout must admit
/// the representation separately.
///
/// Comparison is O(1) while the compared structures share their interned
/// allocations, and O(blocks) otherwise. `Hash` covers only O(1) prehashes;
/// signatures that differ only in block structure share a bucket and are
/// separated by `Eq`.
///
/// A rule whose identity is a category or group value (such as
/// `CategoryRule` or `LieGroupFusionRule`) is compared by value, so a
/// signature still equals one built later over an equal value after every
/// rule it was built with is dropped.
#[derive(Clone)]
pub struct StructureSignature {
    rule: RuleIdentity,
    homspace: HomSpaceId,
    // Why the content and not `content_id`: the id is a process-local
    // insertion counter reissued after eviction or reset, and oversized
    // contents never enter the interner, so equal content can carry
    // different ids.
    structure: Arc<BlockStructureContent>,
    placement: Placement,
}

impl PartialEq for StructureSignature {
    fn eq(&self, other: &Self) -> bool {
        self.first_mismatch(other).is_none()
    }
}

impl Eq for StructureSignature {}

impl Hash for StructureSignature {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.rule.hash(state);
        self.homspace.hash(state);
        self.placement.hash(state);
    }
}

/// The first determinant in which two [`StructureSignature`]s differ.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum SignatureField {
    /// Host or device ordinal.
    Placement,
    /// The fusion-rule identity.
    Rule,
    /// A codomain or domain leg's sectors, degeneracies or dual flag.
    HomSpace,
    /// The fusion-tree blocks, their order or dense offsets.
    BlockStructure,
}

/// A payload representation that is not an owned dense buffer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum PayloadRepresentation {
    /// A lazy adjoint view over its parent's payload.
    LazyAdjoint,
    /// A compact diagonal spectrum, whose dense layout is not stored.
    CompactDiagonal,
}

impl StructureSignature {
    /// The first field in which `other` differs, in the order `==` checks
    /// them, or `None` when the signatures are equal.
    pub(crate) fn first_mismatch(&self, other: &Self) -> Option<SignatureField> {
        if self.placement != other.placement {
            Some(SignatureField::Placement)
        } else if self.rule != other.rule {
            Some(SignatureField::Rule)
        } else if self.homspace != other.homspace {
            Some(SignatureField::HomSpace)
        } else if !(Arc::ptr_eq(&self.structure, &other.structure)
            || self.structure == other.structure)
        {
            Some(SignatureField::BlockStructure)
        } else {
            None
        }
    }
}

impl std::fmt::Debug for StructureSignature {
    // Why not derive: the hom-space key and block list are O(legs + blocks)
    // and would make a diagnostic proportional to the tensor's structure.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("StructureSignature")
            .field("rule", &self.rule)
            .field("content_id", &self.structure.id())
            .field("placement", &self.placement)
            .finish_non_exhaustive()
    }
}

impl<R, D, S> TensorMap<R, D, S>
where
    R: TypedSectorAdmission,
    S: StackExec<D>,
{
    /// The [`StructureSignature`] of this tensor's logical structure.
    ///
    /// Builds no new structure: it clones the shared hom-space and block
    /// structure handles.
    ///
    /// Only stackable storages have one: a signature keys stacking, and a
    /// `Mixed` payload's per-block residency is not part of the signature, so two of them
    /// differing only there would compare equal.
    pub fn structure_signature(&self) -> StructureSignature {
        StructureSignature::of_space(self.logical_space(), self.placement())
    }
}

impl StructureSignature {
    /// The signature of a tensor over `space` with `placement`.
    fn of_space<R: TypedSectorAdmission>(
        space: &BoundDynamicFusionMapSpace<R>,
        placement: Placement,
    ) -> Self {
        // Why the space's identity: it is the identity the layout was
        // validated against.
        let rule = space.space().rule_identity().clone();
        StructureSignature {
            rule,
            homspace: space.space().homspace().id(),
            structure: space.space().structure().content_key(),
            placement,
        }
    }
}

/// `B` tensors of one [`StructureSignature`] in one buffer: member `i`
/// occupies `[i * L, (i + 1) * L)`, where `L` is the signature's required
/// payload length. There is no padding and no member leg; the member axis
/// exists only as this stride.
///
/// A stack is an operand of a batched operation, not a tensor. It
/// deliberately does not implement `TensorStorage`, whose `len` would be
/// `B * L` and would let an ordinary per-tensor kernel run on member 0 only:
///
/// ```compile_fail
/// use symtn::expert::TensorStorage;
/// use symtn::sector::U1FusionRule;
/// use symtn::StackedTensorMap;
///
/// fn as_storage<S: TensorStorage<f64>>(_: &S) {}
/// fn reject(stack: &StackedTensorMap<U1FusionRule, f64>) {
///     as_storage(stack);
/// }
/// ```
///
/// The same imports compile when the stack is used as a stack:
///
/// ```
/// use symtn::expert::TensorStorage;
/// use symtn::sector::U1FusionRule;
/// use symtn::StackedTensorMap;
///
/// fn as_storage<S: TensorStorage<f64>>(_: &S) {}
/// fn accept(stack: &StackedTensorMap<U1FusionRule, f64>) {
///     let _ = stack.signature();
///     as_storage(&vec![0.0_f64]);
/// }
/// ```
pub struct StackedTensorMap<R, D, S = Vec<D>> {
    pub(super) space: BoundDynamicFusionMapSpace<R>,
    signature: StructureSignature,
    pub(super) storage: S,
    pub(super) members: usize,
    pub(super) member_len: usize,
    _payload: PhantomData<D>,
}

impl<R, D, S> core::fmt::Debug for StackedTensorMap<R, D, S> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("StackedTensorMap")
            .field("signature", &self.signature)
            .field("members", &self.members)
            .field("member_len", &self.member_len)
            .finish_non_exhaustive()
    }
}

impl<R, D, S> StackedTensorMap<R, D, S> {
    /// The signature every member shares, with the stack's placement.
    pub fn signature(&self) -> &StructureSignature {
        &self.signature
    }

    /// Number of legs of every member.
    fn rank(&self) -> usize {
        let homspace = self.space.space().homspace();
        homspace.codomain().len() + homspace.domain().len()
    }

    /// The member count `B`. Never zero: [`Self::pack`] rejects an empty
    /// batch.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.members
    }

    /// Checks a [`Self::select`] index list and returns the selected payload
    /// length `B' * L`.
    fn selection_len(&self, members: &[usize]) -> Result<usize, Error> {
        if members.is_empty() {
            return Err(Error::InvalidArgument(
                "a stack needs at least one member".into(),
            ));
        }
        if let Some(&member) = members.iter().find(|&&member| member >= self.members) {
            return Err(Error::BatchMemberOutOfRange {
                member,
                len: self.members,
            });
        }
        self.member_len
            .checked_mul(members.len())
            .ok_or_else(|| Error::InvalidArgument("stacked payload length overflows usize".into()))
    }

    /// A stack of this one's member count over `space`, holding `storage`;
    /// the placement is read from `storage`.
    fn with_space<E, T: TensorStorage<E>>(
        &self,
        space: BoundDynamicFusionMapSpace<R>,
        storage: T,
    ) -> Result<StackedTensorMap<R, E, T>, Error>
    where
        R: TypedSectorAdmission,
    {
        Ok(StackedTensorMap {
            signature: StructureSignature::of_space(&space, storage.placement()),
            member_len: space.space().required_len(),
            space,
            storage,
            members: self.members,
            _payload: PhantomData,
        })
    }

    /// This stack's space and signature over `storage` holding
    /// `members` members; the placement is read from `storage`.
    pub(super) fn with_storage<T: TensorStorage<D>>(
        &self,
        storage: T,
        members: usize,
    ) -> StackedTensorMap<R, D, T> {
        StackedTensorMap {
            space: self.space.clone(),
            signature: StructureSignature {
                placement: storage.placement(),
                ..self.signature.clone()
            },
            storage,
            members,
            member_len: self.member_len,
            _payload: PhantomData,
        }
    }
}

impl<R, D> StackedTensorMap<R, D>
where
    R: TypedSectorAdmission,
    D: Copy,
{
    /// Copies `members` into one stacked buffer: one allocation of `B * L`
    /// elements and `B` copies.
    ///
    /// Every member is checked before anything is copied. A lazy adjoint or
    /// a compact diagonal member returns [`Error::UnsupportedBatchMember`];
    /// a member whose signature differs from member 0's returns
    /// [`Error::BatchSignatureMismatch`] naming that member and the first
    /// differing field. An empty batch is an [`Error::InvalidArgument`].
    ///
    /// Lazy adjoints are not packed: materialize one first.
    pub fn pack<T: AsRef<TensorMap<R, D>>>(members: &[T]) -> Result<Self, Error> {
        let first = members
            .first()
            .ok_or_else(|| Error::InvalidArgument("a stack needs at least one member".into()))?
            .as_ref();
        let signature = first.structure_signature();
        let payloads = members
            .iter()
            .enumerate()
            .map(|(member, tensor)| {
                let tensor = tensor.as_ref();
                let payload = dense_payload(tensor).map_err(|representation| {
                    Error::UnsupportedBatchMember {
                        member,
                        representation,
                    }
                })?;
                match signature.first_mismatch(&tensor.structure_signature()) {
                    Some(field) => Err(Error::BatchSignatureMismatch {
                        member: Some(member),
                        field,
                    }),
                    None => Ok(payload),
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let space = first.logical_space().clone();
        let member_len = space.space().required_len();
        let total = member_len.checked_mul(members.len()).ok_or_else(|| {
            Error::InvalidArgument("stacked payload length overflows usize".into())
        })?;
        let mut storage = Vec::with_capacity(total);
        for payload in payloads {
            storage.extend_from_slice(payload);
        }
        Ok(Self {
            space,
            signature,
            storage,
            members: members.len(),
            member_len,
            _payload: PhantomData,
        })
    }

    /// An owned, bit-identical copy of member `i`.
    ///
    /// An index at or past [`Self::len`] is
    /// [`Error::BatchMemberOutOfRange`].
    pub fn member(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        i: usize,
    ) -> Result<TensorMap<R, D>, Error> {
        let engines = &mut cx.engines();
        self.member_impl(engines, i)
    }

    fn member_impl(&self, engines: &mut Engines<'_>, i: usize) -> Result<TensorMap<R, D>, Error> {
        super::admit_host_engine(engines)?;
        if i >= self.members {
            return Err(Error::BatchMemberOutOfRange {
                member: i,
                len: self.members,
            });
        }
        let start = i * self.member_len;
        let data = self.storage[start..start + self.member_len].to_vec();
        Ok(TensorMap {
            repr: owned_repr(TypedTensorBody::dense(self.space.clone(), data)),
        })
    }
}

impl<R, D, S: StackExec<D>> StackedTensorMap<R, D, S> {
    /// A new stack whose member `j` is member `members[j]` of this one, with
    /// the same signature and placement.
    ///
    /// Indices may appear in any order and may repeat (a repeated index
    /// replicates that member), so the result can be longer than this stack.
    /// An index at or past [`Self::len`] is
    /// [`Error::BatchMemberOutOfRange`]; an empty list is an
    /// [`Error::InvalidArgument`], because a stack is never empty. Both are
    /// checked before anything is allocated.
    ///
    /// This is how a caller drops the members a batched call rejected, or
    /// splits a stack into groups whose truncated signatures agree.
    ///
    /// # Cost
    ///
    /// Host: one allocation of `members.len() * L` elements and one slice
    /// copy per selected member. CUDA: one upload of the `members.len()`
    /// member offsets and one Tenferro `gather` launch per call, whatever
    /// `B` and the block structure; the gather allocates the result buffer.
    /// Nothing is downloaded and nothing waits on the device.
    pub fn select(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        members: &[usize],
    ) -> Result<Self, Error> {
        let engines = &mut cx.engines();
        self.select_impl(engines, members)
    }

    fn select_impl(&self, engines: &mut Engines<'_>, members: &[usize]) -> Result<Self, Error> {
        let len = self.selection_len(members)?;
        S::select_members(engines, self, members, len)
    }
}

impl<R, D, S> StackedTensorMap<R, D, S>
where
    R: TypedSectorAdmission,
    D: TensorScalar,
    S: StackExec<D>,
{
    /// Restricts the listed legs of every member: member `i` of the result
    /// is `self.member(i)?.restrict_leg(engine, legs)?`, bit for bit, with the same
    /// space and signature.
    ///
    /// One set of selections serves every member, which is what grouping
    /// members by their truncated signature (then [`Self::select`])
    /// produces.
    ///
    /// # Cost
    ///
    /// Host: the eager block plan is built once; each destination block is
    /// then one strided copy for all `B` members and all restricted legs, the
    /// member axis being one more dimension of the copy. `B · L'` elements
    /// move into one output allocation, left unfilled when the blocks tile it
    /// (as eager), plus `O(rank + blocks)` structural work independent of
    /// `B`.
    ///
    /// CUDA: the eager device restriction with the member axis as one more
    /// dimension of every move: one upload of a move table of
    /// `O(blocks · pieces · rank)` words and one move-kernel launch per call,
    /// whatever `B`, into one zero-filled `[L', B]` output. Nothing is
    /// downloaded and nothing waits on the device.
    ///
    /// # Errors
    ///
    /// Exactly the eager [`TensorMap::restrict_leg`] errors for a dense
    /// payload: an empty set, an out-of-range or repeated axis, or a leg
    /// other than [`LegSelection::parent`] is an [`Error::InvalidArgument`],
    /// a selection of another rule is [`Error::RuleMismatch`]. Nothing is
    /// allocated before every check.
    pub fn restrict_leg(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        legs: &[(usize, &LegSelection<R>)],
    ) -> Result<Self, Error>
    where
        R::Mode: TypedTensorRootDispatch<R>,
    {
        let engines = &mut cx.engines();
        self.restrict_leg_impl(engines, legs)
    }

    fn restrict_leg_impl(
        &self,
        engines: &mut Engines<'_>,
        legs: &[(usize, &LegSelection<R>)],
    ) -> Result<Self, Error>
    where
        R::Mode: TypedTensorRootDispatch<R>,
    {
        require_restriction_set(&self.space, legs)?;
        let destination = restricted_space(&self.space, legs)?;
        S::restrict_members(engines, self, destination, legs)
    }
}

impl<R, D, S> StackedTensorMap<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorRootDispatch<R>,
    D: TensorScalar,
    S: StackExec<D>,
{
    /// The diagonal of every member of a stack of one-leg maps
    /// `W_out <- W_in`, on the host: [`TensorMap::diagview`] of all members.
    /// It is how the eigenvalues of a stacked [`Self::eigh_full`] and the
    /// singular values of a stacked [`Self::svd_compact`] are read.
    ///
    /// One entry per coupled sector, in the order of `TensorMap::diagview`.
    /// Its `values` hold that sector's diagonal of every member in member
    /// order: with `n = values.len() / self.len()`, member `i` has
    /// `values[i * n..(i + 1) * n]`.
    ///
    /// ```
    /// use symtn::sector::{charge, U1FusionRule};
    /// use symtn::{GradedSpace, StackedTensorMap, TensorMap};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let leg = GradedSpace::new(U1FusionRule, [(charge(0), 2)])?;
    /// let member = |engine: &mut _, x: f64| {
    ///     TensorMap::from_subblock_fn(engine, [&leg], [&leg], |_, at| x + at[0] as f64)
    /// };
    /// let stack = StackedTensorMap::pack(&[member(engine, 1.0)?, member(engine, 5.0)?])?;
    /// let diagonals = stack.diagview(engine)?;
    /// assert_eq!(diagonals[0].values, [1.0, 2.0, 5.0, 6.0]);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// # Cost
    ///
    /// `O(B · Σ k)` reads for `k` diagonal entries per sector, and one
    /// allocation per sector whatever the member count `B`. CUDA: one move
    /// table upload, one gather launch into a buffer of `B · Σ k` elements
    /// and one download of it, which waits for the work queued before it;
    /// nothing when the diagonals are empty.
    ///
    /// # Errors
    ///
    /// Those of `TensorMap::diagview`: [`Error::InvalidArgument`] for
    /// members that are not rank-(1,1) maps, and the rule's own error for a
    /// sector it cannot decode.
    pub fn diagview(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
    ) -> Result<Vec<SectorSpectrum<R::Sector, D>>, Error> {
        const OPERATION: &str = "diagview";
        super::inspection::require_bond_map(&self.space, OPERATION)?;
        let diagonals = super::inspection::dense_diagonals(&self.space, OPERATION)?;
        let values = S::member_diagonals(&mut cx.engines(), self, &diagonals)?;
        super::inspection::labelled_spectra(
            &self.space,
            diagonals
                .iter()
                .zip(values)
                .map(|(diagonal, values)| symtn_matrixalgebra::SectorSpectrum {
                    sector: diagonal.sector,
                    values,
                })
                .collect(),
        )
    }
}

/// The member kernels of a stack for one storage:
/// [`StackedTensorMap::select`], [`StackedTensorMap::restrict_leg`] and
/// [`StackedTensorMap::diagview`] own the checks and the result's structure,
/// and call one of these.
///
/// Why not a subtrait of [`super::TypedStorage`]: these kernels move member
/// elements and never read the rule, and the CUDA `TypedStorage` impl is
/// bounded by the device admission, which would remove the device `select`
/// and `restrict_leg` of a stack whose rule has none.
#[doc(hidden)]
pub trait StackExec<D>: TensorStorage<D> + super::storage::sealed::Sealed + Sized {
    /// The stack of `stack`'s members `members`, whose checked payload
    /// length is `len`.
    fn select_members<R>(
        engines: &mut Engines<'_>,
        stack: &StackedTensorMap<R, D, Self>,
        members: &[usize],
        len: usize,
    ) -> Result<StackedTensorMap<R, D, Self>, Error>;

    /// The stack over the checked `destination` holding every member of
    /// `stack` restricted by `legs`.
    fn restrict_members<R: TypedSectorAdmission>(
        engines: &mut Engines<'_>,
        stack: &StackedTensorMap<R, D, Self>,
        destination: BoundDynamicFusionMapSpace<R>,
        legs: &[(usize, &LegSelection<R>)],
    ) -> Result<StackedTensorMap<R, D, Self>, Error>
    where
        D: TensorScalar;

    /// Per entry of `diagonals`, that diagonal of every member of `stack`,
    /// in member order.
    fn member_diagonals<R>(
        engines: &mut Engines<'_>,
        stack: &StackedTensorMap<R, D, Self>,
        diagonals: &[super::inspection::BlockDiagonal],
    ) -> Result<Vec<Vec<D>>, Error>;

    /// The payload of `replay` on each of the `members` members in `source`.
    fn replay_members<C: Copy + Send + Sync + 'static>(
        engines: &mut Engines<'_>,
        replay: TreeReplay<'_, D, C>,
        source: &Self,
        members: usize,
    ) -> Result<Self, TransformExecError>
    where
        D: TensorScalar + RecouplingCoefficientAction<C>;
}

impl<D: Copy> StackExec<D> for Vec<D> {
    fn replay_members<C: Copy + Send + Sync + 'static>(
        engines: &mut Engines<'_>,
        replay: TreeReplay<'_, D, C>,
        source: &Self,
        members: usize,
    ) -> Result<Self, TransformExecError>
    where
        D: TensorScalar + RecouplingCoefficientAction<C>,
    {
        (replay.members)(
            super::host_engine(engines),
            replay.lease.context(),
            replay.structure,
            replay.destination,
            replay.source,
            source,
            members,
        )
    }

    fn select_members<R>(
        engines: &mut Engines<'_>,
        stack: &StackedTensorMap<R, D>,
        members: &[usize],
        len: usize,
    ) -> Result<StackedTensorMap<R, D>, Error> {
        super::admit_host_engine(engines)?;
        let mut storage = Vec::with_capacity(len);
        for &member in members {
            storage
                .extend_from_slice(&stack.storage[member * stack.member_len..][..stack.member_len]);
        }
        Ok(stack.with_storage(storage, members.len()))
    }

    fn restrict_members<R: TypedSectorAdmission>(
        engines: &mut Engines<'_>,
        stack: &StackedTensorMap<R, D>,
        destination: BoundDynamicFusionMapSpace<R>,
        legs: &[(usize, &LegSelection<R>)],
    ) -> Result<StackedTensorMap<R, D>, Error>
    where
        D: TensorScalar,
    {
        super::admit_host_engine(engines)?;
        let data = symtn_tensors::stacked_fusion_restrict_owned(
            destination.space().structure(),
            FusionOperand::direct(stack.space.space()),
            &stack.storage,
            stack.members,
            &restriction_runs(stack.rank(), legs),
        )
        .map_err(Error::from)?;
        stack.with_space(destination, data)
    }

    fn member_diagonals<R>(
        engines: &mut Engines<'_>,
        stack: &StackedTensorMap<R, D>,
        diagonals: &[super::inspection::BlockDiagonal],
    ) -> Result<Vec<Vec<D>>, Error> {
        super::admit_host_engine(engines)?;
        Ok(diagonals
            .iter()
            .map(|diagonal| {
                let mut values = Vec::with_capacity(diagonal.count * stack.members);
                for member in 0..stack.members {
                    let start = member * stack.member_len + diagonal.offset;
                    values.extend(
                        (0..diagonal.count).map(|i| stack.storage[start + i * diagonal.step]),
                    );
                }
                values
            })
            .collect())
    }
}

/// Why a [`BatchError::MemberRejected`] member failed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum MemberFault {
    /// A coupled-sector block is not Hermitian under the eager rule
    /// `||(A - A†)/2||_F <= 64 eps ||A||_F`, or holds a non-finite entry.
    NotHermitian,
    /// The solver returned a non-finite eigenvalue.
    NonFiniteEigenvalue,
    /// A coupled-sector block of the divisor is singular: its LU
    /// factorization has an exactly zero pivot.
    Singular,
}

/// The error of a stacked factorization. A batch fails as a whole:
/// no member's output is returned when any member fails.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum BatchError {
    /// Every member that failed, in member order, with its reason. Admission
    /// rejections are found before any solver work.
    MemberRejected {
        /// `(member, fault)` for each failing member.
        members: Vec<(usize, MemberFault)>,
    },
    /// The device solver failed on coupled-sector block `block` (the index of
    /// the block among the source's coupled sectors, in layout order).
    ///
    /// The member is named only in the text of `source`, and only for a block
    /// symtn's own kernel solved: Tenferro reads the solver status of a whole
    /// batch and reports its first failure without the member index.
    Solver {
        /// The coupled-sector block whose solve failed.
        block: usize,
        /// The backend's error.
        source: Error,
    },
    /// A structural, capability or backend error, or a non-finite entry of a
    /// member, as the eager operation reports it. The member is not named.
    Operation(Error),
}

impl From<Error> for BatchError {
    fn from(error: Error) -> Self {
        Self::Operation(error)
    }
}

impl std::fmt::Display for BatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MemberRejected { members } => write!(f, "batch members rejected: {members:?}"),
            Self::Solver { block, .. } => {
                write!(f, "solver failed on coupled-sector block {block}")
            }
            // Transparent: the eager operation's own error, reported as is.
            Self::Operation(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for BatchError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::MemberRejected { .. } => None,
            Self::Solver { source, .. } => Some(source),
            Self::Operation(error) => std::error::Error::source(error),
        }
    }
}

/// The owned dense payload of `tensor`, or its representation when it is not
/// an owned dense buffer.
pub(super) fn dense_payload<R, D, S>(
    tensor: &TensorMap<R, D, S>,
) -> Result<&S, PayloadRepresentation> {
    match &tensor.repr {
        TypedTensorRepr::Adjoint(_) => Err(PayloadRepresentation::LazyAdjoint),
        TypedTensorRepr::Owned(body) => match body.data.as_ref() {
            TypedData::Dense(data) => Ok(data),
            TypedData::Diagonal(_) => Err(PayloadRepresentation::CompactDiagonal),
        },
    }
}

#[cfg(feature = "cuda")]
impl<D: CudaPayload> StackExec<D> for CudaStorage<D> {
    fn replay_members<C: Copy + Send + Sync + 'static>(
        engines: &mut Engines<'_>,
        replay: TreeReplay<'_, D, C>,
        source: &Self,
        members: usize,
    ) -> Result<Self, TransformExecError>
    where
        D: TensorScalar + RecouplingCoefficientAction<C>,
    {
        let mut lease = crate::engine_lease::cuda_call(super::cuda_engine(engines, source))?;
        let (cuda, executor) = lease.split();
        super::ensure_cuda_owns(cuda, "transform", &[&source.0])?;
        let len = replay.destination.required_len();
        let mut output = CudaStorage::zeros_members(cuda, len, members).map_err(Error::from)?;
        executor.replay_with_destination_scales(
            cuda,
            replay.structure,
            replay.destination,
            replay.source,
            &mut output,
            source,
            D::from_real(1.0),
            super::CudaTreeTransformDestination::Overwrite,
            &[],
            members,
        )?;
        drop(lease);
        Ok(output)
    }

    fn select_members<R>(
        engines: &mut Engines<'_>,
        stack: &StackedTensorMap<R, D, Self>,
        members: &[usize],
        _len: usize,
    ) -> Result<StackedTensorMap<R, D, Self>, Error> {
        let mut lease =
            crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, &stack.storage))?;
        let storage =
            stack
                .storage
                .gather_members(&mut lease, stack.member_len, stack.members, members)?;
        Ok(stack.with_storage(storage, members.len()))
    }

    fn restrict_members<R: TypedSectorAdmission>(
        engines: &mut Engines<'_>,
        stack: &StackedTensorMap<R, D, Self>,
        destination: BoundDynamicFusionMapSpace<R>,
        legs: &[(usize, &LegSelection<R>)],
    ) -> Result<StackedTensorMap<R, D, Self>, Error>
    where
        D: TensorScalar,
    {
        // The eager kernel's per-block, per-piece copies, each with the member
        // axis as one more dimension: one move table and one launch whatever
        // `B`, the block count and the number of restricted legs.
        let items = super::cuda_transfer::restriction_moves(
            destination.space().structure(),
            stack.space.space(),
            &restriction_runs(stack.rank(), legs),
            false,
            Some(stack.members),
        )?;
        let storage = super::cuda_transfer::cuda_restriction_launch::<R, D>(
            engines,
            &stack.storage,
            stack.member_len,
            destination.space().required_len(),
            &items,
            Some(stack.members),
            "restrict_leg",
        )?;
        stack.with_space(destination, storage)
    }

    fn member_diagonals<R>(
        engines: &mut Engines<'_>,
        stack: &StackedTensorMap<R, D, Self>,
        diagonals: &[super::inspection::BlockDiagonal],
    ) -> Result<Vec<Vec<D>>, Error> {
        super::cuda_ops::cuda_diagonals(
            engines,
            &stack.storage,
            (stack.member_len, stack.members),
            diagonals,
            "diagview",
        )
    }
}
