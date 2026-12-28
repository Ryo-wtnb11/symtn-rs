//! User-layer error type.

use std::fmt;
use std::sync::Arc;

use symtn_core::CheckedGenericStructureError;
use symtn_core::{
    CU1Error, CategoryAdmissionError, CoreError, Device, FusionAlgebraError, GroupError,
    HalfIntError, LieError, LieRuleError, ProductRuleError, TableError, U1Error, ZNError,
};
use symtn_matrixalgebra::seam::CheckedGenericFactorPlanError;
use symtn_matrixalgebra::TruncationError;
use symtn_tensors::{CheckedGenericPlanError, OperationError, PhysicalConversionError};

use crate::tensor_product::CheckedGenericTensorProductError;

use crate::typed::{PayloadRepresentation, SignatureField};

/// The error every [`TensorMap`](crate::TensorMap) and
/// [`GradedSpace`](crate::GradedSpace) operation returns.
///
/// Lower-layer errors ([`CoreError`], [`OperationError`]) are passed through,
/// except that a lower internal invariant ([`OperationError::Internal`],
/// [`OperationError::StructureMismatch`]) becomes [`Error::Internal`] and a
/// device tree-transform limit becomes [`Error::UnsupportedOnDevice`].
/// [`Error::Internal`] reports a bug in symtn itself, whichever layer
/// detects it; the remaining variants report user-level misuse (such as
/// mixing rules).
///
/// A wrapping variant's `Display` names only its own layer; the wrapped error
/// is reached through [`std::error::Error::source`], so a chain printer shows
/// each message once.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// Structural error bubbled up from `symtn-core` (boxed: the expert
    /// error types are large, and boxing keeps `Result<_, Error>` returns
    /// small — the `clippy::result_large_err` fix).
    Core(Box<CoreError>),
    /// Execution error bubbled up from the expert operation layer (boxed,
    /// same reason).
    Operation(Box<OperationError>),
    /// A finite encoded fusion algebra cannot represent the requested
    /// mathematical dual or fusion output.
    FusionAlgebra(Box<FusionAlgebraError>),
    /// The operands carry different fusion rules (e.g. U1 vs Z2).
    RuleMismatch,
    /// The operands live on different placements (host vs device, different
    /// devices, or different CUDA engines, which are separate allocation
    /// domains even on one device); transfer explicitly with `place` first.
    PlacementMismatch,
    /// The operation has no device implementation yet; the message says
    /// which. Device tensors never fall back to host execution silently —
    /// move the tensor explicitly with `place` on a `CpuEngine`.
    UnsupportedOnDevice(String),
    /// Invalid user input (axes, sectors, spaces); the message says what.
    InvalidArgument(String),
    /// The array passed to
    /// [`TensorMap::from_array`](crate::TensorMap::from_array)
    /// does not fit the symmetry of the legs.
    NotSymmetric {
        /// Frobenius norm of the part that a symmetric tensor cannot hold;
        /// NaN or infinite when an entry is.
        residual: f64,
    },
    /// A broken internal invariant of symtn: a bug in this library, not a
    /// misuse, and no input change avoids it. The payload names the
    /// invariant; please report it.
    Internal(&'static str),
    /// A destination passed to an `*_into` operation shares its storage with
    /// another handle: a shallow `Clone`, or an input of the same call (a
    /// lazy adjoint's parent included). Writing it would change that handle
    /// too, and replacing it would silently allocate, so the operation does
    /// neither; drop the other handles or pass a tensor of its own.
    DestinationShared,
    /// A destination passed to an `*_into` operation is not an owned dense
    /// buffer, so the operation cannot overwrite it in place.
    UnsupportedDestination {
        /// The destination's payload representation.
        representation: PayloadRepresentation,
    },
    /// A batch operand does not match one structure signature: `member` is
    /// the first differing member of a pack, or `None` when a whole stack
    /// differs from a prepared handle. `field` is the first differing
    /// determinant.
    BatchSignatureMismatch {
        /// The differing member of a pack; `None` for a whole stack.
        member: Option<usize>,
        /// The first differing determinant.
        field: SignatureField,
    },
    /// A batch member's payload is not an owned dense buffer.
    UnsupportedBatchMember {
        /// The rejected member.
        member: usize,
        /// Its payload representation.
        representation: PayloadRepresentation,
    },
    /// A member index is not below the stack's member count.
    BatchMemberOutOfRange {
        /// The requested member.
        member: usize,
        /// The stack's member count.
        len: usize,
    },
    /// The operation cannot consume this input without copying its payload,
    /// and it does not copy silently. `alternative` names the explicit remedy.
    Unsupported {
        /// The refusing operation.
        operation: &'static str,
        /// The explicit operation that makes the input consumable.
        alternative: Alternative,
    },
    /// A metered execution observed more payload bytes than the ceiling its
    /// caller set. `required` saturates at `usize::MAX` when the byte count
    /// overflows.
    WorkspaceLimitExceeded {
        /// The caller's byte ceiling.
        limit: usize,
        /// The observed payload bytes.
        required: usize,
    },
    /// The operation has no derivative rule for tracked tensors (feature
    /// `autodiff`): it names the refusing operation. A tracked tensor is
    /// never computed on untracked, so its gradient would be lost.
    #[cfg(feature = "autodiff")]
    UnsupportedAutodiff {
        /// The refusing operation.
        operation: &'static str,
    },
    /// The automatic-differentiation engine refused or failed a tracked
    /// computation (feature `autodiff`); the message says why.
    #[cfg(feature = "autodiff")]
    Autodiff(String),
    /// A factorization pullback under
    /// [`DegeneracyPolicy::Strict`](crate::DegeneracyPolicy::Strict) received a cotangent with a
    /// gauge-dependent part above `gauge_atol` (feature `autodiff`): the loss
    /// depends on the arbitrary basis of a degenerate subspace, on a
    /// factor's columns past its numerical rank, or on `x^p` (`p < 1`) of a
    /// value of `diagonal_pow` below `rank_atol`, where it has no
    /// derivative, so it has no gradient. MatrixAlgebraKit only warns here.
    #[cfg(feature = "autodiff")]
    GaugeDependentCotangent {
        /// The factorization, e.g. `"eigh_full"`, or `"diagonal_pow"`.
        operation: &'static str,
        /// The first coupled sector, in sector order, whose part exceeds the
        /// tolerance.
        sector: crate::sector::SectorId,
        /// That part's largest magnitude.
        magnitude: f64,
    },
    /// `place` would allocate more on `device` than it has available, so it
    /// allocated and transferred nothing. `available` is the device's total
    /// memory less a headroom of `max(512 MiB, total / 10)` less the bytes
    /// the engine's runtime already holds; other processes are not seen.
    DeviceMemory {
        /// The device that cannot hold its part.
        device: Device,
        /// The bytes the placement allocates on `device`.
        needed: usize,
        /// The bytes still available there.
        available: usize,
    },
    /// A checked Generic provider or structural admission failed. The source
    /// is the [`CheckedGenericStructureError`]
    /// of the rule's provider error type; recover it with `downcast_ref`.
    CheckedGenericStructure(ExternalError),
    /// A checked Generic operation plan failed to build or replay. The source
    /// is the [`CheckedGenericPlanError`]
    /// of the rule's provider error type; recover it with `downcast_ref`.
    CheckedGenericPlan(ExternalError),
    /// A checked Generic tensor product failed to prepare or execute. The
    /// source is the
    /// [`CheckedGenericTensorProductError`]
    /// of the rule's provider error type; recover it with `downcast_ref`.
    CheckedGenericTensorProduct(ExternalError),
    /// A step outside the tensor operations failed: building a sector label,
    /// group or fusion rule, a physical-basis conversion, serialization, a
    /// batched factorization's member or solver, building a thread pool,
    /// opening a CUDA engine, or a krylov solver. The original error is the
    /// [`source`](std::error::Error::source); recover its type with
    /// `downcast_ref`.
    External(ExternalError),
}

/// The original error of an [`Error::External`], kept as is.
///
/// Every `std::error::Error + Send + Sync + 'static` converts into it, so an
/// application can carry its own errors through `?` as well. Equality is
/// identity of the retained error: clones compare equal, and two separately
/// converted errors do not, because an arbitrary error has no equality.
#[derive(Clone)]
pub struct ExternalError(Arc<dyn std::error::Error + Send + Sync>);

// Why not `impl std::error::Error for ExternalError`: that impl would make
// this blanket conversion overlap `From<T> for T`.
impl<E: std::error::Error + Send + Sync + 'static> From<E> for ExternalError {
    fn from(error: E) -> Self {
        Self(Arc::new(error))
    }
}

impl fmt::Debug for ExternalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.0, f)
    }
}

impl PartialEq for ExternalError {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// The explicit remedy an [`Error::Unsupported`] names. Its `Display` is the
/// remedy's method name.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Alternative {
    /// Copy the input into an owned dense tensor with
    /// [`TensorMap::materialize`](crate::TensorMap::materialize) and pass that instead.
    Materialize,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(_) => f.write_str("invalid tensor structure"),
            Self::Operation(_) => f.write_str("tensor operation failed"),
            Self::FusionAlgebra(_) => {
                f.write_str("the fusion algebra cannot represent the requested dual or fusion output")
            }
            Self::RuleMismatch => write!(f, "operands use different fusion rules"),
            Self::PlacementMismatch => write!(
                f,
                "operands live on different placements (transfer explicitly first)"
            ),
            Self::UnsupportedOnDevice(message) => {
                write!(f, "unsupported on device: {message}")
            }
            Self::InvalidArgument(message) => write!(f, "invalid argument: {message}"),
            Self::NotSymmetric { residual } => write!(
                f,
                "the array does not fit the symmetry: a part of norm {residual:e} would be lost"
            ),
            Self::Internal(what) => {
                write!(f, "internal invariant violated ({what}); please report this")
            }
            Self::DestinationShared => write!(
                f,
                "the destination shares its storage with another tensor handle"
            ),
            Self::UnsupportedDestination { representation } => write!(
                f,
                "the destination is a {representation:?} payload; *_into needs an owned dense destination"
            ),
            Self::BatchSignatureMismatch {
                member: Some(member),
                field,
            } => write!(f, "batch member {member} differs from member 0 in {field:?}"),
            Self::BatchSignatureMismatch {
                member: None,
                field,
            } => write!(f, "stack differs from the prepared handle in {field:?}"),
            Self::UnsupportedBatchMember {
                member,
                representation,
            } => write!(f, "batch member {member} is a {representation:?} payload; pack needs owned dense members"),
            Self::BatchMemberOutOfRange { member, len } => {
                write!(f, "member {member} is out of range for a stack of {len}")
            }
            Self::Unsupported {
                operation,
                alternative,
            } => write!(
                f,
                "{operation} cannot consume this input without copying it; call `{alternative}` on it first"
            ),
            #[cfg(feature = "autodiff")]
            Self::UnsupportedAutodiff { operation } => {
                write!(f, "{operation} has no derivative rule for tracked tensors")
            }
            #[cfg(feature = "autodiff")]
            Self::Autodiff(message) => write!(f, "automatic differentiation failed: {message}"),
            #[cfg(feature = "autodiff")]
            Self::GaugeDependentCotangent {
                operation,
                sector,
                magnitude,
            } => write!(
                f,
                "the {operation} cotangent depends on the gauge of a degenerate subspace in \
                 sector {sector:?} (magnitude {magnitude:e})"
            ),
            Self::WorkspaceLimitExceeded { limit, required } => write!(
                f,
                "observed {required} payload bytes, the workspace ceiling is {limit}"
            ),
            Self::DeviceMemory {
                device,
                needed,
                available,
            } => write!(
                f,
                "placing needs {needed} bytes on {device:?}, {available} are available"
            ),
            Self::CheckedGenericStructure(_) => {
                f.write_str("checked Generic structure admission failed")
            }
            Self::CheckedGenericPlan(_) => f.write_str("checked Generic operation plan failed"),
            Self::CheckedGenericTensorProduct(_) => {
                f.write_str("checked Generic tensor product failed")
            }
            Self::External(_) => f.write_str("a step outside the tensor operations failed"),
        }
    }
}

impl fmt::Display for Alternative {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Materialize => f.write_str("materialize"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Core(err) => Some(err.as_ref()),
            Self::Operation(err) => Some(err.as_ref()),
            Self::FusionAlgebra(err) => Some(err.as_ref()),
            Self::CheckedGenericStructure(err)
            | Self::CheckedGenericPlan(err)
            | Self::CheckedGenericTensorProduct(err)
            | Self::External(err) => Some(&*err.0),
            _ => None,
        }
    }
}

/// A core error the facade reports as is, except an axis-list rejection,
/// which is the operations crate's variant (`OperationError::from`):
/// one facade variant per axis-misuse kind.
impl From<CoreError> for Error {
    fn from(err: CoreError) -> Self {
        match OperationError::from(err) {
            OperationError::Core(err) => Self::Core(Box::new(err)),
            axis => Self::Operation(Box::new(axis)),
        }
    }
}

impl From<OperationError> for Error {
    fn from(err: OperationError) -> Self {
        match err {
            OperationError::FusionAlgebra(cause) => Self::FusionAlgebra(cause),
            OperationError::UnsupportedDeviceTreeTransform { message } => {
                Self::UnsupportedOnDevice(message.to_owned())
            }
            OperationError::Internal { message } => Self::Internal(message),
            // Why not keep the `tensor` name: `Error::Internal` holds a
            // `&'static str`, and no facade input reaches this precondition.
            OperationError::StructureMismatch { .. } => {
                Self::Internal("an operand does not match the structure its plan was compiled for")
            }
            other => Self::Operation(Box::new(other)),
        }
    }
}

impl From<TruncationError> for Error {
    fn from(err: TruncationError) -> Self {
        OperationError::from(err).into()
    }
}

impl From<FusionAlgebraError> for Error {
    fn from(err: FusionAlgebraError) -> Self {
        Self::FusionAlgebra(Box::new(err))
    }
}

/// Errors whose type is the whole report: each is moved, unchanged, into
/// [`Error::External`].
macro_rules! external {
    ($(impl$(<$($p:ident),*>)? for $t:ty;)*) => {$(
        impl$(<$($p: std::error::Error + Send + Sync + 'static),*>)? From<$t> for Error {
            fn from(err: $t) -> Self {
                Self::External(err.into())
            }
        }
    )*};
}

external! {
    impl for U1Error;
    impl for ZNError;
    impl for HalfIntError;
    impl for CU1Error;
    impl for LieError;
    impl for TableError;
    impl for GroupError;
    impl for LieRuleError;
    impl<E> for CategoryAdmissionError<E>;
    impl<L, R> for ProductRuleError<L, R>;
    impl<C, P> for crate::error::EncodeError<C, P>;
    impl<C, F> for crate::error::DecodeError<C, F>;
    impl for crate::error::PoolError;
}
#[cfg(feature = "cuda")]
external! {
    impl for crate::error::CudaEngineError;
}

/// A batched factorization: its eager operation error comes back as itself;
/// a member rejection or a solver failure is kept as the source.
impl From<crate::error::BatchError> for Error {
    fn from(err: crate::error::BatchError) -> Self {
        match err {
            crate::error::BatchError::Operation(err) => err,
            err => Self::External(err.into()),
        }
    }
}

/// A physical-basis conversion: its tensor-operation failure is the
/// facade's own, converted as every operation converts it; a provider
/// failure is kept as the source.
impl<E: std::error::Error + Send + Sync + 'static> From<PhysicalConversionError<E>> for Error {
    fn from(err: PhysicalConversionError<E>) -> Self {
        match err {
            PhysicalConversionError::Operation(err) => err.into(),
            err @ PhysicalConversionError::Provider(_) => Self::External(err.into()),
        }
    }
}

/// Whether an error is an axis misuse, a braiding-style refusal or a broken
/// internal invariant, which a checked Generic operation reports exactly as
/// the multiplicity-free mode does: the first is an argument error, the
/// second a capability boundary of the request and the third a symtn bug
/// ([`Error::Internal`]), none a plan failure. Below the facade each has one
/// variant per kind.
fn reported_at_facade(error: &OperationError) -> bool {
    matches!(
        error,
        OperationError::InvalidPermutation { .. }
            | OperationError::InvalidAxisSet { .. }
            | OperationError::UnsupportedBraidingStyle { .. }
            | OperationError::UnsupportedContractionBraiding { .. }
            | OperationError::Internal { .. }
            | OperationError::StructureMismatch { .. }
    )
}

/// A provider failure stays [`Error::CheckedGenericStructure`]; a core axis
/// rejection is the facade's own axis error, as in the multiplicity-free mode.
impl<E: std::error::Error + Send + Sync + 'static> From<CheckedGenericStructureError<E>> for Error {
    fn from(error: CheckedGenericStructureError<E>) -> Self {
        match error {
            CheckedGenericStructureError::Core(core) => match OperationError::from(core) {
                OperationError::Core(core) => Self::CheckedGenericStructure(
                    CheckedGenericStructureError::<E>::Core(core).into(),
                ),
                axis => Self::from(axis),
            },
            provider => Self::CheckedGenericStructure(provider.into()),
        }
    }
}

impl<E: std::error::Error + Send + Sync + 'static> From<CheckedGenericPlanError<E>> for Error {
    fn from(error: CheckedGenericPlanError<E>) -> Self {
        match error {
            CheckedGenericPlanError::Operation(operation) if reported_at_facade(&operation) => {
                Self::from(operation)
            }
            other => Self::CheckedGenericPlan(other.into()),
        }
    }
}

impl<E: std::error::Error + Send + Sync + 'static> From<CheckedGenericFactorPlanError<E>>
    for Error
{
    fn from(error: CheckedGenericFactorPlanError<E>) -> Self {
        match error {
            CheckedGenericFactorPlanError::Provider(error) => {
                Self::CheckedGenericPlan(CheckedGenericPlanError::Provider(error).into())
            }
            CheckedGenericFactorPlanError::Operation(error) => {
                Self::from(CheckedGenericPlanError::<E>::Operation(error))
            }
        }
    }
}

impl<E: std::error::Error + Send + Sync + 'static> From<CheckedGenericTensorProductError<E>>
    for Error
{
    fn from(error: CheckedGenericTensorProductError<E>) -> Self {
        Self::CheckedGenericTensorProduct(error.into())
    }
}

#[cfg(test)]
mod tests;
