//! The types that describe a failure.
//!
//! Every tensor operation returns [`Error`](crate::Error). Printing it shows
//! the reason. A program names a type of this module only where it handles one
//! cause: match the variant, which holds it.
//!
//! ```
//! use symtn::error::OperationError;
//! use symtn::sector::{GroupError, GroupId};
//! use symtn::Error;
//!
//! fn needs_planar_contract(error: &Error) -> bool {
//!     // One level: the variant holds the typed cause.
//!     matches!(error, Error::Operation(cause)
//!         if matches!(**cause, OperationError::UnsupportedContractionBraiding { .. }))
//! }
//!
//! // `External` holds an error of any type: name the type to get it back.
//! let error = Error::from(GroupId::su(0).unwrap_err());
//! let Error::External(cause) = &error else { panic!() };
//! assert!(cause.downcast_ref::<GroupError>().is_some());
//! # assert!(!needs_planar_contract(&error));
//! ```
//!
//! The error of a checked Generic rule's own provider is two levels down: the
//! cause is a `CheckedGeneric*Error<E>`, and its `Provider` variant holds the
//! `E`.
//!
//! ```
//! use symtn::error::CheckedGenericPlanError;
//! use symtn::Error;
//!
//! fn provider_error<E: std::error::Error + 'static>(error: &Error) -> Option<&E> {
//!     let Error::CheckedGenericPlan(cause) = error else {
//!         return None;
//!     };
//!     match cause.downcast_ref()? {
//!         CheckedGenericPlanError::Provider(provider) => Some(provider),
//!         _ => None,
//!     }
//! }
//! # let error = Error::CheckedGenericPlan(
//! #     CheckedGenericPlanError::Provider(std::fmt::Error).into(),
//! # );
//! # assert_eq!(provider_error(&error), Some(&std::fmt::Error));
//! ```
//!
//! The errors of a label, a group or a rule are in [`sector`](crate::sector), beside
//! the type each rejects; the dense-kernel and storage errors are in
//! [`expert`](crate::expert).

pub use crate::facade_error::{Alternative, ExternalError};
pub use crate::tensor_product::CheckedGenericTensorProductError;
pub use crate::typed::{
    BatchError, DecodeError, EncodeError, MemberFault, PayloadRepresentation, SignatureField,
};
pub use symtn_core::{
    CheckedFusionSpaceError, CheckedGenericStructureError, CoreError, FusionAlgebraError,
};
#[cfg(feature = "cuda")]
pub use symtn_dense::CudaEngineError;
pub use symtn_dense::PoolError;
pub use symtn_matrixalgebra::TruncationError;
pub use symtn_tensors::{BraidingOp, CheckedGenericPlanError, OperationError};
