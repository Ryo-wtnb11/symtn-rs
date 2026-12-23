//! Traits a function generic over the rule or the scalar writes as bounds.
//!
//! [`TensorRule<D>`](TensorRule) is the one bound a rule needs for the whole
//! Host API at scalar `D`; the scalar takes [`TensorScalar`], or
//! [`FactorizationScalar`] where the function factorizes. Code over concrete
//! types names nothing from this module. [`TensorRule`] shows a complete
//! generic function.
//!
//! The narrower rule traits, for a function that must also accept a rule
//! without every operation, are in [`crate::sector`].

#[cfg(feature = "autodiff")]
pub use crate::typed::{AdOperand, AdTangent, AdTracked};
pub use crate::typed::{
    AdvancedLinalgScalar, FactorizationScalar, IntoRuleArc, PayloadConversion, TensorRule,
    TensorScalar, TypedPersistenceCodec,
};
#[cfg(feature = "cuda")]
pub use crate::typed::{CudaFactorizationPayload, CudaPayload};
/// The device-scalar supertrait of [`CudaPayload`] and its real counterpart.
#[cfg(feature = "cuda")]
pub use symtn_dense::{CudaRealScalar, CudaScalar};
/// The dense-scalar supertrait of the payload traits; its `Eig` is the
/// payload of [`crate::TensorMap::eig_full`].
pub use symtn_matrixalgebra::FactorScalar;
/// The spectrum-magnitude bound of [`crate::GradedSpace::find_truncated`].
pub use symtn_matrixalgebra::SpectrumMagnitude;
/// The coefficient action a payload scalar supports: the bound of
/// physical-basis expansion and projection.
pub use symtn_tensors::RecouplingCoefficientAction;
