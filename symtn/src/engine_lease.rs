//! The execution state an operation takes from the caller's engine: the
//! coefficient lanes, the leases that check scratch out of it, and the device
//! call.

use num_complex::{Complex32, Complex64};

use symtn_tensors::{DenseTreeTransformOperations, TensorContractFusionExecutionContext};

use crate::error::Error;
use crate::typed::ScalarOps;

#[cfg(feature = "cuda")]
mod cuda;
mod lanes;
mod leases;
#[cfg(test)]
mod tests;

#[cfg(feature = "cuda")]
pub(crate) use self::cuda::*;
pub(crate) use self::lanes::*;
pub use self::lanes::{Ctx, Ctxs};
pub(crate) use self::leases::*;
