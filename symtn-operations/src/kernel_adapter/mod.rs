use core::ops::{Add, Mul};

use num_traits::{One, Zero};
use smallvec::SmallVec;

use crate::host_scalar_kernels::{
    combine_fused_layout, raw_strided_action, validate_raw_strided_bounds,
};
use crate::{
    axpby_raw_strided_kernel_trusted, scale_raw_strided_kernel_trusted,
    tensoradd_raw_strided_kernel_trusted, ConjugateValue, OperationError,
    RecouplingCoefficientAction, TransformScale,
};

mod adapter;
mod fused_layout;
pub(crate) mod movement;
#[cfg(test)]
pub(crate) mod observed;
mod strided_copy;

pub use self::adapter::*;
pub use self::fused_layout::*;
pub(crate) use self::strided_copy::StridedCopy;

#[cfg(test)]
mod tests;
