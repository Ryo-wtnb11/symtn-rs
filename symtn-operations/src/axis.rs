use smallvec::SmallVec;

use crate::OperationError;

/// Rank-sized axis list kept on the stack up to rank 8 (PEPS/MPS ranks), so
/// per-call axis arithmetic does not allocate.
pub type AxisVec = SmallVec<[usize; 8]>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OutputAxisOrder<'a> {
    Identity,
    Axes(&'a [usize]),
}

impl<'a> OutputAxisOrder<'a> {
    #[inline]
    pub fn identity() -> Self {
        Self::Identity
    }

    #[inline]
    pub fn from_axes(axes: &'a [usize]) -> Self {
        Self::Axes(axes)
    }
}

/// Full index lowering for a pairwise tensor contraction.
///
/// TensorKit / TensorOperations.jl correspondence:
/// `pA = (open axes of lhs, contracted axes of lhs)`,
/// `pB = (contracted axes of rhs, open axes of rhs)`,
/// `pAB = output axis order` (here [`OutputAxisOrder`]). Operand conjugation
/// (`conjA` / `conjB`) is not part of the spec: it is a property of the
/// operand, as TensorKit's `tensorcontract!` turns it into a lazy adjoint at
/// the entry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TensorContractSpec<'a> {
    lhs_contracting_axes: &'a [usize],
    rhs_contracting_axes: &'a [usize],
    output_permutation: OutputAxisOrder<'a>,
}

impl<'a> TensorContractSpec<'a> {
    pub fn new(
        lhs_contracting_axes: &'a [usize],
        rhs_contracting_axes: &'a [usize],
        output_permutation: OutputAxisOrder<'a>,
    ) -> Self {
        Self {
            lhs_contracting_axes,
            rhs_contracting_axes,
            output_permutation,
        }
    }

    /// Contract the given axes with the default output order (`pAB` omitted):
    /// lhs open axes in original order, then rhs open axes in original order.
    pub fn with_default_output_order(
        lhs_contracting_axes: &'a [usize],
        rhs_contracting_axes: &'a [usize],
    ) -> Self {
        Self::new(
            lhs_contracting_axes,
            rhs_contracting_axes,
            OutputAxisOrder::identity(),
        )
    }

    #[inline]
    pub fn lhs_contracting_axes(&self) -> &'a [usize] {
        self.lhs_contracting_axes
    }

    #[inline]
    pub fn rhs_contracting_axes(&self) -> &'a [usize] {
        self.rhs_contracting_axes
    }

    #[inline]
    pub fn output_permutation(&self) -> OutputAxisOrder<'a> {
        self.output_permutation
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct TensorContractSpecOwned {
    lhs_contracting_axes: AxisVec,
    rhs_contracting_axes: AxisVec,
    output_axes: AxisVec,
}

impl TensorContractSpecOwned {
    pub fn new(
        lhs_contracting_axes: Vec<usize>,
        rhs_contracting_axes: Vec<usize>,
        output_axes: Vec<usize>,
    ) -> Self {
        Self::from_axis_vecs(
            AxisVec::from_vec(lhs_contracting_axes),
            AxisVec::from_vec(rhs_contracting_axes),
            AxisVec::from_vec(output_axes),
        )
    }

    /// Allocation-free constructor for rank-sized axis lists.
    pub fn from_axis_vecs(
        lhs_contracting_axes: AxisVec,
        rhs_contracting_axes: AxisVec,
        output_axes: AxisVec,
    ) -> Self {
        Self {
            lhs_contracting_axes,
            rhs_contracting_axes,
            output_axes,
        }
    }

    #[inline]
    pub fn as_spec(&self) -> TensorContractSpec<'_> {
        TensorContractSpec::new(
            self.lhs_contracting_axes.as_slice(),
            self.rhs_contracting_axes.as_slice(),
            OutputAxisOrder::from_axes(self.output_axes.as_slice()),
        )
    }

    #[inline]
    pub fn lhs_contracting_axes(&self) -> &[usize] {
        self.lhs_contracting_axes.as_slice()
    }

    #[inline]
    pub fn rhs_contracting_axes(&self) -> &[usize] {
        self.rhs_contracting_axes.as_slice()
    }

    #[inline]
    pub fn output_axes(&self) -> &[usize] {
        self.output_axes.as_slice()
    }
}

pub(crate) fn validate_permutation(axes: &[usize], rank: usize) -> Result<(), OperationError> {
    symtn_core::axes::validate_permutation(axes, rank).map_err(|_| {
        OperationError::InvalidPermutation {
            axes: axes.to_vec(),
            rank,
        }
    })
}

/// The axes of `permutation` over `rank` axes, without a heap allocation up
/// to rank 8.
pub fn permutation_axes_inline(
    permutation: OutputAxisOrder<'_>,
    rank: usize,
) -> Result<AxisVec, OperationError> {
    match permutation {
        OutputAxisOrder::Identity => Ok((0..rank).collect()),
        OutputAxisOrder::Axes(axes) => {
            validate_permutation(axes, rank)?;
            Ok(AxisVec::from_slice(axes))
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TensorTraceAxisSpec<'a> {
    output_axes: &'a [usize],
    trace_lhs_axes: &'a [usize],
    trace_rhs_axes: &'a [usize],
    source_conjugate: bool,
}

impl<'a> TensorTraceAxisSpec<'a> {
    pub fn new(
        output_axes: &'a [usize],
        trace_lhs_axes: &'a [usize],
        trace_rhs_axes: &'a [usize],
    ) -> Self {
        Self::new_with_conjugation(output_axes, trace_lhs_axes, trace_rhs_axes, false)
    }

    pub fn new_with_conjugation(
        output_axes: &'a [usize],
        trace_lhs_axes: &'a [usize],
        trace_rhs_axes: &'a [usize],
        source_conjugate: bool,
    ) -> Self {
        Self {
            output_axes,
            trace_lhs_axes,
            trace_rhs_axes,
            source_conjugate,
        }
    }

    #[inline]
    pub fn output_axes(&self) -> &'a [usize] {
        self.output_axes
    }

    #[inline]
    pub fn trace_lhs_axes(&self) -> &'a [usize] {
        self.trace_lhs_axes
    }

    #[inline]
    pub fn trace_rhs_axes(&self) -> &'a [usize] {
        self.trace_rhs_axes
    }

    #[inline]
    pub fn source_conjugate(&self) -> bool {
        self.source_conjugate
    }
}

#[cfg(test)]
mod tests;
