//! Tree-transform operation keys: pure permutation/braid descriptions with
//! no symmetry knowledge (the rule-aware cache keys stay in the symmetric
//! execution crate).

use std::fmt;
use std::sync::Arc;

use smallvec::SmallVec;

const INVALID_RAW_AXIS_POSITION: usize = usize::MAX - 1;

/// Which tree transform a [`TreeTransformOperation`] is.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum TreeTransformOperationKind {
    /// Planar transpose, including codomain/domain repartitioning.
    Transpose,
    /// Permutation using the rule's symmetric braiding.
    Permute,
    /// Explicit braid with one level per source axis.
    Braid,
}

/// Immutable runtime-rank description of a tree-transform operation.
///
/// Accessors expose the TensorKit-compatible logical operation while keeping
/// its Rust storage independent of tensor rank and free to evolve.
#[derive(Clone, Eq, PartialEq, Hash)]
pub struct TreeTransformOperation {
    kind: TreeTransformOperationKind,
    data: Arc<[usize]>,
    ends: [usize; 4],
}

impl TreeTransformOperation {
    /// Heap storage retained by this operation beyond its inline value.
    #[doc(hidden)]
    pub fn charged_retained_bytes(&self) -> usize {
        const ARC_CONTROL_BYTES: usize = 2 * core::mem::size_of::<usize>();
        ARC_CONTROL_BYTES.saturating_add(
            self.data
                .len()
                .saturating_mul(core::mem::size_of::<usize>()),
        )
    }

    /// Build a planar transpose operation.
    ///
    /// The two permutations follow TensorKit's `Index2Tuple` convention:
    /// both `codomain_permutation` and `domain_permutation` contain source
    /// tensor axis numbers in the full `0..numind` range. They are not local
    /// permutations within the old codomain/domain parts. For example, for a
    /// `(NOUT, NIN) = (2, 1)` tensor, keeping the domain leg in the domain uses
    /// `domain_permutation = [2]`, not `[0]`.
    pub fn transpose<Codomain, Domain>(
        codomain_permutation: Codomain,
        domain_permutation: Domain,
    ) -> Self
    where
        Codomain: IntoIterator<Item = usize>,
        Domain: IntoIterator<Item = usize>,
    {
        Self::from_parts(
            TreeTransformOperationKind::Transpose,
            codomain_permutation,
            domain_permutation,
            std::iter::empty(),
            std::iter::empty(),
        )
    }

    /// Build a symmetric-braiding permutation operation.
    ///
    /// Axis numbering follows TensorKit's `Index2Tuple` convention; see
    /// [`Self::transpose`].
    pub fn permute<Codomain, Domain>(
        codomain_permutation: Codomain,
        domain_permutation: Domain,
    ) -> Self
    where
        Codomain: IntoIterator<Item = usize>,
        Domain: IntoIterator<Item = usize>,
    {
        Self::from_parts(
            TreeTransformOperationKind::Permute,
            codomain_permutation,
            domain_permutation,
            std::iter::empty(),
            std::iter::empty(),
        )
    }

    /// Build an explicit braid operation with source-axis permutations and levels.
    ///
    /// Axis numbering follows TensorKit's `Index2Tuple` convention; see
    /// [`Self::transpose`]. `codomain_levels` and `domain_levels` are split by
    /// the source tensor's codomain/domain tree axes, independent of the output
    /// tuple positions selected by `codomain_permutation` and
    /// `domain_permutation`. This mirrors TensorKit's `add_braid!`, which
    /// splits the full source `levels` tuple with `codomainind(tsrc)` and
    /// `domainind(tsrc)`.
    pub fn braid<Codomain, Domain, CodomainLevels, DomainLevels>(
        codomain_permutation: Codomain,
        domain_permutation: Domain,
        codomain_levels: CodomainLevels,
        domain_levels: DomainLevels,
    ) -> Self
    where
        Codomain: IntoIterator<Item = usize>,
        Domain: IntoIterator<Item = usize>,
        CodomainLevels: IntoIterator<Item = usize>,
        DomainLevels: IntoIterator<Item = usize>,
    {
        Self::from_parts(
            TreeTransformOperationKind::Braid,
            codomain_permutation,
            domain_permutation,
            codomain_levels,
            domain_levels,
        )
    }

    fn from_parts<Codomain, Domain, CodomainLevels, DomainLevels>(
        kind: TreeTransformOperationKind,
        codomain_permutation: Codomain,
        domain_permutation: Domain,
        codomain_levels: CodomainLevels,
        domain_levels: DomainLevels,
    ) -> Self
    where
        Codomain: IntoIterator<Item = usize>,
        Domain: IntoIterator<Item = usize>,
        CodomainLevels: IntoIterator<Item = usize>,
        DomainLevels: IntoIterator<Item = usize>,
    {
        // Why a stack buffer: the operation is rebuilt on every eager
        // contraction plan, and its only heap value should be the shared
        // `Arc<[usize]>` itself.
        let mut data = SmallVec::<[usize; 32]>::new();
        data.extend(codomain_permutation);
        let codomain_permutation_end = data.len();
        data.extend(domain_permutation);
        let domain_permutation_end = data.len();
        data.extend(codomain_levels);
        let codomain_levels_end = data.len();
        data.extend(domain_levels);
        let domain_levels_end = data.len();
        if matches!(
            kind,
            TreeTransformOperationKind::Permute | TreeTransformOperationKind::Braid
        ) {
            let rank = domain_permutation_end;
            data.extend(std::iter::repeat_n(usize::MAX, rank));
            for position in 0..domain_permutation_end {
                let axis = data[position];
                if axis >= rank {
                    continue;
                }
                let raw = &mut data[domain_levels_end + axis];
                if *raw != usize::MAX {
                    *raw = INVALID_RAW_AXIS_POSITION;
                    continue;
                }
                *raw = position;
            }
        }
        Self {
            kind,
            data: Arc::from(data.as_slice()),
            ends: [
                codomain_permutation_end,
                domain_permutation_end,
                codomain_levels_end,
                domain_levels_end,
            ],
        }
    }

    /// Return the operation kind.
    #[inline]
    pub fn kind(&self) -> TreeTransformOperationKind {
        self.kind
    }

    /// Return source axes selected for the destination codomain.
    #[inline]
    pub fn codomain_permutation(&self) -> &[usize] {
        &self.data[..self.ends[0]]
    }

    /// Return source axes selected for the destination domain.
    #[inline]
    pub fn domain_permutation(&self) -> &[usize] {
        &self.data[self.ends[0]..self.ends[1]]
    }

    /// Return explicit braid levels for source codomain axes.
    #[inline]
    pub fn codomain_levels(&self) -> &[usize] {
        &self.data[self.ends[1]..self.ends[2]]
    }

    /// Return explicit braid levels for source domain axes.
    #[inline]
    pub fn domain_levels(&self) -> &[usize] {
        &self.data[self.ends[2]..self.ends[3]]
    }

    /// Return source-logical-axis positions for a permutation or braid.
    ///
    /// The table is derived with the operation, before any source split is
    /// known. Invalid logical maps retain sentinels so construction keeps the
    /// public API's deferred validation and error precedence.
    #[doc(hidden)]
    #[inline]
    pub fn raw_axis_positions(&self) -> Option<&[usize]> {
        match self.kind {
            TreeTransformOperationKind::Permute | TreeTransformOperationKind::Braid => {
                Some(&self.data[self.ends[3]..])
            }
            TreeTransformOperationKind::Transpose => None,
        }
    }

    pub fn requires_symmetric_braiding(&self) -> bool {
        self.kind == TreeTransformOperationKind::Permute
    }

    /// Whether this operation describes the exact current axis order and
    /// codomain/domain split for a source with the given ranks.
    ///
    /// Braid levels must also describe every source leg. Their values do not
    /// matter once the permutation has zero adjacent swaps. A transpose is
    /// identity only at the exact current split. Why not infer from cyclic
    /// position alone: a split-changing transpose carries bend and dual
    /// semantics even when no ordinary axis swap is visible.
    pub fn is_identity_for(&self, codomain_rank: usize, domain_rank: usize) -> bool {
        let axes_are_identity = |codomain: &[usize], domain: &[usize]| {
            codomain.iter().copied().eq(0..codomain_rank)
                && domain
                    .iter()
                    .copied()
                    .eq(codomain_rank..codomain_rank + domain_rank)
        };
        match self.kind {
            TreeTransformOperationKind::Braid => {
                self.codomain_levels().len() == codomain_rank
                    && self.domain_levels().len() == domain_rank
                    && axes_are_identity(self.codomain_permutation(), self.domain_permutation())
            }
            TreeTransformOperationKind::Permute | TreeTransformOperationKind::Transpose => {
                axes_are_identity(self.codomain_permutation(), self.domain_permutation())
            }
        }
    }
}

impl fmt::Debug for TreeTransformOperation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut debug = formatter.debug_struct(match self.kind {
            TreeTransformOperationKind::Transpose => "Transpose",
            TreeTransformOperationKind::Permute => "Permute",
            TreeTransformOperationKind::Braid => "Braid",
        });
        debug
            .field("codomain_permutation", &self.codomain_permutation())
            .field("domain_permutation", &self.domain_permutation());
        if self.kind == TreeTransformOperationKind::Braid {
            debug
                .field("codomain_levels", &self.codomain_levels())
                .field("domain_levels", &self.domain_levels());
        }
        debug.finish()
    }
}

#[cfg(test)]
mod tests;
