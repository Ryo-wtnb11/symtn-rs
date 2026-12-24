//! The routes of a stacked factorization whose factors each keep the trees of
//! one side of the source, and the operations that are nothing but them.

use super::factor::{StackOutput, StackRoutes};
use super::*;
use symtn_dense::{destination_outputs, DenseFactorization, DestinationOutput};
use symtn_matrixalgebra::seam::MemberBlock;

/// Whether the kernel factors each source block or its transpose. The
/// kernel's first factor is the left one of the block it factors, so a
/// transposed operation lists its right factor first and lands both factors
/// transposed.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Read {
    Block,
    Transposed,
}

/// The routes of an operation whose factors, in `kernel`'s output order, have
/// the spaces `factors`, and whose spectrum, if the kernel has one, lies on
/// the diagonals of `spectrum`. A source block is solved when the first factor
/// has its sector; a block of a factor that no solve writes is an identity.
pub(super) fn factor_routes<R>(
    source: &BoundDynamicFusionMapSpace<R>,
    kernel: DenseFactorization,
    read: Read,
    factors: impl IntoIterator<Item = BoundDynamicFusionMapSpace<R>>,
    spectrum: Option<BoundDynamicFusionMapSpace<R>>,
) -> Result<StackRoutes<R>, Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorRootDispatch<R>,
{
    let regions_of = |space: &BoundDynamicFusionMapSpace<R>| {
        let space = space.space();
        space
            .structure()
            .coupled_sector_regions(space.nout())?
            .filter(|regions| regions.is_sorted_by_key(CoupledSectorRegion::coupled))
            .ok_or_else(|| {
                internal_layout_error(
                    "a stacked factorization needs packed coupled-sector regions in sector order",
                )
            })
    };
    let placed = |[rows, cols]: [usize; 2]| match read {
        Read::Block => [rows, cols],
        Read::Transposed => [cols, rows],
    };
    let source_regions = regions_of(source)?;
    // Each source region's place among the solved blocks, given by the first
    // factor.
    let mut solved = vec![None; source_regions.len()];
    let mut shapes = Vec::with_capacity(source_regions.len());
    let mut sources = Vec::with_capacity(source_regions.len());
    let mut payload = Vec::with_capacity(2);
    for (index, space) in factors.into_iter().enumerate() {
        let regions = regions_of(&space)?;
        let is_left = (index == 0) == (read == Read::Block);
        let mut blocks = Vec::with_capacity(regions.len());
        let mut identities = Vec::new();
        for region in regions.iter() {
            let offset = region.range().start;
            let from = source_regions
                .binary_search_by_key(&region.coupled(), CoupledSectorRegion::coupled)
                .ok()
                .filter(|&at| !source_regions[at].range().is_empty());
            if let (0, Some(at)) = (index, from) {
                let from = &source_regions[at];
                solved[at] = Some(shapes.len());
                shapes.push(placed([from.rows(), from.cols()]));
                sources.push(MemberBlock {
                    offset: from.range().start,
                    strides: placed([1, from.rows()]),
                });
            }
            let Some((from, block)) = from.and_then(|at| Some((&source_regions[at], solved[at]?)))
            else {
                if region.rows() != region.cols() {
                    return Err(internal_layout_error(
                        "a factor block without a solve is not square",
                    ));
                }
                identities.push((offset, region.rows()));
                continue;
            };
            let extents = [region.rows(), region.cols()];
            let written = destination_outputs(kernel, shapes[block])
                .map_err(OperationError::Dense)?
                .into_iter()
                .flatten()
                .filter(|output| matches!(output, DestinationOutput::Factor(_)))
                .nth(index);
            let same_trees = if is_left {
                region.row_trees() == from.row_trees()
            } else {
                region.col_trees() == from.col_trees()
            };
            if written != Some(DestinationOutput::Factor(placed(extents))) || !same_trees {
                return Err(internal_layout_error(
                    "a factor block does not reproduce its source layout",
                ));
            }
            blocks.push(MemberBlock {
                offset,
                strides: placed([1, region.rows()]),
            });
        }
        // Both region lists are in sector order, so an equal count puts
        // `blocks` in the order of `shapes`.
        if blocks.len() != shapes.len() {
            return Err(internal_layout_error("a solved block has no factor block"));
        }
        payload.push(StackOutput {
            space,
            blocks,
            identities,
        });
    }
    let real = match spectrum {
        Some(space) => {
            let diagonals =
                crate::typed::inspection::dense_diagonals(&space, "a stacked spectrum")?;
            let mut blocks = Vec::with_capacity(shapes.len());
            for (region, block) in source_regions.iter().zip(&solved) {
                let Some(block) = *block else { continue };
                let [rows, cols]: [usize; 2] = shapes[block];
                let diagonal = diagonals
                    .binary_search_by_key(&region.coupled(), |diagonal| diagonal.sector)
                    .ok()
                    .map(|at| &diagonals[at])
                    .filter(|diagonal| diagonal.count == rows.min(cols))
                    .ok_or_else(|| {
                        internal_layout_error("a solved block has no matching diagonal block")
                    })?;
                blocks.push(MemberBlock {
                    offset: diagonal.offset,
                    strides: [diagonal.step, 0],
                });
            }
            Some(StackOutput {
                space,
                blocks,
                identities: Vec::new(),
            })
        }
        None => None,
    };
    Ok(StackRoutes {
        source_regions,
        shapes,
        sources,
        payload,
        real,
    })
}

/// One operation without a check of its own: its kernel and gauge, how it
/// reads a block, the spaces of the kernel's factors and of its spectrum, and
/// the result from them.
macro_rules! stack_op {
    (
        $op:ident, $name:literal, $family:ident, $kernel:ident, $gauge:ident, $read:ident,
        |$source:ident| $spaces:expr,
        $output:ty, |$factors:ident| $finish:expr $(,)?
    ) => {
        impl<R, D> StackOp<R, D> for $op
        where
            R: TypedSectorAdmission<
                    Sector = <R as SectorCodec>::Sector,
                    Error = symtn_core::FusionAlgebraError,
                    Mode = MultiplicityFreeAdmissionMode,
                > + MultiplicityFreeRigidSymbols
                + CheckedFusionAlgebra
                + SectorCodec,
            D: FactorScalar,
        {
            const NAME: &'static str = $name;
            const KERNEL: (DenseFactorization, FactorGauge) =
                (DenseFactorization::$kernel, FactorGauge::$gauge);
            const FAMILY: FactorFamily = FactorFamily::$family;
            type Output<S: FactorExec<R, D>> = $output;

            fn routes(
                &self,
                $source: &BoundDynamicFusionMapSpace<R>,
            ) -> Result<StackRoutes<R>, Error> {
                let (factors, spectrum) = $spaces;
                let kernel = DenseFactorization::$kernel;
                factor_routes($source, kernel, Read::$read, factors, spectrum)
            }

            fn finish<S: FactorExec<R, D>>(
                &self,
                mut $factors: StackFactors<'_, R, D, S>,
            ) -> Result<Self::Output<S>, Error> {
                Ok($finish)
            }
        }
    };
}
pub(super) use stack_op;
