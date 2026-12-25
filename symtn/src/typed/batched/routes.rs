//! The routes of a factorization whose factors each keep the trees of one side
//! of the source, and the operations that are nothing but them.

use super::factor::{StackOp, StackOutput, StackRoutes};
use super::*;
use crate::typed::EXEC;
use symtn_dense::{destination_outputs, DenseFactorization, DestinationOutput, FactorGauge};
use symtn_matrixalgebra::seam::{FactorFamily, FactorMode, MemberBlock};

/// Whether the kernel factors each source block or its transpose. The
/// kernel's first factor is the left one of the block it factors, so a
/// transposed operation lists its right factor first and lands both factors
/// transposed.
#[doc(hidden)]
#[derive(Clone, Copy, PartialEq)]
pub enum Read {
    Block,
    Transposed,
}

/// The coupled-sector regions of `space`, in sector order.
pub(super) fn regions_of<R>(
    space: &BoundDynamicFusionMapSpace<R>,
) -> Result<Arc<[CoupledSectorRegion]>, Error> {
    let space = space.space();
    space
        .structure()
        .coupled_sector_regions(space.nout())?
        .filter(|regions| regions.is_sorted_by_key(CoupledSectorRegion::coupled))
        .ok_or_else(|| {
            internal_layout_error(
                "a factorization needs packed coupled-sector regions in sector order",
            )
        })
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
) -> Result<StackRoutes<R>, Error> {
    let placed = |[rows, cols]: [usize; 2]| match read {
        Read::Block => [rows, cols],
        Read::Transposed => [cols, rows],
    };
    let source_regions = regions_of(source)?;
    let mut shapes = Vec::with_capacity(source_regions.len());
    let mut sources: Vec<MemberBlock> = Vec::with_capacity(source_regions.len());
    // Every region list is in sector order, so solved block `block`, if a
    // region has a solve, is the next one of `sources`.
    let solves = |sources: &[MemberBlock], block: usize, region: &CoupledSectorRegion| {
        let next = sources.get(block).map(|source| source.offset);
        !region.range().is_empty() && next == Some(region.range().start)
    };
    let factors = factors.into_iter();
    let mut payload = Vec::with_capacity(factors.size_hint().0);
    for (index, space) in factors.enumerate() {
        let regions = regions_of(&space)?;
        let is_left = (index == 0) == (read == Read::Block);
        let mut blocks = Vec::with_capacity(regions.len());
        let mut identities = Vec::new();
        for region in regions.iter() {
            let offset = region.range().start;
            let from = source_regions
                .binary_search_by_key(&region.coupled(), CoupledSectorRegion::coupled)
                .ok()
                .map(|at| &source_regions[at])
                .filter(|from| !from.range().is_empty());
            if let (0, Some(from)) = (index, from) {
                shapes.push(placed([from.rows(), from.cols()]));
                sources.push(MemberBlock {
                    offset: from.range().start,
                    strides: placed([1, from.rows()]),
                });
            }
            let block = blocks.len();
            let Some(from) = from.filter(|from| solves(&sources, block, from)) else {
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
        if blocks.len() != shapes.len() {
            return Err(internal_layout_error("a solved block has no factor block"));
        }
        payload.push(StackOutput {
            space,
            blocks,
            identities,
        });
    }
    let spectrum = match spectrum {
        Some(space) => {
            let diagonals =
                crate::typed::inspection::dense_diagonals(&space, "a factorization spectrum")?;
            let mut blocks = Vec::with_capacity(shapes.len());
            for region in source_regions.iter() {
                if !solves(&sources, blocks.len(), region) {
                    continue;
                }
                let [rows, cols]: [usize; 2] = shapes[blocks.len()];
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
        read,
        sources,
        payload,
        spectrum,
    })
}

/// The routes of an operation with one output per block, the whole block of
/// `space` with the same coupled sector; `lands(from, to)` is whether its rows
/// and columns are what the solve of block `from` leaves in block `to`.
pub(super) fn block_routes<R>(
    source: &BoundDynamicFusionMapSpace<R>,
    space: BoundDynamicFusionMapSpace<R>,
    mut lands: impl FnMut(&CoupledSectorRegion, &CoupledSectorRegion) -> bool,
) -> Result<StackRoutes<R>, Error> {
    let mut routes = values_routes(source)?;
    let targets = regions_of(&space)?;
    let nonempty = |region: &&CoupledSectorRegion| !region.range().is_empty();
    let mut blocks = Vec::with_capacity(routes.shapes.len());
    let mut sources = routes.source_regions.iter().filter(nonempty);
    for to in targets.iter().filter(nonempty) {
        if !sources
            .next()
            .is_some_and(|from| from.coupled() == to.coupled() && lands(from, to))
        {
            return Err(internal_layout_error(
                "a solved block does not reproduce its source layout",
            ));
        }
        blocks.push(MemberBlock {
            offset: to.range().start,
            strides: [1, to.rows()],
        });
    }
    if sources.next().is_some() {
        return Err(internal_layout_error("a solved block has no output block"));
    }
    routes.payload.push(StackOutput {
        space,
        blocks,
        identities: Vec::new(),
    });
    Ok(routes)
}

/// The routes of an operation that keeps only spectra: every source block with
/// entries is solved, and no factor is written.
pub(super) fn values_routes<R>(
    source: &BoundDynamicFusionMapSpace<R>,
) -> Result<StackRoutes<R>, Error> {
    let source_regions = regions_of(source)?;
    let (shapes, sources) = source_regions
        .iter()
        .filter(|region| !region.range().is_empty())
        .map(|region| {
            let block = MemberBlock {
                offset: region.range().start,
                strides: [1, region.rows()],
            };
            ([region.rows(), region.cols()], block)
        })
        .unzip();
    Ok(StackRoutes {
        source_regions,
        shapes,
        read: Read::Block,
        sources,
        payload: Vec::new(),
        spectrum: None,
    })
}

/// The error of `R`'s fusion mode in the matrix algebra.
pub(super) type ModeError<R> = <<R as TypedSectorAdmission>::Mode as FactorMode<R>>::Error;

/// The spaces of the factors, in the kernel's output order, and of the
/// spectrum, if the kernel has one.
pub(super) type FactorSpaces<R> = (
    Vec<BoundDynamicFusionMapSpace<R>>,
    Option<BoundDynamicFusionMapSpace<R>>,
);

/// A factorization that is nothing but its routes: no check of its own before
/// or after the solve. One description serves tensors and stacks on every
/// storage that derives its routes here.
#[doc(hidden)]
pub trait RoutedOp: Sync {
    /// The method's name.
    const NAME: &'static str;
    const KERNEL: (DenseFactorization, FactorGauge);
    const FAMILY: FactorFamily;
    const READ: Read;
    /// The method's result, from factors of type `T` and a spectrum of type
    /// `V`.
    type Output<T, V>;

    fn spaces<R>(source: &BoundDynamicFusionMapSpace<R>) -> Result<FactorSpaces<R>, ModeError<R>>
    where
        R: TypedSectorAdmission,
        R::Mode: FusionMode<R>;

    /// The result from the factors, which `next` yields in the kernel's output
    /// order, and the spectrum.
    fn output<T, V>(
        next: impl FnMut() -> Result<T, Error>,
        spectrum: impl FnOnce() -> Result<V, Error>,
    ) -> Result<Self::Output<T, V>, Error>;
}

/// The routes of `O` on a member over `source`.
pub(in crate::typed) fn routes<R, O>(
    source: &BoundDynamicFusionMapSpace<R>,
) -> Result<StackRoutes<R>, Error>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    O: RoutedOp,
{
    let (factors, spectrum) =
        O::spaces(source).map_err(|error| R::Mode::map_factor_error(EXEC, error))?;
    factor_routes(source, O::KERNEL.0, O::READ, factors, spectrum)
}

impl<R, D, O> StackOp<R, D> for O
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
    O: RoutedOp,
{
    const NAME: &'static str = O::NAME;
    const KERNEL: (DenseFactorization, FactorGauge) = O::KERNEL;
    const FAMILY: Option<FactorFamily> = Some(O::FAMILY);
    type Factor = D;
    type Spectrum = RealOf<D>;

    fn routes(&self, source: &BoundDynamicFusionMapSpace<R>) -> Result<StackRoutes<R>, Error> {
        routes::<R, O>(source)
    }
}

/// One [`RoutedOp`]: its kernel and gauge, how it reads a block, its spaces,
/// and its result, a type and an expression, from its factors.
macro_rules! routed_op {
    (
        $op:ident, $name:literal, $family:ident, $kernel:ident, $gauge:ident, $read:ident,
        |$source:ident| $spaces:expr,
        $output:ty, |$next:ident, $spectrum:pat_param| $result:expr $(,)?
    ) => {
        impl RoutedOp for $op {
            const NAME: &'static str = $name;
            const KERNEL: (DenseFactorization, FactorGauge) =
                (DenseFactorization::$kernel, FactorGauge::$gauge);
            const FAMILY: FactorFamily = FactorFamily::$family;
            const READ: Read = Read::$read;
            type Output<T, V> = $output;

            fn spaces<R>(
                $source: &BoundDynamicFusionMapSpace<R>,
            ) -> Result<FactorSpaces<R>, ModeError<R>>
            where
                R: TypedSectorAdmission,
                R::Mode: FusionMode<R>,
            {
                Ok($spaces)
            }

            fn output<T, V>(
                mut $next: impl FnMut() -> Result<T, Error>,
                $spectrum: impl FnOnce() -> Result<V, Error>,
            ) -> Result<Self::Output<T, V>, Error> {
                Ok($result)
            }
        }
    };
}
pub(super) use routed_op;
