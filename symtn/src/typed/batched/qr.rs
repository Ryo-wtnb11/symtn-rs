//! Stacked QR, LQ and shape-based null spaces: every factor lies on one side
//! of the source, so one route builder serves all of them.

use super::factor::{StackFactorExec, StackFactors, StackOp, StackOutput, StackRoutes};
use super::*;
use crate::typed::{ExecContext, Lq, Qr};
use symtn_core::MultiplicityFreeAdmissionMode;
use symtn_dense::{destination_outputs, DenseFactorization, DestinationOutput, FactorGauge};
use symtn_matrixalgebra::seam::{
    compact_factor_routes, full_factor_spaces, null_factor_space,
    op::{LeftNull, LqCompact, LqFull, QrCompact, QrFull, RightNull},
    FactorFamily, MemberBlock,
};

impl<R, D, S> StackedTensorMap<R, D, S>
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
    D: FactorizationScalar,
    S: StackExec<D>,
{
    /// The compact QR `t = q r` of every member: member `i` of `q` and `r` is
    /// [`TensorMap::qr_compact`] of member `i`, with its spaces and its
    /// positive-diagonal gauge.
    ///
    /// `rows` and `cols` are that method's. A stack has no batched permute,
    /// so they must be the members' current split (`0..nout` and
    /// `nout..rank`). On a serial Host engine the factors are the eager ones
    /// bit for bit; on a pooled one they may differ in the last bits where
    /// the solver runs a block at another thread width than eager.
    ///
    /// ```
    /// use symtn::sector::{charge, U1FusionRule};
    /// use symtn::{GradedSpace, Qr, StackedTensorMap, TensorMap};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let v = GradedSpace::new(U1FusionRule, [(charge(0), 3), (charge(1), 2)])?;
    /// let members = [1, 2]
    ///     .map(|seed| TensorMap::<_, f64>::rand_with_seed(engine, [&v], [&v], seed).unwrap());
    /// let stack = StackedTensorMap::pack(&members)?;
    ///
    /// let Qr { q, r } = stack.qr_compact(engine, &[0], &[1])?;
    /// for (i, a) in members.iter().enumerate() {
    ///     let (q, r) = (q.member(engine, i)?, r.member(engine, i)?);
    ///     let rebuilt = q.compose(engine, &r)?;
    ///     assert!(rebuilt.axpby(engine, 1.0, a, -1.0)?.norm(engine)? < 1e-12);
    /// }
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// # Cost
    ///
    /// The coupled-sector routes are derived per call, as eager does, once
    /// whatever the member count `B`. Every member is scanned for non-finite
    /// entries before any solve. The solve is one executor batch with one
    /// strided `[m, n, B]` input per nonempty coupled sector, read in place.
    /// Each factor is one allocation. The solver's output, as large as the
    /// solved blocks of both factors, stays in the caller's CPU engine
    /// between calls while it fits the engine's limit ([`crate::scratch`]),
    /// and is copied once into the factors.
    ///
    /// # Errors
    ///
    /// The call fails as a whole, and no factor is returned.
    /// [`BatchError::Operation`] is the error the eager operation reports for
    /// the first member with a non-finite entry or the first failing coupled
    /// sector, and [`Error::InvalidArgument`] for leg roles other than the
    /// current split. No member is rejected on its own.
    ///
    /// # CUDA storage
    ///
    /// A device stack has no QR, LQ or null space, so the call does not
    /// compile.
    #[cfg_attr(
        feature = "cuda",
        doc = "
```compile_fail,E0277
use symtn::sector::U1FusionRule;
use symtn::{CudaEngine, CudaStorage, StackedTensorMap};
fn factor(
    cx: &mut CudaEngine,
    stack: &StackedTensorMap<U1FusionRule, f64, CudaStorage<f64>>,
) {
    let _ = stack.qr_compact(cx, &[0], &[1]);
}
```"
    )]
    pub fn qr_compact(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Qr<Self>, BatchError>
    where
        S: StackFactorExec<R, D, QrCompact>,
    {
        self.factor(cx, rows, cols, &QrCompact)
    }

    /// The full QR `t = q r` of every member, with a square `q` in every
    /// coupled sector of the codomain: [`TensorMap::qr_full`] of each member.
    ///
    /// Leg roles, bits, cost, errors and storages are [`Self::qr_compact`]'s.
    /// A codomain sector the members have no block in gets the identity in
    /// `q`, without a solve.
    pub fn qr_full(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Qr<Self>, BatchError>
    where
        S: StackFactorExec<R, D, QrFull>,
    {
        self.factor(cx, rows, cols, &QrFull)
    }

    /// The compact LQ `t = l q` of every member: [`TensorMap::lq_compact`] of
    /// each member.
    ///
    /// Leg roles, bits, cost, errors and storages are [`Self::qr_compact`]'s.
    pub fn lq_compact(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Lq<Self>, BatchError>
    where
        S: StackFactorExec<R, D, LqCompact>,
    {
        self.factor(cx, rows, cols, &LqCompact)
    }

    /// The full LQ `t = l q` of every member, with a square `q` in every
    /// coupled sector of the domain: [`TensorMap::lq_full`] of each member.
    ///
    /// Leg roles, bits, cost, errors and storages are [`Self::qr_compact`]'s.
    /// Each block is the full QR of its transpose, read in place, and both
    /// factors are transposed by the copy out of the solver's output. A
    /// domain sector the members have no block in gets the identity in `q`,
    /// without a solve.
    pub fn lq_full(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Lq<Self>, BatchError>
    where
        S: StackFactorExec<R, D, LqFull>,
    {
        self.factor(cx, rows, cols, &LqFull)
    }

    /// An orthonormal basis `n : codomain <- W` of the left null space of
    /// every member, `n† t = 0`: [`TensorMap::left_null`] of each member. The
    /// null dimension follows from the space alone, so the members share `W`.
    ///
    /// Leg roles, bits, cost, errors and storages are [`Self::qr_compact`]'s.
    /// Only coupled sectors with more rows than columns are solved. A
    /// codomain sector the members have no block in is entirely null, with
    /// the identity as its basis.
    pub fn left_null(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Self, BatchError>
    where
        S: StackFactorExec<R, D, LeftNull>,
    {
        self.factor(cx, rows, cols, &LeftNull)
    }

    /// An orthonormal basis `n : W <- domain` of the right null space of
    /// every member, `t n† = 0`: [`TensorMap::right_null`] of each member.
    ///
    /// As [`Self::left_null`], for coupled sectors with more columns than
    /// rows, each solved on its transpose, read in place.
    pub fn right_null(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Self, BatchError>
    where
        S: StackFactorExec<R, D, RightNull>,
    {
        self.factor(cx, rows, cols, &RightNull)
    }
}

/// Whether the kernel factors each source block or its transpose. The
/// kernel's first factor is the left one of the block it factors, so a
/// transposed operation lists its right factor first and lands both factors
/// transposed.
#[derive(Clone, Copy, PartialEq)]
enum Read {
    Block,
    Transposed,
}

/// The routes of an operation whose factors, in `kernel`'s output order, have
/// the spaces `factors`. A source block is solved when the first factor has
/// its sector; a block of a factor that no solve writes is an identity.
fn one_sided_routes<R>(
    source: &BoundDynamicFusionMapSpace<R>,
    kernel: DenseFactorization,
    read: Read,
    factors: impl IntoIterator<Item = BoundDynamicFusionMapSpace<R>>,
) -> Result<StackRoutes<R>, Error> {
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
            let written =
                destination_outputs(kernel, shapes[block]).map_err(OperationError::Dense)?[index];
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
    Ok(StackRoutes {
        source_regions,
        shapes,
        sources,
        payload,
        real: None,
    })
}

/// The spaces of the compact factors, left then right.
fn compact_spaces<R>(
    source: &BoundDynamicFusionMapSpace<R>,
) -> Result<[BoundDynamicFusionMapSpace<R>; 2], Error>
where
    R: MultiplicityFreeRigidSymbols,
{
    let plan = compact_factor_routes::<MultiplicityFreeAdmissionMode, R>(source)?;
    Ok([plan.left_space(source)?, plan.right_space(source)?])
}

/// One operation: its kernel and gauge, how it reads a block, the spaces of
/// the kernel's factors, and the result from them.
macro_rules! one_sided_op {
    (
        $op:ident, $name:literal, $family:ident, $kernel:ident, $gauge:ident, $read:ident,
        |$source:ident| $spaces:expr,
        $output:ident, |$factors:ident| $finish:expr $(,)?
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
            type Output<S: FactorExec<R, D>> = $output<StackedTensorMap<R, D, S>>;

            fn routes(
                &self,
                $source: &BoundDynamicFusionMapSpace<R>,
            ) -> Result<StackRoutes<R>, Error> {
                let kernel = DenseFactorization::$kernel;
                one_sided_routes($source, kernel, Read::$read, $spaces)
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

type Basis<T> = T;

one_sided_op!(
    QrCompact,
    "a stacked qr_compact",
    Qr,
    Qr,
    PositiveDiagonal,
    Block,
    |source| compact_spaces(source)?,
    Qr,
    |factors| Qr {
        q: factors.payload()?,
        r: factors.payload()?
    },
);
one_sided_op!(
    QrFull,
    "a stacked qr_full",
    Qr,
    QrFull,
    PositiveDiagonal,
    Block,
    |source| full_factor_spaces::<MultiplicityFreeAdmissionMode, R>(source, false)?,
    Qr,
    |factors| Qr {
        q: factors.payload()?,
        r: factors.payload()?
    },
);
one_sided_op!(
    LqCompact,
    "a stacked lq_compact",
    Lq,
    Lq,
    PositiveDiagonal,
    Block,
    |source| compact_spaces(source)?,
    Lq,
    |factors| Lq {
        l: factors.payload()?,
        q: factors.payload()?
    },
);
one_sided_op!(
    LqFull,
    "a stacked lq_full",
    Lq,
    QrFull,
    PositiveDiagonal,
    Transposed,
    |source| {
        let [l, q] = full_factor_spaces::<MultiplicityFreeAdmissionMode, R>(source, true)?;
        [q, l]
    },
    Lq,
    |factors| Lq {
        q: factors.payload()?,
        l: factors.payload()?
    },
);
one_sided_op!(
    LeftNull,
    "a stacked left_null",
    Null,
    QrNull,
    AsSolved,
    Block,
    |source| [null_factor_space::<MultiplicityFreeAdmissionMode, R>(
        source, false
    )?],
    Basis,
    |factors| factors.payload()?,
);
one_sided_op!(
    RightNull,
    "a stacked right_null",
    Null,
    QrNull,
    AsSolved,
    Transposed,
    |source| [null_factor_space::<MultiplicityFreeAdmissionMode, R>(
        source, true
    )?],
    Basis,
    |factors| factors.payload()?,
);
