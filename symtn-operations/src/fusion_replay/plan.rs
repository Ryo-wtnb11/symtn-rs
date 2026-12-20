use super::*;

impl FusionBlockContractPlan<f64> {
    pub fn from_parts(
        dst_structure: Arc<BlockStructure>,
        lhs_structure: Arc<BlockStructure>,
        rhs_structure: Arc<BlockStructure>,
        inactive_dst_scale_blocks: Vec<FusionScaleBlockLayout>,
        groups: Vec<FusionBlockContractGroupPlan<f64>>,
    ) -> Result<Self, OperationError> {
        Self::from_parts_generic(
            dst_structure,
            lhs_structure,
            rhs_structure,
            inactive_dst_scale_blocks,
            groups,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts_with_ops(
        dst_structure: Arc<BlockStructure>,
        lhs_structure: Arc<BlockStructure>,
        rhs_structure: Arc<BlockStructure>,
        inactive_dst_scale_blocks: Vec<FusionScaleBlockLayout>,
        groups: Vec<FusionBlockContractGroupPlan<f64>>,
        lhs_op: MatrixOp,
        rhs_op: MatrixOp,
    ) -> Result<Self, OperationError> {
        Self::from_parts_with_ops_generic(
            dst_structure,
            lhs_structure,
            rhs_structure,
            inactive_dst_scale_blocks,
            groups,
            lhs_op,
            rhs_op,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_from_canonical_coupled_regions_with_ops(
        dst_structure: &Arc<BlockStructure>,
        dst_nout: usize,
        lhs_storage_structure: &Arc<BlockStructure>,
        lhs_storage_nout: usize,
        rhs_storage_structure: &Arc<BlockStructure>,
        rhs_storage_nout: usize,
        lhs_op: MatrixOp,
        rhs_op: MatrixOp,
    ) -> Result<Option<Self>, OperationError> {
        Self::try_from_canonical_coupled_regions_with_ops_generic(
            dst_structure,
            dst_nout,
            lhs_storage_structure,
            lhs_storage_nout,
            rhs_storage_structure,
            rhs_storage_nout,
            lhs_op,
            rhs_op,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_from_canonical_coupled_regions_with_ops_and_alpha(
        dst_structure: &Arc<BlockStructure>,
        dst_nout: usize,
        lhs_storage_structure: &Arc<BlockStructure>,
        lhs_storage_nout: usize,
        rhs_storage_structure: &Arc<BlockStructure>,
        rhs_storage_nout: usize,
        lhs_op: MatrixOp,
        rhs_op: MatrixOp,
        alpha_for_coupled: impl FnMut(SectorId) -> Result<f64, OperationError>,
    ) -> Result<Option<Self>, OperationError> {
        Self::try_from_canonical_coupled_regions_with_ops_and_alpha_generic(
            dst_structure,
            dst_nout,
            lhs_storage_structure,
            lhs_storage_nout,
            rhs_storage_structure,
            rhs_storage_nout,
            lhs_op,
            rhs_op,
            alpha_for_coupled,
        )
    }
}

impl<C> FusionBlockContractPlan<C>
where
    C: Copy + PartialEq + One,
{
    /// Derives the GEMM calls of a validated plan and its owned-output
    /// layout; adds no validity condition the layout validators have not
    /// already checked.
    fn with_derived_calls(mut self) -> Result<Self, OperationError> {
        self.direct_calls = super::owned::direct_calls(
            self.direct_batch.len(),
            &self.direct_batch_alpha,
            &self.direct_batch_runs,
        )?;
        self.fresh =
            super::owned::FreshLayout::build(self.lens[0], &self.direct_batch, &self.direct_calls)?;
        Ok(self)
    }

    /// The tail every direct-job plan shares, the canonical builder's and a
    /// restriction's: proves the jobs (ascending by destination) and the
    /// inactive ranges tile `[0, lens[0])` once and fit the operand
    /// lengths, then derives the runs, coefficient batches and calls.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn assemble_direct(
        dst_structure: Arc<BlockStructure>,
        lhs_structure: Arc<BlockStructure>,
        rhs_structure: Arc<BlockStructure>,
        lens: [usize; 3],
        inactive_dst_scale_blocks: Vec<FusionScaleBlockLayout>,
        direct_batch: Vec<(Rank2GemmBatchJob, C)>,
        lhs_op: MatrixOp,
        rhs_op: MatrixOp,
    ) -> Result<Self, OperationError> {
        validate_direct_plan_layouts(lens, &inactive_dst_scale_blocks, &direct_batch)?;
        let (direct_batch, direct_batch_alpha, direct_batch_runs) =
            if direct_batch.iter().all(|&(_, alpha)| alpha == C::one()) {
                let (jobs, alphas): (Vec<_>, Vec<_>) = direct_batch.into_iter().unzip();
                let runs = strided_batch_runs(&jobs);
                (jobs, alphas, runs)
            } else {
                group_scaled_direct_batch(&direct_batch)
            };
        Self {
            dst_structure,
            lhs_structure,
            rhs_structure,
            lens,
            inactive_dst_scale_blocks,
            direct_batch,
            direct_batch_alpha,
            direct_batch_runs,
            direct_calls: Vec::new(),
            fresh: Default::default(),
            lhs_op,
            rhs_op,
        }
        .with_derived_calls()
    }

    /// The operand ops `[lhs, rhs]` every job reads with.
    #[cfg(feature = "cuda")]
    pub(crate) fn matrix_ops(&self) -> [MatrixOp; 2] {
        [self.lhs_op, self.rhs_op]
    }

    /// Conservative charge of a cache that keeps this plan: the plan itself,
    /// the capacity of every per-job and per-region vector, and its three
    /// structures charged in full with their materialized region memos,
    /// though structure caches may hold them too.
    #[doc(hidden)]
    pub fn charged_bytes(&self) -> usize {
        fn bytes<T>(vec: &Vec<T>) -> usize {
            vec.capacity().saturating_mul(std::mem::size_of::<T>())
        }
        let inactive = self.inactive_dst_scale_blocks.iter().fold(
            bytes(&self.inactive_dst_scale_blocks),
            |total, layout| {
                total
                    .saturating_add(bytes(&layout.block.shape))
                    .saturating_add(bytes(&layout.block.strides))
            },
        );
        std::mem::size_of::<Self>()
            .saturating_add(inactive)
            .saturating_add(bytes(&self.direct_batch))
            .saturating_add(bytes(&self.direct_batch_alpha))
            .saturating_add(bytes(&self.direct_batch_runs))
            .saturating_add(bytes(&self.direct_calls))
            .saturating_add(self.fresh.retained_bytes())
            .saturating_add(
                [
                    &self.dst_structure,
                    &self.lhs_structure,
                    &self.rhs_structure,
                ]
                .into_iter()
                .fold(0usize, |bytes, structure| {
                    bytes
                        .saturating_add(structure.charged_retained_bytes())
                        .saturating_add(structure.materialized_region_bytes() as usize)
                }),
            )
    }

    /// The destination blocks no GEMM job writes. A replay into a
    /// retained (non-zeroed) destination must initialise exactly these; a
    /// fresh zero destination needs nothing (see
    /// [`ContractDestinationInit::Zeroed`]).
    pub fn inactive_destination_regions(&self) -> &[FusionScaleBlockLayout] {
        &self.inactive_dst_scale_blocks
    }

    /// Assembles a compiled plan; called by the symmetric compile layer.
    /// The groups form one backend batch; a group whose matrix is not in place
    /// in storage is unsupported. Overlapping direct destination ranges are rejected because backends may
    /// run the direct batch concurrently.
    pub fn from_parts_generic(
        dst_structure: Arc<BlockStructure>,
        lhs_structure: Arc<BlockStructure>,
        rhs_structure: Arc<BlockStructure>,
        inactive_dst_scale_blocks: Vec<FusionScaleBlockLayout>,
        groups: Vec<FusionBlockContractGroupPlan<C>>,
    ) -> Result<Self, OperationError> {
        Self::from_parts_with_ops_generic(
            dst_structure,
            lhs_structure,
            rhs_structure,
            inactive_dst_scale_blocks,
            groups,
            MatrixOp::Identity,
            MatrixOp::Identity,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts_with_ops_generic(
        dst_structure: Arc<BlockStructure>,
        lhs_structure: Arc<BlockStructure>,
        rhs_structure: Arc<BlockStructure>,
        inactive_dst_scale_blocks: Vec<FusionScaleBlockLayout>,
        groups: Vec<FusionBlockContractGroupPlan<C>>,
        lhs_op: MatrixOp,
        rhs_op: MatrixOp,
    ) -> Result<Self, OperationError> {
        validate_compiled_plan_layouts(
            &dst_structure,
            &lhs_structure,
            &rhs_structure,
            &inactive_dst_scale_blocks,
            &groups,
            lhs_op,
            rhs_op,
        )?;
        let direct_batch = compile_group_execution(&groups)?;
        let direct_batch_alpha = vec![C::one(); direct_batch.len()];
        let direct_batch_runs = strided_batch_runs(&direct_batch);
        let lens = structure_lens([&dst_structure, &lhs_structure, &rhs_structure]);
        Self {
            dst_structure,
            lhs_structure,
            rhs_structure,
            lens,
            inactive_dst_scale_blocks,
            direct_batch,
            direct_batch_alpha,
            direct_batch_runs,
            direct_calls: Vec::new(),
            fresh: Default::default(),
            lhs_op,
            rhs_op,
        }
        .with_derived_calls()
    }

    /// Compiles canonical coupled-sector structures without synthesizing
    /// per-tree fusion groups or subblock descriptors.
    ///
    /// Callers must first validate category identity and core composition.
    /// `Some` certifies only an exact canonical structural replay; `None`
    /// requests the general symmetry-aware compiler.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_canonical_coupled_regions_with_ops_generic(
        dst_structure: &Arc<BlockStructure>,
        dst_nout: usize,
        lhs_storage_structure: &Arc<BlockStructure>,
        lhs_storage_nout: usize,
        rhs_storage_structure: &Arc<BlockStructure>,
        rhs_storage_nout: usize,
        lhs_op: MatrixOp,
        rhs_op: MatrixOp,
    ) -> Result<Option<Self>, OperationError> {
        Self::try_from_canonical_coupled_regions_impl(
            dst_structure,
            dst_nout,
            lhs_storage_structure,
            lhs_storage_nout,
            rhs_storage_structure,
            rhs_storage_nout,
            lhs_op,
            rhs_op,
            |_| Ok(C::one()),
        )
    }

    /// Canonical storage plan with one already-verified coefficient per
    /// coupled-sector GEMM job.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_canonical_coupled_regions_with_ops_and_alpha_generic(
        dst_structure: &Arc<BlockStructure>,
        dst_nout: usize,
        lhs_storage_structure: &Arc<BlockStructure>,
        lhs_storage_nout: usize,
        rhs_storage_structure: &Arc<BlockStructure>,
        rhs_storage_nout: usize,
        lhs_op: MatrixOp,
        rhs_op: MatrixOp,
        alpha_for_coupled: impl FnMut(SectorId) -> Result<C, OperationError>,
    ) -> Result<Option<Self>, OperationError> {
        Self::try_from_canonical_coupled_regions_impl(
            dst_structure,
            dst_nout,
            lhs_storage_structure,
            lhs_storage_nout,
            rhs_storage_structure,
            rhs_storage_nout,
            lhs_op,
            rhs_op,
            alpha_for_coupled,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_from_canonical_coupled_regions_impl(
        dst_structure: &Arc<BlockStructure>,
        dst_nout: usize,
        lhs_storage_structure: &Arc<BlockStructure>,
        lhs_storage_nout: usize,
        rhs_storage_structure: &Arc<BlockStructure>,
        rhs_storage_nout: usize,
        lhs_op: MatrixOp,
        rhs_op: MatrixOp,
        mut alpha_for_coupled: impl FnMut(SectorId) -> Result<C, OperationError>,
    ) -> Result<Option<Self>, OperationError> {
        let Some(dst_regions) = sorted_coupled_regions(dst_structure, dst_nout)? else {
            return Ok(None);
        };
        let Some(lhs_regions) = sorted_coupled_regions(lhs_storage_structure, lhs_storage_nout)?
        else {
            return Ok(None);
        };
        let Some(rhs_regions) = sorted_coupled_regions(rhs_storage_structure, rhs_storage_nout)?
        else {
            return Ok(None);
        };

        // Equal content ids are one structure content, whose coupled regions
        // at one `nout` are one list: the same coupled sector then has the
        // same tree extents on both sides, so the comparison is skipped.
        let same_regions = |structure: &Arc<BlockStructure>, nout: usize, op: MatrixOp| {
            op == MatrixOp::Identity
                && nout == dst_nout
                && structure.content_id() == dst_structure.content_id()
        };
        let dst_rows_are_lhs_rows = same_regions(lhs_storage_structure, lhs_storage_nout, lhs_op);
        let dst_cols_are_rhs_cols = same_regions(rhs_storage_structure, rhs_storage_nout, rhs_op);
        let mut direct_batch = Vec::with_capacity(dst_regions.len());
        let mut inactive_dst_scale_blocks = Vec::<FusionScaleBlockLayout>::new();
        let mut previous_inactive = false;
        let mut lhs_index = 0usize;
        let mut rhs_index = 0usize;
        for dst in dst_regions.iter() {
            let follows_inactive = std::mem::replace(&mut previous_inactive, true);
            while lhs_regions
                .get(lhs_index)
                .is_some_and(|region| region.coupled() < dst.coupled())
            {
                lhs_index += 1;
            }
            while rhs_regions
                .get(rhs_index)
                .is_some_and(|region| region.coupled() < dst.coupled())
            {
                rhs_index += 1;
            }
            let lhs = lhs_regions
                .get(lhs_index)
                .map(|region| OrientedCoupledRegion::new(region, lhs_op))
                .filter(|region| region.coupled() == dst.coupled());
            let rhs = rhs_regions
                .get(rhs_index)
                .map(|region| OrientedCoupledRegion::new(region, rhs_op))
                .filter(|region| region.coupled() == dst.coupled());
            let (Some(lhs), Some(rhs)) = (lhs, rhs) else {
                // Why merge: regions tile storage in order, so a run of
                // inactive sectors is one contiguous range, and scaling it
                // once equals scaling each sector; a layout per sector cost
                // two heap vectors and one kernel call each.
                match inactive_dst_scale_blocks.last_mut() {
                    Some(last) if follows_inactive => last.block.shape[0] += dst.range().len(),
                    _ => inactive_dst_scale_blocks.push(contiguous_scale_layout(dst.range())?),
                }
                continue;
            };
            previous_inactive = false;
            if lhs.cols() != rhs.rows()
                || dst.rows() != lhs.rows()
                || dst.cols() != rhs.cols()
                || lhs.col_trees() != rhs.row_trees()
                || (!dst_rows_are_lhs_rows && dst.row_trees() != lhs.row_trees())
                || (!dst_cols_are_rhs_cols && dst.col_trees() != rhs.col_trees())
            {
                return Ok(None);
            }
            direct_batch.push((
                Rank2GemmBatchJob {
                    dst_offset: dst.range().start,
                    lhs_offset: lhs.storage_range().start,
                    rhs_offset: rhs.storage_range().start,
                    rows: lhs.rows(),
                    contracted: lhs.cols(),
                    cols: rhs.cols(),
                },
                alpha_for_coupled(rhs.coupled())?,
            ));
        }
        Self::assemble_direct(
            Arc::clone(dst_structure),
            Arc::clone(lhs_storage_structure),
            Arc::clone(rhs_storage_structure),
            structure_lens([dst_structure, lhs_storage_structure, rhs_storage_structure]),
            inactive_dst_scale_blocks,
            direct_batch,
            lhs_op,
            rhs_op,
        )
        .map(Some)
    }
}

pub fn direct_group_matrix_offset_generic<C>(
    subblocks: &[FusionSubblockMatrixLayout<C>],
    covers_matrix: bool,
) -> Option<usize>
where
    C: Copy + PartialEq + One,
{
    if !covers_matrix {
        return None;
    }
    let mut base: Option<isize> = None;
    for subblock in subblocks {
        if subblock.coefficient != C::one() {
            return None;
        }
        let strides_match = subblock
            .block
            .shape
            .iter()
            .zip(subblock.block.strides.iter().zip(&subblock.matrix_strides))
            .all(|(&dim, (&stride, &matrix_stride))| dim <= 1 || stride == matrix_stride);
        if !strides_match {
            return None;
        }
        let offset = subblock.block.offset - subblock.matrix_offset;
        if offset < 0 {
            return None;
        }
        match base {
            None => base = Some(offset),
            Some(existing) if existing != offset => return None,
            Some(_) => {}
        }
    }
    base.and_then(|offset| usize::try_from(offset).ok())
}

pub fn fusion_scale_block_layouts_excluding(
    structure: &BlockStructure,
    excluded_blocks: &HashSet<usize>,
) -> Result<Vec<FusionScaleBlockLayout>, OperationError> {
    let mut layouts = Vec::with_capacity(structure.block_count());
    for block_index in 0..structure.block_count() {
        if excluded_blocks.contains(&block_index) {
            continue;
        }
        let block = structure.block(block_index)?;
        layouts.push(FusionScaleBlockLayout {
            block: FusionStridedBlockLayout {
                shape: block.shape().to_vec(),
                strides: strides_to_isize(block.strides())?,
                offset: offset_to_isize(block.offset())?,
            },
        });
    }
    Ok(layouts)
}

/// `[dst, lhs, rhs]` structures' `required_len`.
fn structure_lens(structures: [&Arc<BlockStructure>; 3]) -> [usize; 3] {
    structures.map(|structure| structure.required_len())
}

fn sorted_coupled_regions(
    structure: &Arc<BlockStructure>,
    nout: usize,
) -> Result<Option<Arc<[CoupledSectorRegion]>>, OperationError> {
    let Some(regions) = structure
        .coupled_sector_regions(nout)
        .map_err(OperationError::from_core_preserving_context)?
    else {
        return Ok(None);
    };
    if regions
        .windows(2)
        .any(|pair| pair[0].coupled() >= pair[1].coupled())
    {
        return Ok(None);
    }
    Ok(Some(regions))
}

#[derive(Clone, Copy)]
struct OrientedCoupledRegion<'a> {
    storage: &'a CoupledSectorRegion,
    op: MatrixOp,
}

impl<'a> OrientedCoupledRegion<'a> {
    fn new(storage: &'a CoupledSectorRegion, op: MatrixOp) -> Self {
        Self { storage, op }
    }

    fn coupled(self) -> symtn_core::SectorId {
        self.storage.coupled()
    }

    fn rows(self) -> usize {
        match self.op {
            MatrixOp::Identity => self.storage.rows(),
            MatrixOp::Transpose | MatrixOp::Adjoint => self.storage.cols(),
        }
    }

    fn cols(self) -> usize {
        match self.op {
            MatrixOp::Identity => self.storage.cols(),
            MatrixOp::Transpose | MatrixOp::Adjoint => self.storage.rows(),
        }
    }

    fn row_trees(self) -> &'a [symtn_core::CoupledTreeExtent] {
        match self.op {
            MatrixOp::Identity => self.storage.row_trees(),
            MatrixOp::Transpose | MatrixOp::Adjoint => self.storage.col_trees(),
        }
    }

    fn col_trees(self) -> &'a [symtn_core::CoupledTreeExtent] {
        match self.op {
            MatrixOp::Identity => self.storage.col_trees(),
            MatrixOp::Transpose | MatrixOp::Adjoint => self.storage.row_trees(),
        }
    }

    fn storage_range(self) -> std::ops::Range<usize> {
        self.storage.range()
    }
}

pub(super) fn contiguous_scale_layout(
    range: std::ops::Range<usize>,
) -> Result<FusionScaleBlockLayout, OperationError> {
    Ok(FusionScaleBlockLayout {
        block: FusionStridedBlockLayout {
            shape: vec![range.len()],
            strides: vec![1],
            offset: offset_to_isize(range.start)?,
        },
    })
}

pub(super) fn compile_group_execution<C>(
    groups: &[FusionBlockContractGroupPlan<C>],
) -> Result<Vec<Rank2GemmBatchJob>, OperationError> {
    let mut direct_batch = Vec::with_capacity(groups.len());
    for group in groups {
        let (Some(lhs_offset), Some(rhs_offset), Some(dst_offset)) = (
            group.lhs.direct_offset,
            group.rhs.direct_offset,
            group.dst.direct_offset,
        ) else {
            return Err(OperationError::Internal {
                message: NON_COUPLED_OPERAND_MESSAGE,
            });
        };
        direct_batch.push(Rank2GemmBatchJob {
            dst_offset,
            lhs_offset,
            rhs_offset,
            rows: group.lhs.rows,
            contracted: group.lhs.cols,
            cols: group.rhs.cols,
        });
    }
    validate_disjoint_direct_destinations(&direct_batch)?;
    direct_batch.sort_by_key(|job| {
        (
            job.rows,
            job.contracted,
            job.cols,
            job.dst_offset,
            job.lhs_offset,
            job.rhs_offset,
        )
    });
    Ok(direct_batch)
}

fn validate_disjoint_direct_destinations(jobs: &[Rank2GemmBatchJob]) -> Result<(), OperationError> {
    let mut dst_ranges: Vec<(usize, usize)> = jobs
        .iter()
        .filter_map(|job| match direct_matrix_len(job.rows, job.cols) {
            Ok(0) => None,
            Ok(len) => Some(Ok((job.dst_offset, len))),
            Err(error) => Some(Err(error)),
        })
        .collect::<Result<_, _>>()?;
    dst_ranges.sort_unstable();
    for pair in dst_ranges.windows(2) {
        let (base, len) = pair[0];
        let end = base
            .checked_add(len)
            .ok_or_else(|| OperationError::ElementCountOverflow)?;
        if end > pair[1].0 {
            return Err(OperationError::Internal {
                message: "core contraction groups must write disjoint destination ranges",
            });
        }
    }
    Ok(())
}

/// A scaled (twisted) plan's direct jobs grouped by coefficient, in
/// first-appearance order and stably within a group, with each group's run
/// partition: one Host batch per coefficient. O(n·k) for n jobs and k
/// distinct coefficients (a fermionic θ has two).
fn group_scaled_direct_batch<C>(
    pairs: &[(Rank2GemmBatchJob, C)],
) -> (Vec<Rank2GemmBatchJob>, Vec<C>, Vec<usize>)
where
    C: Copy + PartialEq,
{
    let mut coefficients: Vec<C> = Vec::new();
    for &(_, alpha) in pairs {
        if !coefficients.contains(&alpha) {
            coefficients.push(alpha);
        }
    }
    let mut jobs = Vec::with_capacity(pairs.len());
    let mut alphas = Vec::with_capacity(pairs.len());
    let mut runs = Vec::new();
    let mut group_runs = Vec::new();
    for &coefficient in &coefficients {
        let start = jobs.len();
        for &(job, alpha) in pairs {
            if alpha == coefficient {
                jobs.push(job);
                alphas.push(alpha);
            }
        }
        strided_batch_runs_into(&jobs[start..], &mut group_runs);
        runs.extend_from_slice(&group_runs);
    }
    (jobs, alphas, runs)
}

#[cfg(test)]
mod scaled_group_tests;
