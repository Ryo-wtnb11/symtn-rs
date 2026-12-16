//! One device's share of a core plan over payloads whose coupled-sector
//! regions are compacted into per-device parts.
//!
//! Reference: TensorKit 0.17.5 (dc1e6b5) `src/tensors/linalg.jl:LinearAlgebra.mul!`
//! (`:351-391`) walks the coupled sectors once per call: `mul!` on each
//! matched block, `rmul!(C, β)` on the others. A kept job is one iteration
//! of that loop and a held inactive region one `rmul!`, so per destination
//! block the restricted replay is the reference step for that block.
//! Neither TensorKit nor QSpace dd2cc7e (`QSpace::contract`, `:4141`)
//! places one tensor's blocks on several devices, so neither has a
//! partition to follow.
//!
//! Rust deviations: offsets are rebased per region onto compacted parts,
//! and, like the plan it restricts, the restriction is built per call and
//! never cached. The fermionic sign needs no rebase here: a per-sector
//! twist is a job coefficient and travels with its job; a nonuniform one is
//! the source transform's per-call θ list, rebased by
//! [`crate::TreeTransformSubset::destination_scales`].

use symtn_core::{CoupledSectorRegion, PartRegions};

use super::plan::contiguous_scale_layout;
use super::*;
use crate::transform_structure::region_of;

/// One buffer of a restriction: the canonical coupled-sector regions, each
/// region's start in the buffer (`None` when the buffer does not hold it),
/// and the buffer's length.
type Side<'a> = (&'a [CoupledSectorRegion], &'a [Option<usize>], usize);

const NOT_A_REGION: OperationError = OperationError::Internal {
    message: "a core job range is not a whole coupled-sector region",
};
const FOREIGN_JOB: OperationError = OperationError::Internal {
    message: "a job region names a job or region the plan does not have",
};
const FOREIGN_OPERAND: OperationError = OperationError::Internal {
    message: "a kept core job reads an operand region its side does not hold",
};

/// Region lookup for jobs that mostly ascend region by region: the
/// cursor's region or the next one in O(1), else a binary search, so a job
/// costs O(log R) at worst and never a walk across skipped regions (a
/// shape-ordered parent jumps back and forth).
struct Cursor<'a> {
    regions: &'a [CoupledSectorRegion],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn new(regions: &'a [CoupledSectorRegion]) -> Self {
        Self { regions, at: 0 }
    }

    /// The region whose range is exactly `offset..offset + len` (`len > 0`).
    fn whole(&mut self, offset: usize, len: usize) -> Result<usize, OperationError> {
        #[cfg(any(test, feature = "testing"))]
        crate::probe::add(crate::probe::Event::RegionLookup, 1);
        let exact = |at: usize| {
            self.regions
                .get(at)
                .is_some_and(|region| region.range() == (offset..offset + len))
        };
        let at = if exact(self.at) {
            self.at
        } else if exact(self.at + 1) {
            self.at + 1
        } else {
            let offset = isize::try_from(offset).map_err(|_| NOT_A_REGION)?;
            let at = region_of(self.regions, offset).ok_or(NOT_A_REGION)?;
            if !exact(at) {
                return Err(NOT_A_REGION);
            }
            at
        };
        self.at = at;
        Ok(at)
    }

    /// The region of an operand range; an empty range is never read and
    /// has none.
    fn operand(&mut self, offset: usize, len: usize) -> Result<Option<usize>, OperationError> {
        if len == 0 {
            return Ok(None);
        }
        self.whole(offset, len).map(Some)
    }
}

/// The coupled-sector regions one core job writes and reads, and the
/// element counts of its two operand ranges.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JobRegions {
    /// The job's index in the plan's direct batch.
    pub job: usize,
    /// The destination region.
    pub dst: usize,
    /// The left operand's region, `None` for an empty range (never read).
    pub lhs: Option<usize>,
    /// The right operand's region, `None` for an empty range.
    pub rhs: Option<usize>,
    /// Elements of the left operand range.
    pub lhs_len: usize,
    /// Elements of the right operand range.
    pub rhs_len: usize,
}

impl<C> FusionBlockContractPlan<C>
where
    C: Copy + PartialEq + One,
{
    /// Per job that writes elements, in plan order, the regions of `dst`,
    /// `lhs` and `rhs` (the canonical coupled-sector regions of the
    /// structures the plan reads, in its operand order) it writes and reads.
    /// O(J log R) at worst for `J` jobs and `R` regions per side, O(1) per
    /// job that lands on its side's next region. The one region lookup of
    /// a partitioned replay: [`Self::restrict`] takes its result.
    ///
    /// # Errors
    ///
    /// `Internal` when a non-empty job range is not a whole region of its
    /// side.
    #[doc(hidden)]
    pub fn job_regions(
        &self,
        dst: &[CoupledSectorRegion],
        lhs: &[CoupledSectorRegion],
        rhs: &[CoupledSectorRegion],
    ) -> Result<Vec<JobRegions>, OperationError> {
        let (mut dst_cursor, mut lhs_cursor, mut rhs_cursor) =
            (Cursor::new(dst), Cursor::new(lhs), Cursor::new(rhs));
        let mut regions = Vec::with_capacity(self.direct_batch.len());
        for (index, job) in self.direct_batch.iter().enumerate() {
            let dst_len = direct_matrix_len(job.rows, job.cols)?;
            if dst_len == 0 {
                continue;
            }
            let lhs_len = direct_matrix_len(job.rows, job.contracted)?;
            let rhs_len = direct_matrix_len(job.contracted, job.cols)?;
            regions.push(JobRegions {
                job: index,
                dst: dst_cursor.whole(job.dst_offset, dst_len)?,
                lhs: lhs_cursor.operand(job.lhs_offset, lhs_len)?,
                rhs: rhs_cursor.operand(job.rhs_offset, rhs_len)?,
                lhs_len,
                rhs_len,
            });
        }
        Ok(regions)
    }

    /// This plan restricted to one device of mixed-residency payloads.
    ///
    /// `jobs` is [`Self::job_regions`] over the same canonical regions.
    /// `dst`, `lhs` and `rhs` are `(canonical regions, start of each in the
    /// buffer or None, buffer length)` for the device's destination part
    /// and the two operand buffers, in the plan's operand order and over
    /// the structures the plan reads. An operand buffer may hold more
    /// regions than the kept jobs read (the local part) or exactly those
    /// (a view of staged regions).
    ///
    /// The restriction keeps every non-empty job whose destination region
    /// the device holds, with its shape and coefficient and its three
    /// offsets rebased; its inactive list is every held, non-empty
    /// destination region no kept job writes, adjacent ones merged. Replay
    /// it through the unchanged executors with the tensors' own structures
    /// and the part buffers: it reads lengths, not structures. O(R + J) for
    /// `J` jobs and `R` regions per side, plus a sort of the kept jobs when
    /// the plan does not order them by destination.
    ///
    /// # Errors
    ///
    /// `Core` for region tables [`PartRegions::new`] rejects; `Internal`
    /// when `jobs` names a job or region the plan or a side lacks, or a
    /// kept job reads an operand region its side does not hold;
    /// `StructureMismatch` when the held destination regions do not tile
    /// `[0, len)` of the destination side (a gap, or a length beyond the
    /// held total).
    #[doc(hidden)]
    pub fn restrict(
        &self,
        jobs: &[JobRegions],
        dst: Side<'_>,
        lhs: Side<'_>,
        rhs: Side<'_>,
    ) -> Result<Self, OperationError> {
        for (regions, starts, len) in [dst, lhs, rhs] {
            PartRegions::new(regions, starts, len)?;
        }
        let mut written = vec![false; dst.0.len()];
        let mut kept = Vec::new();
        let start = |side: Side<'_>, region: Option<usize>| {
            region.map_or(Ok(0), |region| {
                side.1.get(region).copied().flatten().ok_or(FOREIGN_OPERAND)
            })
        };
        for regions in jobs {
            let (Some(job), Some(&alpha), Some(&dst_start)) = (
                self.direct_batch.get(regions.job),
                self.direct_batch_alpha.get(regions.job),
                dst.1.get(regions.dst),
            ) else {
                return Err(FOREIGN_JOB);
            };
            let Some(dst_offset) = dst_start else {
                continue;
            };
            written[regions.dst] = true;
            kept.push((
                Rank2GemmBatchJob {
                    dst_offset,
                    lhs_offset: start(lhs, regions.lhs)?,
                    rhs_offset: start(rhs, regions.rhs)?,
                    ..*job
                },
                alpha,
            ));
        }
        if !kept.is_sorted_by_key(|(job, _)| job.dst_offset) {
            kept.sort_unstable_by_key(|(job, _)| job.dst_offset);
        }

        let mut inactive = Vec::<FusionScaleBlockLayout>::new();
        let mut inactive_end = None;
        for ((region, &start), written) in dst.0.iter().zip(dst.1).zip(written) {
            let len = region.range().len();
            let Some(start) = start.filter(|_| !written && len > 0) else {
                continue;
            };
            match inactive.last_mut() {
                Some(last) if inactive_end == Some(start) => last.block.shape[0] += len,
                _ => inactive.push(contiguous_scale_layout(start..start + len)?),
            }
            inactive_end = Some(start + len);
        }

        Self::assemble_direct(
            Arc::clone(&self.dst_structure),
            Arc::clone(&self.lhs_structure),
            Arc::clone(&self.rhs_structure),
            [dst.2, lhs.2, rhs.2],
            inactive,
            kept,
            self.lhs_op,
            self.rhs_op,
        )
    }
}
