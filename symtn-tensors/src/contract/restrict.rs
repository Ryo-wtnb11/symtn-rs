//! A planned contraction route over operands whose coupled-sector regions
//! live on several devices: its stages with every layout they are read at
//! ([`ContractStages`]), the device of each coupled sector's GEMM
//! ([`ContractStages::core_sites`]), and one device's share
//! ([`ContractStages::restrict`]), a plain resolution the route executors
//! replay unchanged.
//!
//! Reference: TensorKit `dc1e6b57` `src/tensors/tensoroperations.jl:
//! blas_contract!` (`:410-457`) copies and twists the sources, then
//! `linalg.jl:LinearAlgebra.mul!` (`:351-391`) runs one `mul!` per coupled
//! sector; QSpace `dd2cc7e` `Source/QSpace.cc:QSpace::contract`
//! (`:4141-4263`) permutes both operands and runs grouped GEMMs. Per
//! coupled sector, a part replays that sector's reference steps on one
//! device: the source rows feeding it, its one GEMM. Neither reference
//! places one tensor's blocks on several devices, so the site rule has a
//! relative, not a counterpart: both keep the larger operand in place and
//! move the smaller (QSpace sorts the smaller to the larger's order,
//! `:4186-4191`; TensorKit twists the copied, else the smaller, operand).
//!
//! Rust deviations: compacted part offsets, restrictions instead of a block
//! dictionary, and the fermionic θ rebased per call
//! ([`symtn_operations::TreeTransformSubset::destination_scales`]).

use std::sync::Arc;

use symtn_core::{BlockStructure, CoupledSectorRegion, Device};
use symtn_operations::fusion_replay::{FusionBlockContractPlan, JobRegions};
use symtn_operations::{follow_data, SubsetSource, TreeTransformStructure, TreeTransformSubset};

use super::resolution::{
    ContractRoute, PartOutput, PartSource, RoutePart, StorageContractResolution,
    PART_IS_PLANNED_WHOLE,
};
use crate::tree_transform::part_starts;
use crate::{
    tree_transform_contributions, tree_transform_subset, DenseBlockScalar, OperationError,
    RegionDevices,
};

/// A structure at its codomain split.
#[doc(hidden)]
pub type Layout<'a> = (&'a Arc<BlockStructure>, usize);

/// One operand of a route in the caller's order: the layout its core reads
/// (a borrowed operand's is its payload's, or the parent's for a storage
/// adjoint) and, when it is copied, its source transform from the stored
/// payload's layout with the call's θ list; and both layouts' canonical
/// regions, read once per call.
struct Operand<'a, C> {
    core: Layout<'a>,
    payload: Layout<'a>,
    source: Option<Source<'a, C>>,
    core_regions: Arc<[CoupledSectorRegion]>,
    payload_regions: Arc<[CoupledSectorRegion]>,
}

impl<'a, C> Operand<'a, C> {
    fn new(
        core: Layout<'a>,
        payload: Layout<'a>,
        source: Option<Source<'a, C>>,
    ) -> Result<Self, OperationError> {
        let core_regions = regions(core)?;
        let payload_regions = if Arc::ptr_eq(core.0, payload.0) && core.1 == payload.1 {
            Arc::clone(&core_regions)
        } else {
            regions(payload)?
        };
        Ok(Self {
            core,
            payload,
            source,
            core_regions,
            payload_regions,
        })
    }
}

/// A copied operand's source transform and the call's θ list.
type Source<'a, C> = (&'a TreeTransformStructure<C>, &'a [(usize, C)]);

/// The stage sequence of one route with every layout it is read at: per
/// operand an optional source transform, the core GEMM batch, and an
/// optional output transform out of the core destination; and the
/// canonical regions of the core destination, read once per call.
#[doc(hidden)]
pub struct ContractStages<'a, C> {
    core_dst: Layout<'a>,
    core_dst_regions: Arc<[CoupledSectorRegion]>,
    lhs: Operand<'a, C>,
    rhs: Operand<'a, C>,
    /// The core's left operand is the caller's rhs.
    swapped: bool,
    plan: &'a Arc<FusionBlockContractPlan<C>>,
    /// The output transform, whether alpha rides it (CopyC), and the
    /// destination's codomain rank.
    output: Option<(&'a TreeTransformStructure<C>, bool, usize)>,
}

/// Per canonical coupled-sector region, the device of the core destination
/// and of each core operand (caller order). A copied operand's region lives
/// where the job reading it runs; a borrowed one's where it is stored.
/// `jobs` are the core plan's job regions
/// ([`FusionBlockContractPlan::job_regions`]), looked up once per call.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreSites {
    pub destination: Box<[Device]>,
    pub lhs: Box<[Device]>,
    pub rhs: Box<[Device]>,
    pub jobs: Box<[JobRegions]>,
}

/// One device's share of a route: its sources, core and, when folded, its
/// output stage as a resolution ([`ContractRoute::Part`]) and where each operand (caller order) is read
/// on that device, over its stored payload's regions: the local part, or a
/// view of the regions its jobs read.
#[doc(hidden)]
#[derive(Debug)]
pub struct PartRoute<C> {
    pub resolution: StorageContractResolution<C>,
    pub lhs: SubsetSource,
    pub rhs: SubsetSource,
}

fn regions(layout: Layout<'_>) -> Result<Arc<[CoupledSectorRegion]>, OperationError> {
    layout
        .0
        .coupled_sector_regions(layout.1)?
        .ok_or(OperationError::InvalidArgument {
            message: "a partitioned contraction needs canonical coupled-sector layouts",
        })
}

fn one_device_per_region(
    devices: &[Device],
    regions: &[CoupledSectorRegion],
) -> Result<(), OperationError> {
    if devices.len() == regions.len() {
        Ok(())
    } else {
        Err(OperationError::InvalidArgument {
            message: "a partitioned contraction needs one device per coupled-sector region",
        })
    }
}

impl<C: DenseBlockScalar> StorageContractResolution<C> {
    /// The stage sequence of this route with every layout it is read at.
    /// `dst` is the destination's layout; `lhs` and `rhs` are the stored
    /// payloads' (a lazy adjoint's parent). Reads every layout's canonical
    /// coupled-sector regions once.
    ///
    /// # Errors
    ///
    /// `Internal` for a device part, which is already restricted;
    /// `InvalidArgument` for a non-canonical layout.
    #[doc(hidden)]
    pub fn stages<'a>(
        &'a self,
        dst: Layout<'a>,
        lhs: Layout<'a>,
        rhs: Layout<'a>,
    ) -> Result<ContractStages<'a, C>, OperationError> {
        let borrowed = |payload: Layout<'a>| Operand::new(payload, payload, None);
        Ok(match &self.route {
            ContractRoute::Core { plan, swapped } => ContractStages {
                core_dst: dst,
                core_dst_regions: regions(dst)?,
                lhs: borrowed(lhs)?,
                rhs: borrowed(rhs)?,
                swapped: *swapped,
                plan,
                output: None,
            },
            ContractRoute::CopyC(copy) => ContractStages {
                core_dst: (&copy.temporary, copy.temporary_nout),
                core_dst_regions: regions((&copy.temporary, copy.temporary_nout))?,
                lhs: borrowed(lhs)?,
                rhs: borrowed(rhs)?,
                swapped: copy.swapped,
                plan: &copy.core,
                output: Some((&copy.transform, true, copy.nout)),
            },
            ContractRoute::DynamicTree(artifact) => {
                let [lhs_scales, rhs_scales] = artifact.stage_scales();
                let operand = |entry: &'a super::DynamicFusionTransformedSourceEntry<C>,
                               borrowed: bool,
                               payload: Layout<'a>,
                               scales: &'a [(usize, C)]| {
                    let space = &entry.space;
                    match borrowed {
                        true if entry.core_is_storage_adjoint => {
                            Operand::new((&entry.replay_structure, space.nin()), payload, None)
                        }
                        true => Operand::new((space.structure(), space.nout()), payload, None),
                        false => Operand::new(
                            (space.structure(), space.nout()),
                            (&entry.replay_structure, payload.1),
                            Some((
                                entry.transform_structure.as_ref().ok_or(
                                    OperationError::Internal {
                                        message: "a copied contraction source has no transform",
                                    },
                                )?,
                                scales,
                            )),
                        ),
                    }
                };
                let core_dst = artifact.core_dst.as_ref();
                let core_dst_layout =
                    core_dst.map_or(dst, |entry| (entry.space.structure(), entry.space.nout()));
                ContractStages {
                    core_dst: core_dst_layout,
                    core_dst_regions: regions(core_dst_layout)?,
                    lhs: operand(
                        &artifact.lhs_transform,
                        artifact.lhs_borrowed,
                        lhs,
                        lhs_scales,
                    )?,
                    rhs: operand(
                        &artifact.rhs_transform,
                        artifact.rhs_borrowed,
                        rhs,
                        rhs_scales,
                    )?,
                    swapped: artifact.core_order(false, true).0,
                    plan: &artifact.block_plan,
                    output: core_dst
                        .map(|entry| (&entry.output_transform_structure, false, entry.output_nout)),
                }
            }
            ContractRoute::Part(_) => return Err(PART_IS_PLANNED_WHOLE),
        })
    }
}

impl<C: DenseBlockScalar> ContractStages<'_, C> {
    fn core_order<T>(&self, lhs: T, rhs: T) -> (T, T) {
        if self.swapped {
            (rhs, lhs)
        } else {
            (lhs, rhs)
        }
    }

    /// The output transform, the core destination's layout it reads, and
    /// whether alpha rides it (CopyC) rather than the core GEMMs.
    #[doc(hidden)]
    pub fn output(&self) -> Option<(&TreeTransformStructure<C>, Layout<'_>, bool)> {
        self.output
            .map(|(transform, alpha, _)| (transform, self.core_dst, alpha))
    }

    /// The core plan and the canonical regions of its destination, left and
    /// right operand, in the plan's operand order.
    #[cfg(test)]
    pub(crate) fn plan_sides(
        &self,
    ) -> (
        &Arc<FusionBlockContractPlan<C>>,
        [&Arc<[CoupledSectorRegion]>; 3],
    ) {
        let (left, right) = self.core_order(&self.lhs.core_regions, &self.rhs.core_regions);
        (self.plan, [&self.core_dst_regions, left, right])
    }

    /// The canonical coupled-sector regions of the core destination.
    #[doc(hidden)]
    pub fn core_regions(&self) -> &Arc<[CoupledSectorRegion]> {
        &self.core_dst_regions
    }

    /// The canonical coupled-sector regions of the stored lhs and rhs
    /// payloads, caller order.
    #[doc(hidden)]
    pub fn payload_regions(&self) -> [&Arc<[CoupledSectorRegion]>; 2] {
        [&self.lhs.payload_regions, &self.rhs.payload_regions]
    }

    /// The device of every core-destination and core-operand region, given
    /// the stored operands' per-region devices `lhs` and `rhs`.
    ///
    /// Each job runs where its larger operand region lies (elements; a tie
    /// goes to `lhs`), a borrowed region where it is stored and a copied
    /// one where most of its source elements are ([`follow_data`] over the
    /// source transform's cached [`tree_transform_contributions`]).
    /// `destination`
    /// forces every core-destination region's device instead: the
    /// destination's own residency when the core writes it (no output
    /// transform). A destination region no job writes lies on
    /// `destination`, else on `lhs`'s first region's device (the Host for
    /// none); a copied operand region no job reads stays where its sources
    /// are. Each job's regions are looked up once, here, and kept in
    /// [`CoreSites::jobs`] for [`Self::restrict`]. O(R·D + J log R + P) for
    /// `R` regions, `D` devices, `J` jobs and `P` cached contribution pairs
    /// (a cold table walks the transform's entries once).
    ///
    /// # Errors
    ///
    /// `InvalidArgument` for a non-canonical layout, a device list without
    /// one entry per region, or forced sites on a route with an output
    /// transform; the errors of [`FusionBlockContractPlan::job_regions`] and
    /// [`tree_transform_contributions`].
    #[doc(hidden)]
    pub fn core_sites(
        &self,
        lhs: &[Device],
        rhs: &[Device],
        destination: Option<&[Device]>,
    ) -> Result<CoreSites, OperationError> {
        let dst_regions = &self.core_dst_regions;
        let candidates = |operand: &Operand<'_, C>,
                          stored: &[Device]|
         -> Result<Box<[Device]>, OperationError> {
            match operand.source {
                None => {
                    one_device_per_region(stored, &operand.core_regions)?;
                    Ok(stored.into())
                }
                Some((transform, _)) => {
                    one_device_per_region(stored, &operand.payload_regions)?;
                    let table =
                        tree_transform_contributions(transform, operand.core.1, operand.payload.1)?;
                    Ok(follow_data(
                        operand.core_regions.len(),
                        stored,
                        table.iter(),
                    ))
                }
            }
        };
        let lhs_candidates = candidates(&self.lhs, lhs)?;
        let rhs_candidates = candidates(&self.rhs, rhs)?;
        if let Some(destination) = destination {
            if self.output.is_some() {
                return Err(OperationError::InvalidArgument {
                    message: "forced core sites need a core that writes the destination",
                });
            }
            one_device_per_region(destination, dst_regions)?;
        }
        let fallback = lhs.first().copied().unwrap_or(Device::Host);
        let mut sites = CoreSites {
            destination: destination.map_or_else(
                || vec![fallback; dst_regions.len()].into_boxed_slice(),
                Into::into,
            ),
            lhs: lhs_candidates.clone(),
            rhs: rhs_candidates.clone(),
            jobs: Box::default(),
        };
        let (left, right) = self.core_order(&self.lhs.core_regions, &self.rhs.core_regions);
        let jobs = self.plan.job_regions(dst_regions, left, right)?;
        for job in &jobs {
            let ((lhs_region, lhs_len), (rhs_region, rhs_len)) =
                self.core_order((job.lhs, job.lhs_len), (job.rhs, job.rhs_len));
            let lhs_site = lhs_region.map(|region| lhs_candidates[region]);
            let rhs_site = rhs_region.map(|region| rhs_candidates[region]);
            let site = match (destination, lhs_site, rhs_site) {
                (Some(destination), _, _) => destination[job.dst],
                (None, Some(lhs), Some(rhs)) => {
                    if rhs_len > lhs_len {
                        rhs
                    } else {
                        lhs
                    }
                }
                (None, Some(site), None) | (None, None, Some(site)) => site,
                (None, None, None) => fallback,
            };
            sites.destination[job.dst] = site;
            for (operand, region, devices) in [
                (&self.lhs, lhs_region, &mut sites.lhs),
                (&self.rhs, rhs_region, &mut sites.rhs),
            ] {
                if let (Some(_), Some(region)) = (operand.source, region) {
                    devices[region] = site;
                }
            }
        }
        sites.jobs = jobs.into_boxed_slice();
        Ok(sites)
    }

    /// The route's sources and core restricted to `device` under `sites`
    /// ([`Self::core_sites`] of the same `lhs` and `rhs` stored devices,
    /// whose job regions it reuses), and the buffer each operand is read
    /// from there.
    ///
    /// A copied operand's source transform is restricted to the regions its
    /// jobs on `device` read ([`tree_transform_subset`], cached with its
    /// parent) and the call's θ list rebased onto that part, whose layout is
    /// the core plan's operand side. A borrowed operand is read in its local
    /// part when that holds every region `device`'s jobs read, else in a
    /// view of exactly those regions. The core plan is restricted to the
    /// destination regions on `device`
    /// ([`FusionBlockContractPlan::restrict`]); when each of the three
    /// buffers (core destination, both core operands) is the whole payload
    /// at canonical offsets (a resident part or a staged view), the
    /// restriction is the parent plan itself, shared, not rebuilt.
    /// `output`, the caller's
    /// restriction of the output transform to `device` (destination regions
    /// there, source the core at `sites.destination`), folds the output stage
    /// into the part: the core then writes the executor's kept scratch and
    /// the output transform writes the caller's buffer, as on one device.
    /// Nothing is staged or replayed. O(R + J) plus the subsets' lookups.
    ///
    /// # Errors
    ///
    /// `InvalidArgument` for a non-canonical layout, a device list without
    /// one entry per region, or an `output` on a route without an output
    /// transform or reading beyond `device`'s core part; the errors of
    /// [`tree_transform_subset`] and [`FusionBlockContractPlan::restrict`].
    #[doc(hidden)]
    pub fn restrict(
        &self,
        sites: &CoreSites,
        lhs: &[Device],
        rhs: &[Device],
        device: Device,
        output: Option<Arc<TreeTransformSubset<C>>>,
    ) -> Result<PartRoute<C>, OperationError> {
        let output = match (output, self.output) {
            (None, _) => None,
            (Some(subset), Some((_, alpha, nout)))
                if matches!(subset.source(), SubsetSource::Part) =>
            {
                Some(PartOutput {
                    subset,
                    core: Arc::clone(self.core_dst.0),
                    nout,
                    alpha,
                })
            }
            (Some(_), _) => {
                return Err(OperationError::InvalidArgument {
                    message:
                        "a part's output stage needs an output transform reading its core part",
                })
            }
        };
        let dst_regions = &self.core_dst_regions;
        let (lhs_regions, rhs_regions) = (&self.lhs.core_regions, &self.rhs.core_regions);
        one_device_per_region(&sites.destination, dst_regions)?;
        one_device_per_region(&sites.lhs, lhs_regions)?;
        one_device_per_region(&sites.rhs, rhs_regions)?;
        let (dst_starts, dst_len) = part_starts(dst_regions, &sites.destination, device);

        // The operand regions `device`'s jobs read, caller order.
        let mut lhs_read = vec![false; lhs_regions.len()];
        let mut rhs_read = vec![false; rhs_regions.len()];
        for job in &*sites.jobs {
            if dst_starts.get(job.dst).copied().flatten().is_none() {
                continue;
            }
            let (lhs_region, rhs_region) = self.core_order(job.lhs, job.rhs);
            for (read, region) in [(&mut lhs_read, lhs_region), (&mut rhs_read, rhs_region)] {
                if let Some(region) = region {
                    read[region] = true;
                }
            }
        }

        let lhs_side = side(&self.lhs, lhs_regions, &sites.lhs, lhs, &lhs_read, device)?;
        let rhs_side = side(&self.rhs, rhs_regions, &sites.rhs, rhs, &rhs_read, device)?;
        let (left, right) = self.core_order(&lhs_side, &rhs_side);
        let sides = [
            (&dst_regions[..], &dst_starts[..], dst_len),
            (left.regions, &left.starts[..], left.len),
            (right.regions, &right.starts[..], right.len),
        ];
        // Three buffers that are each the whole payload at canonical offsets
        // (a resident part or a staged view) are the parent plan's buffers:
        // its jobs, offsets, inactive regions and lengths are the
        // restriction's, and keep the parent's job order and GEMM runs.
        let whole = sides
            .iter()
            .zip(self.plan.member_lens())
            .all(|(&(regions, starts, len), plan_len)| canonical(regions, starts, len, plan_len));
        let plan = if whole {
            Arc::clone(self.plan)
        } else {
            let [dst, left, right] = sides;
            Arc::new(self.plan.restrict(&sites.jobs, dst, left, right)?)
        };
        Ok(PartRoute {
            resolution: StorageContractResolution::new(ContractRoute::Part(Box::new(RoutePart {
                plan,
                swapped: self.swapped,
                lhs_core: Arc::clone(self.lhs.core.0),
                rhs_core: Arc::clone(self.rhs.core.0),
                lhs_source: lhs_side.source,
                rhs_source: rhs_side.source,
                output,
            }))),
            lhs: lhs_side.read,
            rhs: rhs_side.read,
        })
    }
}

/// Whether a buffer of `len` elements holding each region at `starts` is
/// the whole payload of `whole_len` elements: every region held at its
/// canonical offset. O(R).
fn canonical(
    regions: &[CoupledSectorRegion],
    starts: &[Option<usize>],
    len: usize,
    whole_len: usize,
) -> bool {
    len == whole_len
        && regions
            .iter()
            .zip(starts)
            .all(|(region, &start)| start == Some(region.range().start))
}

/// One operand's buffer on a device: the core plan's side over it, where
/// it is read from, and its restricted source transform, if copied.
struct Side<'r, C> {
    regions: &'r [CoupledSectorRegion],
    starts: Vec<Option<usize>>,
    len: usize,
    read: SubsetSource,
    source: Option<PartSource<C>>,
}

/// One operand's buffer on `device` as the core plan's side, and its
/// restricted source transform when it is copied.
fn side<'r, C: DenseBlockScalar>(
    operand: &Operand<'_, C>,
    core: &'r [CoupledSectorRegion],
    sites: &[Device],
    stored: &[Device],
    read: &[bool],
    device: Device,
) -> Result<Side<'r, C>, OperationError> {
    if let Some((transform, scales)) = operand.source {
        let subset = tree_transform_subset(
            transform,
            RegionDevices {
                nout: operand.core.1,
                devices: sites,
            },
            RegionDevices {
                nout: operand.payload.1,
                devices: stored,
            },
            device,
        )?;
        let mut rebased = Vec::new();
        subset.destination_scales(scales, &mut rebased);
        let (starts, len) = part_starts(core, sites, device);
        return Ok(Side {
            regions: core,
            starts,
            len,
            read: subset.source().clone(),
            source: Some(PartSource {
                subset,
                scales: rebased.into_boxed_slice(),
            }),
        });
    }
    one_device_per_region(stored, core)?;
    let local = read
        .iter()
        .zip(stored)
        .all(|(&read, &at)| !read || at == device);
    if local {
        let (starts, len) = part_starts(core, stored, device);
        return Ok(Side {
            regions: core,
            starts,
            len,
            read: SubsetSource::Part,
            source: None,
        });
    }
    let mut starts = vec![None; core.len()];
    let mut view = Vec::new();
    let mut len = 0usize;
    for (region, _) in read.iter().enumerate().filter(|(_, &read)| read) {
        starts[region] = Some(len);
        view.push((region, len));
        len = len
            .checked_add(core[region].range().len())
            .ok_or(OperationError::ElementCountOverflow)?;
    }
    Ok(Side {
        regions: core,
        starts,
        len,
        read: SubsetSource::View {
            regions: view.into_boxed_slice(),
            len,
        },
        source: None,
    })
}
