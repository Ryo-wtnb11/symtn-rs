use core::{alloc::Layout, any::TypeId};
use std::sync::{Arc, Weak};

use symtn_core::{BlockStructure, Placement};

use crate::{task_view::TreeTransformTaskView, OperationError};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ContextIdentity(pub(crate) u64);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct StorageDomain(pub(crate) u64);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct AllocationIdentity(pub(crate) u64);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum StorageRegion {
    Empty,
    Bytes {
        domain: StorageDomain,
        allocation: AllocationIdentity,
        start: usize,
        len: usize,
    },
}

/// Immutable post-preparation storage facts for one synchronous operation.
///
/// A nonempty handle must report a checked byte region covering every byte
/// reachable through its usable capacity. All wrappers of one root allocation
/// must share `(domain, allocation)`, whose identity cannot be reused while a
/// snapshot is live. Region, placement, and context must remain stable through
/// the executor's final completion fence. Adapters unable to prove this
/// provenance are unsupported and must fail before submission.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct StorageSnapshot {
    pub(crate) active_len: usize,
    pub(crate) usable_capacity: usize,
    pub(crate) placement: Placement,
    pub(crate) context: ContextIdentity,
    pub(crate) region: StorageRegion,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ExecutorSnapshot {
    pub(crate) placement: Placement,
    pub(crate) context: ContextIdentity,
    pub(crate) supports_strided: bool,
    pub(crate) supports_matrix: bool,
    pub(crate) scalar: TypeId,
    /// How many workers need their own host fused-index scratch row.
    ///
    /// Executor-declared, because it is a fact about the executor rather than
    /// about the task: host replay sizes one row per worker, while a device
    /// executor reads the structure's baked fused layout and declares `0`. A
    /// zero here means the workspace owes no fused-index buffer at all, which
    /// is what keeps [`admit_prepared`] from demanding a Host allocation of an
    /// executor that never touches host memory.
    pub(crate) fused_index_workers: usize,
}

/// Checked arithmetic result of [`admit_task`]. Private fields prevent later
/// operation adapters from weakening [`admit_prepared`] with a forged scratch
/// length.
pub(crate) struct AdmissionRequirements {
    fused_index_len: usize,
}

impl AdmissionRequirements {
    #[cfg(test)]
    pub(crate) fn fused_index_len(&self) -> usize {
        self.fused_index_len
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CoefficientReadiness {
    pub(crate) structure_and_layout: Weak<()>,
    pub(crate) scalar: TypeId,
    pub(crate) context: ContextIdentity,
}

#[derive(Clone, Debug)]
pub(crate) struct WorkspaceSnapshot {
    pub(crate) packed_source: StorageSnapshot,
    pub(crate) packed_destination: StorageSnapshot,
    pub(crate) converted_coefficients: StorageSnapshot,
    pub(crate) fused_index_capacity: usize,
    pub(crate) fused_index_placement: Placement,
    pub(crate) coefficient_readiness: Option<CoefficientReadiness>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum TreeTransformAdmissionError {
    Structure(&'static str),
    Length { expected: usize, actual: usize },
    ArithmeticOverflow,
    Placement(&'static str),
    Context(&'static str),
    Capability(&'static str),
    InvalidRegion(&'static str),
    Aliasing,
    WorkspaceCapacity(&'static str),
    CoefficientReadiness,
    Task(OperationError),
}

/// Failures the Host replay also detects keep the Host's typed category:
/// `validate_structures_and_lengths` reports `StructureMismatch` and
/// `ElementCountMismatch`, and `validate_workspace_requirements` /
/// `checked_fused_index_len` report `ElementCountOverflow`. Only the
/// placement, context, capability, region, aliasing, workspace and readiness
/// verdicts are opaque-executor-only and have no Host category to keep.
/// Design record: `docs/backend_policy.md#device-validation`.
impl From<TreeTransformAdmissionError> for OperationError {
    fn from(error: TreeTransformAdmissionError) -> Self {
        let message = match error {
            TreeTransformAdmissionError::Structure(tensor) => {
                return OperationError::StructureMismatch { tensor }
            }
            TreeTransformAdmissionError::Length { expected, actual } => {
                return OperationError::ElementCountMismatch { expected, actual }
            }
            TreeTransformAdmissionError::ArithmeticOverflow => {
                return OperationError::ElementCountOverflow
            }
            TreeTransformAdmissionError::Task(error) => return error,
            TreeTransformAdmissionError::Placement(_) => {
                "tree transform placement admission failed"
            }
            TreeTransformAdmissionError::Context(_) => "tree transform context admission failed",
            TreeTransformAdmissionError::Capability(_) => {
                "tree transform capability admission failed"
            }
            TreeTransformAdmissionError::InvalidRegion(_) => {
                "tree transform storage region admission failed"
            }
            TreeTransformAdmissionError::Aliasing => "tree transform storage regions overlap",
            TreeTransformAdmissionError::WorkspaceCapacity(_) => {
                "tree transform workspace capacity admission failed"
            }
            TreeTransformAdmissionError::CoefficientReadiness => {
                "tree transform coefficient readiness admission failed"
            }
        };
        OperationError::InvalidArgument { message }
    }
}

/// Admits a task before anything is prepared for it.
pub(crate) fn admit_task<D: 'static, C: Copy>(
    task: TreeTransformTaskView<'_, C>,
    dst_structure: &Arc<BlockStructure>,
    src_structure: &Arc<BlockStructure>,
    dst: StorageSnapshot,
    src: StorageSnapshot,
    executor: ExecutorSnapshot,
) -> Result<AdmissionRequirements, TreeTransformAdmissionError> {
    // Order: completed structure and checked arithmetic, exact lengths,
    // then executor-local placement, context, and finite capabilities.
    task.validate_structures(dst_structure, src_structure)
        .map_err(map_task_error)?;
    let requirements = task.workspace_requirements();
    for len in [
        requirements.packed_source_len,
        requirements.packed_destination_len,
        requirements.converted_coefficient_len,
    ] {
        Layout::array::<D>(len).map_err(|_| TreeTransformAdmissionError::ArithmeticOverflow)?;
    }
    let fused_index_len = executor
        .fused_index_workers
        .checked_mul(requirements.fused_index_len_per_worker)
        .ok_or(TreeTransformAdmissionError::ArithmeticOverflow)?;
    Layout::array::<usize>(fused_index_len)
        .map_err(|_| TreeTransformAdmissionError::ArithmeticOverflow)?;
    task.validate_lengths(dst.active_len, src.active_len)
        .map_err(map_task_error)?;
    for (name, storage) in [("destination", dst), ("source", src)] {
        if storage.placement != executor.placement {
            return Err(TreeTransformAdmissionError::Placement(name));
        }
        if storage.context != executor.context {
            return Err(TreeTransformAdmissionError::Context(name));
        }
    }
    if !executor.supports_strided {
        return Err(TreeTransformAdmissionError::Capability("strided"));
    }
    if !task.recoupling_plan().is_empty() && !executor.supports_matrix {
        return Err(TreeTransformAdmissionError::Capability("matrix"));
    }
    if executor.scalar != TypeId::of::<D>() {
        return Err(TreeTransformAdmissionError::Capability("scalar"));
    }
    Ok(AdmissionRequirements { fused_index_len })
}

/// Admits the storage and workspace prepared for an admitted task, before the
/// first submission.
///
/// `packed` is the `(source, destination)` pack/scatter workspace the
/// executor's lowering of `task` reads and writes: the task's own
/// requirement when every recoupling block is packed, as the Host replay
/// packs them, and only the packed blocks' columns for a lowering that
/// recouples some blocks in place.
///
/// Why the executor states it rather than [`admit_task`] deriving it from the
/// task: the packed subset is the lowering's own route decision, which the
/// task does not know. It cannot weaken a bound the lowering relies on: the
/// lowering addresses no workspace element beyond it (the CUDA launch checks
/// the move table's workspace bounds against the buffers again).
#[allow(clippy::too_many_arguments)]
pub(crate) fn admit_prepared<D: 'static, C: Copy>(
    task: TreeTransformTaskView<'_, C>,
    dst: StorageSnapshot,
    src: StorageSnapshot,
    workspace: &WorkspaceSnapshot,
    executor: ExecutorSnapshot,
    admission: &AdmissionRequirements,
    packed: (usize, usize),
) -> Result<(), TreeTransformAdmissionError> {
    let requirements = task.workspace_requirements();
    // Order: immutable provenance, aliasing, workspace facts, then the
    // exact coefficient-readiness witness.
    validate_region::<D>("destination", dst)?;
    validate_region::<D>("source", src)?;
    let workspace_slots = [
        ("packed source", workspace.packed_source, packed.0),
        ("packed destination", workspace.packed_destination, packed.1),
        (
            "converted coefficients",
            workspace.converted_coefficients,
            requirements.converted_coefficient_len,
        ),
    ];
    for (name, storage, _) in workspace_slots {
        validate_region::<D>(name, storage)?;
    }
    let regions = [
        (dst.region, true),
        (src.region, false),
        (workspace.packed_source.region, true),
        (workspace.packed_destination.region, true),
        (workspace.converted_coefficients.region, false),
    ];
    for left in 0..regions.len() {
        for right in left + 1..regions.len() {
            if (regions[left].1 || regions[right].1) && overlaps(regions[left].0, regions[right].0)?
            {
                return Err(TreeTransformAdmissionError::Aliasing);
            }
        }
    }
    for (name, storage, required) in workspace_slots {
        if storage.placement != executor.placement {
            return Err(TreeTransformAdmissionError::Placement(name));
        }
        if storage.context != executor.context {
            return Err(TreeTransformAdmissionError::Context(name));
        }
        if storage.usable_capacity < required {
            return Err(TreeTransformAdmissionError::WorkspaceCapacity(name));
        }
    }
    // Only an executor that asked for fused-index rows owes a host buffer.
    if admission.fused_index_len != 0 && workspace.fused_index_placement != Placement::Host {
        return Err(TreeTransformAdmissionError::Placement("fused indices"));
    }
    if workspace.fused_index_capacity < admission.fused_index_len {
        return Err(TreeTransformAdmissionError::WorkspaceCapacity(
            "fused indices",
        ));
    }
    if requirements.converted_coefficient_len != 0 {
        let ready = workspace.coefficient_readiness.as_ref();
        if !ready.is_some_and(|ready| {
            Weak::ptr_eq(&ready.structure_and_layout, &task.admission_identity())
                && ready.scalar == TypeId::of::<D>()
                && ready.context == executor.context
        }) {
            return Err(TreeTransformAdmissionError::CoefficientReadiness);
        }
    }
    Ok(())
}

fn validate_region<D>(
    name: &'static str,
    storage: StorageSnapshot,
) -> Result<(), TreeTransformAdmissionError> {
    if storage.active_len > storage.usable_capacity {
        return Err(TreeTransformAdmissionError::InvalidRegion(name));
    }
    let bytes = Layout::array::<D>(storage.usable_capacity)
        .map_err(|_| TreeTransformAdmissionError::ArithmeticOverflow)?
        .size();
    match storage.region {
        StorageRegion::Empty if storage.usable_capacity == 0 => Ok(()),
        StorageRegion::Empty => Err(TreeTransformAdmissionError::InvalidRegion(name)),
        StorageRegion::Bytes { start, len, .. } => {
            start
                .checked_add(len)
                .ok_or(TreeTransformAdmissionError::InvalidRegion(name))?;
            if len < bytes {
                Err(TreeTransformAdmissionError::InvalidRegion(name))
            } else {
                Ok(())
            }
        }
    }
}

fn overlaps(
    left: StorageRegion,
    right: StorageRegion,
) -> Result<bool, TreeTransformAdmissionError> {
    let (
        StorageRegion::Bytes {
            domain: ld,
            allocation: la,
            start: ls,
            len: ll,
        },
        StorageRegion::Bytes {
            domain: rd,
            allocation: ra,
            start: rs,
            len: rl,
        },
    ) = (left, right)
    else {
        return Ok(false);
    };
    let le = ls
        .checked_add(ll)
        .ok_or(TreeTransformAdmissionError::InvalidRegion("storage"))?;
    let re = rs
        .checked_add(rl)
        .ok_or(TreeTransformAdmissionError::InvalidRegion("storage"))?;
    Ok(ld == rd && la == ra && ls < re && rs < le)
}

fn map_task_error(error: OperationError) -> TreeTransformAdmissionError {
    match error {
        OperationError::StructureMismatch { tensor } => {
            TreeTransformAdmissionError::Structure(tensor)
        }
        OperationError::ElementCountMismatch { expected, actual } => {
            TreeTransformAdmissionError::Length { expected, actual }
        }
        OperationError::ElementCountOverflow => TreeTransformAdmissionError::ArithmeticOverflow,
        error => TreeTransformAdmissionError::Task(error),
    }
}

#[cfg(test)]
mod tests;
