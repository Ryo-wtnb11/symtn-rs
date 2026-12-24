//! Execution scratch, movement calibration and eager device state kept in the
//! caller's CPU or CUDA engine between calls.
//!
//! A Host contraction ([`TensorMap::contract`](crate::TensorMap::contract),
//! `contract_into`, `compose`, the planar contractions, every step of a
//! `symtn-network` network, and the contractions of a
//! [`StackedTensorMap`](crate::StackedTensorMap)) takes its execution scratch from the engine it
//! runs on and returns it afterwards: the transformed operands, one core
//! destination (shared by the `copyC` temporary and a `DynamicTree` core), the
//! GEMM job list of the last stacked core, the tree-transform workspaces, the planning scratch and the
//! dense staging, for every payload type the engine has run. A repeated
//! contraction on a warm engine therefore allocates no operand or core
//! scratch, only its owned output.
//! An eager Host tree transform (`permute`, `braid`, `transpose`,
//! `repartition` and their `_into` forms) uses the same retained context, at
//! every engine width, for its staging scratch, pack buffers, converted
//! coefficients, dense staging and movement widths. A repeated transform on a
//! warm engine therefore allocates none of that scratch.
//!
//! A stacked Host eigendecomposition
//! ([`StackedTensorMap::eigh_full`](crate::StackedTensorMap::eigh_full)) keeps
//! the solver's eigenvectors and eigenvalues, one buffer each, in a slot of
//! its own per payload type. Every other factorization builds its scratch per
//! call.
//!
//! Movement width selection keeps its calibration result, including a failed
//! attempt and its retry schedule, in a separate typed slot
//! ([`crate::expert::movement_calibration_status`] reports it). [`trim`]
//! releases both scratch and calibration, so the next eligible movement phase
//! calibrates again.
//!
//! A CUDA engine keeps the device state of its eager operations in two slots:
//!
//! - a cache slot: the prepared tree-transform structures (each structure's
//!   coefficients and recoupling matrices converted to the payload dtype and
//!   uploaded, and its move table per θ list), bounded inside by 16 MiB of
//!   coefficients and tables and 256 structures, the coefficients of stacked
//!   transforms, bounded apart by the same numbers, the core GEMM job tables,
//!   and the scalar operand templates;
//! - a scratch slot: the tree-transform pack/scatter workspaces and the
//!   transformed-operand and core-destination buffers of contractions, a
//!   stack's included: those hold every member.
//!
//! An eager transform or contraction also leases the Host staging context
//! around its device call, the same slot a CPU engine keeps; on a CUDA engine
//! it is kept too, and checked in after the device slots.
//!
//! A repeated eager transform, or contraction of tensors or of stacks, on a
//! warm CUDA engine therefore uploads nothing and allocates only its owned
//! output. A dropped structure's entry is
//! purged on the next miss of that engine; [`crate::cache::clear`] does not
//! reach engines, and [`trim`] releases everything at once.
//!
//! `symtn-network`'s `Network::contract` keeps the idle workspaces of its
//! calls (their step results; for CUDA payloads device buffers, kept in the
//! CUDA engine of their device) in the same store, bounded by its limits
//! alone: [`engine_stats`] counts their bytes, [`trim`] releases them, and
//! dropping the engine frees them. `symtn_network::plan_cache::workspace_stats`
//! reports them alone.
//!
//! This is execution workspace, not semantic cache: it changes cost, never
//! results. It is separate from the process-global structure caches of
//! [`crate::cache`].
//!
//! # Bound
//!
//! Each buffer keeps the largest size it has needed since the last [`trim`].
//! The scratch, movement calibration and device state occupy separate entries of the engine's
//! extension store and are charged against that store's limits (by default 256
//! entries and 64 MiB in all).
//! When a contraction or transform returns, its Host scratch is kept whole
//! if its ledger fits those limits next to every other entry. Otherwise it
//! sheds payload-sized buffers (the transformed operands, the core
//! destination, the stacked job list, the transform packs), largest first, until it fits, and is
//! kept with its structure-derived state (planning scratch, coefficient
//! packs, replay bookkeeping): the next call allocates only the buffers that
//! were shed. Only when the rest alone does not fit is
//! it dropped, and that workload stays correct and cold (it allocates all its
//! scratch on every call). [`engine_stats`] counts every shed and every drop. On a
//! CUDA engine the cache slot is checked in before the scratch slot, so an
//! oversized device scratch sheds its contraction buffers, and is dropped only
//! if the transform workspace alone does not fit, while the prepared
//! structures, coefficients and templates stay warm: a stack larger than the
//! limit allocates its buffers on every call and uploads nothing again. Raise
//! the store's limit to keep them. A warm repeated eager contraction allocates no
//! operand or core scratch **when the engine's retained ledger, including
//! that call's payload type, fits the extension store's limits**.
//!
//! Admission never evicts another owner's entry while the other entries'
//! byte reports stay unchanged during the check-in. A store entry whose
//! report grows later is governed by the store's own least-recently-used
//! eviction, which may evict this scratch.
//!
//! A check-in sheds only its own slot, never another. When eager scratch and
//! network workspaces together exceed the limit, whichever was kept first stays
//! and the other is reallocated on every call: raise the limit for such a
//! workload. A large stacked eigendecomposition can displace contraction
//! scratch in the same way: once its scratch is kept, a contraction that no
//! longer fits sheds its buffers on every call until [`trim`] or a higher
//! limit restores the room.
//!
//! A known larger working set is made eligible by raising the store's byte
//! limit through tenferro's own procedure:
//!
//! ```
//! use std::num::NonZeroUsize;
//! use symtn::CpuEngine;
//! use tenferro_runtime::ExecutionEngine;
//!
//! let mut engine = CpuEngine::serial();
//! let bytes = 256 << 20;
//! let mut store = engine.take_extension_caches();
//! store.set_limits(store.limits().with_max_retained_bytes(NonZeroUsize::new(bytes).unwrap()));
//! engine.restore_extension_caches(store);
//! assert_eq!(symtn::scratch::engine_stats(&mut engine).retained_bytes, 0);
//! ```
//!
//! # Scope
//!
//! The CPU and CUDA engines keep state; on any other engine
//! [`engine_stats`] is all zero and [`trim`] does nothing. A CUDA engine's state
//! (its eager device state and the network workspaces of CUDA-payload calls)
//! lives in that engine alone: two engines on one device never share it, and
//! it is dropped with the engine. A `HeteroEngine` keeps the network
//! workspaces of Host and `Mixed` calls in its CPU engine, an `AdSession`
//! those of tracked calls in its engine. The CUDA engine raises its limit the
//! same way as the CPU engine above. `CpuEngine::reset_buffer_pool` leaves these
//! entries intact; `CpuEngine::clear_runtime_caches` releases the entire
//! extension store, including scratch and calibration. Slot access moves the
//! store out and restores it before entering numerical execution; taking a
//! store that is already lent out violates the engine's borrow contract.

use crate::Engine;

/// What [`engine_stats`] reports for one engine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ScratchStats {
    /// The bytes of scratch, movement calibration and device state the
    /// engine keeps between calls: every kept buffer at capacity, the box
    /// that holds its execution context, the boxes of its later payload-type
    /// lanes, calibration constants, on a CUDA engine the device bytes of its
    /// kept structures, templates and scratch with their host metadata, and
    /// the fixed slots that hold them. A checked-out slot reports only its
    /// fixed allocation; other slots still report their kept values. It is 0
    /// when no slot exists (never created, or [`trim`]med). It is not peak or
    /// in-flight memory.
    pub retained_bytes: usize,
    /// Slot checkouts that found their kept scratch, calibration or device
    /// state gone, so the call built it again: it was dropped at an earlier
    /// check-in, or an enclosing call holds it. One call checks out one slot
    /// per kind of state it uses, so it may count more than once: a movement
    /// region whose calibration does not fit counts 2 cold checkouts and 1
    /// dropped check-in. The first checkout after the engine is built or
    /// [`trim`]med finds nothing kept yet and is not counted.
    pub cold_checkouts: u64,
    /// Check-ins kept only after shedding payload-sized buffers to fit the
    /// store's limits (see [Bound](self#bound)).
    pub shed_checkins: u64,
    /// Check-ins dropped whole because they did not fit the store's limits,
    /// even after shedding. A refusal is counted only when its slot exists or
    /// its empty slot fits: below one slot's fixed size plus the other
    /// entries' bytes, or when the store's entries are all taken by other
    /// owners, every call drops and stays cold while all counts stay zero.
    pub dropped_checkins: u64,
}

/// The engine's retained bytes and the counts of every slot those bytes
/// cover (scratch, movement calibration and device state), summed.
/// The counts start at zero when the engine is built and when it is
/// [`trim`]med, which removes the slots that hold them: they cover the calls
/// since then. All zero on an engine other than the CPU and CUDA engines.
/// Reading them records lookups in the engine store's own hit and miss
/// statistics: one hit per existing slot, and one miss per payload type that
/// has a slot in some engine but none in this one.
///
/// A workload whose working set fits the store reads zero cold checkouts and
/// zero dropped check-ins once warm; nonzero counts mean it pays for
/// rebuilding scratch, and raising the store's byte limit (see
/// [Bound](self#bound)) removes them.
///
/// `&mut` only because the engine's store is reachable solely by moving it
/// out and back.
// Why not `stats`: every facade name has one path, and `cache::stats` reads
// the process-global structure caches, not one engine.
pub fn engine_stats(engine: &mut dyn Engine) -> ScratchStats {
    let (retained_bytes, slots) = symtn_dense::engine_slot::stats(engine);
    ScratchStats {
        retained_bytes,
        cold_checkouts: slots.cold_checkouts,
        shed_checkins: slots.shed_checkins,
        dropped_checkins: slots.dropped_checkins,
    }
}

/// Releases retained scratch, movement calibration and device state with their
/// slots; the next contraction or transform is cold (on a CUDA engine it
/// uploads its coefficients, templates and scratch again) and the next
/// eligible movement phase calibrates again. Resets [`engine_stats`]. Checked-out values are unaffected
/// and return under the store's limits. Does nothing on an engine other than
/// the CPU and CUDA engines.
pub fn trim(engine: &mut dyn Engine) {
    symtn_dense::engine_slot::clear(engine);
}
