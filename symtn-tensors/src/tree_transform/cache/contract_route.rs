//! Resolved multiplicity-free contraction routes
//! ([`StorageContractResolution`]), kept in the completed-transformer cache
//! as data derived from its entries: a route is assembled only from
//! resident transformers, canonical structures and the core plan those
//! structures fix, so it is charged to that cache's byte budget and cleared,
//! bounded and reported with it.
//!
//! Reference: TensorKit 0.17.0 (cfaa073) re-derives the route of every
//! `tensorcontract!` (`blas_contract!`, `tensoroperations.jl:383-452`) and
//! memoizes only its structural pieces (`treetransposer`, `:175`); QSpace
//! dd2cc7e recomputes its contraction pattern per call
//! (`QSpace::contract`, `QSpace.cc:4141`). Neither keeps the assembled
//! route. Why symtn does: assembling one is O(coupled blocks) with
//! allocations (core geometry, a fresh plan and artifact), repeated on every
//! warm call of the same contraction, while the pieces are already resident.
//!
//! The key is complete: the staging and the planner read only the rule (its
//! identity fixes every F/R/dimension/twist value, fermionic twists
//! included), the two operand spaces, each operand's orientation (a lazy
//! adjoint is read through its parent), the axes, the output's codomain
//! rank and the coefficient type. The request kind is keyed too: a
//! composition and the contraction over the same legs differ by the
//! supertrace twist and the candidate walk ([`ContractKind`]), so neither
//! may answer the other. A composition keys no axes: `mul!`'s are A's domain
//! against B's codomain in order with the identity output, fixed by the
//! sides' `nout`, `nin` and orientation. The layout authority only selects
//! how a derived space is checked, and the staging that published the route
//! passed that check. No engine input reaches the route: the device and
//! Host executors replay the same resolution.
//!
//! The destination space is therefore a function of the key, not a part of
//! it: the entry holds it, so a call without a destination takes it from
//! there and a call with one compares its own. A content id fixes its whole
//! HomSpace, although a leg sector that fuses into no block leaves no trace
//! in the blocks: a content is built for one entry of the complete-structure
//! cache, whose key is the rule and the HomSpace with every sector,
//! degeneracy and dual flag, and its id is never reused. That holds for
//! canonical contents (ones such an entry holds or held), so only they are
//! keyed and published, as for every entry of this cache.
//!
//! Unlike a transformer core, a route is not structure-free: its plans,
//! spaces and transformers hold their structures. So it is published only
//! when every transformer it replays is itself resident (as the subset and
//! contribution entries require of their parent), and it is conservatively
//! charged in full for everything it pins: structures, spaces and
//! transformer cores, though the structure caches and this cache's
//! transformer entries may hold the same values. A route that is stale
//! (its structures rebuilt under new content ids) or oversize is bounded
//! and rejected by that charge like any other entry.

use std::any::TypeId;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use smallvec::SmallVec;
use symtn_core::RuleIdentity;

use super::{completed_transformers, downcast, TransformCacheKey, ENTRY_OVERHEAD_BYTES};
use crate::contract::ContractKind;
use crate::{DenseBlockScalar, StorageContractResolution, ValidatedDynamicFusionLayout};

/// One operand of a keyed contraction:
/// `[content id, nout, nin, orientation]` (orientation 1 for a lazy
/// adjoint read through its parent's storage).
pub(crate) type RouteSide = [usize; 4];

/// The owned key of one resolved contraction route.
#[derive(Clone, Debug)]
pub(crate) struct ContractRouteKey {
    rule: RuleIdentity,
    coefficient: TypeId,
    kind: ContractKind,
    sides: [RouteSide; 2],
    /// Codomain rank of the output; 0 for a composition, whose sides fix it.
    codomain_rank: usize,
    /// `lhs contracting ++ rhs contracting ++ output` axes.
    axes: Box<[usize]>,
    contracting: usize,
}

/// What equality and hashing read, borrowed: the owned key and the probe
/// reduce to it, so their hashes agree by construction.
#[derive(Eq, Hash, PartialEq)]
struct ContractRouteParts<'a> {
    rule: &'a RuleIdentity,
    coefficient: TypeId,
    kind: ContractKind,
    sides: [RouteSide; 2],
    codomain_rank: usize,
    lhs_axes: &'a [usize],
    rhs_axes: &'a [usize],
    output_axes: &'a [usize],
}

impl ContractRouteKey {
    fn parts(&self) -> ContractRouteParts<'_> {
        let (lhs_axes, rest) = self.axes.split_at(self.contracting);
        let (rhs_axes, output_axes) = rest.split_at(self.contracting);
        ContractRouteParts {
            rule: &self.rule,
            coefficient: self.coefficient,
            kind: self.kind,
            sides: self.sides,
            codomain_rank: self.codomain_rank,
            lhs_axes,
            rhs_axes,
            output_axes,
        }
    }

    fn charged_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
            .saturating_add(self.rule.charged_retained_bytes())
            .saturating_add(
                self.axes
                    .len()
                    .saturating_mul(core::mem::size_of::<usize>()),
            )
    }
}

impl PartialEq for ContractRouteKey {
    fn eq(&self, other: &Self) -> bool {
        self.parts() == other.parts()
    }
}

impl Eq for ContractRouteKey {}

impl Hash for ContractRouteKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.parts().hash(state);
    }
}

/// What a key resolves to: the route and the space it writes.
#[derive(Debug)]
pub(crate) struct ResidentContraction<C> {
    pub(crate) destination: ValidatedDynamicFusionLayout,
    pub(crate) resolution: StorageContractResolution<C>,
}

impl<C: DenseBlockScalar> ResidentContraction<C> {
    /// The route's charge and the destination's HomSpace: the route already
    /// charges the destination structure, and the key the rule.
    pub(crate) fn charged_bytes(&self) -> usize {
        core::mem::size_of::<ValidatedDynamicFusionLayout>()
            .saturating_add(self.destination.homspace().charged_retained_bytes())
            .saturating_add(self.resolution.charged_bytes())
    }
}

/// The borrowed key of one contraction request, read before staging.
pub(crate) struct ContractRouteProbe<'a> {
    rule: &'a RuleIdentity,
    kind: ContractKind,
    sides: [RouteSide; 2],
    codomain_rank: usize,
    lhs_axes: &'a [usize],
    rhs_axes: &'a [usize],
    output_axes: SmallVec<[usize; 16]>,
    /// The reset epoch read before the probe, so before the build a miss
    /// starts.
    epoch: usize,
}

impl<'a> ContractRouteProbe<'a> {
    /// `sides` is `[lhs, rhs]`, both of canonical structures.
    pub(crate) fn new(
        rule: &'a RuleIdentity,
        kind: ContractKind,
        sides: [RouteSide; 2],
        codomain_rank: usize,
        (lhs_axes, rhs_axes, output_axes): (&'a [usize], &'a [usize], SmallVec<[usize; 16]>),
    ) -> Self {
        Self {
            rule,
            kind,
            sides,
            codomain_rank,
            lhs_axes,
            rhs_axes,
            output_axes,
            epoch: symtn_core::core_reset_epoch(),
        }
    }

    fn parts<C: 'static>(&self) -> ContractRouteParts<'_> {
        ContractRouteParts {
            rule: self.rule,
            coefficient: TypeId::of::<C>(),
            kind: self.kind,
            sides: self.sides,
            codomain_rank: self.codomain_rank,
            lhs_axes: self.lhs_axes,
            rhs_axes: self.rhs_axes,
            output_axes: &self.output_axes,
        }
    }

    /// The resident route of this request and its destination.
    pub(crate) fn lookup<C>(&self) -> Option<Arc<ResidentContraction<C>>>
    where
        C: DenseBlockScalar,
    {
        let entry = completed_transformers().get(&RouteProbe(self.parts::<C>()))?;
        #[cfg(test)]
        crate::probe::hit(crate::probe::Event::ContractRouteHit);
        Some(downcast::<ResidentContraction<C>>(entry))
    }

    /// Publishes `resolution`, planned into `destination`, as this request's
    /// route, unless `destination` is call-local or a cache reset straddled
    /// the build.
    pub(crate) fn publish<C>(
        &self,
        destination: ValidatedDynamicFusionLayout,
        resolution: &StorageContractResolution<C>,
    ) where
        C: DenseBlockScalar,
    {
        // A route keeps its transformers alive: one the cache refused (too
        // large, or built across a reset) must not be held by the cache past
        // its own bound, as the subset and contribution entries require too.
        // Multiplicity-free routes live only here; the only route held
        // elsewhere is a recorded checked Generic contraction's, bounded by
        // the lifetime of the recording that holds it.
        if !destination.is_canonical() || !resolution.transformers_cached() {
            return;
        }
        let axes: Box<[usize]> = self
            .lhs_axes
            .iter()
            .chain(self.rhs_axes)
            .chain(self.output_axes.iter())
            .copied()
            .collect();
        let key = ContractRouteKey {
            rule: self.rule.clone(),
            coefficient: TypeId::of::<C>(),
            kind: self.kind,
            sides: self.sides,
            codomain_rank: self.codomain_rank,
            axes,
            contracting: self.lhs_axes.len(),
        };
        let entry = ResidentContraction {
            destination,
            resolution: resolution.clone(),
        };
        let bytes = key
            .charged_bytes()
            .saturating_add(ENTRY_OVERHEAD_BYTES)
            .saturating_add(entry.charged_bytes()) as u64;
        let _ = completed_transformers().publish(
            &TransformCacheKey::ContractRoute(key),
            Arc::new(entry),
            bytes,
            self.epoch,
        );
    }
}

struct RouteProbe<'a>(ContractRouteParts<'a>);

impl Hash for RouteProbe<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

impl symtn_core::StructureCacheEquivalent<TransformCacheKey> for RouteProbe<'_> {
    fn equivalent(&self, key: &TransformCacheKey) -> bool {
        matches!(key, TransformCacheKey::ContractRoute(key) if key.parts() == self.0)
    }
}
