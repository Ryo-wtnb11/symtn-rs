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
//! The key is complete: the planner reads only the rule (its identity fixes
//! every F/R/dimension/twist value, fermionic twists included), the three
//! storage structures (content ids, never reused, fix every tree with its
//! dual flags, shape, stride and offset), each split, each operand's
//! orientation (a lazy adjoint is read through its parent), the axes and
//! the coefficient type. The request kind is keyed too: a composition and
//! the contraction over the same legs differ by the supertrace twist and
//! the candidate walk ([`ContractKind`]), so neither may answer the other.
//! A composition keys no axes: `mul!`'s are A's domain against B's codomain
//! in order with the identity output, fixed by the sides' `nout`, `nin` and
//! orientation. The layout authority only selects how a derived
//! space is checked; every leg such a space carries is a leg of the staged
//! destination, which staging checks on every call. No engine input reaches
//! the route: the device and Host executors replay the same resolution.
//! Only keys whose three structures are canonical are published, as for
//! every entry of this cache.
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
use crate::{DenseBlockScalar, StorageContractResolution};

/// One operand or destination of a keyed contraction:
/// `[content id, nout, nin, orientation]` (orientation 1 for a lazy
/// adjoint read through its parent's storage).
pub(crate) type RouteSide = [usize; 4];

/// The owned key of one resolved contraction route.
#[derive(Clone, Debug)]
pub(crate) struct ContractRouteKey {
    rule: RuleIdentity,
    coefficient: TypeId,
    kind: ContractKind,
    sides: [RouteSide; 3],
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
    sides: [RouteSide; 3],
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

/// The borrowed key of one contraction request, read before planning.
pub(crate) struct ContractRouteProbe<'a> {
    rule: &'a RuleIdentity,
    kind: ContractKind,
    sides: [RouteSide; 3],
    lhs_axes: &'a [usize],
    rhs_axes: &'a [usize],
    output_axes: SmallVec<[usize; 16]>,
    /// Every keyed structure is canonical (see [`super::publishable`]).
    publishable: bool,
    /// The reset epoch read before the probe.
    epoch: usize,
}

impl<'a> ContractRouteProbe<'a> {
    /// `sides` is `[lhs, rhs, dst]`; `publishable` whether all three
    /// structures are canonical.
    pub(crate) fn new(
        rule: &'a RuleIdentity,
        kind: ContractKind,
        sides: [RouteSide; 3],
        (lhs_axes, rhs_axes, output_axes): (&'a [usize], &'a [usize], SmallVec<[usize; 16]>),
        publishable: bool,
    ) -> Self {
        Self {
            rule,
            kind,
            sides,
            lhs_axes,
            rhs_axes,
            output_axes,
            publishable,
            epoch: symtn_core::core_reset_epoch(),
        }
    }

    /// This probe for a route built since reset epoch `epoch` (read before
    /// the build), so a build that straddles a reset stays unpublished.
    pub(crate) fn since(mut self, epoch: usize) -> Self {
        self.epoch = epoch;
        self
    }

    fn parts<C: 'static>(&self) -> ContractRouteParts<'_> {
        ContractRouteParts {
            rule: self.rule,
            coefficient: TypeId::of::<C>(),
            kind: self.kind,
            sides: self.sides,
            lhs_axes: self.lhs_axes,
            rhs_axes: self.rhs_axes,
            output_axes: &self.output_axes,
        }
    }

    /// The resident route of this request.
    pub(crate) fn lookup<C>(&self) -> Option<StorageContractResolution<C>>
    where
        C: DenseBlockScalar,
    {
        let entry = completed_transformers().get(&RouteProbe(self.parts::<C>()))?;
        #[cfg(test)]
        crate::probe::hit(crate::probe::Event::ContractRouteHit);
        Some(
            downcast::<StorageContractResolution<C>>(entry)
                .as_ref()
                .clone(),
        )
    }

    /// Publishes `resolution` as this request's route, unless a structure
    /// is call-local or a cache reset straddled the build.
    pub(crate) fn publish<C>(&self, resolution: &StorageContractResolution<C>)
    where
        C: DenseBlockScalar,
    {
        // A route keeps its transformers alive: one the cache refused (too
        // large, or built across a reset) must not be held by the cache past
        // its own bound, as the subset and contribution entries require too.
        // Multiplicity-free routes live only here; the only route held
        // elsewhere is a recorded checked Generic contraction's, bounded by
        // the lifetime of the recording that holds it.
        if !self.publishable || !resolution.transformers_cached() {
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
            axes,
            contracting: self.lhs_axes.len(),
        };
        let bytes = key
            .charged_bytes()
            .saturating_add(ENTRY_OVERHEAD_BYTES)
            .saturating_add(resolution.charged_bytes()) as u64;
        let _ = completed_transformers().publish(
            &TransformCacheKey::ContractRoute(key),
            Arc::new(resolution.clone()),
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
