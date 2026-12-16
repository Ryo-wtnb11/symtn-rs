use std::hash::Hash;

use symtn_core::{MultiplicityFreeRigidSymbols, RuleIdentity};

pub use symtn_operations::{TreeTransformOperation, TreeTransformOperationKind};

/// Marks a multiplicity-free rule as eligible for keyed tree-transform replay.
///
/// Its key is the rule's canonical identity. Why not permit an independent
/// cache key: `FusionRule::rule_identity` already owns the complete semantic
/// identity contract, and a second value could omit a coefficient determinant.
pub trait TreeTransformRuleCacheKey {
    type Key: 'static + Clone + Eq + Hash + Send + Sync;

    fn tree_transform_rule_cache_key(&self) -> Self::Key;
}

impl<R> TreeTransformRuleCacheKey for R
where
    R: MultiplicityFreeRigidSymbols,
{
    type Key = RuleIdentity;

    fn tree_transform_rule_cache_key(&self) -> Self::Key {
        self.rule_identity()
    }
}
