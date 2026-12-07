use super::{DenseBlockScalar, RecouplingCoefficientAction};
use crate::{DenseTreeTransformOperations, TreeTransformBackend};

// What: the base payload bounds alone still imply the recoupling scalar
// a tree-transform backend needs; this must compile.
#[allow(dead_code)]
fn replay_backend<D: DenseBlockScalar + RecouplingCoefficientAction<D>>(
) -> impl TreeTransformBackend<D, D> {
    DenseTreeTransformOperations::default()
}
