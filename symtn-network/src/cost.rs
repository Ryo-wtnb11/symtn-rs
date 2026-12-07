use std::collections::BTreeMap;

use crate::error::{ContractError, Result};
use crate::ir::{HyperEdge, NetworkIR};
use crate::labels::TemporaryLabel;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DenseTensorInfo {
    shape: Vec<usize>,
}

impl DenseTensorInfo {
    pub fn new(shape: Vec<usize>) -> Self {
        Self { shape }
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DenseCostModel {
    label_dims: BTreeMap<TemporaryLabel, usize>,
}

impl DenseCostModel {
    pub fn from_network(ir: &NetworkIR, tensors: &[DenseTensorInfo]) -> Result<Self> {
        if tensors.len() != ir.tensors().len() {
            return Err(ContractError::TensorCountMismatch {
                expected: ir.tensors().len(),
                actual: tensors.len(),
            });
        }

        let mut label_dims = BTreeMap::<TemporaryLabel, usize>::new();
        for tensor in ir.tensors() {
            let tensor_info = &tensors[tensor.id().index()];
            if tensor_info.shape().len() != tensor.rank() {
                return Err(ContractError::RankMismatch {
                    tensor: tensor.id().index(),
                    expected: tensor.rank(),
                    actual: tensor_info.shape().len(),
                });
            }
            for (axis, label) in tensor.labels().iter().enumerate() {
                let dim = tensor_info.shape()[axis];
                match label_dims.get(label) {
                    Some(&expected) if expected != dim => {
                        return Err(ContractError::DimensionMismatch {
                            label: label.to_string(),
                            expected,
                            actual: dim,
                        });
                    }
                    Some(_) => {}
                    None => {
                        label_dims.insert(label.clone(), dim);
                    }
                }
            }
        }

        Ok(Self { label_dims })
    }

    pub fn dim(&self, label: &TemporaryLabel) -> Option<usize> {
        self.label_dims.get(label).copied()
    }

    /// A copy of this cost model with the given labels' dimensions forced to 1.
    ///
    /// Used by dynamic slicing to reflect already-sliced indices: a sliced index
    /// contributes a factor of 1 to intermediate sizes and contraction costs.
    pub fn with_unit_dims(&self, labels: &[TemporaryLabel]) -> DenseCostModel {
        let mut label_dims = self.label_dims.clone();
        for label in labels {
            if let Some(dim) = label_dims.get_mut(label) {
                *dim = 1;
            }
        }
        DenseCostModel { label_dims }
    }

    pub fn edge_dim(&self, edge: &HyperEdge) -> usize {
        self.dim(edge.label()).unwrap_or(1)
    }

    /// Number of scalar elements in a tensor with these legs (the product of the
    /// leg dimensions). Used as the dense FLOP/size proxy by `pair_cost`.
    ///
    /// The product is accumulated with [`usize::saturating_mul`] so a large
    /// network whose true size exceeds `usize::MAX` *saturates* to `usize::MAX`
    /// rather than silently wrapping to a small value — a wrapped tiny cost would
    /// otherwise make the greedy optimizer treat a huge contraction as cheap.
    pub fn tensor_size(&self, labels: &[TemporaryLabel]) -> usize {
        labels.iter().fold(1usize, |acc, label| {
            acc.saturating_mul(self.dim(label).unwrap_or(1))
        })
    }

    pub fn pair_cost(&self, lhs: &[TemporaryLabel], rhs: &[TemporaryLabel]) -> usize {
        let mut labels = lhs.to_vec();
        for label in rhs {
            if !labels.contains(label) {
                labels.push(label.clone());
            }
        }
        self.tensor_size(&labels)
    }
}

#[cfg(test)]
mod tests;
