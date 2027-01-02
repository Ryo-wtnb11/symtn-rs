//! What the expansion of [`planar!`](crate::planar) calls. Not part of the
//! public API.

use symtn::__network::{ContractExec, TypedAdjointSpace, TypedTensorContractDispatch};
use symtn::bounds::TensorScalar;
use symtn::sector::TypedSectorAdmission;
use symtn::{Error, ExecContext, Tensor};

pub use symtn::ContractSpec;

/// An operand of [`planar!`](crate::planar): method auto-deref takes both a
/// tensor and a reference to one to `&Self`.
///
/// Why not [`NetworkOperand`](crate::NetworkOperand): a `Network` needs a
/// symmetric braiding and real symbols, and tensors over anyonic table rules
/// do not implement it.
pub trait Operand {
    fn __planar_operand(&self) -> &Self {
        self
    }
}

impl<R, D, S> Operand for Tensor<R, D, S> {}

/// One `planar_contract` of the written product. An input below the operand
/// count is that operand; input `operands + k` is the result of step `k`.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    lhs: usize,
    rhs: usize,
    spec: ContractSpec<'static>,
}

impl Step {
    pub const fn new(lhs: usize, rhs: usize, spec: ContractSpec<'static>) -> Self {
        Self { lhs, rhs, spec }
    }
}

/// Runs `steps` over `operands`, the adjoint of an operand where `conj` says
/// so, and returns the last result. Every other result feeds exactly one later
/// step and is dropped after it.
///
/// `written` is each operand's written codomain rank and label count, checked
/// against the tensor before anything is computed; `names` are the operands
/// as written, for that error.
pub fn contract<R, D, S, const N: usize>(
    operands: [&Tensor<R, D, S>; N],
    conj: [bool; N],
    written: [(usize, usize); N],
    names: [&str; N],
    steps: &[Step],
    cx: &mut (impl ExecContext + ?Sized),
) -> Result<Tensor<R, D, S>, Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorContractDispatch<R, D> + TypedAdjointSpace<R>,
    D: TensorScalar,
    S: ContractExec<R, D>,
{
    for ((tensor, (split, labels)), name) in operands.iter().zip(written).zip(names) {
        if labels != tensor.rank() {
            return Err(Error::InvalidArgument(format!(
                "operand `{name}` has {labels} labels but tensor rank {}",
                tensor.rank()
            )));
        }
        if split != tensor.codomain_rank() {
            return Err(Error::InvalidArgument(format!(
                "operand `{name}` puts {split} label(s) before `;` but the tensor's \
                 codomain rank is {}",
                tensor.codomain_rank()
            )));
        }
    }
    // The values a step owns: adjoints of operands, then step results.
    let mut owned = Vec::with_capacity(N + steps.len());
    for (tensor, conj) in operands.iter().zip(conj) {
        owned.push(if conj {
            Some(tensor.adjoint(cx)?)
        } else {
            None
        });
    }
    for step in steps {
        let (lhs, rhs) = (owned[step.lhs].take(), owned[step.rhs].take());
        let result = lhs
            .as_ref()
            .unwrap_or_else(|| operands[step.lhs])
            .planar_contract(
                cx,
                rhs.as_ref().unwrap_or_else(|| operands[step.rhs]),
                step.spec,
            )?;
        owned.push(Some(result));
    }
    owned
        .pop()
        .flatten()
        .ok_or_else(|| Error::InvalidArgument("planar! contracts at least two operands".into()))
}

/// [`contract`] of a product without open legs, read as its single element.
/// Only Host tensors: no other storage runs a planar contraction.
pub fn scalar<R, D, const N: usize>(
    operands: [&Tensor<R, D>; N],
    conj: [bool; N],
    written: [(usize, usize); N],
    names: [&str; N],
    steps: &[Step],
    cx: &mut (impl ExecContext + ?Sized),
) -> Result<D, Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorContractDispatch<R, D> + TypedAdjointSpace<R>,
    D: TensorScalar,
{
    contract(operands, conj, written, names, steps, cx)?.scalar(cx)
}
