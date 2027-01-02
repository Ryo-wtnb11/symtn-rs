//! What the expansion of [`planar!`](crate::planar) calls. Not part of the
//! public API.

use std::borrow::Cow;

use symtn::__network::{
    ContractExec, TransformExec, TypedAdjointSpace, TypedTensorContractDispatch,
};
use symtn::bounds::TensorScalar;
use symtn::sector::TypedSectorAdmission;
use symtn::{Error, ExecContext, Tensor};

use crate::network::check_written_legs;

pub use symtn::{ContractSpec, Dest};

/// A tensor written in [`planar!`](crate::planar): method auto-deref takes
/// both a tensor and a reference to one to `&Self` or `&mut Self`.
///
/// Why not [`NetworkOperand`](crate::NetworkOperand): a `Network` needs a
/// symmetric braiding and real symbols, and tensors over anyonic table rules
/// do not implement it.
pub trait Operand {
    fn __planar_operand(&self) -> &Self {
        self
    }

    fn __planar_destination(&mut self) -> &mut Self {
        self
    }
}

impl<R, D, S> Operand for Tensor<R, D, S> {}

/// The destination of `-=`.
pub fn subtract<T, D: TensorScalar>(out: &mut T) -> Dest<'_, T, D> {
    Dest::scaled(out, D::from_real(-1.0), D::one())
}

/// One operation of the written product. An input below the operand count is
/// that operand; input `operands + k` is the result of step `k`.
#[derive(Clone, Copy, Debug)]
pub enum Step {
    /// `planar_contract` of two inputs.
    Contract(usize, usize, ContractSpec<'static>),
    /// `transpose` of one input to these codomain and domain axes.
    Transpose(usize, &'static [usize], &'static [usize]),
}

/// The inputs of the steps; each feeds one step and is dropped after it.
struct Values<'a, R, D, S>(Vec<Option<Cow<'a, Tensor<R, D, S>>>>);

impl<'a, R, D, S> Values<'a, R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorContractDispatch<R, D> + TypedAdjointSpace<R>,
    D: TensorScalar,
    S: ContractExec<R, D> + TransformExec<R, D>,
{
    /// The inputs of the last of `steps`, and that step: `operands`, the
    /// adjoint of one where `conj` says so, and the results of the others.
    ///
    /// `written` is each operand's written codomain rank and label count,
    /// checked against the tensor before anything is computed; `names` are
    /// the operands as written, for that error.
    fn of_last_step<const N: usize>(
        operands: [&'a Tensor<R, D, S>; N],
        conj: [bool; N],
        written: [(usize, usize); N],
        names: [&str; N],
        steps: &'a [Step],
        cx: &mut (impl ExecContext + ?Sized),
    ) -> Result<(Self, &'a Step), Error> {
        for ((tensor, written), name) in operands.iter().zip(written).zip(names) {
            check_written_legs(format_args!("operand `{name}`"), tensor, written)?;
        }
        let mut values = Vec::with_capacity(N + steps.len());
        for (tensor, conj) in operands.into_iter().zip(conj) {
            values.push(Some(if conj {
                Cow::Owned(tensor.adjoint(cx)?)
            } else {
                Cow::Borrowed(tensor)
            }));
        }
        let mut values = Self(values);
        let (last, earlier) = steps.split_last().expect("planar! writes a step");
        for step in earlier {
            let result = values.run(step, cx)?;
            values.0.push(Some(Cow::Owned(result)));
        }
        Ok((values, last))
    }

    fn take(&mut self, input: usize) -> Cow<'a, Tensor<R, D, S>> {
        self.0[input].take().expect("an input feeds one step")
    }

    fn run(
        &mut self,
        step: &Step,
        cx: &mut (impl ExecContext + ?Sized),
    ) -> Result<Tensor<R, D, S>, Error> {
        match *step {
            Step::Contract(lhs, rhs, spec) => {
                let (lhs, rhs) = (self.take(lhs), self.take(rhs));
                lhs.planar_contract(cx, &rhs, spec)
            }
            Step::Transpose(input, codomain, domain) => {
                self.take(input).transpose(cx, codomain, domain)
            }
        }
    }

    fn run_into(
        &mut self,
        step: &Step,
        destination: Dest<'_, Tensor<R, D, S>, D>,
        cx: &mut (impl ExecContext + ?Sized),
    ) -> Result<(), Error> {
        match *step {
            Step::Contract(lhs, rhs, spec) => {
                let (lhs, rhs) = (self.take(lhs), self.take(rhs));
                lhs.planar_contract_into(cx, &rhs, spec, destination)
            }
            Step::Transpose(input, codomain, domain) => {
                (self.take(input)).transpose_into(cx, codomain, domain, destination)
            }
        }
    }
}

/// Runs `steps` over `operands` and returns the last result; the arguments
/// are those of `Values::of_last_step`.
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
    S: ContractExec<R, D> + TransformExec<R, D>,
{
    let (mut values, last) = Values::of_last_step(operands, conj, written, names, steps, cx)?;
    values.run(last, cx)
}

/// A destination with its written codomain rank and label count, and its name,
/// checked as an operand's.
type Destination<'a, R, D, S> = (Dest<'a, Tensor<R, D, S>, D>, (usize, usize), &'a str);

/// [`contract`] whose last step writes into `destination`.
pub fn contract_into<R, D, S, const N: usize>(
    operands: [&Tensor<R, D, S>; N],
    conj: [bool; N],
    written: [(usize, usize); N],
    names: [&str; N],
    steps: &[Step],
    (destination, legs, name): Destination<'_, R, D, S>,
    cx: &mut (impl ExecContext + ?Sized),
) -> Result<(), Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorContractDispatch<R, D> + TypedAdjointSpace<R>,
    D: TensorScalar,
    S: ContractExec<R, D> + TransformExec<R, D>,
{
    let out = symtn::__network::destination(&destination);
    check_written_legs(format_args!("the destination `{name}`"), out, legs)?;
    let (mut values, last) = Values::of_last_step(operands, conj, written, names, steps, cx)?;
    values.run_into(last, destination, cx)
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
