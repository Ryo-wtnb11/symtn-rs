//! The common bond of a truncated stack.

use super::*;
use crate::typed::dispatch::TypedTruncationDispatch;
use crate::typed::factorize::bond_legs;
use crate::typed::{ExecContext, SpectrumMagnitude, Truncation};

/// What a stacked truncation keeps ([`StackedTensor::svd_trunc`],
/// [`StackedTensor::eigh_trunc`], [`StackedTensor::eig_trunc`]): one bond for
/// all members, and what each member would keep alone.
pub struct StackTruncation<R> {
    /// The common bond subspace: every state in one of [`Self::members`].
    pub selection: LegSelection<R>,
    /// Per member, the states its own truncation keeps;
    /// [`LegSelection::subspace`] has their number in each sector.
    pub members: Vec<LegSelection<R>>,
    /// Per member, [`TruncatedSelection::error`](crate::TruncatedSelection)
    /// of what it discards on the common bond.
    pub errors: Vec<f64>,
}

// Hand-written: the derives would demand `R: Clone` and `R: Debug`, and the
// provider lives behind an `Arc`.
impl<R> Clone for StackTruncation<R> {
    fn clone(&self) -> Self {
        Self {
            selection: self.selection.clone(),
            members: self.members.clone(),
            errors: self.errors.clone(),
        }
    }
}

impl<R> core::fmt::Debug for StackTruncation<R>
where
    R: TypedSectorAdmission + core::fmt::Debug,
{
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("StackTruncation")
            .field("selection", &self.selection)
            .field("members", &self.members)
            .field("errors", &self.errors)
            .finish()
    }
}

impl<R, V, S> StackedTensor<R, V, S>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorRootDispatch<R> + TypedTruncationDispatch<R>,
    V: TensorScalar + SpectrumMagnitude,
    S: StackExec<V>,
{
    /// This stack of spectrum factors (`s`, `d`) cut to the bond that keeps
    /// every state at least one member keeps under `truncation`, with that
    /// decision. The uncut stack is freed on return.
    pub(super) fn truncate_bond(
        self,
        cx: &mut (impl ExecContext + ?Sized),
        truncation: &Truncation,
    ) -> Result<(Self, StackTruncation<R>), Error> {
        let bond = GradedSpace {
            provider: Arc::clone(self.space.provider_arc()),
            leg: self.space.space().homspace().domain().legs()[0].clone(),
        };
        let (spectra, decision) =
            bond.decide_truncation(&self.diagview(cx)?, self.members, truncation)?;
        let selection = bond.masked(&spectra, &decision.kept)?;
        let member = |member: usize| match decision.members.get(member) {
            Some(own) if *own != decision.kept => bond.masked(&spectra, own),
            _ => Ok(selection.clone()),
        };
        let kept = StackTruncation {
            members: (0..self.members).map(member).collect::<Result<_, _>>()?,
            selection,
            errors: decision.errors,
        };
        let [_, legs, _] = bond_legs(0, &kept.selection);
        Ok((self.restrict_leg(cx, &legs)?, kept))
    }
}
