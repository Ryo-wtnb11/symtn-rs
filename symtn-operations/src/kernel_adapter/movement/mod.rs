//! The host span walk: a two-operand block move that neither a whole planned
//! role (Strided's `UpdatePlan`) nor Strided's raw kernels serve (see
//! `host_scalar_kernels::combine_fused_layout`) walks its fused layout
//! through [`span`], generic over the destination [`Store`] and the
//! per-element [`Action`].
//!
//! [`span`] (any destination) and [`span_injective_dst`] (a destination
//! proved injective) share one walk: one odometer over the outer axes, with
//! the run kernel chosen once per call by the inner strides. Runs that step
//! by one in the destination and stride through the source take one walk,
//! [`unit_dst_runs`], whose strategy ([`UnitDstWalk`]: the inner loop form
//! and whether a run is cut by an L1 set-conflict rule) is a per-target
//! constant for each of the two proofs.
//!
//! The element map is chosen once per role, outside the element loop, by
//! [`with_conjugation!`], [`with_payload_map!`] or [`with_transform_map!`]
//! (the only places that decide identity, zero and scale arms), and each arm
//! binds it as a closure of its own type, so every arm's walk is a separate
//! monomorphic body.

use core::mem::{size_of, MaybeUninit};
use core::ops::{Add, Mul};

use crate::BakedFusedLayout;

/// How a destination slot receives a value.
pub(crate) trait Store<T: Copy> {
    type Slot;

    fn put(slot: &mut Self::Slot, value: T);
}

/// An initialized destination, which an update may read.
pub(crate) enum Init {}

/// An uninitialized destination: only [`Write`] implements [`Action`] for
/// it, so no action can read a slot.
pub(crate) enum Uninit {}

impl<T: Copy> Store<T> for Init {
    type Slot = T;

    fn put(slot: &mut T, value: T) {
        *slot = value;
    }
}

impl<T: Copy> Store<T> for Uninit {
    type Slot = MaybeUninit<T>;

    fn put(slot: &mut MaybeUninit<T>, value: T) {
        slot.write(value);
    }
}

/// What a source element does to its destination slot.
pub(crate) trait Action<S: Store<T>, T: Copy> {
    fn element(&self, slot: &mut S::Slot, value: T);
}

/// `dst = map(src)`, the only action on an uninitialized store.
pub(crate) struct Write<F>(pub(crate) F);

impl<S: Store<T>, T: Copy, F: Fn(T) -> T> Action<S, T> for Write<F> {
    fn element(&self, slot: &mut S::Slot, value: T) {
        S::put(slot, (self.0)(value));
    }
}

/// `dst = dst + map(src)`: the exact accumulate, never `1 * dst + ...`.
pub(crate) struct Accumulate<F>(pub(crate) F);

impl<T: Copy + Add<T, Output = T>, F: Fn(T) -> T> Action<Init, T> for Accumulate<F> {
    fn element(&self, slot: &mut T, value: T) {
        *slot = *slot + (self.0)(value);
    }
}

/// `dst = beta * dst + map(src)`.
pub(crate) struct Axpby<T, F> {
    pub(crate) beta: T,
    pub(crate) map: F,
}

impl<T, F> Action<Init, T> for Axpby<T, F>
where
    T: Copy + Add<T, Output = T> + Mul<T, Output = T>,
    F: Fn(T) -> T,
{
    fn element(&self, slot: &mut T, value: T) {
        *slot = self.beta * *slot + (self.map)(value);
    }
}

/// The update an initialized destination receives.
#[derive(Clone, Copy)]
pub(crate) enum Update<T> {
    /// `dst = map(src)`; the destination is never read.
    Overwrite,
    /// `dst = dst + map(src)`.
    Accumulate,
    /// `dst = beta * dst + map(src)`.
    Axpby(T),
}

/// Runs `$run` with `$dst_base` and `$src_base` bound to the bases of every
/// run of axis 0 `$dims` addresses from the two offsets, the outer axes
/// stepped as one odometer with axis 1 fastest. `$index` is the caller's
/// traversal scratch of the layout's rank.
///
/// Why a macro, not a function taking a closure: a run body passed as a
/// closure is a function of its own, called once per run, and whether LLVM
/// inlines it is a cost decision that `#[inline(always)]` on the walk
/// cannot force (a profile showed it as a standalone function called per
/// run).
/// Expanded here, the run body is the loop's own code.
macro_rules! odometer {
    (
        $dims:expr,
        $dst_strides:expr,
        $src_strides:expr,
        $dst_offset:expr,
        $src_offset:expr,
        $index:expr,
        |$dst_base:ident, $src_base:ident| $run:block
    ) => {{
        let dims: &[usize] = $dims;
        let rank = dims.len();
        // Why the reslices: they state the equal ranks once, so the carry
        // loop indexes all four slices by `axis < rank` without a check per
        // slice.
        let (index, dst_strides, src_strides): (&mut [usize], &[isize], &[isize]) = (
            &mut $index[..rank],
            &$dst_strides[..rank],
            &$src_strides[..rank],
        );
        index.fill(0);
        let (mut dst_cursor, mut src_cursor): (isize, isize) = ($dst_offset, $src_offset);
        'runs: loop {
            {
                let ($dst_base, $src_base) = (dst_cursor, src_cursor);
                $run
            }
            let mut axis = 1;
            loop {
                if axis >= rank {
                    break 'runs;
                }
                index[axis] += 1;
                dst_cursor += dst_strides[axis];
                src_cursor += src_strides[axis];
                if index[axis] < dims[axis] {
                    break;
                }
                dst_cursor -= dims[axis] as isize * dst_strides[axis];
                src_cursor -= dims[axis] as isize * src_strides[axis];
                index[axis] = 0;
                axis += 1;
            }
        }
    }};
}

mod contiguous;
mod set_conflict_rule;
mod unit_dst;
mod walk;

use contiguous::*;
use set_conflict_rule::*;
use unit_dst::*;
pub(crate) use walk::*;

/// Binds `$map` to `|x| x` or `|x| conj(x)` over `$t` and evaluates `$body`
/// with it. A pure copy closure lets LLVM lower a contiguous run to
/// `memcpy`.
macro_rules! with_conjugation {
    ($t:ty, $conjugate:expr, |$map:ident| $body:expr) => {
        if $conjugate {
            let $map = |value: $t| $crate::ConjugateValue::maybe_conj(value, true);
            $body
        } else {
            let $map = |value: $t| value;
            $body
        }
    };
}

/// Binds `$map` to the element map of `alpha * op(src)` over `$t` for a
/// payload-typed `alpha` and evaluates `$body` with it.
///
/// Why the identity arm: `1 * (inf + 0i)` is `inf + NaN i`, so `alpha = 1`
/// must copy rather than multiply. Why the zero arm: VectorInterface's
/// `scale(x, 0) = zero(x) * 0`, so a zero scale ignores the source.
macro_rules! with_payload_map {
    ($t:ty, $alpha:expr, $conjugate:expr, |$map:ident| $body:expr) => {{
        let alpha: $t = $alpha;
        let conjugate: bool = $conjugate;
        if ::num_traits::One::is_one(&alpha) {
            $crate::kernel_adapter::movement::with_conjugation!($t, conjugate, |$map| $body)
        } else if ::num_traits::Zero::is_zero(&alpha) {
            let zero = <$t as ::num_traits::Zero>::zero() * alpha;
            let $map = move |_: $t| zero;
            $body
        } else {
            let $map =
                move |value: $t| alpha * $crate::ConjugateValue::maybe_conj(value, conjugate);
            $body
        }
    }};
}

/// Binds `$map` to the element map of a tree-transform scale (see
/// [`TransformScale`](crate::TransformScale)) on `op(src)` over `$t` and
/// evaluates `$body` with it: TensorKit's three source forms, no scale for
/// `One()`, a structural coefficient in its own type, and a payload multiply
/// once `α` is folded in, plus the zero arm of [`with_payload_map!`].
///
/// The structural closure holds the coefficient by reference, so a threaded
/// plan needs only `C: Sync`.
macro_rules! with_transform_map {
    ($t:ty, $scale:expr, $conjugate:expr, |$map:ident| $body:expr) => {{
        let scale = $scale;
        let conjugate: bool = $conjugate;
        if scale.is_identity() {
            $crate::kernel_adapter::movement::with_conjugation!($t, conjugate, |$map| $body)
        } else if scale.is_zero() {
            let zero = scale.apply(<$t as ::num_traits::Zero>::zero());
            let $map = move |_: $t| zero;
            $body
        } else {
            match scale {
                $crate::TransformScale::Structural(coefficient) => {
                    let coefficient = &coefficient;
                    let $map = move |value: $t| {
                        $crate::RecouplingCoefficientAction::scale_by_coefficient(
                            $crate::ConjugateValue::maybe_conj(value, conjugate),
                            *coefficient,
                        )
                    };
                    $body
                }
                $crate::TransformScale::Data(alpha) => {
                    let $map = move |value: $t| {
                        alpha * $crate::ConjugateValue::maybe_conj(value, conjugate)
                    };
                    $body
                }
            }
        }
    }};
}

pub(crate) use {with_conjugation, with_payload_map, with_transform_map};

#[cfg(test)]
mod tests;
