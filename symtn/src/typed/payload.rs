use std::ops::{Deref, DerefMut};

use symtn_dense::engine_slot::{block_home, BlockHome};

use super::*;

/// Takes the block out of a payload for its home. A function pointer because
/// `Drop` is generic over every storage and only the Host `Vec` has a block to
/// give.
type Give<S> = fn(&BlockHome, &mut S);

/// The dense payload of a tensor. On drop, a large Host result of a
/// contraction or tree transform gives its block back to the engine that
/// computed it.
pub(super) struct Payload<S> {
    storage: S,
    home: Option<(BlockHome, Give<S>)>,
}

impl<S> From<S> for Payload<S> {
    fn from(storage: S) -> Self {
        Self {
            storage,
            home: None,
        }
    }
}

impl<D: TensorScalar> Payload<Vec<D>> {
    /// Sends the block to `engine`'s kept blocks on drop, if it is large
    /// enough to be kept.
    fn return_to(&mut self, engine: &mut dyn Engine) {
        self.home = block_home::<D>(engine, self.storage.capacity()).map(|home| {
            let give: Give<Vec<D>> = |home, vec| home.give(std::mem::take(vec));
            (home, give)
        });
    }
}

impl<D> Payload<Vec<D>> {
    /// The storage itself, which no longer returns to an engine.
    #[cfg(feature = "autodiff")]
    pub(super) fn into_vec(mut self) -> Vec<D> {
        self.home = None;
        std::mem::take(&mut self.storage)
    }
}

impl<S> Drop for Payload<S> {
    fn drop(&mut self) {
        if let Some((home, give)) = self.home.take() {
            give(&home, &mut self.storage);
        }
    }
}

impl<S> Deref for Payload<S> {
    type Target = S;

    fn deref(&self) -> &S {
        &self.storage
    }
}

/// For writing the elements. Why not to replace the storage: `home` belongs to
/// the block it was made for, and would keep another `Vec` whatever its size
/// or origin.
impl<S> DerefMut for Payload<S> {
    fn deref_mut(&mut self) -> &mut S {
        &mut self.storage
    }
}

impl<R, D: TensorScalar, S: TypedStorage<R, D>> Tensor<R, D, S> {
    /// [`Self::published`] for the result of a contraction or tree transform,
    /// whose block the Host engine keeps for a later one once it is dropped.
    pub(super) fn published_by(
        engines: &mut Engines<'_>,
        space: BoundDynamicFusionMapSpace<R>,
        data: S,
    ) -> Self {
        let mut tensor = Self::published(space, data);
        if let Some(Tensor {
            repr: TypedTensorRepr::Owned(body),
        }) = S::as_host_mut(EXEC, &mut tensor)
        {
            if let Some(TypedData::Dense(payload)) =
                Arc::get_mut(body).and_then(|body| Arc::get_mut(&mut body.data))
            {
                payload.return_to(engines.host());
            }
        }
        tensor
    }
}
