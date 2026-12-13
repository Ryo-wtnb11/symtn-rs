use super::*;

/// Inline storage for one-based outer-multiplicity vertex labels.
pub(crate) type MultiplicityVec = SmallVec<[MultiplicityIndex; 8]>;
/// Inline storage for `usize` metadata (dims, strides, indices, permutations).
pub type DimVec = SmallVec<[usize; 8]>;

/// Where a tensor's storage lives, as [`TensorStorage::placement`] reports it.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Placement {
    Host,
    /// Storage resident on a CUDA device, identified by its ordinal.
    Cuda(usize),
    /// Storage whose coupled-sector blocks live on more than one device; each
    /// block's [`Device`] is in the storage's residency.
    Mixed,
}

/// Where one coupled-sector block lives.
///
/// Why a type apart from [`Placement`]: a single block cannot be "mixed", so a
/// per-block answer (a placement rule, a residency table) has no `Mixed`
/// variant to return. The only conversion is the fallible
/// `TryFrom<Placement>`, which rejects [`Placement::Mixed`] by returning it;
/// there is no `From` or `Into` in either direction, so a per-block rule can
/// never hand back a tensor-level placement:
///
/// ```
/// use symtn_core::{Device, Placement};
///
/// assert_eq!(Device::try_from(Placement::Cuda(1)), Ok(Device::Cuda(1)));
/// assert_eq!(Device::try_from(Placement::Mixed), Err(Placement::Mixed));
/// ```
///
/// ```compile_fail
/// use symtn_core::{Device, Placement};
///
/// let _ = Device::from(Placement::Host);
/// ```
///
/// ```compile_fail
/// use symtn_core::{Device, Placement};
///
/// let _: Placement = Device::Host.into();
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Device {
    Host,
    /// A CUDA device, identified by its ordinal.
    Cuda(usize),
}

impl TryFrom<Placement> for Device {
    type Error = Placement;

    fn try_from(placement: Placement) -> Result<Self, Placement> {
        match placement {
            Placement::Host => Ok(Self::Host),
            Placement::Cuda(ordinal) => Ok(Self::Cuda(ordinal)),
            Placement::Mixed => Err(placement),
        }
    }
}

pub trait TensorStorage<T> {
    fn len(&self) -> usize;
    fn placement(&self) -> Placement;

    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Storage-backed scratch allocation matching the source storage placement.
///
/// This is the TensorKit `similar(data, len)` boundary in symtn-owned terms.
/// Implementations should allocate temporary storage with the same placement as
/// `self`; host storage returns host buffers, and future device storage should
/// return device-resident buffers.
pub trait SimilarStorage<T>: TensorStorage<T> {
    type Similar: TensorStorage<T>;

    fn similar_filled(&self, len: usize, value: T) -> Self::Similar
    where
        T: Clone;
}

pub trait HostReadableStorage<T>: TensorStorage<T> {
    fn as_slice(&self) -> &[T];
}

pub trait HostWritableStorage<T>: HostReadableStorage<T> {
    fn as_mut_slice(&mut self) -> &mut [T];
}

impl<T> TensorStorage<T> for Vec<T> {
    #[inline]
    fn len(&self) -> usize {
        Vec::len(self)
    }

    #[inline]
    fn placement(&self) -> Placement {
        Placement::Host
    }
}

impl<T> SimilarStorage<T> for Vec<T> {
    type Similar = Vec<T>;

    #[inline]
    fn similar_filled(&self, len: usize, value: T) -> Self::Similar
    where
        T: Clone,
    {
        vec![value; len]
    }
}

impl<T> HostReadableStorage<T> for Vec<T> {
    #[inline]
    fn as_slice(&self) -> &[T] {
        self
    }
}

impl<T> HostWritableStorage<T> for Vec<T> {
    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] {
        self
    }
}
