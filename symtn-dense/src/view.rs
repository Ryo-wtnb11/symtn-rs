use num_complex::{Complex32, Complex64};

use crate::layout::validate_dense_layout;
use crate::{DenseDType, DenseError};

#[derive(Debug)]
pub struct DenseView<'a, T> {
    data: &'a [T],
    shape: &'a [usize],
    strides: &'a [usize],
    offset: usize,
}

impl<'a, T> Clone for DenseView<'a, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T> Copy for DenseView<'a, T> {}

impl<'a, T> DenseView<'a, T> {
    pub fn new(
        data: &'a [T],
        shape: &'a [usize],
        strides: &'a [usize],
        offset: usize,
    ) -> Result<Self, DenseError> {
        validate_dense_layout(data.len(), offset, shape, strides)?;
        Ok(Self {
            data,
            shape,
            strides,
            offset,
        })
    }

    /// Trusted constructor: the caller guarantees the layout was validated
    /// when the owning plan was compiled (replay-side counterpart of the
    /// `*_trusted` kernel entry points). Layout errors are still memory-safe
    /// (worst case an index panic downstream); debug builds re-validate.
    #[inline]
    pub fn new_trusted(
        data: &'a [T],
        shape: &'a [usize],
        strides: &'a [usize],
        offset: usize,
    ) -> Self {
        debug_assert!(validate_dense_layout(data.len(), offset, shape, strides).is_ok());
        Self {
            data,
            shape,
            strides,
            offset,
        }
    }

    #[inline]
    pub fn data(&self) -> &'a [T] {
        self.data
    }

    #[inline]
    pub fn shape(&self) -> &'a [usize] {
        self.shape
    }

    #[inline]
    pub fn strides(&self) -> &'a [usize] {
        self.strides
    }

    #[inline]
    pub fn offset(&self) -> usize {
        self.offset
    }
}

#[derive(Debug)]
pub struct DenseViewMut<'a, T> {
    pub(crate) data: &'a mut [T],
    pub(crate) shape: &'a [usize],
    pub(crate) strides: &'a [usize],
    pub(crate) offset: usize,
    pub(crate) new_memory: bool,
}

impl<'a, T> DenseViewMut<'a, T> {
    pub fn new(
        data: &'a mut [T],
        shape: &'a [usize],
        strides: &'a [usize],
        offset: usize,
    ) -> Result<Self, DenseError> {
        validate_dense_layout(data.len(), offset, shape, strides)?;
        Ok(Self::new_trusted(data, shape, strides, offset))
    }

    /// Trusted constructor; see [`DenseView::new_trusted`].
    #[inline]
    pub fn new_trusted(
        data: &'a mut [T],
        shape: &'a [usize],
        strides: &'a [usize],
        offset: usize,
    ) -> Self {
        debug_assert!(validate_dense_layout(data.len(), offset, shape, strides).is_ok());
        Self {
            data,
            shape,
            strides,
            offset,
            new_memory: false,
        }
    }

    /// Says that what is written through this view is the first write to its
    /// memory, as after a zeroed allocation: the pages may not be present
    /// yet. An executor may place the writes on other threads for it; the
    /// results are those of an ordinary view. A view does not say so unless
    /// told.
    #[doc(hidden)]
    #[must_use]
    pub fn in_new_memory(mut self) -> Self {
        self.new_memory = true;
        self
    }

    /// Whether [`in_new_memory`](Self::in_new_memory) was said of this view.
    #[doc(hidden)]
    #[inline]
    pub fn is_in_new_memory(&self) -> bool {
        self.new_memory
    }

    #[inline]
    pub fn data(&self) -> &[T] {
        self.data
    }

    #[inline]
    pub fn data_mut(&mut self) -> &mut [T] {
        self.data
    }

    #[inline]
    pub fn shape(&self) -> &'a [usize] {
        self.shape
    }

    #[inline]
    pub fn strides(&self) -> &'a [usize] {
        self.strides
    }

    #[inline]
    pub fn offset(&self) -> usize {
        self.offset
    }
}

#[derive(Clone, Copy, Debug)]
pub enum DenseRead<'a> {
    F32(DenseView<'a, f32>),
    F64(DenseView<'a, f64>),
    I32(DenseView<'a, i32>),
    I64(DenseView<'a, i64>),
    Bool(DenseView<'a, bool>),
    C32(DenseView<'a, Complex32>),
    C64(DenseView<'a, Complex64>),
}

impl DenseRead<'_> {
    pub fn dtype(&self) -> DenseDType {
        match self {
            Self::F32(_) => DenseDType::F32,
            Self::F64(_) => DenseDType::F64,
            Self::I32(_) => DenseDType::I32,
            Self::I64(_) => DenseDType::I64,
            Self::Bool(_) => DenseDType::Bool,
            Self::C32(_) => DenseDType::C32,
            Self::C64(_) => DenseDType::C64,
        }
    }

    pub fn shape(&self) -> &[usize] {
        match self {
            Self::F32(view) => view.shape(),
            Self::F64(view) => view.shape(),
            Self::I32(view) => view.shape(),
            Self::I64(view) => view.shape(),
            Self::Bool(view) => view.shape(),
            Self::C32(view) => view.shape(),
            Self::C64(view) => view.shape(),
        }
    }
}

impl<'a> DenseRead<'a> {
    /// The entries of this view from index `start` of `axis` on, as many as
    /// `shape` (this shape but for its `axis` extent) holds.
    pub(crate) fn narrow(self, axis: usize, start: usize, shape: &'a [usize]) -> Self {
        fn view<'a, T>(
            view: DenseView<'a, T>,
            axis: usize,
            start: usize,
            shape: &'a [usize],
        ) -> DenseView<'a, T> {
            let offset = view.offset + start * view.strides[axis];
            DenseView::new_trusted(view.data, shape, view.strides, offset)
        }
        match self {
            Self::F32(v) => Self::F32(view(v, axis, start, shape)),
            Self::F64(v) => Self::F64(view(v, axis, start, shape)),
            Self::I32(v) => Self::I32(view(v, axis, start, shape)),
            Self::I64(v) => Self::I64(view(v, axis, start, shape)),
            Self::Bool(v) => Self::Bool(view(v, axis, start, shape)),
            Self::C32(v) => Self::C32(view(v, axis, start, shape)),
            Self::C64(v) => Self::C64(view(v, axis, start, shape)),
        }
    }
}

#[derive(Debug)]
pub enum DenseWrite<'a> {
    F32(DenseViewMut<'a, f32>),
    F64(DenseViewMut<'a, f64>),
    I32(DenseViewMut<'a, i32>),
    I64(DenseViewMut<'a, i64>),
    Bool(DenseViewMut<'a, bool>),
    C32(DenseViewMut<'a, Complex32>),
    C64(DenseViewMut<'a, Complex64>),
}

impl<'a> DenseWrite<'a> {
    /// Splits the leading `shape` entries off this compact view, whose
    /// payload then starts after them; its own shape is left as it was.
    pub(crate) fn split_front(&mut self, shape: &'a [usize]) -> Self {
        fn view<'a, T>(rest: &mut DenseViewMut<'a, T>, shape: &'a [usize]) -> DenseViewMut<'a, T> {
            let (_, data) = std::mem::take(&mut rest.data).split_at_mut(rest.offset);
            let (front, back) = data.split_at_mut(shape.iter().product());
            (rest.data, rest.offset) = (back, 0);
            DenseViewMut::new_trusted(front, shape, rest.strides, 0)
        }
        match self {
            Self::F32(v) => Self::F32(view(v, shape)),
            Self::F64(v) => Self::F64(view(v, shape)),
            Self::I32(v) => Self::I32(view(v, shape)),
            Self::I64(v) => Self::I64(view(v, shape)),
            Self::Bool(v) => Self::Bool(view(v, shape)),
            Self::C32(v) => Self::C32(view(v, shape)),
            Self::C64(v) => Self::C64(view(v, shape)),
        }
    }
}

impl DenseWrite<'_> {
    /// The same view for a shorter borrow, so an entry taking a
    /// `DenseWrite` by value can be called on a slot the caller keeps.
    pub(crate) fn reborrow(&mut self) -> DenseWrite<'_> {
        fn view<'b, T>(view: &'b mut DenseViewMut<'_, T>) -> DenseViewMut<'b, T> {
            DenseViewMut {
                data: &mut *view.data,
                shape: view.shape,
                strides: view.strides,
                offset: view.offset,
                new_memory: view.new_memory,
            }
        }
        match self {
            Self::F32(v) => DenseWrite::F32(view(v)),
            Self::F64(v) => DenseWrite::F64(view(v)),
            Self::I32(v) => DenseWrite::I32(view(v)),
            Self::I64(v) => DenseWrite::I64(view(v)),
            Self::Bool(v) => DenseWrite::Bool(view(v)),
            Self::C32(v) => DenseWrite::C32(view(v)),
            Self::C64(v) => DenseWrite::C64(view(v)),
        }
    }

    pub fn dtype(&self) -> DenseDType {
        match self {
            Self::F32(_) => DenseDType::F32,
            Self::F64(_) => DenseDType::F64,
            Self::I32(_) => DenseDType::I32,
            Self::I64(_) => DenseDType::I64,
            Self::Bool(_) => DenseDType::Bool,
            Self::C32(_) => DenseDType::C32,
            Self::C64(_) => DenseDType::C64,
        }
    }

    pub fn shape(&self) -> &[usize] {
        match self {
            Self::F32(view) => view.shape(),
            Self::F64(view) => view.shape(),
            Self::I32(view) => view.shape(),
            Self::I64(view) => view.shape(),
            Self::Bool(view) => view.shape(),
            Self::C32(view) => view.shape(),
            Self::C64(view) => view.shape(),
        }
    }
}
