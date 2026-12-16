use crate::OperationError;

pub fn strides_to_isize(strides: &[usize]) -> Result<Vec<isize>, OperationError> {
    strides
        .iter()
        .map(|&stride| stride_to_isize(stride))
        .collect()
}

pub fn stride_to_isize(stride: usize) -> Result<isize, OperationError> {
    isize::try_from(stride).map_err(|_| OperationError::StrideOverflow { value: stride })
}

pub fn offset_to_isize(offset: usize) -> Result<isize, OperationError> {
    isize::try_from(offset).map_err(|_| OperationError::OffsetOverflow { value: offset })
}

pub fn element_count(shape: &[usize]) -> Result<usize, OperationError> {
    symtn_core::checked_product(shape).map_err(|_| OperationError::ElementCountOverflow)
}

pub fn column_major_strides_isize(shape: &[usize]) -> Result<Vec<isize>, OperationError> {
    let mut strides = Vec::with_capacity(shape.len());
    symtn_core::try_for_each_column_major_stride(
        1,
        shape,
        |stride| {
            strides.push(stride_to_isize(stride)?);
            Ok(())
        },
        || OperationError::ElementCountOverflow,
    )?;
    Ok(strides)
}

pub fn column_major_strides_usize(shape: &[usize]) -> Result<Vec<usize>, OperationError> {
    let mut strides = Vec::with_capacity(shape.len());
    symtn_core::try_for_each_column_major_stride(
        1,
        shape,
        |stride| {
            strides.push(stride);
            Ok(())
        },
        || OperationError::ElementCountOverflow,
    )?;
    Ok(strides)
}

pub fn error(err: strided_kernel::StridedError) -> OperationError {
    OperationError::StridedKernel {
        message: err.to_string(),
    }
}
