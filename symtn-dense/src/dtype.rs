/// The scalar type of a dense buffer, as a [`DenseError`](crate::DenseError)
/// names it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DenseDType {
    F32,
    F64,
    I32,
    I64,
    Bool,
    C32,
    C64,
}

/// The dense backend a [`DenseError`](crate::DenseError) names.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DenseBackend {
    /// Host CPU dense executor (tenferro-cpu).
    Tenferro,
    /// CUDA device dense boundary (tenferro-gpu / cuSOLVER / cuBLAS).
    Cuda,
}
