# symtn-dense

Internal dense-backend boundary of symtn. The symmetric layers use
`DenseExecutor`, `DenseView`, `DenseViewMut`, `DenseTensor`, and `DenseError`
without depending on a concrete kernel provider. Applications use the `symtn`
facade and pass their tenferro engine to each operation; they do not name
these types.

`tenferro` (and `cpu-faer`, the default, which only enables it) supplies the
CPU executor (faer-backed); `cuda` adds CUDA context, storage, and kernels on
top of it.
