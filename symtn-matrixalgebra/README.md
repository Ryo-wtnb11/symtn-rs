# symtn-matrixalgebra

Expert blockwise factorizations, solves, matrix functions, and spectrum
truncation for fusion tensors. Key entries are `seam::factor` (SVD, QR/LQ,
null space, eigen and polar factorizations), `seam::matrix_function`,
`Truncation`, `TruncationSpace`, and `SectorSpectrum`. Ordinary applications
use the corresponding `symtn::typed::TensorMap` methods.
