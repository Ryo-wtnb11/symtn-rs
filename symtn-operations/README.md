# symtn-operations

Symmetry-free execution layer beneath `symtn-tensors`; it deliberately does
not consume fusion rules or enumerate fusion trees. Expert entry points include
operation specifications, `OperationError`, backend traits, replay structures,
and `DenseTreeTransformOperations`.

The host backend (`cpu-faer`, the default feature) is always compiled; the
`cuda` feature adds to it, since replay runs on the host. Raw kernels are not
a user-level API.
