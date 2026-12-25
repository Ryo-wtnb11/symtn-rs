//! Matrix functions of fusion tensors, built from spectral factorizations,
//! coupled-sector linear solves, or a blockwise polynomial approximant at the
//! dense boundary.

#[cfg(test)]
use symtn_core::MultiplicityFreeRigidSymbols;
use symtn_dense::{DenseExecutor, Engine};
use symtn_tensors::OperationError;
#[cfg(test)]
use symtn_tensors::{
    TensorContractBackend, TensorContractFusionExecutionContext, TreeTransformBackend,
};

use symtn_tensors::BoundDynamicFusionMapSpace;

use crate::factorize::{
    exp_by_sector_dyn_into, exp_route, inverse_by_sector_dyn_into, is_hermitian_endomorphism_dyn,
    op, pinv_adjoint_by_sector_dyn_into, pinv_by_sector_dyn_into, pinv_diagonal_spectrum,
    require_finite_factor_input, solve_left_by_sector_dyn_into, Apply, BoundDynFactor,
    BoundDynamicTensorRef, EndomorphismFamily, ExecutorLease, FactorFamily, FactorOutput,
    FactorScalar, SectorSpectrum, Token, TOKEN,
};
#[cfg(test)]
use crate::factorize::{typed_from_bound_factor, BoundTensorMap, BoundTensorMapRef};

#[cfg(test)]
/// Matrix exponential of any endomorphism (TensorKit `exp!`, which checks only
/// `domain == codomain`); see [`exp_direct_into_dyn`] for the two routes.
pub(crate) fn exp<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundTensorMapRef<'_, R, D>,
) -> Result<BoundTensorMap<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar,
{
    let out = exp_into_mf(engine, dense, &input.dynamic())?;
    typed_from_bound_factor(out)
}

/// Matrix exponential into a caller-admitted output space with the input's
/// hom space, in every fusion mode.
///
/// TensorKit 0.17.0 (cfaa073) `exp!` (`linalg.jl:420-428`) checks only that the map is an
/// endomorphism and copies `LinearAlgebra.exp!` into each block; Julia's
/// `exp!` (stdlib v1.11 `dense.jl:677`) takes `exp(Hermitian(A))` — `V
/// exp(D) Vᴴ` from one eigendecomposition, made exactly Hermitian — when the
/// block is Hermitian and scaling-and-squaring Padé otherwise. symtn asks the
/// question once for the whole tensor, at its fixed relative threshold
/// `||(A - A†)/2||_F <= 64 * eps(real(D)) * ||A||_F` in every coupled-sector
/// block: every block then takes the same algorithm.
/// The threshold picks an algorithm, not eigh's admission tolerance, and is
/// not user-configurable.
///
/// The Hermitian route is MatrixAlgebraKit's `MatrixFunctionViaEigh`
/// (`implementations/exponential.jl:73-91`) with its real branch's
/// half-exponent product for every scalar: `exp(A) = Y Yᴴ` with
/// `Y = V exp(D/2)`, made exactly Hermitian. Every coupled sector is one input
/// of a [`symtn_dense::DenseFactorization::ExpViaEigh`] destination batch, so
/// the result is finite wherever it is representable, even where `exp` of an
/// eigenvalue alone overflows. The Padé route is one
/// [`symtn_dense::DenseFactorization::ExpViaPade`] batch of the same form.
///
/// # Errors
///
/// - [`OperationError::SpaceMismatch`] for a non-endomorphism or an output
///   whose hom space differs, and
///   [`OperationError::Internal`] for an output layout
///   without canonical coupled-sector storage;
/// - on the Hermitian route, the eigensolver's error, or a
///   [`symtn_dense::DenseError::NumericalFailure`] with op
///   [`crate::seam::EIGH_EIGENVALUE_CHECK`] for a nonfinite eigenvalue, the
///   first in sector order;
/// - on the Padé route, [`OperationError::InvalidArgument`] for a nonfinite
///   entry of any block, before any solve, and then for a block whose balanced
///   column 1-norm overflows although every entry is finite; nonfinite input is
///   never Hermitian, so it always reaches that route.
pub(crate) fn exp_direct_into_dyn<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundDynamicTensorRef<'_, R, D>,
    output_space: symtn_tensors::BoundDynamicFusionMapSpace<R>,
) -> Result<BoundDynFactor<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    D: FactorScalar,
{
    // Asked here, at the one point both routes pass through, so the refusal
    // names `exp` rather than whichever helper would notice first.
    EndomorphismFamily::Exp.require_endomorphism(input.space().space().homspace())?;
    // Asked directly rather than inferred from a failed EIGH, so a backend
    // failure is never mistaken for non-hermiticity.
    let hermitian = is_hermitian_endomorphism_dyn(input)?;
    if !hermitian {
        // Before the blocks are scaled, where a 1-norm of an earlier block may
        // overflow. A Hermitian tensor has no non-finite entry.
        require_finite_factor_input(input.data(), FactorFamily::Exp)?;
    }
    exp_by_sector_dyn_into(engine, dense, input, output_space, exp_route(hermitian))
}

#[cfg(test)]
/// Thresholded pseudo-inverse via the compact SVD with an
/// `rcond * sigma_max` cutoff: `t^+ = V S^+ U^H`.
///
/// This is the exact Moore-Penrose inverse of the hard-thresholded
/// effective-rank tensor. It is the Moore-Penrose inverse of the original
/// tensor only when the cutoff discards no genuinely nonzero singular value.
pub(crate) fn pinv<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundTensorMapRef<'_, R, D>,
    rcond: f64,
) -> Result<BoundTensorMap<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar,
{
    let out = pinv_into_mf(engine, dense, &input.dynamic(), rcond)?;
    typed_from_bound_factor(out)
}

fn validate_pinv_rcond(rcond: f64) -> Result<(), OperationError> {
    if !rcond.is_finite() || rcond < 0.0 {
        return Err(OperationError::InvalidArgument {
            message: "pinv rcond must be finite and non-negative",
        });
    }
    Ok(())
}

#[cfg(test)]
/// True inverse of a nonsingular map between isomorphic spaces.
///
/// The context parameter is unused: inverse is context-free, and every
/// nonempty coupled sector is one input of one dense
/// [`symtn_dense::DenseFactorization::Inv`] destination batch.
pub(crate) fn inv<E, BT, BC, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    context: &mut TensorContractFusionExecutionContext<D, BT, BC>,
    input: &BoundTensorMapRef<'_, R, D>,
) -> Result<BoundTensorMap<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    BT: TreeTransformBackend<D, f64>,
    BC: TensorContractBackend<D, f64>,
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar + symtn_tensors::RecouplingCoefficientAction<f64>,
{
    let _ = context;
    let out = inv_into_mf(engine, dense, &input.dynamic())?;
    typed_from_bound_factor(out)
}

/// Context-free inverse execution into a caller-admitted swapped output space,
/// in every fusion mode: the sector routing and one dense LU solve per
/// nonempty coupled sector, all of them one
/// [`symtn_dense::DenseFactorization::Inv`] destination batch writing the
/// output regions in place: TensorKit's `inv` per block (the identity in the
/// output block, then an in-place LU solve), `O(n^3)` per `n x n` sector.
///
/// # Errors
///
/// [`OperationError::SpaceMismatch`] for a non-square stored sector or an
/// output whose sectors or tree bases do not transpose the input's, before
/// any dense work; otherwise the dense solve's error of the first failing
/// sector in sector order (an exactly singular sector is the provider's
/// numerical failure).
///
/// # Preconditions
///
/// The caller must have checked `codomain ≅ domain` per coupled sector,
/// through the mode's factor-space authority
/// ([`FactorSpaceAuthority::isomorphic`](crate::seam::FactorSpaceAuthority::isomorphic));
/// the facade is that admitting caller. A violation is not reliably detected
/// here: a non-square stored block is refused, but a coupled sector stored
/// on only one side is not, and the result is then the inverse on the stored
/// sector intersection rather than an error.
pub(crate) fn inv_direct_into_dyn<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundDynamicTensorRef<'_, R, D>,
    output_space: symtn_tensors::BoundDynamicFusionMapSpace<R>,
) -> Result<BoundDynFactor<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    D: FactorScalar,
{
    inverse_by_sector_dyn_into(engine, dense, input, output_space)
}

/// Context-free pseudo-inverse into a caller-admitted swapped output space, in
/// every fusion mode.
///
/// # Preconditions
///
/// None on the operand's shape: a pseudo-inverse is defined for every map, so
/// no isomorphism is assumed. `output_space` must be the operand's swapped
/// space on its provider, which this seam validates.
pub(crate) fn pinv_direct_into_dyn<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundDynamicTensorRef<'_, R, D>,
    output_space: symtn_tensors::BoundDynamicFusionMapSpace<R>,
    rcond: f64,
) -> Result<BoundDynFactor<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    D: FactorScalar,
{
    validate_pinv_rcond(rcond)?;
    pinv_by_sector_dyn_into(engine, dense, input, output_space, rcond)
}

/// Context-free pseudo-inverse of the logical adjoint of `parent`, read in
/// place, into a caller-admitted output space (`parent`'s hom space).
fn pinv_adjoint_parent_direct_into_dyn<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    parent: &BoundDynamicTensorRef<'_, R, D>,
    output_space: symtn_tensors::BoundDynamicFusionMapSpace<R>,
    rcond: f64,
) -> Result<BoundDynFactor<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    D: FactorScalar,
{
    validate_pinv_rcond(rcond)?;
    pinv_adjoint_by_sector_dyn_into(engine, dense, parent, output_space, rcond)
}

/// Context-free dynamic-rank left solve into a caller-admitted output space.
///
/// Categorical preflight and destination admission belong to the caller; this
/// seam validates the rule identities, the codomains and the complete storage
/// route before allocating output or executing any dense solve.
///
/// # Preconditions
///
/// The caller must have checked that the divisor's `codomain ≅ domain` per
/// coupled sector, through the mode's factor-space authority
/// ([`FactorSpaceAuthority::isomorphic`](crate::seam::FactorSpaceAuthority::isomorphic));
/// the facade is that admitting caller. A violation is not reliably detected
/// here: a non-square stored divisor block is refused, but a coupled sector
/// stored on only one side is not, and the result is then the solve on the
/// stored sector intersection rather than an error.
pub(crate) fn solve_left_direct_into_dyn<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    divisor: &BoundDynamicTensorRef<'_, R, D>,
    rhs: &BoundDynamicTensorRef<'_, R, D>,
    output_space: symtn_tensors::BoundDynamicFusionMapSpace<R>,
) -> Result<BoundDynFactor<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    D: FactorScalar,
{
    solve_left_by_sector_dyn_into(engine, dense, divisor, rhs, output_space)
}

/// The storage a matrix function reads. A dense route writes its result in
/// `output_space`, the layout its caller admitted; a compact diagonal stays
/// on its own space.
pub enum MatrixFunctionSource<'a, R, D> {
    Dense {
        input: BoundDynamicTensorRef<'a, R, D>,
        output_space: BoundDynamicFusionMapSpace<R>,
    },
    /// The adjoint of the dense `parent`, read in place. Only
    /// [`op::Pinv`] has a lazy-adjoint route; the other operations refuse it
    /// before any lease or value scan.
    AdjointOf {
        parent: BoundDynamicTensorRef<'a, R, D>,
        output_space: BoundDynamicFusionMapSpace<R>,
    },
    /// A compact diagonal its caller admitted. Only [`op::Pinv`] has a
    /// compact route; the other operations refuse it before any lease or
    /// value scan.
    Diagonal {
        space: &'a BoundDynamicFusionMapSpace<R>,
        spectrum: &'a [SectorSpectrum<D>],
    },
}

/// One matrix function (exp, inv, pinv, solve), chosen by an [`op`] value;
/// its result type is fixed per operation.
pub trait MatrixFunctionOp<R, D: FactorScalar>: Apply<R, D> {
    type Output;
}

/// The one entry of the matrix functions: `op` of `source`. Only a dense
/// route leases an executor from `lease`, and it runs its whole body inside
/// that lease.
///
/// | Op | `Dense` | `AdjointOf` | `Diagonal` |
/// |---|---|---|---|
/// | [`op::Exp`] | `exp(input)` | refused | refused |
/// | [`op::Inv`] | `input^-1` | refused | refused |
/// | [`op::Solve`] | `input \ rhs` | refused | refused |
/// | [`op::Pinv`] | `input^+` | `(parent^H)^+` | `spectrum^+` |
///
/// A refused source is an
/// [`OperationError::Internal`], before any lease or
/// value scan.
///
/// # Preconditions
///
/// - A dense `output_space` is the result's layout on the input's provider:
///   the input's hom space for exp and for the adjoint pseudo-inverse (the
///   parent's), the swapped hom space for inv and pinv, and
///   `domain(input) <- domain(rhs)` for solve. The caller admits it; each
///   route keeps its own layout checks, and only pinv and solve also compare
///   its provider with the input's.
/// - [`op::Inv`] and [`op::Solve`] require `codomain ≅ domain` of `input`
///   per coupled sector, checked by the caller through the mode's
///   factor-space authority
///   ([`FactorSpaceAuthority::isomorphic`](crate::seam::FactorSpaceAuthority::isomorphic));
///   the facade is that admitting caller. A violation is not reliably
///   detected here: a non-square stored block is refused, but a coupled
///   sector stored on only one side is not, and the result is then the
///   inverse or solve on the stored sector intersection rather than an
///   error.
/// - A `Diagonal` source is structurally admitted by its caller
///   ([`admit_compact_diagonal`](crate::seam::admit_compact_diagonal)), and
///   its pseudo-inverse relies on the caller's check of
///   [`op::Pinv::rcond`]; the dense pseudo-inverse routes check `rcond`
///   themselves.
///
/// The execution hook behind it takes a token only this crate constructs,
/// so a generic bound on the public trait does not reach it:
///
/// ```compile_fail,E0308
/// use symtn_matrixalgebra::seam::{ExecutorLease, MatrixFunctionOp, MatrixFunctionSource};
/// use symtn_matrixalgebra::FactorScalar;
///
/// fn bypass<O: MatrixFunctionOp<R, D>, L: ExecutorLease, R, D: FactorScalar>(
///     engine: &mut dyn symtn_dense::Engine,
///     lease: L,
///     op: O,
///     source: MatrixFunctionSource<'_, R, D>,
/// ) {
///     let _ = O::apply(op, (), engine, lease, source);
/// }
/// ```
pub fn matrix_function<O, L, R, D>(
    engine: &mut dyn Engine,
    lease: L,
    op: O,
    source: MatrixFunctionSource<'_, R, D>,
) -> Result<O::Output, OperationError>
where
    O: MatrixFunctionOp<R, D>,
    L: ExecutorLease,
    D: FactorScalar,
{
    op.apply(TOKEN, engine, lease, source)
}

fn no_route(message: &'static str) -> OperationError {
    OperationError::Internal { message }
}

/// The source dispatch of exp, inv and solve, which have a dense route
/// only.
fn dense_only<L, R, D, T>(
    engine: &mut dyn Engine,
    lease: L,
    source: MatrixFunctionSource<'_, R, D>,
    run: impl FnOnce(
        &mut dyn Engine,
        &mut L::Executor,
        &BoundDynamicTensorRef<'_, R, D>,
        BoundDynamicFusionMapSpace<R>,
    ) -> Result<T, OperationError>,
) -> Result<T, OperationError>
where
    L: ExecutorLease,
{
    match source {
        MatrixFunctionSource::Dense {
            input,
            output_space,
        } => lease.run(|dense| run(engine, dense, &input, output_space)),
        MatrixFunctionSource::AdjointOf { .. } => Err(no_route(
            "this matrix function has no lazy-adjoint route; materialize or redirect the adjoint",
        )),
        MatrixFunctionSource::Diagonal { .. } => Err(no_route(
            "this matrix function has no compact route; its caller maps the diagonal",
        )),
    }
}

impl<R, D: FactorScalar> MatrixFunctionOp<R, D> for op::Exp {
    type Output = BoundDynFactor<R, D>;
}

impl<R, D: FactorScalar> Apply<R, D> for op::Exp {
    fn apply<L: ExecutorLease>(
        self,
        _: Token,
        engine: &mut dyn Engine,
        lease: L,
        source: MatrixFunctionSource<'_, R, D>,
    ) -> Result<<Self as MatrixFunctionOp<R, D>>::Output, OperationError> {
        dense_only(engine, lease, source, exp_direct_into_dyn)
    }
}

impl<R, D: FactorScalar> MatrixFunctionOp<R, D> for op::Inv {
    type Output = BoundDynFactor<R, D>;
}

impl<R, D: FactorScalar> Apply<R, D> for op::Inv {
    fn apply<L: ExecutorLease>(
        self,
        _: Token,
        engine: &mut dyn Engine,
        lease: L,
        source: MatrixFunctionSource<'_, R, D>,
    ) -> Result<<Self as MatrixFunctionOp<R, D>>::Output, OperationError> {
        dense_only(engine, lease, source, inv_direct_into_dyn)
    }
}

impl<R, D: FactorScalar> MatrixFunctionOp<R, D> for op::Solve<'_, R, D> {
    type Output = BoundDynFactor<R, D>;
}

impl<R, D: FactorScalar> Apply<R, D> for op::Solve<'_, R, D> {
    fn apply<L: ExecutorLease>(
        self,
        _: Token,
        engine: &mut dyn Engine,
        lease: L,
        source: MatrixFunctionSource<'_, R, D>,
    ) -> Result<<Self as MatrixFunctionOp<R, D>>::Output, OperationError> {
        dense_only(engine, lease, source, |engine, dense, divisor, output| {
            solve_left_direct_into_dyn(engine, dense, divisor, &self.rhs, output)
        })
    }
}

impl<R, D: FactorScalar, F: Fn(D) -> D> MatrixFunctionOp<R, D> for op::Pinv<F> {
    type Output = FactorOutput<R, D>;
}

impl<R, D: FactorScalar, F: Fn(D) -> D> Apply<R, D> for op::Pinv<F> {
    fn apply<L: ExecutorLease>(
        self,
        _: Token,
        engine: &mut dyn Engine,
        lease: L,
        source: MatrixFunctionSource<'_, R, D>,
    ) -> Result<<Self as MatrixFunctionOp<R, D>>::Output, OperationError> {
        let rcond = self.rcond;
        match source {
            MatrixFunctionSource::Dense {
                input,
                output_space,
            } => lease
                .run(|dense| pinv_direct_into_dyn(engine, dense, &input, output_space, rcond))
                .map(FactorOutput::Dense),
            MatrixFunctionSource::AdjointOf {
                parent,
                output_space,
            } => lease
                .run(|dense| {
                    pinv_adjoint_parent_direct_into_dyn(engine, dense, &parent, output_space, rcond)
                })
                .map(FactorOutput::Dense),
            MatrixFunctionSource::Diagonal { space, spectrum } => {
                pinv_diagonal_spectrum(spectrum, rcond, self.reciprocal).map(|values| {
                    FactorOutput::Diagonal {
                        space: space.clone(),
                        values,
                    }
                })
            }
        }
    }
}

// Test fixtures: each seam into the multiplicity-free layout derived from the
// operation's hom space, with no categorical preflight — that belongs to the
// facade; the `_into` seams validate their own operands and output.

#[cfg(test)]
fn mf_output<R, D>(
    input: &BoundDynamicTensorRef<'_, R, D>,
    homspace: symtn_core::FusionTreeHomSpace,
) -> Result<symtn_tensors::BoundDynamicFusionMapSpace<R>, OperationError>
where
    R: MultiplicityFreeRigidSymbols,
{
    crate::factorize::multiplicity_free_output_space(input.space(), homspace)
}

#[cfg(test)]
fn swapped(homspace: &symtn_core::FusionTreeHomSpace) -> symtn_core::FusionTreeHomSpace {
    symtn_core::FusionTreeHomSpace::new(homspace.domain().clone(), homspace.codomain().clone())
}

#[cfg(test)]
pub(crate) fn exp_into_mf<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundDynamicTensorRef<'_, R, D>,
) -> Result<BoundDynFactor<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar,
{
    let output = mf_output(input, input.space().space().homspace().clone())?;
    exp_direct_into_dyn(engine, dense, input, output)
}

#[cfg(test)]
pub(crate) fn inv_into_mf<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundDynamicTensorRef<'_, R, D>,
) -> Result<BoundDynFactor<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar,
{
    let output = mf_output(input, swapped(input.space().space().homspace()))?;
    inv_direct_into_dyn(engine, dense, input, output)
}

#[cfg(test)]
pub(crate) fn pinv_into_mf<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundDynamicTensorRef<'_, R, D>,
    rcond: f64,
) -> Result<BoundDynFactor<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar,
{
    let output = mf_output(input, swapped(input.space().space().homspace()))?;
    pinv_direct_into_dyn(engine, dense, input, output, rcond)
}

#[cfg(test)]
pub(crate) fn pinv_adjoint_parent_into_mf<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    parent: &BoundDynamicTensorRef<'_, R, D>,
    rcond: f64,
) -> Result<BoundDynFactor<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar,
{
    let output = mf_output(parent, parent.space().space().homspace().clone())?;
    pinv_adjoint_parent_direct_into_dyn(engine, dense, parent, output, rcond)
}

#[cfg(test)]
pub(crate) fn solve_left_into_mf<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    divisor: &BoundDynamicTensorRef<'_, R, D>,
    rhs: &BoundDynamicTensorRef<'_, R, D>,
) -> Result<BoundDynFactor<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar,
{
    let output = mf_output(
        divisor,
        symtn_core::FusionTreeHomSpace::new(
            divisor.space().space().homspace().domain().clone(),
            rhs.space().space().homspace().domain().clone(),
        ),
    )?;
    solve_left_direct_into_dyn(engine, dense, divisor, rhs, output)
}
