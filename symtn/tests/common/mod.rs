//! Literal lazy-adjoint oracles shared by the multiplicity-free and checked
//! Generic integration tests.
//!
//! Everything here works on public snapshots (fusion trees, block geometry and
//! the flat payload) so the expected values never pass through the production
//! adjoint kernel under test.

#![allow(dead_code)]

use symtn::typed::BlockFusionTrees;

/// Variant predicates on a typed `Result`, so a test asserts which error it
/// got and not only that there was one. `InvalidArgument` is stringly: only
/// its reason is matched.
pub trait ErrorKind {
    /// The dense backend (here: a broken CPU engine) refused the call.
    fn is_backend_failure(&self) -> bool;
    /// The operation is unsupported for this storage form.
    fn is_unsupported(&self) -> bool;
    /// `InvalidArgument` whose reason contains `reason`.
    fn is_invalid_argument(&self, reason: &str) -> bool;
    /// A batch operand or plan differs in signature.
    fn is_batch_signature_mismatch(&self) -> bool;
}

impl<T> ErrorKind for Result<T, symtn::typed::Error> {
    fn is_backend_failure(&self) -> bool {
        matches!(
            self,
            Err(symtn::typed::Error::Operation(operation))
                if matches!(
                    **operation,
                    symtn::typed::OperationError::Dense(symtn_dense::DenseError::Backend { .. })
                )
        )
    }

    fn is_unsupported(&self) -> bool {
        matches!(self, Err(symtn::typed::Error::Unsupported { .. }))
    }

    fn is_invalid_argument(&self, reason: &str) -> bool {
        matches!(self, Err(symtn::typed::Error::InvalidArgument(text)) if text.contains(reason))
    }

    fn is_batch_signature_mismatch(&self) -> bool {
        matches!(
            self,
            Err(symtn::typed::Error::BatchSignatureMismatch { .. })
        )
    }
}

pub struct BlockGeometry {
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
    pub offset: usize,
}

pub struct Snapshot<S, D> {
    pub nout: usize,
    pub blocks: Vec<(BlockFusionTrees<S>, BlockGeometry)>,
    pub data: Vec<D>,
}

/// Snapshots a `TensorMap` through its public block API.
#[macro_export]
macro_rules! snapshot {
    ($engine:ident, $tensor:expr) => {{
        let tensor = &$tensor;
        $crate::common::Snapshot {
            nout: tensor.codomain_rank(),
            blocks: (0..tensor.subblock_count())
                .map(|index| {
                    let block = tensor.subblock(index).unwrap();
                    (
                        tensor.subblock_fusion_trees(index).unwrap(),
                        $crate::common::BlockGeometry {
                            shape: block.shape().to_vec(),
                            strides: block.strides().to_vec(),
                            offset: block.offset(),
                        },
                    )
                })
                .collect(),
            data: tensor
                .materialize($engine)
                .unwrap()
                .dense_data()
                .unwrap()
                .to_vec(),
        }
    }};
}

/// Explicit odometer over a dense rectangle, innermost axis first.
pub fn for_each_index(shape: &[usize], mut visit: impl FnMut(&[usize])) {
    if shape.contains(&0) {
        return;
    }
    let mut index = vec![0usize; shape.len()];
    loop {
        visit(&index);
        let mut axis = 0;
        loop {
            if axis == shape.len() {
                return;
            }
            index[axis] += 1;
            if index[axis] < shape[axis] {
                break;
            }
            index[axis] = 0;
            axis += 1;
        }
    }
}

pub fn linear(geometry: &BlockGeometry, index: &[usize]) -> usize {
    geometry.offset
        + index
            .iter()
            .zip(&geometry.strides)
            .map(|(&i, &s)| i * s)
            .sum::<usize>()
}

/// `parent` is the dagger of `lazy`'s block: codomain and domain trees swap.
pub fn is_adjoint_pair<S: PartialEq>(
    lazy: &BlockFusionTrees<S>,
    parent: &BlockFusionTrees<S>,
) -> bool {
    lazy.coupled() == parent.coupled()
        && lazy.codomain_uncoupled() == parent.domain_uncoupled()
        && lazy.codomain_innerlines() == parent.domain_innerlines()
        && lazy.codomain_vertices() == parent.domain_vertices()
        && lazy.domain_uncoupled() == parent.codomain_uncoupled()
        && lazy.domain_innerlines() == parent.codomain_innerlines()
        && lazy.domain_vertices() == parent.codomain_vertices()
}

/// The element-wise adjoint kernel as a literal formula:
/// `L[b, x] = conj(P[s(b), pi(x)])` where `s` swaps the codomain/domain trees
/// and `pi` swaps the dense axis halves (`x[..nin]` addresses the parent's
/// domain axes, `x[nin..]` its codomain axes).
pub fn literal_adjoint_payload<S: PartialEq, D: Copy + Default>(
    parent: &Snapshot<S, D>,
    lazy: &Snapshot<S, D>,
    conj: impl Fn(D) -> D,
) -> Vec<D> {
    // The lazy codomain is the parent domain: the split of `x` is at the
    // parent's `nin == lazy.nout`.
    let parent_nout = parent.nout;
    let split = lazy.nout;
    let mut result = vec![D::default(); lazy.data.len()];
    for (trees, geometry) in &lazy.blocks {
        let (_, source) = parent
            .blocks
            .iter()
            .find(|(candidate, _)| is_adjoint_pair(trees, candidate))
            .expect("every lazy block has exactly one swapped parent block");
        for_each_index(&geometry.shape, |x| {
            let source_position = source.offset
                + x[split..]
                    .iter()
                    .zip(&source.strides[..parent_nout])
                    .map(|(&i, &s)| i * s)
                    .sum::<usize>()
                + x[..split]
                    .iter()
                    .zip(&source.strides[parent_nout..])
                    .map(|(&i, &s)| i * s)
                    .sum::<usize>();
            result[linear(geometry, x)] = conj(parent.data[source_position]);
        });
    }
    result
}

/// Blockwise equality by fusion trees, independent of block order or layout.
pub fn assert_same_tensor<S: PartialEq + std::fmt::Debug, D: Copy + std::fmt::Debug>(
    actual: &Snapshot<S, D>,
    expected: &Snapshot<S, D>,
    close: impl Fn(D, D) -> bool,
) {
    assert_eq!(actual.nout, expected.nout);
    assert_eq!(actual.blocks.len(), expected.blocks.len());
    for (trees, geometry) in &actual.blocks {
        let (_, other) = expected
            .blocks
            .iter()
            .find(|(candidate, _)| candidate == trees)
            .unwrap_or_else(|| panic!("missing block {trees:?}"));
        assert_eq!(geometry.shape, other.shape, "block {trees:?}");
        for_each_index(&geometry.shape, |x| {
            let a = actual.data[linear(geometry, x)];
            let e = expected.data[linear(other, x)];
            assert!(close(a, e), "block {trees:?} at {x:?}: {a:?} != {e:?}");
        });
    }
}

/// TensorKit `tr`: `sum_c dim(c) * tr(b_c)` over the blocks whose codomain and
/// domain trees coincide, pairing codomain axis `i` with domain axis `nout+i`.
pub fn literal_weighted_trace<S: PartialEq, D: Copy>(
    tensor: &Snapshot<S, D>,
    dim: impl Fn(&S) -> f64,
    mut accumulate: impl FnMut(D, f64),
) {
    for (trees, geometry) in &tensor.blocks {
        if trees.codomain_uncoupled() != trees.domain_uncoupled()
            || trees.codomain_innerlines() != trees.domain_innerlines()
            || trees.codomain_vertices() != trees.domain_vertices()
        {
            continue;
        }
        let weight = dim(trees.coupled());
        for_each_index(&geometry.shape[..tensor.nout], |i| {
            let position = geometry.offset
                + i.iter()
                    .enumerate()
                    .map(|(axis, &c)| {
                        c * (geometry.strides[axis] + geometry.strides[tensor.nout + axis])
                    })
                    .sum::<usize>();
            accumulate(tensor.data[position], weight);
        });
    }
}

/// Permutes the axes of a row-major dense array: axis `k` of the output is
/// axis `perm[k]` of the input.
///
/// This is the whole of the physical-basis oracle for a bosonic permute that
/// stays within the codomain and within the domain — the reduced-block replay
/// may have to recouple to produce it, but the physical array only moves.
/// Shared so the Host pin (`typed_transform_host_side.rs`) and the device
/// gate (`typed_cuda_transform.rs`) compare against one definition.
pub fn permute_dense<D: Copy>(shape: &[usize], data: &[D], perm: &[usize]) -> (Vec<usize>, Vec<D>) {
    let out_shape: Vec<usize> = perm.iter().map(|&axis| shape[axis]).collect();
    let strides = |shape: &[usize]| {
        let mut strides = vec![1usize; shape.len()];
        for axis in (0..shape.len().saturating_sub(1)).rev() {
            strides[axis] = strides[axis + 1] * shape[axis + 1];
        }
        strides
    };
    let in_strides = strides(shape);
    let out_strides = strides(&out_shape);
    let total: usize = out_shape.iter().product();
    let mut out = Vec::with_capacity(total);
    for flat in 0..total {
        let mut source = 0usize;
        for (axis, &source_axis) in perm.iter().enumerate() {
            let index = (flat / out_strides[axis]) % out_shape[axis].max(1);
            source += index * in_strides[source_axis];
        }
        out.push(data[source]);
    }
    (out_shape, out)
}

// ---------------------------------------------------------------------------
// Device payload harness (`cuda` only)
// ---------------------------------------------------------------------------

/// `$body` on the Host tensor `$host` (receiver `$t`, engine `$e` =
/// `$engine`) and on its copy placed on `$cuda`: `(device result read back
/// to the Host, Host result)`. The body is written once and expanded
/// against both receiver types, so the two calls cannot drift.
#[allow(unused_macros)]
macro_rules! device_and_host {
    ($engine:ident, $cuda:ident, $host:expr, |$e:ident, $t:ident| $body:expr) => {{
        let host_source = &$host;
        let device_source = host_source.place($cuda).unwrap();
        let expected = {
            let $e: &mut dyn symtn::typed::Engine = &mut *$engine;
            let $t = host_source;
            $body
        }
        .unwrap();
        let actual = {
            let $e: &mut dyn symtn::typed::Engine = &mut *$cuda;
            let $t = &device_source;
            $body
        }
        .unwrap()
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
        (actual, expected)
    }};
}

/// TensorKit's argument-free `transpose(t)` of `$tensor` on `$engine`
/// ([`crate::fixtures::full_rotation`]).
#[allow(unused_macros)]
macro_rules! full_transpose {
    ($engine:ident, $tensor:expr) => {{
        let tensor = &$tensor;
        let (codomain_axes, domain_axes) = crate::fixtures::full_rotation(tensor);
        tensor.transpose($engine, &codomain_axes, &domain_axes)
    }};
}

/// Every admitted device payload dtype, with the comparisons the payload
/// suites need.
///
/// It lives here rather than in one test binary because several suites are
/// generic over exactly this set — the device single-precision suites, the device general contraction and its ungated Host oracle
/// pin — and a second copy is a second place for `EPS` or a conversion to
/// drift. It needs no device, so a Host pin can share it; [`DevicePayload`]
/// adds the device bound.
///
/// `entry` never receives an un-suffixed float literal in a single-precision
/// context: the caller passes `f64` and each impl performs its own conversion,
/// which is also what keeps the fixtures dyadic and therefore exact.
pub trait Payload:
    symtn::typed::TensorScalar + Copy + PartialEq + std::fmt::Debug + crate::numerics::Numeric
{
    const NAME: &'static str;

    fn entry(real: f64, imaginary: f64) -> Self;
    fn parts(self) -> (f64, f64);

    fn distance(self, other: Self) -> f64 {
        let (ar, ai) = self.parts();
        let (br, bi) = other.parts();
        ((ar - br).powi(2) + (ai - bi).powi(2)).sqrt()
    }

    fn magnitude(self) -> f64 {
        let (re, im) = self.parts();
        (re * re + im * im).sqrt()
    }
}

impl Payload for f64 {
    const NAME: &'static str = "f64";

    fn entry(real: f64, _imaginary: f64) -> Self {
        real
    }

    fn parts(self) -> (f64, f64) {
        (self, 0.0)
    }
}

impl Payload for num_complex::Complex64 {
    const NAME: &'static str = "c64";

    fn entry(real: f64, imaginary: f64) -> Self {
        Self::new(real, imaginary)
    }

    fn parts(self) -> (f64, f64) {
        (self.re, self.im)
    }
}

impl Payload for f32 {
    const NAME: &'static str = "f32";

    fn entry(real: f64, _imaginary: f64) -> Self {
        real as f32
    }

    fn parts(self) -> (f64, f64) {
        (f64::from(self), 0.0)
    }
}

impl Payload for num_complex::Complex32 {
    const NAME: &'static str = "c32";

    fn entry(real: f64, imaginary: f64) -> Self {
        Self::new(real as f32, imaginary as f32)
    }

    fn parts(self) -> (f64, f64) {
        (f64::from(self.re), f64::from(self.im))
    }
}

/// A [`Payload`] the device admits.
#[cfg(feature = "cuda")]
pub trait DevicePayload: Payload + symtn::typed::CudaPayload {}

#[cfg(feature = "cuda")]
impl<D: Payload + symtn::typed::CudaPayload> DevicePayload for D {}

/// Symmetry providers the device generic bodies are instantiated over.
#[cfg(feature = "cuda")]
pub trait DeviceRule:
    symtn::sector::TypedSectorAdmission<
        Sector = <Self as symtn::sector::SectorCodec>::Sector,
        Error = symtn::typed::FusionAlgebraError,
        Mode = symtn::sector::MultiplicityFreeAdmissionMode,
    > + symtn::sector::MultiplicityFreeRigidSymbols<Scalar = f64>
    + symtn::sector::CheckedFusionAlgebra
    + symtn::sector::SectorCodec
{
}

#[cfg(feature = "cuda")]
impl<R> DeviceRule for R where
    R: symtn::sector::TypedSectorAdmission<
            Sector = <R as symtn::sector::SectorCodec>::Sector,
            Error = symtn::typed::FusionAlgebraError,
            Mode = symtn::sector::MultiplicityFreeAdmissionMode,
        > + symtn::sector::MultiplicityFreeRigidSymbols<Scalar = f64>
        + symtn::sector::CheckedFusionAlgebra
        + symtn::sector::SectorCodec
{
}

/// The CUDA engine of the device suites, on device 0.
#[cfg(feature = "cuda")]
pub fn cuda_engine() -> symtn::typed::CudaEngine {
    symtn::typed::CudaEngine::open(symtn::typed::CudaDeviceId::from_ordinal(0))
        .expect("CUDA device 0 must be available for the device suite")
}

/// Recoupling routes a device suite runs a transform on: the device's own
/// prices, every Multi block recoupled in the kernel, every one through the
/// GEMM route, and the blocks of more than `mixed` destination × source ×
/// element multiply-adds through the GEMM route beside the rest recoupled in
/// the kernel.
#[cfg(feature = "cuda")]
pub fn recoupling_routes(
    mixed: f64,
) -> [(&'static str, Option<symtn_dense::cost::CudaRecoupleCosts>); 4] {
    // One nanosecond per in-kernel multiply-add and `block_ns` per buffered
    // block beside free traffic; with the free vendor GEMMs of
    // `routed_cuda_engine`, buffered exactly when `rows·cols·n > block_ns`.
    let priced = |block_ns| symtn_dense::cost::CudaRecoupleCosts {
        tau_direct_traffic_ns: 0.0,
        tau_direct_mac_ns: 1.0,
        tau_direct_strided_mac_ns: 1.0,
        tau_row_ns: 0.0,
        tau_move_ns: 0.0,
        block_ns,
        stage_ns: 0.0,
    };
    [
        ("device prices", None),
        ("all direct", Some(priced(f64::INFINITY))),
        ("all buffered", Some(priced(0.0))),
        ("mixed", Some(priced(mixed))),
    ]
}

/// Checks the route a [`recoupling_routes`] run took from its GEMM
/// submissions `gemms`: none on the device's prices (the suites' blocks are
/// far below one vendor GEMM's price on the device's GEMM model) or in the
/// kernel, some on the all-buffered
/// route, and on the mixed route some but fewer than the all-buffered run of
/// the same calls submitted (`all_buffered`, from the routes' fixed order).
#[cfg(feature = "cuda")]
pub fn assert_recoupling_route(what: &str, route: &str, gemms: u64, all_buffered: Option<u64>) {
    match (route, all_buffered) {
        ("device prices" | "all direct", _) => {
            assert_eq!(gemms, 0, "{what}: recoupled in the kernel")
        }
        ("all buffered", _) => assert!(gemms > 0, "{what}: recoupled by GEMMs"),
        (_, Some(all)) => assert!(
            0 < gemms && gemms < all,
            "{what}: some blocks by GEMM, not all: {gemms} of {all}"
        ),
        (_, None) => panic!("{what}: the mixed route runs after the all-buffered one"),
    }
}

/// A CUDA engine on device 0 whose structures price recoupling with `costs`:
/// the device's own recoupling and GEMM prices for `None`, else `costs`
/// with free vendor GEMMs, so the thresholds of [`recoupling_routes`] are
/// exact.
#[cfg(feature = "cuda")]
pub fn routed_cuda_engine(
    costs: Option<symtn_dense::cost::CudaRecoupleCosts>,
) -> symtn::typed::CudaEngine {
    let mut engine = cuda_engine();
    let gemm = costs.map(|_| symtn_dense::cost::CudaGroupedGemmCosts::ALL_INDIVIDUAL);
    symtn_operations::set_cuda_recouple_costs(&mut engine, costs);
    symtn_operations::set_cuda_grouped_gemm_costs(&mut engine, gemm);
    engine
}

/// The SU(N) irrep of Dynkin labels `labels`, N = `labels.len() + 1`.
pub fn su_irrep(labels: &[i64]) -> symtn::sector::LieIrrep {
    fusion_symbols::lie::LieGroup::new(fusion_symbols::lie::GroupId::su(labels.len() + 1).unwrap())
        .unwrap()
        .irrep(labels)
        .unwrap()
}

/// The first Dynkin label of an SU(N) sector: twice the spin for SU(2).
pub fn sun_spin(sector: &symtn::sector::LieIrrep) -> usize {
    sector.dynkin().next().unwrap() as usize
}

/// The process-global completed-transformer cache (`symtn::cache`).
pub fn completed_transformers() -> symtn::cache::StructureCacheInfo {
    symtn::cache::stats()
        .into_iter()
        .find(|info| info.kind() == symtn::cache::StructureCacheKind::CompletedTreeTransformer)
        .expect("every structure cache kind reports")
}

/// The process-global structure cache of `kind` (`symtn::cache`).
pub fn structure_cache_info(
    kind: symtn::cache::StructureCacheKind,
) -> symtn::cache::StructureCacheInfo {
    symtn::cache::stats()
        .into_iter()
        .find(|info| info.kind() == kind)
        .unwrap()
}

/// A tree's labels as `spin` maps them, written out, so trees of two
/// providers compare as text.
pub fn twice<S>(trees: &BlockFusionTrees<S>, spin: impl Fn(&S) -> usize) -> String {
    let map = |labels: &[S]| labels.iter().map(&spin).collect::<Vec<_>>();
    format!(
        "{:?}",
        (
            map(trees.codomain_uncoupled()),
            map(trees.codomain_innerlines()),
            map(trees.domain_uncoupled()),
            map(trees.domain_innerlines()),
            spin(trees.coupled()),
        )
    )
}

/// A value fixed by the block key and local index only, so both SU(2)
/// providers fill the same reduced entries.
pub fn value(key: &str, index: &[usize]) -> f64 {
    let hash = format!("{key}{index:?}")
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        });
    ((hash % 2001) as f64 - 1000.0) / 257.0
}

/// The real fill of a rank-2 block, in 0-based degeneracy coordinates.
pub fn real_fill(indices: &[usize]) -> f64 {
    1.0 + 0.5 * indices[0] as f64 - 0.25 * indices[1] as f64
}

/// [`real_fill`] with an imaginary part.
pub fn complex_fill(indices: &[usize]) -> num_complex::Complex64 {
    num_complex::Complex64::new(
        real_fill(indices),
        0.5 + 0.125 * indices[0] as f64 + 0.375 * indices[1] as f64,
    )
}

/// Fills for `TensorMap::from_subblock_fn` that depend on the index only.
pub mod subblock_fill {
    use num_complex::Complex64;

    pub fn real_fill(
        _trees: &symtn::typed::BlockFusionTrees<impl std::fmt::Debug>,
        idx: &[usize],
    ) -> f64 {
        let mut value = 0.37;
        for (axis, &index) in idx.iter().enumerate() {
            value = value * 1.7 + (index as f64 + 1.0) * (axis as f64 + 2.0);
        }
        value
    }

    pub fn complex_fill(
        trees: &symtn::typed::BlockFusionTrees<impl std::fmt::Debug>,
        idx: &[usize],
    ) -> Complex64 {
        let re = real_fill(trees, idx);
        Complex64::new(re, -0.5 * re + 0.25)
    }
}

/// A deterministic but structureless fill, so a spectrum carries no pattern
/// a magnitude-driven policy could accidentally reproduce.
pub fn fill(state: &mut u64) -> f64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
    ((*state >> 33) as f64) / (u32::MAX as f64) - 0.5
}

/// Non-vacuity, weak form: the operation moved the payload, so a device
/// replay that wrote nothing at all could not pass.
pub fn assert_moved<D: Payload>(source: &[D], transformed: &[D], what: &str) {
    assert_eq!(source.len(), transformed.len(), "{what}: length");
    assert!(
        source.iter().zip(transformed).any(|(a, b)| a != b),
        "{what} [{}]: the operation left the payload identical",
        D::NAME
    );
}

/// Each entry's `(re, im)` bit patterns, every NaN folded to one: generated
/// NaN bits differ between the Host and the device.
pub fn folded_bits<D: Payload>(values: &[D]) -> Vec<[u64; 2]> {
    values
        .iter()
        .map(|&value| {
            let (re, im) = value.parts();
            [
                crate::numerics::nan_folded_bits(re),
                crate::numerics::nan_folded_bits(im),
            ]
        })
        .collect()
}

/// The bit patterns of `data`.
pub fn bits(data: &[f64]) -> Vec<u64> {
    data.iter().map(|value| value.to_bits()).collect()
}

pub fn one() -> num_complex::Complex64 {
    num_complex::Complex64::new(1.0, 0.0)
}

/// `count` consecutive integers centred on zero.
pub fn centered(count: i32) -> impl Iterator<Item = i32> {
    (0..count).map(move |i| i - (count - 1) / 2)
}

/// Column-major strides of a dense `shape`.
pub fn column_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = Vec::with_capacity(shape.len());
    let mut running = 1;
    for &dim in shape {
        strides.push(running);
        running *= dim;
    }
    strides
}

/// The fermion-parity leg `even^2 + odd`, or its dual.
pub fn fz2_leg(dual: bool) -> symtn::typed::GradedSpace<symtn::sector::FermionParityFusionRule> {
    let space = symtn::typed::GradedSpace::new(
        symtn::sector::FermionParityFusionRule,
        [
            (symtn::sector::FermionParityIrrep::EVEN, 2),
            (symtn::sector::FermionParityIrrep::ODD, 1),
        ],
    )
    .unwrap();
    if dual {
        space.dual().unwrap()
    } else {
        space
    }
}

/// `lhs[1]` with `rhs[0]`: the composition `x ∘ y` of two maps, as a planar
/// contraction.
pub const COMPOSE: symtn::typed::ContractSpec<'static> =
    symtn::typed::ContractSpec::new(&[1], &[0], &[0], &[1]);

/// The typed cause of a checked Generic failure: the
/// [`source`](std::error::Error::source) of `error` when it has type `T`
/// (a `CheckedGeneric*Error` of the rule's provider error).
pub fn cause<T: std::error::Error + 'static>(error: &symtn::typed::Error) -> Option<&T> {
    std::error::Error::source(error)?.downcast_ref()
}

/// [`cause`] of an `Error::CheckedGenericStructure`, with the provider error
/// type inferred from the pattern it is matched against.
pub fn structure_cause<E: std::error::Error + 'static>(
    error: &symtn::typed::Error,
) -> Option<&symtn::typed::CheckedGenericStructureError<E>> {
    cause(error)
}

/// [`cause`] of an `Error::CheckedGenericPlan`.
pub fn plan_cause<E: std::error::Error + 'static>(
    error: &symtn::typed::Error,
) -> Option<&symtn::typed::CheckedGenericPlanError<E>> {
    cause(error)
}

/// [`cause`] of an `Error::CheckedGenericTensorProduct`.
pub fn product_cause<E: std::error::Error + 'static>(
    error: &symtn::typed::Error,
) -> Option<&symtn::typed::CheckedGenericTensorProductError<E>> {
    cause(error)
}
