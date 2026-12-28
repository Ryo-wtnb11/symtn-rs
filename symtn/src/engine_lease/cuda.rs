use super::*;

/// Structure-derived device state the caller's CUDA engine keeps between
/// eager calls: the prepared transform structures (their uploaded coefficient
/// vectors and move tables), the contraction plans' core GEMM tables, the
/// `inner`/`norm` block-dot tables and the scalar operand templates.
///
/// It is kept apart from [`CudaEngineScratch`] so each is admitted against the
/// engine's extension-store limits on its own: an oversized scratch is dropped
/// while this small state stays warm.
#[derive(Default)]
struct CudaEngineCache {
    tree_transform: symtn_operations::CudaTreeTransformExecutor,
    core_gemms: symtn_operations::CudaCoreGemmTables,
    block_dots: symtn_dense::CudaBlockDotTables,
    operands: symtn_dense::CudaScalarOperands,
    /// Device-state checkouts ([`cuda_call`]) on this engine so far.
    #[cfg(test)]
    checkouts: usize,
}

impl CudaEngineCache {
    fn charge(&self) -> usize {
        self.tree_transform
            .executor_device_bytes()
            .saturating_add(self.tree_transform.prepared_host_bytes())
            .saturating_add(self.core_gemms.device_bytes())
            .saturating_add(self.core_gemms.host_bytes())
            .saturating_add(self.block_dots.device_bytes())
            .saturating_add(self.block_dots.host_bytes())
            .saturating_add(self.operands.device_bytes())
    }
}

/// Execution scratch the caller's CUDA engine keeps between calls: the
/// tree-transform pack/scatter workspace and the operand and core-destination
/// buffers of eager and stacked contractions. Every element is written before
/// it is read.
#[derive(Default)]
struct CudaEngineScratch {
    transform: symtn_operations::CudaTransformWorkspace,
    contract: symtn_tensors::CudaContractScratch,
}

impl CudaEngineScratch {
    fn charge(&self) -> usize {
        self.transform
            .device_bytes()
            .saturating_add(self.transform.host_bytes())
            .saturating_add(self.contract.device_bytes())
            .saturating_add(self.contract.host_bytes())
    }
}

// The engine's extension store keeps only `Send` values.
const _: fn() = || {
    fn send<T: Send>() {}
    send::<CudaEngineCache>();
    send::<CudaEngineScratch>();
};

/// One CUDA operation on the caller's engine: the dense context that borrows
/// the engine, and the device state checked out of that engine for the call
/// (the tree-transform executor with its prepared structures and workspace,
/// the contraction scratch, and the scalar templates lent to the context).
///
/// The engine owns that state between calls ([`crate::scratch`]); no
/// global holds an engine or device buffers (`symtn-network`
/// keeps its idle device workspaces in the engine's store too). Dropping the call
/// checks the state back into the engine, whether the operation succeeded or
/// failed, under the engine's extension-store limits; a panic drops it. A
/// replay needs the context and the executor at the same instant, which
/// [`Self::split`] hands out.
pub(crate) struct CudaCall<'e> {
    dense: symtn_dense::CudaDenseContext<'e>,
    /// The engine's cache, its templates lent to `dense`.
    cache: CudaEngineCache,
    /// The engine's scratch, its transform workspace lent to
    /// `cache.tree_transform`.
    scratch: CudaEngineScratch,
}

impl<'e> CudaCall<'e> {
    /// Borrows the dense context, the tree-transform executor, the
    /// contraction scratch and the core GEMM tables at once.
    pub(crate) fn split_contract(
        &mut self,
    ) -> (
        &mut symtn_dense::CudaDenseContext<'e>,
        &mut symtn_operations::CudaTreeTransformExecutor,
        &mut symtn_tensors::CudaContractScratch,
        &mut symtn_operations::CudaCoreGemmTables,
    ) {
        (
            &mut self.dense,
            &mut self.cache.tree_transform,
            &mut self.scratch.contract,
            &mut self.cache.core_gemms,
        )
    }

    /// Borrows the dense context and the block-dot tables at once.
    pub(crate) fn split_block_dots(
        &mut self,
    ) -> (
        &mut symtn_dense::CudaDenseContext<'e>,
        &mut symtn_dense::CudaBlockDotTables,
    ) {
        (&mut self.dense, &mut self.cache.block_dots)
    }

    /// Borrows the dense context and the tree-transform executor at once,
    /// which a replay needs because the executor submits its work through the
    /// context.
    pub(crate) fn split(
        &mut self,
    ) -> (
        &mut symtn_dense::CudaDenseContext<'e>,
        &mut symtn_operations::CudaTreeTransformExecutor,
    ) {
        (&mut self.dense, &mut self.cache.tree_transform)
    }
}

impl<'e> std::ops::Deref for CudaCall<'e> {
    type Target = symtn_dense::CudaDenseContext<'e>;

    fn deref(&self) -> &Self::Target {
        &self.dense
    }
}

impl std::ops::DerefMut for CudaCall<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.dense
    }
}

impl Drop for CudaCall<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            return;
        }
        let mut cache = std::mem::take(&mut self.cache);
        let mut scratch = std::mem::take(&mut self.scratch);
        self.dense.swap_scalar_operands(&mut cache.operands);
        cache.tree_transform.swap_workspace(&mut scratch.transform);
        let engine = self.dense.engine_mut();
        // The cache first: when both do not fit, the small structure-derived
        // state stays. A stack sizes both parts of the scratch by its member
        // count. One that does not fit releases the contraction buffers
        // first, and the transform workspace too if that is not enough. Work
        // still queued may use a released buffer: its memory is freed in the
        // order of the engine's one stream, after that work.
        symtn_dense::engine_slot::checkin(
            engine,
            cache,
            CudaEngineCache::charge,
            CudaEngineCache::charge,
            |_, _| {},
        );
        symtn_dense::engine_slot::checkin(
            engine,
            scratch,
            CudaEngineScratch::charge,
            CudaEngineScratch::charge,
            |scratch, _| scratch.contract.clear(),
        );
    }
}

/// Opens one CUDA operation on the caller's engine, with the device state the
/// engine kept from earlier calls (fresh state when it keeps none). A
/// non-CUDA engine is a typed refusal before any upload or output mutation.
pub(crate) fn cuda_call(engine: &mut dyn symtn_dense::Engine) -> Result<CudaCall<'_>, Error> {
    let mut dense = cuda_context(engine)?;
    let engine = dense.engine_mut();
    let mut cache =
        symtn_dense::engine_slot::checkout::<CudaEngineCache>(engine).unwrap_or_default();
    #[cfg(test)]
    {
        cache.checkouts += 1;
    }
    let mut scratch =
        symtn_dense::engine_slot::checkout::<CudaEngineScratch>(engine).unwrap_or_default();
    dense.swap_scalar_operands(&mut cache.operands);
    cache.tree_transform.swap_workspace(&mut scratch.transform);
    Ok(CudaCall {
        dense,
        cache,
        scratch,
    })
}

/// The caller's engine as a dense context, without checking its device state
/// out: for work that only allocates, uploads, copies or checks ownership,
/// none of which reads that state. A non-CUDA engine is refused as by
/// [`cuda_call`].
pub(crate) fn cuda_context(
    engine: &mut dyn symtn_dense::Engine,
) -> Result<symtn_dense::CudaDenseContext<'_>, Error> {
    Ok(symtn_dense::CudaDenseContext::new(engine).map_err(symtn_tensors::OperationError::Dense)?)
}

/// How many times [`cuda_call`] has checked `engine`'s device state out.
#[cfg(test)]
pub(crate) fn cuda_checkouts(engine: &mut dyn symtn_dense::Engine) -> usize {
    let cache = symtn_dense::engine_slot::checkout::<CudaEngineCache>(engine).unwrap_or_default();
    let checkouts = cache.checkouts;
    symtn_dense::engine_slot::checkin(
        engine,
        cache,
        CudaEngineCache::charge,
        CudaEngineCache::charge,
        |_, _| {},
    );
    checkouts
}
