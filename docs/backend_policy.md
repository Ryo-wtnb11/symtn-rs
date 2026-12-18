# Backend selection policy

symtn owns categorical semantics and layout decisions. Tenferro owns dense
kernels, factorization providers and execution resources; Strided owns
applicable strided movement. Reuse those boundaries before adding a trait,
selection knob or retained execution state. Preserve the
[structured-complexity contract](complexity_parity_policy.md).

## Selection

`symtn-dense` owns `DenseExecutor`; `symtn-operations` owns
`TreeTransformBackend`; `symtn-tensors` owns `TensorContractBackend`.
Operators describe spaces, axes, conjugation and output order; backend adapters
choose dense kernels. Do not put raw BLAS calls or threshold-selected numerical
kernels in operator code.

The CPU provider is Tenferro's faer-backed stack (`cpu-faer`); Tenferro
links no vendor BLAS/LAPACK provider. It is not a runtime or per-operation
switch; see [`symtn/Cargo.toml`](../symtn/Cargo.toml).
With feature `cuda`, a device operation runs on the caller's `CudaEngine`
(`CudaEngine::open(CudaDeviceId::from_ordinal(n))`), passed like any other
engine; a `Runtime` is not tied to a device.

On the native provider an initialized Host GEMM batch that is neither one job
nor one affine run, with or without transposed or adjoint operands, runs on symtn's
block GEMM kernel: one `tcontract::Plan` per distinct block geometry (scalar
type, extents, effective strides, conjugation). The plans live in the
process-global structure cache `StructureCacheKind::GemmPlans`, shared by
every call, `Runtime`, engine and prepared workspace: a warm call, eager or
prepared, of any member count, looks each geometry up once and prepares no
plan. The call's staging (O(J) job records, the geometry index, plan
handles, costs and the lane table) belongs to the dense executor that runs
it: an eager call's executor lives for the call, while a prepared
`ContractPlan`/`ComposePlan` workspace keeps its executor, so a warm replay
on a serial engine allocates nothing; that staging keeps its high-water
capacity and is part of `ContractWorkspace::retained_bytes`. A pooled
engine's multi-lane fork still hands its lanes their jobs per call. Offsets, payloads, `alpha`/`beta` and the engine's width and
policy are execute-time inputs, not part of the key. Each entry is charged
the plan's own retained bytes as tcontract reports them, plus its key and
the entry overhead; with a budget of zero,
or for an entry the budget rejects, every call prepares its plans as before
with the same results. For initialized destinations this holds for the faer
provider and the four payload scalars only; CUDA builds prepare as
before, and initialized single-job or affine batches use Tenferro's binary-plan
cache, outside this cache.

The dense executor also has a hidden fresh entry that writes a batch into
uninitialized destination memory, for owned Host outputs. Every batch on the
faer provider, including one job and gapless affine runs, uses the block
kernel's geometry-plan cache and tcontract's `execute_uninit_slices` entry.
Identical geometries share one plan per scalar type. A single job stages its
plan handle and destination on the stack; larger batches reuse the executor's
staging. The same lane driver distributes independent blocks across lanes,
with each lane's share available for the provider's inner threads. No symtn
caller-side output fill precedes the GEMM: the computing workers first-write
their destinations. tcontract's faer fresh entry uses an overwrite-only
uninitialized kernel, which skips its initialization pass on x86_64 with AVX2
or AVX-512. Other architectures may initialize inside the provider. The trait's
default implementation for custom executors still zero-fills each block through
the carrier before its initialized overwrite call.

An owned eager Host contraction (`contract`, `planar_contract`, `compose`,
in both modes) allocates its output without zeroing it when the route's core
GEMMs write the destination (the canonical core, or a `DynamicTree` route
without an output transform). Each GEMM call receives only its own
destination ranges through the fresh entry above; the blocks no GEMM writes
(inactive blocks and padding) are written `+0.0` by symtn. The output is published only after every element has been written. A route
with an output transform (`copyC`, a `DynamicTree` output) runs its core into
scratch; the transform then writes every destination element once into an
unzeroed payload, inactive blocks as `+0.0`, when the destination proves
exact overwrite coverage: its blocks, inactive ones included, reach every
payload element exactly once (canonical layouts, including coupled sectors
whose several codomain trees interleave their blocks' columns), and the
coupled-sector regions tile the payload. Without that proof (for example a
layout with padding) the transform overwrites an allocator-zeroed payload.

Backend choice does not change mathematical semantics or numerical tolerance
policy. Capabilities may differ and must be explicit. New dense capabilities
belong behind the dependency adapter, with independent correctness tests;
performance evidence is separate from correctness gates.

## Storage and capability bounds

Host is the broadest path. CUDA uses `TensorMap<R, D, CudaStorage<D>>`, and
one explicit entry moves payloads: `place(&mut engine)`, whose destination
storage is fixed by the engine type (`&mut CudaEngine` uploads into that
engine, `&mut CpuEngine` downloads; a tensor already there is not
transferred). A device payload keeps a handle to the CUDA runtime that
allocated it, the owner of its memory, so a download needs no CUDA engine; a
tensor never stores an engine, and every device operation still takes one and
refuses a payload it does not own. A device tensor that outlives its engine
keeps that runtime alive (its stream and its pinned staging buffer, up to the
staging limit); dropping the last such tensor synchronizes the stream. A missing device implementation is
a compile-time boundary or a typed unsupported error, never a silent Host
fallback.

A `HeteroEngine` owns one `CpuEngine` and CUDA engines, at most one per
ordinal, and is an execution context like any engine: a Host tensor runs on
its CPU engine and a CUDA tensor on the engine of its ordinal. A CUDA tensor
whose ordinal has no engine there is refused where the operation admits its
payload, after the operation's structural checks, with the error a single
wrong engine gives. `place(&mut hx.by(rule))` puts each coupled-sector block
on the `Device` the rule returns, into `Mixed<D>` storage (one compact part
per device; `TensorStorage::placement` reports `Placement::Mixed`), moving
only the blocks whose device changes (re-placing a `Mixed` tensor shares
each part that keeps its blocks and offsets with the source, so a result
sharing a part is, like a clone, a shared `axpby_into` destination while
the source lives); placing a `Mixed` tensor for a
`CpuEngine` or a `CudaEngine` gathers it into one storage again.

`place` checks device capacity before it allocates or transfers anything.
On each CUDA device it counts the peak bytes it will hold there at once:
the new payload or part together with the upload of the blocks arriving
on it, or the device gather of the blocks leaving it, which is released
before any upload. A tensor already resident, or a `Mixed` part shared
with the source, costs nothing; a resident stack is copied on its device,
and that copy is counted. The count must fit in the device's total memory
less a headroom of `max(512 MiB, total / 10)` less the bytes that engine's
runtime already holds. Otherwise `place` returns `Error::DeviceMemory {
device, needed, available }` naming the smallest failing ordinal. A `by`
rule that overfills a device is this error, never a re-placement. Memory
used by other processes is not seen, so an allocation can still fail
mid-place; that failure is a `Backend` error, the parts already allocated
are dropped, and the source is untouched.

An operation on a `Mixed` tensor admits every part (ownership, the CPU slot,
device outputs) before any part works, then runs the Host part on the
calling thread and each device part on a scoped thread with its ordinal's
engine (a lone working part runs on the calling thread, and a part with no
work beyond its allocation spawns nothing); the parts' CUDA transfer counters are merged into the caller's
thread before it returns. The CUDA engine's kept device state (transform
executor, contraction scratch, scalar templates) is checked out once per
device part per stage, on the thread that runs the part: once for an
operation with one stage or a contraction whose output transform folds
into each device's share, twice for a contraction whose output transform
runs as a second stage. Admission, output allocation and staging use the
engine's context alone and check nothing out. A part's error is ranked by the operation's phase
and then by block index, and an owned result is built only when every part
succeeds. The elementwise family exists on `Mixed`: `scale`, `axpby`,
`axpby_into`, `zeros_like`, `inner` and `norm` (`p = 2`, as on CUDA; each
part computes its blocks' weighted products, the Host part split across the
CPU slot's team as the Host reduction splits a payload, and the products
are summed in global block order, the grouping of the serial Host `inner`,
which an all-Host call on a one-thread engine equals bit for bit); so
do `twist` and `materialize`, on site with no transfer between devices
(a device part's `materialize` uploads only what the CUDA one uploads for its
part, an 8-byte gather index for a copy and the move table of its blocks for
a lazy adjoint, and allocates its output inside its own body, as the CUDA one does,
rather than at admission; it has no destination a refusal must leave
intact). `materialize` of a lazy adjoint keeps block `c` where the parent's
block `c` lives: the output residency is the parent's, mapped by coupled
sector. The factorizations with a device route exist too
(`qr_compact`, `svd_compact`, `eigh_full`), each part factoring its own coupled sectors on its own
device through the one Host and the one CUDA body, run on that part's
compact factor plan (`CompactFactorPlan::restrict`: its source regions and
each route's factor regions rebased to the part offsets, its factor lengths
the part's), so the small-block kernel routing of a device part sees only
that part's blocks. The bond factor (`s`, `d`) is dense on its bond with the
spectrum on its diagonal, as on CUDA. Each factor's block `c` lives where the
input's block `c` does (the input residency mapped by coupled sector, rebuilt per call in
O(#regions)), and nothing moves between devices. Admission is the device
admission, for every part before any works (also the plan in the rule's
fusion mode and aligned routes for a checked Generic rule, as on CUDA); a
device part allocates its factors in its body, after its finite-input scan,
as the CUDA body does. A part's fault ranks by phase (the finite-input scan, then for `eigh_full`
the Hermitian check, then the solves: the single-device order, so a Host
part's non-finite block outranks a device part's earlier non-Hermitian one) and
then by block: a device solve fault by the block it names (so the minimum
is the block one device reports), any other fault by the part's first
block. They factor the current split only: valid moved leg roles are
`UnsupportedOnDevice` (permute to the split first, so the permute's
staging is explicit); malformed ones are the permute's own error. A family body runs on one part
through that part's `RegionSubset` (`PartRegions`: the regions it holds and
their offsets in the compacted buffer); a single-device payload passes the
zero-sized `AllRegions`, so its body is the code it was. An
owned result keeps the receiver's residency, an `axpby_into` destination
keeps its own, and an operand on another residency is first staged to it:
the blocks that change device move (one download per device they leave,
one upload per device they arrive on, counted transfers), and every block
that stays on its device is read in place, so a staging transfers and
allocates only the remote blocks' bytes. One lazy-adjoint operand of
`axpby` or `axpby_into` is read through its parent's parts: block `c` of
the adjoint is the adjoint of the parent's block `c`, so the parent's block
`c` is staged to where the target's block `c` lives and each part reads it
in the logical orientation (the Host oriented kernels on the part's
`PartRegions`, the CUDA adjoint lowering rebased per buffer); a lazy `x`
keeps its parent's residency by sector. `inner` of a lazy adjoint is
`UnsupportedOnDevice`, as on CUDA, whose `inner` has no lazy-adjoint
kernel (`materialize` the operand first). The tree transforms (`permute`,
`braid`, `transpose`, `repartition` and their `_into`) and `trace_pairs`
(and `trace_pairs_into`) run each destination block on the device that
holds it, through that device's restriction of the compiled transform or
trace (cached with the completed transformers, so a warm call uploads no
prepared replay). An owned result follows its data: each block lives where
the most source elements feeding it live (ties, and a block nothing feeds,
go to the lowest-index source block's device); a tree transform, and a
contraction's source and output transforms, read those element counts from
a per-(destination, source) block table cached with the completed
transformer, so a warm call visits no transform entry; an `_into`
destination keeps its residency. Each device reads one source buffer: its own part in place
when that part holds every contributing block, else a view of the
contributing blocks, whose remote blocks are staged to it (one download per
source device, one upload per destination device, counted) and copied in on
the device beside the local ones; a view of remote blocks only is the
staged buffer itself. A lazy-adjoint source is read through its parent.
`contract`, `compose` and `contract_into` plan the route once on the Host
slot, as for every storage, and run each coupled sector's GEMM on one
device: where its larger operand block lies (a block a source transform
copies lies where most of its source elements are; ties go to `self`), or,
when the GEMMs write an `_into` destination directly, where that
destination's block lives. Each device replays its restriction of the route
(its source transforms and GEMMs) through the storage's own route
executor, reading each operand in place or from a view whose remote blocks
are staged in, so operands that share one residency by sector on a route
without transforms move nothing. When each of a device's three core buffers
(destination and both operands) is the whole payload at canonical
offsets, a resident part or a staged view, the device replays the planned
core itself rather than a rebuilt restriction. Behind an output transform an owned result
follows its data and an `_into` destination keeps its residency. When every
device's part of the result reads only core blocks on that device, and
every device with core blocks holds a part of the result, the output
transform folds into each device's share: one replay writes its core into
the executor's kept scratch and its output into its result part, as on one
device, with no per-call temporary (all-Host `Mixed` always folds). Else the
output transform runs as a second stage from the core result, a temporary
on the GEMM sites allocated per call, as the tree transforms do. alpha and
beta ride the stage that writes the destination, as on one device. `planar_contract` stays Host only, and prepared contraction
plans and stacks have no `Mixed` implementation.
`Network::contract`, `PlannedNetwork::execute` and `contract!` accept
`Mixed` operands: each step is that eager contraction, so every
intermediate and the result lie where the rule above puts them. A step
destination kept from an earlier call is overwritten only when the step's
operands have the residencies it was made from; otherwise the step runs
owned, so no residency depends on the workspace's history. A sliced plan is
`UnsupportedOnDevice` on `Mixed`, as on CUDA.
Every other operation has no `Mixed`
implementation (a compile-time boundary), stacks have no per-block
residency (`UnsupportedOnDevice`). There is no automatic placement: a
`HeteroEngine` holds execution resources only and takes no description of
the work it will run, so every placement is an explicit rule
(`hx.by(rule)`).

Device operations require `f64` categorical coefficients, in either admission
mode, and the operation's payload bounds (`f32`, `f64`, `Complex32`,
`Complex64` where implemented). Checked Generic rules have device transforms,
twist, contraction, trace, elementwise operations, inner/norm, materialize and
the compact factorizations (`qr_compact`, `svd_compact`, `eigh_full`), and
network contraction; their prepared plans and `planar_contract` are
Host-only.
Complex-symbol table operations are Host-only. Uploading a table payload does not enable device
operations. Per-method bounds remain authoritative; see the
[provider interface](provider_interface.md#current-typed-api-boundaries).

The prepared `EighFullPlan` solves each coupled sector of all members with
one Tenferro `eigh` call. Tenferro launches cuSOLVER `XsyevBatched` for it
only on cuSOLVER 11.7.1 or newer; on an older library it loops one `syevd`
per member, and exposes no way to require or detect the batched routine.
A real batch accepts that fallback. A complex batch of more than one member
is refused with `DenseError::Unsupported` before device work; a single
complex member takes the per-matrix solver, as eager `eigh_full` does.

## Parallel execution

Every numerical operation takes the caller's execution context
(`cx: &mut (impl ExecContext + ?Sized)`), which is the caller's engine
(`&mut CpuEngine`, `&mut dyn Engine`). A `CpuEngine::serial()` runs on the calling
thread; `CpuEngine::new(pool)` runs on a caller-owned `Pool` of threads. The
engine owns the threads and the dense provider's resources an operation uses:
its thread team, its buffer pool and its provider scratch. symtn stores no
engine, pool or thread setting, and an engine that is broken by an earlier
panic is refused with a typed error instead of a serial fallback. To run
operations concurrently, hold one engine per thread and share the tensors and
the `Runtime`.

An owned output (`permute`, `contract`, a factorization's factors) is a new
allocation on every call. To repeat an operation of the same shape, use its
destination form (`permute_into`, `braid_into`, `transpose_into`,
`repartition_into`, `contract_into`, `planar_contract_into`, `trace_pairs_into`,
`axpby_into`, or a prepared plan's `execute_into`) with a destination kept
between calls. symtn's owned outputs come from the process allocator, not
from the engine's buffer pool; that pool holds Tenferro's own recycled
buffers and contraction scratch, and `CpuEngine::set_buffer_pool_limit_bytes`, `buffer_pool_stats`
and `reset_buffer_pool` bound, report and release what it retains. The
process allocator (glibc malloc or a replacement on Linux) is the
application's choice; symtn does not install or tune one.

On a multi-socket or NUMA host, thread placement is the pool's setting.
`symtn::typed::Pool` is threadteam's pool, whose default
`symtn::typed::PinStrategy::Spread` deals participants round-robin over the
NUMA nodes of the affinity mask;
`Pool::builder().threads(n).pin_strategy(PinStrategy::Pack).build()?` fills one
node first. On one 2-socket, 4-node, 96-core Xeon
host, Pack ran symmetric-tensor permute, contraction and SVD 8–32 % faster than
Spread at 2–16 threads and a large-block contraction several times faster at 96
threads (complex128 GEMM 2302 vs 361 GFLOP/s at n = 4900), while some
bandwidth-bound operations at 16–48 threads were slightly faster with Spread;
measure both on your host. An operand's pages live on the node of the thread
that first touched them, so a tensor built by one thread sits on one node,
which matters most at high thread counts.

The lane placement below prices blocks through one internal interface,
`symtn_dense::cost`: a `Place` describes where work runs (a lane context,
a bare token, or an engine before a token exists), and a `CostModel` gives
the widths a unit of work's stages take on a place and its time there, in
the model's own unit. Each model stays with its owner: a block's grant is
its provider's (tcontract's `Plan::execution_width` for a GEMM, tlinalg's
public width rule for a factorization), and the placement's search stays
in the lanes. The movement width below is a `CostModel` of the same
interface: its grant is the candidate argmin over its `f64` phase time,
while the forced policy and the uncalibrated fallback are answered before a
phase is priced. Strided copies are priced by one model too, Strided's
flat `Copy` rule (`StridedCopy`): the leaf gate and its prepared keys, the
vector operations' width and their engine-side fork decision, and the
layout table's plan retention all read it, while the gate's rejection,
search and memo stay in the gate. A block's model is a provider query on its lane context, so
the block kernels, the lanes' slot count and the gauge sweep's width
(threadteam's `width_for` over the engine work model) still read that
context's budget, team, batch policy and work model directly.

Host parallelism is the engine's own decision. Dense kernels split work by
Tenferro's batch policy on the engine, an engine-owned setting symtn never
overrides. Under the default policy (`CpuBatchStrategy::Auto`) the native
provider's grouped block GEMMs (recoupling, block-wise contraction) and its
block factorizations over a tensor's sector blocks (compact and full SVD,
values-only SVD, the pseudo-inverse's SVD, compact QR and LQ, full QR and LQ, the QR
null bases of `left_null` and `right_null`, Hermitian and general
eigendecomposition full and values-only, the polar decompositions, the
Hermitian `exp` and the inverse) are placed by one routine and run by one lane runner (the factorizations inside the
engine's guarded linalg entry, the GEMMs inside its contraction entry).
Each block is one provider job whose cost is the provider's work estimate:
tcontract's per-flop rate over the block's `2 m k n` flops (four times that
for complex scalars) for a GEMM, tlinalg's work estimate under the engine's
work model for a factorization (SVD `m n min(m, n)`, QR `m n k - k^3/3` with
`k = min(m, n)`, LQ that of its transpose's QR, a tall full QR or null basis
tlinalg's Householder factor plus its reflector application, EIGH and EIG,
full and values-only, `n^3`; a polar decomposition or Hermitian `exp` adds its products;
an inverse its LU factorization and solve against `I_n`, `n^3/3 + n^3`).
The call takes its thread count from the engine's cost rule over the batch's
estimated serial time, and its lane count is at most the engine's batch
decision, so the work model's fan-out limits are never exceeded. Each lane
reserves a nonzero share of those threads, the shares summing to at most
the thread count, and each block runs on a context of exactly its lane's
share; a thread no lane reserves stays idle for the call. A batch of a few
large blocks gives each lane several threads, and a batch of many small
blocks runs one thread per lane. The baseline placement is equal shares over
`L0 = min(threads, blocks, decision lanes)` lanes, blocks largest first on
the lane of least accumulated serial time; a single lane takes every block
before any ordering. When every block's provider width is modeled (every
GEMM; a factorization whose every input is one matrix), the placement also scores
an equal-share placement for every lane count from `L0` down to one and a
two large-block reservations under one model, and keeps the lowest score;
ties keep the baseline, then the equal shares, then the shared reservation.
A reservation finds the least target time at which the blocks above it,
each on the narrowest lane that brings it under the target, fit in the
thread count; it gives each such block that lane, makes the remaining
threads one-thread lanes, places the other blocks largest first on the lane
where they finish earliest, then widens the reserved lanes with the threads
of unused one-thread lanes while some stage's provider width still grows.
The shared reservation may place the other blocks on a reserved lane; the
exclusive one keeps each reserved block alone on its lane, and its target
must also leave one-thread lanes enough for the other blocks' serial time.
Each is discarded when more than `L0` of its lanes hold blocks, and scored
as placed, since a block below the target can still finish above it. The
model charges a block its serial time where the provider would run it on
one thread in that lane, otherwise its time over the provider's granted
width plus the engine's dispatch cost at that width. A composite block (a
polar decomposition or a Hermitian `exp`) is charged per sequential stage:
its factorization (SVD or eigh) and each product, each its own serial time
(the factorization's under the engine's work model, a product's at
tcontract's GEMM rate) over its own provider's width plus its own dispatch
cost, summed; its serial time is the stages' sum. On a one-thread context
the driver prices every block by its kind's cost alone, since the placement
is then one sequential lane. The granted width is the provider's own
answer where it publishes one, otherwise composed from its public
decisions: for a GEMM tcontract's `Plan::execution_width` on the lane's
share (the whole share where the plan's route decides no width); for a
factorization tlinalg's decision for one item
under `Auto`, the engine's cost rule over the total work's time capped at
the width the provider's payback work (`estimate_payback_work`) pays for,
and one thread on a token without a team. The model has no sublinear
speedup, so the choice is a scheduling estimate, not a promise of a faster
run. The search queries the provider width of each group of blocks with the
same estimated time and the same grant inputs (for GEMM, the scalar, the
call's ops, whether alpha is zero, the output contract and the extents,
which fix the plan; for a factorization, its total and payback work;
for a composite block, its op, scalar, extents and whether its plans
resolved, which fix every stage) once, at the full thread count; only the groups the provider widens there
are queried again, once per distinct share width during the sweep, since a
block the provider keeps serial at the full count stays serial at every
narrower share; a lane count whose proved lower bound on its score is not
below the best score so far is not placed. A
batch holding an input whose batch product is not one (including zero) keeps
the baseline as well: tlinalg runs such an input through its multi-item
route, which its public queries do not expose. Placement is integer
arithmetic. Each searched placement is kept in the process-global structure
cache `StructureCacheKind::LaneAllocations`, keyed by every input it is a
function of (the kernel's kind, GEMM or factorization, which fixes the
grant; the engine's budget, work model, team and dispatch cost at every
width, the mean work, and each block's serial time and grant inputs), so a
batch already searched, on any executor including an eager call's fresh one,
rebuilds its lanes without a query or a sort. Each entry is charged its
inline key and entry, the entry overhead, and its per-block, per-width and
per-lane slices; an entry above the largest admissible size is refused
before its key is copied, and with a budget of zero every call searches,
with the same placement. A forced batch policy (`Inner`, `Outer`,
`Split`, `Sequential`) reserves its batch decision's threads, the blocks
placed by the same largest-first baseline over its lanes and each block run
on its lane's whole share (`Inner`: every block on the whole engine). Prepared
`ContractPlan`/`ComposePlan` workspaces of any member count run their
grouped core batches the same way. Every block runs up to the first one refused before the engine is entered
(an unsupported dtype or a malformed view), and keeps its own outcome; the
outcomes, then that refusal, reach the operation in block order, where the
operation applies its error precedence, and nothing is returned on error.
Compact SVD checks each delivered sector's output, gauge and spectrum before
staging the next, so the lowest-indexed failing sector's error is reported;
the operation's own linear-algebra scope's refusal takes precedence over that error.
Full EIGH, polar and exp also report the lowest failing sector.
The solver-first destination routes (full SVD, QR/LQ, null bases and inverse)
instead let a later solver failure override an earlier malformed output.
Two costs differ from a block-by-block loop
and are accepted: blocks after a failing one are still solved, and a
provider panic in such a later block unwinds and leaves the engine broken
where the loop would have returned the earlier error. Compact QR, compact
LQ, full QR and LQ, the `left_null` and `right_null` bases, compact and
full SVD, full EIGH, the left and right polar decompositions, the Hermitian `exp`
and the inverse run through
`DenseExecutor::factorize_batch_into`: the
operation allocates each output once (the final packed factor) and one
packed real spectrum, and
each block writes its factors straight into its slice through tlinalg's
initialized-destination entries; SVD and EIGH write their real spectra
straight into the destination, with no staging. Each lane allocates one
provider workspace and one typed scratch (the provider-shaped factors of an
adjoint placement or of LQ) per call, sized from that lane's blocks at its
own width before its first block, and drops them when the lane finishes;
nothing is kept across calls. Compact LQ of `X` reads
each block's transpose in place (a strided view, no adjoint copy), solves
`X^T = Q' R'` into the lane scratch and writes `L = R'^T`, `Q = Q'^T` into
the destination in one plain transpose pass; LQ of a lazy adjoint `A^H`
solves the parent blocks `A` by QR placed as the adjoint problem
(`l = R^H`, `q = Q^H`). The positive-diagonal and phase gauges
(`FactorGauge`) run in place on the lane that solved the block, right after
its solve, split over that lane's team: one sweep over the gauged indices
finds each phase, scales the column-scaled factor and records the row
multipliers in the lane's typed scratch (`max(m, n)` elements per call),
and one sweep over the row-scaled factor's columns applies them, skipping
the structural zeros of `R` and `L`. Each sector's public `f64` spectrum is
still its own allocation. The positive-diagonal LQ is unique only when a
sector's leading `k x k` triangular factor is nonsingular; otherwise the
native transpose route and the lazy parent's QR return valid but possibly
different factors. Native full QR of an
`m x n` block with `m <= n` is its compact QR; with `m > n`, as the
`left_null` basis, the input is copied once into the destination `R` (the
null basis: into the lane scratch), factored in place by tlinalg's compact
Householder kernel, and its reflectors applied straight onto `I_m` (onto
`[0; I_{m-n}]`, so only the final `m x (m - n)` basis is written):
`O(m n^2 + m^2 n)` against the `O(m^2 (n + m))` economy QR of `[X | I]`. Full LQ and the `right_null` basis are the same full QR and null
basis batches on each block's transpose `X^T`, read in place (a strided
view, no adjoint copy): `X^T = Q' R'` gives `L = R'^T`, `Q = Q'^T`, and the
null basis `N'` of `X^T` gives `N = N'^T` (`X N^H = (N'^H X^T)^T = 0`), so
each runs at its provider's full QR cost above. A lazy adjoint `A^H`'s full
LQ reads its parent blocks `A` untransposed and takes `L = R'^H`,
`Q = Q'^H`. The positive-diagonal gauge runs on `(Q', R')`; `Q'` is then
transposed in place in its final slice, while `R'` and `N'` are solved into
one packed scratch of the output's size per call and transposed once into
the final buffer after the batch. Each tall block allocates the compact
factor's own workspace once (tlinalg has no initialized-coefficient
destination form; the lane lends the reused coefficient `Vec`). Columns past
`min(m, n)` of the full `Q`, and the null basis, are any orthonormal basis
of the complement and may differ by provider. Native full SVD of an `m x n`
block is tlinalg's `svd_into` with its full flag straight into the
destination `U` (`m x m`), `S` and `Vh` (`n x n`), as tenferro's
`svd_full` runs it with no post-step (a zero extent gives identity `U` and
`Vh`); a lazy adjoint's parent blocks are solved into the lane scratch
(`m^2 + n^2` elements of `T` per item) and placed as the adjoint problem
(`u = Vh^H`, `vh = U^H`), so no adjoint input is staged. The phase gauge
then runs on the lane as above. The columns of `U` and rows of `Vh` past
`min(m, n)` may differ by provider. A native polar job of an
`m x n` block (MatrixAlgebraKit's `PolarViaSVD`, `k = min(m, n)`) solves the
compact SVD into its lane's typed scratch (`U` and `Vh`, `(m + n) k`
elements of `T` per item) and a separate real spectrum scratch (`S`, `k`
elements of `Real(T)` per item), both allocated per call and dropped with the
lane, so a polar lane owns two scratch buffers; it writes `W = U Vh` into its
destination, scales `Vh` (left) or `U` (right) by `sqrt(S)` in that
scratch, writes `P = X^H X` (or `X X^H`) and makes it exactly Hermitian; both
products run on the lane's context with geometry plans resolved before the
lanes. The `P` product is a full GEMM, twice the multiply-adds of the
`herk`/`syrk` MatrixAlgebraKit calls. `P` is unique; `W` is unique only for a
full-rank block and otherwise may differ by provider or lane width. A native
Hermitian `exp` job of an `n x n` block (MatrixAlgebraKit's
`MatrixFunctionViaEigh`) solves the eigendecomposition into its lane's typed
scratch (`V`, `n^2` elements of `T` per item) and a separate real spectrum
scratch (`n` elements of `Real(T)` per item), both allocated per call and
dropped with the lane (two scratch owners per lane); it checks the
eigenvalues are finite (a nonfinite one is that block's error and skips the
rest), scales `V`'s columns by `exp(lambda / 2)` in that scratch, writes
`exp = Y Y^H` of the scaled `Y` into its destination and makes it exactly
Hermitian (`copytri`); the product runs on the lane's context with its plan
resolved before the lanes. It is a full GEMM, twice the multiply-adds of the
`syrk` MatrixAlgebraKit's real branch calls (its complex branch is a general
GEMM too). The half exponent keeps a representable result finite where
`exp(lambda)` alone overflows. A native inverse job of an `n x n` block
writes `I_n` into its destination and solves `X Y = I` there in place with
tlinalg's partial-pivot LU `solve_into` (no separate right-hand side, no
typed scratch; only the provider workspace per lane), the call tenferro's
per-matrix `solve_into` makes from a copied right-hand side, with the same
singularity check (an exactly zero pivot) and errors. This is TensorKit's
`inv` per block (`one!` on the output block, then `ldiv!(lu(b), ·)`, LAPACK
`getrf` + `getrs`), `O(n^3)`.
The left solve `A \ B` submits every nonempty coupled sector as one
`DenseExecutor::solve_batch_into` batch. On the native provider each system
in the valid compact rank-two subset of tenferro's direct route (one
floating dtype, `A` `[n, n]`, `B` and `X` `[n, k]` with `n, k > 0`, `X`
strided `[1, n]`; every sector the solve builds) runs on the lanes as
tlinalg's partial-pivot LU `solve_into` with `B` passed as its right-hand
side, which the provider copies into `X` only after that system's
factorization and singularity check succeed, so the copy runs on the lane
and a singular system's `X` is left as it was; one provider workspace per
lane, no typed scratch. `A` and `B` are read through their own strides and
offsets. Every other system (a vector right-hand side, a padded `X`, other
ranks, zero extents, malformed or mixed-dtype inputs) is solved by
tenferro's per-matrix `solve_into` on the caller, never inside a lane, so
its result is that entry's. The error is the lowest original index's: the
per-matrix systems below the first lane system run first and stop at their
first error; a wrong engine, a refused engine entry or a refused lane fork
is the outcome of that first lane system; the per-matrix systems after it
run only below the lowest failing lane system. A provider panic in a lane
system unwinds after the lanes join and leaves the engine broken, even
where a lower lane system already failed. This is TensorKit's `\` per
block (`copy!(b, block(t1, c) \ block(t2, c))`, LU and a solve, `O(n^3 +
n^2 k)`), with the solution written straight into the output block.
Values-only SVD and EIGH
and the general eigendecomposition (values only or with vectors) keep one
provider workspace and fresh outputs per block (tlinalg has no initialized
destination form for them); the full one normalizes each block's
eigenvector columns in place with Tenferro's exported
`normalize_eig_vectors`, the gauge and failure tenferro's per-matrix `eig` reports. The
pseudo-inverse's SVD keeps the owned batch, one provider workspace and
fresh factors per block, which it holds until its global cutoff is known and
then reads in place in its reconstruction GEMMs: a destination needs the
whole transient zero-initialized first, a serial pass the owned outputs do
not pay and that a caller which never scatters or publishes the factors
does not recover (TensorKit's `pinv` also solves each block into its own
temporaries). The polar decompositions, the Hermitian `exp` and the inverse
have no owned form (`factorize_batch` refuses them). `DenseExecutor` has no
per-matrix entries: a single matrix is a batch of one, and a custom executor
implements the batches it supports; the factorization and solve batches it
leaves out report `DenseError::Unsupported`.
The other dense problems still run block after block on the whole engine.
Callers can still give each GEMM the whole pool with
`CpuEngine::new(pool).with_batch_policy(CpuBatchPolicy::new(CpuBatchStrategy::Inner))`
(or `CpuEngine::set_batch_policy`; `CpuBatchPolicy` and `CpuBatchStrategy`
are in `tenferro_cpu`), or force lanes with `Outer` or `Split`. A backend-free Host region (plan compile, strided
moves) takes the engine's placement token; a serial engine never forks.
A Host vector operation on a dense payload (`axpby_into` and copy,
`scale`, `scale_in_place`, `axpby`, `inner`, `norm`) decides its width
before any token exists. It prices its n payload elements at Strided's
`Copy` row and mints the engine's token only when that estimate forks at
some width of the team under the engine's dispatch costs
(`CpuEngine::dispatch_costs`, the rule Strided's replay applies to the same
token); otherwise it runs today's calling-thread loop and takes no token.
A forked call splits the flat payload into the chunks `[k c, (k+1) c)`,
`c = ceil(n / w)`, that `Exec::for_ranges(n, 1)` gives its workers:
element maps run Strided's fused raw replay with the arm's own per-element
closure, so their bits do not depend on the width (the two-source owned
`axpby` runs symtn's one-pass writer over the same chunks, since the replay
takes one source), and reductions add one
partial per chunk (coupled-region weights read on the calling thread
first) in chunk order, so a forked result is bitwise reproducible for fixed
inputs, width and build. On one engine at one width chunk k of every
vector operation runs on the same team member, so pages a forked operation
wrote first stay with that member. The Host constructors that fill a fresh
dense payload on the calling thread (`zeros`, `zeros_like`, `rand_with_seed`,
`from_subblock_fn`, `isomorphism`, `isometry`, dense `from_bytes_with`) take
the same decision for their payload: when it forks, the team writes the
zeros first along those chunks and the fill then runs on the calling thread
in storage order, so the values are the serial ones and each chunk's pages
are on the node of the member that reads it. The rate is per element whatever the
dtype, and the decision reads the engine's construction-time single-node
costs: a pool built with a multi-node term, or calibrated after the engine
was built, may mint a token that does not fork or keep a forking call
serial, with the same result. The batch policy does not apply: a vector
operation is not a batch.
An entry whose arithmetic needs no token (the
physical-basis conversions, the up-front engine check of an owned
contraction, and a stage with nothing to move: a contraction destination
without inactive blocks to initialize, a transform without destination
scales) only admits the engine, with the Host region's refusals, and takes
no token from it. So does a stage whose kernels cannot fork, which runs on
a serial token: a `beta = 1` sector scatter (`embed_leg`, a sliced-network
accumulation), a contraction's inactive-block fill or scale, a transform's
destination zero fill and scales, and a lazy-adjoint axpby or a
`trace_pairs_into` whose action is not a plain copy (`alpha = 1, beta = 0`
for the axpby, `beta = 0` for the trace's destination fill), the one
action whose strided copy plan can fork. A lazy-adjoint plain copy keeps
its token at every size: its permuted copy plan prices itself above the
`Copy` row by its runs, a rate only Strided computes, so the vector rule
above cannot decide for it. A tree-transform phase whose width
is already one (a Sequential replay's direct items and member scatter, a
one-thread pack) takes no token either, but keeps the engine's guarded entry: a panic still breaks
the engine. An `Auto` replay on a team engine decides its movement widths
before any token exists, from the engine's width, policy and
`CpuEngine::dispatch_costs` and its retained movement constants, and mints
the token only for a phase that forks: a split at width above one, or a
phase whose planned roles a leaf gate could widen (the largest planned role
pays at the cheapest width of the whole team). A direct region (inactive
fills and Singles), a member pack and a chunk scatter that do not fork run
on the guarded entry's serial context, as does a member scatter at width one
that overwrites or whose `beta` is zero or one; a member scatter with
another `beta` combines through kernels that may fork and keeps its token.
The engine's decision and its token's are one retained decision: a token
prices the same key and dispatch row, so a forking call decides once. A pool
calibrated through a token after the engine was built may price its tokens
below the engine's copy of the row; a phase that would then fork stays
serial, with the same result. A pool with a multi-node term prices its
tokens above that copy, so the engine takes a decision its token built for
the same key as its own: the token's row is the one its leaves price with.
Until the movement constants have settled (calibrated, or out of attempts),
the region mints and calibrates on its token first.
A Sequential replay's serial plan-group scatter, an unguarded region, is
only admitted and runs on a serial token.

Tree-transform movement prices the jobs it executes: a destination hull run
for Singles or inactive fills, a pack column, a scatter group run, or a member
range. Every executed role contributes its setup, run and element costs:

```text
t_i = a[c] + r[c](W) * runs_i + e[c](W) * elements_i
planned leaf time = min(T_planned, k * D_plan(s) + max(T_planned/s, X_planned/B(s, W)))
tau_leaf = T_serial + planned leaf time
T(q) = D_item(q) * [q > 1] + max(max_leaf(tau_leaf), X/B(p, W))
q* = argmin T(q), with ties to smaller q
```

Here p is the caller token's slot budget, q its number of leaves, s a leaf's
actual slot share, and k its number of planned roles. D_item(q) is the fork
the item phases run (a tree split of q leaves over the whole token) and
D_plan(s) the fork one planned role runs on its leaf's s slots (Strided's flat
`for_ranges` section); both are measured per engine, below. The same expression
prices q=1 on all p slots. Concurrent leaves share the aggregate bandwidth
at p slots for every candidate, including inline execution. The planned-leaf expression aggregates each leaf's planned work before
comparing serial and parallel execution. The candidates are
`{1,2,3,4,6,8,12,16,24,32,48,64,p}` intersected with `[1,min(p,J)]`, where J
is the number of runnable jobs.

W bounds source and destination address extents, and X counts structural
logical reads and writes, including destination reads for accumulation.
Runtime zero or identity elisions can make this count conservative. Structural
classes distinguish contiguous or strided inner traversal, and inactive fill
from real maps. Copy and non-identity real scale share a class; runtime alpha
and destination scales never alter the compiled classes. Rows are indexed by
structural class only; unmeasured fill rows use the same-stride real-map row.
Every modeled decision reads online rows; the checked-in AMD EPYC 9V45 CI
reference curves (used for every `HostClass`) only give an online curve its
shape beyond the last online knot, scaled to meet that knot. Curves
interpolate in log W and remain flat outside their knots.

Planned roles are exactly those retaining the compiled Single or scatter plan;
pack columns, inactive fills and fused member ranges execute serial walks.
Credit also requires an overwriting writer whose adapter replays plans, and
the caller gate's Copy admission on that leaf's token share. A phase compiles,
per executed job, its smallest planned role size and its largest planned role,
in a segment tree over the jobs, and a leaf reads its range's two extremes in
O(log J). Admission uses the same cheapest-width `pays` predicate as the
execution gate and is monotone in a role's element count: when the leaf's
slots admit its smallest role, every planned role of the leaf is credited;
otherwise, when they admit its largest, that role alone is credited and the
admitted roles between the two are priced serially (an upper bound). No
runtime pass over individual roles is needed. This policy can withhold inner
fan-out credit, but never grants it to a rejected role or accumulation.

A canonical FusionTree destination (contiguous coupled-sector matrices)
replays its inactive fills, Singles and plan groups in one lane fork instead
of hull-run splits and group chunks: one engine entry per replay, and no
call of the `DenseExecutor`. Its pieces are the domain-tree column slabs (a row range of each block
of a one-column tree); pieces of one strip count form a class, cut alike. The
classes, in order, form one sequence of strips, and lane j of W writes the
part between two strip boundaries nearest to an equal split of the direct
items' modeled cost (a fixed cost per item plus a cost per element); a
boundary moves to the nearer edge of its class when that edge is closer than
the class's fixed cost, since a split class has every item's fixed cost paid
again by a second lane. A class lying inside one part is written whole by one
lane, and only a class a boundary falls in is split, across consecutive
lanes. The bounds and every piece's nonempty lane parts are decided once with
the width and kept in the retained decision; a call hands the parts out with
`split_at_mut` before the fork, and each lane visits only the items of its
classes. Every destination of a plan group has one shape, hence one class,
so a lane's rows of a group are one common row range of all its roles. The
lane runs them in tiles of at most a quarter of one core's share of the
host's L2 of scratch (`k + n` columns; the L2's size over the cores sharing
it), as tcontract's kernel probes the cache once per process for its own
blocking (its conservative 256 KiB L2 when none is reported). A tile pays a
fixed cost per kernel call (one product, a box per role), so it should hold
as many rows as the cache serving it allows; its scratch and its source and
destination rows are about twice the scratch, so a quarter of the L2 keeps
them at half of it and leaves the rest to partly used strided lines, the
product's packing and the coefficients. A lane's share of a group is split
evenly over the fewest such tiles, each rounded to a multiple of a level of
the group's roles, so a tile is one or two boxes of each role and a short
share is never padded to a group-sized product; the products are prepared
per lane with the lane plan. Measured (median µs, heff SU(2) D=1024 one
thread / eight threads): a Xeon Platinum 9242 (1 MiB L2 per core, so a
256 KiB tile) ran 4565 / 688 at 16 KiB, 3415-3492 / 570 at 64 KiB, 3113 /
551 at 256 KiB and 3714 / 625 at 1 MiB, against 4526 / 1475 for the chunk
replay; an Apple M-series P core (16 MiB L2 shared by six, so a 682 KiB
tile) ran 1782 at 32 KiB and 1228-1304 from 256 KiB to 1 MiB on one thread.
It packs the tile's rows of
the `k` sources, runs `X U^T` through `symtn_dense::LaneGemm` on its own token
(at width one in a fork; on the caller's whole token at lane width one, so a
forced `Inner` policy keeps the product's own threading), and scatters the
`n` product rows, so each source element is read and each destination
element written once, and a lane's scratch is one tile. The tile products
are prepared from the `GemmPlans` cache before the lane fork, on the caller
thread, and kept with the width decision (per structure at lane width one);
each lane's tile buffer, which its lane grows and first writes, is the
workspace's. The handles' plans are charged to the workspace's retained
bytes. One decision prices the direct lists and the groups
together as the slowest lane's time: the fixed cost of every item and group
role of each class it writes a part of, plus that part of the class's moved
elements and products (`rows k n` multiply-adds at tcontract's `ns_per_flop`),
so whole classes price as `(setup + work) / q` and a split class as
`setup + work / q`. At W = 1 the inline item loop above runs unchanged, and
the groups follow it in whole-row tiles on the same token. A group's result
is each row's `k`-term sum, computed by the tile product, so it matches the
chunk replay within dtype rounding, not bit for bit, and may differ in the
last place across lane counts. A restricted (mixed-residency) part is
itself a canonical destination, compacted region by region, and has its own
cut. A non-canonical destination keeps the hull-run split and group chunks,
and a member batch (more than one member, or a nonzero `beta`) keeps its own
member-range driver.

Plan groups of a destination without a lane cut have no width model. A
group phase runs its chunks one after
another (`for chunk in jobs.chunks(threads)`), and each chunk pays its engine
entries, its pack, one dense batch call over its groups and its scatter, so
the phase costs the sum over chunks. The per-chunk fixed part is positive, and
how the batch call runs its jobs is the dense backend's decision, which symtn
can neither price from inside a region nor duplicate. Fewer chunks therefore
never add symtn-side cost, and a group phase takes the widest chunk the token
allows: min(groups, p) groups per chunk under Auto, the forced policy's lanes
otherwise, one on a serial engine. A wider chunk needs only larger packed
scratch, sized once per decision. Measured on a 96-thread Xeon Platinum 9242,
pack, GEMM and scatter per permute of a small U(1)xSU(2) tensor fell at every
widening, 2201, 818, 685, 614 and 440 µs for 1, 8, 16, 24 and 48 groups per
chunk. Pack and scatter inside a chunk keep their own priced widths.

Known unmodeled effect: the Singles width changes the cost of the plan-group
chunks that follow it. Measured on a 96-thread Xeon Platinum 9242 (permute of
a small U(1)xSU(2) tensor, group width 24): the chunks cost 440 µs after
inline Singles, 861 µs after Singles split 24 ways and 1152 µs after 96 ways,
while the Singles phase itself takes 1120, 177 and 150 µs. No term prices one
phase's width in another phase's cost.

The schedule compiles per-class setup, run and element totals, planned totals,
logical traffic and cumulative components over executed jobs. Model-only counts
and envelopes saturate without adding compilation failures; subtracting a
saturated prefix stays conservative. Fixed phases retain cumulative job
components, and pack columns share one compiled prefix in column order.
Scatter ownership runs depend on the chosen group chunk. On a decision-key
miss, the workspace orders each selected chunk's groups, builds its ownership
runs, reusable movement prefix and planned-extremes tree, and combines its pack/scatter summaries
before evaluating widths. These aggregates depend on the runtime group width;
the plan-only counts, extents, planned extremes and pack/job prefixes remain
compiled with the structure. Each modeled leaf reads two prefix entries in
O(1) and its planned extremes in O(log J). There are no per-candidate
allocations.
A cold pack fill is divided as execution divides it: each leaf, left to
right, takes the floor of the remaining fill over the leaves left.

With I role intervals, B blocks, F total axis metadata, and G plan groups,
compilation takes O(I log I + B + F) time and O(I+G) retained metadata.
For J_s Single jobs, J_z inactive jobs and C pack columns, the new prefix
payload is `size_of::<Job>() * (J_s + J_z + C)` bytes (224 bytes per entry:
two arrays of four `(items,runs,elements)` u64 triples and the job's own
32-byte planned extremes, the segment tree's leaves), plus
`size_of::<Planned>() * J` bytes of internal tree nodes for each phase of J >= 2
jobs, reserved once at its exact size so compilation adds a constant number of
allocations per phase. Actual capacities are charged, together with every
Summary and its inline planned totals.
Each per-dtype workspace in the engine's retained context keeps decisions for
at most 16 compiled structures. Entries are ordered by most recent use (LRU);
a missing structure reuses a dead Weak identity first, then an unused slot,
then the least recently used live entry. A changed decision key replaces that
structure's entry. Replacement reuses the width, dispatch and chunk vector
capacities, including each chunk's order, run and prefix buffers. Spare chunks
stay allocated for reuse. The existing `symtn::scratch::trim` drops the retained
context and all these decisions. The key includes the compiled structure's Weak
identity, slot budget, constants generation,
full batch strategy, dtype size, destination-read and plan-replay flags,
destination scratch length/capacity, and member count. Token team authority
and, under Auto, the exact dispatch costs at widths 2 through p complete the
key: these also determine `gate_keys.admits`, together with the compiled plan bound.
Gate admission therefore participates in memoization rather than being
assumed constant across engines. Forced strategies, including their parameters,
are part of the key; `forced_width` still resolves before model evaluation.
Forced policies retain no dispatch-cost row because their widths do not use it.
When a cold replay needs a packed-destination fill, the same decision pass
also prices that pack without the fill. A successful replay installs the warm
pack width and records the resulting scratch length/capacity, so the second
identical replay evaluates no model. A failed replay does not advance the key.

For each entry with P phases the width payload is `P * size_of::<usize>()`
bytes (8P on a 64-bit target): three direct/group decisions plus two per selected chunk, or
two member decisions. Its allocation charge uses the vector's actual capacity.
The Auto dispatch key adds `capacity * size_of::<Duration>()` bytes. Retained
chunk order/run tables charge `capacity * size_of::<ChunkMovement>()` for the
outer vector, plus each group's `capacity * size_of::<usize>()` and each run
list's `capacity * size_of::<u32>()`, scatter prefix's
`capacity * size_of::<Job>()` and its planned-extremes tree's
`capacity * size_of::<Planned>()`. Each chunk's inline size includes one additional
`usize` for its warm pack width. Temporary aggregate summaries are dropped
after deciding. The store additionally charges
`entry_capacity * size_of::<WidthDecision>()`; every initialized entry and
spare chunk contributes all of its vector capacities. Each initialized entry
also conservatively charges the Weak marker's two-usize Arc control block,
even while the structure shares it. All these charges are included in `TreeTransformWorkspace::retained_bytes`.
Gate keys retain direct budget indices
(`size_of::<usize>() * capacity`) plus their existing distinct cost/scan slots;
the existing O(p) preparation pass makes each admission lookup O(1).
On a key hit each phase reads its width in O(1), without model evaluation,
summary construction, sorting or an engine-extension lookup. The operation's
structure lookup checks at most 16 Weak identities; its exact dispatch-key
comparison costs O(p) under Auto and O(1) under forced policies. On a miss,
a fixed chooser costs O(sum_candidate q log jobs): constant-size class arithmetic per leaf and
one binary search of the cumulative elements per cut. The plan-group width costs O(1), and each chunk combines t
group summaries once in O(t). One effective width returns before cost preparation or element-count
reads.

Single-tensor one-slot, Sequential and Inner replays bypass the movement model
and calibration, using the serial item and plan-group sequence; Inner keeps
the whole token for inline kernels. Wider Auto replays retain independently
priced pack and scatter phases even when group chunk width is one.
A q-way split runs `min(q, jobs)` leaves as one fork over the whole token,
with nonzero leaf shares summing to p (differing by at most one, remainder to
the first leaves). Job boundaries follow the jobs' payload elements, not
their count (`lanes::split_leaves`, computed before the fork in O(q log jobs)
from the phase's compiled cumulative counts): cut k is the job boundary
nearest k/q of the phase's elements, kept far enough apart that each leaf
holds a job, so a leaf moves at most 1/q of the elements plus its heaviest
job. The width model prices exactly these leaves. The lane is cut left to
right before any job runs, and a refused cut runs no job.
Each destination ownership run (a maximal address-ordered stretch of
transitively overlapping hulls) stays with one writer; width cannot exceed
the number of runs. A leaf stops at its first error; the lowest failing job
and the first failing phase or GEMM determine replay's error.

Movement constants are retained separately in the caller CPU engine's bounded
extension store and fetched once per operation, before preparing all its
movement decisions. Reference entry creation and completed online updates
receive fresh process-wide generations, so a workspace cannot reuse widths
from a different engine entry or an evicted entry's replacement.
A matching entry of the machine profile (below) replaces the online
measurement: a new entry takes the stored constants, calibrated, and no
region measures them. Online measurement remains the fallback.
Online measurement runs to completion: fixed sample counts, no deadline, and
no row filled from another row. It measures, in order:

- D_item(q) at every candidate width q <= p: the production `run_native` with
  a `Split` of q leaves over the whole token, as Singles, inactive fills,
  pack, scatter and member ranges run it, with empty leaves; the median of 31
  calls after one warm-up.
- D_plan(s) at every leaf share s >= 2 that a candidate split gives
  (floor(p/q), ceil(p/q) and p): an empty `for_ranges` section of s parts on
  a token limited to s, the call Strided's planned update makes inside a leaf
  (`for_len` limits the token, `parallel_for_each` runs `for_ranges`); the
  median of 31 calls after one warm-up. A real planned role is not timed:
  Strided widens a role to all s slots only once its copy outweighs the extra
  sections, which takes millions of elements on a 96-slot pool, and the
  section is the same call.
- The two element rows (contiguous and strided), through the real replay
  writer on shared buffers, three samples per point.
- B(q) at the powers of two among those candidate widths, and p (so every
  point's D_item(q) is measured): q serial copy leaves of the item phases'
  tree split over the whole token on the row buffers (about 8 MiB of
  traffic), the median of three runs less D_item(q). The model reads widths
  between these points by linear interpolation in q.

A point fails when a fixture cannot be built, the lane runner refuses its
supply, an element row stays non-physical after the refit below, or a
bandwidth point's time less its D_item is not finite and positive. Any
failure leaves the entry uncalibrated. An Auto region of more than one slot
without calibrated constants fails closed: every modeled phase takes width
one, so no planned role fans out inside it either; this is the replay's
semantics on a one-slot engine. Its direct region, chunk scatters and member
pack run on one slot without a token (the guarded entry's serial context).
A member scatter whose `beta` is not zero or one keeps the whole token at
width one under `Auto`, since its combine kernels may fork.
Pack columns run serial walks at width one, and plan groups keep their
constant-free rule. Forced policies keep their widths and whole tokens.
A failed calibration is retried at a later movement region, at most three
calibrations per retained entry (each costs one calibration's time, below,
inside that region); after the third failure the entry stays uncalibrated
until eviction, `scratch::trim` or the engine's drop. Each attempt gives the
constants a fresh generation, so retained decisions rebuild. A calibrating
region allocates its fixtures and ladders as well, so on an Auto team engine
a repeated call is allocation-free only once the entry has calibrated or
used its three attempts: at most two regions after the first carry that cost.
An online
element row must be physical (a >= 0, r >= 0, e > 0). A negative fitted setup
or per-run term means that term is below the measurement's resolution, not
that the host differs: it is fixed at zero and each one-run sample's total is
attributed to the remaining terms (their least-squares fit on the same
samples). Beyond its largest online working set (4 MiB) an element curve keeps
the checked-in reference curve's shape, scaled to meet its last online knot;
the reference table records the CI CPU, date and run provenance. The constants
depend on timing but not on how many points happened to fit a budget. On a
96-thread Xeon Platinum 9242 the dispatch rows take 12 x 32 tree splits
(2-10 µs each) and 11 x 32 sections (0.7-39 µs), about 5 ms together; the
element rows take a few ms and the 7 bandwidth points about 5 ms. The
dispatch part grows with the number of candidate widths (at most 12) and
leaf shares (at most 2 per candidate, about 10) times the fork's cost; the
bandwidth part shrinks per point as q grows.
These measurements affect only symtn's movement model; the pool's dispatch
table and dense provider remain unchanged.
Bandwidth uses the same element costs as the serial model:
E(W) = sum_c(elements_c * e[c](W)), b1(W) = X/E(W), and
B(q, W) = min(q*b1(W), B_sat(q, W)). Setup and run costs remain in S, rather
than being charged again in E. Logical destination reads, fused member ranges
and cold fills contribute their existing element counts and traffic.

The terminal value of each measured element curve defines its memory plateau;
its knee is the first knot after the curve's minimum that reaches that value.
Online knots and the scaled reference tail both participate. B_sat is infinity
below the smaller of the largest knee of the phase's active classes and the
measured bandwidth fixture's working set: a mixed phase uses the memory cap
only after every active curve has reached its plateau, unless a measured
fixture already bounds its bandwidth. The knees are
computed once per calibration. Compiled counts supply the phase's
class weights directly, including member and cold-fill element counts, without
extra cost preparations or allocations.

Each ladder knot is measured once per calibration. Measurements below the
fixture's single-thread memory rate or below the previous accepted knot are
rejected before linear interpolation in q within the same row. Missing widths
use the nearest accepted endpoint outside the measured range; no accepted
measurement means infinity. A phase also rejects a prefix below either its
own b1(memory W) or b1(W), using the nearest accepted endpoint at or above
both rates, or infinity if none exists. The current-W check covers noise
after the knee. A bandwidth measured at a working set bounds the bandwidth of
every larger one, so the cap applies to phases whose W reaches the smaller of
the knee and the fixture's working set. Source selection never changes the
formula or chooser.

A fixed-stride member batch admits all member ranges before writing, resolves
destination scales once per role, and moves its members around one dense
submission (plan group outer, member inner). For N members, let A be the sum
of setup costs per role and P the per-member sum of run and element costs.
Its executed q ranges have critical path A+ceil(N/q)*P because their fused
walks are serial-only. This expression feeds the same chooser, including q=1
and the common aggregate bandwidth floor. A cold packed-destination fill is
also priced by its executed contiguous leaf ranges, and first-written by the
pack workers; a warm destination needs no fill. Growth within retained capacity
fills only the missing tail. Forced policies delegate to Tenferro's batch
decision: its lane count is clamped to the caller's budget and runnable jobs;
item threads stay inside each leaf token.
An executor that cannot honor a forced
batch policy refuses a
tree-transform replay, owned overwrite or member batch under a forced
`Inner`, `Outer` or `Split` policy with a typed `Unsupported` before any
coefficient preparation, write or executor call; `Auto` and `Sequential` run. Accumulating updates
(`beta` neither zero nor absent), and blocks whose normalized layout exceeds
Strided's inline fused rank of eight, are never written through a Strided
plan. The cold compile of a tree transform fans its staged groups out over
the engine's width in contiguous batches, one per one-thread lane, and
reports the first error in source order. symtn's own data movement (a tree
replay's direct writes, packs and scatters) writes the same bits at every
engine width. Results are bit-identical for one
configuration (provider, build, engine width, batch policy and work model,
inputs), whether a block placement is searched or taken from the cache. No promise is made across widths or providers: a provider GEMM may
reduce in another order at another width (faer's matrix-vector route splits
the contraction over its threads), so results agree within rounding.

[`Runtime`](../symtn/src/runtime.rs) holds prepared structural state only.
Factorizations build execution
scratch for the call and drop it on return; a prepared plan's workspace keeps
its scratch for its replays. Eager Host contractions
(`contract`, `contract_into`, `compose`, the planar contractions and every
network step) and eager Host tree transforms (`permute`, `braid`, `transpose`,
`repartition` and their `_into` forms, at every engine width) use one shared context
entry of the caller's `CpuEngine` extension store, kept between calls under that
store's entry and byte limits (64 MiB by default) and released by
[`symtn::scratch::trim`](../symtn/src/scratch.rs); a ledger that does not
fit sheds payload-sized buffers, largest first, and keeps its
structure-derived state, so that workload reallocates only the shed buffers
per call; it is dropped whole only when the rest alone does not fit.
[`symtn::scratch::engine_stats`](../symtn/src/scratch.rs) counts each shed, each
drop and each cold call. Movement
widths live in that context's replay workspace. Movement constants use
another typed entry under the same bounded store and trim
lifecycle; retaining either payload never replaces the other. Structural
and plan caches take short lookup and publication locks.

A CUDA operation borrows the caller's `CudaEngine` for its duration and
stores nothing of it. The engine owns its stream, its allocation domain and
its vendor handles (including Tenferro's fixed-size cuTENSOR plan cache);
symtn takes no device lock and sets no process-wide device configuration.
Work on one engine runs in its stream's enqueue order. A `CudaEngine` is
`Send` but not `Sync`: to submit from several threads, hold one engine per
thread. A buffer belongs to the engine that allocated it, and every device
operation refuses an operand of another engine (checked by allocation domain,
not device ordinal, so a second engine on the same device is refused too)
before any transfer or submission. `place` for a `CudaEngine` refuses a device
tensor of another engine the same way; moving data between engines is an
explicit `place(&mut cpu)` followed by `place(&mut other)`. A non-CUDA engine
given to a device operation, or a
CUDA engine given to a Host-only entry, is a typed refusal.

Opening a `CudaEngine` is expensive: tenferro-gpu compiles its device kernels
with NVRTC, seconds per kernel module (about 8 s for a whole module
on an A100). Hold one long-lived engine per device and thread rather than
opening one per task. Setting `TENFERRO_CUDA_ARTIFACT_CACHE=<dir>` persists
the compiled kernels in `<dir>`, so later engines and processes read them back
in milliseconds; unset, the compiled kernels live only in memory.

symtn launches kernels of its own. The first is the descriptor-table
move kernel that replays a tree transform in waves: first one launch of its recouple entry
for the recoupling blocks recoupled in the kernel and one launch of its move
entry for Single moves, inactive-layout fills and the packs of blocks a GEMM
recouples, then one vendor GEMM per buffered block and one move-entry
launch for their scatters. Which blocks a transform buffers is decided for
the transform as a whole: a stage that buffers anything pays its scatter
launch once, and the GEMMs are priced by the core step's vendor-GEMM model.
A grouped launch of the buffered GEMMs was measured and won on no fixture
(they are few and tall-skinny), so they stay vendor GEMMs. An eager contraction's two source transforms
share their wave-0 launches when neither recouples by GEMM: one table holds
both transforms' items, each tagged with the operand set it reads and writes,
kept per ordered pair of transforms beside their own tables. An entry with no work is not launched; the
recouple loop has its own entry so its registers never lower the occupancy
of plain moves. The prices (`symtn_dense::cost::CudaRecoupleCosts::SM80`) are
fitted on an A100 and used for every device class until another is measured;
they change speed and the order of a recoupled sum, never which values are
computed. The second is the grouped GEMM of a contraction's core step: one
launch computes the coupled-sector GEMM jobs the step keeps grouped, each
job cut into 32×32 output tiles, every dtype (complex
included) and the member axis of a prepared plan in the same launch. Its job
table (offsets, shapes and per-job coefficients, `O(jobs)` words) is built
once per job content, payload dtype and engine, uploaded once and kept in the
engine's device cache with its bytes charged, for eager calls and prepared
plans alike, so a warm call uploads nothing. The cache is keyed by the jobs'
content rather than by a plan object, because an eager call compiles its core
plan afresh each time. The other jobs are cuBLAS GEMMs after the launch.
That is TensorKit#611's grouped/direct split, decided once per step. The
launch lasts one longest chain of 16-wide `k` panels per wave of the tiles
the device keeps resident. Each vendor GEMM costs a launch plus a term in its
`k` and a term in its multiply-adds. The step keeps grouped the prefix
of its jobs, ordered by panels and tiles, that minimizes the sum
(`symtn_dense::cost::CudaGroupedGemmCosts::SM80`, fitted on an A100 and used
for every device class until another is measured). Jobs that each lose to a
vendor GEMM alone can thus win together. The split changes speed and a job's
summation order, never which values are computed.
The device factorizations add two more. The column gauge applies the Host
gauge to SVD and EIGH factors in one launch per factor. The small-block QR
solves every block of a `qr_compact` call that its rule sends there in one
launch: one thread block per sector block with its own shape (no padding),
the working set in shared memory up to the device's opt-in limit, LAPACK's
Householder `geqr2`/`ung2r` and the positive-diagonal gauge, `Q` and `R`
written straight into the outputs. Its job table is built per call
(`O(blocks)` words, one upload), and the other blocks run tenferro's
per-block QR after the launch. The rule
(`symtn_dense::cost::CudaSmallFactorCosts`) takes the prefix of the fitting
blocks, ordered by footprint, that minimizes the launch's waves plus the
per-block solves of the rest; it changes speed and rounding-level values
(columns of `q` past a block's rank are rounding-determined on either
route), never the gauge or the error. The small-block EIGH does the same for
`eigh_full`: two-sided cyclic Jacobi on the lower triangle, one thread block
per sector block, the eigenvalues ranked ascending and the Host gauge applied
in the kernel, `v` and the diagonal of `d` written in place, one status word
per block read back once per call; its price includes the expected Jacobi
sweeps, and the other blocks keep cuSOLVER `syevd`. The small-block SVD does
the same for `svd_compact`: one-sided Jacobi on the shorter side (a pair of
columns rotates while their cosine exceeds the computed cosine's resolution
and both lie above a null floor of `ε·‖A‖_F`, whose columns are completed
orthonormally), the singular values ranked descending and the Host gauge
applied in the kernel, `u`, `vh` and the diagonal of `s` written in place,
one status word per block; the other blocks keep tenferro's device SVD.
Each payload's prices come from the device's machine-profile entry when one
matches, else from the built-in A100 table.

The machine profile is one text file of per-machine constants:
`$SYMTN_MACHINE_PROFILE` (the value `off` disables it), else
`$XDG_CONFIG_HOME/symtn/machine-profile`, else
`~/.config/symtn/machine-profile`. symtn reads it and never writes it. It
is parsed once per process and holds at most 64 entries, each a table's constants for one identity and model
version: a GPU's name, compute capability, SM count, shared memory per SM
and driver version (tenferro exposes no cuSOLVER version), or a host's
kernel class, CPU brand (Linux with a cpuinfo `model name`, so not most ARM
Linux systems), logical CPU count and thread budget; thread pinning is not
part of it and only affects how well the widths are priced.
Each engine resolves its entries once into its extension store. An entry
that does not match or does not parse is ignored, never an error, since
these tables change only speed and rounding;
`symtn::expert::machine_profile_status` names each table's source and why
an entry was ignored; it reports the movement table only for an engine the
movement model prices (more than one thread, `Auto`, not broken). A
small-factor entry's CTAs per SM must lie in 1..=8. Tests in this repository run with the profile off
(`.cargo/config.toml`).
Each kernel is CUDA C++ compiled with NVRTC once per process and device
architecture (about 0.8 s on an A100; tenferro's artifact cache serves only
tenferro's own kernels) and loaded once per engine into tenferro's
vendor-resource store (about 0.5 s), on tenferro's stream through its public
raw session. `CudaDenseContext::warm_up` pays both up front.

Every other device GEMM — a contraction core job the split sends individual,
a buffered recoupling block, a sector inner product, a factor assembly — is
one cuBLAS call on the operand blocks in place at their offsets (one
strided-batched call per job for a member stack), on tenferro's stream
through the same raw session: no operand copy, no scratch output and no copy
back, as TensorKit's `mul!` issues one vendor GEMM per coupled block. An adjoint operand is
cuBLAS's conjugate-transpose op. `beta = 0` overwrites without reading the
destination; `alpha = 0` and an empty contraction write `beta · C` without
reading the operands, as the Host does, in place with no upload (a zero fill,
or one cuBLAS scale), so a warm call transfers nothing at any `alpha` or
`beta`. A region that is not a BLAS matrix,
or a size beyond cuBLAS's 32-bit range, is a typed `Unsupported`, never a
copied fallback. The handle is symtn's own, one per engine in tenferro's
vendor-resource store (host pointer mode, default math mode, so no TF32),
destroyed with the engine; its internal workspace is cuBLAS's, a fixed
per-engine amount outside tenferro's pool. The device accumulation order is
cuBLAS's or the grouped kernel's: it agrees with the Host within the
documented tolerance, not bitwise. The grouped kernel sums each output
element in one thread in ascending `k` order with fused multiply-adds, with
no split-`k` and no atomics, so replaying one plan on one device and build is
bit-identical.

Device execution scratch — a tree transform's uploaded coefficient vectors,
move tables and pack/scatter workspaces, a contraction's operand scratch, the region
primitive's scalar templates — lives for one eager operation, `*_into`
included. A prepared plan's workspace keeps its own device buffers and the
scalar templates of its fills, lending the templates to each call, and a
shared handle to its core GEMM table. The engine's cache charges the table
while it holds it, and the workspace once it alone does. A warm replay
therefore uploads nothing, whatever the engine's bounded caches evict. A call on another engine drops that state — scratch,
templates and the workspace's retained outputs alike — before any work,
rather than submits or keeps it, so a workspace can follow a caller who
switches engines. A network's steps are eager operations and keep no device
scratch between calls.

## Device validation

Tree-transform admission checks structure, workspace arithmetic and exact
lengths before placement/context/capability checks or device work.
`OperationError::{StructureMismatch, ElementCountMismatch, ElementCountOverflow}`
preserve the corresponding Host error categories. Executor-only failures
(placement, context, aliasing, regions, workspace/readiness) map to
`InvalidArgument`. See
[`opaque_admission.rs`](../symtn-operations/src/opaque_admission.rs).

`CudaSpectrum` records the engine (allocation domain) whose solver produced
it. Every consumer checks it, and any destination, before submission, allocation or empty-input
return. This is a resource guard, not a categorical convention ported from
TensorKit, TensorOperations or QSpace. Spectra can remain device-resident;
collecting sector
spectra with `cuda_download_spectra` uses at most one payload transfer and a
host synchronization. See
[`factorization.rs`](../symtn-dense/src/cuda_adapter/factorization.rs).

## Device test runner

CI has no GPU. On a host with a free device, run
[`scripts/run-device-tests.sh`](../scripts/run-device-tests.sh):

```sh
CUDA_VISIBLE_DEVICES=<free ordinal> scripts/run-device-tests.sh [--two-gpu] [--out DIR]
```

The caller selects unoccupied devices. The script runs workspace tests with
`--locked --no-default-features --features cuda,cpu-faer,cgc-gen`, including
ignored device tests serially, then doctests; `cgc-gen` builds the generated
Lie categories the checked-Generic device tests need (SU(3), SU(4), Sp(4),
G2, SU(2)×U(1), SU(3)×U(1)). Its `non_device` list excludes ignored
CPU measurements, exhaustive sweeps and external-tool tests; add new ignored
non-device tests there.

Without `--two-gpu`, the foreign-device destination and spectrum tests are
reported `NOT RUN`. With it, select two free devices. Other skipped failures
must be disclosed, not treated as passing coverage. Logs include the commit,
GPU/driver, individual test results, counts and `RESULT: PASS/FAIL`; failure
returns nonzero.

Validate CUDA execution changes with this script and record the tested
revision and evidence in the CUDA tracking issue. A failing or unexplained `NOT RUN` entry is not passing
evidence. Scaling claims additionally need pinned provider, build, thread
count, workload and raw measurements; wall-clock timing is not a CI gate.
