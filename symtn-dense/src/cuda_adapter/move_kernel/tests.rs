//! The move kernel against a Host walk of the same items, in every payload
//! dtype and `β` mode, over special values: the kernel promises the Host's
//! IEEE operations in the Host's order (a Recouple element sums its source
//! trees in list order), so the comparison is bitwise (NaN bit patterns
//! folded: the GPU and x86 generate different NaN payloads).

use std::ops::{Add, Mul};

use num_complex::{Complex32, Complex64};

use super::*;
use crate::tests::cuda_move_item as item;
use crate::{CudaMoveItem, CudaMoveKind, CudaRecoupleSources};

trait Lane: CudaScalar + Mul<Output = Self> + Add<Output = Self> + std::fmt::Debug {
    fn make(re: f64, im: f64) -> Self;
    fn re(self) -> f64;
    fn conj(self) -> Self;
    /// Componentwise by a real-lane value, as `num_complex`'s `Complex * T`.
    fn scale(self, c: f64) -> Self;
    fn folded(self) -> [u64; 2];
}

macro_rules! real_lane {
    ($t:ty) => {
        impl Lane for $t {
            fn make(re: f64, _im: f64) -> Self {
                re as $t
            }
            fn re(self) -> f64 {
                f64::from(self)
            }
            fn conj(self) -> Self {
                self
            }
            fn scale(self, c: f64) -> Self {
                self * c as $t
            }
            fn folded(self) -> [u64; 2] {
                [
                    if self.is_nan() {
                        1
                    } else {
                        u64::from(self.to_bits())
                    },
                    0,
                ]
            }
        }
    };
}
macro_rules! complex_lane {
    ($t:ty, $r:ty) => {
        impl Lane for $t {
            fn make(re: f64, im: f64) -> Self {
                <$t>::new(re as $r, im as $r)
            }
            fn re(self) -> f64 {
                f64::from(self.re)
            }
            fn conj(self) -> Self {
                num_complex::Complex::conj(&self)
            }
            fn scale(self, c: f64) -> Self {
                self * c as $r
            }
            fn folded(self) -> [u64; 2] {
                let part = |x: $r| {
                    if x.is_nan() {
                        1
                    } else {
                        u64::from(x.to_bits())
                    }
                };
                [part(self.re), part(self.im)]
            }
        }
    };
}
real_lane!(f32);
real_lane!(f64);
complex_lane!(Complex32, f32);
complex_lane!(Complex64, f64);

/// A Recouple item reading `list` with row `row` of `U`.
fn recouple(dims: &[usize], dst: (&[usize], usize), list: usize, row: usize) -> CudaMoveItem {
    CudaMoveItem {
        src_strides: Vec::new(),
        coefficient: Some(row),
        sources: Some(list),
        ..item(CudaMoveKind::Recouple, dims, dst, (&[], 0))
    }
}

/// Recouple source lists: three `[3, 4]` trees of different strides (the
/// first over the special values), two `[40, 40]` trees (a tile-split
/// item), two rank-0 trees (one an infinity), and two trees each of rank 1,
/// 3, 4 and 9, so every rank the kernel specialises and its runtime-rank
/// fallback run.
fn sources() -> Vec<CudaRecoupleSources> {
    vec![
        CudaRecoupleSources {
            offsets: vec![0, 6100, 6200],
            strides: vec![1, 3, 4, 1, 1, 5],
        },
        CudaRecoupleSources {
            offsets: vec![5000, 6500],
            strides: vec![1, 40, 40, 1],
        },
        CudaRecoupleSources {
            offsets: vec![100, 7],
            strides: Vec::new(),
        },
        CudaRecoupleSources {
            offsets: vec![200, 300],
            strides: vec![1, 2],
        },
        CudaRecoupleSources {
            offsets: vec![400, 500],
            strides: vec![1, 2, 6, 12, 4, 1],
        },
        CudaRecoupleSources {
            offsets: vec![600, 700],
            strides: vec![1, 2, 4, 8, 12, 6, 3, 1],
        },
        CudaRecoupleSources {
            offsets: vec![1000, 2000],
            strides: (0..9)
                .map(|r| 1 << r)
                .chain((0..9).rev().map(|r| 1 << r))
                .collect(),
        },
    ]
}

/// Unit and scaled moves (one over special values), θ, a zero fill, a
/// tile-split item, two transposed items, a transposed pack, Recouple items
/// over [`sources`] (with θ, a zero recoupling entry, tile-split and rank 0),
/// and two scatters out of the workspace.
fn waves<D: Lane>(conjugate: bool) -> [Vec<CudaMoveItem>; 2] {
    use CudaMoveKind::*;
    let theta = |t: f64| Some(D::make(t, 0.0).bit_pattern()[0]);
    let mut scaled = item(Move, &[3, 4, 5], (&[1, 3, 12], 37), (&[20, 1, 4], 100));
    scaled.coefficient = Some(0);
    let mut split = item(Move, &[50, 50], (&[1, 50], 147), (&[1, 60], 300));
    split.coefficient = Some(1);
    split.theta_bits = theta(-1.0);
    let mut turned = item(
        Move,
        &[33, 40, 2],
        (&[1, 33, 1320], 5797),
        (&[40, 1, 1320], 4000),
    );
    turned.coefficient = Some(2);
    turned.theta_bits = theta(0.5);
    let mut wave0 = vec![
        item(Move, &[37], (&[1], 0), (&[1], 0)),
        scaled,
        item(Zero, &[50], (&[1], 97), (&[0], 0)),
        split,
        item(Move, &[70, 45], (&[1, 70], 2647), (&[45, 1], 3300)),
        turned,
        item(Pack, &[40, 33], (&[1, 40], 0), (&[33, 1], 100)),
        recouple(&[3, 4], (&[1, 3], 10_000), 0, 3),
        CudaMoveItem {
            theta_bits: theta(-1.0),
            ..recouple(&[3, 4], (&[4, 1], 10_012), 0, 6)
        },
        recouple(&[40, 40], (&[1, 40], 10_100), 1, 9),
        recouple(&[], (&[], 11_800), 2, 11),
        recouple(&[7], (&[1], 12_000), 3, 9),
        recouple(&[2, 3, 4], (&[1, 2, 6], 12_100), 4, 11),
        recouple(&[2, 2, 2, 3], (&[1, 2, 4, 8], 12_200), 5, 9),
        recouple(
            &[2; 9],
            (&[1, 2, 4, 8, 16, 32, 64, 128, 256], 12_300),
            6,
            11,
        ),
    ];
    for entry in &mut wave0 {
        entry.conjugate = conjugate && entry.kind != Zero;
    }
    let mut scatter = item(Scatter, &[40, 33], (&[33, 1], 8500), (&[1, 40], 0));
    scatter.theta_bits = theta(-1.0);
    let wave1 = vec![scatter, item(Scatter, &[7], (&[1], 9900), (&[1], 1400))];
    [wave0, wave1]
}

const SRC_LEN: usize = 8192;
const DST_LEN: usize = 13_000;
const WS_LEN: usize = 2000;

fn data<D: Lane>(len: usize, salt: usize) -> Vec<D> {
    let mut v: Vec<D> = (0..len)
        .map(|i| {
            D::make(
                (((i + salt) * 37 % 101) as f64 - 50.0) / 7.0,
                (((i + salt) * 13 % 59) as f64 - 29.0) / 3.0,
            )
        })
        .collect();
    v[3] = D::make(f64::INFINITY, -0.0);
    v[4] = D::make(-0.0, f64::NEG_INFINITY);
    v[5] = D::make(f64::NAN, 1.0);
    v[6] = D::make(1e-310, -1e-40);
    v[100] = D::make(f64::INFINITY, 0.0);
    v
}

/// The coefficient payload: three Single coefficients with nonzero
/// imaginary parts, which the kernel must never read, then the recoupling
/// rows, real as the Host converts them (`coefficient_as_data`), one entry
/// zero.
fn coefficients<D: Lane>() -> Vec<D> {
    [
        (0.7, 9.0),
        (-1.25, -3.0),
        (0.3, 1.0),
        (0.5, 0.0),
        (0.0, 0.0),
        (-2.0, 0.0),
        (1.5, 0.0),
        (-0.25, 0.0),
        (3.0, 0.0),
        (0.75, 0.0),
        (-1.0, 0.0),
        (2.0, 0.0),
        (0.0, 0.0),
    ]
    .into_iter()
    .map(|(re, im)| D::make(re, im))
    .collect()
}

#[derive(Clone, Copy)]
struct Mode<D> {
    alpha: D,
    beta: CudaRegionBeta<D>,
}

/// The Host's arithmetic over the item list, walked directly; a Recouple
/// element is `α′·Σ_j U[i, j]·x_j`, summed from the first term in list order
/// with the full payload product, as the Host's GEMM multiplies.
#[allow(clippy::too_many_arguments)]
fn host<D: Lane>(
    waves: &[Vec<CudaMoveItem>; 2],
    lists: &[CudaRecoupleSources],
    src: &[D],
    coef: &[D],
    ws_dst: &[D],
    dst: &mut [D],
    ws_src: &mut [D],
    mode: Mode<D>,
) {
    let zero = mode.alpha == D::ZERO;
    let put = |slot: &mut D, y: D| match mode.beta {
        CudaRegionBeta::Overwrite => *slot = y,
        CudaRegionBeta::Accumulate => *slot = *slot + y,
        CudaRegionBeta::Scale(beta) => *slot = beta * *slot + y,
    };
    let put_zero = |slot: &mut D| match mode.beta {
        CudaRegionBeta::Overwrite => *slot = D::ZERO,
        CudaRegionBeta::Accumulate => {}
        CudaRegionBeta::Scale(beta) => *slot = beta * *slot,
    };
    for entry in waves.iter().flatten() {
        let rank = entry.dims.len();
        let mut at = vec![0usize; rank];
        for _ in 0..entry.dims.iter().product::<usize>() {
            let pos = |offset: usize, strides: &[usize]| {
                offset + (0..rank).map(|r| at[r] * strides[r]).sum::<usize>()
            };
            let dp = pos(entry.dst_offset, &entry.dst_strides);
            let sp = if entry.kind == CudaMoveKind::Recouple {
                0
            } else {
                pos(entry.src_offset, &entry.src_strides)
            };
            let read = |x: D| if entry.conjugate { x.conj() } else { x };
            let scaled = |x: D| {
                let alpha = match entry.theta_bits {
                    Some(_) => {
                        let theta = waves_theta::<D>(entry);
                        mode.alpha.scale(theta)
                    }
                    None => mode.alpha,
                };
                let c = entry.coefficient.map(|index| coef[index].re());
                match (alpha == D::ONE, c) {
                    (true, None) => x,
                    (true, Some(c)) => x.scale(c),
                    (false, None) => alpha * x,
                    (false, Some(c)) => alpha.scale(c) * x,
                }
            };
            let recoupled = || {
                let list = &lists[entry.sources.unwrap()];
                let row = entry.coefficient.unwrap();
                (0..list.offsets.len())
                    .map(|j| {
                        coef[row + j]
                            * read(
                                src[pos(list.offsets[j], &list.strides[j * rank..(j + 1) * rank])],
                            )
                    })
                    .reduce(|acc, term| acc + term)
                    .unwrap()
            };
            let alpha = match entry.theta_bits {
                Some(_) => mode.alpha.scale(waves_theta::<D>(entry)),
                None => mode.alpha,
            };
            match entry.kind {
                CudaMoveKind::Recouple if !zero => put(
                    &mut dst[dp],
                    if alpha == D::ONE {
                        recoupled()
                    } else {
                        alpha * recoupled()
                    },
                ),
                CudaMoveKind::Pack if !zero => ws_src[dp] = read(src[sp]),
                CudaMoveKind::Pack => {}
                CudaMoveKind::Zero => put_zero(&mut dst[dp]),
                _ if zero => put_zero(&mut dst[dp]),
                CudaMoveKind::Move => put(&mut dst[dp], scaled(read(src[sp]))),
                CudaMoveKind::Scatter => put(&mut dst[dp], scaled(read(ws_dst[sp]))),
                CudaMoveKind::Recouple => unreachable!("handled above"),
            }
            for r in 0..rank {
                at[r] += 1;
                if at[r] < entry.dims[r] {
                    break;
                }
                at[r] = 0;
            }
        }
    }
}

/// θ of an item, back from its real-lane bits.
fn waves_theta<D: Lane>(entry: &CudaMoveItem) -> f64 {
    let bits = entry.theta_bits.unwrap_or(0);
    if std::mem::size_of::<D>() == 4 || std::mem::size_of::<D>() == 8 && D::IS_COMPLEX {
        f64::from(f32::from_bits(bits as u32))
    } else {
        f64::from_bits(bits)
    }
}

fn run<D: Lane>(ctx: &mut CudaDenseContext) {
    let modes = [
        Mode {
            alpha: D::ONE,
            beta: CudaRegionBeta::Overwrite,
        },
        Mode {
            alpha: D::make(2.5, -0.5),
            beta: CudaRegionBeta::Accumulate,
        },
        Mode {
            alpha: D::make(0.75, 0.25),
            beta: CudaRegionBeta::Scale(D::make(0.5, 0.125)),
        },
        Mode {
            alpha: D::make(-0.0, 0.0),
            beta: CudaRegionBeta::Overwrite,
        },
    ];
    for conjugate in [false, true] {
        let waves = waves::<D>(conjugate);
        let lists = sources();
        let table = CudaMoveTableHost::build([&waves[0], &waves[1]], &lists).unwrap();
        let table = CudaMoveTable::upload(ctx, &table).unwrap().unwrap();
        let (src_h, coef_h, ws_dst_h) = (
            data::<D>(SRC_LEN, 0),
            coefficients::<D>(),
            data::<D>(WS_LEN, 7),
        );
        let src = CudaDenseStorage::upload(ctx, &src_h).unwrap();
        let coef = CudaDenseStorage::upload(ctx, &coef_h).unwrap();
        let ws_dst = CudaDenseStorage::upload(ctx, &ws_dst_h).unwrap();
        for (index, mode) in modes.into_iter().enumerate() {
            // Overwrite starts from NaN, which must not survive.
            let dst0 = if matches!(mode.beta, CudaRegionBeta::Overwrite) {
                vec![D::make(f64::NAN, f64::NAN); DST_LEN]
            } else {
                data::<D>(DST_LEN, 3)
            };
            let ws0 = vec![D::make(f64::NAN, 0.0); WS_LEN];
            let mut dst = CudaDenseStorage::upload(ctx, &dst0).unwrap();
            let mut ws_src = CudaDenseStorage::upload(ctx, &ws0).unwrap();
            for wave in 0..2 {
                let operands = CudaMoveOperands {
                    source: &src,
                    destination: &mut dst,
                    workspace: Some((&mut ws_src, &ws_dst)),
                    coefficients: Some(&coef),
                    second: None,
                    members: None,
                };
                cuda_move_launch::<D>(ctx, &table, wave, operands, mode.alpha, mode.beta).unwrap();
            }
            let (mut want, mut want_ws) = (dst0.clone(), ws0.clone());
            host(
                &waves,
                &lists,
                &src_h,
                &coef_h,
                &ws_dst_h,
                &mut want,
                &mut want_ws,
                mode,
            );
            let fold = |v: &[D]| v.iter().map(|x| x.folded()).collect::<Vec<_>>();
            let what = format!("{:?} mode {index} conj {conjugate}", D::DTYPE);
            assert_eq!(
                fold(&dst.download::<D>(ctx).unwrap()),
                fold(&want),
                "{what}: destination"
            );
            assert_eq!(
                fold(&ws_src.download::<D>(ctx).unwrap()),
                fold(&want_ws),
                "{what}: workspace"
            );
        }
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn every_wave_matches_the_hosts_arithmetic_bit_for_bit() {
    let mut engine =
        tenferro_gpu::cuda::CudaEngine::open(tenferro_gpu::cuda::CudaDeviceId::from_ordinal(0))
            .unwrap();
    let mut ctx = CudaDenseContext::new(&mut engine).unwrap();
    run::<f32>(&mut ctx);
    run::<f64>(&mut ctx);
    run::<Complex32>(&mut ctx);
    run::<Complex64>(&mut ctx);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn every_member_of_one_launch_matches_the_hosts_arithmetic() {
    // What: both waves over three members apart by more than their bounds,
    // with the members of a workspace column next to each other. Each member
    // is the Host walk of its own operands, and the elements between members
    // are untouched.
    fn run_members<D: Lane>(ctx: &mut CudaDenseContext) {
        const MEMBERS: usize = 3;
        let (src_stride, dst_stride) = (SRC_LEN + 5, DST_LEN + 7);
        let items = waves::<D>(false);
        let lists = sources();
        let host_table = CudaMoveTableHost::build([&items[0], &items[1]], &lists).unwrap();
        let table = CudaMoveTable::upload(ctx, &host_table).unwrap().unwrap();
        let (src_h, coef_h) = (data::<D>(MEMBERS * src_stride, 0), coefficients::<D>());
        let mut want = data::<D>(MEMBERS * dst_stride, 3);
        let mode = Mode {
            alpha: D::make(0.75, 0.25),
            beta: CudaRegionBeta::Scale(D::make(0.5, 0.125)),
        };
        let src = CudaDenseStorage::upload(ctx, &src_h).unwrap();
        let coef = CudaDenseStorage::upload(ctx, &coef_h).unwrap();
        let mut dst = CudaDenseStorage::upload(ctx, &want).unwrap();
        let mut want_ws = vec![D::make(f64::NAN, 0.0); MEMBERS * WS_LEN];
        let ws_dst_h = data::<D>(MEMBERS * WS_LEN, 7);
        let mut ws_src = CudaDenseStorage::upload(ctx, &want_ws).unwrap();
        let ws_dst = CudaDenseStorage::upload(ctx, &ws_dst_h).unwrap();
        for wave in 0..2 {
            let operands = CudaMoveOperands {
                source: &src,
                destination: &mut dst,
                workspace: Some((&mut ws_src, &ws_dst)),
                coefficients: Some(&coef),
                second: None,
                members: Some(CudaMoveMembers {
                    count: MEMBERS,
                    strides: [[src_stride, dst_stride], [0; 2]],
                }),
            };
            cuda_move_launch::<D>(ctx, &table, wave, operands, mode.alpha, mode.beta).unwrap();
        }
        // Every column's one-member positions beside its positions in the
        // stack's workspace: the members of a column are neighbours.
        let columns = |kind: CudaMoveKind, member: usize| -> Vec<(usize, usize)> {
            let of_kind = items.iter().flatten().filter(|entry| entry.kind == kind);
            of_kind
                .flat_map(|entry| {
                    let n: usize = entry.dims.iter().product();
                    let base = match kind {
                        CudaMoveKind::Pack => entry.dst_offset,
                        _ => entry.src_offset,
                    };
                    (0..n).map(move |i| (base + i, MEMBERS * base + member * n + i))
                })
                .collect()
        };
        for member in 0..MEMBERS {
            let mut scattered = vec![D::ZERO; WS_LEN];
            for (one, all) in columns(CudaMoveKind::Scatter, member) {
                scattered[one] = ws_dst_h[all];
            }
            let mut packed = vec![D::ZERO; WS_LEN];
            host(
                &items,
                &lists,
                &src_h[member * src_stride..],
                &coef_h,
                &scattered,
                &mut want[member * dst_stride..],
                &mut packed,
                mode,
            );
            for (one, all) in columns(CudaMoveKind::Pack, member) {
                want_ws[all] = packed[one];
            }
        }
        let fold = |v: &[D]| v.iter().map(|x| x.folded()).collect::<Vec<_>>();
        assert_eq!(
            fold(&dst.download::<D>(ctx).unwrap()),
            fold(&want),
            "{:?}",
            D::DTYPE
        );
        assert_eq!(
            fold(&ws_src.download::<D>(ctx).unwrap()),
            fold(&want_ws),
            "{:?}: workspace",
            D::DTYPE
        );
    }
    let mut engine =
        tenferro_gpu::cuda::CudaEngine::open(tenferro_gpu::cuda::CudaDeviceId::from_ordinal(0))
            .unwrap();
    let mut ctx = CudaDenseContext::new(&mut engine).unwrap();
    run_members::<f32>(&mut ctx);
    run_members::<f64>(&mut ctx);
    run_members::<Complex32>(&mut ctx);
    run_members::<Complex64>(&mut ctx);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn members_beyond_the_grid_limit_are_all_written() {
    // What: 65537 members, two more than the grid's y-dimension holds, so a
    // block of each entry runs a second member. Member `m` holds the sources
    // `x = [m, m + 0.5]`; the move writes `x + 2·old` and the recoupling
    // `3·x[0] - x[1] + 2·old`, exact in binary.
    const MEMBERS: usize = 65_537;
    let mut engine =
        tenferro_gpu::cuda::CudaEngine::open(tenferro_gpu::cuda::CudaDeviceId::from_ordinal(0))
            .unwrap();
    let mut ctx = CudaDenseContext::new(&mut engine).unwrap();
    let items = [
        item(CudaMoveKind::Move, &[2], (&[1], 0), (&[1], 0)),
        recouple(&[], (&[], 2), 0, 0),
    ];
    let lists = [CudaRecoupleSources {
        offsets: vec![0, 1],
        strides: Vec::new(),
    }];
    let host = CudaMoveTableHost::build([&items, &[]], &lists).unwrap();
    let table = CudaMoveTable::upload(&ctx, &host).unwrap().unwrap();
    let source: Vec<f64> = (0..MEMBERS)
        .flat_map(|m| [m as f64, m as f64 + 0.5])
        .collect();
    let old: Vec<f64> = (0..3 * MEMBERS).map(|i| i as f64).collect();
    let src = CudaDenseStorage::upload(&ctx, &source).unwrap();
    let coef = CudaDenseStorage::upload(&ctx, &[3.0_f64, -1.0]).unwrap();
    let mut dst = CudaDenseStorage::upload(&ctx, &old).unwrap();
    let operands = CudaMoveOperands {
        source: &src,
        destination: &mut dst,
        workspace: None,
        coefficients: Some(&coef),
        second: None,
        members: Some(CudaMoveMembers {
            count: MEMBERS,
            strides: [[2, 3], [0; 2]],
        }),
    };
    cuda_move_launch::<f64>(
        &mut ctx,
        &table,
        0,
        operands,
        1.0,
        CudaRegionBeta::Scale(2.0),
    )
    .unwrap();
    let expected: Vec<f64> = (0..MEMBERS)
        .flat_map(|m| {
            let (x, y, at) = (m as f64, m as f64 + 0.5, 3 * m);
            [
                x + 2.0 * old[at],
                y + 2.0 * old[at + 1],
                3.0 * x - y + 2.0 * old[at + 2],
            ]
        })
        .collect();
    assert_eq!(dst.download::<f64>(&ctx).unwrap(), expected);
}

#[test]
fn the_launch_admits_only_disjoint_members_within_their_operands() {
    // What: three members of a paired table. The first transform's members
    // reach source 2·10 + 4, destination 2·6 + 5, workspace source 3·6
    // and workspace destination 3·7, the second's source 2·7 + 3 and
    // destination 2·8 + 8; each refused row is one element or one
    // stride short of an admitted one.
    type Field = fn(&mut CudaMoveBounds) -> &mut usize;
    let bounds = [
        CudaMoveBounds {
            source: 4,
            destination: 5,
            workspace_source: 6,
            workspace_destination: 7,
            coefficients: 2,
        },
        CudaMoveBounds {
            source: 3,
            destination: 8,
            coefficients: 1,
            ..CudaMoveBounds::default()
        },
    ];
    let lengths = [
        CudaMoveBounds {
            source: 24,
            destination: 17,
            workspace_source: 18,
            workspace_destination: 21,
            coefficients: 2,
        },
        CudaMoveBounds {
            source: 17,
            destination: 24,
            coefficients: 1,
            ..CudaMoveBounds::default()
        },
    ];
    let members = CudaMoveMembers {
        count: 3,
        strides: [[10, 6], [7, 8]],
    };
    assert!(admit_members(bounds, lengths, members).is_ok());
    let refused = |bounds, lengths, members| {
        matches!(
            admit_members(bounds, lengths, members),
            Err(DenseError::OutOfBounds)
        )
    };
    for side in 0..2 {
        let mut overlapping = members;
        overlapping.strides[side][1] = bounds[side].destination - 1;
        assert!(refused(bounds, lengths, overlapping), "stride of {side}");
        let fields: [Field; 3] = [
            |b| &mut b.source,
            |b| &mut b.destination,
            |b| &mut b.coefficients,
        ];
        for field in fields {
            let mut short = lengths;
            *field(&mut short[side]) -= 1;
            assert!(refused(bounds, short, members), "{side}: {short:?}");
        }
        let mut far = members;
        far.strides[side][0] = usize::MAX;
        assert!(refused(bounds, lengths, far), "an extent that overflows");
    }

    // The workspace, which only the first transform uses.
    let fields: [Field; 2] = [
        |b| &mut b.workspace_source,
        |b| &mut b.workspace_destination,
    ];
    for field in fields {
        let mut short = lengths;
        *field(&mut short[0]) -= 1;
        assert!(refused(bounds, short, members), "{short:?}");
    }

    // One member reads no stride.
    let one = CudaMoveMembers {
        count: 1,
        strides: [[0; 2]; 2],
    };
    assert!(admit_members(bounds, bounds, one).is_ok());
    assert!(
        refused(bounds, [CudaMoveBounds::default(), bounds[1]], one),
        "absent operands"
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn a_refused_launch_writes_nothing() {
    // What: the launch admits its operands before it submits, so a short
    // destination, overlapping members and a workspace short of one of the
    // members are errors that leave the destination as it was.
    let mut engine =
        tenferro_gpu::cuda::CudaEngine::open(tenferro_gpu::cuda::CudaDeviceId::from_ordinal(0))
            .unwrap();
    let mut ctx = CudaDenseContext::new(&mut engine).unwrap();
    let table = |ctx: &CudaDenseContext, items: &[CudaMoveItem]| {
        let host = CudaMoveTableHost::build([items, &[]], &[]).unwrap();
        CudaMoveTable::upload(ctx, &host).unwrap().unwrap()
    };
    let entry = || item(CudaMoveKind::Move, &[4], (&[1], 0), (&[1], 0));
    let plain = table(&ctx, &[entry()]);
    let packing = table(
        &ctx,
        &[
            entry(),
            item(CudaMoveKind::Pack, &[4], (&[1], 0), (&[1], 0)),
        ],
    );
    let src = CudaDenseStorage::upload(&ctx, &[1.0_f64; 8]).unwrap();
    let mut pack = CudaDenseStorage::upload(&ctx, &[5.0_f64; 7]).unwrap();
    let scatter = CudaDenseStorage::upload(&ctx, &[5.0_f64; 8]).unwrap();
    let two = |stride| {
        Some(CudaMoveMembers {
            count: 2,
            strides: [[4, stride], [0; 2]],
        })
    };
    for (table, len, members) in [
        (&plain, 3, None),
        (&plain, 8, two(3)),
        (&packing, 8, two(4)),
    ] {
        let before = vec![7.0_f64; len];
        let mut dst = CudaDenseStorage::upload(&ctx, &before).unwrap();
        let launches = cuda_transfer_stats().move_launches;
        let operands = CudaMoveOperands {
            source: &src,
            destination: &mut dst,
            workspace: Some((&mut pack, &scatter)),
            coefficients: None,
            second: None,
            members,
        };
        let error =
            cuda_move_launch::<f64>(&mut ctx, table, 0, operands, 1.0, CudaRegionBeta::Overwrite)
                .unwrap_err();
        assert!(matches!(error, DenseError::OutOfBounds), "{error:?}");
        assert_eq!(cuda_transfer_stats().move_launches, launches);
        assert_eq!(dst.download::<f64>(&ctx).unwrap(), before);
    }
    assert_eq!(pack.download::<f64>(&ctx).unwrap(), vec![5.0; 8]);
}
