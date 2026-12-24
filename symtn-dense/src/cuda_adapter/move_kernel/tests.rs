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
    let wave1 = vec![scatter, item(Scatter, &[7], (&[1], 9900), (&[3], 1400))];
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
                };
                let one = (1, [[0; 2]; 2]);
                cuda_move_launch::<D>(ctx, &table, wave, operands, one, mode.alpha, mode.beta)
                    .unwrap();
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
    // What: the wave-0 items that touch no workspace, over three members apart
    // by more than their bounds. Each member is the Host walk of its own
    // operands, and the elements between members are untouched.
    fn run_members<D: Lane>(ctx: &mut CudaDenseContext) {
        const MEMBERS: usize = 3;
        let (src_stride, dst_stride) = (SRC_LEN + 5, DST_LEN + 7);
        let mut items = waves::<D>(false);
        items[0].retain(|entry| entry.kind != CudaMoveKind::Pack);
        items[1].clear();
        let lists = sources();
        let host_table = CudaMoveTableHost::build([&items[0], &[]], &lists).unwrap();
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
        let operands = CudaMoveOperands {
            source: &src,
            destination: &mut dst,
            workspace: None,
            coefficients: Some(&coef),
            second: None,
        };
        let members = (MEMBERS, [[src_stride, dst_stride], [0; 2]]);
        cuda_move_launch::<D>(ctx, &table, 0, operands, members, mode.alpha, mode.beta).unwrap();
        for member in 0..MEMBERS {
            host(
                &items,
                &lists,
                &src_h[member * src_stride..],
                &coef_h,
                &[],
                &mut want[member * dst_stride..],
                &mut [],
                mode,
            );
        }
        let fold = |v: &[D]| v.iter().map(|x| x.folded()).collect::<Vec<_>>();
        assert_eq!(
            fold(&dst.download::<D>(ctx).unwrap()),
            fold(&want),
            "{:?}",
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
fn a_short_operand_is_refused_before_the_launch() {
    // What: the launch checks every operand against the table's bounds, so a
    // too-short destination is an error and nothing is written.
    let mut engine =
        tenferro_gpu::cuda::CudaEngine::open(tenferro_gpu::cuda::CudaDeviceId::from_ordinal(0))
            .unwrap();
    let mut ctx = CudaDenseContext::new(&mut engine).unwrap();
    let entry = item(CudaMoveKind::Move, &[4], (&[1], 0), (&[1], 0));
    let host = CudaMoveTableHost::build([&[entry], &[]], &[]).unwrap();
    let table = CudaMoveTable::upload(&ctx, &host).unwrap().unwrap();
    let src = CudaDenseStorage::upload(&ctx, &[1.0_f64; 4]).unwrap();
    let mut dst = CudaDenseStorage::upload(&ctx, &[7.0_f64; 3]).unwrap();
    let before = cuda_transfer_stats().move_launches;
    let operands = CudaMoveOperands {
        source: &src,
        destination: &mut dst,
        workspace: None,
        coefficients: None,
        second: None,
    };
    assert!(matches!(
        cuda_move_launch::<f64>(
            &mut ctx,
            &table,
            0,
            operands,
            (1, [[0; 2]; 2]),
            1.0,
            CudaRegionBeta::Overwrite
        ),
        Err(DenseError::OutOfBounds)
    ));
    assert_eq!(cuda_transfer_stats().move_launches, before);
    assert_eq!(dst.download::<f64>(&ctx).unwrap(), vec![7.0; 3]);
}
