use super::*;
use crate::{DenseView, DenseViewMut};

/// `d = a · b` for column-major `a` (2 x 3) and `b` (3 x 2), by hand:
/// `a = [[1, 3, 5], [2, 4, 6]]`, `b = [[1, -1], [0, 2], [1, 0]]`.
const A: [f64; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
const B: [f64; 6] = [1.0, 0.0, 1.0, -1.0, 2.0, 0.0];
const D: [f64; 4] = [6.0, 8.0, 5.0, 6.0];

/// The views of one product dtype.
trait Views: Copy + Sized {
    const DTYPE: DenseDType;
    fn read(view: DenseView<'_, Self>) -> DenseRead<'_>;
    fn write(view: DenseViewMut<'_, Self>) -> DenseWrite<'_>;
}

macro_rules! views {
    ($($ty:ty => $variant:ident),*) => {$(
        impl Views for $ty {
            const DTYPE: DenseDType = DenseDType::$variant;
            fn read(view: DenseView<'_, Self>) -> DenseRead<'_> {
                DenseRead::$variant(view)
            }
            fn write(view: DenseViewMut<'_, Self>) -> DenseWrite<'_> {
                DenseWrite::$variant(view)
            }
        }
    )*};
}

views!(f32 => F32, f64 => F64, Complex32 => C32, Complex64 => C64);

fn product<T: Views>(cast: impl Fn(f64) -> T) -> Vec<T> {
    let dtype = T::DTYPE;
    let (read, write) = (T::read, T::write);
    let gemm = LaneGemm::prepare(dtype, 2, 3, 2).unwrap();
    let (a, b) = (A.map(&cast), B.map(&cast));
    let mut d = vec![cast(f64::NAN); 4];
    gemm.run(
        &mut Exec::serial(),
        write(DenseViewMut::new_trusted(&mut d, &[4], &[1], 0)),
        read(DenseView::new_trusted(&a, &[6], &[1], 0)),
        read(DenseView::new_trusted(&b, &[6], &[1], 0)),
    )
    .unwrap();
    d
}

/// What: a prepared product on a serial token writes the hand product
/// at each of the four product dtypes, over a destination of NaNs.
#[test]
fn lane_gemm_writes_the_product() {
    let want = D.to_vec();
    assert_eq!(product(|v: f64| v), want);
    assert_eq!(product(|v| v as f32), D.map(|v| v as f32).to_vec());
    assert_eq!(
        product(|v| Complex64::new(v, 0.0)),
        D.map(|v| Complex64::new(v, 0.0)).to_vec()
    );
    assert_eq!(
        product(|v| Complex32::new(v as f32, 0.0)),
        D.map(|v| Complex32::new(v as f32, 0.0)).to_vec()
    );
}

/// What: a view of the wrong length or dtype is refused before any write.
#[test]
fn lane_gemm_refuses_mismatched_views() {
    let gemm = LaneGemm::prepare(DenseDType::F64, 2, 3, 2).unwrap();
    let (a, b) = (A, B);
    let mut d = [f64::NAN; 3];
    let refused = gemm.run(
        &mut Exec::serial(),
        DenseWrite::F64(DenseViewMut::new_trusted(&mut d, &[3], &[1], 0)),
        DenseRead::F64(DenseView::new_trusted(&a, &[6], &[1], 0)),
        DenseRead::F64(DenseView::new_trusted(&b, &[6], &[1], 0)),
    );
    assert!(matches!(refused, Err(DenseError::Unsupported { .. })));
    assert!(d.iter().all(|v| v.is_nan()));
    assert!(matches!(
        LaneGemm::prepare(DenseDType::I32, 2, 3, 2),
        Err(DenseError::Unsupported { .. })
    ));
}
