use crate::{Isa, Simd, private};

/// Always-available scalar reference token (1×`f32`).
#[derive(Clone, Copy, Debug, Default)]
pub struct ScalarToken;

impl private::Sealed for ScalarToken {}

impl Simd for ScalarToken {
    const ISA: Isa = Isa::Scalar;
    const F32_LANES: usize = 1;
    const HAS_FAST_LUT16: bool = false;

    type F32 = f32;
    type Lut16F32 = [f32; 16];

    #[inline(always)]
    fn splat_f32(self, value: f32) -> f32 {
        value
    }
    #[inline(always)]
    fn load_f32(self, slice: &[f32]) -> f32 {
        slice[0]
    }
    #[inline(always)]
    fn store_f32(self, slice: &mut [f32], value: f32) {
        slice[0] = value;
    }
    #[inline(always)]
    fn add_f32(self, a: f32, b: f32) -> f32 {
        a + b
    }
    #[inline(always)]
    fn sub_f32(self, a: f32, b: f32) -> f32 {
        a - b
    }
    #[inline(always)]
    fn mul_f32(self, a: f32, b: f32) -> f32 {
        a * b
    }
    #[inline(always)]
    fn prepare_lut16_f32(self, table: &[f32; 16]) -> [f32; 16] {
        *table
    }
    #[inline(always)]
    fn lookup_lut16_u8(self, lut: &[f32; 16], idx: &[u8]) -> f32 {
        lut[(idx[0] & 15) as usize]
    }
}
