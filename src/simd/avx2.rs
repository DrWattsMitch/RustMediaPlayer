//! 256-bit AVX2 vectors (x86_64), for kernels that process 16- and
//! 32-sample rows at once.
//!
//! # Why these are safe functions
//!
//! Every method is a *safe* `#[target_feature(enable = "avx2")]` function
//! (Rust's `target_feature_11`). The compiler lets safe code call such a
//! function only from another function that also enables AVX2, so a 256-bit
//! method can never be reached from baseline code by accident: it does not
//! compile. The one way into an AVX2 context is [`crate::avx2_kernel!`],
//! whose entry point takes an [`super::Avx2`] token. A token is handed out
//! only by [`super::avx2`], after `is_x86_feature_detected!("avx2")` (via
//! [`super::level`]), so the CPU is known to have AVX2 whenever one of
//! these methods runs.
//!
//! Value intrinsics touch no memory and are safe in an AVX2 context. The
//! only `unsafe` blocks left are the unaligned loads and stores, which, as
//! in the 128-bit backends, first re-slice their argument to exactly the
//! bytes they access, so the bounds check runs in safe code.
//!
//! # Lane order
//!
//! Most operations are lane-wise and need no comment. AVX2's unpack and
//! pack instructions, though, work inside each 128-bit half. The `zip_*`
//! methods and [`I32x8::pack_i16`] keep that per-half behaviour (each half
//! does exactly what the 128-bit method of the same name does), because the
//! natural pairing `zip_lo` / `zip_hi` → [`I16x16::madd`] →
//! [`I32x8::pack_i16`] then returns to natural order: it is what the
//! filters use. [`I16x16::pack_u8`] and the widening loads cross halves and
//! give natural order. The tests in `tests.rs` check each method half by
//! half against the 128-bit backend (itself checked against `scalar.rs`).

// Wrapping/saturating methods named like the 128-bit types (see `x86.rs`).
#![allow(clippy::should_implement_trait)]
// Clippy counts safe `#[target_feature]` functions as `unsafe fn`s; they
// are not (see "Why these are safe functions" above).
#![allow(clippy::missing_safety_doc)]

use core::arch::x86_64::*;

use super::x86::{I16x8, I32x4, U8x16};

/// 32 lanes of `u8`.
#[derive(Clone, Copy)]
pub struct U8x32(__m256i);

/// 16 lanes of `i16`.
#[derive(Clone, Copy)]
pub struct I16x16(__m256i);

/// 8 lanes of `i32`.
#[derive(Clone, Copy)]
pub struct I32x8(__m256i);

#[target_feature(enable = "avx2")]
#[inline]
fn blend(m: __m256i, a: __m256i, b: __m256i) -> __m256i {
	// Masks are whole-lane all-ones/all-zeros, so a byte blend is exact.
	_mm256_blendv_epi8(b, a, m)
}

#[target_feature(enable = "avx2")]
#[inline]
fn count(n: u32) -> __m128i {
	_mm_cvtsi32_si128(n as i32)
}

impl U8x32 {
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn splat(v: u8) -> Self {
		Self(_mm256_set1_epi8(v as i8))
	}

	/// Loads `s[..32]`.
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn load(s: &[u8]) -> Self {
		let s = &s[..32];
		// SAFETY: `s` is 32 readable bytes; `loadu` has no alignment need.
		Self(unsafe { _mm256_loadu_si256(s.as_ptr().cast()) })
	}

	/// Stores into `d[..32]`.
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn store(self, d: &mut [u8]) {
		let d = &mut d[..32];
		// SAFETY: `d` is 32 writable bytes; `storeu` has no alignment need.
		unsafe { _mm256_storeu_si256(d.as_mut_ptr().cast(), self.0) }
	}

	/// `lo` in lanes 0..16, `hi` in lanes 16..32.
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn from_halves(lo: U8x16, hi: U8x16) -> Self {
		Self(_mm256_set_m128i(hi.0, lo.0))
	}

	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn lo(self) -> U8x16 {
		U8x16(_mm256_castsi256_si128(self.0))
	}

	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn hi(self) -> U8x16 {
		U8x16(_mm256_extracti128_si256::<1>(self.0))
	}

	/// `(a + b + 1) >> 1`.
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn avg(self, o: Self) -> Self {
		Self(_mm256_avg_epu8(self.0, o.0))
	}
}

impl I16x16 {
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn splat(v: i16) -> Self {
		Self(_mm256_set1_epi16(v))
	}

	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn from_array(a: [i16; 16]) -> Self {
		Self(_mm256_setr_epi16(
			a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13],
			a[14], a[15],
		))
	}

	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn to_array(self) -> [i16; 16] {
		let mut a = [0i16; 16];
		self.store(&mut a);
		a
	}

	/// `lo` in lanes 0..8, `hi` in lanes 8..16.
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn from_halves(lo: I16x8, hi: I16x8) -> Self {
		Self(_mm256_set_m128i(hi.0, lo.0))
	}

	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn lo(self) -> I16x8 {
		I16x8(_mm256_castsi256_si128(self.0))
	}

	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn hi(self) -> I16x8 {
		I16x8(_mm256_extracti128_si256::<1>(self.0))
	}

	/// Loads `s[..16]`.
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn load(s: &[i16]) -> Self {
		let s = &s[..16];
		// SAFETY: `s` is 32 readable bytes; `loadu` has no alignment need.
		Self(unsafe { _mm256_loadu_si256(s.as_ptr().cast()) })
	}

	/// Stores into `d[..16]`.
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn store(self, d: &mut [i16]) {
		let d = &mut d[..16];
		// SAFETY: `d` is 32 writable bytes; `storeu` has no alignment need.
		unsafe { _mm256_storeu_si256(d.as_mut_ptr().cast(), self.0) }
	}

	/// Loads `s[..16]` reinterpreted as `i16` (samples up to 15 bits are
	/// unchanged).
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn load_u16(s: &[u16]) -> Self {
		let s = &s[..16];
		// SAFETY: `s` is 32 readable bytes; `loadu` has no alignment need.
		Self(unsafe { _mm256_loadu_si256(s.as_ptr().cast()) })
	}

	/// Stores the lanes as `u16` bit patterns into `d[..16]`.
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn store_u16(self, d: &mut [u16]) {
		let d = &mut d[..16];
		// SAFETY: `d` is 32 writable bytes; `storeu` has no alignment need.
		unsafe { _mm256_storeu_si256(d.as_mut_ptr().cast(), self.0) }
	}

	/// Loads `s[..16]`, zero-extended (`vpmovzxbw`).
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn load_u8(s: &[u8]) -> Self {
		Self(_mm256_cvtepu8_epi16(U8x16::load(s).0))
	}

	/// Lanes of `v` zero-extended.
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn widen(v: U8x16) -> Self {
		Self(_mm256_cvtepu8_epi16(v.0))
	}

	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn add(self, o: Self) -> Self {
		Self(_mm256_add_epi16(self.0, o.0))
	}

	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn sub(self, o: Self) -> Self {
		Self(_mm256_sub_epi16(self.0, o.0))
	}

	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn saturating_add(self, o: Self) -> Self {
		Self(_mm256_adds_epi16(self.0, o.0))
	}

	/// Low 16 bits of the product.
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn mul(self, o: Self) -> Self {
		Self(_mm256_mullo_epi16(self.0, o.0))
	}

	/// Arithmetic shift right (counts of 16 or more give 0 or -1).
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn shr(self, n: u32) -> Self {
		Self(_mm256_sra_epi16(self.0, count(n)))
	}

	/// Shift left (counts of 16 or more give 0).
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn shl(self, n: u32) -> Self {
		Self(_mm256_sll_epi16(self.0, count(n)))
	}

	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn min(self, o: Self) -> Self {
		Self(_mm256_min_epi16(self.0, o.0))
	}

	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn max(self, o: Self) -> Self {
		Self(_mm256_max_epi16(self.0, o.0))
	}

	/// `max(lo, min(self, hi))`, like the 128-bit `clamp` (no panic when
	/// `lo > hi`).
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn clamp(self, lo: Self, hi: Self) -> Self {
		self.min(hi).max(lo)
	}

	/// `|v|`, wrapping (`|i16::MIN|` is `i16::MIN`).
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn abs(self) -> Self {
		Self(_mm256_abs_epi16(self.0))
	}

	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn gt(self, o: Self) -> Self {
		Self(_mm256_cmpgt_epi16(self.0, o.0))
	}

	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn lt(self, o: Self) -> Self {
		Self(_mm256_cmpgt_epi16(o.0, self.0))
	}

	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn eq(self, o: Self) -> Self {
		Self(_mm256_cmpeq_epi16(self.0, o.0))
	}

	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn and(self, o: Self) -> Self {
		Self(_mm256_and_si256(self.0, o.0))
	}

	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn or(self, o: Self) -> Self {
		Self(_mm256_or_si256(self.0, o.0))
	}

	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn not(self) -> Self {
		Self(_mm256_xor_si256(self.0, _mm256_set1_epi8(-1)))
	}

	/// `self` is a mask (lanes all ones or all zeros): `a` where set, else
	/// `b`.
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn select(self, a: Self, b: Self) -> Self {
		Self(blend(self.0, a.0, b.0))
	}

	/// Whether any bit is set.
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn any(self) -> bool {
		_mm256_testz_si256(self.0, self.0) == 0
	}

	/// `a[2i] * b[2i] + a[2i+1] * b[2i+1]` in 32 bits (wrapping).
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn madd(self, o: Self) -> I32x8 {
		I32x8(_mm256_madd_epi16(self.0, o.0))
	}

	/// Saturates `self` (lanes 0..16) and `hi` (lanes 16..32) to `u8`, in
	/// natural order.
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn pack_u8(self, hi: Self) -> U8x32 {
		let p = _mm256_packus_epi16(self.0, hi.0);
		U8x32(_mm256_permute4x64_epi64::<0b11_01_10_00>(p))
	}

	/// Saturates the 16 lanes to `u8`.
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn pack_u8_16(self) -> U8x16 {
		U8x16(_mm_packus_epi16(self.lo().0, self.hi().0))
	}

	/// Per 128-bit half, [`I16x8::zip_lo`].
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn zip_lo(self, o: Self) -> Self {
		Self(_mm256_unpacklo_epi16(self.0, o.0))
	}

	/// Per 128-bit half, [`I16x8::zip_hi`].
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn zip_hi(self, o: Self) -> Self {
		Self(_mm256_unpackhi_epi16(self.0, o.0))
	}

	/// Per 128-bit half, [`I16x8::zip_lo32`].
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn zip_lo32(self, o: Self) -> Self {
		Self(_mm256_unpacklo_epi32(self.0, o.0))
	}

	/// Per 128-bit half, [`I16x8::zip_hi32`].
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn zip_hi32(self, o: Self) -> Self {
		Self(_mm256_unpackhi_epi32(self.0, o.0))
	}

	/// Per 128-bit half, [`I16x8::zip_lo64`].
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn zip_lo64(self, o: Self) -> Self {
		Self(_mm256_unpacklo_epi64(self.0, o.0))
	}

	/// Per 128-bit half, [`I16x8::zip_hi64`].
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn zip_hi64(self, o: Self) -> Self {
		Self(_mm256_unpackhi_epi64(self.0, o.0))
	}
}

impl I32x8 {
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn splat(v: i32) -> Self {
		Self(_mm256_set1_epi32(v))
	}

	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn from_halves(lo: I32x4, hi: I32x4) -> Self {
		Self(_mm256_set_m128i(hi.0, lo.0))
	}

	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn lo(self) -> I32x4 {
		I32x4(_mm256_castsi256_si128(self.0))
	}

	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn hi(self) -> I32x4 {
		I32x4(_mm256_extracti128_si256::<1>(self.0))
	}

	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn add(self, o: Self) -> Self {
		Self(_mm256_add_epi32(self.0, o.0))
	}

	/// Arithmetic shift right.
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn shr(self, n: u32) -> Self {
		Self(_mm256_sra_epi32(self.0, count(n)))
	}

	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn shl(self, n: u32) -> Self {
		Self(_mm256_sll_epi32(self.0, count(n)))
	}

	/// Per 128-bit half, [`I32x4::pack_i16`]: half `h` of the result is
	/// `[self.h[0..4], hi.h[0..4]]`, saturated. After `zip_lo` / `zip_hi`
	/// and `madd` this is natural order.
	#[target_feature(enable = "avx2")]
	#[inline]
	pub fn pack_i16(self, hi: Self) -> I16x16 {
		I16x16(_mm256_packs_epi32(self.0, hi.0))
	}
}

/// [`super::transpose8x8`] on both 128-bit halves at once: half `h` of row
/// `j` of the result is lane `j` of half `h` of every input row.
#[target_feature(enable = "avx2")]
#[inline]
pub fn transpose8x8x2(r: [I16x16; 8]) -> [I16x16; 8] {
	let a0 = r[0].zip_lo(r[1]);
	let a1 = r[0].zip_hi(r[1]);
	let a2 = r[2].zip_lo(r[3]);
	let a3 = r[2].zip_hi(r[3]);
	let a4 = r[4].zip_lo(r[5]);
	let a5 = r[4].zip_hi(r[5]);
	let a6 = r[6].zip_lo(r[7]);
	let a7 = r[6].zip_hi(r[7]);
	let b0 = a0.zip_lo32(a2);
	let b1 = a0.zip_hi32(a2);
	let b2 = a1.zip_lo32(a3);
	let b3 = a1.zip_hi32(a3);
	let b4 = a4.zip_lo32(a6);
	let b5 = a4.zip_hi32(a6);
	let b6 = a5.zip_lo32(a7);
	let b7 = a5.zip_hi32(a7);
	[
		b0.zip_lo64(b4),
		b0.zip_hi64(b4),
		b1.zip_lo64(b5),
		b1.zip_hi64(b5),
		b2.zip_lo64(b6),
		b2.zip_hi64(b6),
		b3.zip_lo64(b7),
		b3.zip_hi64(b7),
	]
}
