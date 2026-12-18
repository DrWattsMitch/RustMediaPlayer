//! WebAssembly SIMD backend (`simd128`). This file is compiled only when
//! `simd128` is a target feature (`RUSTFLAGS="-C target-feature=+simd128"`),
//! so the value intrinsics are safe functions here. The only `unsafe` is
//! loads and stores, which re-slice to the exact length they access before
//! using the pointer (see the module docs of [`super`]); wasm memory has no
//! alignment faults.

// Methods are named `add`, `mul`, `shr`, ... rather than implementing
// `std::ops`: these wrap (or saturate, where named so), and `a + b` would
// read as Rust's overflow-checked arithmetic.
#![allow(clippy::should_implement_trait)]

use core::arch::wasm32::*;

/// `i8x16_shuffle` taking bytes `n..n + 16` of `a ++ b` (`n` a literal).
macro_rules! bytes_from {
	($a:expr, $b:expr, $n:literal) => {
		i8x16_shuffle::<
			{ $n },
			{ $n + 1 },
			{ $n + 2 },
			{ $n + 3 },
			{ $n + 4 },
			{ $n + 5 },
			{ $n + 6 },
			{ $n + 7 },
			{ $n + 8 },
			{ $n + 9 },
			{ $n + 10 },
			{ $n + 11 },
			{ $n + 12 },
			{ $n + 13 },
			{ $n + 14 },
			{ $n + 15 },
		>($a, $b)
	};
}

// ---------------------------------------------------------------------------

/// 16 lanes of `u8`.
#[derive(Clone, Copy)]
pub struct U8x16(v128);

impl U8x16 {
	#[inline(always)]
	pub fn splat(v: u8) -> Self {
		Self(u8x16_splat(v))
	}

	/// Lane `i` of the result is lane `i + N` of `self`, with zeros shifted
	/// in at the top (`N` in 0..=15): a 16-byte load seen from `N` bytes on.
	#[inline(always)]
	pub fn shift_down<const N: i32>(self) -> Self {
		let (a, z) = (self.0, u8x16_splat(0));
		Self(match N {
			0 => a,
			1 => bytes_from!(a, z, 1),
			2 => bytes_from!(a, z, 2),
			3 => bytes_from!(a, z, 3),
			4 => bytes_from!(a, z, 4),
			5 => bytes_from!(a, z, 5),
			6 => bytes_from!(a, z, 6),
			7 => bytes_from!(a, z, 7),
			8 => bytes_from!(a, z, 8),
			9 => bytes_from!(a, z, 9),
			10 => bytes_from!(a, z, 10),
			11 => bytes_from!(a, z, 11),
			12 => bytes_from!(a, z, 12),
			13 => bytes_from!(a, z, 13),
			14 => bytes_from!(a, z, 14),
			15 => bytes_from!(a, z, 15),
			_ => panic!("shift_down: N must be in 0..=15"),
		})
	}

	/// Loads `s[..16]`.
	#[inline(always)]
	pub fn load(s: &[u8]) -> Self {
		let s = &s[..16];
		// SAFETY: `s` is 16 readable bytes; wasm loads have no alignment need.
		Self(unsafe { v128_load(s.as_ptr().cast()) })
	}

	/// Stores into `d[..16]`.
	#[inline(always)]
	pub fn store(self, d: &mut [u8]) {
		let d = &mut d[..16];
		// SAFETY: `d` is 16 writable bytes; wasm stores have no alignment need.
		unsafe { v128_store(d.as_mut_ptr().cast(), self.0) }
	}

	/// Loads `s[..8]` into the low half; the high half is zero.
	#[inline(always)]
	pub fn load8(s: &[u8]) -> Self {
		let s = &s[..8];
		// SAFETY: `s` is 8 readable bytes, exactly what `v128_load64_zero` reads.
		Self(unsafe { v128_load64_zero(s.as_ptr().cast()) })
	}

	/// Stores the low half into `d[..8]`.
	#[inline(always)]
	pub fn store8(self, d: &mut [u8]) {
		let v = u64x2_extract_lane::<0>(self.0);
		d[..8].copy_from_slice(&v.to_le_bytes());
	}

	/// Loads `s[..4]` into lanes 0..4; the rest are zero.
	#[inline(always)]
	pub fn load4(s: &[u8]) -> Self {
		let b: [u8; 4] = std::array::from_fn(|i| s[i]);
		Self(u32x4(u32::from_le_bytes(b), 0, 0, 0))
	}

	/// Stores lanes 0..4 into `d[..4]`.
	#[inline(always)]
	pub fn store4(self, d: &mut [u8]) {
		let v = u32x4_extract_lane::<0>(self.0);
		d[..4].copy_from_slice(&v.to_le_bytes());
	}

	#[inline(always)]
	pub fn to_array(self) -> [u8; 16] {
		let mut a = [0u8; 16];
		self.store(&mut a);
		a
	}

	/// `(a + b + 1) >> 1`.
	#[inline(always)]
	pub fn avg(self, o: Self) -> Self {
		Self(u8x16_avgr(self.0, o.0))
	}

	#[inline(always)]
	pub fn min(self, o: Self) -> Self {
		Self(u8x16_min(self.0, o.0))
	}

	#[inline(always)]
	pub fn max(self, o: Self) -> Self {
		Self(u8x16_max(self.0, o.0))
	}

	/// `|a - b|`.
	#[inline(always)]
	pub fn abs_diff(self, o: Self) -> Self {
		Self(v128_or(u8x16_sub_sat(self.0, o.0), u8x16_sub_sat(o.0, self.0)))
	}

	#[inline(always)]
	pub fn saturating_add(self, o: Self) -> Self {
		Self(u8x16_add_sat(self.0, o.0))
	}

	#[inline(always)]
	pub fn saturating_sub(self, o: Self) -> Self {
		Self(u8x16_sub_sat(self.0, o.0))
	}

	/// Lanes 0..8 zero-extended.
	#[inline(always)]
	pub fn widen_lo(self) -> I16x8 {
		I16x8(u16x8_extend_low_u8x16(self.0))
	}

	/// Lanes 8..16 zero-extended.
	#[inline(always)]
	pub fn widen_hi(self) -> I16x8 {
		I16x8(u16x8_extend_high_u8x16(self.0))
	}
}

// ---------------------------------------------------------------------------

/// 8 lanes of `i16`.
#[derive(Clone, Copy)]
pub struct I16x8(v128);

impl I16x8 {
	#[inline(always)]
	pub fn splat(v: i16) -> Self {
		Self(i16x8_splat(v))
	}

	#[inline(always)]
	pub fn from_array(a: [i16; 8]) -> Self {
		Self::load(&a)
	}

	/// Loads `s[..8]`.
	#[inline(always)]
	pub fn load(s: &[i16]) -> Self {
		let s = &s[..8];
		// SAFETY: `s` is 16 readable bytes; wasm loads have no alignment need.
		Self(unsafe { v128_load(s.as_ptr().cast()) })
	}

	/// Stores into `d[..8]`.
	#[inline(always)]
	pub fn store(self, d: &mut [i16]) {
		let d = &mut d[..8];
		// SAFETY: `d` is 16 writable bytes; wasm stores have no alignment need.
		unsafe { v128_store(d.as_mut_ptr().cast(), self.0) }
	}

	/// Loads `s[..8]` zero-extended from bytes.
	#[inline(always)]
	pub fn load_u8(s: &[u8]) -> Self {
		let s = &s[..8];
		// SAFETY: `s` is 8 readable bytes, exactly what the extending load reads.
		Self(unsafe { u16x8_load_extend_u8x8(s.as_ptr()) })
	}

	/// Loads `s[..8]`, reinterpreting each `u16` as the `i16` with the same
	/// bits.
	#[inline(always)]
	pub fn load_u16(s: &[u16]) -> Self {
		let s = &s[..8];
		// SAFETY: `s` is 16 readable bytes; wasm loads have no alignment need.
		Self(unsafe { v128_load(s.as_ptr().cast()) })
	}

	/// Stores into `d[..8]`, each lane's bits as a `u16`.
	#[inline(always)]
	pub fn store_u16(self, d: &mut [u16]) {
		let d = &mut d[..8];
		// SAFETY: `d` is 16 writable bytes; wasm stores have no alignment need.
		unsafe { v128_store(d.as_mut_ptr().cast(), self.0) }
	}

	#[inline(always)]
	pub fn to_array(self) -> [i16; 8] {
		let mut a = [0i16; 8];
		self.store(&mut a);
		a
	}

	#[inline(always)]
	pub fn add(self, o: Self) -> Self {
		Self(i16x8_add(self.0, o.0))
	}

	#[inline(always)]
	pub fn sub(self, o: Self) -> Self {
		Self(i16x8_sub(self.0, o.0))
	}

	#[inline(always)]
	pub fn saturating_add(self, o: Self) -> Self {
		Self(i16x8_add_sat(self.0, o.0))
	}

	#[inline(always)]
	pub fn saturating_sub(self, o: Self) -> Self {
		Self(i16x8_sub_sat(self.0, o.0))
	}

	/// Low 16 bits of the product.
	#[inline(always)]
	pub fn mul(self, o: Self) -> Self {
		Self(i16x8_mul(self.0, o.0))
	}

	/// Arithmetic shift right (`n < 16`).
	#[inline(always)]
	pub fn shr(self, n: u32) -> Self {
		Self(i16x8_shr(self.0, n))
	}

	/// Logical shift right (`n < 16`).
	#[inline(always)]
	pub fn shr_logical(self, n: u32) -> Self {
		Self(u16x8_shr(self.0, n))
	}

	/// Shift left (`n < 16`).
	#[inline(always)]
	pub fn shl(self, n: u32) -> Self {
		Self(i16x8_shl(self.0, n))
	}

	#[inline(always)]
	pub fn min(self, o: Self) -> Self {
		Self(i16x8_min(self.0, o.0))
	}

	#[inline(always)]
	pub fn max(self, o: Self) -> Self {
		Self(i16x8_max(self.0, o.0))
	}

	#[inline(always)]
	pub fn clamp(self, lo: Self, hi: Self) -> Self {
		self.max(lo).min(hi)
	}

	/// Wrapping absolute value (`i16::MIN` stays `i16::MIN`).
	#[inline(always)]
	pub fn abs(self) -> Self {
		Self(i16x8_abs(self.0))
	}

	/// All-ones lanes where `self > o`.
	#[inline(always)]
	pub fn gt(self, o: Self) -> Self {
		Self(i16x8_gt(self.0, o.0))
	}

	#[inline(always)]
	pub fn lt(self, o: Self) -> Self {
		Self(i16x8_lt(self.0, o.0))
	}

	#[inline(always)]
	pub fn eq(self, o: Self) -> Self {
		Self(i16x8_eq(self.0, o.0))
	}

	#[inline(always)]
	pub fn and(self, o: Self) -> Self {
		Self(v128_and(self.0, o.0))
	}

	#[inline(always)]
	pub fn or(self, o: Self) -> Self {
		Self(v128_or(self.0, o.0))
	}

	#[inline(always)]
	pub fn xor(self, o: Self) -> Self {
		Self(v128_xor(self.0, o.0))
	}

	/// `self & !o`.
	#[inline(always)]
	pub fn and_not(self, o: Self) -> Self {
		Self(v128_andnot(self.0, o.0))
	}

	#[inline(always)]
	pub fn not(self) -> Self {
		Self(v128_not(self.0))
	}

	/// `a` where the mask lane is set, else `b`.
	#[inline(always)]
	pub fn select(self, a: Self, b: Self) -> Self {
		Self(v128_bitselect(a.0, b.0, self.0))
	}

	/// Whether any bit of any lane is set.
	#[inline(always)]
	pub fn any(self) -> bool {
		v128_any_true(self.0)
	}

	/// Lanes 0..4 sign-extended.
	#[inline(always)]
	pub fn widen_lo(self) -> I32x4 {
		I32x4(i32x4_extend_low_i16x8(self.0))
	}

	/// Lanes 4..8 sign-extended.
	#[inline(always)]
	pub fn widen_hi(self) -> I32x4 {
		I32x4(i32x4_extend_high_i16x8(self.0))
	}

	/// `a[2i] * b[2i] + a[2i+1] * b[2i+1]` in 32 bits (wrapping).
	#[inline(always)]
	pub fn madd(self, o: Self) -> I32x4 {
		I32x4(i32x4_dot_i16x8(self.0, o.0))
	}

	/// Saturates `self` (lanes 0..8) and `hi` (lanes 8..16) to `u8`.
	#[inline(always)]
	pub fn pack_u8(self, hi: Self) -> U8x16 {
		U8x16(u8x16_narrow_i16x8(self.0, hi.0))
	}

	/// `[a0, b0, a1, b1, a2, b2, a3, b3]`.
	#[inline(always)]
	pub fn zip_lo(self, o: Self) -> Self {
		Self(i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(self.0, o.0))
	}

	/// `[a4, b4, ..., a7, b7]`.
	#[inline(always)]
	pub fn zip_hi(self, o: Self) -> Self {
		Self(i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(self.0, o.0))
	}

	/// [`Self::zip_lo`] on 32-bit lane pairs.
	#[inline(always)]
	pub fn zip_lo32(self, o: Self) -> Self {
		Self(i32x4_shuffle::<0, 4, 1, 5>(self.0, o.0))
	}

	#[inline(always)]
	pub fn zip_hi32(self, o: Self) -> Self {
		Self(i32x4_shuffle::<2, 6, 3, 7>(self.0, o.0))
	}

	/// Low 64 bits of `self`, then low 64 bits of `o`.
	#[inline(always)]
	pub fn zip_lo64(self, o: Self) -> Self {
		Self(i64x2_shuffle::<0, 2>(self.0, o.0))
	}

	#[inline(always)]
	pub fn zip_hi64(self, o: Self) -> Self {
		Self(i64x2_shuffle::<1, 3>(self.0, o.0))
	}
}

// ---------------------------------------------------------------------------

/// 4 lanes of `i32`.
#[derive(Clone, Copy)]
pub struct I32x4(v128);

impl I32x4 {
	#[inline(always)]
	pub fn splat(v: i32) -> Self {
		Self(i32x4_splat(v))
	}

	#[inline(always)]
	pub fn from_array(a: [i32; 4]) -> Self {
		Self::load(&a)
	}

	/// Loads `s[..4]`.
	#[inline(always)]
	pub fn load(s: &[i32]) -> Self {
		let s = &s[..4];
		// SAFETY: `s` is 16 readable bytes; wasm loads have no alignment need.
		Self(unsafe { v128_load(s.as_ptr().cast()) })
	}

	/// Stores into `d[..4]`.
	#[inline(always)]
	pub fn store(self, d: &mut [i32]) {
		let d = &mut d[..4];
		// SAFETY: `d` is 16 writable bytes; wasm stores have no alignment need.
		unsafe { v128_store(d.as_mut_ptr().cast(), self.0) }
	}

	#[inline(always)]
	pub fn to_array(self) -> [i32; 4] {
		let mut a = [0i32; 4];
		self.store(&mut a);
		a
	}

	#[inline(always)]
	pub fn add(self, o: Self) -> Self {
		Self(i32x4_add(self.0, o.0))
	}

	#[inline(always)]
	pub fn sub(self, o: Self) -> Self {
		Self(i32x4_sub(self.0, o.0))
	}

	/// Low 32 bits of the product.
	#[inline(always)]
	pub fn mul(self, o: Self) -> Self {
		Self(i32x4_mul(self.0, o.0))
	}

	/// Arithmetic shift right (`n < 32`).
	#[inline(always)]
	pub fn shr(self, n: u32) -> Self {
		Self(i32x4_shr(self.0, n))
	}

	/// Shift left (`n < 32`).
	#[inline(always)]
	pub fn shl(self, n: u32) -> Self {
		Self(i32x4_shl(self.0, n))
	}

	#[inline(always)]
	pub fn gt(self, o: Self) -> Self {
		Self(i32x4_gt(self.0, o.0))
	}

	#[inline(always)]
	pub fn lt(self, o: Self) -> Self {
		Self(i32x4_lt(self.0, o.0))
	}

	#[inline(always)]
	pub fn eq(self, o: Self) -> Self {
		Self(i32x4_eq(self.0, o.0))
	}

	#[inline(always)]
	pub fn and(self, o: Self) -> Self {
		Self(v128_and(self.0, o.0))
	}

	#[inline(always)]
	pub fn or(self, o: Self) -> Self {
		Self(v128_or(self.0, o.0))
	}

	#[inline(always)]
	pub fn select(self, a: Self, b: Self) -> Self {
		Self(v128_bitselect(a.0, b.0, self.0))
	}

	#[inline(always)]
	pub fn min(self, o: Self) -> Self {
		Self(i32x4_min(self.0, o.0))
	}

	#[inline(always)]
	pub fn max(self, o: Self) -> Self {
		Self(i32x4_max(self.0, o.0))
	}

	#[inline(always)]
	pub fn clamp(self, lo: Self, hi: Self) -> Self {
		self.max(lo).min(hi)
	}

	#[inline(always)]
	pub fn any(self) -> bool {
		v128_any_true(self.0)
	}

	/// Saturates `self` (lanes 0..4) and `hi` (lanes 4..8) to `i16`.
	#[inline(always)]
	pub fn pack_i16(self, hi: Self) -> I16x8 {
		I16x8(i16x8_narrow_i32x4(self.0, hi.0))
	}

	/// `[a0, b0, a1, b1]`.
	#[inline(always)]
	pub fn zip_lo(self, o: Self) -> Self {
		Self(i32x4_shuffle::<0, 4, 1, 5>(self.0, o.0))
	}

	/// `[a2, b2, a3, b3]`.
	#[inline(always)]
	pub fn zip_hi(self, o: Self) -> Self {
		Self(i32x4_shuffle::<2, 6, 3, 7>(self.0, o.0))
	}

	/// `[a0, a1, b0, b1]`.
	#[inline(always)]
	pub fn zip_lo64(self, o: Self) -> Self {
		Self(i64x2_shuffle::<0, 2>(self.0, o.0))
	}

	/// `[a2, a3, b2, b3]`.
	#[inline(always)]
	pub fn zip_hi64(self, o: Self) -> Self {
		Self(i64x2_shuffle::<1, 3>(self.0, o.0))
	}
}

// ---------------------------------------------------------------------------

/// 4 lanes of `f32`.
#[derive(Clone, Copy)]
pub struct F32x4(v128);

impl F32x4 {
	#[inline(always)]
	pub fn splat(v: f32) -> Self {
		Self(f32x4_splat(v))
	}

	#[inline(always)]
	pub fn from_array(a: [f32; 4]) -> Self {
		Self::load(&a)
	}

	/// Loads `s[..4]`.
	#[inline(always)]
	pub fn load(s: &[f32]) -> Self {
		let s = &s[..4];
		// SAFETY: `s` is 16 readable bytes; wasm loads have no alignment need.
		Self(unsafe { v128_load(s.as_ptr().cast()) })
	}

	/// Stores into `d[..4]`.
	#[inline(always)]
	pub fn store(self, d: &mut [f32]) {
		let d = &mut d[..4];
		// SAFETY: `d` is 16 writable bytes; wasm stores have no alignment need.
		unsafe { v128_store(d.as_mut_ptr().cast(), self.0) }
	}

	#[inline(always)]
	pub fn to_array(self) -> [f32; 4] {
		let mut a = [0f32; 4];
		self.store(&mut a);
		a
	}

	#[inline(always)]
	pub fn add(self, o: Self) -> Self {
		Self(f32x4_add(self.0, o.0))
	}

	#[inline(always)]
	pub fn sub(self, o: Self) -> Self {
		Self(f32x4_sub(self.0, o.0))
	}

	/// Plain multiply (never fused with a following add).
	#[inline(always)]
	pub fn mul(self, o: Self) -> Self {
		Self(f32x4_mul(self.0, o.0))
	}

	/// Flips the sign bit (exactly `-x`, including zeros and NaNs).
	#[inline(always)]
	pub fn neg(self) -> Self {
		Self(f32x4_neg(self.0))
	}

	/// `[a3, a2, a1, a0]`.
	#[inline(always)]
	pub fn reverse(self) -> Self {
		Self(i32x4_shuffle::<3, 2, 1, 0>(self.0, self.0))
	}

	/// `[a0, b0, a1, b1]`.
	#[inline(always)]
	pub fn zip_lo(self, o: Self) -> Self {
		Self(i32x4_shuffle::<0, 4, 1, 5>(self.0, o.0))
	}

	/// `[a2, b2, a3, b3]`.
	#[inline(always)]
	pub fn zip_hi(self, o: Self) -> Self {
		Self(i32x4_shuffle::<2, 6, 3, 7>(self.0, o.0))
	}

	/// `([a0, a2, b0, b2], [a1, a3, b1, b3])`.
	#[inline(always)]
	pub fn unzip(self, o: Self) -> (Self, Self) {
		(Self(i32x4_shuffle::<0, 2, 4, 6>(self.0, o.0)), Self(i32x4_shuffle::<1, 3, 5, 7>(self.0, o.0)))
	}
}

macro_rules! debug_via_array {
	($($t:ty),*) => {$(
		impl std::fmt::Debug for $t {
			fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
				self.to_array().fmt(f)
			}
		}
	)*};
}
debug_via_array!(U8x16, I16x8, I32x4, F32x4);
