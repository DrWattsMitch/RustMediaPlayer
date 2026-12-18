//! Every method of the native backend checked lane-for-lane against the
//! plain-array model in `scalar.rs`, on random and edge-case inputs.

use super::scalar as s;
use super::*;

/// xorshift64*; deterministic so failures reproduce.
struct Rng(u64);

impl Rng {
	fn next(&mut self) -> u64 {
		self.0 ^= self.0 >> 12;
		self.0 ^= self.0 << 25;
		self.0 ^= self.0 >> 27;
		self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
	}

	/// Mostly uniform, with a bias towards the type's extremes and small
	/// values, where SIMD emulations go wrong.
	fn pick<T: Copy>(&mut self, edges: &[T], uniform: impl Fn(u64) -> T) -> T {
		let r = self.next();
		if r.is_multiple_of(4) { edges[(r >> 8) as usize % edges.len()] } else { uniform(r >> 16) }
	}

	fn u8s(&mut self) -> [u8; 16] {
		std::array::from_fn(|_| self.pick(&[0, 1, 127, 128, 254, 255], |r| r as u8))
	}

	fn i16s(&mut self) -> [i16; 8] {
		std::array::from_fn(|_| self.pick(&[0, 1, -1, 255, -256, i16::MIN, i16::MAX], |r| r as i16))
	}

	fn i32s(&mut self) -> [i32; 4] {
		std::array::from_fn(|_| self.pick(&[0, 1, -1, 65535, i32::MIN, i32::MAX], |r| r as i32))
	}

	fn f32s(&mut self) -> [f32; 4] {
		std::array::from_fn(|_| {
			self.pick(&[0.0, -0.0, 1.0, -1.5, f32::MAX, f32::MIN_POSITIVE, 1e-40], |r| {
				(r as i32 as f32) / 65536.0
			})
		})
	}
}

const ROUNDS: usize = 2000;

fn bits(a: [f32; 4]) -> [u32; 4] {
	a.map(f32::to_bits)
}

#[test]
fn u8x16_matches_model() {
	let mut rng = Rng(0x1234_5678);
	for _ in 0..ROUNDS {
		let (a, b) = (rng.u8s(), rng.u8s());
		let (na, nb) = (U8x16::load(&a), U8x16::load(&b));
		let (sa, sb) = (s::U8x16(a), s::U8x16(b));
		macro_rules! same {
			($($m:ident),*) => {$(
				assert_eq!(na.$m(nb).to_array(), sa.$m(sb).to_array(), "{} {a:?} {b:?}", stringify!($m));
			)*};
		}
		same!(avg, min, max, abs_diff, saturating_add, saturating_sub);
		assert_eq!(na.widen_lo().to_array(), sa.widen_lo().to_array());
		assert_eq!(na.widen_hi().to_array(), sa.widen_hi().to_array());
		assert_eq!(U8x16::load8(&a).to_array(), s::U8x16::load8(&a).to_array());
		assert_eq!(U8x16::load4(&a).to_array(), s::U8x16::load4(&a).to_array());
		let mut d = b;
		na.store8(&mut d);
		let mut e = b;
		sa.store8(&mut e);
		assert_eq!(d, e);
		na.store4(&mut d);
		sa.store4(&mut e);
		assert_eq!(d, e);
		assert_eq!(U8x16::splat(a[3]).to_array(), [a[3]; 16]);
	}
}

#[test]
fn i16x8_matches_model() {
	let mut rng = Rng(0x9E37_79B9);
	for _ in 0..ROUNDS {
		let (a, b, m) = (rng.i16s(), rng.i16s(), rng.i16s());
		let (na, nb) = (I16x8::load(&a), I16x8::load(&b));
		let (sa, sb) = (s::I16x8(a), s::I16x8(b));
		macro_rules! same {
			($($m:ident),*) => {$(
				assert_eq!(na.$m(nb).to_array(), sa.$m(sb).to_array(), "{} {a:?} {b:?}", stringify!($m));
			)*};
		}
		same!(add, sub, saturating_add, saturating_sub, mul, min, max, gt, lt, eq, and, or, xor);
		same!(and_not, zip_lo, zip_hi, zip_lo32, zip_hi32, zip_lo64, zip_hi64);
		assert_eq!(na.madd(nb).to_array(), sa.madd(sb).to_array(), "madd {a:?} {b:?}");
		assert_eq!(na.pack_u8(nb).to_array(), sa.pack_u8(sb).to_array());
		assert_eq!(na.abs().to_array(), sa.abs().to_array());
		assert_eq!(na.not().to_array(), sa.not().to_array());
		assert_eq!(na.widen_lo().to_array(), sa.widen_lo().to_array());
		assert_eq!(na.widen_hi().to_array(), sa.widen_hi().to_array());
		assert_eq!(na.any(), sa.any());
		let (lo, hi) = (na.min(nb), na.max(nb));
		let (slo, shi) = (sa.min(sb), sa.max(sb));
		let nm = I16x8::load(&m);
		assert_eq!(nm.clamp(lo, hi).to_array(), s::I16x8(m).clamp(slo, shi).to_array());
		let mask = nm.gt(na);
		let smask = s::I16x8(m).gt(sa);
		assert_eq!(mask.select(na, nb).to_array(), smask.select(sa, sb).to_array());
		for n in [0, 1, 2, 3, 5, 7, 10, 15] {
			assert_eq!(na.shr(n).to_array(), sa.shr(n).to_array(), "shr {n}");
			assert_eq!(na.shl(n).to_array(), sa.shl(n).to_array(), "shl {n}");
			assert_eq!(na.shr_logical(n).to_array(), sa.shr_logical(n).to_array(), "shrl {n}");
		}
		let bytes: [u8; 8] = std::array::from_fn(|i| a[i] as u8);
		assert_eq!(I16x8::load_u8(&bytes).to_array(), s::I16x8::load_u8(&bytes).to_array());
		let words: [u16; 8] = std::array::from_fn(|i| a[i] as u16);
		assert_eq!(I16x8::load_u16(&words).to_array(), s::I16x8::load_u16(&words).to_array());
		let (mut w1, mut w2) = ([0u16; 8], [0u16; 8]);
		na.store_u16(&mut w1);
		sa.store_u16(&mut w2);
		assert_eq!(w1, w2);
	}
	assert!(!I16x8::splat(0).any());
	let mut one = [0i16; 8];
	one[7] = 1;
	assert!(I16x8::load(&one).any());
}

#[test]
fn i32x4_matches_model() {
	let mut rng = Rng(0xDEAD_BEEF);
	for _ in 0..ROUNDS {
		let (a, b, m) = (rng.i32s(), rng.i32s(), rng.i32s());
		let (na, nb) = (I32x4::load(&a), I32x4::load(&b));
		let (sa, sb) = (s::I32x4(a), s::I32x4(b));
		macro_rules! same {
			($($m:ident),*) => {$(
				assert_eq!(na.$m(nb).to_array(), sa.$m(sb).to_array(), "{} {a:?} {b:?}", stringify!($m));
			)*};
		}
		same!(add, sub, mul, gt, lt, eq, and, or, min, max, zip_lo, zip_hi, zip_lo64, zip_hi64);
		assert_eq!(na.pack_i16(nb).to_array(), sa.pack_i16(sb).to_array());
		assert_eq!(na.any(), sa.any());
		let nm = I32x4::load(&m);
		let sm = s::I32x4(m);
		assert_eq!(
			nm.clamp(na.min(nb), na.max(nb)).to_array(),
			sm.clamp(sa.min(sb), sa.max(sb)).to_array()
		);
		assert_eq!(nm.lt(na).select(na, nb).to_array(), sm.lt(sa).select(sa, sb).to_array());
		for n in [0, 1, 6, 13, 14, 31] {
			assert_eq!(na.shr(n).to_array(), sa.shr(n).to_array(), "shr {n}");
			assert_eq!(na.shl(n).to_array(), sa.shl(n).to_array(), "shl {n}");
		}
	}
}

#[test]
fn f32x4_matches_model_bit_for_bit() {
	let mut rng = Rng(0x0BAD_F00D);
	for _ in 0..ROUNDS {
		let (a, b) = (rng.f32s(), rng.f32s());
		let (na, nb) = (F32x4::load(&a), F32x4::load(&b));
		let (sa, sb) = (s::F32x4(a), s::F32x4(b));
		macro_rules! same {
			($($m:ident),*) => {$(
				assert_eq!(bits(na.$m(nb).to_array()), bits(sa.$m(sb).to_array()), "{}", stringify!($m));
			)*};
		}
		same!(add, sub, mul, zip_lo, zip_hi);
		assert_eq!(bits(na.neg().to_array()), bits(sa.neg().to_array()));
		assert_eq!(bits(na.reverse().to_array()), bits(sa.reverse().to_array()));
		let (e, o) = na.unzip(nb);
		let (se, so) = sa.unzip(sb);
		assert_eq!(bits(e.to_array()), bits(se.to_array()));
		assert_eq!(bits(o.to_array()), bits(so.to_array()));
	}
}

#[test]
fn transpose_is_a_transpose() {
	let rows: [I16x8; 8] =
		std::array::from_fn(|i| I16x8::from_array(std::array::from_fn(|j| (i * 8 + j) as i16)));
	let t = transpose8x8(rows);
	for (j, row) in t.iter().enumerate() {
		assert_eq!(row.to_array(), std::array::from_fn(|i| (i * 8 + j) as i16));
	}
}

#[test]
fn transpose4x4_is_a_transpose() {
	let rows: [I32x4; 4] =
		std::array::from_fn(|i| I32x4::from_array(std::array::from_fn(|j| (i * 4 + j) as i32)));
	let t = transpose4x4(rows);
	for (j, row) in t.iter().enumerate() {
		assert_eq!(row.to_array(), std::array::from_fn(|i| (i * 4 + j) as i32));
	}
}

#[test]
fn level_never_exceeds_hardware() {
	let hw = detected();
	assert_eq!(set_level(Level::Avx2), hw);
	assert_eq!(set_level(Level::Scalar), Level::Scalar);
	assert!(!enabled());
	assert_eq!(set_level(hw), hw);
	assert_eq!(Level::parse("NEON"), Some(Level::Simd128));
	assert_eq!(Level::parse("scalar"), Some(Level::Scalar));
	assert_eq!(Level::parse("bogus"), None);
}

#[test]
// Needs unwinding (wasm builds abort on panic).
#[cfg_attr(panic = "abort", ignore)]
fn short_slices_panic_instead_of_reading_out_of_bounds() {
	assert!(std::panic::catch_unwind(|| U8x16::load(&[0u8; 15])).is_err());
	assert!(std::panic::catch_unwind(|| U8x16::load8(&[0u8; 7])).is_err());
	assert!(std::panic::catch_unwind(|| I16x8::load(&[0i16; 7])).is_err());
	assert!(std::panic::catch_unwind(|| F32x4::load(&[0f32; 3])).is_err());
	assert!(
		std::panic::catch_unwind(|| {
			let mut d = [0u8; 7];
			U8x16::splat(1).store8(&mut d);
		})
		.is_err()
	);
}

/// The 256-bit types against the 128-bit backend, which the tests above
/// check against the model: a lane-wise or per-half method must equal the
/// 128-bit method on each half; the cross-half ones (widening loads,
/// `pack_u8`, halves) are checked against plain arrays.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[test]
fn avx2_types_match_128_bit_halves() {
	use super::avx2::{I16x16, I32x8, U8x32, transpose8x8x2};

	#[target_feature(enable = "avx2")]
	fn run(rng: &mut Rng) {
		for _ in 0..ROUNDS {
			let (a0, a1, b0, b1) = (rng.i16s(), rng.i16s(), rng.i16s(), rng.i16s());
			let (al, ah, bl, bh) =
				(I16x8::load(&a0), I16x8::load(&a1), I16x8::load(&b0), I16x8::load(&b1));
			let (a, b) = (I16x16::from_halves(al, ah), I16x16::from_halves(bl, bh));
			let n = (rng.next() % 18) as u32;
			macro_rules! halves {
				($v:expr, $l:expr, $h:expr, $what:expr) => {{
					let v = $v;
					assert_eq!(v.lo().to_array(), $l.to_array(), "{} (low half)", $what);
					assert_eq!(v.hi().to_array(), $h.to_array(), "{} (high half)", $what);
				}};
			}
			macro_rules! same2 {
				($($m:ident),*) => {$(
					halves!(a.$m(b), al.$m(bl), ah.$m(bh), stringify!($m));
				)*};
			}
			same2!(
				add,
				sub,
				saturating_add,
				mul,
				min,
				max,
				gt,
				lt,
				and,
				or,
				zip_lo,
				zip_hi,
				zip_lo32,
				zip_hi32,
				zip_lo64,
				zip_hi64
			);
			halves!(a.abs(), al.abs(), ah.abs(), "abs");
			halves!(a.not(), al.not(), ah.not(), "not");
			halves!(a.shr(n), al.shr(n), ah.shr(n), "shr");
			halves!(a.shl(n), al.shl(n), ah.shl(n), "shl");
			halves!(a.clamp(b, a.max(b)), al.clamp(bl, al.max(bl)), ah.clamp(bh, ah.max(bh)), "clamp");
			let m = a.gt(b);
			halves!(m.select(a, b), al.gt(bl).select(al, bl), ah.gt(bh).select(ah, bh), "select");
			assert_eq!(m.any(), al.gt(bl).any() || ah.gt(bh).any());
			let (ml, mh) = (a.madd(b), (al.madd(bl), ah.madd(bh)));
			halves!(ml, mh.0, mh.1, "madd");
			let (c, d) = (a.madd(a), b.madd(a));
			halves!(
				c.pack_i16(d),
				al.madd(al).pack_i16(bl.madd(al)),
				ah.madd(ah).pack_i16(bh.madd(ah)),
				"pack_i16"
			);
			halves!(c.shr(n), al.madd(al).shr(n), ah.madd(ah).shr(n), "i32 shr");
			halves!(c.shl(n), al.madd(al).shl(n), ah.madd(ah).shl(n), "i32 shl");
			halves!(c.add(d), al.madd(al).add(bl.madd(al)), ah.madd(ah).add(bh.madd(ah)), "i32 add");
			// Cross-half operations.
			assert_eq!(a.pack_u8(b).lo().to_array(), al.pack_u8(ah).to_array(), "pack_u8");
			assert_eq!(a.pack_u8(b).hi().to_array(), bl.pack_u8(bh).to_array(), "pack_u8");
			assert_eq!(a.pack_u8_16().to_array(), al.pack_u8(ah).to_array(), "pack_u8_16");
			let mut arr = [0i16; 16];
			a.store(&mut arr);
			assert_eq!(I16x16::from_array(arr).to_array(), arr);
			assert_eq!(I16x16::load(&arr).to_array(), arr);
			let bytes: [u8; 32] =
				std::array::from_fn(|i| if i < 16 { rng.u8s()[i] } else { (rng.next() >> 8) as u8 });
			let wide = I16x16::load_u8(&bytes);
			assert_eq!(wide.to_array(), std::array::from_fn(|i| i16::from(bytes[i])), "load_u8");
			let u = U8x32::load(&bytes);
			assert_eq!(u.lo().to_array()[..], bytes[..16]);
			assert_eq!(u.hi().to_array()[..], bytes[16..]);
			let v = U8x32::from_halves(u.hi(), u.lo());
			let avg = u.avg(v);
			let mut out = [0u8; 32];
			avg.store(&mut out);
			for i in 0..32 {
				let other = bytes[(i + 16) % 32];
				assert_eq!(out[i], ((u16::from(bytes[i]) + u16::from(other) + 1) >> 1) as u8, "avg");
			}
			let u16s: [u16; 16] = std::array::from_fn(|i| arr[i] as u16);
			let mut back = [0u16; 16];
			I16x16::load_u16(&u16s).store_u16(&mut back);
			assert_eq!(back, u16s);
			let _ = I32x8::from_halves(al.madd(bl), ah.madd(bh)).lo();
		}
		// The paired transpose is two 8x8 transposes.
		let rows: [[i16; 16]; 8] = std::array::from_fn(|_| {
			let (l, h) = (rng.i16s(), rng.i16s());
			std::array::from_fn(|i| if i < 8 { l[i] } else { h[i - 8] })
		});
		let t = transpose8x8x2(rows.map(|r| I16x16::from_array(r)));
		for (j, row) in t.iter().enumerate() {
			let a = row.to_array();
			for i in 0..8 {
				assert_eq!(a[i], rows[i][j]);
				assert_eq!(a[8 + i], rows[i][8 + j]);
			}
		}
	}

	if !std::arch::is_x86_feature_detected!("avx2") {
		eprintln!("no AVX2: 256-bit conformance skipped");
		return;
	}
	let mut rng = Rng(0xA5A5_0256);
	// SAFETY: AVX2 was detected just above.
	unsafe { run(&mut rng) }
}
