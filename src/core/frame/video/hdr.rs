//! HDR static metadata: the mastering display colour volume (SMPTE ST 2086)
//! and the content light level (CTA-861.3 MaxCLL / MaxFALL).
//!
//! These are FFmpeg's `AV_FRAME_DATA_MASTERING_DISPLAY_METADATA`
//! (`AVMasteringDisplayMetadata`) and `AV_FRAME_DATA_CONTENT_LIGHT_LEVEL`
//! (`AVContentLightMetadata`). They describe the whole stream rather than
//! one picture, but, as in FFmpeg, every decoded [`super::VideoFrame`]
//! carries a copy so a renderer can tone-map any frame it is handed
//! without looking back at the stream.
//!
//! Where they come from:
//!
//! | Source | Mastering display | Content light level |
//! | --- | --- | --- |
//! | H.264, HEVC | SEI payload 137 | SEI payload 144 |
//! | AV1 | metadata OBU `METADATA_TYPE_HDR_MDCV` | `METADATA_TYPE_HDR_CLL` |
//! | Matroska / WebM | `Colour` → `MasteringMetadata` | `Colour` → `MaxCLL`, `MaxFALL` |
//! | MP4 / MOV | `mdcv` box | `clli` box |
//!
//! Containers fill [`crate::core::Parameters::hdr`]; decoders copy it to
//! each frame and let the bitstream override it field by field (FFmpeg's
//! default, where in-band side data wins over the container's).
//!
//! Values keep the exact fractions the source coded (H.26x and MP4:
//! chromaticity in 1/50000, luminance in 1/10000 cd/m²; AV1: 0.16 and
//! 24.8 / 18.14 fixed point), so they can be written back unchanged.

/// An exact non-negative fraction (FFmpeg's `AVRational`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Ratio {
	pub num: u32,
	pub den: u32,
}

impl Ratio {
	pub const fn new(num: u32, den: u32) -> Self {
		Self { num, den }
	}

	/// The value, or 0 for a zero denominator.
	pub fn to_f64(self) -> f64 {
		if self.den == 0 { 0.0 } else { f64::from(self.num) / f64::from(self.den) }
	}

	/// `value` to the nearest multiple of `1 / den` (0 for a non-finite or
	/// negative value; saturates at `u32::MAX / den`).
	pub fn from_f64(value: f64, den: u32) -> Self {
		let scaled = value * f64::from(den);
		let num = if scaled.is_finite() && scaled > 0.0 {
			scaled.round().min(f64::from(u32::MAX)) as u32
		} else {
			0
		};
		Self { num, den }
	}

	/// The value in units of `1 / den`, rounded (FFmpeg's `av_rescale_q`
	/// as `ff_isom_put_mdcv` and the SEI writers use it).
	pub fn rescale(self, den: u32) -> u64 {
		if self.den == 0 {
			return 0;
		}
		let n = u128::from(self.num) * u128::from(den);
		let d = u128::from(self.den);
		((n + d / 2) / d).min(u128::from(u64::MAX)) as u64
	}
}

/// CIE 1931 `(x, y)` chromaticity coordinates.
pub type Chromaticity = [Ratio; 2];

/// Colour primaries and white point of the mastering display.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct DisplayPrimaries {
	/// Red, green, blue, in that order (FFmpeg's `display_primaries`; the
	/// H.26x SEI codes them green, blue, red).
	pub rgb: [Chromaticity; 3],
	pub white_point: Chromaticity,
}

/// Luminance range of the mastering display, in cd/m².
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct LuminanceRange {
	pub min: Ratio,
	pub max: Ratio,
}

/// SMPTE ST 2086 mastering display colour volume. Either half may be
/// missing (Matroska codes them separately; FFmpeg's `has_primaries` and
/// `has_luminance`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct MasteringDisplay {
	pub primaries: Option<DisplayPrimaries>,
	pub luminance: Option<LuminanceRange>,
}

/// Denominator of H.26x / MP4 chromaticity coordinates.
pub const CHROMA_DEN: u32 = 50_000;
/// Denominator of H.26x / MP4 luminance (0.0001 cd/m² units).
pub const LUMA_DEN: u32 = 10_000;

impl MasteringDisplay {
	/// Size of the coded form read by [`Self::from_st2086`].
	pub const ST2086_LEN: usize = 24;

	/// Parses the 24-byte big-endian ST 2086 layout shared by the H.264 /
	/// HEVC `mastering_display_colour_volume` SEI (payload 137) and the
	/// ISO/IEC 23001-8 `mdcv` box: three `(x, y)` primaries in G, B, R
	/// order, the white point, then max and min luminance. Trailing bytes
	/// are ignored.
	pub fn from_st2086(data: &[u8]) -> Option<Self> {
		let b = data.get(..Self::ST2086_LEN)?;
		let u16_at = |i: usize| u32::from(u16::from_be_bytes([b[i], b[i + 1]]));
		let u32_at = |i: usize| u32::from_be_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
		let xy = |i: usize| [Ratio::new(u16_at(i), CHROMA_DEN), Ratio::new(u16_at(i + 2), CHROMA_DEN)];
		// Coded order G, B, R → R, G, B (FFmpeg's `mapping[3] = {2, 0, 1}`).
		let (g, bl, r) = (xy(0), xy(4), xy(8));
		Some(Self {
			primaries: Some(DisplayPrimaries { rgb: [r, g, bl], white_point: xy(12) }),
			luminance: Some(LuminanceRange {
				max: Ratio::new(u32_at(16), LUMA_DEN),
				min: Ratio::new(u32_at(20), LUMA_DEN),
			}),
		})
	}

	/// The 24-byte ST 2086 form (see [`Self::from_st2086`]), rescaled to
	/// 1/50000 and 1/10000 units. Missing halves are written as zeros.
	pub fn to_st2086(&self) -> [u8; Self::ST2086_LEN] {
		let mut out = [0u8; Self::ST2086_LEN];
		let chroma = |r: Ratio| r.rescale(CHROMA_DEN).min(u64::from(u16::MAX)) as u16;
		let luma = |r: Ratio| r.rescale(LUMA_DEN).min(u64::from(u32::MAX)) as u32;
		if let Some(p) = &self.primaries {
			let [r, g, b] = p.rgb;
			for (i, c) in [g, b, r, p.white_point].iter().enumerate() {
				out[i * 4..i * 4 + 2].copy_from_slice(&chroma(c[0]).to_be_bytes());
				out[i * 4 + 2..i * 4 + 4].copy_from_slice(&chroma(c[1]).to_be_bytes());
			}
		}
		if let Some(l) = &self.luminance {
			out[16..20].copy_from_slice(&luma(l.max).to_be_bytes());
			out[20..24].copy_from_slice(&luma(l.min).to_be_bytes());
		}
		out
	}

	/// Builds the metadata from floating-point values (Matroska's
	/// `MasteringMetadata`): chromaticities to 1/50000, luminance to
	/// 1/10000 cd/m². `primaries` is red, green, blue.
	pub fn from_f64(
		primaries: Option<([[f64; 2]; 3], [f64; 2])>,
		luminance: Option<(f64, f64)>,
	) -> Self {
		let xy = |c: [f64; 2]| [Ratio::from_f64(c[0], CHROMA_DEN), Ratio::from_f64(c[1], CHROMA_DEN)];
		Self {
			primaries: primaries
				.map(|(rgb, w)| DisplayPrimaries { rgb: rgb.map(xy), white_point: xy(w) }),
			luminance: luminance.map(|(min, max)| LuminanceRange {
				min: Ratio::from_f64(min, LUMA_DEN),
				max: Ratio::from_f64(max, LUMA_DEN),
			}),
		}
	}

	pub fn is_empty(&self) -> bool {
		self.primaries.is_none() && self.luminance.is_none()
	}
}

/// CTA-861.3 content light level, in cd/m² (FFmpeg's
/// `AVContentLightMetadata`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ContentLight {
	/// MaxCLL: the brightest pixel of the stream.
	pub max_cll: u16,
	/// MaxFALL: the brightest frame average.
	pub max_fall: u16,
}

impl ContentLight {
	/// Parses the 4-byte big-endian form shared by the H.264 / HEVC
	/// `content_light_level_info` SEI (payload 144) and the `clli` box.
	pub fn from_bytes(data: &[u8]) -> Option<Self> {
		let b = data.get(..4)?;
		Some(Self {
			max_cll: u16::from_be_bytes([b[0], b[1]]),
			max_fall: u16::from_be_bytes([b[2], b[3]]),
		})
	}

	pub fn to_bytes(&self) -> [u8; 4] {
		let [a, b] = self.max_cll.to_be_bytes();
		let [c, d] = self.max_fall.to_be_bytes();
		[a, b, c, d]
	}
}

/// The HDR static metadata of a stream or frame. `Default` is "none".
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct HdrMetadata {
	pub mastering_display: Option<MasteringDisplay>,
	pub content_light: Option<ContentLight>,
}

impl HdrMetadata {
	pub fn is_empty(&self) -> bool {
		self.mastering_display.is_none() && self.content_light.is_none()
	}

	/// `self`, with each field that is missing taken from `fallback`
	/// (bitstream metadata over the container's).
	pub fn or(self, fallback: HdrMetadata) -> HdrMetadata {
		HdrMetadata {
			mastering_display: self.mastering_display.or(fallback.mastering_display),
			content_light: self.content_light.or(fallback.content_light),
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	/// The x265 / Blu-ray "P3 D65, 1000 nits" example:
	/// `G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1)`.
	fn p3_bytes() -> Vec<u8> {
		let mut v = Vec::new();
		for x in [13250u16, 34500, 7500, 3000, 34000, 16000, 15635, 16450] {
			v.extend_from_slice(&x.to_be_bytes());
		}
		v.extend_from_slice(&10_000_000u32.to_be_bytes());
		v.extend_from_slice(&1u32.to_be_bytes());
		v
	}

	#[test]
	fn st2086_reorders_to_rgb_and_round_trips() {
		let m = MasteringDisplay::from_st2086(&p3_bytes()).unwrap();
		let p = m.primaries.unwrap();
		assert_eq!(p.rgb[0], [Ratio::new(34000, 50000), Ratio::new(16000, 50000)]);
		assert_eq!(p.rgb[1], [Ratio::new(13250, 50000), Ratio::new(34500, 50000)]);
		assert_eq!(p.rgb[2], [Ratio::new(7500, 50000), Ratio::new(3000, 50000)]);
		let l = m.luminance.unwrap();
		assert_eq!(l.max.to_f64(), 1000.0);
		assert_eq!(l.min.to_f64(), 0.0001);
		assert_eq!(m.to_st2086().to_vec(), p3_bytes());
		assert!(MasteringDisplay::from_st2086(&p3_bytes()[..23]).is_none());
	}

	#[test]
	fn other_fixed_points_rescale() {
		// AV1's 0.16 / 24.8 / 18.14 fixed point.
		let m = MasteringDisplay {
			primaries: Some(DisplayPrimaries {
				rgb: [[Ratio::new(44564, 1 << 16), Ratio::new(20972, 1 << 16)]; 3],
				white_point: [Ratio::new(20493, 1 << 16), Ratio::new(21561, 1 << 16)],
			}),
			luminance: Some(LuminanceRange {
				max: Ratio::new(1000 << 8, 1 << 8),
				min: Ratio::new(82, 1 << 14),
			}),
		};
		let back = MasteringDisplay::from_st2086(&m.to_st2086()).unwrap();
		assert_eq!(back.primaries.unwrap().rgb[0][0], Ratio::new(34000, 50000));
		assert_eq!(back.luminance.unwrap().max, Ratio::new(10_000_000, 10_000));
		assert_eq!(back.luminance.unwrap().min, Ratio::new(50, 10_000));
	}

	#[test]
	fn floats_and_fallback() {
		let m = MasteringDisplay::from_f64(None, Some((0.005, 4000.0)));
		assert!(m.primaries.is_none());
		assert_eq!(m.luminance.unwrap().min, Ratio::new(50, 10_000));
		assert_eq!(Ratio::from_f64(f64::NAN, 10), Ratio::new(0, 10));
		let cll = ContentLight::from_bytes(&[0x03, 0xE8, 0x01, 0x90]).unwrap();
		assert_eq!((cll.max_cll, cll.max_fall), (1000, 400));
		assert_eq!(cll.to_bytes(), [0x03, 0xE8, 0x01, 0x90]);
		let bitstream = HdrMetadata { content_light: Some(cll), ..Default::default() };
		let container = HdrMetadata {
			mastering_display: Some(m),
			content_light: Some(ContentLight { max_cll: 1, max_fall: 1 }),
		};
		let merged = bitstream.or(container);
		assert_eq!(merged.content_light, Some(cll));
		assert_eq!(merged.mastering_display, Some(m));
		assert!(HdrMetadata::default().is_empty());
	}
}
