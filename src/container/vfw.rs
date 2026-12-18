//! Video for Windows `BITMAPINFOHEADER`s, as stored in Matroska's
//! `V_MS/VFW/FOURCC` tracks (and in AVI `strf` chunks): the 40-byte header,
//! the FourCC → codec mapping, and the writer for codecs Matroska has no
//! native ID for (PNG).
//!
//! FFmpeg: `ff_get_bmp_header` / `ff_put_bmp_header` and the
//! `ff_codec_bmp_tags` table in `libavformat/riff.c`, `riffdec.c`,
//! `riffenc.c`.

/// Size of a `BITMAPINFOHEADER` without trailing codec data.
pub const HEADER_SIZE: usize = 40;

/// The fields of a `BITMAPINFOHEADER` that a demuxer uses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitmapInfoHeader {
	pub width: u32,
	/// Absolute value: negative heights only mean "top-down" rows.
	pub height: u32,
	pub bit_count: u16,
	/// `biCompression`: the FourCC.
	pub compression: [u8; 4],
	/// Codec data after the 40 bytes (FFmpeg's extradata).
	pub extradata: Vec<u8>,
}

impl BitmapInfoHeader {
	/// Parses a header. `biSize` is trusted only as far as the data goes;
	/// FFmpeg likewise treats everything after the 40 bytes as extradata.
	pub fn parse(data: &[u8]) -> Option<Self> {
		let header = data.get(..HEADER_SIZE)?;
		let u32_at =
			|at: usize| u32::from_le_bytes([header[at], header[at + 1], header[at + 2], header[at + 3]]);
		let size = u32_at(0) as usize;
		if size < HEADER_SIZE {
			return None;
		}
		let width = (u32_at(4) as i32).unsigned_abs();
		let height = (u32_at(8) as i32).unsigned_abs();
		let bit_count = u16::from_le_bytes([header[14], header[15]]);
		let compression = [header[16], header[17], header[18], header[19]];
		Some(Self { width, height, bit_count, compression, extradata: data[HEADER_SIZE..].to_vec() })
	}

	/// The FFmpeg codec name for the header's FourCC, if RMP knows it.
	pub fn codec(&self) -> Option<&'static str> {
		codec_for_fourcc(self.compression)
	}
}

/// FourCC → FFmpeg codec name: the part of `ff_codec_bmp_tags` covering
/// codecs RMP decodes.
const FOURCCS: &[(&[u8; 4], &str)] = &[
	(b"MJPG", "mjpeg"),
	(b"AVRN", "mjpeg"),
	(b"ACDV", "mjpeg"),
	(b"QIVG", "mjpeg"),
	(b"SLMJ", "mjpeg"),
	(b"CJPG", "mjpeg"),
	(b"IJPG", "mjpeg"),
	(b"AVMJ", "mjpeg"),
	(b"AVI1", "mjpeg"),
	(b"AVI2", "mjpeg"),
	(b"MTSJ", "mjpeg"),
	(b"ZJPG", "mjpeg"),
	(b"DMB1", "mjpeg"),
	(b"MJPA", "mjpeg"),
	(b"JR24", "mjpeg"),
	(b"MPNG", "png"),
	(b"PNG1", "png"),
	(b"PNG ", "png"),
	(b"H264", "h264"),
	(b"X264", "h264"),
	(b"AVC1", "h264"),
	(b"DAVC", "h264"),
	(b"VSSH", "h264"),
	(b"V264", "h264"),
	(b"HEVC", "hevc"),
	(b"H265", "hevc"),
	(b"VP80", "vp8"),
	(b"VP90", "vp9"),
	(b"AV01", "av1"),
	(b"MPG1", "mpeg1video"),
	(b"MPG2", "mpeg2video"),
	(b"MPEG", "mpeg2video"),
	// MPEG-4 Part 2 (DivX 4+, Xvid and friends).
	(b"FMP4", "mpeg4"),
	(b"DIVX", "mpeg4"),
	(b"DX50", "mpeg4"),
	(b"XVID", "mpeg4"),
	(b"MP4S", "mpeg4"),
	(b"M4S2", "mpeg4"),
	(b"4\0\0\0", "mpeg4"),
	(b"ZMP4", "mpeg4"),
	(b"DIV1", "mpeg4"),
	(b"BLZ0", "mpeg4"),
	(b"MP4V", "mpeg4"),
	(b"UMP4", "mpeg4"),
	(b"WV1F", "mpeg4"),
	(b"SEDG", "mpeg4"),
	(b"RMP4", "mpeg4"),
	(b"3IV2", "mpeg4"),
	(b"WAWV", "mpeg4"),
	(b"FFDS", "mpeg4"),
	(b"FVFW", "mpeg4"),
	(b"DCOD", "mpeg4"),
	(b"MVXM", "mpeg4"),
	(b"PM4V", "mpeg4"),
	(b"SMP4", "mpeg4"),
	(b"DXGM", "mpeg4"),
	(b"VIDM", "mpeg4"),
	(b"M4T3", "mpeg4"),
	(b"GEOX", "mpeg4"),
	(b"HDX4", "mpeg4"),
	(b"DM4V", "mpeg4"),
	(b"DMK2", "mpeg4"),
	(b"DIGI", "mpeg4"),
	(b"INMC", "mpeg4"),
	(b"EPHV", "mpeg4"),
	(b"EM4A", "mpeg4"),
	(b"M4CC", "mpeg4"),
	(b"SN40", "mpeg4"),
	(b"VSPX", "mpeg4"),
	(b"ULDX", "mpeg4"),
	(b"GEOV", "mpeg4"),
	(b"SIPP", "mpeg4"),
	(b"SM4V", "mpeg4"),
	(b"XVIX", "mpeg4"),
	(b"DREX", "mpeg4"),
	(b"QMP4", "mpeg4"),
	(b"PLV1", "mpeg4"),
	(b"GLV4", "mpeg4"),
	(b"GMP4", "mpeg4"),
	(b"MNM4", "mpeg4"),
	(b"GTM4", "mpeg4"),
	// H.263 and Sorenson's Flash variant of it.
	(b"H263", "h263"),
	(b"X263", "h263"),
	(b"T263", "h263"),
	(b"L263", "h263"),
	(b"VX1K", "h263"),
	(b"ZYGO", "h263"),
	(b"M263", "h263"),
	(b"LSVM", "h263"),
	(b"FLV1", "flv1"),
];

/// Looks a FourCC up exactly, then ignoring ASCII case (FFmpeg's
/// `ff_codec_get_id` falls back to `avpriv_toupper4` the same way).
pub fn codec_for_fourcc(fourcc: [u8; 4]) -> Option<&'static str> {
	let upper = fourcc.map(|b| b.to_ascii_uppercase());
	FOURCCS.iter().find(|(f, _)| **f == upper).map(|(_, name)| *name)
}

/// FourCC FFmpeg writes for a codec that needs the VfW wrapper.
pub fn fourcc_for(codec: &str) -> Option<[u8; 4]> {
	match codec {
		"png" => Some(*b"MPNG"),
		_ => None,
	}
}

/// Writes a `BITMAPINFOHEADER` followed by `extradata` (FFmpeg's
/// `ff_put_bmp_header` for a non-raw codec: one plane, 24 bits per pixel,
/// bottom-up height, no palette).
pub fn put_header(width: u32, height: u32, fourcc: [u8; 4], extradata: &[u8]) -> Vec<u8> {
	let mut out = Vec::with_capacity(HEADER_SIZE + extradata.len());
	let size = u32::try_from(HEADER_SIZE + extradata.len()).unwrap_or(u32::MAX);
	let image_size = (u64::from(width) * u64::from(height) * 24).div_ceil(8);
	out.extend_from_slice(&size.to_le_bytes());
	out.extend_from_slice(&width.to_le_bytes());
	out.extend_from_slice(&height.to_le_bytes());
	out.extend_from_slice(&1u16.to_le_bytes()); // biPlanes
	out.extend_from_slice(&24u16.to_le_bytes()); // biBitCount
	out.extend_from_slice(&fourcc);
	out.extend_from_slice(&u32::try_from(image_size).unwrap_or(u32::MAX).to_le_bytes());
	out.extend_from_slice(&[0; 16]); // pixels per metre (x, y), colours used, important
	out.extend_from_slice(extradata);
	out
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn round_trip() {
		let header = put_header(640, 480, *b"MPNG", &[1, 2, 3]);
		assert_eq!(header.len(), 43);
		let parsed = BitmapInfoHeader::parse(&header).unwrap();
		assert_eq!((parsed.width, parsed.height, parsed.bit_count), (640, 480, 24));
		assert_eq!(parsed.codec(), Some("png"));
		assert_eq!(parsed.extradata, [1, 2, 3]);
	}

	#[test]
	fn fourcc_case_and_top_down_height() {
		let mut header = put_header(16, 16, *b"mjpg", &[]);
		header[8..12].copy_from_slice(&(-16i32).to_le_bytes());
		let parsed = BitmapInfoHeader::parse(&header).unwrap();
		assert_eq!((parsed.height, parsed.codec()), (16, Some("mjpeg")));
	}

	#[test]
	fn rejects_short_or_bad_headers() {
		assert!(BitmapInfoHeader::parse(&[0; 39]).is_none());
		let mut header = put_header(1, 1, *b"MJPG", &[]);
		header[0] = 12; // BITMAPCOREHEADER size: not handled by Matroska either
		assert!(BitmapInfoHeader::parse(&header).is_none());
		assert_eq!(codec_for_fourcc(*b"????"), None);
	}
}
