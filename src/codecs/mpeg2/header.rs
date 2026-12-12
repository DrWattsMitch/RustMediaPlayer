//! MPEG-1/2 video headers (ISO/IEC 13818-2 §6.2.2–6.2.3, 11172-2 §2.4.2):
//! sequence header and extensions, GOP header, picture header and picture
//! coding extension. Quantiser matrices are kept in raster order.

use super::tables::{DEFAULT_INTRA_MATRIX, ZIGZAG};
use crate::codecs::bitstream::BitReader;

pub const PICTURE_START: u8 = 0x00;
pub const SLICE_MIN: u8 = 0x01;
pub const SLICE_MAX: u8 = 0xAF;
pub const USER_DATA: u8 = 0xB2;
pub const SEQUENCE_HEADER: u8 = 0xB3;
pub const EXTENSION: u8 = 0xB5;
pub const SEQUENCE_END: u8 = 0xB7;
pub const GOP: u8 = 0xB8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChromaFormat {
	Yuv420,
	Yuv422,
	Yuv444,
}

impl ChromaFormat {
	/// Blocks per macroblock: 4 luma plus 2, 4 or 8 chroma.
	pub fn blocks(self) -> usize {
		match self {
			Self::Yuv420 => 6,
			Self::Yuv422 => 8,
			Self::Yuv444 => 12,
		}
	}

	/// Chroma subsampling shifts (x, y).
	pub fn shift(self) -> (usize, usize) {
		match self {
			Self::Yuv420 => (1, 1),
			Self::Yuv422 => (1, 0),
			Self::Yuv444 => (0, 0),
		}
	}
}

/// Sequence-level parameters: the sequence header plus, for MPEG-2, the
/// sequence extension.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sequence {
	pub width: u32,
	pub height: u32,
	pub aspect_ratio_code: u8,
	pub frame_rate_code: u8,
	/// Bits per second (`bit_rate_value` × 400), 0 if unknown/VBR.
	pub bit_rate: u32,
	/// `true` once a sequence extension was seen (an ISO 13818-2 stream).
	pub mpeg2: bool,
	pub profile_and_level: u8,
	pub progressive_sequence: bool,
	pub chroma_format: ChromaFormat,
	pub low_delay: bool,
	pub frame_rate_ext_n: u8,
	pub frame_rate_ext_d: u8,
	pub intra_matrix: [u8; 64],
	pub non_intra_matrix: [u8; 64],
	pub chroma_intra_matrix: [u8; 64],
	pub chroma_non_intra_matrix: [u8; 64],
}

impl Sequence {
	/// Macroblock columns.
	pub fn mb_width(&self) -> usize {
		(self.width as usize).div_ceil(16)
	}

	/// Macroblock rows of a frame (§6.3.3): interlaced MPEG-2 sequences
	/// round the height up to a multiple of 32 so both fields have whole
	/// macroblock rows.
	pub fn mb_height(&self) -> usize {
		if self.mpeg2 && !self.progressive_sequence {
			2 * (self.height as usize).div_ceil(32)
		} else {
			(self.height as usize).div_ceil(16)
		}
	}

	/// Frames per second as a fraction (Table 6-4, with the MPEG-2
	/// `frame_rate_extension`).
	pub fn frame_rate(&self) -> Option<(u32, u32)> {
		let (n, d) = match self.frame_rate_code {
			1 => (24_000, 1001),
			2 => (24, 1),
			3 => (25, 1),
			4 => (30_000, 1001),
			5 => (30, 1),
			6 => (50, 1),
			7 => (60_000, 1001),
			8 => (60, 1),
			_ => return None,
		};
		Some((n * (u32::from(self.frame_rate_ext_n) + 1), d * (u32::from(self.frame_rate_ext_d) + 1)))
	}

	/// Parses a sequence header body (after the start code). Matrices not
	/// loaded take their defaults; the chroma matrices follow luma.
	pub fn parse(data: &[u8]) -> Option<Self> {
		let mut bs = BitReader::new(data);
		let width = bs.bits(12);
		let height = bs.bits(12);
		let aspect_ratio_code = bs.bits(4) as u8;
		let frame_rate_code = bs.bits(4) as u8;
		let bit_rate_value = bs.bits(18);
		bs.skip(1); // marker
		bs.skip(10); // vbv_buffer_size_value
		bs.skip(1); // constrained_parameters_flag
		let intra_matrix = if bs.bit() { read_matrix(&mut bs)? } else { DEFAULT_INTRA_MATRIX };
		let non_intra_matrix = if bs.bit() { read_matrix(&mut bs)? } else { [16; 64] };
		if bs.overrun() || width == 0 || height == 0 {
			return None;
		}
		Some(Self {
			width,
			height,
			aspect_ratio_code,
			frame_rate_code,
			bit_rate: if bit_rate_value == 0x3FFFF { 0 } else { bit_rate_value * 400 },
			mpeg2: false,
			profile_and_level: 0,
			progressive_sequence: true,
			chroma_format: ChromaFormat::Yuv420,
			low_delay: false,
			frame_rate_ext_n: 0,
			frame_rate_ext_d: 0,
			intra_matrix,
			non_intra_matrix,
			chroma_intra_matrix: intra_matrix,
			chroma_non_intra_matrix: non_intra_matrix,
		})
	}

	/// Applies a sequence extension (§6.2.2.3), `data` starting at the
	/// extension id nibble.
	pub fn apply_sequence_extension(&mut self, data: &[u8]) -> Option<()> {
		let mut bs = BitReader::new(data);
		bs.skip(4); // extension_start_code_identifier
		self.profile_and_level = bs.bits(8) as u8;
		self.progressive_sequence = bs.bit();
		self.chroma_format = match bs.bits(2) {
			1 => ChromaFormat::Yuv420,
			2 => ChromaFormat::Yuv422,
			3 => ChromaFormat::Yuv444,
			_ => return None,
		};
		self.width |= bs.bits(2) << 12;
		self.height |= bs.bits(2) << 12;
		let bit_rate_ext = bs.bits(12);
		bs.skip(1); // marker
		bs.skip(8); // vbv_buffer_size_extension
		self.low_delay = bs.bit();
		self.frame_rate_ext_n = bs.bits(2) as u8;
		self.frame_rate_ext_d = bs.bits(5) as u8;
		if bs.overrun() {
			return None;
		}
		if self.bit_rate != 0 {
			let value = u64::from(self.bit_rate / 400) | (u64::from(bit_rate_ext) << 18);
			self.bit_rate = u32::try_from(value * 400).unwrap_or(u32::MAX);
		}
		self.mpeg2 = true;
		Some(())
	}

	/// Applies a quant matrix extension (§6.2.3.2).
	pub fn apply_quant_matrix_extension(&mut self, data: &[u8]) -> Option<()> {
		let mut bs = BitReader::new(data);
		bs.skip(4);
		if bs.bit() {
			self.intra_matrix = read_matrix(&mut bs)?;
			self.chroma_intra_matrix = self.intra_matrix;
		}
		if bs.bit() {
			self.non_intra_matrix = read_matrix(&mut bs)?;
			self.chroma_non_intra_matrix = self.non_intra_matrix;
		}
		if bs.bit() {
			self.chroma_intra_matrix = read_matrix(&mut bs)?;
		}
		if bs.bit() {
			self.chroma_non_intra_matrix = read_matrix(&mut bs)?;
		}
		(!bs.overrun()).then_some(())
	}

	/// `true` when `other` describes the same picture geometry (a change
	/// means the decoder must drop its references).
	pub fn same_geometry(&self, other: &Self) -> bool {
		self.width == other.width
			&& self.height == other.height
			&& self.chroma_format == other.chroma_format
			&& self.mpeg2 == other.mpeg2
			&& self.progressive_sequence == other.progressive_sequence
	}
}

/// 64 eight-bit values in zigzag order (matrices are always sent zigzag,
/// §6.3.11), stored in raster order.
fn read_matrix(bs: &mut BitReader) -> Option<[u8; 64]> {
	let mut m = [0u8; 64];
	for &pos in &ZIGZAG {
		let v = bs.bits(8) as u8;
		if v == 0 {
			return None;
		}
		m[usize::from(pos)] = v;
	}
	Some(m)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PictureType {
	I,
	P,
	B,
	/// MPEG-1 DC-only picture.
	D,
}

/// `picture_structure` (Table 6-14).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Structure {
	TopField,
	BottomField,
	Frame,
}

impl Structure {
	/// Parity of a field picture: 0 top, 1 bottom.
	pub fn parity(self) -> usize {
		match self {
			Self::BottomField => 1,
			_ => 0,
		}
	}
}

/// Picture header plus picture coding extension.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Picture {
	pub temporal_reference: u16,
	pub kind: PictureType,
	/// `f_code[s][t]`: s 0 forward / 1 backward, t 0 horizontal / 1 vertical.
	pub f_code: [[u8; 2]; 2],
	/// MPEG-1 `full_pel_forward_vector` / `full_pel_backward_vector`.
	pub full_pel: [bool; 2],
	pub intra_dc_precision: u8,
	pub structure: Structure,
	pub top_field_first: bool,
	pub frame_pred_frame_dct: bool,
	pub concealment_motion_vectors: bool,
	pub q_scale_type: bool,
	pub intra_vlc_format: bool,
	pub alternate_scan: bool,
	pub repeat_first_field: bool,
	pub progressive_frame: bool,
}

impl Picture {
	/// Parses a picture header body. MPEG-1 defaults are filled in for the
	/// coding extension fields (frame picture, frame prediction, zigzag).
	pub fn parse(data: &[u8]) -> Option<Self> {
		let mut bs = BitReader::new(data);
		let temporal_reference = bs.bits(10) as u16;
		let kind = match bs.bits(3) {
			1 => PictureType::I,
			2 => PictureType::P,
			3 => PictureType::B,
			4 => PictureType::D,
			_ => return None,
		};
		bs.skip(16); // vbv_delay
		let mut f_code = [[1u8; 2]; 2];
		let mut full_pel = [false; 2];
		if matches!(kind, PictureType::P | PictureType::B) {
			full_pel[0] = bs.bit();
			let f = bs.bits(3) as u8;
			f_code[0] = [f, f];
		}
		if kind == PictureType::B {
			full_pel[1] = bs.bit();
			let f = bs.bits(3) as u8;
			f_code[1] = [f, f];
		}
		if bs.overrun() || f_code.iter().flatten().any(|&f| f == 0) {
			return None;
		}
		Some(Self {
			temporal_reference,
			kind,
			f_code,
			full_pel,
			intra_dc_precision: 0,
			structure: Structure::Frame,
			top_field_first: false,
			frame_pred_frame_dct: true,
			concealment_motion_vectors: false,
			q_scale_type: false,
			intra_vlc_format: false,
			alternate_scan: false,
			repeat_first_field: false,
			progressive_frame: true,
		})
	}

	/// Applies a picture coding extension (§6.2.3.1).
	pub fn apply_coding_extension(&mut self, data: &[u8]) -> Option<()> {
		let mut bs = BitReader::new(data);
		bs.skip(4);
		for s in 0..2 {
			for t in 0..2 {
				// 15 marks "unused"; 0 is forbidden (FFmpeg reads it as 1).
				self.f_code[s][t] = (bs.bits(4) as u8).max(1);
			}
		}
		self.full_pel = [false; 2];
		self.intra_dc_precision = bs.bits(2) as u8;
		self.structure = match bs.bits(2) {
			1 => Structure::TopField,
			2 => Structure::BottomField,
			3 => Structure::Frame,
			_ => return None,
		};
		self.top_field_first = bs.bit();
		self.frame_pred_frame_dct = bs.bit();
		self.concealment_motion_vectors = bs.bit();
		self.q_scale_type = bs.bit();
		self.intra_vlc_format = bs.bit();
		self.alternate_scan = bs.bit();
		self.repeat_first_field = bs.bit();
		bs.skip(1); // chroma_420_type
		self.progressive_frame = bs.bit();
		(!bs.overrun()).then_some(())
	}

	pub fn is_field(&self) -> bool {
		self.structure != Structure::Frame
	}
}

/// `picture_structure` from a picture coding extension body (starting at
/// the extension id), for parsers that don't decode pictures.
pub fn coding_extension_structure(data: &[u8]) -> Option<Structure> {
	let mut bs = BitReader::new(data);
	if bs.bits(4) != 8 {
		return None;
	}
	bs.skip(16 + 2); // f_codes, intra_dc_precision
	let structure = match bs.bits(2) {
		1 => Structure::TopField,
		2 => Structure::BottomField,
		3 => Structure::Frame,
		_ => return None,
	};
	(!bs.overrun()).then_some(structure)
}

/// GOP header (§6.2.2.6): only `closed_gop` matters for decoding (B
/// pictures of an open GOP need a reference from before the GOP).
pub fn gop_closed(data: &[u8]) -> bool {
	let mut bs = BitReader::new(data);
	bs.skip(25); // time_code
	bs.bit()
}

/// Iterates over the start codes in `data`: `(code, body)` where `body`
/// runs from after the 4-byte start code to the next start code prefix.
pub fn start_codes(data: &[u8]) -> impl Iterator<Item = (u8, &[u8])> {
	let mut at = find_prefix(data, 0);
	std::iter::from_fn(move || {
		let start = at?;
		let code = *data.get(start + 3)?;
		let body_start = start + 4;
		let next = find_prefix(data, body_start);
		let body_end = next.unwrap_or(data.len());
		at = next;
		Some((code, &data[body_start..body_end.max(body_start)]))
	})
}

/// Position of the next `00 00 01` at or after `from`.
fn find_prefix(data: &[u8], from: usize) -> Option<usize> {
	let mut i = from;
	while i + 3 <= data.len() {
		// Skip ahead quickly: a prefix needs data[i + 2] == 1 and two zeros
		// before it.
		match data[i + 2] {
			1 if data[i] == 0 && data[i + 1] == 0 => return Some(i),
			0 => i += 1,
			_ => i += 3,
		}
	}
	None
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn finds_start_codes() {
		let data = [0xFF, 0, 0, 1, 0xB3, 1, 2, 0, 0, 0, 1, 0x00, 9, 0, 0, 1, 0x01];
		let codes: Vec<(u8, Vec<u8>)> = start_codes(&data).map(|(c, b)| (c, b.to_vec())).collect();
		assert_eq!(codes, vec![(0xB3, vec![1, 2, 0]), (0x00, vec![9]), (0x01, vec![])]);
	}

	#[test]
	fn parses_a_sequence_header() {
		// 720x576, 4:3, 25 fps, 8 Mbit/s, default matrices.
		let bit_rate = 20_000u32;
		let mut bytes = vec![0x2D, 0x02, 0x40, 0x23];
		bytes.push((bit_rate >> 10) as u8);
		bytes.push((bit_rate >> 2) as u8);
		bytes.push(((bit_rate & 3) << 6) as u8 | 0x20); // marker, vbv high bits
		bytes.push(0x00); // vbv low bits, flags: no matrices
		let seq = Sequence::parse(&bytes).unwrap();
		assert_eq!((seq.width, seq.height), (720, 576));
		assert_eq!(seq.frame_rate(), Some((25, 1)));
		assert_eq!(seq.bit_rate, 8_000_000);
		assert_eq!(seq.intra_matrix, DEFAULT_INTRA_MATRIX);
		assert_eq!(seq.mb_width(), 45);
	}

	#[test]
	fn interlaced_sequences_round_height_to_field_macroblocks() {
		let mut seq = Sequence::parse(&[0x2D, 0x02, 0x40, 0x23, 0xFF, 0xFF, 0xE0, 0x00]).unwrap();
		seq.height = 1080;
		assert_eq!(seq.mb_height(), 68);
		seq.mpeg2 = true;
		seq.progressive_sequence = false;
		assert_eq!(seq.mb_height(), 68);
		seq.height = 1088 + 8;
		assert_eq!(seq.mb_height(), 70);
	}
}
