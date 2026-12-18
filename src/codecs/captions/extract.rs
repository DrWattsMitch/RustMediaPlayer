//! Finding caption data in video packets, without decoding the video:
//! ATSC A/53 `cc_data` in H.264 and HEVC SEI (`user_data_registered_itu_t_t35`,
//! FFmpeg `h2645_sei.c` + `atsc_a53.c`) and in MPEG-2 picture user data
//! (A/53, SCTE-20 and DVD formats, FFmpeg `mpeg12dec.c`).

use crate::codecs::h264::nal::{is_annex_b, split_annex_b, split_length_prefixed, unescape};
use crate::codecs::sei;

/// SEI payload type `user_data_registered_itu_t_t35`.
const USER_DATA_REGISTERED: u32 = 4;
/// Most `cc_data` triplets FFmpeg keeps per picture (`A53_MAX_CC_COUNT`).
const MAX_CC: usize = 2000;

/// The video codecs whose packets can carry captions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptionSource {
	/// H.264 with `length_size`-byte NAL lengths (MP4, Matroska), or
	/// Annex B (`None`, MPEG-TS).
	H264 {
		length_size: Option<usize>,
	},
	Hevc {
		length_size: Option<usize>,
	},
	Mpeg2,
}

impl CaptionSource {
	/// The source for a stream of codec `id` with `extradata` (`avcC` /
	/// `hvcC` give the NAL length size).
	pub fn for_stream(id: &str, extradata: &[u8]) -> Option<Self> {
		Some(match id {
			"h264" => Self::H264 {
				length_size: (extradata.len() > 4 && extradata[0] == 1)
					.then(|| usize::from(extradata[4] & 3) + 1),
			},
			"hevc" => Self::Hevc {
				length_size: (extradata.len() > 22 && extradata[0] == 1)
					.then(|| usize::from(extradata[21] & 3) + 1),
			},
			"mpeg2video" | "mpeg1video" => Self::Mpeg2,
			_ => return None,
		})
	}

	/// The `cc_data` triplets in one packet (empty when it has none).
	pub fn cc_data(self, packet: &[u8]) -> Vec<u8> {
		let mut out = Vec::new();
		match self {
			Self::H264 { length_size } | Self::Hevc { length_size } => {
				let hevc = matches!(self, Self::Hevc { .. });
				let nals = match length_size {
					Some(n) if !is_annex_b(packet) => split_length_prefixed(packet, n),
					_ => split_annex_b(packet),
				};
				for nal in nals {
					let (is_sei, header) = if hevc {
						// PREFIX_SEI_NUT = 39, SUFFIX_SEI_NUT = 40.
						(nal.first().is_some_and(|&b| matches!((b >> 1) & 0x3f, 39 | 40)), 2)
					} else {
						(nal.first().is_some_and(|&b| b & 0x1f == 6), 1)
					};
					if !is_sei || nal.len() <= header {
						continue;
					}
					sei::for_each_message(&unescape(&nal[header..]), |kind, payload| {
						if kind == USER_DATA_REGISTERED {
							t35_cc_data(payload, &mut out);
						}
					});
				}
			}
			Self::Mpeg2 => {
				let mut i = 0;
				while let Some(at) = find_start_code(packet, i) {
					let body = at + 4;
					let end = find_start_code(packet, body).unwrap_or(packet.len());
					if packet[at + 3] == 0xb2 {
						mpeg2_user_data(&packet[body..end], &mut out);
					}
					i = end;
				}
			}
		}
		out
	}
}

fn find_start_code(data: &[u8], from: usize) -> Option<usize> {
	(from..data.len().saturating_sub(3))
		.find(|&i| data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1)
}

/// `user_data_registered_itu_t_t35` with the ATSC `GA94` identifier.
fn t35_cc_data(p: &[u8], out: &mut Vec<u8>) {
	let Some((&country, mut rest)) = p.split_first() else { return };
	if country == 0xff {
		rest = rest.get(1..).unwrap_or_default();
	}
	// United States (0xB5) or China (0x26), ATSC provider 0x0031, "GA94".
	if !matches!(country, 0xb5 | 0x26) || rest.len() < 6 || rest[..2] != [0x00, 0x31] {
		return;
	}
	if &rest[2..6] == b"GA94" {
		a53_cc_data(&rest[6..], out);
	}
}

/// ATSC A/53 Part 4 `cc_data()` after the `GA94` identifier
/// (`ff_parse_a53_cc`): `user_data_type_code` 3, then the triplets.
fn a53_cc_data(p: &[u8], out: &mut Vec<u8>) {
	if p.len() < 3 || p[0] != 3 || p[1] & 0x40 == 0 {
		return;
	}
	let count = usize::from(p[1] & 0x1f);
	// Three bytes a triplet plus the trailing marker byte.
	let Some(cc) = p.get(3..3 + count * 3).filter(|_| count > 0 && p.len() > 3 + count * 3) else {
		return;
	};
	if out.len() + cc.len() <= MAX_CC * 3 {
		out.extend_from_slice(cc);
	}
}

/// MPEG-2 `user_data()` (after the `00 00 01 B2` start code).
fn mpeg2_user_data(p: &[u8], out: &mut Vec<u8>) {
	if p.len() >= 6 && p.starts_with(b"GA94") && p[4] == 3 && p[5] & 0x40 != 0 {
		let count = usize::from(p[5] & 0x1f);
		if count > 0 && p.len() >= 7 + count * 3 && out.len() + count * 3 <= MAX_CC * 3 {
			out.extend_from_slice(&p[7..7 + count * 3]);
		}
	} else if p.len() >= 2 && p[0] == 0x03 && p[1] & 0x7f == 0x01 {
		// SCTE-20: bit-reversed pairs, field from a 2-bit code.
		let mut r = crate::codecs::bitstream::BitReader::new(&p[2..]);
		let count = r.bits(5) as usize;
		for _ in 0..count {
			if r.bits_left() < 26 || out.len() >= MAX_CC * 3 {
				break;
			}
			r.skip(2); // priority
			let field = r.bits(2);
			r.skip(5); // line_offset
			let (cc1, cc2) = (r.bits(8) as u8, r.bits(8) as u8);
			r.skip(1); // marker
			if field == 0 {
				out.extend_from_slice(&[0, 0, 0]);
			} else {
				// FFmpeg also swaps the field when the picture is bottom
				// field first; that needs the picture header, which the
				// packet scan doesn't parse.
				out.extend_from_slice(&[
					0x04 | u8::from(field == 2),
					cc1.reverse_bits(),
					cc2.reverse_bits(),
				]);
			}
		}
	} else if p.len() >= 11 && p.starts_with(&[b'C', b'C', 0x01, 0xf8]) {
		// DVD: caption words in pairs, odd field first when flagged.
		let field1 = p[4] & 0x80 != 0;
		let mut i = 5;
		while i + 6 <= p.len() && p[i] & 0xfe == 0xfe && out.len() + 6 <= MAX_CC * 3 {
			out.push(if p[i] == 0xff && field1 { 0xfc } else { 0xfd });
			out.extend_from_slice(&p[i + 1..i + 3]);
			out.push(if p[i + 3] == 0xff && !field1 { 0xfc } else { 0xfd });
			out.extend_from_slice(&p[i + 4..i + 6]);
			i += 6;
		}
	}
}

/// `cc_data` from an MP4 `c608` sample: `cdat` (field 1) and `cdt2`
/// (field 2) atoms of byte pairs (FFmpeg's `get_eia608_packet` reads the
/// first atom as field 1). `None` when `data` isn't atoms.
pub fn mp4_c608(data: &[u8]) -> Option<Vec<u8>> {
	let mut out = Vec::new();
	let mut at = 0;
	while at + 8 <= data.len() {
		let size = u32::from_be_bytes(data[at..at + 4].try_into().ok()?) as usize;
		let kind = &data[at + 4..at + 8];
		if size < 8 || at + size > data.len() || !matches!(kind, b"cdat" | b"cdt2") {
			return None;
		}
		let marker = if kind == b"cdat" { 0xfc } else { 0xfd };
		for pair in data[at + 8..at + size].chunks_exact(2) {
			out.extend_from_slice(&[marker, pair[0], pair[1]]);
		}
		at += size;
	}
	(at == data.len() && at > 0).then_some(out)
}

#[cfg(test)]
mod tests {
	use super::*;

	fn a53(cc: &[u8]) -> Vec<u8> {
		let mut p =
			vec![0xb5, 0x00, 0x31, b'G', b'A', b'9', b'4', 0x03, 0x40 | (cc.len() / 3) as u8, 0xff];
		p.extend_from_slice(cc);
		p.push(0xff);
		p
	}

	fn sei_nal(header: &[u8], payload: &[u8]) -> Vec<u8> {
		let mut n = header.to_vec();
		n.extend([4, payload.len() as u8]);
		n.extend_from_slice(payload);
		n.push(0x80);
		n
	}

	#[test]
	fn h264_sei_in_both_framings() {
		let cc = [0xfc, 0x94, 0x2c, 0xfd, 0x80, 0x80];
		let nal = sei_nal(&[0x06], &a53(&cc));
		let mut annex_b = vec![0, 0, 0, 1];
		annex_b.extend(&nal);
		annex_b.extend([0, 0, 1, 0x65, 0x88]);
		assert_eq!(CaptionSource::H264 { length_size: None }.cc_data(&annex_b), cc);
		let mut prefixed = (nal.len() as u32).to_be_bytes().to_vec();
		prefixed.extend(&nal);
		assert_eq!(CaptionSource::H264 { length_size: Some(4) }.cc_data(&prefixed), cc);
		let src = CaptionSource::for_stream("h264", &[1, 0x64, 0, 0x1f, 0xff, 0xe1]).unwrap();
		assert_eq!(src, CaptionSource::H264 { length_size: Some(4) });
	}

	#[test]
	fn hevc_prefix_sei() {
		let cc = [0xfc, 0x20, 0x20];
		let nal = sei_nal(&[39 << 1, 1], &a53(&cc));
		let mut data = vec![0, 0, 1];
		data.extend(nal);
		assert_eq!(CaptionSource::Hevc { length_size: None }.cc_data(&data), cc);
	}

	#[test]
	fn mpeg2_user_data_formats() {
		let mut pic = vec![0, 0, 1, 0x00, 0x11, 0x22, 0, 0, 1, 0xb2];
		pic.extend(b"GA94");
		pic.extend([0x03, 0x41, 0xff, 0xfc, 0x94, 0x20, 0xff]);
		pic.extend([0, 0, 1, 0x01, 0xaa]);
		assert_eq!(CaptionSource::Mpeg2.cc_data(&pic), [0xfc, 0x94, 0x20]);

		let mut dvd = vec![0, 0, 1, 0xb2, b'C', b'C', 0x01, 0xf8, 0x8a];
		dvd.extend([0xff, 0x94, 0x20, 0xfe, 0x80, 0x80]);
		assert_eq!(CaptionSource::Mpeg2.cc_data(&dvd), [0xfc, 0x94, 0x20, 0xfd, 0x80, 0x80]);
	}

	#[test]
	fn mp4_atoms() {
		let mut s = vec![0, 0, 0, 12];
		s.extend(b"cdat");
		s.extend([0x94, 0x2c, 0x94, 0x2c]);
		assert_eq!(mp4_c608(&s).unwrap(), [0xfc, 0x94, 0x2c, 0xfc, 0x94, 0x2c]);
		assert!(mp4_c608(&[0xfc, 0x94, 0x2c]).is_none());
	}
}
