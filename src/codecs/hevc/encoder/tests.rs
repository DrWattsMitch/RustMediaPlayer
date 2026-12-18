use super::*;
use crate::codecs::hevc::HevcDecoderState;

/// A moving test picture: gradients, a sharp-edged square and texture
/// that shift with `t`.
fn picture(w: usize, h: usize, t: usize) -> Vec<u8> {
	let mut out = vec![0u8; w * h * 3 / 2];
	for y in 0..h {
		for x in 0..w {
			let xs = x + 2 * t;
			let mut v = ((xs * 3 + y * 2) % 200) as i32 + 20;
			if (x + t) % 64 < 24 && (y + t / 2) % 48 < 20 {
				v = 230;
			}
			v += (((xs * 7919) ^ (y * 104_729)) % 9) as i32 - 4;
			out[y * w + x] = v.clamp(0, 255) as u8;
		}
	}
	let (cw, ch) = (w / 2, h / 2);
	for y in 0..ch {
		for x in 0..cw {
			out[w * h + y * cw + x] = (100 + (x + t) % 50) as u8;
			out[w * h + cw * ch + y * cw + x] = (150 - (y + t) % 40) as u8;
		}
	}
	out
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
	let mse =
		a.iter().zip(b).map(|(&x, &y)| f64::from(x.abs_diff(y)).powi(2)).sum::<f64>() / a.len() as f64;
	10.0 * (255.0 * 255.0 / mse.max(1e-9)).log10()
}

/// Coded pictures, encoder reconstructions, decoded pictures and sources.
type RoundTrip = (Vec<CodedPicture>, Vec<Vec<u8>>, Vec<Vec<u8>>, Vec<Vec<u8>>);

/// Encodes `frames` pictures and decodes them with RMP's decoder.
fn round_trip(
	w: u32,
	h: u32,
	frames: usize,
	mode: RateMode,
	slices: u32,
	workers: usize,
) -> RoundTrip {
	let mut enc = HevcEncoderState::new(w, h, 25.0, mode, 8, slices).unwrap();
	enc.keep_recon = true;
	enc.workers = workers;
	let mut dec = HevcDecoderState::new(&enc.hvcc());
	let (mut coded, mut recons, mut decoded, mut sources) =
		(Vec::new(), Vec::new(), Vec::new(), Vec::new());
	for t in 0..frames {
		let src = picture(w as usize, h as usize, t);
		let p = enc.push_picture(&src, None).unwrap();
		for out in dec.decode_packet(&p.data, None) {
			decoded.push(out.data);
		}
		recons.push(p.recon.clone().unwrap());
		coded.push(p);
		sources.push(src);
	}
	for out in dec.drain() {
		decoded.push(out.data);
	}
	(coded, recons, decoded, sources)
}

#[test]
fn decoder_reconstructs_exactly_what_the_encoder_did() {
	let (coded, recons, decoded, sources) = round_trip(176, 144, 6, RateMode::Qp(30), 0, 1);
	assert_eq!(decoded.len(), recons.len());
	for (i, (r, d)) in recons.iter().zip(&decoded).enumerate() {
		assert!(r == d, "picture {i} differs from the decoder's");
	}
	assert!(coded[0].idr && !coded[1].idr);
	for (r, s) in recons.iter().zip(&sources) {
		let q = psnr(r, s);
		assert!(q > 30.0, "psnr {q:.1}");
	}
	// P pictures cost much less than the IDR picture.
	assert!(
		coded[3].data.len() * 2 < coded[0].data.len(),
		"{} vs {}",
		coded[3].data.len(),
		coded[0].data.len()
	);
	let s = coded.iter().skip(1).fold(CuStats::default(), |mut a, c| {
		a.add(&c.stats);
		a
	});
	assert!(s.skip + s.merge + s.inter > s.intra, "{s:?}");
}

#[test]
fn odd_sizes_and_qp_extremes_round_trip() {
	for (w, h, qp) in [(100, 62, 0), (66, 34, 51), (8, 8, 22), (40, 200, 37)] {
		let (_, recons, decoded, sources) = round_trip(w, h, 3, RateMode::Qp(qp), 0, 1);
		assert_eq!(decoded.len(), 3, "{w}x{h}");
		for (r, d) in recons.iter().zip(&decoded) {
			assert!(r == d, "{w}x{h} qp {qp}: mismatch");
		}
		if qp == 0 {
			assert!(psnr(&recons[0], &sources[0]) > 45.0);
		}
	}
}

#[test]
fn slices_and_threads_give_the_same_bits() {
	let (a, ra, da, _) = round_trip(160, 288, 4, RateMode::Qp(27), 3, 1);
	let (b, _, _, _) = round_trip(160, 288, 4, RateMode::Qp(27), 3, 3);
	for (x, y) in a.iter().zip(&b) {
		assert_eq!(x.data, y.data);
	}
	assert_eq!(ra, da);
	// Three slices: three NAL units per picture.
	let mut at = 0;
	let mut units = 0;
	while at < a[1].data.len() {
		let len = u32::from_be_bytes(a[1].data[at..at + 4].try_into().unwrap()) as usize;
		at += 4 + len;
		units += 1;
	}
	assert_eq!(units, 3);
}

#[test]
fn bitrate_mode_lands_near_the_target() {
	let (coded, recons, decoded, _) = round_trip(176, 144, 25, RateMode::Bitrate(200_000), 0, 1);
	assert_eq!(recons, decoded);
	let bits: usize = coded.iter().map(|c| c.data.len() * 8).sum();
	let rate = bits as f64 * 25.0 / 25.0;
	assert!((100_000.0..=320_000.0).contains(&rate), "rate {rate}");
}

#[test]
fn parameter_sets_parse() {
	let enc = HevcEncoderState::new(1920, 1080, 30.0, RateMode::Qp(28), 250, 0).unwrap();
	let hvcc = enc.hvcc();
	assert_eq!(hvcc[0], 1);
	let (_, annex_b) = crate::container::bsf::annex_b_from_config("hevc", &hvcc).unwrap();
	assert!(annex_b.len() > 30);
	let sps =
		crate::container::bsf::hevc_sps_summary(&crate::codecs::h264::nal::unescape(&enc.sps)).unwrap();
	assert_eq!((sps.width, sps.height), (1920, 1080));
	assert_eq!(enc.level_idc, 120); // level 4: 1080p30
	assert_eq!(auto_slices(1088 / 32), 8);
}
