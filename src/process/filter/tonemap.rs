//! `tonemap`: HDR (PQ or HLG, BT.2020) to SDR (BT.709) in one filter.
//!
//! FFmpeg needs a chain for this on the CPU:
//!
//! ```text
//! zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,
//! tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p
//! ```
//!
//! RMP's `tonemap` does all of it, as FFmpeg's `tonemap_opencl` and
//! `tonemap_vaapi` do on the GPU: Y'CbCr (BT.2020 non-constant luminance,
//! limited range) to R'G'B', the transfer function to linear light with
//! 1.0 = 100 cd/m² (zscale's `npl=100`), BT.2020 to BT.709 primaries, the
//! tone curve (FFmpeg's `vf_tonemap`, unchanged), then BT.709 signal
//! values through the inverse BT.1886 display function (γ 2.4, as
//! `zscale=t=bt709` writes them) and Y'CbCr BT.709 limited range.
//!
//! Options (FFmpeg's `tonemap` names): `tonemap` (positional: `none`,
//! `linear`, `gamma`, `clip`, `reinhard`, `hable` (default), `mobius`),
//! `param` (curve parameter; NaN = the curve's default), `desat` (default
//! 2: desaturate highlights above this level), `peak` (signal peak in
//! units of 100 cd/m²; 0 = from the frame's MaxCLL, else its mastering
//! display maximum, else 100 for PQ and 10 for HLG, as FFmpeg's
//! `ff_determine_signal_peak`). RMP adds `transfer` (`pq`, the default, or
//! `hlg`; frames don't carry their transfer function), `matrix`
//! (`bt2020`, the default, or `bt709`) and `format` (output pixel format;
//! default: the input's chroma layout at 8 bits, e.g. `yuv420p10le` →
//! `yuv420p`).
//!
//! The non-linear steps go through 16384-entry tables with linear
//! interpolation (errors below 1e-4 of full scale); rows are processed on
//! [`threading::default_threads`] threads. Chroma is read at the
//! co-sited sample and written as the mean of each block.

use super::planes::{check_frame, geometry, get, put};
use super::{FilterDesc, VideoFilter, VideoLink};
use crate::codecs::threading;
use crate::core::{HdrMetadata, Pixel, PixelFormat, VideoFrame};
use crate::message::{Message, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Curve {
	None,
	Linear,
	Gamma,
	Clip,
	Reinhard,
	Hable,
	Mobius,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transfer {
	Pq,
	Hlg,
}

/// FFmpeg's `REFERENCE_WHITE`: 1.0 in linear light, in cd/m².
const REFERENCE_WHITE: f32 = 100.0;
const LUT: usize = 16384;

#[derive(Debug, Clone)]
pub struct Tonemap {
	curve: Curve,
	param: f32,
	desat: f32,
	peak: f32,
	transfer: Transfer,
	in_kr_kb: (f32, f32),
	out_pixel: Option<Pixel>,
	input: Option<VideoLink>,
	output: Option<VideoLink>,
	/// Non-linear → linear (relative to reference white), over [0, 1].
	eotf: Vec<f32>,
	/// √(linear) [0, 1] → BT.709 signal (see [`Tonemap::encode`]).
	oetf: Vec<f32>,
}

impl Tonemap {
	pub fn new(curve: Curve, transfer: Transfer) -> Self {
		let mut t = Self {
			curve,
			param: f32::NAN,
			desat: 2.0,
			peak: 0.0,
			transfer,
			in_kr_kb: (0.2627, 0.0593),
			out_pixel: None,
			input: None,
			output: None,
			eotf: Vec::new(),
			oetf: Vec::new(),
		};
		t.build_tables();
		t
	}

	pub fn from_desc(desc: &FilterDesc) -> std::result::Result<Self, String> {
		let v = desc.bind(&[
			&["tonemap"],
			&["param"],
			&["desat"],
			&["peak"],
			&["transfer", "t"],
			&["matrix", "m"],
			&["format"],
		])?;
		let curve = match v[0].as_deref().unwrap_or("hable") {
			"none" => Curve::None,
			"linear" => Curve::Linear,
			"gamma" => Curve::Gamma,
			"clip" => Curve::Clip,
			"reinhard" => Curve::Reinhard,
			"hable" => Curve::Hable,
			"mobius" => Curve::Mobius,
			c => return Err(format!("tonemap: unknown curve '{c}'")),
		};
		let transfer = match v[4].as_deref().unwrap_or("pq") {
			"pq" | "smpte2084" => Transfer::Pq,
			"hlg" | "arib-std-b67" => Transfer::Hlg,
			t => return Err(format!("tonemap: unknown transfer '{t}' (pq, hlg)")),
		};
		let num = |i: usize, name: &str, default: f32| -> std::result::Result<f32, String> {
			match &v[i] {
				Some(s) => s.trim().parse().map_err(|_| format!("tonemap: invalid {name} '{s}'")),
				None => Ok(default),
			}
		};
		let mut t = Self::new(curve, transfer);
		t.param = num(1, "param", f32::NAN)?;
		t.desat = num(2, "desat", 2.0)?;
		t.peak = num(3, "peak", 0.0)?;
		if t.desat < 0.0 || t.peak < 0.0 {
			return Err("tonemap: desat and peak must not be negative".into());
		}
		t.in_kr_kb = match v[5].as_deref().unwrap_or("bt2020") {
			"bt2020" | "bt2020nc" | "2020_ncl" => (0.2627, 0.0593),
			"bt709" | "709" => (0.2126, 0.0722),
			m => return Err(format!("tonemap: unknown matrix '{m}' (bt2020, bt709)")),
		};
		if let Some(f) = &v[6] {
			let p = Pixel::from_name(f).ok_or_else(|| format!("tonemap: unknown format '{f}'"))?;
			if p.format.is_rgb() || matches!(p.format, PixelFormat::NV12 | PixelFormat::Gray) {
				return Err("tonemap: the output format must be planar YUV".into());
			}
			t.out_pixel = Some(p);
		}
		Ok(t)
	}

	fn build_tables(&mut self) {
		let transfer = self.transfer;
		self.eotf = (0..=LUT).map(|i| eotf(i as f32 / LUT as f32, transfer)).collect();
		// Indexed by √L, where the curve is much flatter near black.
		self.oetf = (0..=LUT)
			.map(|i| {
				let s = i as f64 / LUT as f64;
				bt1886_inverse(s * s) as f32
			})
			.collect();
	}

	/// The peak for a frame (FFmpeg `ff_determine_signal_peak`).
	fn signal_peak(&self, hdr: &HdrMetadata) -> f32 {
		if self.peak > 0.0 {
			return self.peak;
		}
		if let Some(cll) = hdr.content_light
			&& cll.max_cll > 0
		{
			return f32::from(cll.max_cll) / REFERENCE_WHITE;
		}
		if let Some(l) = hdr.mastering_display.and_then(|m| m.luminance) {
			let max = l.max.to_f64() as f32;
			if max > 0.0 {
				return max / REFERENCE_WHITE;
			}
		}
		match self.transfer {
			Transfer::Pq => 10000.0 / REFERENCE_WHITE,
			Transfer::Hlg => 1000.0 / REFERENCE_WHITE,
		}
	}
}

fn lut(table: &[f32], v: f32) -> f32 {
	let x = v.clamp(0.0, 1.0) * LUT as f32;
	let i = (x as usize).min(LUT - 1);
	let f = x - i as f32;
	table[i] + (table[i + 1] - table[i]) * f
}

/// Non-linear signal → linear light relative to reference white.
fn eotf(e: f32, transfer: Transfer) -> f32 {
	let e = f64::from(e.clamp(0.0, 1.0));
	let v = match transfer {
		Transfer::Pq => {
			// SMPTE ST 2084.
			let (m1, m2) = (2610.0 / 16384.0, 2523.0 / 4096.0 * 128.0);
			let (c1, c2, c3) = (3424.0 / 4096.0, 2413.0 / 4096.0 * 32.0, 2392.0 / 4096.0 * 32.0);
			let p = e.powf(1.0 / m2);
			((p - c1).max(0.0) / (c2 - c3 * p)).powf(1.0 / m1) * 10000.0
		}
		Transfer::Hlg => {
			// ARIB STD-B67 inverse OETF (scene light, 0-1); the OOTF is
			// applied per pixel since it depends on luminance.
			let (a, b, c) = (0.178_832_77, 0.284_668_92, 0.559_910_73);
			if e <= 0.5 { e * e / 3.0 } else { (((e - c) / a).exp() + b) / 12.0 }
		}
	};
	match transfer {
		Transfer::Pq => (v / f64::from(REFERENCE_WHITE)) as f32,
		Transfer::Hlg => v as f32,
	}
}

/// Linear display light → BT.709 signal through the inverse of the BT.1886
/// display EOTF (γ 2.4, black at 0), which is what `zscale=t=bt709` (zimg,
/// display-referred by default) writes, rather than the BT.709 camera OETF.
fn bt1886_inverse(l: f64) -> f64 {
	l.clamp(0.0, 1.0).powf(1.0 / 2.4)
}

fn hable(x: f32) -> f32 {
	let (a, b, c, d, e, f) = (0.15, 0.50, 0.10, 0.20, 0.02, 0.30);
	(x * (x * a + b * c) + d * e) / (x * (x * a + b) + d * f) - e / f
}

fn mobius(x: f32, j: f32, peak: f32) -> f32 {
	if x <= j {
		return x;
	}
	let a = -j * j * (peak - 1.0) / (j * j - 2.0 * j + peak);
	let b = (j * j - 2.0 * j * peak + peak) / (peak - 1.0).max(1e-6);
	(b * b + 2.0 * b * j + j * j) / (b - a) * (x + a) / (x + b)
}

/// BT.2020 → BT.709 primaries, linear light (ITU-R BT.2087).
const GAMUT: [[f32; 3]; 3] = [
	[1.660_491, -0.587_641_1, -0.072_849_9],
	[-0.124_550_5, 1.132_899_9, -0.008_349_4],
	[-0.018_150_8, -0.100_578_9, 1.118_729_7],
];

const KR709: f32 = 0.2126;
const KB709: f32 = 0.0722;

impl Tonemap {
	/// Linear → BT.709 signal. Negative values (colours outside BT.709
	/// after the gamut change) keep their sign, as zimg's transfer
	/// functions do, so they pull the chroma the same way FFmpeg's chain
	/// does; the Y'CbCr result is clipped at the end.
	fn encode(&self, v: f32) -> f32 {
		let e = lut(&self.oetf, v.abs().min(1.0).sqrt());
		if v < 0.0 { -e } else { e }
	}

	/// FFmpeg `vf_tonemap.c: tonemap()` on one linear BT.709 pixel.
	fn curve(&self, rgb: [f32; 3], peak: f32) -> [f32; 3] {
		let [mut r, mut g, mut b] = rgb;
		if self.desat > 0.0 {
			// FFmpeg weighs with the frame's own matrix, which is still
			// BT.2020 here (zscale changed the primaries, not the tag).
			let (kr, kb) = self.in_kr_kb;
			let luma = kr * r + (1.0 - kr - kb) * g + kb * b;
			let over = (luma - self.desat).max(1e-6) / luma.max(1e-6);
			r += (luma - r) * over;
			g += (luma - g) * over;
			b += (luma - b) * over;
		}
		let sig_orig = r.max(g).max(b).max(1e-6);
		let p = self.param;
		let sig = match self.curve {
			Curve::None => sig_orig,
			Curve::Linear => sig_orig * if p.is_nan() { 1.0 } else { p } / peak,
			Curve::Gamma => {
				let p = if p.is_nan() { 1.8 } else { p };
				if sig_orig > 0.05 {
					(sig_orig / peak).powf(1.0 / p)
				} else {
					sig_orig * (0.05 / peak).powf(1.0 / p) / 0.05
				}
			}
			Curve::Clip => (sig_orig * if p.is_nan() { 1.0 } else { p }).clamp(0.0, 1.0),
			Curve::Reinhard => {
				let p = if p.is_nan() { 0.5 } else { p };
				let offset = (1.0 - p) / p;
				sig_orig / (sig_orig + offset) * (peak + offset) / peak
			}
			Curve::Hable => hable(sig_orig) / hable(peak),
			Curve::Mobius => mobius(sig_orig, if p.is_nan() { 0.3 } else { p }, peak),
		};
		let k = sig / sig_orig;
		[r * k, g * k, b * k]
	}

	/// One Y'CbCr pixel (normalised: Y 0-1, Cb/Cr ±0.5) → output Y'CbCr
	/// normalised.
	fn pixel(&self, y: f32, cb: f32, cr: f32, peak: f32) -> [f32; 3] {
		let (kr, kb) = self.in_kr_kb;
		let kg = 1.0 - kr - kb;
		let r = y + 2.0 * (1.0 - kr) * cr;
		let b = y + 2.0 * (1.0 - kb) * cb;
		let g = (y - kr * r - kb * b) / kg;
		let mut lin = [lut(&self.eotf, r), lut(&self.eotf, g), lut(&self.eotf, b)];
		if self.transfer == Transfer::Hlg {
			// HLG OOTF for a 1000 cd/m² display (γ 1.2), BT.2100.
			let ys = 0.2627 * lin[0] + 0.6780 * lin[1] + 0.0593 * lin[2];
			let k = 1000.0 / REFERENCE_WHITE * ys.max(1e-9).powf(0.2);
			lin = lin.map(|v| v * k);
		}
		let mut rgb = [0.0f32; 3];
		for (o, row) in rgb.iter_mut().zip(&GAMUT) {
			*o = row[0] * lin[0] + row[1] * lin[1] + row[2] * lin[2];
		}
		let rgb = self.curve(rgb, peak);
		let [r, g, b] = rgb.map(|v| self.encode(v));
		let y = KR709 * r + (1.0 - KR709 - KB709) * g + KB709 * b;
		[y, (b - y) / (2.0 * (1.0 - KB709)), (r - y) / (2.0 * (1.0 - KR709))]
	}

	fn process(&self, frame: &VideoFrame) -> Result<VideoFrame> {
		check_frame(frame, "tonemap")?;
		let out_link = self.output.as_ref().ok_or(Message::Other("tonemap: not configured"))?;
		let ipix = &frame.pixel;
		let opix = &out_link.pixel;
		let (w, h) = (frame.width as usize, frame.height as usize);
		let (isx, isy) = ipix.format.chroma_shift();
		let (osx, osy) = opix.format.chroma_shift();
		let ib = usize::from(ipix.depth.div_ceil(8));
		let ob = usize::from(opix.depth.div_ceil(8));
		let iunit = f32::from(1u16 << (ipix.depth - 8));
		let ounit = f32::from(1u16 << (opix.depth - 8));
		let omax = ((1u32 << opix.depth) - 1) as f32;
		let peak = self.signal_peak(&frame.hdr);
		let ogeom = geometry(opix, frame.width, frame.height);
		let planes: Vec<_> = (0..3).map(|p| frame.plane(p)).collect::<Option<Vec<_>>>().ok_or(Message::Other("tonemap: missing plane"))?;
		// Bands of whole chroma rows.
		let block_h = 1usize << osy;
		let workers = threading::default_threads();
		let rows_per_band = (h.div_ceil(workers * 4)).max(1).next_multiple_of(block_h);
		let mut y_plane = vec![0u8; ogeom[0].size()];
		let mut u_plane = vec![0u8; ogeom[1].size()];
		let mut v_plane = vec![0u8; ogeom[2].size()];
		let (yrb, crb) = (ogeom[0].row_bytes(), ogeom[1].row_bytes());
		let cbands = rows_per_band >> osy;
		let parts = y_plane
			.chunks_mut(rows_per_band * yrb)
			.zip(u_plane.chunks_mut(cbands * crb))
			.zip(v_plane.chunks_mut(cbands * crb));
		let cw = ogeom[1].width;
		threading::bands(workers, parts, |band, ((yo, uo), vo)| {
			let y0 = band * rows_per_band;
			let rows = yo.len() / yrb;
			let mut csum = vec![[0.0f32; 3]; cw * cbands];
			for dy in 0..rows {
				let yy = y0 + dy;
				let yrow = planes[0].row(yy);
				let crow_i = yy >> isy;
				let (urow, vrow) = (planes[1].row(crow_i), planes[2].row(crow_i));
				let orow = &mut yo[dy * yrb..(dy + 1) * yrb];
				for x in 0..w {
					let yv = (f32::from(get(yrow, x, ib)) / iunit - 16.0) / 219.0;
					let cx = x >> isx;
					let cb = (f32::from(get(urow, cx, ib)) / iunit - 128.0) / 224.0;
					let cr = (f32::from(get(vrow, cx, ib)) / iunit - 128.0) / 224.0;
					let [oy, ocb, ocr] = self.pixel(yv, cb, cr, peak);
					let code = ((16.0 + oy * 219.0) * ounit).round().clamp(0.0, omax);
					put(orow, x, ob, code as u16);
					let c = &mut csum[(dy >> osy) * cw + (x >> osx)];
					c[0] += ocb;
					c[1] += ocr;
					c[2] += 1.0;
				}
			}
			for (i, c) in csum.iter().enumerate() {
				if c[2] == 0.0 {
					continue;
				}
				let (cy, cx) = (i / cw, i % cw);
				if (cy + 1) * crb > uo.len() {
					continue;
				}
				let code = |v: f32| ((128.0 + v / c[2] * 224.0) * ounit).round().clamp(0.0, omax) as u16;
				put(&mut uo[cy * crb..(cy + 1) * crb], cx, ob, code(c[0]));
				put(&mut vo[cy * crb..(cy + 1) * crb], cx, ob, code(c[1]));
			}
		});
		let mut data = y_plane;
		data.extend_from_slice(&u_plane);
		data.extend_from_slice(&v_plane);
		Ok(VideoFrame::from_packed(data, frame.width, frame.height, opix.clone(), frame.keyframe, frame.pts)
			.with_corrupt(frame.corrupt)
			.with_hdr(HdrMetadata::default()))
	}
}

impl VideoFilter for Tonemap {
	fn name(&self) -> &'static str {
		"tonemap"
	}

	fn configure(&mut self, input: &VideoLink) -> Result<VideoLink> {
		let yuv = matches!(
			input.pixel.format,
			PixelFormat::YUV420 | PixelFormat::YUV422 | PixelFormat::YUV444 | PixelFormat::YUV411
		);
		if !yuv {
			return Err(Message::Other("tonemap: needs planar YUV input (4:2:0, 4:2:2 or 4:4:4)"));
		}
		let out = self.out_pixel.clone().unwrap_or(Pixel { depth: 8, format: input.pixel.format });
		let (isx, isy) = input.pixel.format.chroma_shift();
		let (osx, osy) = out.format.chroma_shift();
		if osx < isx || osy < isy {
			return Err(Message::Other(
				"tonemap: the output can't have more chroma resolution than the input",
			));
		}
		self.input = Some(input.clone());
		let link = VideoLink { pixel: out, ..input.clone() };
		self.output = Some(link.clone());
		Ok(link)
	}

	fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
		out.push(self.process(&frame)?);
		Ok(())
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::core::Keyframe;

	/// PQ code value (0-1) of a luminance in cd/m².
	fn pq_oetf(nits: f64) -> f64 {
		let (m1, m2) = (2610.0 / 16384.0, 2523.0 / 4096.0 * 128.0);
		let (c1, c2, c3) = (3424.0 / 4096.0, 2413.0 / 4096.0 * 32.0, 2392.0 / 4096.0 * 32.0);
		let y = (nits / 10000.0).powf(m1);
		((c1 + c2 * y) / (1.0 + c3 * y)).powf(m2)
	}

	#[test]
	fn transfer_tables_are_accurate() {
		let t = Tonemap::new(Curve::Hable, Transfer::Pq);
		for nits in [0.1, 1.0, 50.0, 100.0, 203.0, 1000.0, 4000.0] {
			let e = pq_oetf(nits) as f32;
			let lin = lut(&t.eotf, e) * REFERENCE_WHITE;
			assert!((f64::from(lin) - nits).abs() / nits < 2e-3, "{nits}: {lin}");
		}
		for l in [0.0, 0.001, 0.01, 0.018, 0.1, 0.5, 1.0] {
			assert!((f64::from(t.encode(l as f32)) - bt1886_inverse(l)).abs() < 1e-4, "{l}");
		}
		for k in 0..1000 {
			let l = k as f64 / 1e6; // near black
			assert!((f64::from(t.encode(l as f32)) - bt1886_inverse(l)).abs() < 2e-3, "{l}");
		}
	}

	#[test]
	fn curves_match_ffmpeg_formulas() {
		let mut t = Tonemap::new(Curve::Hable, Transfer::Pq);
		t.desat = 0.0;
		// Hable maps the peak to 1.
		let out = t.curve([10.0, 10.0, 10.0], 10.0);
		assert!((out[0] - 1.0).abs() < 1e-5);
		t.curve = Curve::Reinhard;
		let x = t.curve([1.0, 1.0, 1.0], 10.0)[0];
		// param 0.5: offset 1 → 1/(1+1) · 11/10
		assert!((x - 0.55).abs() < 1e-5);
		t.curve = Curve::Mobius;
		assert_eq!(t.curve([0.2, 0.2, 0.2], 10.0)[0], 0.2); // below j: unchanged
		assert!((t.curve([10.0, 10.0, 10.0], 10.0)[0] - 1.0).abs() < 1e-4);
	}

	fn frame(w: u32, h: u32, y: u16, cb: u16, cr: u16) -> VideoFrame {
		let pixel = Pixel::from_name("yuv420p10le").unwrap();
		let mut d = Vec::new();
		for _ in 0..w * h {
			d.extend_from_slice(&y.to_le_bytes());
		}
		for c in [cb, cr] {
			for _ in 0..(w / 2) * (h / 2) {
				d.extend_from_slice(&c.to_le_bytes());
			}
		}
		VideoFrame::from_packed(d, w, h, pixel, Keyframe::Key, None)
	}

	#[test]
	fn hdr_grey_becomes_sdr_grey_and_black_stays_black() {
		let mut t = Tonemap::new(Curve::Hable, Transfer::Pq);
		t.peak = 10.0; // 1000 nits
		let link = VideoLink::of(&frame(8, 4, 64, 512, 512));
		let out_link = t.configure(&link).unwrap();
		assert_eq!(out_link.pixel, Pixel::from_name("yuv420p").unwrap());
		let run = |t: &mut Tonemap, f: VideoFrame| {
			let mut o = Vec::new();
			t.filter(f, &mut o).unwrap();
			o.remove(0).data().to_vec()
		};
		// Black (Y 64 at 10 bits) → Y 16, neutral chroma.
		let black = run(&mut t, frame(8, 4, 64, 512, 512));
		assert!(black[..32].iter().all(|&v| v == 16));
		assert!(black[32..].iter().all(|&v| v == 128));
		// 1000-nit white is the peak: Hable maps it to 1.0 → Y 235.
		let code = (64.0 + pq_oetf(1000.0) * 876.0).round() as u16;
		let white = run(&mut t, frame(8, 4, code, 512, 512));
		assert!(white[..32].iter().all(|&v| v == 235), "{:?}", &white[..4]);
		assert!(white[32..].iter().all(|&v| (127..=129).contains(&v)));
		// Brighter input is brighter output (monotonic).
		let mut last = 0;
		for nits in [1.0, 10.0, 100.0, 300.0, 1000.0] {
			let code = (64.0 + pq_oetf(nits) * 876.0).round() as u16;
			let y = run(&mut t, frame(8, 4, code, 512, 512))[0];
			assert!(y >= last, "{nits}");
			last = y;
		}
	}

	#[test]
	fn options_parse() {
		let d = super::super::parse_chain("tonemap=mobius:param=0.5:desat=0:peak=12:t=hlg:format=yuv420p10le")
			.unwrap()
			.remove(0);
		let t = Tonemap::from_desc(&d).unwrap();
		assert_eq!(t.curve, Curve::Mobius);
		assert_eq!(t.transfer, Transfer::Hlg);
		assert_eq!(t.peak, 12.0);
		assert_eq!(t.out_pixel, Pixel::from_name("yuv420p10le"));
		let bad = super::super::parse_chain("tonemap=nope").unwrap().remove(0);
		assert!(Tonemap::from_desc(&bad).is_err());
	}
}
