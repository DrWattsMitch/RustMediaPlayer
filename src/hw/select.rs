//! Choosing between hardware and software decoding: FFmpeg's `-hwaccel`.
//!
//! `rmp` can't open hardware devices itself (the platform FFI lives in
//! `rmp-hwaccel`, which depends on `rmp`), so a caller hands the transcode
//! pipeline an [`HwDevices`] that opens them, and an [`HwAccel`] that says
//! how to use them. The `rmp` command-line tool passes
//! `rmp_hwaccel::devices`.

use std::fmt;
use std::sync::Arc;

use super::{HwBackend, HwDecoder, HwDevice, HwStreamConfig, ReadbackDecoder, open_first};
use crate::core::{Decoder, Stream};
use crate::message::{Message, Result};

/// The backends a user can name with `-hwaccel`, in the order
/// [`HwAccel::Auto`] tries them on platforms that have several.
pub const BACKENDS: [HwBackend; 5] = [
	HwBackend::VideoToolbox,
	HwBackend::Vaapi,
	HwBackend::D3d11va,
	HwBackend::MediaCodec,
	HwBackend::VulkanVideo,
];

impl HwBackend {
	/// The backend FFmpeg calls `name` (`videotoolbox`, `vaapi`, `d3d11va`,
	/// `mediacodec`, `vulkan`).
	pub fn from_name(name: &str) -> Option<Self> {
		BACKENDS.into_iter().find(|b| b.name() == name)
	}
}

/// `-hwaccel`: whether, and on what, video is decoded in hardware.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HwAccel {
	/// Software decoding only (`-hwaccel none`, FFmpeg's default too).
	#[default]
	None,
	/// The first device that takes the stream; software when none does
	/// (`-hwaccel auto`).
	Auto,
	/// This backend. Its device must open (an error otherwise, as in
	/// FFmpeg); a stream it can't decode falls back to software.
	Backend(HwBackend),
}

/// `-hwaccel` names FFmpeg has that RMP doesn't implement, for a clearer
/// error than "unknown".
const FFMPEG_ONLY: &[&str] =
	&["cuda", "nvdec", "cuvid", "qsv", "dxva2", "d3d12va", "vdpau", "drm", "opencl", "amf"];

impl HwAccel {
	/// Parses a `-hwaccel` value.
	pub fn parse(value: &str) -> std::result::Result<Self, String> {
		match value {
			"none" => Ok(HwAccel::None),
			"auto" => Ok(HwAccel::Auto),
			v => match HwBackend::from_name(v) {
				Some(HwBackend::VulkanVideo) => {
					Err("-hwaccel vulkan: RMP has no Vulkan Video backend yet".into())
				}
				Some(b) => Ok(HwAccel::Backend(b)),
				None => {
					let names = BACKENDS
						.iter()
						.filter(|b| **b != HwBackend::VulkanVideo)
						.map(|b| b.name())
						.collect::<Vec<_>>()
						.join(", ");
					let what = if FFMPEG_ONLY.contains(&v) { "not supported by RMP" } else { "unknown" };
					Err(format!("-hwaccel {v}: {what} (use none, auto, {names})"))
				}
			},
		}
	}
}

impl fmt::Display for HwAccel {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			HwAccel::None => f.write_str("none"),
			HwAccel::Auto => f.write_str("auto"),
			HwAccel::Backend(b) => b.fmt(f),
		}
	}
}

/// The devices this platform has, best first, and why others could not be
/// opened (`rmp_hwaccel::devices()`'s result).
pub type DeviceList = (Vec<Box<dyn HwDevice>>, Vec<String>);

/// Opens the hardware devices on demand. Empty by default: with no source,
/// `-hwaccel auto` decodes in software and a named backend is an error.
#[derive(Clone, Default)]
pub struct HwDevices(Option<Arc<dyn Fn() -> DeviceList + Send + Sync>>);

impl HwDevices {
	pub fn new(open: impl Fn() -> DeviceList + Send + Sync + 'static) -> Self {
		Self(Some(Arc::new(open)))
	}

	/// `true` when a device source was given.
	pub fn is_set(&self) -> bool {
		self.0.is_some()
	}

	/// Opens the devices now.
	pub fn open(&self) -> DeviceList {
		match &self.0 {
			Some(open) => open(),
			None => (Vec::new(), vec!["this program was built without hardware decoding".into()]),
		}
	}
}

impl fmt::Debug for HwDevices {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str(if self.is_set() { "HwDevices(..)" } else { "HwDevices(none)" })
	}
}

/// What [`choose`] picked for one stream.
pub enum HwChoice {
	/// Software decoding, as asked (`-hwaccel none`).
	Software,
	/// A hardware decoder.
	Hardware(Box<dyn HwDecoder>),
	/// Software decoding because no hardware decoder took the stream; the
	/// reason is for a warning.
	Fallback(String),
}

impl fmt::Debug for HwChoice {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			HwChoice::Software => f.write_str("Software"),
			HwChoice::Hardware(d) => write!(f, "Hardware({})", d.backend()),
			HwChoice::Fallback(why) => write!(f, "Fallback({why:?})"),
		}
	}
}

/// Picks a decoder for `stream` the way FFmpeg's `-hwaccel` does:
///
/// * `none`: software.
/// * `auto`: the first device that probes and opens; software (with the
///   reasons) when none does or none exists.
/// * a backend name: that backend's device must exist, or this fails (as
///   FFmpeg's "Device creation failed"). A stream it can't decode (codec,
///   profile, bit depth, size) falls back to software with the reason.
pub fn choose(accel: HwAccel, devices: &HwDevices, stream: &Stream) -> Result<HwChoice> {
	let wanted = match accel {
		HwAccel::None => return Ok(HwChoice::Software),
		HwAccel::Auto => None,
		HwAccel::Backend(b) => Some(b),
	};
	let (mut list, unavailable) = devices.open();
	if let Some(backend) = wanted {
		list.retain(|d| d.backend() == backend);
		if list.is_empty() {
			// Backends prefix their errors with their name; the others'
			// reasons would only confuse.
			let own: Vec<&str> =
				unavailable.iter().map(String::as_str).filter(|r| r.starts_with(backend.name())).collect();
			let why = if own.is_empty() {
				"not available on this platform or in this build".to_string()
			} else {
				own.join("; ")
			};
			return Err(Message::Unsupported(format!(
				"-hwaccel {backend}: no {backend} device could be opened ({why})"
			)));
		}
	}
	let config = match HwStreamConfig::from_stream(stream) {
		Ok(c) => c,
		Err(e) => return Ok(HwChoice::Fallback(reason(&e))),
	};
	Ok(match open_first(&list, &config) {
		Ok(decoder) => HwChoice::Hardware(decoder),
		Err(e) => {
			let mut why = reason(&e);
			if wanted.is_none() && !unavailable.is_empty() {
				why = format!("{why}; unavailable: {}", unavailable.join("; "));
			}
			HwChoice::Fallback(why)
		}
	})
}

fn reason(e: &Message) -> String {
	match e {
		Message::Unsupported(s) => s.clone(),
		e => e.to_string(),
	}
}

impl HwChoice {
	/// The decoder a software pipeline runs: the hardware one behind a
	/// [`ReadbackDecoder`], or `software()`.
	pub fn into_decoder(
		self,
		software: impl FnOnce() -> Result<Box<dyn Decoder>>,
	) -> Result<Box<dyn Decoder>> {
		match self {
			HwChoice::Hardware(d) => Ok(Box::new(ReadbackDecoder::new(d))),
			HwChoice::Software | HwChoice::Fallback(_) => software(),
		}
	}
}

#[cfg(test)]
mod tests {
	use std::sync::atomic::{AtomicUsize, Ordering};
	use std::sync::{Arc, Mutex};

	use super::*;
	use crate::core::traits::*;
	use crate::core::{CodecId, Frame, Packet, Resolver, State, VideoFrame};
	use crate::hw::{GpuFrame, GpuTexture, NativeSurface, SurfaceFormat};
	use crate::io::Input;
	use crate::transcode::{Options, transcode};

	fn fixture(path: &str) -> String {
		format!("{}/tests/fixtures/{}", env!("CARGO_MANIFEST_DIR"), path)
	}

	fn h264_stream() -> Stream {
		let input = Input::open(fixture("mp4/h264_cavlc_baseline.mp4")).unwrap();
		input.streams().iter().find(|s| s.parameters.codec.id == "h264").unwrap().clone()
	}

	/// A frame already in system memory, posing as a GPU surface.
	#[derive(Debug)]
	struct CpuTexture(VideoFrame);

	impl GpuTexture for CpuTexture {
		fn native(&self) -> NativeSurface {
			NativeSurface::Mock { id: 0 }
		}
		fn download(&self) -> Result<VideoFrame> {
			Ok(self.0.clone())
		}
	}

	/// A "hardware" decoder that runs the software one, counting frames.
	struct SoftDecoder {
		backend: HwBackend,
		inner: Box<dyn Decoder>,
		state: State,
		frames: Arc<AtomicUsize>,
	}

	impl SoftDecoder {
		fn wrap(&self, out: Vec<Frame>) -> Vec<GpuFrame> {
			out
				.into_iter()
				.filter_map(|f| match f {
					Frame::Video(v) => Some(v),
					_ => None,
				})
				.map(|v| {
					self.frames.fetch_add(1, Ordering::Relaxed);
					let (w, h, pts, key) = (v.width, v.height, v.pts, v.keyframe);
					GpuFrame::new(Arc::new(CpuTexture(v)), w, h, SurfaceFormat::Nv12, pts, key)
				})
				.collect()
		}
	}

	impl HwDecoder for SoftDecoder {
		fn backend(&self) -> HwBackend {
			self.backend
		}
		fn decode(&mut self, packet: &Packet) -> Result<Vec<GpuFrame>> {
			let out = self.inner.decode(&mut self.state, packet.clone())?.value;
			Ok(self.wrap(out))
		}
		fn flush(&mut self) -> Result<Vec<GpuFrame>> {
			let out = self.inner.flush(&mut self.state)?.value;
			Ok(self.wrap(out))
		}
		fn reset(&mut self) -> Result<()> {
			Ok(())
		}
	}

	struct FakeDevice {
		backend: HwBackend,
		accepts: bool,
		stream: Stream,
		frames: Arc<AtomicUsize>,
	}

	impl HwDevice for FakeDevice {
		fn backend(&self) -> HwBackend {
			self.backend
		}
		fn description(&self) -> String {
			format!("fake {}", self.backend)
		}
		fn probe(&self, _: &HwStreamConfig) -> Result<()> {
			if self.accepts { Ok(()) } else { Err(Message::Unsupported("profile refused".into())) }
		}
		fn open(&self, _: &HwStreamConfig) -> Result<Box<dyn HwDecoder>> {
			let inner = Resolver::new().decoder_for(&self.stream)?;
			let state = inner.create_state(&self.stream.parameters);
			Ok(Box::new(SoftDecoder { backend: self.backend, inner, state, frames: self.frames.clone() }))
		}
	}

	/// Devices `(backend, accepts)`, counting how often they are opened
	/// and how many frames their decoders return.
	fn fake(devices: &[(HwBackend, bool)]) -> (HwDevices, Arc<AtomicUsize>, Arc<AtomicUsize>) {
		let opened = Arc::new(AtomicUsize::new(0));
		let frames = Arc::new(AtomicUsize::new(0));
		let stream = Mutex::new(h264_stream());
		let spec = devices.to_vec();
		let (o, f) = (opened.clone(), frames.clone());
		let source = HwDevices::new(move || {
			o.fetch_add(1, Ordering::Relaxed);
			let stream = stream.lock().unwrap().clone();
			let list = spec
				.iter()
				.map(|&(backend, accepts)| {
					Box::new(FakeDevice { backend, accepts, stream: stream.clone(), frames: f.clone() })
						as Box<dyn HwDevice>
				})
				.collect();
			(list, vec!["vaapi: no /dev/dri/renderD* node".to_string()])
		});
		(source, opened, frames)
	}

	#[test]
	fn parses_ffmpeg_hwaccel_names() {
		assert_eq!(HwAccel::parse("none"), Ok(HwAccel::None));
		assert_eq!(HwAccel::parse("auto"), Ok(HwAccel::Auto));
		assert_eq!(HwAccel::parse("videotoolbox"), Ok(HwAccel::Backend(HwBackend::VideoToolbox)));
		assert_eq!(HwAccel::parse("vaapi"), Ok(HwAccel::Backend(HwBackend::Vaapi)));
		assert_eq!(HwAccel::parse("d3d11va"), Ok(HwAccel::Backend(HwBackend::D3d11va)));
		assert_eq!(HwAccel::parse("mediacodec"), Ok(HwAccel::Backend(HwBackend::MediaCodec)));
		assert!(HwAccel::parse("vulkan").unwrap_err().contains("no Vulkan Video backend"));
		assert!(HwAccel::parse("cuda").unwrap_err().contains("not supported by RMP"));
		assert!(HwAccel::parse("mock").unwrap_err().contains("unknown"));
		assert_eq!(HwAccel::default(), HwAccel::None);
		for b in BACKENDS {
			assert_eq!(HwBackend::from_name(b.name()), Some(b));
		}
	}

	#[test]
	fn none_never_opens_a_device() {
		let (devices, opened, _) = fake(&[(HwBackend::VideoToolbox, true)]);
		let choice = choose(HwAccel::None, &devices, &h264_stream()).unwrap();
		assert!(matches!(choice, HwChoice::Software));
		assert_eq!(opened.load(Ordering::Relaxed), 0);
	}

	#[test]
	fn auto_takes_the_first_device_that_accepts() {
		let (devices, _, _) = fake(&[(HwBackend::Vaapi, false), (HwBackend::VideoToolbox, true)]);
		match choose(HwAccel::Auto, &devices, &h264_stream()).unwrap() {
			HwChoice::Hardware(d) => assert_eq!(d.backend(), HwBackend::VideoToolbox),
			other => panic!("{other:?}"),
		}
	}

	#[test]
	fn auto_falls_back_with_every_reason() {
		let (devices, _, _) = fake(&[(HwBackend::VideoToolbox, false)]);
		match choose(HwAccel::Auto, &devices, &h264_stream()).unwrap() {
			HwChoice::Fallback(why) => {
				assert!(why.contains("videotoolbox: profile refused"), "{why}");
				assert!(why.contains("unavailable: vaapi"), "{why}");
			}
			other => panic!("{other:?}"),
		}
		// No device source at all (a library caller that didn't set one).
		let choice = choose(HwAccel::Auto, &HwDevices::default(), &h264_stream()).unwrap();
		assert!(matches!(choice, HwChoice::Fallback(why) if why.contains("without hardware decoding")));
	}

	#[test]
	fn auto_falls_back_for_codecs_no_backend_decodes() {
		let (devices, _, _) = fake(&[(HwBackend::VideoToolbox, true)]);
		let mut stream = h264_stream();
		stream.parameters.codec = CodecId::new("mpeg2video");
		let choice = choose(HwAccel::Auto, &devices, &stream).unwrap();
		assert!(matches!(choice, HwChoice::Fallback(why) if why.contains("mpeg2video")));
	}

	#[test]
	fn a_named_backend_must_exist() {
		let (devices, _, _) = fake(&[(HwBackend::VideoToolbox, true)]);
		let e = choose(HwAccel::Backend(HwBackend::Vaapi), &devices, &h264_stream()).unwrap_err();
		let e = e.to_string();
		assert!(e.contains("no vaapi device") && e.contains("renderD"), "{e}");
		let e = choose(HwAccel::Backend(HwBackend::D3d11va), &devices, &h264_stream()).unwrap_err();
		assert!(e.to_string().contains("not available on this platform"), "{e}");
	}

	#[test]
	fn a_named_backend_that_refuses_the_stream_falls_back() {
		let (devices, _, _) = fake(&[(HwBackend::VideoToolbox, false), (HwBackend::Vaapi, true)]);
		match choose(HwAccel::Backend(HwBackend::VideoToolbox), &devices, &h264_stream()).unwrap() {
			HwChoice::Fallback(why) => assert!(why.contains("profile refused"), "{why}"),
			other => panic!("{other:?}"),
		}
	}

	/// `-hwaccel` through the whole pipeline: the hardware decoder's frames
	/// are read back, filtered and encoded exactly as software ones.
	#[test]
	fn transcode_decodes_on_the_chosen_device() {
		let dir = tempfile::tempdir().unwrap();
		let input = fixture("mp4/h264_cavlc_baseline.mp4");
		let run = |name: &str, options: &Options| {
			let out = dir.path().join(name);
			let summary = transcode(&input, out.to_str().unwrap(), options).unwrap();
			(std::fs::read(&out).unwrap(), summary)
		};
		let (software, _) = run("sw.y4m", &Options::default());

		let (devices, _, frames) = fake(&[(HwBackend::VideoToolbox, true)]);
		let options = Options {
			hwaccel: HwAccel::Backend(HwBackend::VideoToolbox),
			hw_devices: devices,
			..Options::default()
		};
		let (hardware, summary) = run("hw.y4m", &options);
		assert!(frames.load(Ordering::Relaxed) > 0);
		assert!(hardware == software, "hardware readback differs from software decoding");
		assert!(summary.streams[0].ends_with("(decoded on videotoolbox)"), "{:?}", summary.streams);
		assert!(summary.warnings.is_empty());

		let (devices, _, frames) = fake(&[(HwBackend::VideoToolbox, false)]);
		let options = Options { hwaccel: HwAccel::Auto, hw_devices: devices, ..Options::default() };
		let (fallback, summary) = run("fallback.y4m", &options);
		assert_eq!(frames.load(Ordering::Relaxed), 0);
		assert!(fallback == software);
		assert!(summary.streams[0].ends_with("(decoded in software)"), "{:?}", summary.streams);
		assert_eq!(summary.warnings.len(), 1);
		assert!(
			summary.warnings[0].contains("-hwaccel auto: decoding in software"),
			"{:?}",
			summary.warnings
		);
	}

	#[test]
	fn options_parse_hwaccel() {
		let mut options = Options::default();
		assert!(Options::is_option("-hwaccel") && !Options::is_flag("-hwaccel"));
		options.apply("-hwaccel", Some("auto")).unwrap();
		assert_eq!(options.hwaccel, HwAccel::Auto);
		assert!(options.apply("-hwaccel", None).is_err());
		assert!(options.apply("-hwaccel", Some("qsv")).is_err());
	}
}
