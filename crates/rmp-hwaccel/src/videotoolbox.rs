//! VideoToolbox (macOS, iOS, tvOS): H.264, HEVC and AV1.
//!
//! FFmpeg: `videotoolbox.c`. VideoToolbox takes length-prefixed samples
//! and a format description built from the parameter sets (`avcC` /
//! `hvcC`, or SPS/PPS gathered in-band from Annex B streams), and returns
//! IOSurface-backed `CVPixelBuffer`s in decode order; [`ReorderQueue`]
//! puts them in display order by presentation time. Output is NV12
//! (`420v`), or `x420` (P010-like) for 10-bit streams, Metal-compatible:
//! [`MetalTextureCache`] wraps a frame as one `MTLTexture` per plane
//! without copying.

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_core_foundation::{
	CFBoolean, CFData, CFDictionary, CFNumber, CFRetained, CFString, CFType,
};
use objc2_core_media::{
	CMBlockBuffer, CMFormatDescription, CMSampleBuffer, CMTime, CMVideoFormatDescriptionCreate,
	CMVideoFormatDescriptionCreateFromH264ParameterSets,
	CMVideoFormatDescriptionCreateFromHEVCParameterSets, kCMBlockBufferAssureMemoryNowFlag,
	kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms, kCMVideoCodecType_AV1,
	kCMVideoCodecType_H264, kCMVideoCodecType_HEVC,
};
use objc2_core_video::{
	CVImageBuffer, CVMetalTexture, CVMetalTextureCache, CVMetalTextureGetTexture, CVPixelBuffer,
	CVPixelBufferGetBaseAddressOfPlane, CVPixelBufferGetBytesPerRowOfPlane, CVPixelBufferGetHeight,
	CVPixelBufferGetIOSurface, CVPixelBufferGetPixelFormatType, CVPixelBufferGetWidth,
	CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags, CVPixelBufferUnlockBaseAddress,
	kCVPixelBufferIOSurfacePropertiesKey, kCVPixelBufferMetalCompatibilityKey,
	kCVPixelBufferPixelFormatTypeKey, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
	kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
};
use objc2_metal::{MTLDevice, MTLPixelFormat, MTLTexture};
use objc2_video_toolbox::{
	VTDecodeFrameFlags, VTDecodeInfoFlags, VTDecompressionOutputCallbackRecord,
	VTDecompressionSession, VTIsHardwareDecodeSupported,
	kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder,
};
use rmp::core::{FrameBuffer, Keyframe, Packet, Pixel, PixelFormat, PlaneRef, Time, VideoFrame};
use rmp::hw::bitstream::{self, h264_kind, hevc_kind};
use rmp::hw::{
	GpuFrame, GpuTexture, HwBackend, HwCodec, HwDecoder, HwDevice, HwStreamConfig, NativeSurface,
	Packetization, ParameterSets, RawHandle, ReorderQueue, SurfaceFormat,
};
use rmp::{Message, Result};

fn unsupported(msg: impl Into<String>) -> Message {
	Message::Unsupported(msg.into())
}

fn check(what: &str, status: i32) -> Result<()> {
	if status == 0 {
		Ok(())
	} else {
		Err(Message::Unsupported(format!("videotoolbox {what}: OSStatus {status}")))
	}
}

fn codec_type(codec: HwCodec) -> Option<u32> {
	match codec {
		HwCodec::H264 => Some(kCMVideoCodecType_H264),
		HwCodec::Hevc => Some(kCMVideoCodecType_HEVC),
		HwCodec::Av1 => Some(kCMVideoCodecType_AV1),
		_ => None,
	}
}

/// VideoToolbox has no device to open: it is always there. Hardware
/// support is checked per codec with `VTIsHardwareDecodeSupported`.
#[derive(Debug, Clone, Default)]
pub struct VideoToolboxDevice;

impl VideoToolboxDevice {
	pub fn open() -> Result<Self> {
		Ok(Self)
	}
}

impl HwDevice for VideoToolboxDevice {
	fn backend(&self) -> HwBackend {
		HwBackend::VideoToolbox
	}

	fn description(&self) -> String {
		"VideoToolbox".into()
	}

	fn probe(&self, config: &HwStreamConfig) -> Result<()> {
		let ty = codec_type(config.codec)
			.ok_or_else(|| unsupported(format!("videotoolbox does not decode {}", config.codec.id())))?;
		// SAFETY: a plain query with a codec FourCC.
		if !unsafe { VTIsHardwareDecodeSupported(ty) } {
			return Err(unsupported(format!("no hardware {} decoder on this Mac", config.codec.id())));
		}
		if config.bit_depth > 10 {
			return Err(unsupported(format!("{}-bit video is not hardware decoded", config.bit_depth)));
		}
		if config.codec == HwCodec::Av1 && config.extradata.len() < 4 {
			return Err(unsupported("videotoolbox AV1 needs the av1C configuration record"));
		}
		Ok(())
	}

	fn open(&self, config: &HwStreamConfig) -> Result<Box<dyn HwDecoder>> {
		Ok(Box::new(VtDecoder::new(config)))
	}
}

/// Pictures handed over by the output callback.
#[derive(Default)]
struct Outbox {
	frames: Vec<(usize, CFRetained<CVPixelBuffer>)>,
	errors: Vec<i32>,
	dropped: usize,
}

/// What the callback needs; boxed so its address is stable.
struct CallbackContext {
	outbox: Mutex<Outbox>,
}

/// `VTDecompressionOutputCallback`.
unsafe extern "C-unwind" fn output_callback(
	refcon: *mut c_void,
	source_frame_refcon: *mut c_void,
	status: i32,
	info: VTDecodeInfoFlags,
	image: *mut CVImageBuffer,
	_pts: CMTime,
	_duration: CMTime,
) {
	// SAFETY: `refcon` is the `CallbackContext` the session was created
	// with; `Session` keeps it alive until the session is invalidated.
	let ctx = unsafe { &*(refcon as *const CallbackContext) };
	let Ok(mut out) = ctx.outbox.lock() else { return };
	if status != 0 {
		out.errors.push(status);
		return;
	}
	match NonNull::new(image) {
		// SAFETY: VideoToolbox passes a valid image buffer it owns for the
		// duration of the callback; retaining it keeps it.
		Some(image) => {
			out.frames.push((source_frame_refcon as usize, unsafe { CFRetained::retain(image) }))
		}
		None if info.contains(VTDecodeInfoFlags::FrameDropped) => out.dropped += 1,
		None => out.dropped += 1,
	}
}

struct Session {
	session: CFRetained<VTDecompressionSession>,
	format: CFRetained<CMFormatDescription>,
	/// Referenced by the session; dropped after it is invalidated.
	ctx: Box<CallbackContext>,
}

impl Drop for Session {
	fn drop(&mut self) {
		// SAFETY: finishes pending callbacks and detaches the callback, so
		// `ctx` may be freed after this.
		unsafe {
			self.session.wait_for_asynchronous_frames();
			self.session.invalidate();
		}
	}
}

// SAFETY: VTDecompressionSession and CMFormatDescription are thread-safe
// CoreFoundation objects; the session is only driven from `&mut VtDecoder`.
unsafe impl Send for Session {}

struct FrameInfo {
	pts: Option<Time>,
	keyframe: Keyframe,
}

/// An [`HwDecoder`] on a `VTDecompressionSession`.
pub struct VtDecoder {
	config: HwStreamConfig,
	sets: ParameterSets,
	session: Option<Session>,
	reorder: ReorderQueue<GpuFrame>,
	pending: HashMap<usize, FrameInfo>,
	next_id: usize,
	need_key: bool,
	/// A frame failed to decode: the next one out is flagged `corrupt`.
	damaged: bool,
}

impl VtDecoder {
	fn new(config: &HwStreamConfig) -> Self {
		let depth = config.reorder_depth.unwrap_or(4);
		Self {
			config: config.clone(),
			sets: config.parameter_sets.clone(),
			session: None,
			reorder: ReorderQueue::new(depth),
			pending: HashMap::new(),
			next_id: 1,
			need_key: true,
			damaged: false,
		}
	}

	fn format_description(&self) -> Result<CFRetained<CMFormatDescription>> {
		let mut out: *const CMFormatDescription = std::ptr::null();
		let out_ptr = NonNull::from(&mut out);
		let status = match self.config.codec {
			HwCodec::H264 | HwCodec::Hevc => {
				let sets: Vec<&[u8]> = if self.config.codec == HwCodec::Hevc {
					self
						.sets
						.vps
						.iter()
						.chain(&self.sets.sps)
						.chain(&self.sets.pps)
						.map(Vec::as_slice)
						.collect()
				} else {
					self.sets.sps.iter().chain(&self.sets.pps).map(Vec::as_slice).collect()
				};
				if self.sets.sps.is_empty() || self.sets.pps.is_empty() {
					return Err(Message::Codec("videotoolbox: no SPS/PPS yet"));
				}
				let mut ptrs: Vec<NonNull<u8>> = sets.iter().map(|s| NonNull::from(*s).cast()).collect();
				let mut sizes: Vec<usize> = sets.iter().map(|s| s.len()).collect();
				let ptrs_nn = NonNull::new(ptrs.as_mut_ptr()).expect("vec pointer");
				let sizes_nn = NonNull::new(sizes.as_mut_ptr()).expect("vec pointer");
				// SAFETY: `ptrs`/`sizes` describe `sets.len()` live byte
				// slices; CoreMedia copies them. Samples use 4-byte lengths.
				unsafe {
					if self.config.codec == HwCodec::H264 {
						CMVideoFormatDescriptionCreateFromH264ParameterSets(
							None,
							sets.len(),
							ptrs_nn,
							sizes_nn,
							4,
							out_ptr,
						)
					} else {
						CMVideoFormatDescriptionCreateFromHEVCParameterSets(
							None,
							sets.len(),
							ptrs_nn,
							sizes_nn,
							4,
							None,
							out_ptr,
						)
					}
				}
			}
			HwCodec::Av1 => {
				// av1C goes in the sample description's extension atoms.
				let av1c = CFData::from_bytes(&self.config.extradata);
				let key = CFString::from_str("av1C");
				let atoms = CFDictionary::<CFString, CFData>::from_slices(&[&key], &[&av1c]);
				// SAFETY: a valid CFString static from CoreMedia.
				let atoms_key = unsafe { kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms };
				let ext = CFDictionary::<CFString, CFType>::from_slices(&[atoms_key], &[atoms.as_ref()]);
				// SAFETY: plain arguments; `out` receives a +1 description.
				unsafe {
					CMVideoFormatDescriptionCreate(
						None,
						kCMVideoCodecType_AV1,
						self.config.width as i32,
						self.config.height as i32,
						Some(ext.as_opaque()),
						out_ptr,
					)
				}
			}
			_ => return Err(unsupported("videotoolbox: codec")),
		};
		check("CMVideoFormatDescriptionCreate", status)?;
		let ptr = NonNull::new(out as *mut CMFormatDescription)
			.ok_or(Message::Codec("videotoolbox: no format"))?;
		// SAFETY: a "Create" function returned it at +1.
		Ok(unsafe { CFRetained::from_raw(ptr) })
	}

	fn open_session(&mut self) -> Result<()> {
		let format = self.format_description()?;
		let pixel_format = if self.config.bit_depth > 8 {
			kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
		} else {
			kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
		};
		let pf = CFNumber::new_i32(pixel_format as i32);
		let iosurface = CFDictionary::<CFString, CFType>::empty();
		// SAFETY: CoreVideo's CFString constants.
		let (k_pf, k_io, k_metal) = unsafe {
			(
				kCVPixelBufferPixelFormatTypeKey,
				kCVPixelBufferIOSurfacePropertiesKey,
				kCVPixelBufferMetalCompatibilityKey,
			)
		};
		let attrs = CFDictionary::<CFString, CFType>::from_slices(
			&[k_pf, k_io, k_metal],
			&[pf.as_ref(), iosurface.as_ref(), CFBoolean::new(true).as_ref()],
		);
		// SAFETY: VideoToolbox's CFString constant.
		let k_hw = unsafe { kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder };
		let spec =
			CFDictionary::<CFString, CFType>::from_slices(&[k_hw], &[CFBoolean::new(true).as_ref()]);
		let ctx = Box::new(CallbackContext { outbox: Mutex::new(Outbox::default()) });
		let record = VTDecompressionOutputCallbackRecord {
			decompressionOutputCallback: Some(output_callback),
			decompressionOutputRefCon: &*ctx as *const CallbackContext as *mut c_void,
		};
		let mut session: *mut VTDecompressionSession = std::ptr::null_mut();
		// SAFETY: all objects are valid for the call; the callback refcon
		// (`ctx`) is kept alive in `Session` until it is invalidated.
		let status = unsafe {
			VTDecompressionSession::create(
				None,
				&format,
				Some(spec.as_opaque()),
				Some(attrs.as_opaque()),
				&record,
				NonNull::from(&mut session),
			)
		};
		check("VTDecompressionSessionCreate", status)?;
		let session = NonNull::new(session).ok_or(Message::Codec("videotoolbox: no session"))?;
		// SAFETY: "Create" returned the session at +1.
		let session = unsafe { CFRetained::from_raw(session) };
		self.session = Some(Session { session, format, ctx });
		Ok(())
	}

	/// Collects in-band parameter sets; reopens the session when they
	/// change (a new resolution or profile).
	fn update_parameter_sets(&mut self, nals: &[&[u8]], out: &mut Vec<GpuFrame>) -> Result<()> {
		if !matches!(self.config.codec, HwCodec::H264 | HwCodec::Hevc) {
			return Ok(());
		}
		let mut fresh = ParameterSets::default();
		bitstream::collect_parameter_sets(self.config.codec, nals, &mut fresh);
		if fresh.is_empty() {
			return Ok(());
		}
		let merged = ParameterSets {
			vps: if fresh.vps.is_empty() { self.sets.vps.clone() } else { fresh.vps },
			sps: if fresh.sps.is_empty() { self.sets.sps.clone() } else { fresh.sps },
			pps: if fresh.pps.is_empty() { self.sets.pps.clone() } else { fresh.pps },
		};
		if merged != self.sets {
			if let Some(sps) = merged.sps.first() {
				if self.config.codec == HwCodec::H264 {
					bitstream::describe_h264_sps(&mut self.config, sps);
				} else {
					bitstream::describe_hevc_sps(&mut self.config, sps);
				}
				self.reorder.set_depth(self.config.reorder_depth.unwrap_or(4));
			}
			self.sets = merged;
			if self.session.is_some() {
				out.extend(self.drain()?);
				self.session = None;
			}
		}
		Ok(())
	}

	/// The packet as VideoToolbox wants it: 4-byte NAL lengths, without
	/// parameter sets and delimiters (they are in the format description).
	fn sample(&self, nals: &[&[u8]], data: &[u8]) -> Vec<u8> {
		match self.config.codec {
			HwCodec::H264 => bitstream::length_prefixed(
				nals.iter().copied().filter(|n| {
					!matches!(
						bitstream::h264_nal_type(n),
						Some(h264_kind::SPS | h264_kind::PPS | h264_kind::AUD)
					)
				}),
				4,
			),
			HwCodec::Hevc => bitstream::length_prefixed(
				nals.iter().copied().filter(|n| {
					!matches!(
						bitstream::hevc_nal_type(n),
						Some(hevc_kind::VPS | hevc_kind::SPS | hevc_kind::PPS | hevc_kind::AUD)
					)
				}),
				4,
			),
			_ => data.to_vec(),
		}
	}

	/// Decodes one sample; returns VideoToolbox's status for the decode
	/// call itself (setup failures are errors).
	fn submit(&mut self, sample: &[u8], id: usize) -> Result<i32> {
		let session = self.session.as_ref().ok_or(Message::Codec("videotoolbox: no session"))?;
		let mut block: *mut CMBlockBuffer = std::ptr::null_mut();
		// SAFETY: asks CoreMedia to allocate `len` bytes (null memory block,
		// default allocators); `block` receives a +1 buffer.
		let status = unsafe {
			CMBlockBuffer::create_with_memory_block(
				None,
				std::ptr::null_mut(),
				sample.len(),
				None,
				std::ptr::null(),
				0,
				sample.len(),
				kCMBlockBufferAssureMemoryNowFlag,
				NonNull::from(&mut block),
			)
		};
		check("CMBlockBufferCreateWithMemoryBlock", status)?;
		// SAFETY: "Create" returned it at +1.
		let block = unsafe {
			CFRetained::from_raw(NonNull::new(block).ok_or(Message::Codec("videotoolbox: no block"))?)
		};
		let src = NonNull::new(sample.as_ptr() as *mut c_void)
			.ok_or(Message::Codec("videotoolbox: empty sample"))?;
		// SAFETY: copies `sample` into the buffer just allocated at that size.
		check("CMBlockBufferReplaceDataBytes", unsafe {
			CMBlockBuffer::replace_data_bytes(src, &block, 0, sample.len())
		})?;
		let size = sample.len();
		let mut buffer: *mut CMSampleBuffer = std::ptr::null_mut();
		// SAFETY: one sample of `size` bytes, no timing (frames are matched
		// by `id`); `buffer` receives a +1 sample buffer.
		let status = unsafe {
			CMSampleBuffer::create_ready(
				None,
				Some(&block),
				Some(&session.format),
				1,
				0,
				std::ptr::null(),
				1,
				&size,
				NonNull::from(&mut buffer),
			)
		};
		check("CMSampleBufferCreateReady", status)?;
		// SAFETY: "Create" returned it at +1.
		let buffer = unsafe {
			CFRetained::from_raw(NonNull::new(buffer).ok_or(Message::Codec("videotoolbox: no sample"))?)
		};
		let mut info = VTDecodeInfoFlags(0);
		// SAFETY: synchronous decode (no async flag): the callback has run
		// for this frame when the call returns. `id` travels as the frame
		// refcon and is never dereferenced.
		Ok(unsafe {
			session.session.decode_frame(&buffer, VTDecodeFrameFlags(0), id as *mut c_void, &mut info)
		})
	}

	fn collect(&mut self) -> Result<Vec<GpuFrame>> {
		let Some(session) = &self.session else { return Ok(Vec::new()) };
		let (frames, errors) = {
			let mut outbox =
				session.ctx.outbox.lock().map_err(|_| Message::Codec("videotoolbox: poisoned"))?;
			(std::mem::take(&mut outbox.frames), std::mem::take(&mut outbox.errors))
		};
		let corrupt = !errors.is_empty() || std::mem::take(&mut self.damaged);
		let mut out = Vec::new();
		for (id, image) in frames {
			let info =
				self.pending.remove(&id).unwrap_or(FrameInfo { pts: None, keyframe: Keyframe::NonKey });
			let width = CVPixelBufferGetWidth(&image) as u32;
			let height = CVPixelBufferGetHeight(&image) as u32;
			let format = if CVPixelBufferGetPixelFormatType(&image)
				== kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
			{
				SurfaceFormat::P010
			} else {
				SurfaceFormat::Nv12
			};
			let (w, h) = if self.config.width > 0 {
				(self.config.width.min(width), self.config.height.min(height))
			} else {
				(width, height)
			};
			let texture = VtTexture { image, width: w as usize, height: h as usize };
			let mut frame = GpuFrame::new(Arc::new(texture), w, h, format, info.pts, info.keyframe);
			frame.corrupt = corrupt;
			let key = info.pts.map_or(id as i64, |t| t.ticks() as i64);
			out.extend(self.reorder.push(key, frame));
		}
		// Frames VideoToolbox dropped never come back.
		if self.pending.len() > 64 {
			let mut ids: Vec<usize> = self.pending.keys().copied().collect();
			ids.sort_unstable();
			for id in &ids[..ids.len() - 64] {
				self.pending.remove(id);
			}
		}
		Ok(out)
	}

	fn drain(&mut self) -> Result<Vec<GpuFrame>> {
		if let Some(s) = &self.session {
			// SAFETY: plain calls on a live session.
			unsafe {
				s.session.finish_delayed_frames();
				s.session.wait_for_asynchronous_frames();
			}
		}
		let mut out = self.collect()?;
		out.extend(self.reorder.drain());
		Ok(out)
	}
}

fn is_random_access(codec: HwCodec, nals: &[&[u8]], packet: &Packet) -> bool {
	match codec {
		HwCodec::H264 => nals.iter().any(|n| bitstream::h264_nal_type(n) == Some(h264_kind::IDR)),
		HwCodec::Hevc => nals.iter().any(|n| {
			bitstream::hevc_nal_type(n)
				.is_some_and(|t| (hevc_kind::BLA_W_LP..=hevc_kind::CRA).contains(&t))
		}),
		_ => packet.keyframe,
	}
}

impl HwDecoder for VtDecoder {
	fn backend(&self) -> HwBackend {
		HwBackend::VideoToolbox
	}

	fn decode(&mut self, packet: &Packet) -> Result<Vec<GpuFrame>> {
		let mut out = Vec::new();
		let nals = match self.config.packetization {
			Packetization::AnnexB | Packetization::LengthPrefixed(_) => {
				bitstream::split_nals(&packet.data, self.config.packetization)
			}
			_ => Vec::new(),
		};
		self.update_parameter_sets(&nals, &mut out)?;
		let key = is_random_access(self.config.codec, &nals, packet);
		if self.need_key && !key {
			return Ok(out);
		}
		if self.session.is_none() {
			match self.open_session() {
				Ok(()) => {}
				// Parameter sets have not arrived yet (joined mid-stream).
				Err(Message::Codec(_)) => return Ok(out),
				Err(e) => return Err(e),
			}
		}
		self.need_key = false;
		let sample = self.sample(&nals, &packet.data);
		if sample.is_empty() {
			return Ok(out);
		}
		let id = self.next_id;
		self.next_id = self.next_id.wrapping_add(1).max(1);
		self.pending.insert(
			id,
			FrameInfo { pts: packet.pts, keyframe: if key { Keyframe::Key } else { Keyframe::NonKey } },
		);
		match self.submit(&sample, id)? {
			0 => {}
			// kVTVideoDecoderBadDataErr: a damaged frame; keep going.
			-12909 => {
				self.pending.remove(&id);
				self.damaged = true;
			}
			// kVTInvalidSessionErr (iOS after backgrounding, GPU reset):
			// start over at the next key frame.
			-12903 => {
				out.extend(self.drain().unwrap_or_default());
				self.session = None;
				self.need_key = true;
			}
			status => check("VTDecompressionSessionDecodeFrame", status)?,
		}
		out.extend(self.collect()?);
		Ok(out)
	}

	fn flush(&mut self) -> Result<Vec<GpuFrame>> {
		self.drain()
	}

	fn reset(&mut self) -> Result<()> {
		let _ = self.drain()?;
		self.pending.clear();
		self.reorder.clear();
		self.need_key = true;
		Ok(())
	}
}

/// A decoded `CVPixelBuffer`.
#[derive(Debug)]
pub struct VtTexture {
	image: CFRetained<CVPixelBuffer>,
	/// Visible size (the buffer may be padded to the coded size).
	width: usize,
	height: usize,
}

// SAFETY: CVPixelBuffer is a thread-safe CoreFoundation object; reads of
// its planes happen under CVPixelBufferLockBaseAddress.
unsafe impl Send for VtTexture {}
unsafe impl Sync for VtTexture {}

impl VtTexture {
	pub fn pixel_buffer(&self) -> &CVPixelBuffer {
		&self.image
	}
}

impl GpuTexture for VtTexture {
	fn native(&self) -> NativeSurface {
		let pixel_buffer =
			RawHandle::new(CFRetained::as_ptr(&self.image).as_ptr() as usize).expect("non-null");
		// The pixel buffer keeps its IOSurface alive, so the address stays
		// valid after this extra reference is released.
		let io_surface = CVPixelBufferGetIOSurface(Some(&self.image))
			.and_then(|s| RawHandle::new(CFRetained::as_ptr(&s).as_ptr() as usize));
		NativeSurface::CvPixelBuffer { pixel_buffer, io_surface }
	}

	fn download(&self) -> Result<VideoFrame> {
		let pb: &CVPixelBuffer = &self.image;
		// SAFETY: read-only lock; unlocked below on every path.
		check("CVPixelBufferLockBaseAddress", unsafe {
			CVPixelBufferLockBaseAddress(pb, CVPixelBufferLockFlags::ReadOnly)
		})?;
		let result = (|| {
			let (w, h) =
				(self.width.min(CVPixelBufferGetWidth(pb)), self.height.min(CVPixelBufferGetHeight(pb)));
			let plane = |i: usize, rows: usize| -> Result<(&[u8], usize)> {
				let base = CVPixelBufferGetBaseAddressOfPlane(pb, i);
				let stride = CVPixelBufferGetBytesPerRowOfPlane(pb, i);
				if base.is_null() {
					return Err(Message::Codec("videotoolbox: unmapped plane"));
				}
				// SAFETY: a locked plane is `stride * rows` readable bytes.
				Ok((unsafe { std::slice::from_raw_parts(base as *const u8, stride * rows) }, stride))
			};
			let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
			let (y, ys) = plane(0, h)?;
			let (uv, uvs) = plane(1, ch)?;
			let ten =
				CVPixelBufferGetPixelFormatType(pb) == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange;
			if !ten {
				let mut out = Vec::with_capacity(w * h + 2 * cw * ch);
				for r in 0..h {
					out.extend_from_slice(&y[r * ys..r * ys + w]);
				}
				for r in 0..ch {
					out.extend_from_slice(&uv[r * uvs..r * uvs + 2 * cw]);
				}
				let pixel = Pixel::new(PixelFormat::NV12, 8).expect("nv12");
				return Ok(VideoFrame::from_packed(out, w as u32, h as u32, pixel, Keyframe::Key, None));
			}
			// x420: 10 bits in the high bits of 16-bit samples.
			let sample =
				|b: &[u8], i: usize| (u16::from_le_bytes([b[2 * i], b[2 * i + 1]]) >> 6).to_le_bytes();
			let mut yp = Vec::with_capacity(2 * w * h);
			for r in 0..h {
				let row = &y[r * ys..];
				yp.extend((0..w).flat_map(|i| sample(row, i)));
			}
			let (mut u, mut v) = (Vec::with_capacity(2 * cw * ch), Vec::with_capacity(2 * cw * ch));
			for r in 0..ch {
				let row = &uv[r * uvs..];
				for i in 0..cw {
					u.extend(sample(row, 2 * i));
					v.extend(sample(row, 2 * i + 1));
				}
			}
			let planes: Option<Vec<PlaneRef>> = [
				PlaneRef::new(FrameBuffer::from_vec(yp), 0, 2 * w, 2 * w, h),
				PlaneRef::new(FrameBuffer::from_vec(u), 0, 2 * cw, 2 * cw, ch),
				PlaneRef::new(FrameBuffer::from_vec(v), 0, 2 * cw, 2 * cw, ch),
			]
			.into_iter()
			.collect();
			let pixel = Pixel::new(PixelFormat::YUV420, 10).expect("yuv420p10");
			Ok(VideoFrame::from_planes(
				planes.ok_or(Message::Codec("plane sizes"))?,
				w as u32,
				h as u32,
				pixel,
				Keyframe::Key,
				None,
			))
		})();
		// SAFETY: matches the lock above.
		unsafe { CVPixelBufferUnlockBaseAddress(pb, CVPixelBufferLockFlags::ReadOnly) };
		result
	}
}

/// Wraps VideoToolbox frames as Metal textures without copying
/// (`CVMetalTextureCache`).
pub struct MetalTextureCache {
	cache: CFRetained<CVMetalTextureCache>,
}

/// One frame as Metal textures: luma (`R8Unorm` / `R16Unorm`) and
/// interleaved chroma (`RG8Unorm` / `RG16Unorm`). Keeps the frame alive.
pub struct MetalFrame {
	pub luma: Retained<ProtocolObject<dyn MTLTexture>>,
	pub chroma: Retained<ProtocolObject<dyn MTLTexture>>,
	_textures: [CFRetained<CVMetalTexture>; 2],
	_frame: GpuFrame,
}

impl MetalTextureCache {
	pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self> {
		let mut cache: *mut CVMetalTextureCache = std::ptr::null_mut();
		// SAFETY: valid device; `cache` receives a +1 cache.
		let status =
			unsafe { CVMetalTextureCache::create(None, None, device, None, NonNull::from(&mut cache)) };
		check("CVMetalTextureCacheCreate", status)?;
		// SAFETY: "Create" returned it at +1.
		let cache = unsafe {
			CFRetained::from_raw(NonNull::new(cache).ok_or(Message::Codec("no texture cache"))?)
		};
		Ok(Self { cache })
	}

	/// The textures of a VideoToolbox frame.
	pub fn textures(&self, frame: &GpuFrame) -> Result<MetalFrame> {
		let NativeSurface::CvPixelBuffer { pixel_buffer, .. } = frame.native() else {
			return Err(unsupported("not a VideoToolbox frame"));
		};
		// SAFETY: the handle is the frame's CVPixelBuffer, alive while
		// `frame` is (and `MetalFrame` keeps a clone of it).
		let pb: &CVPixelBuffer = unsafe { &*(pixel_buffer.addr() as *const CVPixelBuffer) };
		let ten = frame.format == SurfaceFormat::P010;
		let (w, h) = (CVPixelBufferGetWidth(pb), CVPixelBufferGetHeight(pb));
		let make = |plane: usize,
		            format: MTLPixelFormat,
		            w: usize,
		            h: usize|
		 -> Result<CFRetained<CVMetalTexture>> {
			let mut tex: *mut CVMetalTexture = std::ptr::null_mut();
			// SAFETY: plane `plane` of a Metal-compatible pixel buffer.
			let status = unsafe {
				CVMetalTextureCache::create_texture_from_image(
					None,
					&self.cache,
					pb,
					None,
					format,
					w,
					h,
					plane,
					NonNull::from(&mut tex),
				)
			};
			check("CVMetalTextureCacheCreateTextureFromImage", status)?;
			// SAFETY: "Create" returned it at +1.
			Ok(unsafe { CFRetained::from_raw(NonNull::new(tex).ok_or(Message::Codec("no texture"))?) })
		};
		let (lf, cf) = if ten {
			(MTLPixelFormat::R16Unorm, MTLPixelFormat::RG16Unorm)
		} else {
			(MTLPixelFormat::R8Unorm, MTLPixelFormat::RG8Unorm)
		};
		let t0 = make(0, lf, w, h)?;
		let t1 = make(1, cf, w.div_ceil(2), h.div_ceil(2))?;
		let luma = CVMetalTextureGetTexture(&t0).ok_or(Message::Codec("no luma texture"))?;
		let chroma = CVMetalTextureGetTexture(&t1).ok_or(Message::Codec("no chroma texture"))?;
		Ok(MetalFrame { luma, chroma, _textures: [t0, t1], _frame: frame.clone() })
	}
}
