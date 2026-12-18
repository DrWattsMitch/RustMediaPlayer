//! Vulkan Video (Linux, BSD, Windows): H.264 through [`rmp::hw::h264`],
//! HEVC and AV1 through [`rmp::hw::hevc`] and [`rmp::hw::av1`].
//!
//! FFmpeg: `hwcontext_vulkan.c`, `vulkan_video.c`, `vulkan_decode.c`,
//! `vulkan_h264.c`, `vulkan_hevc.c`, `vulkan_av1.c`. Needs a Vulkan 1.3
//! driver with `VK_KHR_video_decode_queue` and the codec's extension
//! (`VK_KHR_video_decode_h264` / `_h265` / `_av1`).
//!
//! Pictures are decoded into the layers of one multi-planar image (NV12,
//! or P010-like `G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16`), which is both
//! the DPB and the output (`DPB_AND_OUTPUT_COINCIDE`; drivers that only
//! have distinct outputs are refused). A frame is a layer
//! ([`NativeSurface::VkImage`]); [`GpuFrame::download`] copies it out on a
//! transfer queue.
//!
//! Not done: VP9 (`VK_KHR_video_decode_vp9` is newer than `ash` 0.38), AV1
//! film grain (the output is grain-free: grain needs distinct output
//! images), interlaced H.264, decode status queries.
//!
//! [`GpuFrame::download`]: rmp::hw::GpuFrame::download

mod av1;
mod h264;
mod hevc;

use std::ffi::{CStr, c_void};
use std::sync::{Arc, Mutex};

use ash::vk;
use rmp::core::{FrameBuffer, Keyframe, Pixel, PixelFormat, PlaneRef, VideoFrame};
use rmp::hw::accel::AccelSequence;
use rmp::hw::{
	GpuTexture, HwBackend, HwCodec, HwDecoder, HwDevice, HwStreamConfig, NativeSurface, RawHandle,
	Slot, SurfaceFormat,
};
use rmp::{Message, Result};

fn unsupported(msg: impl Into<String>) -> Message {
	Message::Unsupported(msg.into())
}

fn vkerr(what: &'static str) -> impl Fn(vk::Result) -> Message {
	move |e| Message::Unsupported(format!("vulkan {what}: {e}"))
}

/// `Std*` structures from `vk_video/*.h`: plain C data (integers, enums,
/// bitfield units, pointers) for which all-zero is valid.
///
/// # Safety
/// Only for such `repr(C)` types.
unsafe trait Std: Sized {
	fn zeroed() -> Self {
		// SAFETY: the trait's contract.
		unsafe { std::mem::zeroed() }
	}
}

/// The bytes of a `Std` structure, for comparing parameter sets.
fn std_bytes<T>(v: &T) -> &[u8] {
	// SAFETY: `T` is plain C data; padding bytes come from `zeroed`.
	unsafe { std::slice::from_raw_parts(v as *const T as *const u8, std::mem::size_of::<T>()) }
}

/// The codecs this backend decodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Codec {
	H264,
	Hevc,
	Av1,
}

impl Codec {
	fn op(self) -> vk::VideoCodecOperationFlagsKHR {
		match self {
			Codec::H264 => vk::VideoCodecOperationFlagsKHR::DECODE_H264,
			Codec::Hevc => vk::VideoCodecOperationFlagsKHR::DECODE_H265,
			Codec::Av1 => vk::VideoCodecOperationFlagsKHR::DECODE_AV1,
		}
	}

	fn extension(self) -> &'static CStr {
		match self {
			Codec::H264 => ash::khr::video_decode_h264::NAME,
			Codec::Hevc => ash::khr::video_decode_h265::NAME,
			Codec::Av1 => ash::khr::video_decode_av1::NAME,
		}
	}

	fn of(codec: HwCodec) -> Option<Self> {
		match codec {
			HwCodec::H264 => Some(Codec::H264),
			HwCodec::Hevc => Some(Codec::Hevc),
			HwCodec::Av1 => Some(Codec::Av1),
			_ => None,
		}
	}
}

/// What a video session is created for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Profile {
	codec: Codec,
	/// H.264 `profile_idc`, HEVC `general_profile_idc`, AV1 `seq_profile`.
	idc: u32,
	bit_depth: u8,
}

impl Profile {
	/// Runs `f` with this profile's `VkVideoProfileInfoKHR` (its codec
	/// structure chained).
	fn with<R>(&self, f: impl FnOnce(&vk::VideoProfileInfoKHR<'_>) -> R) -> R {
		let depth = if self.bit_depth > 8 {
			vk::VideoComponentBitDepthFlagsKHR::TYPE_10
		} else {
			vk::VideoComponentBitDepthFlagsKHR::TYPE_8
		};
		let base = vk::VideoProfileInfoKHR::default()
			.video_codec_operation(self.codec.op())
			.chroma_subsampling(vk::VideoChromaSubsamplingFlagsKHR::TYPE_420)
			.luma_bit_depth(depth)
			.chroma_bit_depth(depth);
		match self.codec {
			Codec::H264 => {
				let mut h = vk::VideoDecodeH264ProfileInfoKHR::default()
					.std_profile_idc(self.idc)
					.picture_layout(vk::VideoDecodeH264PictureLayoutFlagsKHR::PROGRESSIVE);
				f(&base.push_next(&mut h))
			}
			Codec::Hevc => {
				let mut h = vk::VideoDecodeH265ProfileInfoKHR::default().std_profile_idc(self.idc);
				f(&base.push_next(&mut h))
			}
			Codec::Av1 => {
				// Film grain needs distinct output images; not used.
				let mut a = vk::VideoDecodeAV1ProfileInfoKHR::default()
					.std_profile(self.idc)
					.film_grain_support(false);
				f(&base.push_next(&mut a))
			}
		}
	}
}

/// The capabilities of a profile that matter here.
#[derive(Debug, Clone, Copy)]
struct Caps {
	size_alignment: u64,
	granularity: vk::Extent2D,
	max_extent: vk::Extent2D,
	min_extent: vk::Extent2D,
	max_dpb_slots: u32,
	max_active_refs: u32,
	header: vk::ExtensionProperties,
	format: vk::Format,
	image_flags: vk::ImageCreateFlags,
	tiling: vk::ImageTiling,
	usage: vk::ImageUsageFlags,
}

/// The Vulkan instance, device and queues.
struct Device {
	_entry: ash::Entry,
	instance: ash::Instance,
	physical: vk::PhysicalDevice,
	device: ash::Device,
	vq_instance: ash::khr::video_queue::Instance,
	vq: ash::khr::video_queue::Device,
	vdq: ash::khr::video_decode_queue::Device,
	decode_family: u32,
	decode_queue: vk::Queue,
	codecs: Vec<Codec>,
	transfer_family: u32,
	transfer_queue: vk::Queue,
	memory: vk::PhysicalDeviceMemoryProperties,
	name: String,
	/// Serializes queue submissions (queues are externally synchronized)
	/// and readbacks.
	queues: Mutex<()>,
}

// SAFETY: Vulkan handles may be used from any thread; the queues, which
// must be externally synchronized, are only used under `queues`.
unsafe impl Send for Device {}
unsafe impl Sync for Device {}

impl Drop for Device {
	fn drop(&mut self) {
		// SAFETY: every session, image and buffer holds an `Arc<Device>`,
		// so nothing made on the device is left when this runs.
		unsafe {
			let _ = self.device.device_wait_idle();
			self.device.destroy_device(None);
			self.instance.destroy_instance(None);
		}
	}
}

impl Device {
	fn open() -> std::result::Result<Self, String> {
		// SAFETY: loads the system's Vulkan loader.
		let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("no Vulkan loader: {e}"))?;
		let app = vk::ApplicationInfo::default()
			.application_name(c"rmp")
			.engine_name(c"rmp")
			.api_version(vk::API_VERSION_1_3);
		// SAFETY: valid create info.
		let instance = unsafe {
			entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)
		}
		.map_err(|e| format!("vkCreateInstance: {e}"))?;
		match Self::pick(&entry, &instance) {
			Ok(parts) => Ok(Self::create(entry, instance, parts)?),
			Err(e) => {
				// SAFETY: nothing else was made on the instance.
				unsafe { instance.destroy_instance(None) };
				Err(e)
			}
		}
	}

	/// The first device with Vulkan 1.3, a decode queue and at least one
	/// codec this backend drives.
	#[allow(clippy::type_complexity)]
	fn pick(
		entry: &ash::Entry,
		instance: &ash::Instance,
	) -> std::result::Result<(vk::PhysicalDevice, u32, u32, Vec<Codec>, Vec<&'static CStr>), String>
	{
		let _ = entry;
		// SAFETY: plain queries on a live instance.
		let devices = unsafe { instance.enumerate_physical_devices() }.map_err(|e| e.to_string())?;
		let mut why = Vec::new();
		for pd in devices {
			// SAFETY: as above.
			let props = unsafe { instance.get_physical_device_properties(pd) };
			let name =
				props.device_name_as_c_str().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
			if props.api_version < vk::API_VERSION_1_3 {
				why.push(format!("{name}: Vulkan 1.3 needed"));
				continue;
			}
			// SAFETY: as above.
			let exts = unsafe { instance.enumerate_device_extension_properties(pd) }.unwrap_or_default();
			let has = |n: &CStr| exts.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
			if !has(ash::khr::video_queue::NAME) || !has(ash::khr::video_decode_queue::NAME) {
				why.push(format!("{name}: no VK_KHR_video_decode_queue"));
				continue;
			}
			// SAFETY: as above; `video` outlives the query.
			let n = unsafe { instance.get_physical_device_queue_family_properties2_len(pd) };
			let mut video = vec![vk::QueueFamilyVideoPropertiesKHR::default(); n];
			let mut families: Vec<vk::QueueFamilyProperties2> =
				video.iter_mut().map(|v| vk::QueueFamilyProperties2::default().push_next(v)).collect();
			unsafe { instance.get_physical_device_queue_family_properties2(pd, &mut families) };
			let flags: Vec<vk::QueueFlags> =
				families.iter().map(|f| f.queue_family_properties.queue_flags).collect();
			drop(families);
			let mut best: Option<(u32, Vec<Codec>)> = None;
			for (i, (f, v)) in flags.iter().zip(&video).enumerate() {
				if !f.contains(vk::QueueFlags::VIDEO_DECODE_KHR) {
					continue;
				}
				let codecs: Vec<Codec> = [Codec::H264, Codec::Hevc, Codec::Av1]
					.into_iter()
					.filter(|c| v.video_codec_operations.contains(c.op()) && has(c.extension()))
					.collect();
				if best.as_ref().is_none_or(|(_, b)| codecs.len() > b.len()) {
					best = Some((i as u32, codecs));
				}
			}
			let Some((decode, codecs)) = best.filter(|(_, c)| !c.is_empty()) else {
				why.push(format!("{name}: no H.264/HEVC/AV1 decode queue"));
				continue;
			};
			let transfer = flags
				.iter()
				.position(|f| f.intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE))
				.or_else(|| flags.iter().position(|f| f.contains(vk::QueueFlags::TRANSFER)))
				.unwrap_or(decode as usize) as u32;
			let mut ext = vec![ash::khr::video_queue::NAME, ash::khr::video_decode_queue::NAME];
			ext.extend(codecs.iter().map(|c| c.extension()));
			return Ok((pd, decode, transfer, codecs, ext));
		}
		if why.is_empty() {
			why.push("no Vulkan device".into());
		}
		Err(why.join("; "))
	}

	#[allow(clippy::type_complexity)]
	fn create(
		entry: ash::Entry,
		instance: ash::Instance,
		(physical, decode_family, transfer_family, codecs, extensions): (
			vk::PhysicalDevice,
			u32,
			u32,
			Vec<Codec>,
			Vec<&'static CStr>,
		),
	) -> std::result::Result<Self, String> {
		let priority = [1.0f32];
		let mut queues = vec![
			vk::DeviceQueueCreateInfo::default()
				.queue_family_index(decode_family)
				.queue_priorities(&priority),
		];
		if transfer_family != decode_family {
			queues.push(
				vk::DeviceQueueCreateInfo::default()
					.queue_family_index(transfer_family)
					.queue_priorities(&priority),
			);
		}
		let names: Vec<*const i8> = extensions.iter().map(|e| e.as_ptr()).collect();
		let mut v13 = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true);
		let info = vk::DeviceCreateInfo::default()
			.queue_create_infos(&queues)
			.enabled_extension_names(&names)
			.push_next(&mut v13);
		// SAFETY: the queue families and extensions were checked in `pick`.
		let device = match unsafe { instance.create_device(physical, &info, None) } {
			Ok(d) => d,
			Err(e) => {
				// SAFETY: nothing else was made on the instance.
				unsafe { instance.destroy_instance(None) };
				return Err(format!("vkCreateDevice: {e}"));
			}
		};
		// SAFETY: queues created above; plain queries.
		let (decode_queue, transfer_queue, memory, props) = unsafe {
			(
				device.get_device_queue(decode_family, 0),
				device.get_device_queue(transfer_family, 0),
				instance.get_physical_device_memory_properties(physical),
				instance.get_physical_device_properties(physical),
			)
		};
		let name =
			props.device_name_as_c_str().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
		Ok(Self {
			vq_instance: ash::khr::video_queue::Instance::new(&entry, &instance),
			vq: ash::khr::video_queue::Device::new(&instance, &device),
			vdq: ash::khr::video_decode_queue::Device::new(&instance, &device),
			_entry: entry,
			instance,
			physical,
			device,
			decode_family,
			decode_queue,
			codecs,
			transfer_family,
			transfer_queue,
			memory,
			name,
			queues: Mutex::new(()),
		})
	}

	fn memory_type(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
		(0..self.memory.memory_type_count).find(|&i| {
			bits & (1 << i) != 0 && self.memory.memory_types[i as usize].property_flags.contains(want)
		})
	}

	fn allocate(
		&self,
		req: vk::MemoryRequirements,
		want: vk::MemoryPropertyFlags,
	) -> Result<vk::DeviceMemory> {
		let ty = self
			.memory_type(req.memory_type_bits, want)
			.or_else(|| self.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::empty()))
			.ok_or_else(|| unsupported("vulkan: no suitable memory type"))?;
		let info = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
		// SAFETY: valid allocate info.
		unsafe { self.device.allocate_memory(&info, None) }.map_err(vkerr("vkAllocateMemory"))
	}

	/// The capabilities and DPB/output format of `profile`.
	fn caps(&self, profile: &Profile) -> Result<Caps> {
		if !self.codecs.contains(&profile.codec) {
			return Err(unsupported(format!("the Vulkan device has no {:?} decode", profile.codec)));
		}
		profile.with(|p| {
			let mut decode = vk::VideoDecodeCapabilitiesKHR::default();
			let mut h264 = vk::VideoDecodeH264CapabilitiesKHR::default();
			let mut h265 = vk::VideoDecodeH265CapabilitiesKHR::default();
			let mut av1 = vk::VideoDecodeAV1CapabilitiesKHR::default();
			let mut caps = vk::VideoCapabilitiesKHR::default().push_next(&mut decode);
			caps = match profile.codec {
				Codec::H264 => caps.push_next(&mut h264),
				Codec::Hevc => caps.push_next(&mut h265),
				Codec::Av1 => caps.push_next(&mut av1),
			};
			// SAFETY: valid profile and output chain.
			unsafe {
				(self.vq_instance.fp().get_physical_device_video_capabilities_khr)(
					self.physical,
					p,
					&mut caps,
				)
			}
			.result()
			.map_err(vkerr("vkGetPhysicalDeviceVideoCapabilitiesKHR"))?;
			let caps = Caps {
				size_alignment: caps.min_bitstream_buffer_size_alignment.max(1),
				granularity: caps.picture_access_granularity,
				max_extent: caps.max_coded_extent,
				min_extent: caps.min_coded_extent,
				max_dpb_slots: caps.max_dpb_slots,
				max_active_refs: caps.max_active_reference_pictures,
				header: caps.std_header_version,
				format: vk::Format::UNDEFINED,
				image_flags: vk::ImageCreateFlags::empty(),
				tiling: vk::ImageTiling::OPTIMAL,
				usage: vk::ImageUsageFlags::empty(),
			};
			if !decode.flags.contains(vk::VideoDecodeCapabilityFlagsKHR::DPB_AND_OUTPUT_COINCIDE) {
				return Err(unsupported("the Vulkan driver has no DPB-and-output-coincide decode mode"));
			}
			self.format(p, profile.bit_depth, caps)
		})
	}

	fn format(&self, p: &vk::VideoProfileInfoKHR<'_>, bit_depth: u8, mut caps: Caps) -> Result<Caps> {
		let profiles = [*p];
		let mut list = vk::VideoProfileListInfoKHR::default().profiles(&profiles);
		let usage =
			vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR | vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR;
		let info =
			vk::PhysicalDeviceVideoFormatInfoKHR::default().image_usage(usage).push_next(&mut list);
		let get = self.vq_instance.fp().get_physical_device_video_format_properties_khr;
		let mut n = 0;
		// SAFETY: count query, then a buffer of `n` entries.
		unsafe { get(self.physical, &info, &mut n, std::ptr::null_mut()) }
			.result()
			.map_err(vkerr("vkGetPhysicalDeviceVideoFormatPropertiesKHR"))?;
		let mut props = vec![vk::VideoFormatPropertiesKHR::default(); n as usize];
		unsafe { get(self.physical, &info, &mut n, props.as_mut_ptr()) }
			.result()
			.map_err(vkerr("vkGetPhysicalDeviceVideoFormatPropertiesKHR"))?;
		let want = if bit_depth > 8 {
			vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
		} else {
			vk::Format::G8_B8R8_2PLANE_420_UNORM
		};
		let f = props
			.iter()
			.take(n as usize)
			.find(|f| f.format == want)
			.ok_or_else(|| unsupported(format!("the Vulkan driver has no {want:?} decode surfaces")))?;
		caps.format = f.format;
		caps.image_flags = f.image_create_flags;
		caps.tiling = f.image_tiling;
		caps.usage = f.image_usage_flags;
		Ok(caps)
	}
}

/// A Vulkan Video device.
#[derive(Clone)]
pub struct VulkanDevice {
	device: Arc<Device>,
}

impl VulkanDevice {
	/// The first Vulkan 1.3 device with a video decode queue.
	pub fn open() -> Result<Self> {
		Device::open()
			.map(|d| Self { device: Arc::new(d) })
			.map_err(|e| unsupported(format!("vulkan: {e}")))
	}

	fn check(&self, profile: Profile, w: u32, h: u32, surfaces: usize) -> Result<Caps> {
		let caps = self.device.caps(&profile)?;
		if w > caps.max_extent.width || h > caps.max_extent.height {
			return Err(unsupported(format!(
				"{w}x{h} is larger than the Vulkan decoder's {}x{}",
				caps.max_extent.width, caps.max_extent.height
			)));
		}
		if surfaces as u32 > caps.max_dpb_slots {
			return Err(unsupported(format!(
				"the stream needs {surfaces} DPB slots; the Vulkan decoder has {}",
				caps.max_dpb_slots
			)));
		}
		Ok(caps)
	}

	fn check_sequence(&self, seq: &AccelSequence) -> Result<(Profile, Caps)> {
		let codec = Codec::of(seq.codec)
			.ok_or_else(|| unsupported(format!("vulkan: no {} decode", seq.codec.id())))?;
		if seq.chroma != rmp::hw::ChromaFormat::Yuv420 || seq.bit_depth > 10 {
			return Err(unsupported(format!(
				"vulkan decodes 4:2:0 at 8 or 10 bits ({})",
				seq.codec.id()
			)));
		}
		let idc = match (codec, seq.profile, seq.bit_depth) {
			(Codec::Hevc, 1 | 3, 8) => 1,
			(Codec::Hevc, 2, _) => 2,
			(Codec::Hevc, p, d) => {
				return Err(unsupported(format!("vulkan: hevc profile {p} at {d} bits")));
			}
			(_, p, _) => p,
		};
		let profile = Profile { codec, idc, bit_depth: seq.bit_depth };
		let caps = self.check(profile, seq.coded_width, seq.coded_height, seq.surfaces.min(1))?;
		Ok((profile, caps))
	}
}

impl HwDevice for VulkanDevice {
	fn backend(&self) -> HwBackend {
		HwBackend::VulkanVideo
	}

	fn description(&self) -> String {
		let codecs: Vec<String> = self.device.codecs.iter().map(|c| format!("{c:?}")).collect();
		format!("Vulkan Video / {} ({})", self.device.name, codecs.join(", "))
	}

	fn probe(&self, config: &HwStreamConfig) -> Result<()> {
		let probe_seq = |seq: &AccelSequence| self.check_sequence(seq).map(|_| ());
		match config.codec {
			HwCodec::H264 => match rmp::hw::h264::config_sps(config) {
				Some(sps) => {
					rmp::hw::h264::probe_sps(&sps)?;
					h264::probe(self, &sps)
				}
				None if self.device.codecs.contains(&Codec::H264) => Ok(()),
				None => Err(unsupported("the Vulkan device has no H.264 decode")),
			},
			HwCodec::Hevc => rmp::hw::hevc::probe_config(config, probe_seq),
			HwCodec::Av1 => {
				rmp::hw::av1::probe_config(config)?;
				if self.device.codecs.contains(&Codec::Av1) {
					Ok(())
				} else {
					Err(unsupported("the Vulkan device has no AV1 decode"))
				}
			}
			c => Err(unsupported(format!("the vulkan backend does not decode {}", c.id()))),
		}
	}

	fn open(&self, config: &HwStreamConfig) -> Result<Box<dyn HwDecoder>> {
		Ok(match config.codec {
			HwCodec::H264 => {
				Box::new(rmp::hw::h264::H264AccelDecoder::new(h264::VkH264::new(self.clone()), config)?)
			}
			HwCodec::Hevc => {
				Box::new(rmp::hw::hevc::HevcAccelDecoder::new(VkAccel::new(self.clone()), config)?)
			}
			HwCodec::Av1 => {
				Box::new(rmp::hw::av1::Av1AccelDecoder::new(VkAccel::new(self.clone()), config)?)
			}
			c => return Err(unsupported(format!("the vulkan backend does not decode {}", c.id()))),
		})
	}
}

/// The DPB/output image: one layer per surface.
struct Images {
	device: Arc<Device>,
	image: vk::Image,
	memory: vk::DeviceMemory,
	views: Vec<vk::ImageView>,
	format: vk::Format,
	surface_format: SurfaceFormat,
	/// Coded size of every layer.
	extent: vk::Extent2D,
	/// Current layout of each layer.
	layouts: Mutex<Vec<vk::ImageLayout>>,
	/// Visible area of the sequence.
	crop: [u32; 4],
	/// The image allows transfer reads (readback).
	transfer: bool,
}

impl Drop for Images {
	fn drop(&mut self) {
		let d = &self.device.device;
		// SAFETY: the last owner; no decode or readback uses the image
		// (sessions wait for their work before dropping their `Arc`).
		unsafe {
			for &v in &self.views {
				d.destroy_image_view(v, None);
			}
			d.destroy_image(self.image, None);
			d.free_memory(self.memory, None);
		}
	}
}

/// A command buffer, its fence and its bitstream buffer.
struct Ctx {
	cmd: vk::CommandBuffer,
	fence: vk::Fence,
	buffer: vk::Buffer,
	memory: vk::DeviceMemory,
	mapped: *mut u8,
	size: u64,
	/// The submission this context last carried (0: none).
	serial: u64,
}

const RING: usize = 4;

/// One codec's reference: its DPB slot and its codec slot info
/// (`VkVideoDecode*DpbSlotInfoKHR`, chained to its
/// `VkVideoReferenceSlotInfoKHR`).
struct RefSlot {
	slot: u32,
	info: *const c_void,
}

/// A video session with its images and command contexts.
struct Session {
	device: Arc<Device>,
	profile: Profile,
	caps: Caps,
	session: vk::VideoSessionKHR,
	session_memory: Vec<vk::DeviceMemory>,
	params: Option<(Vec<u8>, vk::VideoSessionParametersKHR)>,
	images: Arc<Images>,
	pool: vk::CommandPool,
	ring: Vec<Ctx>,
	next_serial: u64,
	/// The submission that last wrote each slot.
	slot_serial: Vec<u64>,
	reset: bool,
}

// SAFETY: the mapped pointers are only used by the owning session.
unsafe impl Send for Session {}

impl Session {
	fn new(
		device: &Arc<Device>,
		profile: Profile,
		caps: Caps,
		(w, h): (u32, u32),
		surfaces: usize,
		crop: [u32; 4],
	) -> Result<Self> {
		let d = &device.device;
		let gran = |v: u32, g: u32| v.next_multiple_of(g.max(1));
		let extent = vk::Extent2D {
			width: gran(w, caps.granularity.width).max(caps.min_extent.width),
			height: gran(h, caps.granularity.height).max(caps.min_extent.height),
		};
		let (session, session_memory) = profile.with(|p| -> Result<_> {
			let info = vk::VideoSessionCreateInfoKHR::default()
				.queue_family_index(device.decode_family)
				.video_profile(p)
				.picture_format(caps.format)
				.max_coded_extent(extent)
				.reference_picture_format(caps.format)
				.max_dpb_slots(surfaces as u32)
				.max_active_reference_pictures(caps.max_active_refs.min(surfaces as u32))
				.std_header_version(&caps.header);
			let mut session = vk::VideoSessionKHR::null();
			// SAFETY: valid create info (profile checked by `caps`).
			unsafe {
				(device.vq.fp().create_video_session_khr)(d.handle(), &info, std::ptr::null(), &mut session)
			}
			.result()
			.map_err(vkerr("vkCreateVideoSessionKHR"))?;
			let memory = Self::bind_session_memory(device, session).inspect_err(|_| {
				// SAFETY: just created, unused.
				unsafe {
					(device.vq.fp().destroy_video_session_khr)(d.handle(), session, std::ptr::null())
				};
			})?;
			Ok((session, memory))
		})?;
		let images = match Self::images(device, &profile, &caps, extent, surfaces, crop) {
			Ok(i) => i,
			Err(e) => {
				Self::destroy_session(device, session, &session_memory);
				return Err(e);
			}
		};
		let pool_info = vk::CommandPoolCreateInfo::default()
			.queue_family_index(device.decode_family)
			.flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
		// SAFETY: valid create infos; everything is destroyed in `Drop`.
		let pool =
			unsafe { d.create_command_pool(&pool_info, None) }.map_err(vkerr("vkCreateCommandPool"))?;
		let cmds = unsafe {
			d.allocate_command_buffers(
				&vk::CommandBufferAllocateInfo::default()
					.command_pool(pool)
					.command_buffer_count(RING as u32),
			)
		}
		.map_err(vkerr("vkAllocateCommandBuffers"))?;
		let mut ring = Vec::with_capacity(RING);
		for cmd in cmds {
			let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }
				.map_err(vkerr("vkCreateFence"))?;
			ring.push(Ctx {
				cmd,
				fence,
				buffer: vk::Buffer::null(),
				memory: vk::DeviceMemory::null(),
				mapped: std::ptr::null_mut(),
				size: 0,
				serial: 0,
			});
		}
		Ok(Self {
			device: device.clone(),
			profile,
			caps,
			session,
			session_memory,
			params: None,
			images: Arc::new(images),
			pool,
			ring,
			next_serial: 1,
			slot_serial: vec![0; surfaces],
			reset: false,
		})
	}

	fn bind_session_memory(
		device: &Device,
		session: vk::VideoSessionKHR,
	) -> Result<Vec<vk::DeviceMemory>> {
		let d = device.device.handle();
		let get = device.vq.fp().get_video_session_memory_requirements_khr;
		let mut n = 0;
		// SAFETY: count, then fill.
		unsafe { get(d, session, &mut n, std::ptr::null_mut()) }
			.result()
			.map_err(vkerr("vkGetVideoSessionMemoryRequirementsKHR"))?;
		let mut reqs = vec![vk::VideoSessionMemoryRequirementsKHR::default(); n as usize];
		unsafe { get(d, session, &mut n, reqs.as_mut_ptr()) }
			.result()
			.map_err(vkerr("vkGetVideoSessionMemoryRequirementsKHR"))?;
		let mut memory = Vec::new();
		let mut binds = Vec::new();
		for r in reqs.iter().take(n as usize) {
			let m = match device.allocate(r.memory_requirements, vk::MemoryPropertyFlags::DEVICE_LOCAL) {
				Ok(m) => m,
				Err(e) => {
					for m in memory {
						// SAFETY: allocated above, unbound.
						unsafe { device.device.free_memory(m, None) };
					}
					return Err(e);
				}
			};
			memory.push(m);
			binds.push(
				vk::BindVideoSessionMemoryInfoKHR::default()
					.memory_bind_index(r.memory_bind_index)
					.memory(m)
					.memory_size(r.memory_requirements.size),
			);
		}
		// SAFETY: each allocation matches its requirement.
		unsafe {
			(device.vq.fp().bind_video_session_memory_khr)(d, session, binds.len() as u32, binds.as_ptr())
		}
		.result()
		.map_err(vkerr("vkBindVideoSessionMemoryKHR"))?;
		Ok(memory)
	}

	fn destroy_session(device: &Device, session: vk::VideoSessionKHR, memory: &[vk::DeviceMemory]) {
		// SAFETY: no command buffer uses the session any more.
		unsafe {
			(device.vq.fp().destroy_video_session_khr)(device.device.handle(), session, std::ptr::null());
			for &m in memory {
				device.device.free_memory(m, None);
			}
		}
	}

	fn images(
		device: &Arc<Device>,
		profile: &Profile,
		caps: &Caps,
		extent: vk::Extent2D,
		layers: usize,
		crop: [u32; 4],
	) -> Result<Images> {
		let d = &device.device;
		let transfer = caps.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC);
		let mut usage =
			vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR | vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR;
		if transfer {
			usage |= vk::ImageUsageFlags::TRANSFER_SRC;
		}
		if caps.usage.contains(vk::ImageUsageFlags::SAMPLED) {
			usage |= vk::ImageUsageFlags::SAMPLED;
		}
		let families = [device.decode_family, device.transfer_family];
		let (image, memory) = profile.with(|p| -> Result<_> {
			let profiles = [*p];
			let mut list = vk::VideoProfileListInfoKHR::default().profiles(&profiles);
			let mut info = vk::ImageCreateInfo::default()
				.flags(caps.image_flags)
				.image_type(vk::ImageType::TYPE_2D)
				.format(caps.format)
				.extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })
				.mip_levels(1)
				.array_layers(layers as u32)
				.samples(vk::SampleCountFlags::TYPE_1)
				.tiling(caps.tiling)
				.usage(usage)
				.initial_layout(vk::ImageLayout::UNDEFINED)
				.push_next(&mut list);
			info = if device.transfer_family != device.decode_family {
				info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&families)
			} else {
				info.sharing_mode(vk::SharingMode::EXCLUSIVE)
			};
			// SAFETY: valid create info; memory bound right after.
			let image = unsafe { d.create_image(&info, None) }.map_err(vkerr("vkCreateImage"))?;
			let req = unsafe { d.get_image_memory_requirements(image) };
			let memory = match device.allocate(req, vk::MemoryPropertyFlags::DEVICE_LOCAL) {
				Ok(m) => m,
				Err(e) => {
					unsafe { d.destroy_image(image, None) };
					return Err(e);
				}
			};
			if let Err(e) = unsafe { d.bind_image_memory(image, memory, 0) } {
				unsafe {
					d.destroy_image(image, None);
					d.free_memory(memory, None);
				}
				return Err(vkerr("vkBindImageMemory")(e));
			}
			Ok((image, memory))
		})?;
		let mut images = Images {
			device: device.clone(),
			image,
			memory,
			views: Vec::with_capacity(layers),
			format: caps.format,
			surface_format: if profile.bit_depth > 8 { SurfaceFormat::P010 } else { SurfaceFormat::Nv12 },
			extent,
			layouts: Mutex::new(vec![vk::ImageLayout::UNDEFINED; layers]),
			crop,
			transfer,
		};
		for layer in 0..layers as u32 {
			let info = vk::ImageViewCreateInfo::default()
				.image(image)
				.view_type(vk::ImageViewType::TYPE_2D)
				.format(caps.format)
				.subresource_range(color_layer(layer));
			// SAFETY: a layer of the image above (`Images` drops the views).
			let view = unsafe { d.create_image_view(&info, None) }.map_err(vkerr("vkCreateImageView"))?;
			images.views.push(view);
		}
		Ok(images)
	}

	/// Waits for every submission of this session.
	fn wait_all(&self) {
		let fences: Vec<vk::Fence> =
			self.ring.iter().filter(|c| c.serial != 0).map(|c| c.fence).collect();
		if !fences.is_empty() {
			// SAFETY: fences of this session.
			let _ = unsafe { self.device.device.wait_for_fences(&fences, true, u64::MAX) };
		}
	}

	/// Waits until the decode that last wrote `slot` is complete.
	fn wait_slot(&self, slot: u32) -> Result<()> {
		let serial = self.slot_serial.get(slot as usize).copied().unwrap_or(0);
		if serial == 0 {
			return Ok(());
		}
		let ctx = &self.ring[(serial as usize - 1) % RING];
		if ctx.serial == serial {
			// SAFETY: a fence of this session.
			unsafe { self.device.device.wait_for_fences(&[ctx.fence], true, u64::MAX) }
				.map_err(vkerr("vkWaitForFences"))?;
		}
		Ok(())
	}

	/// Makes sure the session parameters match `key`, creating them with
	/// `create` (which gets the session and fills the codec structure).
	fn params(
		&mut self,
		key: Vec<u8>,
		create: impl FnOnce(vk::VideoSessionKHR, &mut vk::VideoSessionParametersKHR) -> vk::Result,
	) -> Result<vk::VideoSessionParametersKHR> {
		if let Some((k, p)) = &self.params
			&& *k == key
		{
			return Ok(*p);
		}
		let mut params = vk::VideoSessionParametersKHR::null();
		create(self.session, &mut params)
			.result()
			.map_err(vkerr("vkCreateVideoSessionParametersKHR"))?;
		if let Some((_, old)) = self.params.take() {
			// In-flight decodes may still use the old parameters.
			self.wait_all();
			// SAFETY: no submission uses `old` any more.
			unsafe {
				(self.device.vq.fp().destroy_video_session_parameters_khr)(
					self.device.device.handle(),
					old,
					std::ptr::null(),
				)
			};
		}
		self.params = Some((key, params));
		Ok(params)
	}

	fn resource(&self, slot: u32) -> vk::VideoPictureResourceInfoKHR<'static> {
		vk::VideoPictureResourceInfoKHR::default()
			.coded_extent(self.images.extent)
			.image_view_binding(self.images.views[slot as usize])
	}

	/// Records and submits one decode into `target`.
	///
	/// `picture` is the codec's `VkVideoDecode*PictureInfoKHR` and `setup`
	/// its DPB slot info for the target; both, and the `refs` infos, must
	/// stay alive for the call.
	fn decode(
		&mut self,
		params: vk::VideoSessionParametersKHR,
		target: &Slot,
		setup: *const c_void,
		refs: &[RefSlot],
		picture: *const c_void,
		bitstream: &[u8],
	) -> Result<()> {
		let device = self.device.clone();
		let d = &device.device;
		let serial = self.next_serial;
		let index = (serial as usize - 1) % RING;
		// Reuse the context once its last submission is done.
		if self.ring[index].serial != 0 {
			let fence = self.ring[index].fence;
			// SAFETY: a fence of this session.
			unsafe {
				d.wait_for_fences(&[fence], true, u64::MAX).map_err(vkerr("vkWaitForFences"))?;
				d.reset_fences(&[fence]).map_err(vkerr("vkResetFences"))?;
			}
			self.ring[index].serial = 0;
		}
		let size = (bitstream.len() as u64).next_multiple_of(self.caps.size_alignment);
		if self.ring[index].size < size {
			self.grow(index, size)?;
		}
		let ctx = &self.ring[index];
		// SAFETY: the mapping holds `ctx.size >= size` bytes and no
		// submission uses it (waited above).
		unsafe {
			std::ptr::copy_nonoverlapping(bitstream.as_ptr(), ctx.mapped, bitstream.len());
			std::ptr::write_bytes(ctx.mapped.add(bitstream.len()), 0, (size as usize) - bitstream.len());
		}

		let t = target.index();
		let target_res = self.resource(t);
		let ref_res: Vec<vk::VideoPictureResourceInfoKHR> =
			refs.iter().map(|r| self.resource(r.slot)).collect();
		let mut ref_slots: Vec<vk::VideoReferenceSlotInfoKHR> = refs
			.iter()
			.zip(&ref_res)
			.map(|(r, res)| {
				let mut s =
					vk::VideoReferenceSlotInfoKHR::default().slot_index(r.slot as i32).picture_resource(res);
				s.p_next = r.info;
				s
			})
			.collect();
		let n_refs = ref_slots.len();
		// The target, being set up: slot index -1 at begin.
		ref_slots
			.push(vk::VideoReferenceSlotInfoKHR::default().slot_index(-1).picture_resource(&target_res));
		let mut setup_slot =
			vk::VideoReferenceSlotInfoKHR::default().slot_index(t as i32).picture_resource(&target_res);
		setup_slot.p_next = setup;

		let cmd = ctx.cmd;
		// SAFETY: recording into this context's command buffer, idle
		// since its fence was waited; every handle belongs to the
		// session; all pointers outlive the submission's recording.
		unsafe {
			d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
				.map_err(vkerr("vkResetCommandBuffer"))?;
			d.begin_command_buffer(
				cmd,
				&vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
			)
			.map_err(vkerr("vkBeginCommandBuffer"))?;
			{
				let mut layouts =
					self.images.layouts.lock().map_err(|_| Message::Codec("vulkan layouts lock poisoned"))?;
				let mut barriers = Vec::new();
				for s in refs.iter().map(|r| r.slot).chain([t]) {
					let old = layouts[s as usize];
					if old != vk::ImageLayout::VIDEO_DECODE_DPB_KHR {
						// The target's old content is discarded.
						let from = if s == t { vk::ImageLayout::UNDEFINED } else { old };
						barriers.push(layer_barrier(
							self.images.image,
							s,
							from,
							vk::ImageLayout::VIDEO_DECODE_DPB_KHR,
						));
						layouts[s as usize] = vk::ImageLayout::VIDEO_DECODE_DPB_KHR;
					}
				}
				if !barriers.is_empty() {
					d.cmd_pipeline_barrier2(
						cmd,
						&vk::DependencyInfo::default().image_memory_barriers(&barriers),
					);
				}
			}
			let begin = vk::VideoBeginCodingInfoKHR::default()
				.video_session(self.session)
				.video_session_parameters(params)
				.reference_slots(&ref_slots);
			(device.vq.fp().cmd_begin_video_coding_khr)(cmd, &begin);
			if !self.reset {
				let control =
					vk::VideoCodingControlInfoKHR::default().flags(vk::VideoCodingControlFlagsKHR::RESET);
				(device.vq.fp().cmd_control_video_coding_khr)(cmd, &control);
			}
			let mut info = vk::VideoDecodeInfoKHR::default()
				.src_buffer(ctx.buffer)
				.src_buffer_offset(0)
				.src_buffer_range(size)
				.dst_picture_resource(target_res)
				.setup_reference_slot(&setup_slot)
				.reference_slots(&ref_slots[..n_refs]);
			info.p_next = picture;
			(device.vdq.fp().cmd_decode_video_khr)(cmd, &info);
			(device.vq.fp().cmd_end_video_coding_khr)(cmd, &vk::VideoEndCodingInfoKHR::default());
			d.end_command_buffer(cmd).map_err(vkerr("vkEndCommandBuffer"))?;
			let cmds = [cmd];
			let submit = vk::SubmitInfo::default().command_buffers(&cmds);
			let _guard =
				device.queues.lock().map_err(|_| Message::Codec("vulkan queue lock poisoned"))?;
			d.queue_submit(device.decode_queue, &[submit], ctx.fence).map_err(vkerr("vkQueueSubmit"))?;
		}
		self.reset = true;
		self.ring[index].serial = serial;
		self.slot_serial[t as usize] = serial;
		self.next_serial += 1;
		Ok(())
	}

	/// Replaces context `index`'s bitstream buffer with one of `size`
	/// bytes.
	fn grow(&mut self, index: usize, size: u64) -> Result<()> {
		let device = self.device.clone();
		let d = &device.device;
		let size = size.max(1 << 20).next_power_of_two();
		let (buffer, memory) = self.profile.with(|p| -> Result<_> {
			let profiles = [*p];
			let mut list = vk::VideoProfileListInfoKHR::default().profiles(&profiles);
			let info = vk::BufferCreateInfo::default()
				.size(size)
				.usage(vk::BufferUsageFlags::VIDEO_DECODE_SRC_KHR)
				.sharing_mode(vk::SharingMode::EXCLUSIVE)
				.push_next(&mut list);
			// SAFETY: valid create info; memory bound right after.
			let buffer = unsafe { d.create_buffer(&info, None) }.map_err(vkerr("vkCreateBuffer"))?;
			let req = unsafe { d.get_buffer_memory_requirements(buffer) };
			let memory = device.allocate(
				req,
				vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
			);
			let memory = match memory {
				Ok(m) => m,
				Err(e) => {
					unsafe { d.destroy_buffer(buffer, None) };
					return Err(e);
				}
			};
			unsafe { d.bind_buffer_memory(buffer, memory, 0) }.map_err(vkerr("vkBindBufferMemory"))?;
			Ok((buffer, memory))
		})?;
		// SAFETY: host-visible memory just allocated, mapped once.
		let mapped = unsafe { d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
			.map_err(vkerr("vkMapMemory"))? as *mut u8;
		let ctx = &mut self.ring[index];
		if ctx.buffer != vk::Buffer::null() {
			// SAFETY: the context is idle (its fence was waited).
			unsafe {
				d.destroy_buffer(ctx.buffer, None);
				d.free_memory(ctx.memory, None);
			}
		}
		ctx.buffer = buffer;
		ctx.memory = memory;
		ctx.mapped = mapped;
		ctx.size = size;
		Ok(())
	}

	fn texture(&self, slot: &Slot, crop: [u32; 4]) -> Result<Arc<dyn GpuTexture>> {
		self.wait_slot(slot.index())?;
		Ok(Arc::new(VkTexture {
			images: self.images.clone(),
			layer: slot.index(),
			crop,
			_slot: slot.clone(),
		}))
	}
}

impl Drop for Session {
	fn drop(&mut self) {
		self.wait_all();
		let device = self.device.clone();
		let d = &device.device;
		// SAFETY: all submissions are complete; these are this session's
		// objects. The images live on while frames hold them.
		unsafe {
			if let Some((_, p)) = self.params.take() {
				(device.vq.fp().destroy_video_session_parameters_khr)(d.handle(), p, std::ptr::null());
			}
			for ctx in &self.ring {
				d.destroy_fence(ctx.fence, None);
				if ctx.buffer != vk::Buffer::null() {
					d.destroy_buffer(ctx.buffer, None);
					d.free_memory(ctx.memory, None);
				}
			}
			d.destroy_command_pool(self.pool, None);
		}
		Self::destroy_session(&device, self.session, &self.session_memory);
	}
}

fn color_layer(layer: u32) -> vk::ImageSubresourceRange {
	vk::ImageSubresourceRange {
		aspect_mask: vk::ImageAspectFlags::COLOR,
		base_mip_level: 0,
		level_count: 1,
		base_array_layer: layer,
		layer_count: 1,
	}
}

fn layer_barrier(
	image: vk::Image,
	layer: u32,
	from: vk::ImageLayout,
	to: vk::ImageLayout,
) -> vk::ImageMemoryBarrier2<'static> {
	let decode = to == vk::ImageLayout::VIDEO_DECODE_DPB_KHR;
	vk::ImageMemoryBarrier2::default()
		.src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
		.src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
		.dst_stage_mask(if decode {
			vk::PipelineStageFlags2::VIDEO_DECODE_KHR
		} else {
			vk::PipelineStageFlags2::TRANSFER
		})
		.dst_access_mask(if decode {
			vk::AccessFlags2::VIDEO_DECODE_READ_KHR | vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR
		} else {
			vk::AccessFlags2::TRANSFER_READ
		})
		.old_layout(from)
		.new_layout(to)
		.src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
		.dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
		.image(image)
		.subresource_range(color_layer(layer))
}

/// The [`AccelSession`](rmp::hw::accel::AccelSession) backend for HEVC
/// and AV1.
pub(crate) struct VkAccel {
	device: VulkanDevice,
	session: Option<Session>,
}

impl VkAccel {
	fn new(device: VulkanDevice) -> Self {
		Self { device, session: None }
	}

	fn session(&mut self) -> Result<&mut Session> {
		self.session.as_mut().ok_or(Message::Codec("vulkan decode before configure"))
	}
}

impl rmp::hw::accel::AccelSession for VkAccel {
	fn backend(&self) -> HwBackend {
		HwBackend::VulkanVideo
	}

	fn probe(&self, seq: &AccelSequence) -> Result<()> {
		self.device.check_sequence(seq).map(|_| ())
	}

	fn configure(&mut self, seq: &AccelSequence) -> Result<()> {
		self.session = None;
		let (profile, caps) = self.device.check_sequence(seq)?;
		self.device.check(profile, seq.coded_width, seq.coded_height, seq.surfaces)?;
		self.session = Some(Session::new(
			&self.device.device,
			profile,
			caps,
			(seq.coded_width, seq.coded_height),
			seq.surfaces,
			seq.crop,
		)?);
		Ok(())
	}

	fn export(&mut self, slot: &Slot, crop: [u32; 4]) -> Result<Arc<dyn GpuTexture>> {
		self.session()?.texture(slot, crop)
	}

	fn surface_format(&self) -> SurfaceFormat {
		self.session.as_ref().map_or(SurfaceFormat::Nv12, |s| s.images.surface_format)
	}
}

/// A decoded layer.
struct VkTexture {
	images: Arc<Images>,
	layer: u32,
	crop: [u32; 4],
	_slot: Slot,
}

impl std::fmt::Debug for VkTexture {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.debug_struct("VkTexture").field("layer", &self.layer).finish()
	}
}

impl GpuTexture for VkTexture {
	fn native(&self) -> NativeSurface {
		use ash::vk::Handle;
		let dev = &self.images.device.device;
		NativeSurface::VkImage {
			image: self.images.image.as_raw(),
			layer: self.layer,
			device: RawHandle::new(dev.handle().as_raw() as usize).expect("non-null VkDevice"),
			format: self.images.format.as_raw(),
		}
	}

	fn download(&self) -> Result<VideoFrame> {
		if !self.images.transfer {
			return Err(unsupported("the Vulkan driver does not allow reading decoded images back"));
		}
		let images = &self.images;
		let device = &images.device;
		let d = &device.device;
		let p010 = images.surface_format == SurfaceFormat::P010;
		let px: u64 = if p010 { 2 } else { 1 };
		let (w, h) = (u64::from(images.extent.width), u64::from(images.extent.height));
		let pitch = w * px;
		let luma = pitch * h;
		let size = luma + pitch * h.div_ceil(2);
		// The layer may be a reference of decodes still running: hold the
		// queues, and let the decode queue drain, while it leaves the DPB
		// layout.
		let _guard = device.queues.lock().map_err(|_| Message::Codec("vulkan queue lock poisoned"))?;
		// SAFETY: every object below is created, used and destroyed here;
		// the copy is complete (fence) before the mapping is read.
		unsafe {
			d.queue_wait_idle(device.decode_queue).map_err(vkerr("vkQueueWaitIdle"))?;
			let buffer = d
				.create_buffer(
					&vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::TRANSFER_DST),
					None,
				)
				.map_err(vkerr("vkCreateBuffer"))?;
			let req = d.get_buffer_memory_requirements(buffer);
			let memory = device.allocate(
				req,
				vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
			);
			let memory = match memory {
				Ok(m) => m,
				Err(e) => {
					d.destroy_buffer(buffer, None);
					return Err(e);
				}
			};
			let pool = d.create_command_pool(
				&vk::CommandPoolCreateInfo::default().queue_family_index(device.transfer_family),
				None,
			);
			let result = pool.map_err(vkerr("vkCreateCommandPool")).and_then(|pool| {
				let r = (|| -> Result<VideoFrame> {
					d.bind_buffer_memory(buffer, memory, 0).map_err(vkerr("vkBindBufferMemory"))?;
					let cmd = d
						.allocate_command_buffers(
							&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1),
						)
						.map_err(vkerr("vkAllocateCommandBuffers"))?[0];
					d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
						.map_err(vkerr("vkBeginCommandBuffer"))?;
					let dpb = vk::ImageLayout::VIDEO_DECODE_DPB_KHR;
					let src = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
					let mut to_src = layer_barrier(images.image, self.layer, dpb, src);
					to_src.dst_stage_mask = vk::PipelineStageFlags2::COPY;
					d.cmd_pipeline_barrier2(
						cmd,
						&vk::DependencyInfo::default().image_memory_barriers(&[to_src]),
					);
					let region =
						|plane: vk::ImageAspectFlags, offset: u64, cw: u64, ch: u64| vk::BufferImageCopy {
							buffer_offset: offset,
							buffer_row_length: 0,
							buffer_image_height: 0,
							image_subresource: vk::ImageSubresourceLayers {
								aspect_mask: plane,
								mip_level: 0,
								base_array_layer: self.layer,
								layer_count: 1,
							},
							image_offset: vk::Offset3D::default(),
							image_extent: vk::Extent3D { width: cw as u32, height: ch as u32, depth: 1 },
						};
					let regions = [
						region(vk::ImageAspectFlags::PLANE_0, 0, w, h),
						region(vk::ImageAspectFlags::PLANE_1, luma, w / 2, h.div_ceil(2)),
					];
					d.cmd_copy_image_to_buffer(cmd, images.image, src, buffer, &regions);
					let mut back = layer_barrier(images.image, self.layer, src, dpb);
					back.src_stage_mask = vk::PipelineStageFlags2::COPY;
					back.src_access_mask = vk::AccessFlags2::TRANSFER_READ;
					d.cmd_pipeline_barrier2(
						cmd,
						&vk::DependencyInfo::default().image_memory_barriers(&[back]),
					);
					d.end_command_buffer(cmd).map_err(vkerr("vkEndCommandBuffer"))?;
					let fence = d
						.create_fence(&vk::FenceCreateInfo::default(), None)
						.map_err(vkerr("vkCreateFence"))?;
					let cmds = [cmd];
					let submitted = d
						.queue_submit(
							device.transfer_queue,
							&[vk::SubmitInfo::default().command_buffers(&cmds)],
							fence,
						)
						.and_then(|()| d.wait_for_fences(&[fence], true, u64::MAX));
					d.destroy_fence(fence, None);
					submitted.map_err(vkerr("readback submit"))?;
					let mapped = d
						.map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
						.map_err(vkerr("vkMapMemory"))?;
					let bytes = std::slice::from_raw_parts(mapped as *const u8, size as usize);
					let frame = nv12_or_p010(bytes, pitch as usize, h as usize, self.crop, p010);
					d.unmap_memory(memory);
					frame
				})();
				d.destroy_command_pool(pool, None);
				r
			});
			d.destroy_buffer(buffer, None);
			d.free_memory(memory, None);
			result
		}
	}
}

/// Copies the visible part of packed NV12 / P010 planes (luma `rows` rows
/// of `pitch` bytes, then the chroma rows) into a frame: NV12, or 10-bit
/// planar 4:2:0 for P010.
fn nv12_or_p010(
	bytes: &[u8],
	pitch: usize,
	rows: usize,
	crop: [u32; 4],
	p010: bool,
) -> Result<VideoFrame> {
	let [x, y, w, h] = crop.map(|v| v as usize);
	let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
	let px = if p010 { 2 } else { 1 };
	let small = || Message::Codec("vulkan readback too small");
	let row = |plane: &[u8], r: usize, x0: usize, n: usize| -> Result<Vec<u8>> {
		plane.get(r * pitch + x0 * px..r * pitch + (x0 + n) * px).map(<[u8]>::to_vec).ok_or_else(small)
	};
	let uv = bytes.get(pitch * rows..).ok_or_else(small)?;
	if !p010 {
		let mut out = Vec::with_capacity(w * h + 2 * cw * ch);
		for r in y..y + h {
			out.extend(row(bytes, r, x, w)?);
		}
		for r in y / 2..y / 2 + ch {
			out.extend(row(uv, r, x & !1, 2 * cw)?);
		}
		let pixel = Pixel::new(PixelFormat::NV12, 8).expect("nv12");
		return Ok(VideoFrame::from_packed(out, w as u32, h as u32, pixel, Keyframe::Key, None));
	}
	let shift = |b: &[u8]| (u16::from_le_bytes([b[0], b[1]]) >> 6).to_le_bytes();
	let mut luma = Vec::with_capacity(2 * w * h);
	for r in y..y + h {
		luma.extend(row(bytes, r, x, w)?.chunks_exact(2).flat_map(shift));
	}
	let (mut u, mut v) = (Vec::with_capacity(2 * cw * ch), Vec::with_capacity(2 * cw * ch));
	for r in y / 2..y / 2 + ch {
		for pair in row(uv, r, x & !1, 2 * cw)?.chunks_exact(4) {
			u.extend(shift(&pair[..2]));
			v.extend(shift(&pair[2..]));
		}
	}
	let pixel = Pixel::new(PixelFormat::YUV420, 10).expect("yuv420p10");
	let planes = [
		PlaneRef::new(FrameBuffer::from_vec(luma), 0, 2 * w, 2 * w, h),
		PlaneRef::new(FrameBuffer::from_vec(u), 0, 2 * cw, 2 * cw, ch),
		PlaneRef::new(FrameBuffer::from_vec(v), 0, 2 * cw, 2 * cw, ch),
	];
	let planes: Option<Vec<PlaneRef>> = planes.into_iter().collect();
	let planes = planes.ok_or(Message::Codec("vulkan plane sizes"))?;
	Ok(VideoFrame::from_planes(planes, w as u32, h as u32, pixel, Keyframe::Key, None))
}

/// Start code + NAL unit for each slice, and each slice's offset (H.264,
/// HEVC).
fn annex_b<'a>(nals: impl Iterator<Item = &'a [u8]>) -> (Vec<u8>, Vec<u32>) {
	let mut out = Vec::new();
	let mut offsets = Vec::new();
	for nal in nals {
		offsets.push(out.len() as u32);
		out.extend_from_slice(&[0, 0, 1]);
		out.extend_from_slice(nal);
	}
	(out, offsets)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn annex_b_offsets() {
		let (b, o) = annex_b([&[1u8, 2][..], &[3][..]].into_iter());
		assert_eq!(b, [0, 0, 1, 1, 2, 0, 0, 1, 3]);
		assert_eq!(o, [0, 5]);
	}

	#[test]
	fn nv12_readback_crops() {
		// 4x4 coded, 2x2 visible at (2, 2).
		let mut bytes: Vec<u8> = (0..16).collect();
		bytes.extend([100, 101, 102, 103, 104, 105, 106, 107]);
		let f = nv12_or_p010(&bytes, 4, 4, [2, 2, 2, 2], false).unwrap();
		assert_eq!(&f.data()[..], &[10, 11, 14, 15, 106, 107]);
	}

	/// Opens the real device when there is one (CI has none).
	#[test]
	fn open_reports_why_it_cannot() {
		match VulkanDevice::open() {
			Ok(dev) => eprintln!("{}", dev.description()),
			Err(Message::Unsupported(why)) => eprintln!("no vulkan video: {why}"),
			Err(e) => panic!("{e}"),
		}
	}
}
