//! Picture-level MPEG-1/2 video decoding: start codes, field pairing,
//! reference pictures, display reordering and error concealment.
//!
//! * I and P pictures are references. Unless the sequence is `low_delay`,
//!   each one is shown when the next reference finishes (or at flush), so
//!   B pictures, which are shown as soon as they are decoded, come out in
//!   between: decode order I0 P3 B1 B2 is shown as I0 B1 B2 P3 (FFmpeg's
//!   one-picture delay).
//! * Field pictures decode into one frame; the frame is finished after its
//!   second field. The second field of a P frame may predict from its first.
//! * Pictures that cannot be decoded for lack of references are dropped:
//!   P pictures before the first I picture, B pictures of an open GOP whose
//!   forward reference came before the stream start (FFmpeg does the same).
//! * A damaged slice ([`ErrorPolicy::Conceal`]) loses only its own
//!   macroblocks: they are copied from the most recent reference (FFmpeg's
//!   error resilience does a finer, motion-guessing version of this) and
//!   the picture is marked corrupt. [`ErrorPolicy::Strict`] returns the error.

use std::sync::Arc;

use super::header::{self, ChromaFormat, Picture, PictureType, Sequence, Structure};
use super::slice::{self, Frame, PicCtx, SliceError};
use crate::codecs::resilience::{ErrorPolicy, default_error_policy};
use crate::core::{
	self, CodecPrivate, CodecState, DecodeOut, FrameBuffer, Keyframe, Packet, Parameters, PlaneRef,
	State, Time, VideoFrame, VideoState, video,
};
use crate::message::{Message, Result};

/// A finished frame, shared between the output and the reference list.
#[derive(Debug)]
pub struct DecodedPicture {
	pub frame: Frame,
	pub width: u32,
	pub height: u32,
	pub pixel: video::Pixel,
	/// Type of the frame (of its first field for field pairs).
	pub kind: PictureType,
	pub pts: Option<Time>,
	/// Some macroblocks were concealed.
	pub corrupt: bool,
	pub top_field_first: bool,
	pub progressive: bool,
}

impl DecodedPicture {
	/// The visible picture as a [`VideoFrame`] (no copy: the planes point
	/// into this picture).
	pub fn to_frame(self: &Arc<Self>) -> VideoFrame {
		fn plane0(p: &DecodedPicture) -> &[u8] {
			&p.frame.planes[0]
		}
		fn plane1(p: &DecodedPicture) -> &[u8] {
			&p.frame.planes[1]
		}
		fn plane2(p: &DecodedPicture) -> &[u8] {
			&p.frame.planes[2]
		}
		let project: [fn(&DecodedPicture) -> &[u8]; 3] = [plane0, plane1, plane2];
		let dims = self.pixel.plane_dims(self.width, self.height).unwrap_or_default();
		let planes = (0..3).filter_map(|c| {
			let (row_bytes, rows) = *dims.get(c)?;
			PlaneRef::new(
				FrameBuffer::project(self.clone(), project[c]),
				0,
				self.frame.stride[c],
				row_bytes,
				rows,
			)
		});
		let key = if self.kind == PictureType::I { Keyframe::Key } else { Keyframe::NonKey };
		let mut frame =
			VideoFrame::from_planes(planes, self.width, self.height, self.pixel.clone(), key, self.pts);
		frame.corrupt = self.corrupt;
		frame
	}

	/// The visible picture as packed planar bytes (`ffmpeg -f rawvideo`).
	pub fn to_bytes(self: &Arc<Self>) -> Vec<u8> {
		self.to_frame().into_packed()
	}
}

/// The frame being decoded.
#[derive(Debug, Clone)]
struct InProgress {
	frame: Frame,
	/// Type of the first field (or the frame): decides whether the frame
	/// becomes a reference and whether it is a key frame.
	kind: PictureType,
	pts: Option<Time>,
	/// Header of the picture (field or frame) being decoded now.
	header: Picture,
	/// Parity of the first field, for field pairs.
	first_field: Option<Structure>,
	/// The second field has started.
	second_field: bool,
	/// Macroblocks of the current picture that were reconstructed.
	done: Vec<bool>,
	corrupt: bool,
	/// The picture is being dropped (no references); slices are ignored.
	skip: bool,
}

/// MPEG-1/2 decoder state (FFmpeg's `Mpeg1Context`).
#[derive(Debug, Clone)]
pub struct Mpeg2DecoderState {
	seq: Option<Sequence>,
	/// A sequence header waiting for its extension; it replaces `seq` at
	/// the next start code that is not a sequence extension.
	pending_seq: Option<Sequence>,
	/// Last picture header (+ coding extension) seen.
	header: Option<Picture>,
	/// Slices of `header` have started arriving.
	picture_started: bool,
	closed_gop: bool,
	/// `[older, newer]` reference frames.
	refs: [Option<Arc<DecodedPicture>>; 2],
	/// `refs[1]` was already output (low-delay sequences).
	newest_shown: bool,
	cur: Option<Box<InProgress>>,
	/// A reference frame nobody else holds any more, reused for the next
	/// picture instead of allocating one.
	spare: Option<Frame>,
	/// An I picture was decoded since the last reset.
	synced: bool,
	policy: ErrorPolicy,
	/// First slice error of the packet being decoded (strict policy).
	error: Option<&'static str>,
	/// Pictures dropped for lack of references.
	pub skipped_pictures: u64,
	/// Macroblocks concealed after damaged slices.
	pub concealed_macroblocks: u64,
	/// Per slice thread beyond the first: a frame to decode into and the
	/// macroblocks it decoded (reused from picture to picture).
	scratch: Vec<(Frame, Vec<bool>)>,
}

impl Default for Mpeg2DecoderState {
	fn default() -> Self {
		Self::new()
	}
}

impl Mpeg2DecoderState {
	pub fn new() -> Self {
		Self {
			seq: None,
			pending_seq: None,
			header: None,
			picture_started: false,
			closed_gop: false,
			refs: [None, None],
			newest_shown: false,
			cur: None,
			spare: None,
			synced: false,
			policy: default_error_policy(),
			error: None,
			skipped_pictures: 0,
			concealed_macroblocks: 0,
			scratch: Vec::new(),
		}
	}

	/// Uses `policy` for damaged slices from now on.
	pub fn with_policy(mut self, policy: ErrorPolicy) -> Self {
		self.policy = policy;
		self
	}

	/// The current sequence parameters, once a sequence header was seen.
	pub fn sequence(&self) -> Option<&Sequence> {
		self.seq.as_ref()
	}

	/// Parses codec extradata (the sequence header and extensions Matroska
	/// and MP4 store out of band).
	pub fn load_extradata(&mut self, data: &[u8]) {
		let mut out = Vec::new();
		// Sequence-level start codes only; nothing here outputs pictures.
		let _ = self.process(data, None, &mut out);
	}

	/// Decodes every picture in `data` (one or more complete pictures, or
	/// one field of a field pair) and returns the frames that became ready
	/// for display, in display order. `pts` belongs to the first picture.
	pub fn decode(&mut self, data: &[u8], pts: Option<Time>) -> Result<Vec<Arc<DecodedPicture>>> {
		let mut out = Vec::new();
		self.error = None;
		let result = self.process(data, pts, &mut out);
		// A packet holds whole pictures; only a first field waits for its
		// partner in the next packet.
		if !self.waiting_for_second_field() {
			self.finish_frame(&mut out);
		}
		result?;
		match self.error.take() {
			Some(e) => Err(Message::Codec(e)),
			None => Ok(out),
		}
	}

	/// Finishes the picture in progress and returns the last reference
	/// frame if it was not shown yet. References are dropped, so decoding
	/// resumes at the next I picture (after a seek).
	pub fn flush(&mut self) -> Vec<Arc<DecodedPicture>> {
		let mut out = Vec::new();
		self.finish_frame(&mut out);
		if let Some(newest) = self.refs[1].take() {
			if !self.newest_shown {
				out.push(newest);
			}
		}
		self.refs = [None, None];
		self.newest_shown = false;
		self.synced = false;
		self.header = None;
		self.picture_started = false;
		out
	}

	fn waiting_for_second_field(&self) -> bool {
		self.cur.as_ref().is_some_and(|c| c.first_field.is_some() && !c.second_field)
	}

	fn process(
		&mut self,
		data: &[u8],
		mut pts: Option<Time>,
		out: &mut Vec<Arc<DecodedPicture>>,
	) -> Result<()> {
		// Slices of the current picture, decoded together (possibly in
		// parallel) once a start code that isn't a slice comes.
		let mut slices: Vec<(u8, &[u8])> = Vec::new();
		for (code, body) in header::start_codes(data) {
			if !(header::SLICE_MIN..=header::SLICE_MAX).contains(&code) {
				self.run_slices(&mut slices);
			}
			let sequence_extension =
				code == header::EXTENSION && body.first().is_some_and(|b| b >> 4 == 1);
			if code != header::SEQUENCE_HEADER && !sequence_extension {
				self.commit_sequence(out);
			}
			match code {
				header::SEQUENCE_HEADER => {
					self.finish_frame(out);
					self.pending_seq =
						Some(Sequence::parse(body).ok_or(Message::Codec("mpeg2: invalid sequence header"))?);
				}
				header::EXTENSION => self.extension(body, out),
				header::GOP => {
					self.finish_frame(out);
					self.closed_gop = header::gop_closed(body);
				}
				header::PICTURE_START => {
					let Some(pic) = Picture::parse(body) else {
						self.header = None;
						continue;
					};
					if !self.waiting_for_second_field() {
						self.finish_frame(out);
					}
					self.header = Some(pic);
					self.picture_started = false;
				}
				header::SLICE_MIN..=header::SLICE_MAX => {
					if !self.picture_started {
						if self.header.is_none() || self.seq.is_none() {
							continue;
						}
						self.start_picture(pts.take(), out);
						// After: starting may finish the previous frame,
						// which clears the flag.
						self.picture_started = true;
					}
					slices.push((code, body));
				}
				header::SEQUENCE_END => self.finish_frame(out),
				_ => {}
			}
		}
		self.run_slices(&mut slices);
		self.commit_sequence(out);
		Ok(())
	}

	/// Makes the pending sequence header (and extension) current. A change
	/// of geometry drops the references, after showing the pending one;
	/// otherwise only matrices and rates change.
	fn commit_sequence(&mut self, out: &mut Vec<Arc<DecodedPicture>>) {
		let Some(next) = self.pending_seq.take() else { return };
		if self.seq.as_ref().is_some_and(|old| !old.same_geometry(&next)) {
			out.extend(self.flush());
		}
		self.seq = Some(next);
	}

	fn extension(&mut self, body: &[u8], _out: &mut Vec<Arc<DecodedPicture>>) {
		let Some(&first) = body.first() else { return };
		match first >> 4 {
			1 => {
				if let Some(seq) = &mut self.pending_seq {
					if seq.apply_sequence_extension(body).is_none() {
						self.pending_seq = None;
					}
				}
			}
			3 => {
				if let Some(seq) = &mut self.seq {
					let _ = seq.apply_quant_matrix_extension(body);
				}
			}
			8 => {
				if let Some(pic) = &mut self.header {
					if pic.apply_coding_extension(body).is_none() {
						self.header = None;
					}
				}
			}
			_ => {}
		}
	}

	/// The first slice of a picture: join the pending first field or start
	/// a new frame, or decide to drop the picture.
	fn start_picture(&mut self, pts: Option<Time>, out: &mut Vec<Arc<DecodedPicture>>) {
		let (Some(seq), Some(pic)) = (&self.seq, &self.header) else { return };
		let mb_rows = if pic.is_field() { seq.mb_height() / 2 } else { seq.mb_height() };
		let done = vec![false; seq.mb_width() * mb_rows];

		// Second field of the pending frame?
		if let Some(cur) = &mut self.cur {
			let pairs = match cur.first_field {
				Some(first) => !cur.second_field && pic.is_field() && pic.structure != first,
				None => false,
			};
			if pairs {
				cur.second_field = true;
				cur.header = pic.clone();
				cur.done = done;
				// A B second field needs the same references as its first.
				cur.skip = cur.skip || (pic.kind == PictureType::B && self.refs[1].is_none());
				return;
			}
			self.finish_frame(out);
		}

		let (Some(seq), Some(pic)) = (&self.seq, &self.header) else { return };
		let skip = match pic.kind {
			PictureType::I => false,
			PictureType::P => !self.synced,
			PictureType::B => self.refs[1].is_none() || (self.refs[0].is_none() && !self.closed_gop),
			PictureType::D => true,
		};
		if skip {
			self.skipped_pictures += 1;
		}
		self.cur = Some(Box::new(InProgress {
			frame: if skip {
				Frame::empty()
			} else {
				let fresh = Frame::new_layout(seq);
				match self.spare.take() {
					Some(f) if f.stride == fresh.stride && f.rows == fresh.rows => f,
					_ => Frame::new(seq),
				}
			},
			kind: pic.kind,
			pts,
			header: pic.clone(),
			first_field: pic.is_field().then_some(pic.structure),
			second_field: false,
			done,
			corrupt: false,
			skip,
		}));
	}

	/// Decodes the buffered `slices` of the current picture and empties the
	/// buffer. With more than one thread they are split into runs of
	/// consecutive slices of about equal size (FFmpeg's MPEG-2 slice
	/// threads): the first run is decoded on this thread straight into the
	/// picture, each other run on its own thread into a scratch frame,
	/// whose decoded macroblocks are then copied in, in slice order. Slices
	/// are independent (each restarts its predictors) and read only
	/// reference frames, so the picture is the same as decoding them one by
	/// one. Pictures that read their own frame (the second field of a P
	/// frame, or a missing reference) are decoded one slice at a time.
	fn run_slices(&mut self, slices: &mut Vec<(u8, &[u8])>) {
		if slices.is_empty() {
			return;
		}
		let threads = crate::codecs::threading::default_threads().min(slices.len());
		let parallel = threads > 1
			&& self.cur.as_ref().is_some_and(|c| {
				let refs_ok = match c.header.kind {
					PictureType::I => true,
					PictureType::P => self.refs[1].is_some() && !c.second_field,
					PictureType::B => self.refs[0].is_some() && self.refs[1].is_some(),
					PictureType::D => false,
				};
				!c.skip && refs_ok
			});
		if parallel {
			self.slices_parallel(slices, threads);
		} else {
			for &(code, body) in slices.iter() {
				self.slice(code, body);
			}
		}
		slices.clear();
	}

	fn slices_parallel(&mut self, slices: &[(u8, &[u8])], threads: usize) {
		let (Some(seq), Some(cur)) = (&self.seq, &mut self.cur) else { return };
		let InProgress { frame, done, header: pic, corrupt, second_field, .. } = &mut **cur;
		let ctx = pic_ctx(seq, pic, &self.refs, *second_field);
		let position_extension = seq.mpeg2 && seq.height > 2800;
		// Runs of consecutive slices with about the same number of bytes.
		let total: usize = slices.iter().map(|s| s.1.len()).sum();
		let mut groups = Vec::with_capacity(threads);
		let (mut start, mut acc) = (0, 0);
		for k in 1..threads {
			let target = total * k / threads;
			let mut end = start;
			while end < slices.len() && (end == start || acc + slices[end].1.len() <= target) {
				acc += slices[end].1.len();
				end += 1;
			}
			if end > start {
				groups.push(start..end);
			}
			start = end;
		}
		if start < slices.len() {
			groups.push(start..slices.len());
		}
		let mbs = done.len();
		let fresh = Frame::new_layout(seq);
		self.scratch.retain(|(f, _)| f.stride == fresh.stride && f.rows == fresh.rows);
		while self.scratch.len() + 1 < groups.len() {
			self.scratch.push((Frame::new(seq), Vec::new()));
		}
		let decode = |range: std::ops::Range<usize>, f: &mut Frame, d: &mut [bool]| {
			range
				.map(|i| {
					let (code, data) = slices[i];
					let row = usize::from(code) - 1;
					slice::decode_slice(&ctx, f, d, row, position_extension, data).err()
				})
				.collect::<Vec<_>>()
		};
		let errors: Vec<Option<SliceError>> = std::thread::scope(|s| {
			let decode = &decode;
			let workers: Vec<_> = groups[1..]
				.iter()
				.zip(self.scratch.iter_mut())
				.map(|(g, (f, d))| {
					d.clear();
					d.resize(mbs, false);
					let g = g.clone();
					s.spawn(move || decode(g, f, d))
				})
				.collect();
			let mut errors = decode(groups[0].clone(), frame, done);
			for (w, g) in workers.into_iter().zip(&groups[1..]) {
				// A worker that panicked has aborted the process already
				// (`panic = "abort"`); otherwise count its slices as lost.
				errors.extend(w.join().unwrap_or_else(|_| vec![Some(SliceError::Truncated); g.len()]));
			}
			errors
		});
		for (f, d) in self.scratch.iter().take(groups.len() - 1) {
			slice::copy_macroblocks(&ctx, frame, f, d);
			for (a, &b) in done.iter_mut().zip(d) {
				*a |= b;
			}
		}
		for e in errors.into_iter().flatten() {
			*corrupt = true;
			if self.policy == ErrorPolicy::Strict && self.error.is_none() {
				self.error = Some(slice_error(e));
			}
		}
	}

	fn slice(&mut self, code: u8, data: &[u8]) {
		let (Some(seq), Some(cur)) = (&self.seq, &mut self.cur) else { return };
		if cur.skip {
			return;
		}
		let ctx = pic_ctx(seq, &cur.header, &self.refs, cur.second_field);
		// slice_vertical_position_extension (§6.3.16) above 2800 lines.
		let position_extension = seq.mpeg2 && seq.height > 2800;
		let row = usize::from(code) - 1;
		if let Err(e) =
			slice::decode_slice(&ctx, &mut cur.frame, &mut cur.done, row, position_extension, data)
		{
			cur.corrupt = true;
			if self.policy == ErrorPolicy::Strict && self.error.is_none() {
				self.error = Some(slice_error(e));
			}
		}
	}

	/// Ends the current picture (a frame, or a field of a pair): conceals
	/// what was not decoded.
	fn conceal_current(&mut self) {
		let (Some(seq), Some(cur)) = (&self.seq, &mut self.cur) else { return };
		if cur.skip || cur.done.iter().all(|&d| d) {
			return;
		}
		let pic = &cur.header;
		let mb_rows = if pic.is_field() { seq.mb_height() / 2 } else { seq.mb_height() };
		let ctx = PicCtx {
			seq,
			pic,
			mb_width: seq.mb_width(),
			mb_rows,
			fwd: None,
			bwd: None,
			second_field: cur.second_field,
		};
		let from = self.refs[1].as_deref().map(|p| &p.frame);
		let n = slice::conceal(&ctx, &mut cur.frame, &cur.done, from);
		self.concealed_macroblocks += n as u64;
		cur.corrupt = true;
		cur.done.fill(true);
	}

	/// Completes the frame in progress, if any: it is shown now (B pictures,
	/// low delay) or becomes the newest reference (and the previous newest
	/// is shown).
	fn finish_frame(&mut self, out: &mut Vec<Arc<DecodedPicture>>) {
		self.conceal_current();
		let Some(cur) = self.cur.take() else { return };
		self.picture_started = false;
		let Some(seq) = &self.seq else { return };
		if cur.skip {
			return;
		}
		let mut cur = *cur;
		if cur.first_field.is_some() && !cur.second_field {
			// The second field never came: repeat the first one's lines.
			fill_missing_field(&mut cur.frame, cur.first_field == Some(Structure::BottomField));
			cur.corrupt = true;
		}
		let format = match seq.chroma_format {
			ChromaFormat::Yuv420 => video::PixelFormat::YUV420,
			ChromaFormat::Yuv422 => video::PixelFormat::YUV422,
			ChromaFormat::Yuv444 => video::PixelFormat::YUV444,
		};
		let top_field_first = match cur.first_field {
			Some(first) => first == Structure::TopField,
			None => cur.header.top_field_first,
		};
		let picture = Arc::new(DecodedPicture {
			frame: cur.frame,
			width: seq.width,
			height: seq.height,
			pixel: video::Pixel { depth: 8, format },
			kind: cur.kind,
			pts: cur.pts,
			corrupt: cur.corrupt,
			top_field_first,
			progressive: cur.header.progressive_frame,
		});
		match cur.kind {
			PictureType::B | PictureType::D => out.push(picture),
			PictureType::I | PictureType::P => {
				if cur.kind == PictureType::I {
					self.synced = true;
				}
				if let Some(prev) = &self.refs[1] {
					if !self.newest_shown {
						out.push(prev.clone());
					}
				}
				let newest = self.refs[1].take();
				let evicted = std::mem::replace(&mut self.refs[0], newest);
				if let Some(old) = evicted.and_then(|p| Arc::try_unwrap(p).ok()) {
					self.spare = Some(old.frame);
				}
				self.refs[1] = Some(picture.clone());
				self.newest_shown = seq.low_delay;
				if seq.low_delay {
					out.push(picture);
				}
			}
		}
	}
}

/// Copies each decoded line of the `bottom` (or top) field over the missing
/// field's line next to it.
/// The decoding context of picture `pic`: its references come from `refs`
/// (`[older, newer]`).
fn pic_ctx<'a>(
	seq: &'a Sequence,
	pic: &'a Picture,
	refs: &'a [Option<Arc<DecodedPicture>>; 2],
	second_field: bool,
) -> PicCtx<'a> {
	let mb_rows = if pic.is_field() { seq.mb_height() / 2 } else { seq.mb_height() };
	let (fwd, bwd) = match pic.kind {
		PictureType::P => (refs[1].as_deref().map(|p| &p.frame), None),
		PictureType::B => (refs[0].as_deref().map(|p| &p.frame), refs[1].as_deref().map(|p| &p.frame)),
		_ => (None, None),
	};
	PicCtx { seq, pic, mb_width: seq.mb_width(), mb_rows, fwd, bwd, second_field }
}

fn slice_error(e: SliceError) -> &'static str {
	match e {
		SliceError::Invalid(what) => what,
		SliceError::Truncated => "mpeg2: truncated slice",
	}
}

fn fill_missing_field(frame: &mut Frame, bottom: bool) {
	for c in 0..3 {
		let stride = frame.stride[c];
		for pair in frame.planes[c].chunks_exact_mut(2 * stride) {
			let (top, bot) = pair.split_at_mut(stride);
			if bottom {
				top.copy_from_slice(bot);
			} else {
				bot.copy_from_slice(top);
			}
		}
	}
}

/// [`core::Decoder`] for `mpeg2video` and `mpeg1video`: one packet (one
/// access unit, or one field) in, the frames ready for display out.
#[derive(Debug, Clone, Default)]
pub struct Mpeg2Decoder;

impl Mpeg2Decoder {
	pub fn new() -> Self {
		Self
	}
}

fn private(extradata: &[u8]) -> CodecPrivate {
	let mut dec = Mpeg2DecoderState::new();
	dec.load_extradata(extradata);
	CodecPrivate::Mpeg2(Box::new(dec))
}

fn to_frames(video: &mut VideoState, pictures: Vec<Arc<DecodedPicture>>) -> Vec<core::Frame> {
	pictures
		.into_iter()
		.map(|p| {
			video.width = p.width;
			video.height = p.height;
			video.pixel = p.pixel.clone();
			video.has_keyframe |= p.kind == PictureType::I;
			core::Frame::Video(p.to_frame())
		})
		.collect()
}

impl core::Decoder for Mpeg2Decoder {
	fn create_state(&self, parameters: &Parameters) -> State {
		State::Video(VideoState {
			width: parameters.width.unwrap_or(0),
			height: parameters.height.unwrap_or(0),
			pixel: video::Pixel { depth: 8, format: video::PixelFormat::YUV420 },
			reorder: Vec::new(),
			has_keyframe: false,
			hdr: parameters.hdr,
			codec_state: CodecState {
				extradata: parameters.extradata.clone(),
				pts: None,
				dts: None,
				last_pts: None,
			},
			private: private(&parameters.extradata),
		})
	}

	fn decode(&self, state: &mut State, packet: Packet) -> Result<DecodeOut> {
		let State::Video(video) = state else {
			return Err(Message::Codec("mpeg2 decoder requires a video state"));
		};
		if !matches!(video.private, CodecPrivate::Mpeg2(_)) {
			video.private = private(&video.codec_state.extradata);
		}
		let CodecPrivate::Mpeg2(dec) = &mut video.private else {
			return Err(Message::Codec("mpeg2 decoder state missing"));
		};
		let pictures = dec.decode(&packet.data, packet.pts)?;
		let mut frames = to_frames(video, pictures);
		video.attach_hdr(&mut frames);
		Ok(DecodeOut { value: frames })
	}

	fn flush(&self, state: &mut State) -> Result<DecodeOut> {
		let State::Video(video) = state else { return Ok(DecodeOut { value: Vec::new() }) };
		let pictures = match &mut video.private {
			CodecPrivate::Mpeg2(dec) => dec.flush(),
			_ => Vec::new(),
		};
		let mut frames = to_frames(video, pictures);
		video.attach_hdr(&mut frames);
		Ok(DecodeOut { value: frames })
	}
}
