use crate::container::segment::StreamingOptions;
use crate::container::{dash, hls};
use crate::core::{Metadata, Packet, StreamSet, Time};
use crate::{container, message::*};
use crate::{core::Demuxer, io::*};

pub struct Input {
	demuxer: Box<dyn Demuxer>,
}

impl Input {
	/// Opens a file or URL. HLS playlists (`.m3u8`) and DASH manifests
	/// (`.mpd`) are recognised by their content and played with the default
	/// [`StreamingOptions`].
	pub fn open(input: impl AsRef<str>) -> Result<Self> {
		Self::open_with(input, &StreamingOptions::default())
	}

	/// [`open`](Self::open), with the rendition choice for streaming
	/// manifests.
	pub fn open_with(input: impl AsRef<str>, options: &StreamingOptions) -> Result<Self> {
		let location = input.as_ref();
		Self::from_io(open_io(location)?, location, options)
	}

	/// Adds the closed captions in the video as subtitle streams
	/// (`eia_608`, and `eia_708` when present); see
	/// [`container::captions`].
	pub fn with_captions(self) -> Result<Self> {
		Ok(Self { demuxer: Box::new(container::captions::CaptionDemuxer::new(self.demuxer)?) })
	}

	/// Like [`Self::with_captions`], with the captions decoded into
	/// `subrip` streams (for writing `.srt`, `.vtt` or Matroska).
	pub fn with_decoded_captions(self) -> Result<Self> {
		Ok(Self { demuxer: Box::new(container::captions::CaptionDemuxer::decoded(self.demuxer)?) })
	}

	fn from_io(io: Box<dyn Io>, location: &str, options: &StreamingOptions) -> Result<Self> {
		let mut io = io;
		let mut buffer = vec![0u8; 4096];
		let mut size = 0;
		// Short reads (HTTP chunks) are retried so detection sees 4 KiB.
		while size < buffer.len() {
			let n = io.read(&mut buffer[size..])?;
			if n == 0 {
				break;
			}
			size += n;
		}
		buffer.truncate(size);

		if hls::looks_like_m3u8(&buffer) {
			return Ok(Self { demuxer: Box::new(hls::open(location, options)?) });
		}
		if dash::looks_like_mpd(&buffer) {
			return Ok(Self { demuxer: Box::new(dash::open(location, options)?) });
		}

		io.seek(0)?;

		if container::vobsub::looks_like_idx(&buffer) {
			// The subpictures are in the `.sub` file next to the index.
			let sub = container::vobsub::sub_location(location)
				.ok_or(Message::Container("vobsub: can't name the .sub file of this index"))?;
			return Ok(Self {
				demuxer: Box::new(container::vobsub::VobSubDemuxer::new(io, open_io(&sub)?)?),
			});
		}

		let demuxer = container::detect(&buffer[..], io)?;
		Ok(Self { demuxer })
	}
}

/// A file or URL for reading.
fn open_io(location: &str) -> Result<Box<dyn Io>> {
	Ok(match source::parse_source(location)? {
		source::Source::File(path) => Box::new(File::open(path)?),
		source::Source::Url(url) => Box::new(HttpIo::open(&url)?),
	})
}

impl Demuxer for Input {
	#[inline(always)]
	fn read(&mut self) -> Result<Option<Packet>> {
		self.demuxer.read()
	}

	#[inline(always)]
	fn streams(&self) -> &StreamSet {
		self.demuxer.streams()
	}

	#[inline(always)]
	fn metadata(&self) -> &Metadata {
		self.demuxer.metadata()
	}

	#[inline(always)]
	fn seek(&mut self, time: f64) -> Result<()> {
		self.demuxer.seek(time)
	}

	#[inline(always)]
	fn duration(&self) -> Time {
		self.demuxer.duration()
	}
}
