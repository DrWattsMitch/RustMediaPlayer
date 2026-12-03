use crate::Message;
use crate::container;
use crate::container::interleave::Interleaver;
use crate::core::{Hint, Metadata, Packet, Stream};
use crate::io::File;
use crate::message::Result;
use crate::{core::Muxer, io::Io};
use std::path::PathBuf;

pub struct Output {
	path: PathBuf,
	io: Option<Box<dyn Io>>,
	called: bool,
	metadata: Metadata,
	muxer: Option<Box<dyn Muxer>>,
	/// Container forced by name (`mkv`, `ogg`, ...) instead of the extension.
	format: Option<String>,
	/// Container options set before the muxer exists, applied when it is
	/// created.
	options: Vec<(String, String)>,
	/// Puts packets in DTS order across streams before the muxer sees them
	/// (FFmpeg's `av_interleaved_write_frame`). `None` writes them as they
	/// come ([`Output::set_interleaved`]).
	interleaver: Option<Interleaver>,
}

impl Output {
	fn ensure_file(&mut self) -> Result<()> {
		if self.io.is_none() {
			let io = File::create(&self.path)?;
			self.io = Some(Box::new(io));
		}
		Ok(())
	}

	fn ensure_muxer(&mut self, _stream: Option<&Stream>) -> Result<()> {
		if self.muxer.is_some() {
			return Ok(());
		}
		// HLS writes a playlist and segment files beside it, not one file.
		if self
			.extension()
			.is_some_and(|e| e.eq_ignore_ascii_case("m3u8") || e.eq_ignore_ascii_case("hls"))
		{
			let mut muxer = container::hls::muxer::HlsMuxer::create(&self.path)?;
			muxer.set_metadata(self.metadata.clone())?;
			for (key, value) in &self.options {
				muxer.set_option(key, value)?;
			}
			self.muxer = Some(Box::new(muxer));
			return Ok(());
		}
		self.ensure_file()?;

		// auto infer based of codec?
		let extension = self.extension();
		let hint = Hint { extension, ..Default::default() };
		// todo: take io?
		let muxer = container::select_muxer(hint, self.io.take().unwrap())?;
		let muxer = self.muxer.insert(muxer);
		muxer.set_metadata(self.metadata.clone())?;
		for (key, value) in &self.options {
			muxer.set_option(key, value)?;
		}
		Ok(())
	}

	fn muxer(&mut self, stream: Option<&Stream>) -> Result<&mut dyn Muxer> {
		self.ensure_muxer(stream)?;

		if let Some(muxer) = self.muxer.as_deref_mut() {
			return Ok(muxer);
		}

		Err(Message::Other("muxer not ready"))
	}

	/// Writes every packet still in the interleaving queue.
	fn drain(&mut self) -> Result<()> {
		let (Some(queue), Some(muxer)) = (self.interleaver.as_mut(), self.muxer.as_deref_mut()) else {
			return Ok(());
		};
		while let Some(p) = queue.flush() {
			muxer.write(p)?;
		}
		Ok(())
	}

	fn extension(&self) -> Option<String> {
		if let Some(format) = &self.format {
			return Some(format.clone());
		}
		self.path.extension().and_then(|e| e.to_str()).map(|s| s.to_string())
	}

	pub fn create(path: impl AsRef<std::path::Path>) -> Result<Self> {
		let path = path.as_ref().to_path_buf();
		Ok(Self {
			path,
			io: None,
			called: false,
			metadata: Metadata::default(),
			muxer: None,
			format: None,
			options: Vec::new(),
			interleaver: Some(Interleaver::new()),
		})
	}

	/// Whether packets are interleaved in DTS order across streams before
	/// they reach the muxer (the default, like FFmpeg's
	/// `av_interleaved_write_frame`), or written as they come (FFmpeg's
	/// `av_write_frame`). Interleaving makes the output depend only on each
	/// stream's packets, not on how they arrived relative to each other
	/// (decoder and encoder delays). Set it before the first packet.
	pub fn set_interleaved(&mut self, on: bool) {
		if on != self.interleaver.is_some() && !self.called {
			self.interleaver = on.then(Interleaver::new);
		}
	}

	/// Like [`Output::create`], with the container named explicitly (an
	/// extension such as `mkv`, `webm`, `ogg`, `flac`), as FFmpeg's `-f`.
	pub fn create_as(path: impl AsRef<std::path::Path>, format: &str) -> Result<Self> {
		let mut output = Self::create(path)?;
		output.format = Some(format.to_ascii_lowercase());
		Ok(output)
	}
}

impl Muxer for Output {
	fn set_metadata(&mut self, metadata: Metadata) -> Result<()> {
		self.metadata = metadata.clone();
		if let Some(muxer) = self.muxer.as_deref_mut() {
			muxer.set_metadata(metadata)?;
		}
		Ok(())
	}

	fn metadata(&self) -> &Metadata {
		&self.metadata
	}

	/// Kept until the muxer is created (on the first `add`), then passed on.
	fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
		match self.muxer.as_deref_mut() {
			Some(muxer) => muxer.set_option(key, value),
			None => {
				self.options.push((key.to_string(), value.to_string()));
				Ok(())
			}
		}
	}

	fn add(&mut self, stream: &Stream) -> Result<usize> {
		let index = self.muxer(Some(stream))?.add(stream)?;
		if let Some(queue) = self.interleaver.as_mut() {
			queue.add_stream(stream.id, stream.kind);
		}
		Ok(index)
	}

	fn write(&mut self, packet: Packet) -> Result<()> {
		self.called = true;
		self.ensure_muxer(None)?;
		let Some(muxer) = self.muxer.as_deref_mut() else {
			return Err(Message::Other("muxer not ready"));
		};
		let Some(queue) = self.interleaver.as_mut() else {
			return muxer.write(packet);
		};
		queue.push(packet);
		while let Some(p) = queue.pop() {
			muxer.write(p)?;
		}
		Ok(())
	}

	fn finish(&mut self) -> Result<()> {
		// todo: make sense?
		if !self.called {
			return Ok(());
		}
		self.ensure_muxer(None)?;
		self.drain()?;
		self.muxer(None)?.finish()
	}
}
