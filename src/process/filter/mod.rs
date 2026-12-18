//! Filters between the decoder and the converter: FFmpeg's `libavfilter`
//! for the filters RMP has.
//!
//! | Filter | FFmpeg name | Kind |
//! | --- | --- | --- |
//! | [`Crop`] | `crop` | video, zero-copy |
//! | [`Pad`] | `pad` | video |
//! | [`Yadif`] | `yadif` (`deinterlace`) | video, temporal |
//! | [`Fps`] | `fps` | video, timing |
//! | [`Overlay`] | `overlay` | video, two inputs |
//! | [`Loudnorm`] | `loudnorm` | audio, EBU R128 |
//! | [`Scale`], [`Format`] | `scale`, `format` | video, size / pixel format |
//! | [`Flip`] | `hflip`, `vflip` | video |
//! | [`Tonemap`] | `tonemap` (+ the `zscale` steps around it) | video, HDR → SDR |
//! | [`Subtitles`] | `subtitles` | video, burn-in |
//! | [`FilterGraph`] | `split`, `hstack`, `vstack`, labels, `;` | graphs |
//!
//! Chains use FFmpeg's syntax (`-vf "crop=iw/2:ih/2,pad=iw+20:ih+20:10:10"`):
//! filters are separated by `,`, a filter's options follow `=` and are
//! separated by `:`, each either positional (in the filter's option order)
//! or `key=value`. A `'quoted'` string or a `\`-escaped character is taken
//! literally. As a convenience beyond FFmpeg, `,` and `:` inside
//! parentheses don't split, so `crop=min(iw\,ih):min(iw\,ih)` can be
//! written `crop=min(iw,ih):min(iw,ih)`. A linear chain may carry the
//! labels `[0:v]` (and `[1:v]` for `overlay`) in front and one output
//! label at the end; anything more (several chains, `split`, stacks, other
//! labels) is run as a [`FilterGraph`].
//!
//! A chain is configured once with its input ([`VideoLink`] or
//! [`AudioSpec`]), which gives the output a downstream encoder is set up
//! for, then fed frames; at the end of the stream, `flush` drains filters
//! that hold frames back (yadif's next field, fps's last frame, loudnorm's
//! look-ahead).

pub mod crop;
pub mod ebur128;
pub mod expr;
pub mod font;
pub mod fps;
pub mod graph;
pub mod loudnorm;
pub mod overlay;
pub mod pad;
pub mod planes;
pub mod scale;
pub mod subtitles;
pub mod tonemap;
pub mod yadif;

pub use crop::Crop;
pub use ebur128::{EbuR128, LoudnessStats};
pub use expr::Expr;
pub use fps::{Fps, Rounding};
pub use graph::FilterGraph;
pub use loudnorm::Loudnorm;
pub use overlay::{Overlay, VideoSource};
pub use pad::{Pad, parse_color};
pub use scale::{Flip, Format, Scale};
pub use subtitles::Subtitles;
pub use tonemap::Tonemap;
pub use yadif::Yadif;

use super::AudioSpec;
use crate::core::{AudioFrame, Pixel, TimeBase, VideoFrame};
use crate::message::{Message, Result};

/// What flows along a video link.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoLink {
	pub width: u32,
	pub height: u32,
	pub pixel: Pixel,
	/// One frame's duration (1/frame rate), when known.
	pub frame_time_base: Option<TimeBase>,
}

impl VideoLink {
	pub fn new(width: u32, height: u32, pixel: Pixel, frame_time_base: Option<TimeBase>) -> Self {
		Self { width, height, pixel, frame_time_base }
	}

	pub fn of(frame: &VideoFrame) -> Self {
		Self::new(frame.width, frame.height, frame.pixel.clone(), None)
	}

	fn matches(&self, frame: &VideoFrame) -> bool {
		self.width == frame.width && self.height == frame.height && self.pixel == frame.pixel
	}
}

/// A video filter: one input, one output.
pub trait VideoFilter: Send {
	fn name(&self) -> &'static str;

	/// Sets the filter up for `input` (called again if the input changes)
	/// and returns its output.
	fn configure(&mut self, input: &VideoLink) -> Result<VideoLink>;

	/// Filters one frame, appending what it produces to `out` (zero, one
	/// or more frames).
	fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()>;

	/// End of the stream: the frames still held back.
	fn flush(&mut self, _out: &mut Vec<VideoFrame>) -> Result<()> {
		Ok(())
	}

	/// For [`Overlay`]: the second input.
	fn set_source(&mut self, _source: Box<dyn VideoSource>) -> bool {
		false
	}

	/// Input files (1 and up) the filter reads besides the one it is fed.
	fn inputs_needed(&self) -> Vec<usize> {
		Vec::new()
	}

	/// Gives the filter input file `n`'s frames.
	fn set_input(&mut self, n: usize, source: Box<dyn VideoSource>) -> bool {
		n == 1 && self.set_source(source)
	}
}

/// An audio filter: one input, one output.
pub trait AudioFilter: Send {
	fn name(&self) -> &'static str;

	/// Sets the filter up for `input` and returns its output.
	fn configure(&mut self, input: &AudioSpec) -> Result<AudioSpec>;

	fn filter(&mut self, frame: AudioFrame, out: &mut Vec<AudioFrame>) -> Result<()>;

	fn flush(&mut self, _out: &mut Vec<AudioFrame>) -> Result<()> {
		Ok(())
	}

	/// A report for the user once the stream has ended (loudnorm's
	/// measurements), if the filter has one.
	fn report(&self) -> Option<String> {
		None
	}
}

/// One filter of a chain as written: its name and raw options.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilterDesc {
	pub name: String,
	/// `(key, value)`; `key` is `None` for a positional option.
	pub args: Vec<(Option<String>, String)>,
}

impl FilterDesc {
	/// Binds the options to a filter's option table: `table[i]` lists the
	/// names (the first is canonical) of the `i`-th positional option.
	/// Returns one value per table entry.
	pub fn bind(&self, table: &[&[&str]]) -> std::result::Result<Vec<Option<String>>, String> {
		let mut values = vec![None; table.len()];
		let mut named = false;
		for (position, (key, value)) in self.args.iter().enumerate() {
			let slot = match key {
				Some(k) => table.iter().position(|names| names.contains(&k.as_str())).ok_or_else(|| {
					let known: Vec<&str> = table.iter().map(|n| n[0]).collect();
					format!("{}: unknown option '{k}' (options: {})", self.name, known.join(", "))
				})?,
				// As FFmpeg: positional options come first, in table order.
				None if named => {
					return Err(format!("{}: option '{value}' needs a name (key=value)", self.name));
				}
				None if position >= table.len() => {
					return Err(format!("{}: too many options", self.name));
				}
				None => position,
			};
			named |= key.is_some();
			values[slot] = Some(value.clone());
		}
		Ok(values)
	}
}

/// Splits `text` on `sep` outside quotes, escapes and parentheses.
fn split_top(text: &str, seps: &[char]) -> std::result::Result<Vec<String>, String> {
	let mut parts = Vec::new();
	let mut cur = String::new();
	let mut depth = 0i32;
	let mut quoted = false;
	let mut chars = text.chars();
	while let Some(c) = chars.next() {
		match c {
			'\\' => {
				cur.push(c);
				if let Some(n) = chars.next() {
					cur.push(n);
				}
			}
			'\'' => {
				quoted = !quoted;
				cur.push(c);
			}
			'(' | '[' if !quoted => {
				depth += 1;
				cur.push(c);
			}
			')' | ']' if !quoted => {
				depth -= 1;
				cur.push(c);
			}
			c if !quoted && depth == 0 && seps.contains(&c) => parts.push(std::mem::take(&mut cur)),
			c => cur.push(c),
		}
	}
	if quoted {
		return Err(format!("unterminated quote in '{text}'"));
	}
	if depth != 0 {
		return Err(format!("unbalanced parentheses or brackets in '{text}'"));
	}
	parts.push(cur);
	Ok(parts)
}

/// Removes one level of quoting and escaping.
fn unquote(text: &str) -> String {
	let mut out = String::with_capacity(text.len());
	let mut quoted = false;
	let mut chars = text.chars();
	while let Some(c) = chars.next() {
		match c {
			'\'' => quoted = !quoted,
			'\\' if !quoted => {
				if let Some(n) = chars.next() {
					out.push(n);
				}
			}
			c => out.push(c),
		}
	}
	out
}

/// Strips `[label]`s at the start and end of one filter's text.
fn strip_labels(mut s: &str) -> &str {
	loop {
		s = s.trim();
		if let Some(rest) = s.strip_prefix('[')
			&& let Some(end) = rest.find(']')
		{
			s = &rest[end + 1..];
			continue;
		}
		if s.ends_with(']')
			&& let Some(start) = s.rfind('[')
		{
			s = &s[..start];
			continue;
		}
		return s;
	}
}

/// Parses a chain such as `crop=640:480,yadif,fps=fps=30`.
pub fn parse_chain(text: &str) -> std::result::Result<Vec<FilterDesc>, String> {
	if split_top(text, &[';'])?.len() > 1 {
		return Err("a chain can't contain ';' (use FilterGraph)".into());
	}
	let mut chain = Vec::new();
	for part in split_top(text, &[','])? {
		let part = strip_labels(&part);
		if part.is_empty() {
			return Err(format!("empty filter in '{text}'"));
		}
		let (name, args) = match split_top(part, &['='])?.as_slice() {
			[name] => (name.trim().to_string(), String::new()),
			_ => {
				let at = part.find('=').unwrap_or(part.len());
				(part[..at].trim().to_string(), part[at + 1..].to_string())
			}
		};
		if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
			return Err(format!("invalid filter name '{name}'"));
		}
		let mut desc = FilterDesc { name, args: Vec::new() };
		if !args.is_empty() {
			for arg in split_top(&args, &[':'])? {
				let pieces = split_top(&arg, &['='])?;
				if pieces.len() > 1 {
					let at = pieces[0].len();
					desc.args.push((Some(unquote(arg[..at].trim())), unquote(&arg[at + 1..])));
				} else {
					desc.args.push((None, unquote(&arg)));
				}
			}
		}
		chain.push(desc);
	}
	Ok(chain)
}

/// Builds one video filter from its description.
pub fn video_filter(desc: &FilterDesc) -> std::result::Result<Box<dyn VideoFilter>, String> {
	Ok(match desc.name.as_str() {
		"crop" => Box::new(Crop::from_desc(desc)?),
		"pad" => Box::new(Pad::from_desc(desc)?),
		"yadif" | "deinterlace" => Box::new(Yadif::from_desc(desc)?),
		"fps" => Box::new(Fps::from_desc(desc)?),
		"overlay" => Box::new(Overlay::from_desc(desc)?),
		"scale" => Box::new(Scale::from_desc(desc)?),
		"format" => Box::new(Format::from_desc(desc)?),
		"hflip" => Box::new(Flip::new(false)),
		"vflip" => Box::new(Flip::new(true)),
		"tonemap" => Box::new(Tonemap::from_desc(desc)?),
		"subtitles" => Box::new(Subtitles::from_desc(desc)?),
		"null" | "copy" => Box::new(Null),
		"split" | "hstack" | "vstack" => {
			return Err(format!("{}: only in a filter graph (-filter_complex)", desc.name));
		}
		other => {
			return Err(format!(
				"unknown video filter '{other}' (crop, pad, yadif, fps, overlay, scale, format, hflip, vflip, tonemap, subtitles; split, hstack, vstack in graphs)"
			));
		}
	})
}

/// Builds one audio filter from its description.
pub fn audio_filter(desc: &FilterDesc) -> std::result::Result<Box<dyn AudioFilter>, String> {
	Ok(match desc.name.as_str() {
		"loudnorm" => Box::new(Loudnorm::from_desc(desc)?),
		"anull" => Box::new(ANull),
		other => {
			return Err(format!(
				"unknown audio filter '{other}' (loudnorm; resample and remix with -ar / -ac)"
			));
		}
	})
}

/// `null`: passes frames through.
struct Null;

impl VideoFilter for Null {
	fn name(&self) -> &'static str {
		"null"
	}
	fn configure(&mut self, input: &VideoLink) -> Result<VideoLink> {
		Ok(input.clone())
	}
	fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
		out.push(frame);
		Ok(())
	}
}

/// `anull`: passes frames through.
struct ANull;

impl AudioFilter for ANull {
	fn name(&self) -> &'static str {
		"anull"
	}
	fn configure(&mut self, input: &AudioSpec) -> Result<AudioSpec> {
		Ok(*input)
	}
	fn filter(&mut self, frame: AudioFrame, out: &mut Vec<AudioFrame>) -> Result<()> {
		out.push(frame);
		Ok(())
	}
}

/// A linear chain of video filters (`-vf`).
pub struct VideoChain {
	filters: Vec<Box<dyn VideoFilter>>,
	input: Option<VideoLink>,
	output: Option<VideoLink>,
}

impl std::fmt::Debug for VideoChain {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		let names: Vec<&str> = self.filters.iter().map(|x| x.name()).collect();
		f.debug_struct("VideoChain").field("filters", &names).field("output", &self.output).finish()
	}
}

impl VideoChain {
	pub fn new(filters: Vec<Box<dyn VideoFilter>>) -> Self {
		Self { filters, input: None, output: None }
	}

	/// Parses and builds a `-vf` chain, or a filter graph (see
	/// [`graph`]) wrapped as a one-filter chain.
	pub fn parse(text: &str) -> std::result::Result<Self, String> {
		if graph::is_complex(text)? {
			return Ok(Self::new(vec![Box::new(FilterGraph::parse(text)?)]));
		}
		let filters =
			parse_chain(text)?.iter().map(video_filter).collect::<std::result::Result<_, _>>()?;
		Ok(Self::new(filters))
	}

	/// Input files (1 and up) the chain reads besides the one it is fed.
	pub fn inputs_needed(&self) -> Vec<usize> {
		let mut n: Vec<usize> = self.filters.iter().flat_map(|f| f.inputs_needed()).collect();
		n.sort_unstable();
		n.dedup();
		n
	}

	/// Gives input file `n` to the filter that reads it.
	pub fn set_input(&mut self, n: usize, source: Box<dyn VideoSource>) -> bool {
		match self.filters.iter_mut().find(|f| f.inputs_needed().contains(&n)) {
			Some(f) => f.set_input(n, source),
			None => false,
		}
	}

	pub fn is_empty(&self) -> bool {
		self.filters.is_empty()
	}

	/// Adds a filter at the end of the chain.
	pub fn append(&mut self, filter: Box<dyn VideoFilter>) {
		self.filters.push(filter);
		self.input = None;
		self.output = None;
	}

	pub fn names(&self) -> Vec<&'static str> {
		self.filters.iter().map(|f| f.name()).collect()
	}

	/// `true` if a filter takes a second input ([`Overlay`]).
	pub fn needs_source(&self) -> bool {
		self.filters.iter().any(|f| f.name() == "overlay")
	}

	/// Gives the second input to the chain's `overlay`. Returns `false` if
	/// there is none.
	pub fn set_source(&mut self, source: Box<dyn VideoSource>) -> bool {
		match self.filters.iter_mut().find(|f| f.name() == "overlay") {
			Some(f) => f.set_source(source),
			None => false,
		}
	}

	/// Configures every filter for `input`; returns the chain's output.
	pub fn configure(&mut self, input: &VideoLink) -> Result<VideoLink> {
		let mut link = input.clone();
		for f in &mut self.filters {
			link = f.configure(&link)?;
		}
		self.input = Some(input.clone());
		self.output = Some(link.clone());
		Ok(link)
	}

	pub fn output(&self) -> Option<&VideoLink> {
		self.output.as_ref()
	}

	fn run(&mut self, from: usize, frames: Vec<VideoFrame>) -> Result<Vec<VideoFrame>> {
		let mut frames = frames;
		for f in &mut self.filters[from..] {
			let mut next = Vec::with_capacity(frames.len());
			for frame in frames {
				f.filter(frame, &mut next)?;
			}
			frames = next;
		}
		Ok(frames)
	}

	/// Filters one frame. The chain is (re)configured from the frame
	/// itself when it isn't configured yet or the frame's size or format
	/// differ from the configured input.
	pub fn push(&mut self, frame: VideoFrame) -> Result<Vec<VideoFrame>> {
		match &self.input {
			Some(link) if link.matches(&frame) => {}
			Some(link) => {
				let link = VideoLink { frame_time_base: link.frame_time_base, ..VideoLink::of(&frame) };
				self.configure(&link)?;
			}
			None => {
				self.configure(&VideoLink::of(&frame))?;
			}
		}
		self.run(0, vec![frame])
	}

	/// End of the stream: drains each filter in turn through the rest.
	pub fn flush(&mut self) -> Result<Vec<VideoFrame>> {
		let mut out = Vec::new();
		for i in 0..self.filters.len() {
			let mut held = Vec::new();
			self.filters[i].flush(&mut held)?;
			let mut frames = self.run(i + 1, held)?;
			out.append(&mut frames);
		}
		Ok(out)
	}
}

/// A linear chain of audio filters (`-af`).
pub struct AudioChain {
	filters: Vec<Box<dyn AudioFilter>>,
	input: Option<AudioSpec>,
}

impl std::fmt::Debug for AudioChain {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		let names: Vec<&str> = self.filters.iter().map(|x| x.name()).collect();
		f.debug_struct("AudioChain").field("filters", &names).finish()
	}
}

impl AudioChain {
	pub fn new(filters: Vec<Box<dyn AudioFilter>>) -> Self {
		Self { filters, input: None }
	}

	/// Parses and builds an `-af` chain.
	pub fn parse(text: &str) -> std::result::Result<Self, String> {
		let filters =
			parse_chain(text)?.iter().map(audio_filter).collect::<std::result::Result<_, _>>()?;
		Ok(Self::new(filters))
	}

	pub fn is_empty(&self) -> bool {
		self.filters.is_empty()
	}

	pub fn configure(&mut self, input: &AudioSpec) -> Result<AudioSpec> {
		let mut spec = *input;
		for f in &mut self.filters {
			spec = f.configure(&spec)?;
		}
		self.input = Some(*input);
		Ok(spec)
	}

	fn run(&mut self, from: usize, frames: Vec<AudioFrame>) -> Result<Vec<AudioFrame>> {
		let mut frames = frames;
		for f in &mut self.filters[from..] {
			let mut next = Vec::with_capacity(frames.len());
			for frame in frames {
				f.filter(frame, &mut next)?;
			}
			frames = next;
		}
		Ok(frames)
	}

	/// Filters one frame (configuring the chain from it the first time).
	pub fn push(&mut self, frame: AudioFrame) -> Result<Vec<AudioFrame>> {
		let spec = AudioSpec::of(&frame);
		match self.input {
			Some(s) if s.sample_rate == spec.sample_rate && s.channels == spec.channels => {}
			Some(_) => {
				return Err(Message::Other("audio filters: the sample rate or channel count changed"));
			}
			None => {
				self.configure(&spec)?;
			}
		}
		self.run(0, vec![frame])
	}

	pub fn flush(&mut self) -> Result<Vec<AudioFrame>> {
		let mut out = Vec::new();
		for i in 0..self.filters.len() {
			let mut held = Vec::new();
			self.filters[i].flush(&mut held)?;
			let mut frames = self.run(i + 1, held)?;
			out.append(&mut frames);
		}
		Ok(out)
	}

	/// Reports of the filters that have one (after [`Self::flush`]).
	pub fn reports(&self) -> Vec<String> {
		self.filters.iter().filter_map(|f| f.report()).collect()
	}
}

/// Parses a number option, naming the filter and option in errors.
pub(crate) fn number<T: std::str::FromStr>(
	filter: &str,
	option: &str,
	value: &str,
) -> std::result::Result<T, String> {
	value.trim().parse().map_err(|_| format!("{filter}: invalid {option} '{value}'"))
}

/// Parses a boolean option (`1`/`0`, `true`/`false`, `yes`/`no`).
pub(crate) fn boolean(
	filter: &str,
	option: &str,
	value: &str,
) -> std::result::Result<bool, String> {
	match value.trim() {
		"1" | "true" | "yes" | "on" => Ok(true),
		"0" | "false" | "no" | "off" => Ok(false),
		_ => Err(format!("{filter}: invalid {option} '{value}' (expected 0 or 1)")),
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn args(d: &FilterDesc) -> Vec<(Option<&str>, &str)> {
		d.args.iter().map(|(k, v)| (k.as_deref(), v.as_str())).collect()
	}

	#[test]
	fn parses_ffmpeg_chains() {
		let c =
			parse_chain("crop=iw/2:ih/2,pad=w=iw+20:h=ih+20:x=10:y=10:color=red@0.5,yadif").unwrap();
		assert_eq!(c.len(), 3);
		assert_eq!(c[0].name, "crop");
		assert_eq!(args(&c[0]), vec![(None, "iw/2"), (None, "ih/2")]);
		assert_eq!(args(&c[1])[4], (Some("color"), "red@0.5"));
		assert!(c[2].args.is_empty());
		// Escapes, quotes, parentheses and labels.
		let c = parse_chain("[0:v][1:v]overlay='W-w':min(H\\,10)[out]").unwrap();
		assert_eq!(c[0].name, "overlay");
		assert_eq!(args(&c[0]), vec![(None, "W-w"), (None, "min(H,10)")]);
		let c = parse_chain("crop=min(iw,ih):min(iw,ih)").unwrap();
		assert_eq!(args(&c[0]), vec![(None, "min(iw,ih)"), (None, "min(iw,ih)")]);
		let c = parse_chain("fps=fps=30000/1001:round=down").unwrap();
		assert_eq!(args(&c[0]), vec![(Some("fps"), "30000/1001"), (Some("round"), "down")]);
	}

	#[test]
	fn rejects_bad_chains() {
		assert!(parse_chain("crop=1:2,,yadif").is_err());
		assert!(parse_chain("a;b").is_err());
		assert!(parse_chain("crop='1").is_err());
		assert!(parse_chain("crop=(1").is_err());
		assert!(VideoChain::parse("blur").is_err());
		assert!(VideoChain::parse("crop=foo").is_err());
		assert!(AudioChain::parse("crop").is_err());
	}

	#[test]
	fn binds_positional_and_named_options() {
		let d = &parse_chain("pad=640:480:y=10").unwrap()[0];
		let table: &[&[&str]] = &[&["width", "w"], &["height", "h"], &["x"], &["y"]];
		let v = d.bind(table).unwrap();
		assert_eq!(v, vec![Some("640".into()), Some("480".into()), None, Some("10".into())]);
		let d = &parse_chain("pad=640:h=480:10").unwrap()[0];
		assert!(d.bind(table).is_err());
		let d = &parse_chain("pad=1:2:3:4:5").unwrap()[0];
		assert!(d.bind(table).is_err());
		let d = &parse_chain("pad=a=1").unwrap()[0];
		assert!(d.bind(table).is_err());
	}
}
