//! CEA-708 (DTVCC) digital television captions, one caption service.
//!
//! FFmpeg has no CEA-708 decoder (its `cc_dec` skips 708 data), so this
//! follows CEA-708-E directly: `cc_data` pairs of type 3 (packet start)
//! and 2 (continuation) build caption channel packets; their service
//! blocks for the chosen service run the window commands (§8.10), and the
//! text of the visible windows, ordered by priority and position, becomes
//! the cue. As for CEA-608 a cue is emitted once the screen changes again
//! (or the stream ends), so it carries its end time.
//!
//! Pen and window styles (colours, fonts, borders, justification) are
//! parsed for their lengths but not rendered: the output is plain text.

const WINDOWS: usize = 8;
/// CEA-708 allows up to 15 rows and 42 columns (32 for 4:3).
const MAX_ROWS: usize = 15;
const MAX_COLUMNS: usize = 42;

#[derive(Debug, Clone, Default)]
struct Window {
	defined: bool,
	visible: bool,
	priority: u8,
	anchor_vertical: u8,
	anchor_horizontal: u8,
	rows: usize,
	columns: usize,
	text: Vec<Vec<char>>,
	pen_row: usize,
	pen_column: usize,
}

impl Window {
	fn clear(&mut self) {
		self.text = vec![Vec::new(); self.rows];
		self.pen_row = 0;
		self.pen_column = 0;
	}

	fn put(&mut self, c: char) {
		if self.rows == 0 {
			return;
		}
		if self.pen_column >= self.columns {
			self.carriage_return();
		}
		let row = &mut self.text[self.pen_row];
		if row.len() <= self.pen_column {
			row.resize(self.pen_column + 1, ' ');
		}
		row[self.pen_column] = c;
		self.pen_column += 1;
	}

	fn carriage_return(&mut self) {
		self.pen_column = 0;
		if self.pen_row + 1 < self.rows {
			self.pen_row += 1;
		} else if self.rows > 0 {
			self.text.remove(0);
			self.text.push(Vec::new());
		}
	}

	fn rendered(&self) -> Vec<String> {
		self
			.text
			.iter()
			.map(|r| r.iter().collect::<String>().trim_end().to_string())
			.filter(|r| !r.trim().is_empty())
			.collect()
	}
}

/// A cue: the visible text between two screen changes.
#[derive(Debug, Clone, PartialEq)]
pub struct Event<T> {
	pub start: Option<T>,
	pub end: Option<T>,
	/// Rows of the visible windows, joined by `\n`.
	pub text: String,
}

/// Decoder state for one service (1 = primary language).
#[derive(Debug, Clone)]
pub struct Cea708<T> {
	service: u8,
	packet: Vec<u8>,
	windows: [Window; WINDOWS],
	current: usize,
	/// The visible text and when it appeared.
	shown: String,
	shown_at: Option<T>,
}

impl<T: Copy> Cea708<T> {
	pub fn new(service: u8) -> Self {
		Self {
			service: service.clamp(1, 63),
			packet: Vec::new(),
			windows: Default::default(),
			current: 0,
			shown: String::new(),
			shown_at: None,
		}
	}

	/// Feeds the `cc_data` triplets of one picture shown at `time`.
	pub fn decode(&mut self, cc_data: &[u8], time: Option<T>) -> Vec<Event<T>> {
		for t in cc_data.chunks_exact(3) {
			let (valid, cc_type) = (t[0] & 4 != 0, t[0] & 3);
			if !valid || cc_type < 2 {
				continue;
			}
			if cc_type == 3 {
				self.finish_packet();
				self.packet.clear();
			} else if self.packet.is_empty() {
				// A continuation without a start: wait for the next start.
				continue;
			}
			self.packet.extend_from_slice(&t[1..3]);
			if self.packet_complete() {
				self.finish_packet();
				self.packet.clear();
			}
		}
		self.screen_change(time).into_iter().collect()
	}

	/// The cue on screen at the end of the stream (no end time).
	pub fn flush(&mut self) -> Option<Event<T>> {
		self.finish_packet();
		self.packet.clear();
		let text = std::mem::take(&mut self.shown);
		(!text.is_empty()).then_some(Event { start: self.shown_at, end: None, text })
	}

	fn packet_size(&self) -> Option<usize> {
		let code = usize::from(*self.packet.first()? & 0x3f);
		Some(if code == 0 { 128 } else { code * 2 })
	}

	fn packet_complete(&self) -> bool {
		self.packet_size().is_some_and(|n| self.packet.len() >= n)
	}

	fn finish_packet(&mut self) {
		let Some(size) = self.packet_size() else { return };
		let packet = std::mem::take(&mut self.packet);
		let data = &packet[1..size.min(packet.len())];
		let mut at = 0;
		while at < data.len() {
			let header = data[at];
			at += 1;
			let mut service = header >> 5;
			let size = usize::from(header & 0x1f);
			if service == 7 {
				let Some(&ext) = data.get(at) else { break };
				service = ext & 0x3f;
				at += 1;
			}
			if service == 0 && size == 0 {
				break; // null block: padding to the end
			}
			let end = (at + size).min(data.len());
			if service == self.service {
				self.service_block(&data[at..end]);
			}
			at = end;
		}
		self.packet = packet;
		self.packet.clear();
	}

	fn window(&mut self) -> &mut Window {
		&mut self.windows[self.current]
	}

	fn service_block(&mut self, b: &[u8]) {
		let mut i = 0;
		while i < b.len() {
			let c = b[i];
			i += 1;
			// Bytes of parameters each code takes, then what it does.
			let need = |n: usize| (i + n <= b.len()).then(|| &b[i..i + n]);
			match c {
				// C0
				0x00 | 0x03 => {}
				0x08 => {
					let w = self.window();
					if w.pen_column > 0 {
						w.pen_column -= 1;
						if let Some(r) = w.text.get_mut(w.pen_row)
							&& w.pen_column < r.len()
						{
							r[w.pen_column] = ' ';
						}
					}
				}
				0x0c => self.window().clear(),
				0x0d => self.window().carriage_return(),
				0x0e => {
					let w = self.window();
					if let Some(r) = w.text.get_mut(w.pen_row) {
						r.clear();
					}
					w.pen_column = 0;
				}
				0x10 => {
					// EXT1: the extended code space.
					let Some(&e) = b.get(i) else { return };
					i += 1;
					match e {
						0x00..=0x07 => {}
						0x08..=0x0f => i += 1,
						0x10..=0x17 => i += 2,
						0x18..=0x1f => i += 3,
						0x20..=0x7f => {
							if let Some(ch) = g2(e) {
								self.window().put(ch);
							}
						}
						0x80..=0x87 => i += 4,
						0x88..=0x8f => i += 5,
						0x90..=0x9f => i += 1 + b.get(i).map_or(0, |&n| usize::from(n & 0x3f)),
						// G3: only the [CC] icon is defined.
						0xa0..=0xff => {}
					}
				}
				0x11..=0x17 => i += 1,
				0x01..=0x02 | 0x04..=0x07 | 0x09..=0x0b | 0x0f => {}
				0x18..=0x1f => i += 2,
				// G0, with 0x7F as the music note.
				0x20..=0x7e => self.window().put(char::from(c)),
				0x7f => self.window().put('\u{266a}'),
				// C1: window commands.
				0x80..=0x87 => self.current = usize::from(c - 0x80),
				0x88..=0x8c => {
					let Some(p) = need(1) else { return };
					let mask = p[0];
					i += 1;
					for (n, w) in self.windows.iter_mut().enumerate() {
						if mask & (1 << n) == 0 || !w.defined {
							continue;
						}
						match c {
							0x88 => w.clear(),
							0x89 => w.visible = true,
							0x8a => w.visible = false,
							0x8b => w.visible = !w.visible,
							_ => *w = Window::default(),
						}
					}
				}
				0x8d => i += 1, // DLY: delays are ignored (cues use picture times)
				0x8e => {}
				0x8f => {
					self.windows = Default::default();
					self.current = 0;
				}
				0x90 => i += 2,
				0x91 => i += 3,
				0x92 => {
					let Some(p) = need(2) else { return };
					let (row, col) = (usize::from(p[0] & 0x0f), usize::from(p[1] & 0x3f));
					i += 2;
					let w = self.window();
					if row < w.rows {
						w.pen_row = row;
					}
					w.pen_column = col.min(w.columns.saturating_sub(1));
				}
				0x93..=0x96 => {}
				0x97 => i += 4,
				0x98..=0x9f => {
					let Some(p) = need(6) else { return };
					i += 6;
					self.current = usize::from(c - 0x98);
					let w = &mut self.windows[self.current];
					let rows = usize::from(p[3] & 0x0f) + 1;
					let columns = usize::from(p[4] & 0x3f) + 1;
					let fresh = !w.defined;
					w.defined = true;
					w.visible = p[0] & 0x20 != 0;
					w.priority = p[0] & 0x07;
					w.anchor_vertical = p[1] & 0x7f;
					w.anchor_horizontal = p[2];
					w.rows = rows.min(MAX_ROWS);
					w.columns = columns.min(MAX_COLUMNS);
					if fresh {
						w.clear();
					} else {
						w.text.resize(w.rows, Vec::new());
						w.pen_row = w.pen_row.min(w.rows - 1);
					}
				}
				// G1: Latin-1.
				0xa0..=0xff => self.window().put(char::from(c)),
			}
		}
	}

	/// The visible text now: windows by priority (0 is highest, drawn on
	/// top, so last), then top to bottom, left to right.
	fn screen(&self) -> String {
		let mut visible: Vec<&Window> =
			self.windows.iter().filter(|w| w.defined && w.visible).collect();
		visible
			.sort_by_key(|w| (std::cmp::Reverse(w.priority), w.anchor_vertical, w.anchor_horizontal));
		visible.iter().flat_map(|w| w.rendered()).collect::<Vec<_>>().join("\n")
	}

	fn screen_change(&mut self, time: Option<T>) -> Option<Event<T>> {
		let now = self.screen();
		if now == self.shown {
			return None;
		}
		let old = std::mem::replace(&mut self.shown, now);
		let start = std::mem::replace(&mut self.shown_at, time);
		(!old.is_empty()).then_some(Event { start, end: time, text: old })
	}
}

/// The G2 characters CEA-708 defines (after EXT1).
fn g2(c: u8) -> Option<char> {
	Some(match c {
		0x20 => ' ',
		0x21 => '\u{a0}',
		0x25 => '\u{2026}',
		0x2a => '\u{160}',
		0x2c => '\u{152}',
		0x30 => '\u{2588}',
		0x31 => '\u{2018}',
		0x32 => '\u{2019}',
		0x33 => '\u{201c}',
		0x34 => '\u{201d}',
		0x35 => '\u{2022}',
		0x39 => '\u{2122}',
		0x3a => '\u{161}',
		0x3c => '\u{153}',
		0x3d => '\u{2120}',
		0x3f => '\u{178}',
		0x76 => '\u{215b}',
		0x77 => '\u{215c}',
		0x78 => '\u{215d}',
		0x79 => '\u{215e}',
		0x7a => '\u{2502}',
		0x7b => '\u{2510}',
		0x7c => '\u{2514}',
		0x7d => '\u{2500}',
		0x7e => '\u{2518}',
		0x7f => '\u{250c}',
		_ => return None,
	})
}

#[cfg(test)]
pub(crate) mod tests {
	use super::*;

	/// `cc_data` carrying one caption channel packet with `service_data`
	/// for service 1.
	pub fn dtvcc(seq: u8, service_data: &[u8]) -> Vec<u8> {
		let mut body = vec![(1 << 5) | service_data.len() as u8];
		body.extend_from_slice(service_data);
		let mut size = body.len() + 1;
		size += size % 2;
		let mut packet = vec![(seq << 6) | (size / 2) as u8];
		packet.extend(body);
		packet.resize(size, 0);
		packet
			.chunks(2)
			.enumerate()
			.flat_map(|(i, p)| [if i == 0 { 0xff } else { 0xfe }, p[0], p[1]])
			.collect()
	}

	/// DF0: visible, 2 rows x 32 columns, anchored low.
	pub const DEFINE_WINDOW_0: [u8; 7] = [0x98, 0x20, 0x40, 0x00, 0x01, 0x1f, 0x00];

	#[test]
	fn text_in_a_visible_window_becomes_a_cue() {
		let mut d = Cea708::<u32>::new(1);
		let mut s = DEFINE_WINDOW_0.to_vec();
		s.extend(b"Hello");
		s.push(0x0d);
		s.extend(b"world");
		s.extend([0x10, 0x25]); // …
		assert!(d.decode(&dtvcc(0, &s), Some(10)).is_empty());
		// Clear window 0 at 40: the cue ends.
		let ev = d.decode(&dtvcc(1, &[0x88, 0x01]), Some(40));
		assert_eq!(
			ev,
			vec![Event { start: Some(10), end: Some(40), text: "Hello\nworld\u{2026}".into() }]
		);
		assert!(d.flush().is_none());
	}

	#[test]
	fn hidden_windows_and_other_services_are_not_shown() {
		let mut d = Cea708::<u32>::new(1);
		let mut s = DEFINE_WINDOW_0.to_vec();
		s[1] = 0x00; // not visible
		s.extend(b"Later");
		assert!(d.decode(&dtvcc(0, &s), Some(0)).is_empty());
		// Service 2 data is ignored.
		let mut other = dtvcc(1, b"nope");
		other[2] = (other[2] & 0x1f) | (2 << 5);
		assert!(d.decode(&other, Some(1)).is_empty());
		// DSW shows window 0; TGW at 9 hides it again.
		assert!(d.decode(&dtvcc(2, &[0x89, 0x01]), Some(5)).is_empty());
		let ev = d.decode(&dtvcc(3, &[0x8b, 0x01]), Some(9));
		assert_eq!(ev[0].text, "Later");
		assert_eq!((ev[0].start, ev[0].end), (Some(5), Some(9)));
	}

	#[test]
	fn packets_span_pictures_and_rows_scroll() {
		let mut d = Cea708::<u32>::new(1);
		let mut s = DEFINE_WINDOW_0.to_vec();
		s.extend(b"one\rtwo\rthree");
		let cc = dtvcc(0, &s);
		let (a, b) = cc.split_at(6);
		assert!(d.decode(a, Some(0)).is_empty());
		assert!(d.decode(b, Some(1)).is_empty());
		assert_eq!(d.flush().unwrap().text, "two\nthree");
	}
}
