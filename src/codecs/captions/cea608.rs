//! CEA-608 (EIA-608) line-21 captions: FFmpeg's `ccaption_dec.c`, in its
//! default buffered mode, producing the same ASS events.
//!
//! The decoder keeps two 15x32 screens (displayed and non-displayed, for
//! pop-on captions) and turns each byte pair of the selected field into
//! screen edits. A cue is emitted when the displayed text is replaced
//! (end of caption, erase, carriage return), timed from the previous
//! change to this one, so cues come out one change late, as in FFmpeg.

const ROWS: usize = 15;
const COLUMNS: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
	PopOn,
	PaintOn,
	RollUp,
	Text,
}

// Colours (FFmpeg `cc_color_code`).
const WHITE: u8 = 0;
const GREEN: u8 = 1;
const BLUE: u8 = 2;
const CYAN: u8 = 3;
const RED: u8 = 4;
const YELLOW: u8 = 5;
const MAGENTA: u8 = 6;
const BLACK: u8 = 8;

// Fonts.
const REGULAR: u8 = 0;
const ITALICS: u8 = 1;
const UNDERLINED: u8 = 2;
const UNDERLINED_ITALICS: u8 = 3;

// Character sets.
const BASIC: u8 = 0;
const SPECIAL: u8 = 1;
const EXTENDED_SPANISH_FRENCH: u8 = 2;
const EXTENDED_PORTUGUESE_GERMAN: u8 = 3;

/// The characters each set draws differently from ASCII.
fn charset_override(set: u8, c: u8) -> Option<&'static str> {
	Some(match (set, c) {
		(BASIC, 0x27) => "\u{2019}",
		(BASIC, 0x2a) => "\u{e1}",
		(BASIC, 0x5c) => "\u{e9}",
		(BASIC, 0x5e) => "\u{ed}",
		(BASIC, 0x5f) => "\u{f3}",
		(BASIC, 0x60) => "\u{fa}",
		(BASIC, 0x7b) => "\u{e7}",
		(BASIC, 0x7c) => "\u{f7}",
		(BASIC, 0x7d) => "\u{d1}",
		(BASIC, 0x7e) => "\u{f1}",
		(BASIC, 0x7f) => "\u{2588}",
		(SPECIAL, 0x30..=0x3f) => [
			"\u{ae}", "\u{b0}", "\u{bd}", "\u{bf}", "\u{2122}", "\u{a2}", "\u{a3}", "\u{266a}", "\u{e0}",
			"\u{a0}", "\u{e8}", "\u{e2}", "\u{ea}", "\u{ee}", "\u{f4}", "\u{fb}",
		][usize::from(c - 0x30)],
		(EXTENDED_SPANISH_FRENCH, 0x20..=0x3f) => [
			"\u{c1}", "\u{c9}", "\u{d3}", "\u{da}", "\u{dc}", "\u{fc}", "\u{b4}", "\u{a1}", "*",
			"\u{2018}", "-", "\u{a9}", "\u{2120}", "\u{b7}", "\u{201c}", "\u{201d}", "\u{c0}", "\u{c2}",
			"\u{c7}", "\u{c8}", "\u{ca}", "\u{cb}", "\u{eb}", "\u{ce}", "\u{cf}", "\u{ef}", "\u{d4}",
			"\u{d9}", "\u{f9}", "\u{db}", "\u{ab}", "\u{bb}",
		][usize::from(c - 0x20)],
		(EXTENDED_PORTUGUESE_GERMAN, 0x20..=0x3f) => [
			"\u{c3}", "\u{e3}", "\u{cd}", "\u{cc}", "\u{ec}", "\u{d2}", "\u{f2}", "\u{d5}", "\u{f5}",
			"{", "}", "\\", "^", "_", "|", "~", "\u{c4}", "\u{e4}", "\u{d6}", "\u{f6}", "\u{df}",
			"\u{a5}", "\u{a4}", "\u{a6}", "\u{c5}", "\u{e5}", "\u{d8}", "\u{f8}", "\u{250c}", "\u{2510}",
			"\u{2514}", "\u{2518}",
		][usize::from(c - 0x20)],
		_ => return None,
	})
}

const BG_ATTRIBS: [u8; 8] = [WHITE, GREEN, BLUE, CYAN, RED, YELLOW, MAGENTA, BLACK];

/// Preamble address code / mid-row attributes: (colour, font, indent).
const PAC2_ATTRIBS: [(u8, u8, u8); 32] = [
	(WHITE, REGULAR, 0),
	(WHITE, UNDERLINED, 0),
	(GREEN, REGULAR, 0),
	(GREEN, UNDERLINED, 0),
	(BLUE, REGULAR, 0),
	(BLUE, UNDERLINED, 0),
	(CYAN, REGULAR, 0),
	(CYAN, UNDERLINED, 0),
	(RED, REGULAR, 0),
	(RED, UNDERLINED, 0),
	(YELLOW, REGULAR, 0),
	(YELLOW, UNDERLINED, 0),
	(MAGENTA, REGULAR, 0),
	(MAGENTA, UNDERLINED, 0),
	(WHITE, ITALICS, 0),
	(WHITE, UNDERLINED_ITALICS, 0),
	(WHITE, REGULAR, 0),
	(WHITE, UNDERLINED, 0),
	(WHITE, REGULAR, 4),
	(WHITE, UNDERLINED, 4),
	(WHITE, REGULAR, 8),
	(WHITE, UNDERLINED, 8),
	(WHITE, REGULAR, 12),
	(WHITE, UNDERLINED, 12),
	(WHITE, REGULAR, 16),
	(WHITE, UNDERLINED, 16),
	(WHITE, REGULAR, 20),
	(WHITE, UNDERLINED, 20),
	(WHITE, REGULAR, 24),
	(WHITE, UNDERLINED, 24),
	(WHITE, REGULAR, 28),
	(WHITE, UNDERLINED, 28),
];

#[derive(Debug, Clone)]
struct Screen {
	// +1: room for the terminating NUL, as in FFmpeg.
	characters: [[u8; COLUMNS + 1]; ROWS + 1],
	charsets: [[u8; COLUMNS + 1]; ROWS + 1],
	colors: [[u8; COLUMNS + 1]; ROWS + 1],
	bgs: [[u8; COLUMNS + 1]; ROWS + 1],
	fonts: [[u8; COLUMNS + 1]; ROWS + 1],
	/// Bit `i` set: row `i` is in use.
	row_used: u16,
}

impl Default for Screen {
	fn default() -> Self {
		let z = [[0u8; COLUMNS + 1]; ROWS + 1];
		Self { characters: z, charsets: z, colors: z, bgs: z, fonts: z, row_used: 0 }
	}
}

/// What [`Cea608::process`] produced: the text that was on screen, and
/// the times (in the caller's units) it appeared and was replaced.
#[derive(Debug, Clone, PartialEq)]
pub struct Event<T> {
	pub start: Option<T>,
	pub end: Option<T>,
	/// ASS event text (`{\an7}{\pos(x,y)}...`, rows joined by `\N`).
	pub ass: String,
}

/// `ccaption_dec`'s state (buffered mode).
#[derive(Debug, Clone)]
pub struct Cea608<T> {
	/// `None`: the field of the first pair seen (FFmpeg `data_field=auto`).
	data_field: Option<u8>,
	screen: [Screen; 2],
	active_screen: usize,
	cursor_row: usize,
	cursor_column: usize,
	cursor_color: u8,
	bg_color: u8,
	cursor_font: u8,
	cursor_charset: u8,
	buffer: [String; 2],
	buffer_index: usize,
	buffer_changed: bool,
	rollup: usize,
	mode: Mode,
	buffer_time: [Option<T>; 2],
	prev_cmd: [u8; 2],
}

impl<T: Copy> Default for Cea608<T> {
	fn default() -> Self {
		Self {
			data_field: None,
			screen: [Screen::default(), Screen::default()],
			active_screen: 0,
			cursor_row: 10,
			cursor_column: 0,
			cursor_color: 0,
			bg_color: BLACK,
			cursor_font: 0,
			cursor_charset: 0,
			buffer: [String::new(), String::new()],
			buffer_index: 0,
			buffer_changed: false,
			rollup: 2,
			mode: Mode::RollUp,
			buffer_time: [None, None],
			prev_cmd: [0, 0],
		}
	}
}

fn parity(b: u8) -> bool {
	b.count_ones() % 2 == 1
}

impl<T: Copy> Cea608<T> {
	/// Decodes field `field` (0 or 1) only; by default the first one seen.
	pub fn with_field(field: u8) -> Self {
		Self { data_field: Some(field & 1), ..Self::default() }
	}

	/// Feeds `cc_data` triplets (`cc_valid|cc_type`, byte 1, byte 2) that
	/// came with a picture at `time`, returning the cues they completed.
	pub fn decode(&mut self, cc_data: &[u8], time: Option<T>) -> Vec<Event<T>> {
		let mut out = Vec::new();
		for t in cc_data.chunks_exact(3) {
			let cc_type = t[0] & 1;
			let field = *self.data_field.get_or_insert(cc_type);
			let Some(hi) = validate(t) else { continue };
			if cc_type != field {
				continue;
			}
			self.process(hi & 0x7f, t[2] & 0x7f);
			if !self.buffer_changed {
				continue;
			}
			self.buffer_changed = false;
			if self.mode == Mode::PopOn {
				self.buffer_index ^= 1;
			}
			let bidx = self.buffer_index;
			self.buffer_time = [self.buffer_time[1], time];
			if !self.buffer[bidx].is_empty() {
				out.push(Event {
					start: self.buffer_time[0],
					end: self.buffer_time[1],
					ass: self.buffer[bidx].clone(),
				});
			}
		}
		out
	}

	/// At the end of the stream: the cue still waiting for its end (FFmpeg
	/// decodes a NULL packet). It starts at the last change; `end` is the
	/// change before that, from which FFmpeg takes the cue's length (the
	/// last interval between changes, or 20 ms a byte of text when 0).
	pub fn flush(&mut self) -> Option<Event<T>> {
		let bidx = self.buffer_index ^ 1;
		if self.buffer[bidx].is_empty() {
			return None;
		}
		let ass = std::mem::take(&mut self.buffer[bidx]);
		Some(Event { start: self.buffer_time[1], end: self.buffer_time[0], ass })
	}

	fn writing_screen(&mut self) -> &mut Screen {
		let i = match self.mode {
			Mode::PopOn => self.active_screen ^ 1,
			_ => self.active_screen,
		};
		&mut self.screen[i]
	}

	fn write_char(&mut self, ch: u8) {
		let (col, row) = (self.cursor_column, self.cursor_row);
		let (font, color, bg, charset) =
			(self.cursor_font, self.cursor_color, self.bg_color, self.cursor_charset);
		let screen = self.writing_screen();
		if col < COLUMNS {
			screen.characters[row][col] = ch;
			screen.fonts[row][col] = font;
			screen.colors[row][col] = color;
			screen.bgs[row][col] = bg;
			screen.charsets[row][col] = charset;
			self.cursor_charset = BASIC;
			if ch != 0 {
				self.cursor_column += 1;
			}
		} else if col == COLUMNS && ch == 0 {
			screen.characters[row][col] = 0;
		}
	}

	fn roll_up(&mut self) {
		if self.mode == Mode::Text {
			return;
		}
		let row = self.cursor_row;
		let keep = (row + 1).min(self.rollup);
		let screen = self.writing_screen();
		for i in 0..ROWS {
			if i + keep > row && i <= row {
				continue;
			}
			screen.row_used &= !(1 << i);
		}
		for i in 0..keep {
			if screen.row_used == 0 {
				break;
			}
			let r = row + 1 + i - keep;
			screen.characters[r] = screen.characters[r + 1];
			screen.colors[r] = screen.colors[r + 1];
			screen.bgs[r] = screen.bgs[r + 1];
			screen.fonts[r] = screen.fonts[r + 1];
			screen.charsets[r] = screen.charsets[r + 1];
			if screen.row_used & (1 << (r + 1)) != 0 {
				screen.row_used |= 1 << r;
			}
		}
		screen.row_used &= !(1 << row);
	}

	fn capture_screen(&mut self) {
		let screen = &self.screen[self.active_screen];
		let out = &mut self.buffer[self.buffer_index];
		out.clear();
		let used = |i: usize| screen.row_used & (1 << i) != 0;
		let mut tab = 0;
		for i in (0..ROWS).filter(|&i| used(i)) {
			let (row, charset) = (&screen.characters[i], &screen.charsets[i]);
			let mut j = 0;
			while row[j] == b' ' && charset[j] == BASIC {
				j += 1;
			}
			if tab == 0 || j < tab {
				tab = j;
			}
		}
		let (mut prev_font, mut prev_color, mut prev_bg) = (REGULAR, WHITE, BLACK);
		for i in (0..ROWS).filter(|&i| used(i)) {
			let row = &screen.characters[i];
			let charset = &screen.charsets[i];
			let mut j = 0;
			while row[j] == b' ' && charset[j] == BASIC && j < tab {
				j += 1;
			}
			// ASS_DEFAULT_PLAYRESX/Y = 384x288.
			let x = (384.0 * (0.1 + 0.0250 * j as f64)) as i32;
			let y = (288.0 * (0.1 + 0.0533 * i as f64)) as i32;
			out.push_str(&format!("{{\\an7}}{{\\pos({x},{y})}}"));
			let mut seen_char = false;
			while j < COLUMNS && row[j] != 0 {
				let (font, color, bg) = (screen.fonts[i][j], screen.colors[i][j], screen.bgs[i][j]);
				let mut tags = String::new();
				if prev_font != font {
					tags.push_str(match prev_font {
						ITALICS => "{\\i0}",
						UNDERLINED => "{\\u0}",
						UNDERLINED_ITALICS => "{\\u0}{\\i0}",
						_ => "",
					});
					tags.push_str(match font {
						ITALICS => "{\\i1}",
						UNDERLINED => "{\\u1}",
						UNDERLINED_ITALICS => "{\\u1}{\\i1}",
						_ => "",
					});
				}
				if prev_color != color {
					tags.push_str(match color {
						WHITE => "{\\c&HFFFFFF&}",
						GREEN => "{\\c&H00FF00&}",
						BLUE => "{\\c&HFF0000&}",
						CYAN => "{\\c&HFFFF00&}",
						RED => "{\\c&H0000FF&}",
						YELLOW => "{\\c&H00FFFF&}",
						MAGENTA => "{\\c&HFF00FF&}",
						_ => "",
					});
				}
				if prev_bg != bg {
					tags.push_str(match bg {
						WHITE => "{\\3c&HFFFFFF&}",
						GREEN => "{\\3c&H00FF00&}",
						BLUE => "{\\3c&HFF0000&}",
						CYAN => "{\\3c&HFFFF00&}",
						RED => "{\\3c&H0000FF&}",
						YELLOW => "{\\3c&H00FFFF&}",
						MAGENTA => "{\\3c&HFF00FF&}",
						BLACK => "{\\3c&H000000&}",
						_ => "",
					});
				}
				(prev_font, prev_color, prev_bg) = (font, color, bg);
				out.push_str(&tags);
				if let Some(s) = charset_override(charset[j], row[j]) {
					out.push_str(s);
					seen_char = true;
				} else if row[j] == b' ' && !seen_char {
					out.push_str("\\h");
				} else {
					out.push(char::from(row[j]));
					seen_char = true;
				}
				j += 1;
			}
			out.push_str("\\N");
		}
		if screen.row_used != 0 && out.len() >= 2 {
			out.truncate(out.len() - 2);
		}
		self.buffer_changed = true;
	}

	fn handle_edm(&mut self) {
		self.capture_screen();
		self.screen[self.active_screen].row_used = 0;
		self.bg_color = BLACK;
	}

	fn handle_eoc(&mut self) {
		self.active_screen ^= 1;
		self.handle_edm();
		self.cursor_column = 0;
	}

	fn handle_textattr(&mut self, lo: u8) {
		let i = usize::from(lo.wrapping_sub(0x20));
		if i >= 32 {
			return;
		}
		(self.cursor_color, self.cursor_font, _) = PAC2_ATTRIBS[i];
		let row = self.cursor_row;
		self.writing_screen().row_used |= 1 << row;
		self.write_char(b' ');
	}

	fn handle_pac(&mut self, hi: u8, lo: u8) {
		const ROW_MAP: [i8; 16] = [11, -1, 1, 2, 3, 4, 12, 13, 14, 15, 5, 6, 7, 8, 9, 10];
		let index = usize::from(((hi << 1) & 0x0e) | ((lo >> 5) & 0x01));
		if ROW_MAP[index] <= 0 {
			return;
		}
		let lo = usize::from(lo & 0x1f);
		self.cursor_row = ROW_MAP[index] as usize - 1;
		let (color, font, indent) = PAC2_ATTRIBS[lo];
		(self.cursor_color, self.cursor_font) = (color, font);
		self.cursor_charset = BASIC;
		self.cursor_column = 0;
		for _ in 0..indent {
			self.write_char(b' ');
		}
	}

	fn handle_char(&mut self, hi: u8, lo: u8) {
		let row = self.cursor_row;
		self.writing_screen().row_used |= 1 << row;
		match hi {
			0x11 => self.cursor_charset = SPECIAL,
			0x12 | 0x13 => {
				self.cursor_column = self.cursor_column.saturating_sub(1);
				self.cursor_charset =
					if hi == 0x12 { EXTENDED_SPANISH_FRENCH } else { EXTENDED_PORTUGUESE_GERMAN };
			}
			_ => {
				self.cursor_charset = BASIC;
				self.write_char(hi);
			}
		}
		if lo != 0 {
			self.write_char(lo);
		}
		self.write_char(0);
	}

	fn process(&mut self, hi: u8, lo: u8) {
		if [hi, lo] == self.prev_cmd {
			return;
		}
		self.prev_cmd = [hi, lo];
		if (hi == 0x10 && (0x40..=0x5f).contains(&lo))
			|| ((0x11..=0x17).contains(&hi) && (0x40..=0x7f).contains(&lo))
		{
			self.handle_pac(hi, lo);
		} else if (hi == 0x11 && (0x20..=0x2f).contains(&lo))
			|| (hi == 0x17 && (0x2e..=0x2f).contains(&lo))
		{
			self.handle_textattr(lo);
		} else if hi == 0x10 && (0x20..=0x2f).contains(&lo) {
			self.bg_color = BG_ATTRIBS[usize::from((lo & 0xf) >> 1)];
		} else if matches!(hi, 0x14 | 0x15 | 0x1c) {
			match lo {
				0x20 => self.mode = Mode::PopOn,
				0x24 => self.write_char(0),
				0x25..=0x27 => {
					self.rollup = usize::from(lo - 0x23);
					self.mode = Mode::RollUp;
				}
				0x29 => self.mode = Mode::PaintOn,
				0x2b => self.mode = Mode::Text,
				0x2c => self.handle_edm(),
				0x2d => {
					self.capture_screen();
					self.roll_up();
					self.cursor_column = 0;
				}
				// Erase non-displayed memory: buffered mode reuses that
				// screen, so FFmpeg ignores it.
				0x2e => {}
				0x2f => self.handle_eoc(),
				_ => {}
			}
		} else if (0x11..=0x13).contains(&hi) {
			self.handle_char(hi, lo);
		} else if hi >= 0x20 {
			self.handle_char(hi, lo);
			self.prev_cmd = [0, 0];
		} else if hi == 0x17 && (0x21..=0x23).contains(&lo) {
			for _ in 0..lo - 0x20 {
				self.handle_char(b' ', 0);
			}
		}
	}
}

/// FFmpeg's `validate_cc_data_pair`: the first byte (parity-checked, a
/// solid block when the check fails), or `None` for pairs to skip
/// (invalid, padding, CEA-708).
fn validate(t: &[u8]) -> Option<u8> {
	let (valid, cc_type) = (t[0] & 4 != 0, t[0] & 3);
	if !valid {
		return None;
	}
	let mut hi = t[1];
	if cc_type <= 1 {
		if !parity(t[2]) {
			return None;
		}
		if !parity(t[1]) {
			hi = 0x7f;
		}
	}
	if matches!(t[0], 0xfa | 0xfc | 0xfd) && t[1] & 0x7f == 0 && t[2] & 0x7f == 0 {
		return None;
	}
	if cc_type >= 2 {
		return None;
	}
	Some(hi)
}

#[cfg(test)]
pub(crate) mod tests {
	use super::*;

	/// `b` with its odd-parity bit set.
	pub fn odd(b: u8) -> u8 {
		if parity(b) { b } else { b | 0x80 }
	}

	/// Field-1 triplets for byte pairs.
	pub fn field1(pairs: &[(u8, u8)]) -> Vec<u8> {
		pairs.iter().flat_map(|&(a, b)| [0xfc, odd(a), odd(b)]).collect()
	}

	/// Pairs for `text` (two characters a pair; a trailing NUL pads).
	pub fn chars(text: &str) -> Vec<(u8, u8)> {
		text.as_bytes().chunks(2).map(|c| (c[0], c.get(1).copied().unwrap_or(0))).collect()
	}

	#[test]
	fn pop_on_caption_is_emitted_when_replaced() {
		let mut d = Cea608::<u32>::default();
		// RCL, PAC row 15 col 0, "HELLO", EOC.
		let mut pairs = vec![(0x14, 0x20), (0x14, 0x70)];
		pairs.extend(chars("HELLO"));
		pairs.push((0x14, 0x2f));
		assert!(d.decode(&field1(&pairs), Some(100)).is_empty());
		// Next caption replaces it at 300.
		let mut pairs = vec![(0x14, 0x20), (0x14, 0x70)];
		pairs.extend(chars("BYE"));
		pairs.push((0x14, 0x2f));
		let ev = d.decode(&field1(&pairs), Some(300));
		assert_eq!(ev.len(), 1);
		assert_eq!(ev[0].ass, "{\\an7}{\\pos(38,243)}HELLO");
		assert_eq!((ev[0].start, ev[0].end), (Some(100), Some(300)));
		let last = d.flush().unwrap();
		assert_eq!((last.ass.as_str(), last.start), ("{\\an7}{\\pos(38,243)}BYE", Some(300)));
	}

	#[test]
	fn roll_up_emits_each_line_and_special_characters() {
		let mut d = Cea608::<u32>::default();
		// RU2, CR, PAC row 15 white italics (0x6e), "A", special ♪ (0x11 0x37).
		let mut pairs = vec![(0x14, 0x25), (0x14, 0x2d), (0x14, 0x6e)];
		pairs.extend(chars("A"));
		pairs.push((0x11, 0x37));
		pairs.push((0x14, 0x2d));
		let ev = d.decode(&field1(&pairs), Some(5));
		// The first CR captured an empty screen (no cue); the second, the line.
		assert_eq!(ev.len(), 1);
		assert_eq!(ev[0].ass, "{\\an7}{\\pos(38,243)}{\\i1}A\u{266a}");
	}

	#[test]
	fn repeated_control_codes_count_once_and_bad_parity_is_skipped() {
		let mut d = Cea608::<u32>::default();
		let mut data = field1(&[(0x14, 0x20), (0x14, 0x20), (0x14, 0x70)]);
		data.extend(field1(&chars("OK")));
		data.extend([0xfc, odd(b'X'), b'X' & 0x7f | if parity(b'X') { 0x80 } else { 0 }]); // bad parity on byte 2
		data.extend(field1(&[(0x14, 0x2f), (0x14, 0x2f)]));
		assert!(d.decode(&data, Some(0)).is_empty());
		assert_eq!(d.flush().unwrap().ass, "{\\an7}{\\pos(38,243)}OK");
	}
}
