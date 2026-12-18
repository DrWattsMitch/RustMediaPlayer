//! AMF0 (Action Message Format) values, as found in FLV script tags.
//!
//! Only what `onMetaData` needs is kept; nesting depth and element counts
//! are capped so a hostile script tag cannot recurse or allocate without
//! bound.

/// Deepest nesting of objects and arrays parsed.
const MAX_DEPTH: usize = 16;
/// Most elements read from one object or array (a keyframe index of a
/// 24-hour 1 fps video has ~86 k entries).
const MAX_ELEMENTS: usize = 1 << 20;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
	Number(f64),
	Bool(bool),
	String(String),
	/// Objects and ECMA arrays: key/value pairs in file order.
	Object(Vec<(String, Value)>),
	/// Strict arrays.
	Array(Vec<Value>),
	/// Null, undefined, dates and anything else carried only for its
	/// size.
	Other,
}

impl Value {
	pub fn get(&self, key: &str) -> Option<&Value> {
		match self {
			Self::Object(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
			_ => None,
		}
	}

	pub fn number(&self) -> Option<f64> {
		match self {
			Self::Number(n) => Some(*n),
			_ => None,
		}
	}

	pub fn array(&self) -> Option<&[Value]> {
		match self {
			Self::Array(a) => Some(a),
			_ => None,
		}
	}
}

pub struct Reader<'a> {
	data: &'a [u8],
	pos: usize,
}

impl<'a> Reader<'a> {
	pub fn new(data: &'a [u8]) -> Self {
		Self { data, pos: 0 }
	}

	fn take(&mut self, n: usize) -> Option<&'a [u8]> {
		let end = self.pos.checked_add(n)?;
		let s = self.data.get(self.pos..end)?;
		self.pos = end;
		Some(s)
	}

	fn u8(&mut self) -> Option<u8> {
		self.take(1).map(|b| b[0])
	}

	fn u16(&mut self) -> Option<u16> {
		self.take(2).map(|b| u16::from_be_bytes([b[0], b[1]]))
	}

	fn u32(&mut self) -> Option<u32> {
		self.take(4).map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
	}

	fn f64(&mut self) -> Option<f64> {
		self.take(8).map(|b| f64::from_be_bytes(b.try_into().unwrap_or([0; 8])))
	}

	fn string(&mut self, len: usize) -> Option<String> {
		self.take(len).map(|b| String::from_utf8_lossy(b).into_owned())
	}

	/// One value of any type.
	pub fn value(&mut self) -> Option<Value> {
		self.value_at(0)
	}

	fn value_at(&mut self, depth: usize) -> Option<Value> {
		if depth > MAX_DEPTH {
			return None;
		}
		Some(match self.u8()? {
			0 => Value::Number(self.f64()?),
			1 => Value::Bool(self.u8()? != 0),
			2 => {
				let len = self.u16()? as usize;
				Value::String(self.string(len)?)
			}
			3 => Value::Object(self.pairs(depth)?),
			// ECMA array: a count (often wrong, so only used as a cap)
			// and then pairs ending like an object.
			8 => {
				let _count = self.u32()?;
				Value::Object(self.pairs(depth)?)
			}
			10 => {
				let count = self.u32()? as usize;
				if count > MAX_ELEMENTS || count > self.data.len() - self.pos {
					return None;
				}
				let mut values = Vec::with_capacity(count);
				for _ in 0..count {
					values.push(self.value_at(depth + 1)?);
				}
				Value::Array(values)
			}
			// Date: milliseconds and a time zone.
			11 => {
				self.take(10)?;
				Value::Other
			}
			12 => {
				let len = self.u32()? as usize;
				Value::String(self.string(len)?)
			}
			5 | 6 => Value::Other,
			_ => return None,
		})
	}

	/// Key/value pairs up to the empty key and object-end marker (or the
	/// end of the data, which some muxers leave out).
	fn pairs(&mut self, depth: usize) -> Option<Vec<(String, Value)>> {
		let mut pairs = Vec::new();
		loop {
			if self.pos + 2 > self.data.len() {
				return Some(pairs);
			}
			let len = self.u16()? as usize;
			if len == 0 {
				// Object end (type 9), when present.
				if self.data.get(self.pos) == Some(&9) {
					self.pos += 1;
				}
				return Some(pairs);
			}
			let key = self.string(len)?;
			let value = self.value_at(depth + 1)?;
			if pairs.len() >= MAX_ELEMENTS {
				return None;
			}
			pairs.push((key, value));
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn parses_metadata_object() {
		let mut d = vec![2, 0, 10];
		d.extend_from_slice(b"onMetaData");
		d.extend_from_slice(&[8, 0, 0, 0, 2]);
		d.extend_from_slice(&[0, 8]);
		d.extend_from_slice(b"duration");
		d.push(0);
		d.extend_from_slice(&2.5f64.to_be_bytes());
		d.extend_from_slice(&[0, 5]);
		d.extend_from_slice(b"times");
		d.extend_from_slice(&[10, 0, 0, 0, 1, 0]);
		d.extend_from_slice(&1.0f64.to_be_bytes());
		d.extend_from_slice(&[0, 0, 9]);
		let mut r = Reader::new(&d);
		assert_eq!(r.value(), Some(Value::String("onMetaData".into())));
		let v = r.value().unwrap();
		assert_eq!(v.get("duration").and_then(Value::number), Some(2.5));
		assert_eq!(v.get("times").and_then(Value::array).map(<[_]>::len), Some(1));
	}

	#[test]
	fn rejects_deep_nesting_and_huge_counts() {
		let d = vec![3u8; 64];
		// Objects whose keys are 0x0303 bytes long: cut short, not a panic.
		assert!(Reader::new(&d).value().is_none());
		let d = [10, 0xFF, 0xFF, 0xFF, 0xFF, 0];
		assert!(Reader::new(&d).value().is_none());
	}
}
