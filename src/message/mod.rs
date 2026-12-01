#[derive(Debug)]
pub enum Message {
	Io(std::io::Error),
	Other(&'static str),
	Container(&'static str),
	Codec(&'static str),
	/// No decoder (or other component) exists for the named codec or
	/// feature, e.g. `Unsupported("no decoder for codec 'dts'".into())`.
	Unsupported(String),
}

impl std::fmt::Display for Message {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		match self {
			Message::Io(e) => write!(f, "{e}"),
			Message::Other(s) | Message::Container(s) | Message::Codec(s) => f.write_str(s),
			Message::Unsupported(s) => f.write_str(s),
		}
	}
}

impl std::error::Error for Message {
	fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
		match self {
			Message::Io(e) => Some(e),
			_ => None,
		}
	}
}

pub type Result<T> = std::result::Result<T, Message>;

impl From<std::io::Error> for Message {
	fn from(err: std::io::Error) -> Self {
		Message::Io(err)
	}
}
impl From<&'static str> for Message {
	fn from(err: &'static str) -> Self {
		Message::Other(err)
	}
}
