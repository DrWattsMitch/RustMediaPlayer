//! Arithmetic expressions in filter options, as FFmpeg's `libavutil/eval`
//! evaluates them: `crop=iw/2:ih/2`, `pad=iw+20:ih+20:(ow-iw)/2:10`,
//! `overlay=W-w-10:H-h-10`.
//!
//! Supported: decimal numbers (with an optional exponent), variables
//! (filter-specific, e.g. `iw`, `ow`, `main_w`), the constants `PI`, `E`,
//! `PHI`, `NAN` and `INF`, `+ - * / ^` (`^` is power and binds tightest, right to
//! left), unary `+`/`-`, parentheses, and the functions `abs`, `min`,
//! `max`, `floor`, `ceil`, `round`, `trunc`, `sqrt`, `pow`, `exp`, `log`,
//! `sin`, `cos`, `tan`, `mod`, `clip`, `between`, `if`, `ifnot`, `lt`,
//! `lte`, `gt`, `gte`, `eq` and `not`. Unknown variables are errors at parse
//! time; a variable not yet known when evaluated is `NaN`, as in FFmpeg.

use std::fmt;

#[derive(Debug, Clone, PartialEq)]
enum Node {
	Num(f64),
	Var(usize),
	Neg(Box<Node>),
	Bin(char, Box<Node>, Box<Node>),
	Call(Func, Vec<Node>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Func {
	Abs,
	Min,
	Max,
	Floor,
	Ceil,
	Round,
	Trunc,
	Sqrt,
	Pow,
	Exp,
	Log,
	Sin,
	Cos,
	Tan,
	Mod,
	Clip,
	Between,
	If,
	IfNot,
	Lt,
	Lte,
	Gt,
	Gte,
	Eq,
	Not,
}

impl Func {
	fn from_name(name: &str) -> Option<(Self, usize, usize)> {
		use Func::*;
		// (function, fewest arguments, most arguments)
		Some(match name {
			"abs" => (Abs, 1, 1),
			"min" => (Min, 2, usize::MAX),
			"max" => (Max, 2, usize::MAX),
			"floor" => (Floor, 1, 1),
			"ceil" => (Ceil, 1, 1),
			"round" => (Round, 1, 1),
			"trunc" => (Trunc, 1, 1),
			"sqrt" => (Sqrt, 1, 1),
			"pow" => (Pow, 2, 2),
			"exp" => (Exp, 1, 1),
			"log" => (Log, 1, 1),
			"sin" => (Sin, 1, 1),
			"cos" => (Cos, 1, 1),
			"tan" => (Tan, 1, 1),
			"mod" => (Mod, 2, 2),
			"clip" => (Clip, 3, 3),
			"between" => (Between, 3, 3),
			"if" => (If, 2, 3),
			"ifnot" => (IfNot, 2, 3),
			"lt" => (Lt, 2, 2),
			"lte" => (Lte, 2, 2),
			"gt" => (Gt, 2, 2),
			"gte" => (Gte, 2, 2),
			"eq" => (Eq, 2, 2),
			"not" => (Not, 1, 1),
			_ => return None,
		})
	}
}

/// A parsed expression over a fixed list of variable names.
#[derive(Debug, Clone, PartialEq)]
pub struct Expr {
	root: Node,
	text: String,
}

impl fmt::Display for Expr {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str(&self.text)
	}
}

struct Parser<'a> {
	s: &'a [u8],
	at: usize,
	vars: &'a [&'a str],
}

impl Expr {
	/// Parses `text`; `vars[i]` is the name of variable `i` in the values
	/// slice later given to [`Expr::eval`].
	pub fn parse(text: &str, vars: &[&str]) -> Result<Self, String> {
		let mut p = Parser { s: text.as_bytes(), at: 0, vars };
		let root = p.sum()?;
		p.skip_ws();
		if p.at != p.s.len() {
			return Err(format!("invalid expression '{text}' (unexpected '{}')", &text[p.at..]));
		}
		Ok(Self { root, text: text.to_string() })
	}

	/// Evaluates with `values[i]` for variable `i`.
	pub fn eval(&self, values: &[f64]) -> f64 {
		eval(&self.root, values)
	}

	/// `true` if the expression reads variable `index`.
	pub fn uses(&self, index: usize) -> bool {
		fn walk(n: &Node, i: usize) -> bool {
			match n {
				Node::Num(_) => false,
				Node::Var(v) => *v == i,
				Node::Neg(a) => walk(a, i),
				Node::Bin(_, a, b) => walk(a, i) || walk(b, i),
				Node::Call(_, args) => args.iter().any(|a| walk(a, i)),
			}
		}
		walk(&self.root, index)
	}
}

fn eval(n: &Node, v: &[f64]) -> f64 {
	match n {
		Node::Num(x) => *x,
		Node::Var(i) => v.get(*i).copied().unwrap_or(f64::NAN),
		Node::Neg(a) => -eval(a, v),
		Node::Bin(op, a, b) => {
			let (a, b) = (eval(a, v), eval(b, v));
			match op {
				'+' => a + b,
				'-' => a - b,
				'*' => a * b,
				'/' => a / b,
				_ => a.powf(b),
			}
		}
		Node::Call(f, args) => {
			let x = |i: usize| eval(&args[i], v);
			let truth = |b: bool| if b { 1.0 } else { 0.0 };
			match f {
				Func::Abs => x(0).abs(),
				Func::Min => args.iter().map(|a| eval(a, v)).fold(f64::INFINITY, f64::min),
				Func::Max => args.iter().map(|a| eval(a, v)).fold(f64::NEG_INFINITY, f64::max),
				Func::Floor => x(0).floor(),
				Func::Ceil => x(0).ceil(),
				Func::Round => x(0).round(),
				Func::Trunc => x(0).trunc(),
				Func::Sqrt => x(0).sqrt(),
				Func::Pow => x(0).powf(x(1)),
				Func::Exp => x(0).exp(),
				Func::Log => x(0).ln(),
				Func::Sin => x(0).sin(),
				Func::Cos => x(0).cos(),
				Func::Tan => x(0).tan(),
				// FFmpeg's `mod` is C's fmod (sign of the dividend).
				Func::Mod => x(0) % x(1),
				Func::Clip => x(0).max(x(1)).min(x(2)),
				Func::Between => truth(x(0) >= x(1) && x(0) <= x(2)),
				Func::If => {
					if x(0) != 0.0 {
						x(1)
					} else if args.len() > 2 {
						x(2)
					} else {
						0.0
					}
				}
				Func::IfNot => {
					if x(0) == 0.0 {
						x(1)
					} else if args.len() > 2 {
						x(2)
					} else {
						0.0
					}
				}
				Func::Lt => truth(x(0) < x(1)),
				Func::Lte => truth(x(0) <= x(1)),
				Func::Gt => truth(x(0) > x(1)),
				Func::Gte => truth(x(0) >= x(1)),
				Func::Eq => truth(x(0) == x(1)),
				Func::Not => truth(x(0) == 0.0),
			}
		}
	}
}

impl Parser<'_> {
	fn skip_ws(&mut self) {
		while self.at < self.s.len() && self.s[self.at].is_ascii_whitespace() {
			self.at += 1;
		}
	}

	fn peek(&mut self) -> Option<u8> {
		self.skip_ws();
		self.s.get(self.at).copied()
	}

	fn text(&self) -> String {
		String::from_utf8_lossy(self.s).into_owned()
	}

	fn sum(&mut self) -> Result<Node, String> {
		let mut left = self.product()?;
		while let Some(c @ (b'+' | b'-')) = self.peek() {
			self.at += 1;
			let right = self.product()?;
			left = Node::Bin(c as char, Box::new(left), Box::new(right));
		}
		Ok(left)
	}

	fn product(&mut self) -> Result<Node, String> {
		let mut left = self.unary()?;
		while let Some(c @ (b'*' | b'/')) = self.peek() {
			self.at += 1;
			let right = self.unary()?;
			left = Node::Bin(c as char, Box::new(left), Box::new(right));
		}
		Ok(left)
	}

	fn unary(&mut self) -> Result<Node, String> {
		match self.peek() {
			Some(b'-') => {
				self.at += 1;
				Ok(Node::Neg(Box::new(self.unary()?)))
			}
			Some(b'+') => {
				self.at += 1;
				self.unary()
			}
			_ => self.power(),
		}
	}

	fn power(&mut self) -> Result<Node, String> {
		let base = self.atom()?;
		if self.peek() == Some(b'^') {
			self.at += 1;
			let exp = self.unary()?;
			return Ok(Node::Bin('^', Box::new(base), Box::new(exp)));
		}
		Ok(base)
	}

	fn atom(&mut self) -> Result<Node, String> {
		match self.peek() {
			Some(b'(') => {
				self.at += 1;
				let inner = self.sum()?;
				if self.peek() != Some(b')') {
					return Err(format!("invalid expression '{}' (missing ')')", self.text()));
				}
				self.at += 1;
				Ok(inner)
			}
			Some(c) if c.is_ascii_digit() || c == b'.' => self.number(),
			Some(c) if c.is_ascii_alphabetic() || c == b'_' => self.name(),
			_ => Err(format!("invalid expression '{}'", self.text())),
		}
	}

	fn number(&mut self) -> Result<Node, String> {
		let start = self.at;
		while self.at < self.s.len() && (self.s[self.at].is_ascii_digit() || self.s[self.at] == b'.') {
			self.at += 1;
		}
		// Exponent: 1e3, 2.5E-2.
		if self.at < self.s.len() && matches!(self.s[self.at], b'e' | b'E') {
			let mut end = self.at + 1;
			if end < self.s.len() && matches!(self.s[end], b'+' | b'-') {
				end += 1;
			}
			if end < self.s.len() && self.s[end].is_ascii_digit() {
				while end < self.s.len() && self.s[end].is_ascii_digit() {
					end += 1;
				}
				self.at = end;
			}
		}
		let text = std::str::from_utf8(&self.s[start..self.at]).unwrap_or("");
		text.parse::<f64>().map(Node::Num).map_err(|_| format!("invalid number '{text}'"))
	}

	fn name(&mut self) -> Result<Node, String> {
		let start = self.at;
		while self.at < self.s.len()
			&& (self.s[self.at].is_ascii_alphanumeric() || self.s[self.at] == b'_')
		{
			self.at += 1;
		}
		let name = std::str::from_utf8(&self.s[start..self.at]).unwrap_or("");
		if self.peek() == Some(b'(') {
			let (func, min, max) =
				Func::from_name(name).ok_or_else(|| format!("unknown function '{name}'"))?;
			self.at += 1;
			let mut args = vec![self.sum()?];
			while self.peek() == Some(b',') {
				self.at += 1;
				args.push(self.sum()?);
			}
			if self.peek() != Some(b')') {
				return Err(format!("invalid expression '{}' (missing ')')", self.text()));
			}
			self.at += 1;
			if args.len() < min || args.len() > max {
				return Err(format!("wrong number of arguments to {name}()"));
			}
			return Ok(Node::Call(func, args));
		}
		if let Some(i) = self.vars.iter().position(|v| *v == name) {
			return Ok(Node::Var(i));
		}
		Ok(Node::Num(match name {
			n if n.eq_ignore_ascii_case("nan") => f64::NAN,
			n if n.eq_ignore_ascii_case("inf") || n.eq_ignore_ascii_case("infinity") => f64::INFINITY,
			"PI" => std::f64::consts::PI,
			"E" => std::f64::consts::E,
			"PHI" => 1.618_033_988_749_895,
			_ => return Err(format!("unknown variable '{name}' in '{}'", self.text())),
		}))
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn ev(s: &str, vars: &[&str], values: &[f64]) -> f64 {
		Expr::parse(s, vars).unwrap().eval(values)
	}

	#[test]
	fn arithmetic_and_precedence() {
		assert_eq!(ev("1+2*3", &[], &[]), 7.0);
		assert_eq!(ev("(1+2)*3", &[], &[]), 9.0);
		assert_eq!(ev("-2^2", &[], &[]), -4.0);
		assert_eq!(ev("2^3^2", &[], &[]), 512.0);
		assert_eq!(ev("10/4", &[], &[]), 2.5);
		assert_eq!(ev("1.5e1 - 5", &[], &[]), 10.0);
		assert_eq!(ev("iw/2", &["iw"], &[640.0]), 320.0);
		assert_eq!(ev("(ow-iw)/2", &["iw", "ow"], &[640.0, 700.0]), 30.0);
	}

	#[test]
	fn functions_and_constants() {
		assert_eq!(ev("min(iw,100)", &["iw"], &[640.0]), 100.0);
		assert_eq!(ev("max(1,5,3)", &[], &[]), 5.0);
		assert_eq!(ev("if(gt(n,10),1,2)", &["n"], &[11.0]), 1.0);
		assert_eq!(ev("mod(7,3)", &[], &[]), 1.0);
		assert_eq!(ev("clip(15,0,10)", &[], &[]), 10.0);
		assert!((ev("PI", &[], &[]) - std::f64::consts::PI).abs() < 1e-12);
		assert!(ev("x", &["x"], &[f64::NAN]).is_nan());
	}

	#[test]
	fn errors() {
		assert!(Expr::parse("iw*", &["iw"]).is_err());
		assert!(Expr::parse("foo", &["iw"]).is_err());
		assert!(Expr::parse("min(1)", &[]).is_err());
		assert!(Expr::parse("(1+2", &[]).is_err());
		assert!(Expr::parse("1 2", &[]).is_err());
	}
}
