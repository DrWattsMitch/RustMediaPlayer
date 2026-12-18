//! Filter graphs: `-filter_complex` with labelled links, several chains
//! (`;`), `split`, and filters with more than one input (`overlay`,
//! `hstack`, `vstack`). FFmpeg's `libavfilter/graphparser.c` (parsing and
//! linking) and `framesync.c` (multi-input timing), in safe Rust.
//!
//! ```text
//! [0:v]split[a][b];[a]crop=iw/2:ih:0:0[l];[b]crop=iw/2:ih:iw/2:0,hflip[r];[l][r]hstack
//! [0:v]scale=1280:-2[bg];[1:v]scale=320:-2[pip];[bg][pip]overlay=W-w-16:16[out]
//! ```
//!
//! # Linking
//!
//! A graph is chains separated by `;`; a chain is filters separated by
//! `,`. Labels written before a filter name its input pads in order, labels
//! after it its output pads. Inside a chain, a filter's first free input is
//! linked to the previous filter's output when that output has no label.
//! A label must be written once as an output and once as an input, except:
//!
//! * `[N:v]`, `[N]` or `[N:v:0]` is the video of input file `N` (`-i`).
//! * Input pads left without a link take the input files in order, skipping
//!   the ones named explicitly (FFmpeg binds unlabelled inputs the same way).
//! * The one output pad left without a link (labelled or not) is the
//!   graph's output, the stream that is encoded. RMP's graphs have exactly
//!   one video output.
//!
//! # Running
//!
//! The graph is a [`VideoFilter`]: input 0 is pushed frame by frame. Other
//! inputs are [`VideoSource`]s (the overlay input's decoder thread), pulled
//! only when a filter needs them. A filter with several inputs holds a
//! frame of its first ("main") input back until it has what it needs from
//! the others: for `overlay`, the overlay frame that follows the main
//! frame in time (or the end of the overlay input); for `hstack` /
//! `vstack`, one frame from every input (frames are paired by position,
//! and the stack ends with its shortest input, FFmpeg's `shortest=1`).
//! Because the frames a filter sees never depend on when the other inputs'
//! frames arrive, the output is the same as running the graph on whole
//! streams, which is what FFmpeg's frame sync gives too.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use super::overlay::cmp_time;
use super::{FilterDesc, Overlay, VideoFilter, VideoLink, VideoSource, parse_chain, video_filter};
use crate::core::{Pixel, VideoFrame};
use crate::message::{Message, Result};

/// One filter of a graph as written, with its labels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphFilter {
	pub desc: FilterDesc,
	pub inputs: Vec<String>,
	pub outputs: Vec<String>,
}

/// Where a pad is linked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
	/// Input `pad` of node `node`.
	Node { node: usize, pad: usize },
	/// The graph's output.
	Output,
}

/// Parses `[in]f=a:b[out],g;...` into chains of labelled filters.
pub fn parse_graph(text: &str) -> std::result::Result<Vec<Vec<GraphFilter>>, String> {
	let mut chains = Vec::new();
	for chain in super::split_top(text, &[';'])? {
		if chain.trim().is_empty() {
			continue;
		}
		let mut filters = Vec::new();
		for part in super::split_top(&chain, &[','])? {
			let (inputs, rest) = leading_labels(&part)?;
			let (core, outputs) = trailing_labels(rest)?;
			let mut desc = parse_chain(core)?;
			if desc.len() != 1 {
				return Err(format!("invalid filter '{part}'"));
			}
			filters.push(GraphFilter { desc: desc.remove(0), inputs, outputs });
		}
		if filters.is_empty() {
			return Err(format!("empty chain in '{text}'"));
		}
		chains.push(filters);
	}
	if chains.is_empty() {
		return Err("empty filter graph".into());
	}
	Ok(chains)
}

fn leading_labels(s: &str) -> std::result::Result<(Vec<String>, &str), String> {
	let mut s = s.trim_start();
	let mut labels = Vec::new();
	while let Some(rest) = s.strip_prefix('[') {
		let end = rest.find(']').ok_or_else(|| format!("unterminated label in '{s}'"))?;
		labels.push(rest[..end].trim().to_string());
		s = rest[end + 1..].trim_start();
	}
	Ok((labels, s))
}

fn trailing_labels(s: &str) -> std::result::Result<(&str, Vec<String>), String> {
	let mut s = s.trim_end();
	let mut labels = Vec::new();
	// Labels at the end; a ']' inside quotes or parentheses of the options
	// can't end the text, since split_top balanced those.
	while s.ends_with(']') {
		let start = s.rfind('[').ok_or_else(|| format!("unbalanced label in '{s}'"))?;
		labels.insert(0, s[start + 1..s.len() - 1].trim().to_string());
		s = s[..start].trim_end();
	}
	Ok((s, labels))
}

/// `[0:v]`, `[1]`, `[2:v:0]` → the input file number.
fn input_label(label: &str) -> Option<usize> {
	let mut parts = label.split(':');
	let n = parts.next()?.parse().ok()?;
	match (parts.next(), parts.next(), parts.next()) {
		(None, None, None) | (Some("v"), None, None) | (Some("v"), Some("0"), None) => Some(n),
		_ => None,
	}
}

/// `true` if `text` needs a graph: several chains, labels other than the
/// first input and the output, or filters with several inputs or outputs
/// other than a linear chain's `overlay`.
pub fn is_complex(text: &str) -> std::result::Result<bool, String> {
	let chains = parse_graph(text)?;
	if chains.len() > 1 {
		return Ok(true);
	}
	let chain = &chains[0];
	for (i, f) in chain.iter().enumerate() {
		let (ins, outs) = pads(&f.desc)?;
		if outs != 1 || ins > 2 || (ins == 2 && f.desc.name != "overlay") {
			return Ok(true);
		}
		let last = i + 1 == chain.len();
		let inputs_ok = match f.inputs.as_slice() {
			[] => true,
			[a] => i == 0 && input_label(a) == Some(0),
			[a, b] => i == 0 && input_label(a) == Some(0) && input_label(b) == Some(1) && ins == 2,
			_ => false,
		};
		if !inputs_ok || (!f.outputs.is_empty() && !last) || f.outputs.len() > 1 {
			return Ok(true);
		}
	}
	Ok(false)
}

/// (inputs, outputs) of a filter.
fn pads(desc: &FilterDesc) -> std::result::Result<(usize, usize), String> {
	let count = |names: &[&str], default: usize| -> std::result::Result<usize, String> {
		let v = desc.bind(&[names])?;
		match &v[0] {
			Some(s) => s
				.trim()
				.parse::<usize>()
				.ok()
				.filter(|&n| (1..=16).contains(&n))
				.ok_or_else(|| format!("{}: invalid count '{s}' (1-16)", desc.name)),
			None => Ok(default),
		}
	};
	Ok(match desc.name.as_str() {
		"split" => (1, count(&["outputs"], 2)?),
		"overlay" => (2, 1),
		"hstack" | "vstack" => {
			// `inputs` and `shortest`; only the count matters here.
			let n = desc
				.args
				.iter()
				.enumerate()
				.find(|(i, (k, _))| k.as_deref() == Some("inputs") || (k.is_none() && *i == 0))
				.map(|(_, (_, v))| v.trim().parse::<usize>())
				.transpose()
				.map_err(|_| format!("{}: invalid input count", desc.name))?
				.unwrap_or(2);
			if !(2..=16).contains(&n) {
				return Err(format!("{}: inputs must be 2-16", desc.name));
			}
			(n, 1)
		}
		_ => (1, 1),
	})
}

/// Frames waiting on one input of a multi-input filter.
#[derive(Default)]
struct Queue {
	frames: VecDeque<VideoFrame>,
	ended: bool,
}

/// The overlay input of a graph `overlay`, fed by the graph.
struct QueueSource(Arc<Mutex<Queue>>);

impl VideoSource for QueueSource {
	fn next_frame(&mut self) -> Result<Option<VideoFrame>> {
		let mut q = self.0.lock().map_err(|_| Message::Other("filter graph: poisoned queue"))?;
		Ok(q.frames.pop_front())
	}
}

enum Kind {
	/// A one-input, one-output filter.
	Single(Box<dyn VideoFilter>),
	Split,
	/// `overlay`: the filter, the main frames held back, and its second
	/// input (shared with the filter's [`QueueSource`]).
	Overlay { filter: Box<Overlay>, main: VecDeque<VideoFrame>, second: Arc<Mutex<Queue>> },
	Stack { vertical: bool, queues: Vec<Queue> },
}

struct Node {
	name: String,
	kind: Kind,
	/// Where each output pad goes.
	outputs: Vec<End>,
	/// What feeds each input pad (for pumping external inputs).
	feeds: Vec<Feed>,
	/// Input links once configured.
	links: Vec<Option<VideoLink>>,
	/// Input 0 has ended (multi-input filters).
	main_ended: bool,
	/// The end of the stream has been sent downstream.
	done: bool,
}

/// What feeds an input pad.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Feed {
	Input(usize),
	Node(usize),
}

/// An external input (`[1:v]` ...).
struct External {
	source: Option<Box<dyn VideoSource>>,
	/// Frames read early (to learn the link) and not yet delivered.
	early: VecDeque<VideoFrame>,
	link: Option<VideoLink>,
	ended: bool,
	/// Where its frames go.
	to: Vec<End>,
}

/// A filter graph with one pushed input and one output.
pub struct FilterGraph {
	nodes: Vec<Node>,
	/// Destinations of input 0.
	main_to: Vec<End>,
	/// Inputs 1.. by number (index 0 unused).
	externals: Vec<Option<External>>,
	/// Frames that reached the output.
	out: Vec<VideoFrame>,
	output: Option<VideoLink>,
	/// A multi-input filter is pulling from an external input.
	pumping: bool,
}

impl std::fmt::Debug for FilterGraph {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		let names: Vec<&str> = self.nodes.iter().map(|n| n.name.as_str()).collect();
		f.debug_struct("FilterGraph").field("filters", &names).finish()
	}
}

impl FilterGraph {
	/// Parses and links a graph.
	pub fn parse(text: &str) -> std::result::Result<Self, String> {
		let chains = parse_graph(text)?;
		let mut nodes: Vec<Node> = Vec::new();
		// Labelled outputs and inputs, to match up.
		let mut out_labels: HashMap<String, (usize, usize)> = HashMap::new();
		let mut in_labels: Vec<(String, usize, usize)> = Vec::new();
		let mut open_ins: Vec<(usize, usize)> = Vec::new();
		let mut open_outs: Vec<(usize, usize)> = Vec::new();
		let mut explicit_inputs: Vec<(usize, usize, usize)> = Vec::new();
		for chain in &chains {
			let mut prev_open: Option<(usize, usize)> = None;
			for f in chain {
				let (ins, outs) = pads(&f.desc)?;
				if f.inputs.len() > ins {
					return Err(format!("{}: {} input labels for {ins} inputs", f.desc.name, f.inputs.len()));
				}
				if f.outputs.len() > outs {
					return Err(format!(
						"{}: {} output labels for {outs} outputs",
						f.desc.name,
						f.outputs.len()
					));
				}
				let id = nodes.len();
				let kind = match f.desc.name.as_str() {
					"split" => Kind::Split,
					"overlay" => {
						let second = Arc::new(Mutex::new(Queue::default()));
						let filter = Overlay::from_desc(&f.desc)?
							.with_source(Box::new(QueueSource(Arc::clone(&second))));
						Kind::Overlay { filter: Box::new(filter), main: VecDeque::new(), second }
					}
					"hstack" | "vstack" => Kind::Stack {
						vertical: f.desc.name == "vstack",
						queues: (0..ins).map(|_| Queue::default()).collect(),
					},
					_ => Kind::Single(video_filter(&f.desc)?),
				};
				nodes.push(Node {
					name: f.desc.name.clone(),
					kind,
					outputs: vec![End::Output; outs],
					feeds: vec![Feed::Input(usize::MAX); ins],
					links: vec![None; ins],
					main_ended: false,
					done: false,
				});
				let mut free: Vec<usize> = (0..ins).collect();
				for (pad, label) in f.inputs.iter().enumerate() {
					free.retain(|&p| p != pad);
					match input_label(label) {
						Some(n) => explicit_inputs.push((n, id, pad)),
						None => in_labels.push((label.clone(), id, pad)),
					}
				}
				if let Some((pn, pp)) = prev_open.take() {
					match free.first().copied() {
						Some(pad) => {
							free.remove(0);
							nodes[pn].outputs[pp] = End::Node { node: id, pad };
							nodes[id].feeds[pad] = Feed::Node(pn);
						}
						None => open_outs.push((pn, pp)),
					}
				}
				open_ins.extend(free.into_iter().map(|p| (id, p)));
				for (pad, label) in f.outputs.iter().enumerate() {
					if out_labels.insert(label.clone(), (id, pad)).is_some() {
						return Err(format!("output label [{label}] used twice"));
					}
				}
				let unlabelled: Vec<usize> = (f.outputs.len()..outs).collect();
				if let Some((&first, rest)) = unlabelled.split_first() {
					prev_open = Some((id, first));
					open_outs.extend(rest.iter().map(|&p| (id, p)));
				}
			}
			if let Some(p) = prev_open {
				open_outs.push(p);
			}
		}
		// Labelled links.
		for (label, node, pad) in in_labels {
			let (from, fpad) =
				out_labels.remove(&label).ok_or_else(|| format!("input label [{label}] is never an output"))?;
			nodes[from].outputs[fpad] = End::Node { node, pad };
			nodes[node].feeds[pad] = Feed::Node(from);
		}
		// Unmatched labelled outputs are open outputs.
		let mut rest: Vec<(usize, usize)> = out_labels.into_values().collect();
		rest.sort_unstable();
		open_outs.extend(rest);
		if open_outs.len() != 1 {
			return Err(format!(
				"the filter graph has {} unconnected outputs; RMP encodes exactly one video output",
				open_outs.len()
			));
		}
		let (on, op) = open_outs[0];
		nodes[on].outputs[op] = End::Output;
		// Inputs: explicit, then the unlabelled ones in order of the files
		// not yet named.
		let mut bound: Vec<(usize, usize, usize)> = explicit_inputs;
		let named: Vec<usize> = bound.iter().map(|b| b.0).collect();
		let mut next = 0usize;
		for (node, pad) in open_ins {
			while named.contains(&next) {
				next += 1;
			}
			bound.push((next, node, pad));
			next += 1;
		}
		let mut main_to = Vec::new();
		let mut externals: Vec<Option<External>> = Vec::new();
		for (n, node, pad) in bound {
			nodes[node].feeds[pad] = Feed::Input(n);
			let end = End::Node { node, pad };
			if n == 0 {
				main_to.push(end);
			} else {
				if externals.len() <= n {
					externals.resize_with(n + 1, || None);
				}
				let ext = externals[n].get_or_insert_with(|| External {
					source: None,
					early: VecDeque::new(),
					link: None,
					ended: false,
					to: Vec::new(),
				});
				ext.to.push(end);
			}
		}
		if main_to.is_empty() {
			return Err("the filter graph doesn't use input 0 ([0:v])".into());
		}
		if let Some(gap) = (1..externals.len()).find(|&i| externals[i].is_none()) {
			return Err(format!("the filter graph uses input {} but not input {gap}", externals.len() - 1));
		}
		let g = Self { nodes, main_to, externals, out: Vec::new(), output: None, pumping: false };
		g.check_acyclic()?;
		Ok(g)
	}

	fn check_acyclic(&self) -> std::result::Result<(), String> {
		// Kahn's algorithm over node -> node links.
		let n = self.nodes.len();
		let mut indeg = vec![0usize; n];
		for node in &self.nodes {
			for e in &node.outputs {
				if let End::Node { node: to, .. } = e {
					indeg[*to] += 1;
				}
			}
		}
		let mut ready: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
		let mut seen = 0;
		while let Some(i) = ready.pop() {
			seen += 1;
			for e in &self.nodes[i].outputs {
				if let End::Node { node: to, .. } = e {
					indeg[*to] -= 1;
					if indeg[*to] == 0 {
						ready.push(*to);
					}
				}
			}
		}
		if seen != n { Err("the filter graph has a cycle".into()) } else { Ok(()) }
	}

	/// Inputs the graph reads besides input 0 (their numbers).
	pub fn extra_inputs(&self) -> Vec<usize> {
		(1..self.externals.len()).collect()
	}

	/// Gives input `n` (1 or more) its frames.
	pub fn set_input(&mut self, n: usize, source: Box<dyn VideoSource>) -> bool {
		match self.externals.get_mut(n).and_then(Option::as_mut) {
			Some(ext) => {
				ext.source = Some(source);
				true
			}
			None => false,
		}
	}

	/// Filter names, in the order they were written.
	pub fn names(&self) -> Vec<&str> {
		self.nodes.iter().map(|n| n.name.as_str()).collect()
	}

	// ------------------------------------------------------------------
	// Configuration

	/// Reads the first frame of each external input (to know its size).
	fn prime_externals(&mut self) -> Result<()> {
		for ext in self.externals.iter_mut().flatten() {
			if ext.link.is_some() || ext.ended {
				continue;
			}
			let source = ext.source.as_mut().ok_or(Message::Other("filter graph: an input is missing"))?;
			match source.next_frame()? {
				Some(f) => {
					ext.link = Some(VideoLink::of(&f));
					ext.early.push_back(f);
				}
				None => ext.ended = true,
			}
		}
		Ok(())
	}

	fn configure_graph(&mut self, input: &VideoLink) -> Result<VideoLink> {
		self.prime_externals()?;
		for n in &mut self.nodes {
			n.links.iter_mut().for_each(|l| *l = None);
		}
		let mut pending: Vec<(End, VideoLink)> =
			self.main_to.iter().map(|&e| (e, input.clone())).collect();
		for ext in self.externals.iter().flatten() {
			if let Some(link) = &ext.link {
				pending.extend(ext.to.iter().map(|&e| (e, link.clone())));
			}
		}
		let mut output = None;
		while let Some((end, link)) = pending.pop() {
			let (id, pad) = match end {
				End::Output => {
					output = Some(link);
					continue;
				}
				End::Node { node, pad } => (node, pad),
			};
			let node = &mut self.nodes[id];
			node.links[pad] = Some(link);
			// An external input that ended before its first frame leaves
			// the pad without a link: treat as the main link's shape.
			let ready = node.links.iter().enumerate().all(|(i, l)| {
				l.is_some() || matches!(node.feeds[i], Feed::Input(n) if n != 0 && self.externals.get(n).and_then(Option::as_ref).is_some_and(|e| e.ended && e.link.is_none()))
			});
			if !ready {
				continue;
			}
			let main = node.links[0].clone().ok_or(Message::Other("filter graph: no main input"))?;
			let out = match &mut node.kind {
				Kind::Single(f) => f.configure(&main)?,
				Kind::Split => main,
				Kind::Overlay { filter, .. } => filter.configure(&main)?,
				Kind::Stack { vertical, .. } => stack_link(&node.links, *vertical, &node.name)?,
			};
			for &e in &node.outputs {
				pending.push((e, out.clone()));
			}
		}
		let output = output.ok_or(Message::Other("filter graph: the output is never reached"))?;
		self.output = Some(output.clone());
		Ok(output)
	}

	// ------------------------------------------------------------------
	// Running

	/// Delivers `frame` (or an end of stream with `None`) to `end`.
	fn deliver(&mut self, end: End, frame: Option<VideoFrame>) -> Result<()> {
		let mut work = vec![(end, frame)];
		while let Some((end, frame)) = work.pop() {
			let (id, pad) = match end {
				End::Output => {
					if let Some(f) = frame {
						self.out.push(f);
					}
					continue;
				}
				End::Node { node, pad } => (node, pad),
			};
			let mut produced = Vec::new();
			let mut finished = false;
			{
				let node = &mut self.nodes[id];
				match (&mut node.kind, frame) {
					(Kind::Single(f), Some(frame)) => f.filter(frame, &mut produced)?,
					(Kind::Single(f), None) => {
						f.flush(&mut produced)?;
						finished = true;
					}
					(Kind::Split, Some(frame)) => produced.push(frame),
					(Kind::Split, None) => finished = true,
					(Kind::Overlay { main, second, .. }, frame) => {
						match (pad, frame) {
							(0, Some(f)) => main.push_back(f),
							(0, None) => node.main_ended = true,
							(_, Some(f)) => lock(second)?.frames.push_back(f),
							(_, None) => lock(second)?.ended = true,
						}
					}
					(Kind::Stack { queues, .. }, frame) => match frame {
						Some(f) => queues[pad].frames.push_back(f),
						None => queues[pad].ended = true,
					},
				}
			}
			self.run_sync(id, &mut produced, &mut finished)?;
			let outputs = self.nodes[id].outputs.clone();
			for f in produced {
				// Every output gets the frame (split); frames are reference
				// counted, so the copies share their planes.
				for &o in &outputs {
					work.insert(0, (o, Some(f.clone())));
				}
			}
			if finished && !self.nodes[id].done {
				self.nodes[id].done = true;
				for &o in &outputs {
					work.insert(0, (o, None));
				}
			}
		}
		Ok(())
	}

	/// Runs a multi-input node as far as its inputs allow, pulling from
	/// external inputs when it waits on one.
	fn run_sync(&mut self, id: usize, out: &mut Vec<VideoFrame>, finished: &mut bool) -> Result<()> {
		loop {
			let node = &mut self.nodes[id];
			let main_ended = node.main_ended;
			let waiting_on = match &mut node.kind {
				Kind::Overlay { filter, main, second } => {
					let mut wait = None;
					while let Some(front) = main.front() {
						let ready = {
							let q = lock(second)?;
							q.ended
								|| match front.pts {
									Some(t) => q.frames.iter().any(|f| {
										f.pts.is_some_and(|p| cmp_time(p, t) == std::cmp::Ordering::Greater)
									}),
									None => !q.frames.is_empty(),
								}
						};
						if !ready {
							wait = Some(1);
							break;
						}
						let Some(f) = main.pop_front() else { break };
						filter.filter(f, out)?;
					}
					if wait.is_none() && main_ended && !node.done {
						filter.flush(out)?;
						*finished = true;
					}
					wait
				}
				Kind::Stack { vertical, queues } => {
					let mut wait = None;
					loop {
						if let Some(i) = queues.iter().position(|q| q.frames.is_empty() && !q.ended) {
							wait = Some(i);
							break;
						}
						if queues.iter().any(|q| q.frames.is_empty()) {
							// An input ended: the stack ends (shortest).
							*finished = true;
							queues.iter_mut().for_each(|q| q.frames.clear());
							break;
						}
						let frames: Vec<VideoFrame> =
							queues.iter_mut().filter_map(|q| q.frames.pop_front()).collect();
						out.push(stack(&frames, *vertical)?);
					}
					wait
				}
				_ => None,
			};
			let Some(pad) = waiting_on else { return Ok(()) };
			// Pull from the input feeding `pad` if it is an external one;
			// otherwise wait for more of input 0.
			let Some(n) = self.external_root(id, pad) else { return Ok(()) };
			let ended_before = self.externals[n].as_ref().is_none_or(|e| e.ended && e.early.is_empty());
			// Nested calls (the pumped frame reaching this node again) leave
			// the pulling to the outermost loop, so the stack stays flat.
			if ended_before || self.pumping {
				return Ok(());
			}
			self.pumping = true;
			let r = self.pump(n);
			self.pumping = false;
			r?;
		}
	}

	/// The external input (other than 0) that `pad` of `node` depends on,
	/// following single-input filters upstream.
	fn external_root(&self, node: usize, pad: usize) -> Option<usize> {
		let mut feed = self.nodes[node].feeds.get(pad).copied()?;
		for _ in 0..=self.nodes.len() {
			match feed {
				Feed::Input(0) => return None,
				Feed::Input(n) => return Some(n),
				Feed::Node(up) => feed = *self.nodes[up].feeds.first()?,
			}
		}
		None
	}

	/// Pulls one frame of external input `n` through the graph. Returns
	/// `false` once the input has ended.
	fn pump(&mut self, n: usize) -> Result<bool> {
		let Some(ext) = self.externals.get_mut(n).and_then(Option::as_mut) else { return Ok(false) };
		if ext.ended && ext.early.is_empty() {
			return Ok(false);
		}
		let frame = match ext.early.pop_front() {
			Some(f) => Some(f),
			None => match ext.source.as_mut() {
				Some(s) => s.next_frame()?,
				None => None,
			},
		};
		let to = ext.to.clone();
		match frame {
			Some(f) => {
				for e in to {
					self.deliver(e, Some(f.clone()))?;
				}
				Ok(true)
			}
			None => {
				if let Some(ext) = self.externals.get_mut(n).and_then(Option::as_mut) {
					ext.ended = true;
				}
				for e in to {
					self.deliver(e, None)?;
				}
				Ok(false)
			}
		}
	}
}

fn lock(q: &Arc<Mutex<Queue>>) -> Result<std::sync::MutexGuard<'_, Queue>> {
	q.lock().map_err(|_| Message::Other("filter graph: poisoned queue"))
}

/// Output link of `hstack` / `vstack`.
fn stack_link(links: &[Option<VideoLink>], vertical: bool, name: &str) -> Result<VideoLink> {
	let links: Vec<&VideoLink> = links.iter().flatten().collect();
	let first = links.first().ok_or(Message::Other("stack: no input"))?;
	let mut out = (*first).clone();
	for l in &links[1..] {
		if l.pixel != first.pixel {
			return Err(Message::Other(if name.starts_with('h') {
				"hstack: inputs must have the same pixel format"
			} else {
				"vstack: inputs must have the same pixel format"
			}));
		}
		if vertical {
			if l.width != first.width {
				return Err(Message::Other("vstack: inputs must have the same width"));
			}
			out.height += l.height;
		} else {
			if l.height != first.height {
				return Err(Message::Other("hstack: inputs must have the same height"));
			}
			out.width += l.width;
		}
	}
	Ok(out)
}

/// Places frames side by side (or one above the other).
fn stack(frames: &[VideoFrame], vertical: bool) -> Result<VideoFrame> {
	let first = frames.first().ok_or(Message::Other("stack: no input"))?;
	let pixel: Pixel = first.pixel.clone();
	let (mut w, mut h) = (first.width, first.height);
	for f in &frames[1..] {
		if f.pixel != pixel || (vertical && f.width != w) || (!vertical && f.height != h) {
			return Err(Message::Other("stack: inputs changed size or format"));
		}
		if vertical {
			h += f.height;
		} else {
			w += f.width;
		}
	}
	let geom = super::planes::geometry(&pixel, w, h);
	let mut planes: Vec<Vec<u8>> = geom.iter().map(|g| vec![0u8; g.size()]).collect();
	let mut offsets = vec![0usize; geom.len()];
	for f in frames {
		super::planes::check_frame(f, "stack")?;
		let fg = super::planes::geometry(&pixel, f.width, f.height);
		for (p, (g, fgp)) in geom.iter().zip(&fg).enumerate() {
			let src = f.plane(p).ok_or(Message::Other("stack: missing plane"))?;
			for y in 0..fgp.height {
				let row = &src.row(y)[..fgp.row_bytes()];
				let (dy, dx) = if vertical { (offsets[p] + y, 0) } else { (y, offsets[p]) };
				let at = dy * g.row_bytes() + dx;
				planes[p][at..at + row.len()].copy_from_slice(row);
			}
			offsets[p] += if vertical { fgp.height } else { fgp.row_bytes() };
		}
	}
	let data: Vec<u8> = planes.concat();
	Ok(VideoFrame::from_packed(data, w, h, pixel, first.keyframe, first.pts)
		.with_corrupt(frames.iter().any(|f| f.corrupt))
		.with_hdr(first.hdr))
}

impl VideoFilter for FilterGraph {
	fn name(&self) -> &'static str {
		"filter_complex"
	}

	fn configure(&mut self, input: &VideoLink) -> Result<VideoLink> {
		self.configure_graph(input)
	}

	fn inputs_needed(&self) -> Vec<usize> {
		(1..self.externals.len())
			.filter(|&n| self.externals[n].as_ref().is_some_and(|e| e.source.is_none()))
			.collect()
	}

	fn set_input(&mut self, n: usize, source: Box<dyn VideoSource>) -> bool {
		FilterGraph::set_input(self, n, source)
	}

	fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
		for e in self.main_to.clone() {
			self.deliver(e, Some(frame.clone()))?;
		}
		out.append(&mut self.out);
		Ok(())
	}

	fn flush(&mut self, out: &mut Vec<VideoFrame>) -> Result<()> {
		for e in self.main_to.clone() {
			self.deliver(e, None)?;
		}
		// Drain external inputs that nothing waited on.
		for n in 1..self.externals.len() {
			while self.pump(n)? {}
		}
		out.append(&mut self.out);
		Ok(())
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::core::{Keyframe, Time, TimeBase};
	use crate::process::filter::overlay::FrameList;
	use crate::process::filter::VideoChain;

	/// A grey 4:2:0 frame of luma `v` at `t` tenths of a second.
	fn frame(w: u32, h: u32, v: u8, t: u64) -> VideoFrame {
		let pixel = Pixel::from_name("yuv420p").unwrap();
		let mut d = vec![v; (w * h) as usize];
		d.extend(std::iter::repeat_n(128u8, (w * h / 2) as usize));
		VideoFrame::from_packed(d, w, h, pixel, Keyframe::Key, Some(Time::new(t, TimeBase::new(1, 10))))
	}

	fn run(text: &str, frames: Vec<VideoFrame>, extra: Vec<Vec<VideoFrame>>) -> Vec<VideoFrame> {
		let mut chain = VideoChain::parse(text).unwrap();
		for (i, e) in extra.into_iter().enumerate() {
			assert!(chain.set_input(i + 1, Box::new(FrameList::new(e))), "input {}", i + 1);
		}
		let mut out = Vec::new();
		for f in frames {
			out.extend(chain.push(f).unwrap());
		}
		out.extend(chain.flush().unwrap());
		out
	}

	#[test]
	fn labels_and_chains_parse() {
		let g = parse_graph("[0:v]split[a][b];[a]crop=8:8[l]; [b] hflip [r];[l][r]hstack[out]").unwrap();
		assert_eq!(g.len(), 4);
		assert_eq!(g[0][0].inputs, ["0:v"]);
		assert_eq!(g[0][0].outputs, ["a", "b"]);
		assert_eq!(g[3][0].desc.name, "hstack");
		assert!(is_complex("[0:v]split[a][b];[a][b]hstack").unwrap());
		assert!(!is_complex("[0:v]crop=8:8,pad=16:16[out]").unwrap());
		assert!(!is_complex("[0:v][1:v]overlay=10:10").unwrap());
		assert_eq!(input_label("2:v"), Some(2));
		assert_eq!(input_label("1"), Some(1));
		assert_eq!(input_label("0:a"), None);
	}

	#[test]
	fn bad_graphs_are_rejected() {
		for bad in [
			"[0:v]split[a][b]",                // two outputs
			"[0:v]null[a];[x]null",            // [x] never produced
			"[0:v]split[a][b];[a][b]hstack;[a]null", // [a] used twice
			"[1:v]null",                       // no input 0
			"[0:v]null[a];[a]null[a]",         // duplicate label
			"[0:v][3:v]overlay",               // input 3 without 1 and 2
		] {
			assert!(FilterGraph::parse(bad).is_err(), "{bad}");
		}
	}

	#[test]
	fn split_and_stack_side_by_side() {
		let frames = (0..3).map(|t| frame(4, 2, 50 + t as u8, t)).collect();
		let out = run("[0:v]split[a][b];[a]null[l];[b]null[r];[l][r]hstack", frames, vec![]);
		assert_eq!(out.len(), 3);
		for (t, f) in out.iter().enumerate() {
			assert_eq!((f.width, f.height), (8, 2));
			assert!(f.data()[..16].iter().all(|&v| v == 50 + t as u8));
			assert_eq!(f.pts, Some(Time::new(t as u64, TimeBase::new(1, 10))));
		}
		let out = run("split[a][b];[a][b]vstack", vec![frame(4, 2, 7, 0)], vec![]);
		assert_eq!((out[0].width, out[0].height), (4, 4));
	}

	#[test]
	fn stack_with_a_second_file_ends_with_the_shortest() {
		let main = (0..5).map(|t| frame(4, 2, 10, t)).collect();
		let other = (0..2).map(|t| frame(4, 2, 200, t)).collect();
		let out = run("[0:v][1:v]hstack", main, vec![other]);
		assert_eq!(out.len(), 2);
		assert!(out[0].data()[4..8].iter().all(|&v| v == 200));
	}

	#[test]
	fn overlay_in_a_graph_matches_the_linear_overlay() {
		let main: Vec<_> = (0..6).map(|t| frame(8, 8, 30, t)).collect();
		let logo: Vec<_> = (0..3).map(|t| frame(2, 2, 220, t * 2 + 1)).collect();
		let linear = run("overlay=2:2", main.clone(), vec![logo.clone()]);
		let graph = run("[0:v]null[m];[1:v]null[o];[m][o]overlay=2:2[out]", main, vec![logo]);
		assert_eq!(linear.len(), graph.len());
		for (a, b) in linear.iter().zip(&graph) {
			assert_eq!(a.data(), b.data());
			assert_eq!(a.pts, b.pts);
		}
		// Before the first overlay frame (t 0.1), the main frame passes.
		assert!(graph[0].data()[..64].iter().all(|&v| v == 30));
		assert_eq!(graph[1].data()[2 * 8 + 2], 220);
	}

	#[test]
	fn chain_filters_work_inside_a_graph() {
		let out = run("[0:v]scale=8:4,hflip[a];[a]format=yuv444p", vec![frame(4, 2, 90, 0)], vec![]);
		assert_eq!((out[0].width, out[0].height), (8, 4));
		assert_eq!(out[0].pixel, Pixel::from_name("yuv444p").unwrap());
	}
}
