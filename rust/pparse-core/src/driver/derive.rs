//! Derived sources: a codec plugin run as steps over an input span, its output kept in a bounded
//! window, checkpoints and holes recorded in the source row (spec/host-semantics.md rules 28, 29;
//! spec/step-contract.md "Codecs").
//!
//! A derived source is decoded lazily. A read at an offset decodes until the output reaches the end
//! of the range; the window behind the read offset is dropped when it exceeds `Config::derived_keep`.
//! A read behind the window resumes from the last checkpoint at or before the offset (or from the
//! start) and decodes forward again; `DerivedStats` reports how many bytes that decoded.

use super::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DerivedEnd {
    pub length: u64,
    /// Input bytes the codec used, `None` if it did not finish cleanly.
    pub consumed: Option<u64>,
    pub error: Option<(ErrorCode, String)>,
}

/// What the host did to serve reads of a derived source.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DerivedStats {
    /// Output bytes produced by every pass together (a re-decode counts again).
    pub decoded: u64,
    /// How many times decoding restarted behind the window (from a checkpoint or the start).
    pub resumes: u64,
    /// Steps run.
    pub steps: u64,
}

pub(super) struct DerivedRun {
    owner: NodeRef,
    codec: String,
    version: String,
    fixed: Digest,
    fixed_enc: Vec<u8>,
    input: Extent,
    state_enc: Vec<u8>,
    /// Absolute input offset this pass started at.
    in_off: u64,
    cache_start: u64,
    cache: Vec<u8>,
    out_pos: u64,
    inbox: Vec<Inbound>,
    pass_done: bool,
    end: Option<DerivedEnd>,
    stats: DerivedStats,
}

impl<P: Plugins, S: Sources, L: Policy> Driver<P, S, L> {
    /// Create (or find) the derived source for a derive request. Nothing is decoded yet.
    pub(super) fn derive_create(&mut self, node: NodeRef, codec: &str, params: &Value, inputs: &[Extent]) -> core::result::Result<u64, String> {
        let [input] = inputs else { return Err(String::from("a codec takes exactly one input span")) };
        let version = self.plugins.version(codec).ok_or_else(|| String::from("unknown codec"))?;
        let parent = self.store.source(input.source).map_err(|_| String::from("unknown input source"))?;
        let whole = matches!(parent.end, EndState::Final(n) if n == input.length) && input.offset == 0;
        let mut unipath = parent.unipath.clone();
        if !whole {
            unipath.push_str(&alloc::format!("#dat+slice:/?offset={}&length={}", input.offset, input.length));
        }
        // The name of the element: the codec, or the `name` the params give (a gzip member's data is
        // `dat+gzip:/`, though its codec is deflate).
        let name = match params {
            Value::Map(m) => m.iter().find_map(|(k, v)| match (k, v) {
                (Value::Text("name"), Value::Text(n)) => Some(*n),
                _ => None,
            }),
            _ => None,
        }
        .unwrap_or(codec);
        unipath.push_str(&alloc::format!("#dat+{name}:/"));
        let pid = self.store.intern(params).map_err(|_| String::from("params over the limits"))?;
        let existing = self
            .store
            .sources()
            .find(|s| s.kind == SourceKind::Derived && s.derivation.as_ref().is_some_and(|d| d.codec == codec && d.params == pid && d.inputs == [*input]))
            .map(|s| s.id);
        if let Some(id) = existing {
            return Ok(id);
        }
        let digest = self.store.fixed_put(params).map_err(|_| String::from("params over the limits"))?;
        let id = self.store.source_add(&unipath, SourceKind::Derived, EndState::Unknown);
        self.store.source_set_derivation(id, Some(Derivation { codec: codec.into(), params: pid, inputs: Vec::from([*input]) })).map_err(|_| String::from("store"))?;
        self.derived.insert(
            id,
            DerivedRun {
                owner: node,
                codec: codec.into(),
                version,
                fixed: digest,
                fixed_enc: enc(params),
                input: *input,
                state_enc: enc(&Value::Null),
                in_off: input.offset,
                cache_start: 0,
                cache: Vec::new(),
                out_pos: 0,
                inbox: Vec::new(),
                pass_done: false,
                end: None,
                stats: DerivedStats::default(),
            },
        );
        Ok(id)
    }

    pub fn derived_stats(&self, source: u64) -> Option<DerivedStats> {
        self.derived.get(&source).map(|r| r.stats)
    }

    /// How a derived source ended, once decoded to its end.
    pub fn derived_end(&self, source: u64) -> Option<DerivedEnd> {
        self.derived.get(&source).and_then(|r| r.end.clone())
    }

    /// Decode a derived source to its end if it has not been, and say how it ended.
    pub fn derived_finish(&mut self, source: u64) -> Option<DerivedEnd> {
        self.derived_fill(source, 0, u64::MAX);
        self.derived_end(source)
    }

    /// Bytes of a range of any source, derived ones decoded on demand. Short at the end of the source
    /// and at a hole; empty inside a hole.
    pub fn read_range(&mut self, range: Extent) -> Vec<u8> {
        if !self.derived.contains_key(&range.source) {
            return self.sources.read_up_to(range);
        }
        let want = self.derived_available(range);
        if want == 0 {
            return Vec::new();
        }
        let Some(run) = self.derived.get(&range.source) else { return Vec::new() };
        if range.offset < run.cache_start {
            return Vec::new();
        }
        let from = (range.offset - run.cache_start) as usize;
        let to = (from + want as usize).min(run.cache.len());
        run.cache.get(from..to).map(<[u8]>::to_vec).unwrap_or_default()
    }

    /// How many bytes of `range` of a derived source exist (decoding as needed).
    pub(super) fn derived_available(&mut self, range: Extent) -> u64 {
        self.derived_fill(range.source, range.offset, range.offset.saturating_add(range.length));
        let Some(run) = self.derived.get(&range.source) else { return 0 };
        let mut have = run.out_pos.saturating_sub(range.offset).min(range.length);
        if range.offset < run.cache_start {
            have = 0;
        }
        if let Ok(row) = self.store.source(range.source) {
            for h in &row.holes {
                if h.offset <= range.offset && range.offset < h.offset + h.length {
                    return 0;
                }
                if h.offset > range.offset {
                    have = have.min(h.offset - range.offset);
                }
            }
        }
        have
    }

    /// Decode until the output covers `upto`, keeping `offset` readable.
    fn derived_fill(&mut self, source: u64, offset: u64, upto: u64) {
        let Some(mut run) = self.derived.remove(&source) else { return };
        if offset < run.cache_start || (run.end.is_some() && run.pass_done && offset < run.cache_start) {
            self.derived_restart(source, &mut run, offset);
        }
        let mut idle = 0u32;
        while !run.pass_done && run.out_pos < upto {
            let before = run.out_pos;
            self.derived_step(source, &mut run);
            idle = if run.out_pos == before { idle + 1 } else { 0 };
            if idle > 100_000 {
                self.derived_finish_pass(source, &mut run, None, Some((ErrorCode::Internal, String::from("codec makes no progress"))));
            }
            self.trim(&mut run, offset);
        }
        self.trim(&mut run, offset);
        self.derived.insert(source, run);
    }

    fn trim(&self, run: &mut DerivedRun, offset: u64) {
        let keep = self.config.derived_keep;
        if run.cache.len() > keep && run.cache_start < offset {
            let drop = (run.cache.len() - keep).min((offset - run.cache_start) as usize);
            run.cache.drain(..drop);
            run.cache_start += drop as u64;
        }
    }

    fn derived_restart(&mut self, source: u64, run: &mut DerivedRun, offset: u64) {
        let cp = self
            .store
            .source(source)
            .ok()
            .and_then(|s| s.checkpoints.iter().filter(|c| c.output_offset <= offset).max_by_key(|c| c.output_offset).cloned());
        match cp {
            Some(c) => {
                run.state_enc = c.state;
                run.in_off = c.input_offset;
                run.out_pos = c.output_offset;
                run.cache_start = c.output_offset;
            }
            None => {
                run.state_enc = enc(&Value::Null);
                run.in_off = run.input.offset;
                run.out_pos = 0;
                run.cache_start = 0;
            }
        }
        run.cache.clear();
        run.inbox.clear();
        run.pass_done = false;
        run.stats.resumes += 1;
    }

    fn derived_finish_pass(&mut self, source: u64, run: &mut DerivedRun, consumed: Option<u64>, error: Option<(ErrorCode, String)>) {
        run.pass_done = true;
        if run.end.is_none() {
            run.end = Some(DerivedEnd { length: run.out_pos, consumed, error });
            let _ = self.store.source_set_end(source, EndState::Final(run.out_pos));
        }
    }

    fn derived_step(&mut self, source: u64, run: &mut DerivedRun) {
        let limits = self.config.limits;
        let budget = self.config.budget;
        let input_end = run.input.offset + run.input.length;
        let span = Extent { source: run.input.source, offset: run.in_off, length: input_end.saturating_sub(run.in_off) };
        let ends = Vec::from([msg::SourceEnd {
            source: span.source,
            end: self.store.source(span.source).map(|s| to_msg_end(s.end)).unwrap_or(msg::EndState::Unknown),
        }]);
        let key: CtxKey = (run.codec.clone(), run.version.clone(), run.fixed);
        let out_bytes = {
            let parts = InputParts { node: run.owner, span, digest: run.fixed, fixed_enc: &run.fixed_enc, state_enc: &run.state_enc, live: false, save: false, inbox: &run.inbox, ends, budget };
            self.call(&key, &parts, None)
        };
        run.inbox.clear();
        run.stats.steps += 1;
        let out_bytes = match out_bytes {
            Ok((b, _)) => b,
            Err(_) => return self.derived_finish_pass(source, run, None, Some((ErrorCode::Internal, String::from("codec trapped")))),
        };
        let Ok(out) = msg::Output::decode(&out_bytes, &limits) else {
            return self.derived_finish_pass(source, run, None, Some((ErrorCode::Internal, String::from("malformed codec output"))));
        };
        if out.live {
            // A codec's state is what its checkpoints are made of: it is always in the output.
            return self.derived_finish_pass(source, run, None, Some((ErrorCode::Internal, String::from("codec output is live"))));
        }
        for op in &out.ops {
            match op {
                Op::Emit { data, checkpoint } => {
                    run.cache.extend_from_slice(data);
                    run.out_pos += data.len() as u64;
                    run.stats.decoded += data.len() as u64;
                    if let Some((input_offset, state)) = checkpoint {
                        let have = self.store.source(source).map(|s| s.checkpoints.iter().any(|c| c.output_offset == run.out_pos)).unwrap_or(true);
                        if !have {
                            let _ = self.store.source_add_checkpoint(source, Checkpoint { input_offset: *input_offset, output_offset: run.out_pos, state: enc(state) });
                        }
                    }
                }
                Op::Hole { length, error } => {
                    let known = self.store.source(source).map(|s| s.holes.iter().any(|h| h.offset == run.out_pos)).unwrap_or(true);
                    if !known {
                        let _ = self.store.source_add_hole(
                            source,
                            Hole { offset: run.out_pos, length: *length, error: StoredError { code: error.code.name().into(), message: error.message.into() } },
                        );
                    }
                    let zeros = (*length).min(1 << 26) as usize;
                    run.cache.resize(run.cache.len() + zeros, 0);
                    run.out_pos += zeros as u64;
                }
                _ => {
                    return self.derived_finish_pass(source, run, None, Some((ErrorCode::Internal, String::from("a codec may only emit and hole"))));
                }
            }
        }
        run.state_enc = enc(&out.state);
        let mut served = false;
        let mut room = budget.bytes;
        for req in &out.requests {
            if let Request::Bytes { id, ranges } = req {
                for r in ranges {
                    let end = input_end.min(r.offset.saturating_add(r.length));
                    let want = Extent { length: end.saturating_sub(r.offset).min(room), ..*r };
                    let data = if r.source == run.input.source || self.derived.contains_key(&r.source) || self.store.source(r.source).is_ok() {
                        self.read_range(want)
                    } else {
                        Vec::new()
                    };
                    room = room.saturating_sub(data.len() as u64);
                    run.inbox.push(Inbound::Window { id: *id, range: *r, data });
                    served = true;
                }
            }
        }
        match &out.status {
            Status::Again => {}
            Status::Wait if served => {}
            Status::Wait => self.derived_finish_pass(source, run, None, Some((ErrorCode::Internal, String::from("codec waits without a request")))),
            Status::Done(n) => {
                let consumed = run.in_off - run.input.offset + *n;
                self.derived_finish_pass(source, run, Some(consumed), None);
            }
            Status::Failed(e) => self.derived_finish_pass(source, run, None, Some((e.code, String::from(e.message)))),
        }
    }
}
