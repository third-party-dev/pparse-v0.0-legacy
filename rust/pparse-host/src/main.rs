//! `pparse`: parse a file with discovered plugins and print the tree, dump the store, record the
//! plugin steps, or replay a recording against a plugin.

mod json;
mod record;

use pparse_cbor::{Decoder, Limits, Value};
use pparse_core::{Config, Driver, EndState, Extent, NodeRef, Order, PluginProber, Plugins, Resolver, RunState, Sample, ScanPolicy, Store};
use pparse_platform::{Discovery, Registry, SourceSet};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
usage:
  pparse parse FILE [--plugins DIR]... [--parser NAME] [--dump diag|json|bin|xml] [--fidelity index|values|resume]
                    [--budget N]
                    [--depth N] [--order breadth|depth] [--fresh-contexts] [--record DIR] [--stats] [-v]
  pparse get UNIPATH... [--plugins DIR]... [--bytes | --dump FORMAT] [the other options of parse]
  pparse replay RECORDING --plugin ID [--plugins DIR]...
  pparse xml FILE [--fidelity index|values|resume]   (a binary dump to XML; FILE.xml to the binary dump)
  pparse plugins [--plugins DIR]...

Plugin directories come from --plugins, or PPARSE_PLUGINS (colon separated).
parse prints the tree; --dump prints the whole store instead. --budget N is the substeps a plugin
gets per step. --order picks which unloaded node loads next (default breadth). --stats prints bytes read from sources and peak RSS to stderr. --record DIR writes DIR/<plugin>.steps for every plugin that ran; replay checks a
recording against a plugin.
get opens the one object a unipath leads to (FILE#ns+zip:/name#ns+json:/key; spec/unipath.md) and prints
its tree, loading only that object and what the path goes through. Several UNIPATHs are the parts of one.
--bytes writes the object's bytes instead.";

/// The WASM engine dispatches instructions with nested calls, which a debug build does not turn into
/// jumps: a long run overflows the usual 8 MiB main stack. Virtual memory only; untouched pages cost
/// nothing.
const STACK: usize = 1 << 30;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match std::thread::Builder::new().stack_size(STACK).spawn(move || main_with(args)) {
        Ok(h) => h.join().unwrap_or(ExitCode::from(101)),
        Err(_) => main_with(std::env::args().skip(1).collect()),
    }
}

fn main_with(args: Vec<String>) -> ExitCode {
    match run(args) {
        Ok(code) => code,
        Err(message) => {
            eprintln!("pparse: {message}");
            ExitCode::from(2)
        }
    }
}

#[derive(Default)]
struct Options {
    positional: Vec<String>,
    plugins: Vec<PathBuf>,
    parser: Option<String>,
    plugin: Option<String>,
    dump: Option<String>,
    fidelity: Option<String>,
    budget: Option<u64>,
    depth: Option<usize>,
    order: Option<Order>,
    fresh: bool,
    record: Option<PathBuf>,
    verbose: bool,
    stats: bool,
    bytes: bool,
}

fn parse_args(args: Vec<String>) -> Result<Options, String> {
    let mut o = Options::default();
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        match a.as_str() {
            "--plugins" => o.plugins.push(PathBuf::from(value("--plugins")?)),
            "--parser" => o.parser = Some(value("--parser")?),
            "--plugin" => o.plugin = Some(value("--plugin")?),
            "--dump" => {
                let f = value("--dump")?;
                if !["diag", "json", "bin", "xml"].contains(&f.as_str()) {
                    return Err(format!("--dump takes diag, json, bin or xml, not {f}"));
                }
                o.dump = Some(f);
            }
            "--fidelity" => {
                let f = value("--fidelity")?;
                if pparse_xml::Fidelity::from_name(&f).is_none() {
                    return Err(format!("--fidelity takes index, values or resume, not {f}"));
                }
                o.fidelity = Some(f);
            }
            "--budget" => o.budget = Some(value("--budget")?.parse().map_err(|_| "--budget takes a number")?),
            "--depth" => o.depth = Some(value("--depth")?.parse().map_err(|_| "--depth takes a number")?),
            "--order" => {
                o.order = Some(match value("--order")?.as_str() {
                    "breadth" => Order::Breadth,
                    "depth" => Order::Depth,
                    f => return Err(format!("--order takes breadth or depth, not {f}")),
                })
            }
            "--fresh-contexts" => o.fresh = true,
            "--record" => o.record = Some(PathBuf::from(value("--record")?)),
            "-v" | "--verbose" => o.verbose = true,
            "--stats" => o.stats = true,
            "--bytes" => o.bytes = true,
            "-h" | "--help" => o.positional.push("help".into()),
            s if s.starts_with("--") => return Err(format!("unknown option {s}\n{USAGE}")),
            _ => o.positional.push(a),
        }
    }
    if o.plugins.is_empty() {
        if let Ok(dirs) = std::env::var("PPARSE_PLUGINS") {
            o.plugins = dirs.split(':').filter(|d| !d.is_empty()).map(PathBuf::from).collect();
        }
    }
    Ok(o)
}

fn run(args: Vec<String>) -> Result<ExitCode, String> {
    let mut o = parse_args(args)?;
    if o.positional.is_empty() || o.positional[0] == "help" {
        println!("{USAGE}");
        return Ok(ExitCode::SUCCESS);
    }
    let command = o.positional.remove(0);
    match command.as_str() {
        "parse" => parse(o),
        "get" => get(o),
        "replay" => replay(o),
        "plugins" => list_plugins(o),
        "xml" => xml_command(o),
        other => Err(format!("unknown command {other}\n{USAGE}")),
    }
}

fn discover(o: &Options) -> Result<Registry, String> {
    if o.plugins.is_empty() {
        return Err("no plugin directory: use --plugins DIR or set PPARSE_PLUGINS".into());
    }
    let mut d = Discovery::new();
    for dir in &o.plugins {
        d.add_directory(dir);
    }
    let reg = d.scan();
    if o.verbose {
        for s in reg.skipped() {
            eprintln!("skipped {}: {}", s.path.display(), s.reason);
        }
    }
    Ok(reg)
}

fn list_plugins(o: Options) -> Result<ExitCode, String> {
    let reg = discover(&o)?;
    for p in reg.plugins() {
        println!("{} {} {}", p.id, p.version, p.kind.name());
    }
    for p in reg.profiles() {
        println!("profile {} ({})", p.name, p.plugin);
    }
    Ok(ExitCode::SUCCESS)
}

fn parse(o: Options) -> Result<ExitCode, String> {
    let [file] = &o.positional[..] else { return Err(format!("parse takes one FILE\n{USAGE}")) };
    let file = PathBuf::from(file);
    let reg = discover(&o)?;
    let scanner = reg.scanner();

    let (mut set, failed) = reg.plugin_set();
    for (id, why) in &failed {
        eprintln!("plugin {id} unavailable: {why}");
    }
    let mut store = Store::new();
    let mut sources = SourceSet::new();
    let src = sources.add_file(&mut store, &file).map_err(|e| format!("{}: {e}", file.display()))?;
    let length = match store.source(src).map_err(|_| "source vanished")?.end {
        EndState::Final(n) | EndState::Pending(n) => n,
        EndState::Unknown => 0,
    };
    let span = Extent { source: src, offset: 0, length };

    // Identify from the name, the first bytes and what the plugins say about the content.
    let mut head = vec![0u8; scanner.sample_len().max(16).min(1 << 16)];
    let n = std::fs::File::open(&file).and_then(|mut f| f.read(&mut head)).map_err(|e| format!("{}: {e}", file.display()))?;
    head.truncate(n);
    pparse_platform::count_read(n as u64);
    let name = file.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let chosen = match &o.parser {
        Some(p) => scanner.match_for(p).ok_or_else(|| format!("no parser or profile named {p}"))?,
        None => {
            let mut bundle_file = |e: &pparse_core::Entry| std::fs::read(reg.profile(&e.name)?.data_file.as_ref()?).ok();
            let mut prober = PluginProber { plugins: &mut set, sources: &mut sources, span, bundle_file: &mut bundle_file };
            let mut winners = scanner.identify(&Sample { name, head: &head }, &mut prober);
            match winners.len() {
                0 => return Err(format!("no plugin identifies {name}; name one with --parser")),
                1 => winners.remove(0),
                _ => {
                    let names: Vec<&str> = winners.iter().map(|m| m.name.as_str()).collect();
                    return Err(format!("{name} is identified by several parsers ({}); choose one with --parser", names.join(", ")));
                }
            }
        }
    };
    if o.verbose {
        eprintln!("parser {} (plugin {}) confidence {:?}", chosen.name, chosen.plugin, chosen.confidence);
    }

    let config = config(&o);
    let (code, store) = match &o.record {
        Some(dir) => {
            let plugins = record::RecordingPlugins::new(set, dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            drive(Driver::new(store, plugins, sources, ScanPolicy::default(), config), &chosen, span, &reg, &o)?
        }
        None => drive(Driver::new(store, set, sources, ScanPolicy::default(), config), &chosen, span, &reg, &o)?,
    };

    print_stats(&o);
    show(&o, &store, code.0)?;
    Ok(match code.1 {
        RunState::Done => ExitCode::SUCCESS,
        RunState::Failed => ExitCode::from(1),
        _ => ExitCode::from(3),
    })
}

fn config(o: &Options) -> Config {
    let mut config = Config { reuse_contexts: !o.fresh, order: o.order.unwrap_or_default(), ..Config::default() };
    if let Some(n) = o.budget {
        config.budget.substeps = n;
    }
    config
}

fn print_stats(o: &Options) {
    if o.stats {
        // Peak resident set size from the kernel (Linux); 0 where it is not available.
        let rss = std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1).and_then(|n| n.parse::<u64>().ok())))
            .unwrap_or(0);
        eprintln!("bytes_read={} peak_rss_kib={rss}", pparse_platform::bytes_read());
    }
}

/// Print the tree under `root`, or the whole store in the format `--dump` names.
fn show(o: &Options, store: &Store, root: NodeRef) -> Result<(), String> {
    let out = std::io::stdout();
    let mut out = out.lock();
    match o.dump.as_deref() {
        None => print_tree(&mut out, store, root),
        Some("bin") => out.write_all(&store.dump()).map_err(|e| e.to_string())?,
        Some("xml") => {
            let fid = pparse_xml::Fidelity::from_name(o.fidelity.as_deref().unwrap_or("resume")).unwrap_or(pparse_xml::Fidelity::Resume);
            let mut buf = std::io::BufWriter::new(&mut out);
            pparse_xml::write_store(store, fid, &mut buf).map_err(|e| e.to_string())?;
            buf.flush().map_err(|e| e.to_string())?;
        }
        Some(format) => {
            let bytes = store.dump();
            let mut d = Decoder::new(&bytes, Limits::DEFAULT).map_err(|_| "the dump does not decode")?;
            let mut items = Vec::new();
            while d.remaining() > 0 {
                items.push(d.value().map_err(|_| "the dump does not decode")?);
            }
            if format == "diag" {
                for item in &items {
                    writeln!(out, "{}", pparse_cbor::diag::print(item)).map_err(|e| e.to_string())?;
                }
            } else {
                writeln!(out, "{}", json::to_string(&Value::List(items))).map_err(|e| e.to_string())?;
            }
        }
    }
    Ok(())
}

fn get(o: Options) -> Result<ExitCode, String> {
    if o.positional.is_empty() {
        return Err(format!("get takes a UNIPATH\n{USAGE}"));
    }
    if o.bytes && o.dump.is_some() {
        return Err("--bytes and --dump exclude each other".into());
    }
    let (set, failed) = discover(&o)?.plugin_set();
    for (id, why) in &failed {
        eprintln!("plugin {id} unavailable: {why}");
    }
    let (store, sources) = (Store::new(), SourceSet::new());
    match &o.record {
        Some(dir) => {
            let plugins = record::RecordingPlugins::new(set, dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            get_with(Driver::new(store, plugins, sources, ScanPolicy::default(), config(&o)), &o)
        }
        None => get_with(Driver::new(store, set, sources, ScanPolicy::default(), config(&o)), &o),
    }
}

/// An I/O error as the system words it, without Rust's error number.
fn os_error(e: std::io::Error) -> String {
    let s = e.to_string();
    s.split(" (os error").next().unwrap_or(&s).to_string()
}

fn get_with<P: Plugins>(mut driver: Driver<P, SourceSet, ScanPolicy>, o: &Options) -> Result<ExitCode, String> {
    let mut open_file = |store: &mut Store, sources: &mut SourceSet, path: &[u8]| {
        use std::os::unix::ffi::OsStrExt;
        let id = sources.add_file(store, std::path::Path::new(std::ffi::OsStr::from_bytes(path))).map_err(os_error)?;
        match store.source(id).map(|s| s.end) {
            Ok(EndState::Final(n) | EndState::Pending(n)) => Ok((id, n)),
            _ => Ok((id, 0)),
        }
    };
    let chain: Vec<&str> = o.positional.iter().map(String::as_str).collect();
    let mut resolver = Resolver::new(&mut driver, &mut open_file);
    let unchecked = |r: &Resolver<P, SourceSet>| {
        if !r.unchecked().is_empty() {
            eprintln!("pparse: not checked: {}", r.unchecked().join(", "));
        }
    };
    if o.bytes {
        let at = resolver.resolve(&chain).map_err(|e| e.text())?;
        let range = resolver.data(&at).map_err(|e| e.text())?;
        let mut out = std::io::stdout().lock();
        let mut failed = None;
        let done = resolver.pieces(range, |b| {
            failed = out.write_all(b).err();
            failed.is_none()
        });
        if let Some(e) = failed.or(out.flush().err()) {
            return Err(os_error(e));
        }
        if done != range.length {
            return Err(format!("only {done} of {} bytes are there", range.length));
        }
        unchecked(&resolver);
        print_stats(o);
        return Ok(ExitCode::SUCCESS);
    }
    let node = resolver.node(&chain).map_err(|e| e.text())?;
    unchecked(&resolver);
    driver.policy_mut().depth = o.depth;
    let state = driver.load_all(node).map_err(|e| format!("load failed: {e:?}"))?;
    if state == RunState::Waiting {
        eprintln!("pparse: the parse is waiting for more of the source");
    }
    print_stats(o);
    show(o, &driver.store, node)?;
    // A node that a parser made while it built another one has no run of its own.
    let part = matches!(driver.store.thunk(node), Ok(None));
    Ok(match state {
        RunState::Done => ExitCode::SUCCESS,
        _ if part => ExitCode::SUCCESS,
        RunState::Failed => ExitCode::from(1),
        _ => ExitCode::from(3),
    })
}

/// Open the chosen parser over the file and load it; returns (root, final state) and the store.
fn drive<P: Plugins, S: pparse_core::Sources>(
    mut driver: Driver<P, S, ScanPolicy>,
    chosen: &pparse_core::Match,
    span: Extent,
    reg: &Registry,
    o: &Options,
) -> Result<((pparse_core::NodeRef, RunState), Store), String> {
    let data = reg.profile(&chosen.name).and_then(|p| p.data_file.clone());
    let mut bundle_file = |_: &str| data.as_ref().and_then(|p| std::fs::read(p).ok());
    let (root, state) = reg.scanner().open(&mut driver, chosen, span, &mut bundle_file).map_err(|e| format!("cannot open {}: {e:?}", chosen.name))?;
    let state = if state == RunState::Idle {
        // The command line asks for the tree: load it, to the depth given or all of it.
        driver.policy_mut().depth = o.depth;
        driver.load_all(root).map_err(|e| format!("load failed: {e:?}"))?
    } else {
        state
    };
    if state == RunState::Waiting {
        eprintln!("pparse: the parse is waiting for more of the source");
    }
    Ok(((root, state), driver.store))
}

fn print_tree(out: &mut impl Write, store: &Store, root: pparse_core::NodeRef) {
    let _ = store.walk(root, |n, depth| {
        if let Ok(v) = store.node(n) {
            let span = v.span.map(|s| format!(" @{}:{}+{}", s.source, s.offset, s.length)).unwrap_or_default();
            let flags = format!("{}{}", if v.failed { " [failed]" } else { "" }, if v.truncated { " [truncated]" } else { "" });
            let value = match v.value {
                Value::Null => String::new(),
                other => format!(" = {}", pparse_cbor::diag::print(&other)),
            };
            let _ = writeln!(out, "{}{}{span}{value}{flags}", "  ".repeat(depth), v.kind);
            for (_, e) in store.errors(n).unwrap_or_default() {
                let _ = writeln!(out, "{}  ! {}: {}", "  ".repeat(depth), e.code, e.message);
            }
        }
        true
    });
}

fn replay(o: Options) -> Result<ExitCode, String> {
    let [file] = &o.positional[..] else { return Err(format!("replay takes one RECORDING\n{USAGE}")) };
    let file = PathBuf::from(file);
    let id = match &o.plugin {
        Some(id) => id.clone(),
        None => file.file_stem().and_then(|s| s.to_str()).map(str::to_string).ok_or("name the plugin with --plugin ID")?,
    };
    let reg = discover(&o)?;
    let (mut set, failed) = reg.plugin_set();
    if let Some((_, why)) = failed.iter().find(|(i, _)| *i == id) {
        return Err(format!("plugin {id} unavailable: {why}"));
    }
    if set.version(&id).is_none() {
        return Err(format!("no plugin {id} found"));
    }
    let report = record::replay(&file, &id, &mut set)?;
    println!("{} step(s) in {} context(s) replayed against {id}", report.steps, report.contexts);
    for p in &report.problems {
        println!("{p}");
    }
    Ok(if report.problems.is_empty() { ExitCode::SUCCESS } else { ExitCode::from(1) })
}

/// `pparse xml FILE`: a binary dump becomes XML (at `--fidelity`, default resume); an XML document becomes
/// the binary dump (resume fidelity only).
fn xml_command(o: Options) -> Result<ExitCode, String> {
    let [file] = &o.positional[..] else { return Err(format!("xml takes one FILE\n{USAGE}")) };
    let bytes = std::fs::read(file).map_err(|e| format!("{file}: {e}"))?;
    let out = std::io::stdout();
    let mut out = out.lock();
    if bytes.first().is_some_and(|b| *b == b'<') {
        let dump = pparse_xml::read_dump(&bytes[..]).map_err(|e| e.to_string())?;
        out.write_all(&dump).map_err(|e| e.to_string())?;
    } else {
        let fid = pparse_xml::Fidelity::from_name(o.fidelity.as_deref().unwrap_or("resume")).unwrap_or(pparse_xml::Fidelity::Resume);
        let mut buf = std::io::BufWriter::new(&mut out);
        pparse_xml::write_dump_bytes(&bytes, fid, &mut buf).map_err(|e| e.to_string())?;
        buf.flush().map_err(|e| e.to_string())?;
    }
    Ok(ExitCode::SUCCESS)
}
