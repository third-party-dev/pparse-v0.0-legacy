//! The truncation suite (plan section 12) on the Rust host: every parser runs on every prefix of every
//! fixture (a sample plus every structure boundary for big ones) and the results must be
//!
//! * free of panics and hangs (the run returns);
//! * prefix stable: each finished node of the tree of a prefix is in the tree of the whole file at the
//!   same place, with the same kind, span and value; nodes that were cut (failed, truncated, with an
//!   error) only need the same kind and a child list that is a prefix of the whole file's;
//! * positioned exactly: no span in the file's own source reaches past the prefix, a finished root
//!   uses no more bytes than it was given, and from the size the whole tree used on, the tree is
//!   the whole file's;
//! * monotone: a longer prefix never has less than a shorter one (the shorter tree is a prefix of the
//!   longer).
//!
//! `PPARSE_TRUNC_ONLY=tflite` runs only the cases whose parser or fixture contains the text.
//! Adding a fixture is one line in `CASES` (parser, fixture, every-prefix limit).

use pparse_cbor::Value;
use pparse_core::{Config, Driver, Extent, NodeRef, RunState, ScanPolicy, Store};
use pparse_platform::{Discovery, SourceSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

/// (parser, fixture, up to this many bytes every prefix is run; bigger files get a sample and the
/// boundaries), plus the boundaries to try: multiples of this many bytes (0 = none) and a byte either side.
const CASES: &[(&str, &str, usize, usize)] = &[
    ("json", "mixed.json", 4096, 0),
    ("json", "duplicates.json", 4096, 0),
    ("json", "nested.json", 4096, 0),
    ("safetensors", "model.safetensors", 4096, 0),
    ("gzip", "single.gz", 4096, 0),
    ("gzip", "multi.gz", 4096, 0),
    ("gzip", "weights.tar.gz", 4096, 0),
    ("tar", "ustar.tar", 600, 512),
    ("tar", "gnu.tar", 600, 512),
    ("tar", "pax.tar", 600, 512),
    ("tar", "weights.tar", 600, 512),
    ("pickle", "sample-p0.pkl", 2000, 0),
    ("pickle", "sample-p2.pkl", 2000, 0),
    ("pickle", "sample-p4.pkl", 2000, 0),
    ("zip", "stored.zip", 4096, 0),
    ("zip", "deflated.zip", 4096, 0),
    ("zip", "descriptor.zip", 4096, 0),
    ("zip", "zip64.zip", 4096, 0),
    ("zip", "methods.zip", 4096, 0),
    ("zip", "sample.npz", 4096, 0),
    ("pytorch", "torch.pt", 2000, 0),
    ("pytorch", "torch-sd.pt", 2000, 0),
    ("pytorch", "torch-legacy.pt", 2000, 0),
    ("tflite", "tiny.tflite", 2000, 0),
    ("tflite", "external.tflite", 2000, 0),
    ("tflite", "metadata.tflite", 2000, 0),
    ("gguf", "plain.gguf", 4096, 0),
    ("gguf", "big-endian.gguf", 4096, 0),
    ("gguf", "v1.gguf", 4096, 0),
    ("numpy", "matrix.npy", 4096, 0),
    ("numpy", "records.npy", 4096, 0),
    ("numpy", "objects.npy", 4096, 0),
    ("onnx", "plain.onnx", 4096, 0),
    ("onnx", "external.onnx", 4096, 0),
    ("paddle", "paddle.pdmodel", 0, 29),
    ("protobuf", "config.pbtxt", 4096, 0),
    ("mlnet", "mlnet/data.idv", 1024, 0),
    ("mlnet", "mlnet/schema.idv", 292, 0),
    ("mlnet", "mlnet/predict.key", 372, 0),
    ("mlnet", "mlnet/termxf.key", 366, 0),
    ("mlnet", "mlnet/concat.key", 378, 0),
    ("mlnet", "mlnet/terms.key", 370, 0),
    ("mlnet", "mlnet/onnx.key", 378, 0),
    ("mlnet", "mlnet/loader.key", 403, 0),
    ("mlnet", "mlnet/scaler.key", 408, 0),
    ("mlnet", "mlnet/pixels.key", 410, 0),
    ("mlnet", "mlnet/normalizer.key", 424, 0),
    ("mlnet", "mlnet/affine_sparse.key", 332, 0),
    ("mlnet", "mlnet/affine.key", 340, 0),
    ("mlnet", "mlnet/tweedie.key", 457, 0),
    ("mlnet", "mlnet/forest.key", 579, 0),
    ("mlnet", "mlnet/multiclass.key", 364, 0),
    ("mlnet", "mlnet/legacy.key", 269, 0),
    ("mlnet", "mlnet/sparse.key", 332, 0),
    ("mlnet", "mlnet/linear.key", 324, 0),
    ("mlnet", "mlnet/copy.key", 328, 0),
    ("mlnet", "mlnet/chain.key", 304, 0),
    ("catboost", "catboost/lossguide.cbm", 1024, 0),
    ("catboost", "catboost/multiclass.cbm", 1024, 0),
    ("catboost", "catboost/regression.cbm", 1024, 0),
    ("catboost", "catboost/categorical.cbm", 1024, 0),
    ("lightgbm", "lightgbm/regression.txt", 512, 0),
    ("lightgbm", "lightgbm/multiclass.txt", 512, 0),
    ("lightgbm", "lightgbm/categorical.txt", 512, 0),
    ("lightgbm", "lightgbm/linear.txt", 512, 0),
    ("xgboost", "xgboost/multiclass.model", 2207, 0),
    ("xgboost", "xgboost/gblinear.model", 508, 0),
    ("xgboost", "xgboost/dart.model", 1732, 0),
    ("xgboost", "xgboost/gbtree.model", 1310, 0),
    ("imgdnn", "imgdnn/tiny.params", 135, 0),
    ("imgdnn", "imgdnn/tiny.json", 828, 0),
    ("vnnmodel", "vnnmodel/one.vnnmodel", 993, 0),
    ("vnnmodel", "vnnmodel/layers.vnnmodel", 3716, 0),
    ("snapml", "snapml/model.dnn", 191, 0),
    ("snapml", "snapml/legacy.dnn", 161, 0),
    ("cambricon", "cambricon/old.cambricon", 1862, 0),
    ("cambricon", "cambricon/kernels.cambricon", 1428, 0),
    ("cambricon", "cambricon/binary.cambricon", 1898, 0),
    ("cambricon", "cambricon/text.cambricon", 938, 0),
    ("tensorrt", "tensorrt/payload-ef.engine", 660, 0),
    ("tensorrt", "tensorrt/payload.engine", 684, 0),
    ("tensorrt", "tensorrt/tagged-modern.engine", 1060, 0),
    ("tensorrt", "tensorrt/tagged.trt", 1483, 0),
    ("tensorrt", "tensorrt/unknown.plan", 14, 0),
    ("tensorrt", "tensorrt/sections.plan", 156, 0),
    ("tensorrt", "tensorrt/modern.engine", 723, 0),
    ("tensorrt", "tensorrt/raw60.trt", 33, 0),
    ("tensorrt", "tensorrt/raw0.trt", 33, 0),
    ("hef", "hailo/graph.hef", 230, 0),
    ("om", "om/camera.om", 250, 0),
    ("om", "om/encrypted.om", 500, 13),
    ("om", "om/narrow.om", 1106, 0),
    ("om", "om/model.om", 1157, 0),
    ("samsung_nnc", "nnc/v28.ncp", 1112, 0),
    ("samsung_nnc", "nnc/v27.ncp", 860, 0),
    ("samsung_nnc", "nnc/v29.nnc", 300, 307),
    ("samsung_nnc", "nnc/v28.nnc", 300, 211),
    ("ennc", "nnc/v27.nnc", 300, 31),
    ("qnn", "qnn/wrapped.bin", 336, 0),
    ("qnn", "qnn/context.bin", 80, 0),
    ("hef", "hailo/v3.hef", 200, 331),
    ("hef", "hailo/v2.hef", 75, 0),
    ("hef", "hailo/v1.hef", 59, 0),
    ("hef", "hailo/v0.hef", 51, 0),
    ("xmodel", "xmodel/model.xmodel", 151, 0),
    ("espdl", "espdl/pdl3.espdl", 200, 97),
    ("espdl", "espdl/pdl2.espdl", 200, 97),
    ("espdl", "espdl/gemm_c.espdl", 400, 29),
    ("kmodel", "kmodel/v7.kmodel", 248, 0),
    ("kmodel", "kmodel/v6.kmodel", 200, 0),
    ("kmodel", "kmodel/v5.kmodel", 264, 0),
    ("kmodel", "kmodel/v4.kmodel", 228, 0),
    ("kmodel", "kmodel/v3.kmodel", 128, 0),
    ("rknn", "rknn/commands.rknn", 1048, 3),
    ("rknn", "rknn/rv1106.rknn", 606, 0),
    ("rknn", "rknn/custom.rknn", 226, 0),
    ("rknn", "rknn/legacy.rknn", 149, 0),
    ("rknn", "rknn/tiny.rknn", 681, 0),
    ("pickle", "lasagne/net.joblib", 1100, 0),
    ("nd4j", "dl4j/CustomLayerExample_Output_100b6_double.bin", 400, 0),
    ("bigdl_weights", "bigdl/weight", 200, 0),
    ("bigdl", "bigdl/model.bigdl", 300, 0),
    ("nnabla", "nnabla/parameter.protobuf", 100, 0),
    ("nnabla", "nnabla/network.nntxt", 500, 7),
    ("nnb", "nnabla/functions.nnb", 700, 7),
    ("nnb", "nnabla/int16.nnb", 700, 0),
    ("nnb", "nnabla/model.nnb", 700, 0),
    ("espresso", "espresso/model.espresso.weights", 200, 0),
    ("tvm", "tvm/constant.ro", 400, 0),
    ("tvm", "tvm/modern.params", 200, 0),
    ("tvm", "tvm/legacy.params", 200, 0),
    ("dot", "dot/undirected.gv", 100, 0),
    ("dot", "dot/grammar.dot", 700, 0),
    ("dot", "dot/onnx.dot", 700, 7),
    ("dot", "dot/fx.dot", 1200, 7),
    ("cuda_fatbin", "cuda_fatbin/tiny.fatbin", 4096, 0),
    ("macho", "macho/universal.dylib", 4096, 0),
    ("macho", "macho/tiny_be32.dylib", 4096, 0),
    ("macho", "macho/tiny.dylib", 4096, 0),
    ("pe", "pe/tiny32.dll", 4096, 0),
    ("pe", "pe/tiny.dll", 4096, 0),
    ("elf", "elf/gpu.so", 4096, 0),
    ("elf", "elf/extended.so", 4096, 0),
    ("elf", "elf/sectionless.so", 4096, 0),
    ("elf", "elf/tiny_be32.o", 4096, 0),
    ("elf", "elf/tiny.so", 4096, 0),
    ("java", "java/jdk.ser", 4096, 0),
    ("java", "java/handles.ser", 4096, 0),
    ("java", "java/custom.ser", 4096, 0),
    ("java", "java/external.ser", 4096, 0),
    ("java", "java/fields.ser", 4096, 0),
    ("ubjson", "ubjson/types.ubj", 4096, 0),
    ("bson", "bson/types.bson", 1024, 5),
    ("megengine", "megengine/tiny.mge", 4096, 0),
    ("uff", "uff/tiny.pbtxt", 4096, 0),
    ("uff", "uff/tiny.uff", 4096, 0),
    ("nnef", "nnef/weights/w.dat", 4096, 0),
    ("nnef", "nnef/graph.quant", 4096, 0),
    ("nnef", "nnef/graph.nnef", 4096, 0),
    ("cntk-v2", "cntk/tiny_v2.model", 4096, 0),
    ("cntk", "cntk/tiny_v1.cmf", 4096, 0),
    ("torch7", "torch7/gmodule.t7", 4096, 0),
    ("torch7", "torch7/tiny_ascii.t7", 4096, 0),
    ("torch7", "torch7/tiny.t7", 4096, 0),
    ("barracuda", "barracuda/half_v18.nn", 4096, 0),
    ("barracuda", "barracuda/tiny.nn", 4096, 0),
    ("mxnet", "mxnet/scalar-v3.params", 4096, 0),
    ("mxnet", "mxnet/dense-v1.params", 4096, 0),
    ("mxnet", "mxnet/tiny-0000.params", 4096, 0),
    ("mediapipe-graph", "mediapipe/graph.pbtxt", 4096, 0),
    ("mediapipe-graph", "mediapipe/graph.binarypb", 4096, 0),
    ("mslite", "mslite/msl2.ms", 128, 7),
    ("mslite-1", "mslite/msl1.ms", 128, 7),
    ("mindir", "mindir/tiny.mindir", 4096, 0),
    ("tengine", "tengine/tiny.tmfile", 4096, 0),
    ("tnn", "tnn/packed.tnnmodel", 4096, 0),
    ("tnn", "tnn/packed.tnnproto", 4096, 0),
    ("ncnn", "ncnn/tiny.param.bin", 4096, 0),
    ("ncnn", "ncnn/tiny.param", 4096, 0),
    ("transformers", "transformers/config.json", 4096, 0),
    ("executorch", "executorch/segment.pte", 128, 7),
    ("executorch", "executorch/graph.pte", 128, 7),
    ("flat-tensor", "executorch/data.ptd", 128, 7),
    ("mlpackage", "coreml/program.mlpackage/Manifest.json", 4096, 0),
    ("mil_blob", "coreml/program.mlpackage/Data/com.apple.CoreML/weights/weight.bin", 4096, 0),
    ("coreml", "coreml/program.mlpackage/Data/com.apple.CoreML/model.mlmodel", 4096, 0),
    ("coreml", "coreml/network.mlmodel", 4096, 0),
    ("caffe", "caffe-old.caffemodel", 4096, 0),
    ("openvino", "openvino/mlp.xml", 0, 8),
    ("xml", "every.xml", 4096, 0),
    ("openvino", "openvino/mlp.xml", 0, 7),
    ("caffe", "caffe.prototxt", 4096, 0),
    ("caffe", "caffe.caffemodel", 4096, 0),
    ("caffe2", "caffe2/init_net.pb", 4096, 0),
    ("paddle_params", "paddle.pdiparams", 4096, 0),
    ("paddle_lite", "paddle-v1.nb", 4096, 0),
    ("paddle_lite", "paddle-v2.nb", 4096, 0),
    ("mlir", "mlir-resource-v6.mlirbc", 4096, 0),
    ("mlir", "mlir-vhlo.mlirbc", 4096, 0),
    ("tf-graph", "frozen.pb", 4096, 0),
    ("tf-meta-graph", "model.ckpt.meta", 4096, 0),
    ("tf-saved-model", "saved_model.pb", 4096, 0),
    ("hdf5", "compact.h5", 4096, 0),
    ("hdf5", "userblock.h5", 4096, 0),
    ("hdf5", "earliest.h5", 4096, 64),
    ("hdf5", "new-latest.h5", 4096, 64),
    ("tf_table", "bundle.index", 4096, 0),
    ("litertlm", "sections.litertlm", 0, 197),
    ("circle", "classic.circle", 4096, 0),
    ("circle", "modern.circle", 4096, 0),
    ("armnn", "small.armnn", 4096, 0),
    ("kann", "tiny.kgraph", 4096, 0),
    ("mnn", "tiny.mnn", 4096, 0),
    ("tosa", "conv2d.tosa", 4096, 0),
    ("tosa-v0", "fc_v0.80.tosa", 4096, 0),
    ("jax-export", "float32.jax", 4096, 0),
    ("tfrecord", "records.tfrecord", 4096, 0),
    ("tfrecord", "events.out.tfevents.1700000000.host", 4096, 0),
    ("tf_table", "sliced.ckpt", 4096, 0),
    ("ocdbt", "ocdbt/manifest.ocdbt", 4096, 0),
    ("nnr", "parts.nnc", 4096, 0),
    ("zarr", "zarr/zarr.json", 4096, 0),
    ("msgpack", "state.msgpack", 4096, 0),
    ("sevenzip", "files.7z", 4096, 0),
    ("sevenzip", "ppmd.7z", 4096, 0),
    ("rar", "rar5_odd.rar", 4096, 0),
    ("rar", "rar4_odd.rar", 4096, 0),
    ("rar", "rar5.rar", 300, 512),
    ("rar", "rar4.rar", 300, 512),
    ("keras", "bf16.keras", 4096, 16),
    ("keras", "seq-legacy.h5", 4096, 32),
    ("keras", "shard_00000.weights.h5", 4096, 16),
];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A directory with every prototype plugin as a native library.
fn plugin_dir() -> &'static PathBuf {
    static CELL: OnceLock<PathBuf> = OnceLock::new();
    CELL.get_or_init(|| {
        let packages: Vec<&str> = vec!["json", "mlnet", "catboost", "xgboost", "lightgbm", "imgdnn", "vnnmodel", "cambricon", "tensorrt", "om", "samsung_nnc", "qnn", "hef", "espdl", "kmodel", "rknn", "nd4j", "bigdl_weights", "nnb", "espresso", "tvm", "dot", "cuda_fatbin", "macho", "pe", "elf", "flexbuffers", "java", "ubjson", "bson", "nnef", "megengine", "cntk", "torch7", "barracuda", "darknet", "mxnet", "bytes", "dlc", "tengine", "tnn", "ncnn", "mil_blob", "nnr", "deepcabac", "safetensors", "deflate", "gzip", "tar", "flatbuffers", "zip", "pickle", "pytorch", "gguf", "numpy", "protobuf", "hdf5", "keras", "tf_table", "tfrecord", "litertlm", "paddle_lite", "paddle_params", "mlir", "ocdbt", "zarr", "zstd", "bzip2", "snappy", "latin1", "msgpack", "sevenzip", "lzma", "ppmd", "rar", "unrar", "xml"];
        let mut c = Command::new(env!("CARGO"));
        c.args(["build", "--offline"]).current_dir(root().join("rust"));
        for p in &packages {
            c.args(["-p", &format!("pparse-plugin-{p}")]);
        }
        assert!(c.status().unwrap().success());
        // A directory of its own: another run may have the libraries in another one loaded.
        let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        for e in std::fs::read_dir(&tmp).into_iter().flatten().flatten() {
            let old = || Some(e.metadata().ok()?.modified().ok()?.elapsed().ok()?.as_secs() > 24 * 3600);
            if e.file_name().to_string_lossy().starts_with("trunc-plugins") && old() == Some(true) {
                let _ = std::fs::remove_dir_all(e.path());
            }
        }
        let start = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        let d = tmp.join(format!("trunc-plugins-{}-{start}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for p in &packages {
            // A link takes no space, and keeps this build when cargo puts another one in its place.
            let (from, to) = (root().join(format!("rust/target/debug/libpparse_plugin_{p}.so")), d.join(format!("{p}.so")));
            std::fs::hard_link(&from, &to).or_else(|_| std::fs::copy(&from, &to).map(drop)).unwrap();
        }
        // The schema bundles (the flatbuffers plugin's profiles).
        for e in std::fs::read_dir(root().join("bundles")).unwrap() {
            let e = e.unwrap();
            std::fs::copy(e.path(), d.join(e.file_name())).unwrap();
        }
        d
    })
}

/// One node of a tree, flattened for comparison.
#[derive(Debug, Clone)]
struct N {
    kind: String,
    span: Option<Extent>,
    value: Vec<u8>,
    /// The items of a `vector`, each encoded: the numbers of a repeated field.
    items: Option<Vec<Vec<u8>>>,
    /// Failed, truncated or with an error: the node was cut.
    cut: bool,
    loaded: bool,
    children: Vec<N>,
}

fn tree(store: &Store, n: NodeRef) -> N {
    let v = store.node(n).unwrap();
    let mut value = Vec::new();
    pparse_cbor::encode_value(&mut value, &v.value);
    let errors = store.errors(n).map(|e| e.len()).unwrap_or(0);
    let items = match (&*v.kind, &v.value) {
        ("vector", pparse_cbor::Value::List(l)) => Some(
            l.iter()
                .map(|x| {
                    let mut b = Vec::new();
                    pparse_cbor::encode_value(&mut b, x);
                    b
                })
                .collect(),
        ),
        _ => None,
    };
    N {
        kind: v.kind.to_string(),
        span: v.span,
        value,
        items,
        cut: v.failed || v.truncated || errors > 0,
        loaded: v.loaded,
        children: store.children(n).unwrap().map(|c| tree(store, c)).collect(),
    }
}

struct Parsed {
    root: N,
    state: RunState,
    /// Length of the final end of each source.
    sources: Vec<(u64, u64)>,
}

/// The plugin directory is scanned once per test thread: a scan hashes and probes every plugin
/// (about 1.5 s), which is not work to repeat for every cut of every fixture.
fn registry() -> &'static pparse_platform::Registry {
    thread_local! {
        static REG: &'static pparse_platform::Registry = {
            let mut disc = Discovery::new();
            disc.add_directory(plugin_dir());
            Box::leak(Box::new(disc.scan()))
        };
    }
    REG.with(|r| *r)
}

fn parse(parser: &str, data: &[u8]) -> Parsed {
    let reg = registry();
    let scanner = reg.scanner();
    let chosen = scanner.match_for(parser).unwrap_or_else(|| panic!("no parser {parser}"));
    let (set, failed) = reg.plugin_set();
    assert!(failed.is_empty(), "{failed:?}");
    let mut store = Store::new();
    let mut sources = SourceSet::new();
    let src = sources.add_bytes(&mut store, "file:///truncation", data.to_vec()).unwrap();
    let mut driver = Driver::new(store, set, sources, ScanPolicy::default(), Config::default());
    let span = Extent { source: src, offset: 0, length: data.len() as u64 };
    let data = reg.profile(&chosen.name).and_then(|p| p.data());
    let mut bundle_file = |_: &str| data.clone();
    let (root, state) = scanner.open(&mut driver, &chosen, span, &mut bundle_file).expect("open");
    let state = if state == RunState::Idle { driver.load_all(root).expect("load") } else { state };
    let store = driver.store;
    let ends = store
        .sources()
        .map(|s| (s.id, match s.end {
            pparse_core::EndState::Final(n) | pparse_core::EndState::Pending(n) => n,
            pparse_core::EndState::Unknown => 0,
        }))
        .collect();
    Parsed { root: tree(&store, root), state, sources: ends }
}

/// Is `p` (a tree of a prefix) a prefix of `f` (the whole file's)? `Err` says where not.
/// A `vector` of `p` whose numbers are the first of those of the same vector in `f` is taken as that one.
fn fewer_numbers(p: &mut N, f: &N) {
    if let (Some(a), Some(b)) = (&p.items, &f.items) {
        if p.kind == f.kind && a.len() <= b.len() && b.starts_with(a) {
            p.value = f.value.clone();
            p.items = f.items.clone();
        }
    }
    for (a, b) in p.children.iter_mut().zip(&f.children) {
        fewer_numbers(a, b);
    }
}

/// `nested`: the root of a parse that was opened with no length but the rest of the file, under a node with no span.
fn is_prefix(p: &N, f: &N, path: &str, nested: bool) -> Result<(), String> {
    // What an HDF5 object is, is not known before its header is there.
    if p.loaded && f.loaded && p.kind != f.kind && !(p.cut && p.kind == "unread") {
        return Err(format!("{path}: kind {} vs {}", p.kind, f.kind));
    }
    if !p.loaded && f.loaded {
        // A thunk that has not loaded yet: only the span has to agree.
        if p.span != f.span && !p.cut {
            return Err(format!("{path}: unloaded node span {:?} vs {:?}", p.span, f.span));
        }
        return Ok(());
    }
    if !p.cut {
        // The root of a document owns the trailing whitespace after its value, which a prefix cut
        // before it cannot have seen: the span may only grow, at the same offset.
        let grows = (path == "root" || nested) && matches!((p.span, f.span), (Some(a), Some(b)) if a.offset == b.offset && a.length <= b.length);
        if p.span != f.span && !grows {
            return Err(format!("{path}: span {:?} vs {:?}", p.span, f.span));
        }
        // A root that ends cleanly between two children holds aggregates (a member count) that the
        // whole file has more of.
        let aggregate = path == "root" && p.children.len() < f.children.len();
        if p.value != f.value && !aggregate {
            return Err(format!("{path}: value differs"));
        }
    }
    if p.children.len() > f.children.len() {
        return Err(format!("{path}: {} children vs {}", p.children.len(), f.children.len()));
    }
    for (i, (a, b)) in p.children.iter().zip(&f.children).enumerate() {
        is_prefix(a, b, &format!("{path}/{i}"), p.span.is_none() && a.kind == "node")?;
    }
    Ok(())
}

fn max_end(n: &N, source: u64) -> u64 {
    let own = n.span.filter(|s| s.source == source).map(|s| s.offset + s.length).unwrap_or(0);
    n.children.iter().map(|c| max_end(c, source)).fold(own, u64::max)
}

fn nodes(n: &N) -> usize {
    1 + n.children.iter().map(nodes).sum::<usize>()
}

/// A random access format cannot know it is whole from its root: it is whole when no node is cut.
fn any_cut(n: &N) -> bool {
    n.cut || n.children.iter().any(any_cut)
}

fn spans_inside(n: &N, source: u64, limit: u64, path: &str) -> Result<(), String> {
    // A tensor's span is its declared extent in the data region, which a cut file may not hold yet
    // (the root carries the truncation error); the parse never reads it.
    if let Some(s) = n.span.filter(|_| n.kind != "tensor" && n.kind != "chunk") {
        if s.source == source && s.offset + s.length > limit {
            return Err(format!("{path}: span {}+{} reaches past {limit}", s.offset, s.length));
        }
    }
    for (i, c) in n.children.iter().enumerate() {
        spans_inside(c, source, limit, &format!("{path}/{i}"))?;
    }
    Ok(())
}

const PAGE: usize = 4096;

/// The prefixes a case runs (the same in test_truncation.py): every one up to `every` bytes. Beyond that about 400
/// spread over the file, each page boundary (4096 bytes, where hosts read in blocks) and a byte either side of it, and
/// the boundaries of the case's own structures (multiples of `step`) with a byte either side.
fn cuts(len: usize, every: usize, step: usize) -> Vec<usize> {
    let mut v: Vec<usize> = if len <= every { (0..=len).collect() } else { (0..=len).step_by((len / 400).max(1)).collect() };
    if len > every {
        let mut k = PAGE;
        while k <= len {
            v.extend([k - 1, k, (k + 1).min(len)]);
            k += PAGE;
        }
    }
    if step > 0 {
        let mut k = 0;
        while k <= len {
            v.extend([k.saturating_sub(1), k, (k + 1).min(len)]);
            k += step;
        }
    }
    v.push(len);
    v.sort();
    v.dedup();
    v
}

/// Some of the prefixes of one fixture, in order.
fn check(parser: &str, fixture: &str, data: &[u8], whole: &Parsed, cuts: &[usize]) {
    let mut used = whole.root.span.map(|s| s.length as usize).unwrap_or(data.len());
    if parser == "tar" {
        // The end-of-archive blocks are optional: the archive is whole after its last entry's padding.
        used = whole.root.children.last().and_then(|c| c.span).map(|s| (s.offset + s.length).div_ceil(512) as usize * 512).unwrap_or(used);
    }
    // Profiles of the flatbuffers plugin.
    let tables = ["ennc", "mslite-1", "mslite", "executorch", "flat-tensor", "tflite", "circle", "armnn", "kann", "mnn", "tosa", "tosa-v0", "jax-export"].contains(&parser);
    if tables {
        // Alignment padding may follow the last thing the tree names.
        used = whole.root.children.iter().map(|c| max_end(c, 1)).max().unwrap_or(0) as usize;
    }
    // An IMGDNN file can be a header and JSON.
    if parser == "json" || parser == "imgdnn" && data.get(13) == Some(&b'{') {
        // Trailing whitespace belongs to the root's span but is not part of the value.
        while used > 0 && data[used - 1].is_ascii_whitespace() {
            used -= 1;
        }
    }
    // Profiles of the protobuf plugin.
    let messages = matches!(parser, "snapml" | "xmodel" | "bigdl" | "nnabla" | "cntk-v2" | "uff" | "mediapipe-graph" | "mindir" | "coreml" | "protobuf" | "onnx" | "paddle" | "caffe" | "caffe2") || parser.starts_with("tf-");
    let mut last: Option<(usize, N)> = None;
    for &cut in cuts {
        let mut p = parse(parser, &data[..cut]);
        let ctx = format!("{parser} {fixture} prefix {cut}/{}", data.len());
        spans_inside(&p.root, 1, cut as u64, "root").unwrap_or_else(|e| panic!("{ctx}: {e}"));
        if messages {
            // A message may end after any of its fields: its span is what there is.
            for (a, b) in p.root.children.iter_mut().zip(&whole.root.children) {
                if a.span.is_some_and(|s| s.offset == 0 && s.length == cut as u64) {
                    a.span = b.span;
                }
            }
            // And after any of the numbers of a repeated field that are stored one by one: their vector may have
            // fewer of them (yannt-zhem).
            fewer_numbers(&mut p.root, &whole.root);
        }
        is_prefix(&p.root, &whole.root, "root", false).unwrap_or_else(|e| panic!("{ctx}: not a prefix of the whole tree: {e}"));
        // A source of the chain is never longer than the whole file's version of it.
        for (id, len) in &p.sources {
            if let Some((_, whole_len)) = whole.sources.iter().find(|(i, _)| i == id) {
                assert!(len <= whole_len, "{ctx}: source {id} is longer than in the whole parse");
            }
        }
        if cut < used {
            let cut_root = p.root.cut || p.state != RunState::Done || ((tables || matches!(parser, "litertlm" | "paddle_lite" | "imgdnn") || messages) && any_cut(&p.root));
            // A message can end after any of its fields.
            let between = messages && nodes(&p.root) < nodes(&whole.root);
            let clean_boundary = !p.root.cut && p.root.span.is_some_and(|s| s.length as usize <= cut) && p.root.children.len() < whole.root.children.len();
            assert!(cut_root || clean_boundary || between, "{ctx}: the root looks complete: state {:?}", p.state);
        } else {
            assert_eq!(p.root.value, whole.root.value, "{ctx}: from {used} bytes on the tree is the whole file's");
            assert_eq!(p.root.children.len(), whole.root.children.len(), "{ctx}");
        }
        if let Some((c0, prev)) = &last {
            is_prefix(prev, &p.root, "root", false).unwrap_or_else(|e| panic!("{ctx}: the tree of prefix {c0} is not a prefix of this one: {e}"));
        }
        last = Some((cut, p.root));
    }
}

/// On all cores: each takes the next part of a fixture. Two parts share a prefix, so that each prefix is compared with the one before it.
#[test]
fn every_prefix_of_every_fixture() {
    let only = std::env::var("PPARSE_TRUNC_ONLY").ok();
    let cases: Vec<_> = CASES
        .iter()
        .filter(|(p, f, ..)| only.as_ref().is_none_or(|o| p.contains(o.as_str()) || f.contains(o.as_str())))
        .map(|(parser, fixture, every, step)| {
            let data = std::fs::read(root().join("fixtures").join(fixture)).unwrap();
            let (whole, cuts) = (parse(parser, &data), cuts(data.len(), *every, *step));
            (*parser, *fixture, data, whole, cuts)
        })
        .collect();
    const PART: usize = 24;
    let parts: Vec<_> = cases.iter().flat_map(|c| (0..c.4.len()).step_by(PART).map(move |i| (c, &c.4[i.saturating_sub(1)..(i + PART).min(c.4.len())]))).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let threads = std::env::var("PPARSE_TRUNC_THREADS").ok().and_then(|n| n.parse().ok()).unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get().div_ceil(2)));
    std::thread::scope(|s| {
        for _ in 0..threads {
            let run = || {
                while let Some(((parser, fixture, data, whole, _), cuts)) = parts.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                    check(parser, fixture, data, whole, cuts);
                }
            };
            std::thread::Builder::new().stack_size(64 << 20).spawn_scoped(s, run).unwrap();
        }
    });
}

#[test]
fn a_value_type_check() {
    // The harness' own sanity: the empty prefix parses to something, never a panic.
    let _ = Value::Null;
    for (parser, fixture, _, _) in CASES {
        if *parser == "tfrecord" {
            continue; // which can have no records
        }
        let data = std::fs::read(root().join("fixtures").join(fixture)).unwrap();
        let p = parse(parser, &data[..0]);
        assert!(p.root.cut || p.state != RunState::Done, "{parser}: an empty file cannot be a complete {fixture}");
    }
}
