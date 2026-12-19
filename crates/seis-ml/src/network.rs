//! The network: a trait for anything that maps normalised windows to class
//! probabilities, and its implementation on tract (pure Rust, CPU).
//!
//! A network takes float32 windows ``(batch, channels, samples)`` and
//! returns ``(batch, classes, samples)``. The annotate pipeline calls
//! [`Network::run`] with one window at a time from rayon's threads when
//! [`Network::parallel`] is true (tract: each window single-threaded, so the
//! result does not depend on the number of threads), or with batches of
//! [`Network::batch_size`] windows from one thread otherwise (an engine that
//! parallelises itself, such as a GPU).

use std::sync::Arc;

use ndarray::{Array3, ArrayView3};
use prost::Message;
use tract_onnx::pb;
use tract_onnx::prelude::*;

use crate::error::{MlError, Result};

/// A network: windows in, class probabilities out.
pub trait Network: Sync {
    /// Input components.
    fn channels(&self) -> usize;
    /// Samples per window (in and out).
    fn samples(&self) -> usize;
    /// Output classes.
    fn classes(&self) -> usize;
    /// Runs a batch ``(b, channels, samples)``, returning ``(b, classes,
    /// samples)``.
    fn run(&self, x: ArrayView3<'_, f32>) -> Result<Array3<f32>>;
    /// Whether windows may be run one at a time from several threads.
    fn parallel(&self) -> bool {
        true
    }
    /// Windows per call when not [`Network::parallel`].
    fn batch_size(&self) -> usize {
        1
    }
}

/// An ONNX network run by tract.
pub struct TractNetwork {
    plan: Arc<TypedRunnableModel>,
    channels: usize,
    samples: usize,
    classes: usize,
}

impl std::fmt::Debug for TractNetwork {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TractNetwork")
            .field("channels", &self.channels)
            .field("samples", &self.samples)
            .field("classes", &self.classes)
            .finish_non_exhaustive()
    }
}

/// The fixed size of dimension `axis` of a value's declared shape.
fn dim(info: &pb::ValueInfoProto, axis: usize) -> Option<usize> {
    let tp = info.r#type.as_ref()?.value.as_ref()?;
    let pb::type_proto::Value::TensorType(t) = tp;
    let d = t.shape.as_ref()?.dim.get(axis)?;
    match d.value.as_ref()? {
        pb::tensor_shape_proto::dimension::Value::DimValue(v) => usize::try_from(*v).ok(),
        pb::tensor_shape_proto::dimension::Value::DimParam(_) => None,
    }
}

impl TractNetwork {
    /// Loads an ONNX network with one float32 input ``(batch, channels,
    /// samples)`` (fixed channels and samples) and one output ``(batch,
    /// classes, samples)``; optimised for one window per run.
    pub fn from_onnx(bytes: &[u8]) -> Result<Self> {
        let proto = pb::ModelProto::decode(bytes)
            .map_err(|e| MlError::graph(format!("not an ONNX model: {e}")))?;
        Self::from_proto(&proto)
    }

    /// [`TractNetwork::from_onnx`] of a decoded model. A graph tract would
    /// run differently from the original is refused
    /// ([`crate::template::check_supported`]).
    pub fn from_proto(proto: &pb::ModelProto) -> Result<Self> {
        let graph = proto
            .graph
            .as_ref()
            .ok_or_else(|| MlError::graph("the model has no graph"))?;
        crate::template::check_supported_proto(proto)?;
        let weights: std::collections::HashSet<&str> =
            graph.initializer.iter().map(|i| i.name.as_str()).collect();
        let inputs: Vec<&pb::ValueInfoProto> = graph
            .input
            .iter()
            .filter(|i| !weights.contains(i.name.as_str()))
            .collect();
        if inputs.len() != 1 || graph.output.len() != 1 {
            return Err(MlError::graph(format!(
                "needs one input and one output, has {} and {}",
                inputs.len(),
                graph.output.len()
            )));
        }
        if let Some(empty) = graph
            .initializer
            .iter()
            .find(|i| crate::template::is_empty(i))
        {
            return Err(MlError::graph(format!(
                "weight {:?} has no values: fill the template first",
                empty.name
            )));
        }
        let (Some(channels), Some(samples)) = (dim(inputs[0], 1), dim(inputs[0], 2)) else {
            return Err(MlError::graph(
                "the input must be (batch, channels, samples) with fixed channels and samples",
            ));
        };
        let model = tract_onnx::onnx()
            .model_for_proto_model(proto)
            .map_err(MlError::network)?
            .with_input_fact(0, f32::fact([1, channels, samples]).into())
            .map_err(MlError::network)?
            .into_optimized()
            .map_err(MlError::network)?;
        let out = model.output_fact(0).map_err(MlError::network)?;
        let shape: Option<Vec<usize>> = out.shape.as_concrete().map(<[usize]>::to_vec);
        let classes = match shape.as_deref() {
            Some([1, k, n]) if *n == samples && *k > 0 => *k,
            _ => {
                return Err(MlError::graph(format!(
                    "the output must be (batch, classes, {samples}), not {:?}",
                    out.shape
                )));
            }
        };
        if out.datum_type != f32::datum_type() {
            return Err(MlError::graph(format!(
                "the output must be float32, not {:?}",
                out.datum_type
            )));
        }
        let plan = model.into_runnable().map_err(MlError::network)?;
        Ok(Self {
            plan,
            channels,
            samples,
            classes,
        })
    }
}

impl Network for TractNetwork {
    fn channels(&self) -> usize {
        self.channels
    }

    fn samples(&self) -> usize {
        self.samples
    }

    fn classes(&self) -> usize {
        self.classes
    }

    fn run(&self, x: ArrayView3<'_, f32>) -> Result<Array3<f32>> {
        let (b, c, n) = x.dim();
        if c != self.channels || n != self.samples {
            return Err(MlError::input(format!(
                "windows must be (batch, {}, {}), not ({b}, {c}, {n})",
                self.channels, self.samples
            )));
        }
        let mut out = Array3::<f32>::zeros((b, self.classes, n));
        for (i, mut o) in out.outer_iter_mut().enumerate() {
            let window = x.slice(ndarray::s![i..i + 1, .., ..]);
            // PyTorch carries a NaN through every layer of these networks;
            // tract's ReLU and max-pooling drop it. Normalisation spreads a
            // NaN over its component, which every first-layer filter reads,
            // so PyTorch predicts NaN everywhere in such a window.
            if window.iter().any(|v| v.is_nan()) {
                o.fill(f32::NAN);
                continue;
            }
            let window = window.to_owned();
            let input: Tensor = window.into_dyn().into();
            let y = self
                .plan
                .run(tvec!(input.into()))
                .map_err(MlError::network)?;
            let view = y[0]
                .to_plain_array_view::<f32>()
                .map_err(MlError::network)?;
            let view = view
                .into_dimensionality::<ndarray::Ix3>()
                .map_err(MlError::network)?;
            o.assign(&view.index_axis(ndarray::Axis(0), 0));
        }
        Ok(out)
    }
}

/// Runs `net` on every window of `x` (``(windows, channels, samples)``):
/// in parallel one window at a time, or in sequential batches (see
/// [`Network::parallel`]).
pub fn run_windows(net: &dyn Network, x: ArrayView3<'_, f32>) -> Result<Array3<f32>> {
    use rayon::prelude::*;
    let (b, c, n) = x.dim();
    if c != net.channels() || n != net.samples() {
        return Err(MlError::input(format!(
            "windows must be (windows, {}, {}), not ({b}, {c}, {n})",
            net.channels(),
            net.samples()
        )));
    }
    let k = net.classes();
    let check = |y: &Array3<f32>, rows: usize| -> Result<()> {
        if y.dim() == (rows, k, n) {
            Ok(())
        } else {
            Err(MlError::network(format!(
                "the network returned {:?} for {rows} windows, not ({rows}, {k}, {n})",
                y.dim()
            )))
        }
    };
    let mut out = Array3::<f32>::zeros((b, k, n));
    if net.parallel() {
        let results: Vec<Result<Array3<f32>>> = (0..b)
            .into_par_iter()
            .map(|i| {
                let y = net.run(x.slice(ndarray::s![i..i + 1, .., ..]))?;
                check(&y, 1)?;
                Ok(y)
            })
            .collect();
        for (i, y) in results.into_iter().enumerate() {
            out.index_axis_mut(ndarray::Axis(0), i)
                .assign(&y?.index_axis(ndarray::Axis(0), 0));
        }
    } else {
        let step = net.batch_size().max(1);
        for lo in (0..b).step_by(step) {
            let hi = (lo + step).min(b);
            let y = net.run(x.slice(ndarray::s![lo..hi, .., ..]))?;
            check(&y, hi - lo)?;
            out.slice_mut(ndarray::s![lo..hi, .., ..]).assign(&y);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::template::tests::{filled, lcg};
    use ndarray::{Axis, s};

    /// Each template filled with synthetic weights runs in tract as the
    /// SeisBench network runs in PyTorch (`tests/data/network_cases.txt`).
    /// Tolerance 5e-5 (probabilities): float32 sums in another order
    /// (convolutions, attention, LSTM gates), as between onnxruntime and
    /// PyTorch.
    #[test]
    fn templates_run_as_in_pytorch() {
        let text = include_str!("../tests/data/network_cases.txt");
        let mut seen = 0;
        for line in text.lines().filter(|l| l.starts_with("network ")) {
            let f: Vec<&str> = line.split(' ').collect();
            let (name, classes, stride) = (
                f[1],
                f[2].parse::<usize>().unwrap(),
                f[3].parse::<usize>().unwrap(),
            );
            let want: Vec<f32> = f[4..].iter().map(|v| v.parse().unwrap()).collect();
            let net = TractNetwork::from_onnx(&filled(name)).unwrap();
            assert_eq!(net.classes(), classes, "{name}");
            let (c, n) = (net.channels(), net.samples());
            let x: Vec<f32> = lcg(0x9e37_79b9_7f4a_7c15, 2 * c * n)
                .into_iter()
                .map(|u| 4.0 * u - 2.0)
                .collect();
            let mut x = Array3::from_shape_vec((2, c, n), x).unwrap();
            // A third window: the second with its first component NaN, as
            // normalisation leaves a component with a NaN.
            let mut nan = x.index_axis(Axis(0), 1).to_owned();
            nan.row_mut(0).fill(f32::NAN);
            x.push(Axis(0), nan.view()).unwrap();
            let y = run_windows(&net, x.view()).unwrap();
            assert!(
                y.slice(s![..2, .., ..]).iter().all(|v| v.is_finite()),
                "{name}"
            );
            assert!(
                y.index_axis(Axis(0), 2).iter().all(|v| v.is_nan()),
                "{name}"
            );
            let got: Vec<f32> = y
                .outer_iter()
                .flat_map(|w| {
                    w.outer_iter()
                        .flat_map(|k| k.iter().step_by(stride).copied().collect::<Vec<_>>())
                        .collect::<Vec<_>>()
                })
                .collect();
            assert_eq!(got.len(), want.len(), "{name}");
            for (a, b) in got.iter().zip(&want) {
                assert_eq!(a.is_nan(), b.is_nan(), "{name}: NaN where PyTorch has {b}");
            }
            let err = got
                .iter()
                .zip(&want)
                .filter(|(a, _)| !a.is_nan())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(err <= 5e-5, "{name}: tract differs from PyTorch by {err}");
            seen += 1;
        }
        assert_eq!(seen, crate::template::TEMPLATES.len());
    }

    #[test]
    fn refuses_unfit_graphs() {
        let e = TractNetwork::from_onnx(b"not onnx").unwrap_err();
        assert!(e.to_string().contains("not an ONNX model"), "{e}");
        let t = crate::template::template("phasenet").unwrap();
        let e = TractNetwork::from_onnx(t).unwrap_err();
        assert!(e.to_string().contains("fill the template first"), "{e}");
        let e = TractNetwork::from_proto(&pb::ModelProto::default()).unwrap_err();
        assert!(e.to_string().contains("no graph"), "{e}");
        // A second output.
        let mut m = pb::ModelProto::decode(filled("phasenet").as_slice()).unwrap();
        let g = m.graph.as_mut().unwrap();
        let out = g.output[0].clone();
        g.output.push(out);
        let e = TractNetwork::from_proto(&m).unwrap_err();
        assert!(e.to_string().contains("one input and one output"), "{e}");
        // A free number of samples.
        let mut m = pb::ModelProto::decode(filled("phasenet").as_slice()).unwrap();
        let g = m.graph.as_mut().unwrap();
        let Some(pb::type_proto::Value::TensorType(t)) =
            g.input[0].r#type.as_mut().unwrap().value.as_mut()
        else {
            unreachable!()
        };
        t.shape.as_mut().unwrap().dim[2].value = Some(
            pb::tensor_shape_proto::dimension::Value::DimParam("n".into()),
        );
        let e = TractNetwork::from_proto(&m).unwrap_err();
        assert!(e.to_string().contains("fixed channels and samples"), "{e}");
    }

    /// `y = x + k` for class `k`; counts its calls.
    struct Shift {
        parallel: bool,
        calls: std::sync::atomic::AtomicUsize,
        bad: bool,
    }

    impl Network for Shift {
        fn channels(&self) -> usize {
            1
        }
        fn samples(&self) -> usize {
            4
        }
        fn classes(&self) -> usize {
            2
        }
        fn run(&self, x: ArrayView3<'_, f32>) -> Result<Array3<f32>> {
            self.calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let (b, _, n) = x.dim();
            let k = if self.bad { 3 } else { 2 };
            Ok(Array3::from_shape_fn((b, k, n), |(i, k, j)| {
                x[[i, 0, j]] + k as f32
            }))
        }
        fn parallel(&self) -> bool {
            self.parallel
        }
        fn batch_size(&self) -> usize {
            2
        }
    }

    #[test]
    fn runs_windows_alike_in_parallel_and_in_batches() {
        let mut x = Array3::from_shape_fn((5, 1, 4), |(i, _, j)| (i * 4 + j) as f32);
        x[[2, 0, 1]] = f32::NAN;
        let mut out = Vec::new();
        for parallel in [true, false] {
            let net = Shift {
                parallel,
                calls: 0.into(),
                bad: false,
            };
            let y = run_windows(&net, x.view()).unwrap();
            assert_eq!(y[[3, 1, 2]], 15.0);
            assert!(y[[2, 0, 1]].is_nan() && y[[2, 0, 2]] == 10.0);
            let calls = net.calls.into_inner();
            assert_eq!(calls, if parallel { 5 } else { 3 });
            out.push(y);
        }
        assert_eq!(
            format!("{:?}", out[0]),
            format!("{:?}", out[1]),
            "the two ways differ"
        );
        for parallel in [true, false] {
            let net = Shift {
                parallel,
                calls: 0.into(),
                bad: true,
            };
            let e = run_windows(&net, x.view()).unwrap_err();
            assert!(e.to_string().contains("the network returned"), "{e}");
        }
        let net = Shift {
            parallel: true,
            calls: 0.into(),
            bad: false,
        };
        let e = run_windows(&net, Array3::zeros((1, 2, 4)).view()).unwrap_err();
        assert!(e.to_string().contains("windows must be"), "{e}");
    }

    #[test]
    fn tract_checks_window_shapes() {
        let net = TractNetwork::from_onnx(&filled("phasenet")).unwrap();
        assert_eq!((net.channels(), net.samples(), net.classes()), (3, 3001, 3));
        assert!(format!("{net:?}").contains("samples: 3001"));
        let e = net.run(Array3::zeros((1, 3, 10)).view()).unwrap_err();
        assert!(e.to_string().contains("windows must be"), "{e}");
        let y = net.run(Array3::zeros((2, 3, 3001)).view()).unwrap();
        assert_eq!(y.dim(), (2, 3, 3001));
        assert_eq!(
            y.index_axis(ndarray::Axis(0), 0),
            y.index_axis(ndarray::Axis(0), 1)
        );
    }
}
