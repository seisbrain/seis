//! The weightless ONNX graph templates shipped with seis, and filling them
//! with weights.
//!
//! A template is an ONNX model whose weights are initializers with a name,
//! type and shape but no values (``templates/make_templates.py`` writes
//! them from SeisBench's classes). [`fill`] gives each such initializer the
//! values of the weight of the same name, from a PyTorch state dict read
//! without PyTorch, and returns an ordinary ONNX model.

use std::collections::HashMap;

use prost::Message;
use tract_onnx::pb;

use crate::error::{MlError, Result};

/// The templates by name: PhaseNet; EQTransformer with PyTorch LSTMs (the
/// SeisBench-trained weights); and EQTransformer with SeisBench's
/// ``CustomLSTM`` as ``Scan`` graphs, hard-sigmoid (``original``) and
/// sigmoid (``original_nonconservative``) gates.
pub const TEMPLATES: &[(&str, &[u8])] = &[
    ("phasenet", include_bytes!("../templates/phasenet.onnx")),
    (
        "eqtransformer",
        include_bytes!("../templates/eqtransformer.onnx"),
    ),
    (
        "eqtransformer_conservative",
        include_bytes!("../templates/eqtransformer_conservative.onnx"),
    ),
    (
        "eqtransformer_nonconservative",
        include_bytes!("../templates/eqtransformer_nonconservative.onnx"),
    ),
];

/// The template `name`.
pub fn template(name: &str) -> Result<&'static [u8]> {
    TEMPLATES
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, b)| *b)
        .ok_or_else(|| {
            let names: Vec<&str> = TEMPLATES.iter().map(|(n, _)| *n).collect();
            MlError::param(
                "template",
                format!("unknown template {name:?}; use one of {names:?}"),
            )
        })
}

/// Whether an initializer has no values (a weight slot of a template).
pub(crate) fn is_empty(t: &pb::TensorProto) -> bool {
    t.raw_data.is_empty()
        && t.float_data.is_empty()
        && t.int32_data.is_empty()
        && t.int64_data.is_empty()
        && t.double_data.is_empty()
        && t.uint64_data.is_empty()
        && t.string_data.is_empty()
        && t.external_data.is_empty()
        && t.dims.iter().product::<i64>() != 0
}

fn decode(bytes: &[u8]) -> Result<pb::ModelProto> {
    pb::ModelProto::decode(bytes).map_err(|e| MlError::graph(format!("not an ONNX model: {e}")))
}

fn graph(m: &pb::ModelProto) -> Result<&pb::GraphProto> {
    m.graph
        .as_ref()
        .ok_or_else(|| MlError::graph("the model has no graph"))
}

/// The weight slots of a template: name and shape of each initializer
/// without values, in the template's order.
pub fn slots(template: &[u8]) -> Result<Vec<(String, Vec<usize>)>> {
    let m = decode(template)?;
    Ok(graph(&m)?
        .initializer
        .iter()
        .filter(|t| is_empty(t))
        .map(|t| {
            (
                t.name.clone(),
                t.dims.iter().map(|&d| d.max(0) as usize).collect(),
            )
        })
        .collect())
}

/// One weight: its state-dict name, shape and values (row-major).
#[derive(Debug, Clone, Copy)]
pub struct Weight<'a> {
    pub name: &'a str,
    pub shape: &'a [usize],
    pub values: &'a [f32],
}

/// The template with every slot filled from `weights` (matched by name),
/// as ONNX bytes. Every slot needs a weight of its shape and every weight a
/// slot.
pub fn fill(template: &[u8], weights: &[Weight<'_>]) -> Result<Vec<u8>> {
    let mut m = decode(template)?;
    let mut by_name: HashMap<&str, &Weight<'_>> = HashMap::with_capacity(weights.len());
    for w in weights {
        if w.shape.iter().product::<usize>() != w.values.len() {
            return Err(MlError::input(format!(
                "weight {:?}: shape {:?} does not hold {} values",
                w.name,
                w.shape,
                w.values.len()
            )));
        }
        if by_name.insert(w.name, w).is_some() {
            return Err(MlError::input(format!(
                "weight {:?} is given twice",
                w.name
            )));
        }
    }
    let g = m
        .graph
        .as_mut()
        .ok_or_else(|| MlError::graph("the model has no graph"))?;
    let mut used = 0;
    for t in g.initializer.iter_mut().filter(|t| is_empty(t)) {
        let w = by_name.get(t.name.as_str()).ok_or_else(|| {
            MlError::input(format!(
                "the weights have no {:?}, which the template needs",
                t.name
            ))
        })?;
        let dims: Vec<i64> = w.shape.iter().map(|&d| d as i64).collect();
        if dims != t.dims {
            return Err(MlError::input(format!(
                "weight {:?} has shape {:?}; the template needs {:?}",
                t.name, w.shape, t.dims
            )));
        }
        if t.data_type != pb::tensor_proto::DataType::Float as i32 {
            return Err(MlError::graph(format!("slot {:?} is not float32", t.name)));
        }
        t.raw_data = w.values.iter().flat_map(|v| v.to_le_bytes()).collect();
        used += 1;
    }
    if used != by_name.len() {
        let slots: std::collections::HashSet<&str> =
            g.initializer.iter().map(|t| t.name.as_str()).collect();
        let mut extra: Vec<&str> = by_name
            .keys()
            .copied()
            .filter(|n| !slots.contains(n))
            .collect();
        extra.sort_unstable();
        return Err(MlError::input(format!(
            "the template has no slot for the weights {extra:?}: a different architecture?"
        )));
    }
    Ok(m.encode_to_vec())
}

/// The operators of a graph and of every subgraph in it (``Scan`` bodies),
/// with the attribute names of each node.
fn nodes(g: &pb::GraphProto, out: &mut Vec<(String, Vec<String>)>) {
    for n in &g.node {
        out.push((
            n.op_type.clone(),
            n.attribute.iter().map(|a| a.name.clone()).collect(),
        ));
        for a in &n.attribute {
            if let Some(sub) = a.g.as_ref() {
                nodes(sub, out);
            }
            for sub in &a.graphs {
                nodes(sub, out);
            }
        }
    }
}

/// The operator types of a model, its subgraphs included, each once.
pub fn operators(model: &[u8]) -> Result<Vec<String>> {
    let m = decode(model)?;
    let mut all = Vec::new();
    nodes(graph(&m)?, &mut all);
    let mut ops: Vec<String> = all.into_iter().map(|(op, _)| op).collect();
    ops.sort();
    ops.dedup();
    Ok(ops)
}

/// Refuses a graph that tract would run differently from the original: an
/// ONNX ``LSTM`` with an ``activations`` attribute, which tract ignores
/// (it always applies sigmoid and tanh). Gates other than those must be
/// written out, as the ``Scan`` templates do.
pub fn check_supported(model: &[u8]) -> Result<()> {
    check_supported_proto(&decode(model)?)
}

/// [`check_supported`] of a decoded model.
pub(crate) fn check_supported_proto(m: &pb::ModelProto) -> Result<()> {
    let mut all = Vec::new();
    nodes(graph(m)?, &mut all);
    if all
        .iter()
        .any(|(op, attrs)| op == "LSTM" && attrs.iter().any(|a| a == "activations"))
    {
        return Err(MlError::graph(
            "an LSTM node sets its activations, which tract ignores; write the cell out as a Scan",
        ));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Deterministic weights for every slot of a template, from a linear
    /// congruential sequence of uniform values `u` in [0, 1): scales
    /// (variances, gains) `0.5 + u`, matrices and kernels uniform within
    /// `sqrt(6 / fan_in)` (He), everything else `0.2 (u - 0.5)`. All in
    /// float32, as `tests/data/make_fixtures.py` makes them.
    pub(crate) fn synthetic_weights(template: &[u8]) -> Vec<(String, Vec<usize>, Vec<f32>)> {
        let mut state: u64 = 0x2545_f491_4f6c_dd1d;
        slots(template)
            .unwrap()
            .into_iter()
            .map(|(name, shape)| {
                let n: usize = shape.iter().product();
                let suffix = name.rsplit('.').next().unwrap();
                let scale = suffix == "running_var"
                    || suffix == "gamma"
                    || (suffix == "weight" && shape.len() == 1);
                let matrix = shape.len() > 1
                    && ["weight", "weight_ih", "weight_hh", "Wx", "Wt", "Wa"].contains(&suffix);
                let fan_in: usize = shape.iter().skip(1).product();
                let bound = (6.0_f32 / fan_in as f32).sqrt();
                let values = (0..n)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1_442_695_040_888_963_407);
                        let u = (state >> 40) as f32 / (1u64 << 24) as f32;
                        if scale {
                            0.5 + u
                        } else if matrix {
                            (2.0 * u - 1.0) * bound
                        } else {
                            0.2 * (u - 0.5)
                        }
                    })
                    .collect();
                (name, shape, values)
            })
            .collect()
    }

    /// `n` values of the sequence of [`synthetic_weights`] from `state`:
    /// uniform float32 in [0, 1).
    pub(crate) fn lcg(mut state: u64, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 40) as f32 / (1u64 << 24) as f32
            })
            .collect()
    }

    pub(crate) fn filled(name: &str) -> Vec<u8> {
        let t = template(name).unwrap();
        let w = synthetic_weights(t);
        let weights: Vec<Weight<'_>> = w
            .iter()
            .map(|(n, s, v)| Weight {
                name: n,
                shape: s,
                values: v,
            })
            .collect();
        fill(t, &weights).unwrap()
    }

    #[test]
    fn templates_are_weightless_and_supported() {
        for (name, bytes) in TEMPLATES {
            let s = slots(bytes).unwrap();
            assert!(s.len() > 50, "{name}: {} slots", s.len());
            check_supported(bytes).unwrap();
            // Every float weight is a slot: the template carries no values.
            let m = decode(bytes).unwrap();
            for t in &m.graph.as_ref().unwrap().initializer {
                let big = t.dims.iter().product::<i64>() > 4;
                assert!(
                    !(big && !is_empty(t)),
                    "{name}: initializer {} carries values",
                    t.name
                );
            }
        }
        assert!(
            template("gpd")
                .unwrap_err()
                .to_string()
                .contains("phasenet")
        );
    }

    /// Risk 1 of the spike: the conservative EQTransformer must stay on the
    /// ``Scan`` graph with hard-sigmoid gates; an ``LSTM`` node would run
    /// with sigmoid gates in tract.
    #[test]
    fn conservative_eqtransformer_uses_scan_with_hard_sigmoid() {
        let ops = operators(template("eqtransformer_conservative").unwrap()).unwrap();
        assert!(ops.iter().any(|o| o == "Scan"));
        assert!(ops.iter().any(|o| o == "HardSigmoid"));
        assert!(!ops.iter().any(|o| o == "LSTM"));
        let ops = operators(template("eqtransformer_nonconservative").unwrap()).unwrap();
        assert!(ops.iter().any(|o| o == "Scan"));
        assert!(!ops.iter().any(|o| o == "HardSigmoid"));
        let ops = operators(template("eqtransformer").unwrap()).unwrap();
        assert!(!ops.iter().any(|o| o == "Scan"));
    }

    #[test]
    fn refuses_lstm_activations() {
        let mut m = decode(template("eqtransformer").unwrap()).unwrap();
        let g = m.graph.as_mut().unwrap();
        let lstm = g.node.iter_mut().find(|n| n.op_type == "LSTM").unwrap();
        lstm.attribute.push(pb::AttributeProto {
            name: "activations".into(),
            ..Default::default()
        });
        let e = check_supported(&m.encode_to_vec()).unwrap_err();
        assert!(e.to_string().contains("tract ignores"));
        // and so is the network loaded from it
        let e = crate::TractNetwork::from_proto(&m).unwrap_err();
        assert!(e.to_string().contains("tract ignores"), "{e}");
    }

    #[test]
    fn fill_checks_names_and_shapes() {
        let t = template("phasenet").unwrap();
        let w = synthetic_weights(t);
        let mk = |w: &[(String, Vec<usize>, Vec<f32>)]| -> Vec<(String, Vec<usize>, Vec<f32>)> {
            w.to_vec()
        };
        let as_weights = |w: &[(String, Vec<usize>, Vec<f32>)]| -> Vec<u8> {
            let ws: Vec<Weight<'_>> = w
                .iter()
                .map(|(n, s, v)| Weight {
                    name: n,
                    shape: s,
                    values: v,
                })
                .collect();
            match fill(t, &ws) {
                Ok(b) => b,
                Err(e) => e.to_string().into_bytes(),
            }
        };
        let ok = as_weights(&w);
        assert!(slots(&ok).unwrap().is_empty());
        let text = |b: Vec<u8>| String::from_utf8_lossy(&b).into_owned();
        let mut missing = mk(&w);
        missing.pop();
        assert!(text(as_weights(&missing)).contains("which the template needs"));
        let mut extra = mk(&w);
        extra.push(("bogus".into(), vec![1], vec![0.0]));
        assert!(text(as_weights(&extra)).contains("[\"bogus\"]"));
        let mut twice = mk(&w);
        twice.push(w[0].clone());
        assert!(text(as_weights(&twice)).contains("given twice"));
        let mut shape = mk(&w);
        let n: usize = shape[0].1.iter().product();
        shape[0].1 = vec![n];
        assert!(text(as_weights(&shape)).contains("the template needs"));
        let mut short = mk(&w);
        short[0].2.pop();
        assert!(text(as_weights(&short)).contains("does not hold"));
        assert!(fill(b"\x01\x02", &[]).is_err());
        assert!(slots(&pb::ModelProto::default().encode_to_vec()).is_err());
        assert!(operators(b"junk").is_err());
    }
}
