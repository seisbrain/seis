"""
Write the weightless ONNX graph templates of seis-ml (``*.onnx`` next to this
file) from SeisBench's model classes.

Each template is the network only: input ``x`` (batch, channels, samples),
float32 and already normalised; output ``y`` (batch, classes, samples), the
class probabilities in the model's label order (EQTransformer's tuple
``(detection, P, S)`` stacked on axis 1). It is exported from a model with
random weights (every parameter and buffer distinct, so that the exporter
merges none), with constant folding off, so that every weight stays an
initializer named by its key in the PyTorch state dict. The weights are then
removed: an initializer keeps its name, type and shape and loses its values.
`seis-ml` fills them from a SeisBench ``.pt`` file read without PyTorch.

EQTransformer's ``original`` weights use SeisBench's ``CustomLSTM`` with
hard-sigmoid gates (``original_compatible="conservative"``), and its
``original_nonconservative`` weights the same cell with sigmoid gates. The
exporter would unroll each of these LSTMs over its 47 or more steps (20,000
nodes); here each direction is one ONNX ``Scan`` whose body is the cell with
explicit ``HardSigmoid`` or ``Sigmoid`` gates, in the cell's own order of
operations. An ONNX ``LSTM`` node cannot be used for them: tract ignores its
``activations`` attribute and always applies sigmoid.

Run with SeisBench 0.13.0, PyTorch (CPU), onnx and onnxruntime installed:
``python -I make_templates.py``. The script checks each template against
PyTorch on random input with its random weights, then writes it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import seisbench
import seisbench.models as sbm
import seisbench.models.base as sbbase
import torch
from onnx import TensorProto, helper, numpy_helper

HERE = Path(__file__).resolve().parent
OPSET = 17
PREFIX = "model."

#: Template name: (SeisBench class, constructor arguments, LSTM gate of the
#: Scan rewrite or None).
TEMPLATES = {
    "phasenet": (sbm.PhaseNet, {"in_channels": 3, "classes": 3}, None),
    "eqtransformer": (sbm.EQTransformer, {"lstm_blocks": 3}, None),
    "eqtransformer_conservative": (
        sbm.EQTransformer,
        {"lstm_blocks": 3, "original_compatible": "conservative"},
        "HardSigmoid",
    ),
    "eqtransformer_nonconservative": (
        sbm.EQTransformer,
        {"lstm_blocks": 2, "original_compatible": "non-conservative"},
        "Sigmoid",
    ),
}


class Net(torch.nn.Module):
    """The network only, outputs stacked to (batch, classes, samples)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        y = self.model(x)
        return torch.stack(y, dim=1) if isinstance(y, tuple) else y


class CellDirection(torch.autograd.Function):
    """One direction of ``CustomLSTM``, exported as a placeholder node."""

    @staticmethod
    def forward(ctx, x, w_ih, w_hh, b_ih, b_hh, reverse: int, gate: str, shape):
        act = sbbase.hard_sigmoid if gate == "HardSigmoid" else torch.sigmoid
        h = torch.zeros(x.shape[1], w_hh.shape[1], dtype=x.dtype)
        c = torch.zeros_like(h)
        steps = range(x.shape[0] - 1, -1, -1) if reverse else range(x.shape[0])
        out = [None] * x.shape[0]
        for t in steps:
            gates = (
                torch.mm(x[t], w_ih.t()) + b_ih + torch.mm(h, w_hh.t()) + b_hh
            )
            i, f, g, o = gates.chunk(4, 1)
            i, f, o = act(i), act(f), act(o)
            c = f * c + i * torch.tanh(g)
            h = o * torch.tanh(c)
            out[t] = h
        return torch.stack(out)

    @staticmethod
    def symbolic(g, x, w_ih, w_hh, b_ih, b_hh, reverse, gate, shape):
        y = g.op(
            "seis::CellDirection", x, w_ih, w_hh, b_ih, b_hh,
            reverse_i=reverse, gate_s=gate,
        )
        # Static shapes keep the exporter from emitting If nodes later.
        y.setType(w_hh.type().with_sizes(list(shape)))
        return y


def patched_forward(gate: str):
    def forward(self, input, state=None):
        assert state is None
        shape = (int(input.shape[0]), None, int(self.cell_f.weight_hh.shape[1]))

        def run(cell, reverse):
            return CellDirection.apply(
                input, cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh,
                reverse, gate, shape,
            )

        out_f = run(self.cell_f, 0)
        if not self.bidirectional:
            return out_f, None
        return torch.cat([out_f, run(self.cell_b, 1)], dim=-1), None

    return forward


def distinct_weights(model: torch.nn.Module) -> None:
    """Give every float parameter and buffer random values, so that the
    exporter merges no two initializers (BatchNorm's zeros and ones would)."""
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for _, t in list(model.named_parameters()) + list(model.named_buffers()):
            if t.is_floating_point():
                t.copy_(0.2 * torch.randn(t.shape, generator=gen))
        for name, t in model.named_buffers():
            if name.endswith("running_var"):
                t.abs_().add_(0.5)


def cell_body(name: str, p: str, gate: str, hidden: int, n_in: int) -> onnx.GraphProto:
    """The Scan body (h, c, x_t) -> (h', c', h'): the cell of
    ``ActivationLSTMCell.forward``, in its order of operations, with the
    weights from the outer scope."""
    f32 = TensorProto.FLOAT
    act = {"alpha": 0.2, "beta": 0.5} if gate == "HardSigmoid" else {}
    nodes = [
        helper.make_node("MatMul", ["x_t", p + "_wt"], ["xw"]),
        helper.make_node("Add", ["xw", p + "_bih"], ["xwb"]),
        helper.make_node("MatMul", ["h", p + "_rt"], ["hr"]),
        helper.make_node("Add", ["xwb", "hr"], ["s"]),
        helper.make_node("Add", ["s", p + "_bhh"], ["gates"]),
        helper.make_node("Split", ["gates", p + "_split"], ["gi", "gf", "gg", "go"], axis=1),
        helper.make_node(gate, ["gi"], ["i"], **act),
        helper.make_node(gate, ["gf"], ["f"], **act),
        helper.make_node("Tanh", ["gg"], ["g"]),
        helper.make_node(gate, ["go"], ["o"], **act),
        helper.make_node("Mul", ["f", "c"], ["fc"]),
        helper.make_node("Mul", ["i", "g"], ["ig"]),
        helper.make_node("Add", ["fc", "ig"], ["c_out"]),
        helper.make_node("Tanh", ["c_out"], ["tc"]),
        helper.make_node("Mul", ["o", "tc"], ["h_out"]),
        helper.make_node("Identity", ["h_out"], ["y_t"]),
    ]
    return helper.make_graph(
        nodes,
        name,
        [
            helper.make_tensor_value_info("h", f32, [None, hidden]),
            helper.make_tensor_value_info("c", f32, [None, hidden]),
            helper.make_tensor_value_info("x_t", f32, [None, n_in]),
        ],
        [
            helper.make_tensor_value_info("h_out", f32, [None, hidden]),
            helper.make_tensor_value_info("c_out", f32, [None, hidden]),
            helper.make_tensor_value_info("y_t", f32, [None, hidden]),
        ],
    )


def scan_rewrite(m: onnx.ModelProto, gate: str) -> None:
    """Replace each placeholder cell direction by a ``Scan``."""
    inits = {i.name: i for i in m.graph.initializer}
    new_nodes = []
    extra = []
    for k, node in enumerate(m.graph.node):
        if node.op_type != "CellDirection":
            new_nodes.append(node)
            continue
        xin, w_ih, w_hh, b_ih, b_hh = node.input
        for name in (w_ih, w_hh, b_ih, b_hh):
            assert name in inits, f"{name} is not an initializer"
        reverse = next(a.i for a in node.attribute if a.name == "reverse")
        hidden, n_in = inits[w_hh].dims[1], inits[w_ih].dims[1]
        p = f"cell{k}"
        extra += [
            numpy_helper.from_array(np.array([hidden] * 4, dtype=np.int64), p + "_split"),
            numpy_helper.from_array(np.array([1], dtype=np.int64), p + "_i1"),
            numpy_helper.from_array(np.array([2], dtype=np.int64), p + "_i2"),
            numpy_helper.from_array(np.array([hidden], dtype=np.int64), p + "_h"),
        ]
        zero = helper.make_tensor("v", TensorProto.FLOAT, [1], [0.0])
        new_nodes += [
            helper.make_node("Transpose", [w_ih], [p + "_wt"], perm=[1, 0]),
            helper.make_node("Transpose", [w_hh], [p + "_rt"], perm=[1, 0]),
            helper.make_node("Identity", [b_ih], [p + "_bih"]),
            helper.make_node("Identity", [b_hh], [p + "_bhh"]),
            helper.make_node("Shape", [xin], [p + "_shape"]),
            helper.make_node("Slice", [p + "_shape", p + "_i1", p + "_i2"], [p + "_batch"]),
            helper.make_node("Concat", [p + "_batch", p + "_h"], [p + "_sshape"], axis=0),
            helper.make_node("ConstantOfShape", [p + "_sshape"], [p + "_h0"], value=zero),
            helper.make_node("ConstantOfShape", [p + "_sshape"], [p + "_c0"], value=zero),
            helper.make_node(
                "Scan",
                [p + "_h0", p + "_c0", xin],
                [p + "_hT", p + "_cT", node.output[0]],
                body=cell_body(p + "_body", p, gate, hidden, n_in),
                num_scan_inputs=1,
                scan_input_directions=[reverse],
                scan_output_directions=[reverse],
            ),
        ]
    del m.graph.node[:]
    m.graph.node.extend(new_nodes)
    m.graph.initializer.extend(extra)
    ops = [o for o in m.opset_import if o.domain != "seis"]
    del m.opset_import[:]
    m.opset_import.extend(ops)


def rename(m: onnx.ModelProto, old: str, new: str) -> None:
    for node in m.graph.node:
        node.input[:] = [new if i == old else i for i in node.input]


def run_ort(m: onnx.ModelProto, x: np.ndarray) -> np.ndarray:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(m.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    return sess.run(None, {"x": x})[0]


def make(name: str) -> dict:
    cls, args, gate = TEMPLATES[name]
    torch.manual_seed(0)
    model = cls(**args).eval()
    distinct_weights(model)
    state = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    net = Net(model).eval()
    x = torch.randn(2, model.in_channels, model.in_samples, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        ref = net(x).numpy()
    path = HERE / f"{name}.full.onnx"
    original = sbbase.CustomLSTM.forward
    if gate is not None:
        sbbase.CustomLSTM.forward = patched_forward(gate)
    try:
        with torch.no_grad():
            torch.onnx.export(
                net, (x[:1],), str(path), input_names=["x"], output_names=["y"],
                opset_version=OPSET, dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}},
                dynamo=False, do_constant_folding=False,
                custom_opsets={"seis": 1} if gate else None,
            )
    finally:
        sbbase.CustomLSTM.forward = original
    m = onnx.load(str(path))
    path.unlink()
    if gate is not None:
        scan_rewrite(m, gate)
    # Initializers named by their state-dict keys.
    weights = []
    for init in m.graph.initializer:
        key = init.name.removeprefix(PREFIX)
        if key in state:
            rename(m, init.name, key)
            for node in m.graph.node:
                for a in node.attribute:
                    if a.type == onnx.AttributeProto.GRAPH:
                        rename_graph(a.g, init.name, key)
            init.name = key
            weights.append(key)
    assert not any(n.op_type == "LSTM" and any(a.name == "activations" for a in n.attribute)
                   for n in m.graph.node), "an LSTM with explicit activations"
    onnx.checker.check_model(m, full_check=True)
    got = run_ort(m, x.numpy())
    err = float(np.abs(got - ref).max())
    assert err < 2e-5, f"{name}: onnxruntime differs from PyTorch by {err}"
    # Remove the weights.
    for init in m.graph.initializer:
        if init.name in weights:
            assert init.data_type == TensorProto.FLOAT, init.name
            init.ClearField("raw_data")
            init.ClearField("float_data")
    m.doc_string = (
        f"seis-ml weightless template {name!r}: SeisBench {seisbench.__version__} "
        f"{cls.__name__}({', '.join(f'{k}={v!r}' for k, v in args.items())}); "
        "initializers without values are filled from a state dict by name"
    )
    del m.metadata_props[:]
    m.producer_name = "seis-ml make_templates.py"
    m.producer_version = ""
    # Filling the template again from the state dict gives the full model.
    filled = onnx.ModelProto()
    filled.CopyFrom(m)
    for init in filled.graph.initializer:
        if init.name in weights:
            init.CopyFrom(numpy_helper.from_array(state[init.name].astype(np.float32), init.name))
    again = float(np.abs(run_ort(filled, x.numpy()) - got).max())
    assert again == 0.0, f"{name}: the filled template differs by {again}"
    out = HERE / f"{name}.onnx"
    onnx.save(m, str(out))
    unused = sorted(set(state) - set(weights))
    return {
        "template": name,
        "class": cls.__name__,
        "args": args,
        "nodes": len(m.graph.node),
        "weights": len(weights),
        "unused_state_dict_keys": unused,
        "bytes": out.stat().st_size,
        "max_abs_vs_torch": err,
        "ops": sorted({n.op_type for n in m.graph.node}),
    }


def rename_graph(g: onnx.GraphProto, old: str, new: str) -> None:
    for node in g.node:
        node.input[:] = [new if i == old else i for i in node.input]


if __name__ == "__main__":
    names = sys.argv[1:] or list(TEMPLATES)
    for name in names:
        print(json.dumps(make(name)), flush=True)
