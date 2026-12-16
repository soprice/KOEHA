"""PyTorch CUDA FP16 executor for UVR MDX-Net (Kim_Vocal_2.onnx).

Runs directly inside the ASR CUDA worker process so Kim Vocal 2 shares the CUDA context
with Cohere/Whisper instead of allocating a separate ~1.85 GiB DirectML heap, while keeping
BatchNormalization in FP32 to preserve >61 dB SNR fidelity.
"""
import struct
from pathlib import Path

import numpy as np

from koeha.audio.vocal_dsp import MDX_DIM_F, MDX_DIM_T, RATE, separate_pcm

_SUPPORTED_OPS = frozenset({
    "Add", "BatchNormalization", "Conv", "ConvTranspose", "MatMul", "Mul", "Relu", "Transpose",
})


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        val |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return val, pos
        shift += 7


def _iter_fields(buf: bytes):
    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 7
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
        elif wire_type == 1:
            val = buf[pos:pos + 8]
            pos += 8
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            val = buf[pos:pos + length]
            pos += length
        elif wire_type == 5:
            val = buf[pos:pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type: {wire_type}")
        yield field_num, wire_type, val


def _parse_tensor(val: bytes) -> tuple[str, np.ndarray]:
    name = ""
    dims: list[int] = []
    dtype = 0
    raw = None
    floats: list[float] = []
    for field_num, wire_type, item in _iter_fields(val):
        if field_num == 1 and wire_type == 0:
            dims.append(item)
        elif field_num == 1 and wire_type == 2:
            pos = 0
            while pos < len(item):
                dim, pos = _read_varint(item, pos)
                dims.append(dim)
        elif field_num == 2 and wire_type == 0:
            dtype = item
        elif field_num == 4:
            if wire_type == 5:
                floats.append(struct.unpack("<f", item)[0])
            elif wire_type == 2:
                floats.extend(struct.unpack(f"<{len(item) // 4}f", item))
        elif field_num == 8 and wire_type == 2:
            name = item.decode("utf-8")
        elif field_num == 9 and wire_type == 2:
            raw = item
    if dtype == 1:
        arr = np.frombuffer(raw, dtype="<f4").copy() if raw is not None else np.asarray(floats, dtype="<f4")
    elif dtype == 10 and raw is not None:
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    else:
        raise ValueError(f"Unsupported ONNX initializer dtype {dtype} for {name}")
    return name, arr.reshape(dims) if dims else arr


def _parse_attr(val: bytes) -> tuple[str, object]:
    name = ""
    atype = 0
    fval = 0.0
    ival = 0
    ints: list[int] = []
    for field_num, wire_type, item in _iter_fields(val):
        if field_num == 1 and wire_type == 2:
            name = item.decode("utf-8")
        elif field_num == 2 and wire_type == 5:
            fval = struct.unpack("<f", item)[0]
        elif field_num == 3 and wire_type == 0:
            ival = item
        elif field_num == 8:
            if wire_type == 0:
                ints.append(item)
            elif wire_type == 2:
                pos = 0
                while pos < len(item):
                    elem, pos = _read_varint(item, pos)
                    ints.append(elem)
        elif field_num == 20 and wire_type == 0:
            atype = item
    if atype == 1:
        return name, fval
    if atype == 2:
        return name, ival
    if atype == 7:
        return name, tuple(ints)
    return name, None


def load_onnx_graph(path: Path | str):
    """Parse an MDX-Net ONNX protobuf into (nodes, weights, last_use, input_name, output_name)."""
    data = Path(path).read_bytes()
    graph_bytes = None
    for field_num, wire_type, val in _iter_fields(data):
        if field_num == 7 and wire_type == 2:
            graph_bytes = val
            break
    if graph_bytes is None:
        raise ValueError(f"ONNX model contains no graph: {path}")

    nodes = []
    weights: dict[str, np.ndarray] = {}
    input_name = ""
    output_name = ""
    for field_num, wire_type, val in _iter_fields(graph_bytes):
        if field_num == 1 and wire_type == 2:
            op = ""
            ins: list[str] = []
            outs: list[str] = []
            attrs: dict[str, object] = {}
            for nfn, nwt, nval in _iter_fields(val):
                if nfn == 1 and nwt == 2:
                    ins.append(nval.decode("utf-8"))
                elif nfn == 2 and nwt == 2:
                    outs.append(nval.decode("utf-8"))
                elif nfn == 4 and nwt == 2:
                    op = nval.decode("utf-8")
                elif nfn == 5 and nwt == 2:
                    key, attr_val = _parse_attr(nval)
                    attrs[key] = attr_val
            if op not in _SUPPORTED_OPS:
                raise ValueError(f"Unsupported ONNX op for CUDA vocal separator: {op}")
            nodes.append((op, tuple(ins), tuple(outs), attrs))
        elif field_num == 5 and wire_type == 2:
            tname, arr = _parse_tensor(val)
            weights[tname] = arr
        elif field_num == 11 and wire_type == 2 and not input_name:
            for vfn, vwt, vval in _iter_fields(val):
                if vfn == 1 and vwt == 2:
                    input_name = vval.decode("utf-8")
                    break
        elif field_num == 12 and wire_type == 2 and not output_name:
            for vfn, vwt, vval in _iter_fields(val):
                if vfn == 1 and vwt == 2:
                    output_name = vval.decode("utf-8")
                    break

    if not nodes:
        raise ValueError(f"ONNX graph has no nodes: {path}")
    input_name = input_name or nodes[0][1][0]
    output_name = output_name or nodes[-1][2][0]

    # Track the last consumer of each activation so intermediate buffers are freed immediately.
    last_use: dict[str, int] = {}
    for idx, (_, ins, _, _) in enumerate(nodes):
        for inp in ins:
            if inp not in weights:
                last_use[inp] = idx
    return nodes, weights, last_use, input_name, output_name


class CudaVocalSeparator:
    """Isolate singing vocals with Kim Vocal 2 on PyTorch CUDA FP16 (FP32 BatchNorm)."""

    def __init__(self, model_path: Path | str, *, device: str = "cuda", preloaded_graph=None):
        import torch

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("PyTorch CUDA is not available for vocal separation")
        self.torch = torch
        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.using_gpu = device == "cuda"
        if preloaded_graph is not None:
            self.nodes, raw_weights, self.last_use, self.input_name, self.output_name = preloaded_graph
        else:
            self.nodes, raw_weights, self.last_use, self.input_name, self.output_name = load_onnx_graph(model_path)
        bn_inputs = {
            inp
            for op, ins, _, _ in self.nodes
            if op == "BatchNormalization"
            for inp in ins[1:]
        }
        conv_weights = {
            ins[1]
            for op, ins, _, _ in self.nodes
            if op in ("Conv", "ConvTranspose") and len(ins) > 1
        }
        # Keep BatchNorm parameters in FP32 so running variance/eps never lose precision in FP16.
        # Convert 4D Conv/ConvTranspose weights to channels_last (NHWC) on CUDA so cuDNN 9 hits
        # precompiled FP16 Tensor Core kernels immediately instead of slow NCHW runtime JIT.
        self.weights = {}
        for name, arr in raw_weights.items():
            tensor = torch.from_numpy(arr).to(
                device=device,
                dtype=torch.float32 if name in bn_inputs else self.dtype,
            )
            if self.using_gpu and name in conv_weights and tensor.ndim == 4:
                tensor = tensor.contiguous(memory_format=torch.channels_last)
            self.weights[name] = tensor

    def warmup(self) -> None:
        """Warm up cuDNN kernels on a zero chunk so live capture starts without a stall."""
        if self.using_gpu:
            self._run_chunk(np.zeros((1, 4, MDX_DIM_F, MDX_DIM_T), dtype=np.float32))
            self.torch.cuda.synchronize()

    def _run_chunk(self, chunk_4ch: np.ndarray) -> np.ndarray:
        torch = self.torch
        F = torch.nn.functional

        x = torch.from_numpy(np.ascontiguousarray(chunk_4ch)).to(device=self.device, dtype=self.dtype)
        if self.using_gpu and x.ndim == 4:
            x = x.contiguous(memory_format=torch.channels_last)
        env = {self.input_name: x}
        weights = self.weights
        last_use = self.last_use
        cudnn = getattr(getattr(torch, "backends", None), "cudnn", None)
        prev_benchmark = getattr(cudnn, "benchmark", None) if self.using_gpu and cudnn is not None else None
        if prev_benchmark:
            # Avoid exhaustive cuDNN algorithm benchmarking across dozens of MDX-Net layers on startup.
            cudnn.benchmark = False
        try:
            with torch.inference_mode():
                for idx, (op, ins, outs, attrs) in enumerate(self.nodes):
                    args = [weights[k] if k in weights else env[k] for k in ins]
                    if op == "Conv":
                        weight = args[1]
                        bias = args[2] if len(args) > 2 else None
                        strides = attrs.get("strides") or (1, 1)
                        pads = attrs.get("pads") or (0, 0, 0, 0)
                        dilations = attrs.get("dilations") or (1, 1)
                        groups = int(attrs.get("group") or 1)
                        inp = args[0]
                        if len(pads) == 4 and pads[0] == pads[2] and pads[1] == pads[3]:
                            if self.using_gpu and inp.ndim == 4 and not inp.is_contiguous(
                                memory_format=torch.channels_last
                            ):
                                inp = inp.contiguous(memory_format=torch.channels_last)
                            out = F.conv2d(
                                inp, weight, bias, stride=strides, padding=(pads[0], pads[1]),
                                dilation=dilations, groups=groups,
                            )
                        elif len(pads) == 4:
                            inp = F.pad(inp, (pads[1], pads[3], pads[0], pads[2]))
                            if self.using_gpu and inp.ndim == 4 and not inp.is_contiguous(
                                memory_format=torch.channels_last
                            ):
                                inp = inp.contiguous(memory_format=torch.channels_last)
                            out = F.conv2d(
                                inp, weight, bias, stride=strides, padding=0, dilation=dilations, groups=groups,
                            )
                        else:
                            if self.using_gpu and inp.ndim == 4 and not inp.is_contiguous(
                                memory_format=torch.channels_last
                            ):
                                inp = inp.contiguous(memory_format=torch.channels_last)
                            out = F.conv2d(
                                inp, weight, bias, stride=strides, padding=0, dilation=dilations, groups=groups,
                            )
                    elif op == "ConvTranspose":
                        weight = args[1]
                        bias = args[2] if len(args) > 2 else None
                        strides = attrs.get("strides") or (1, 1)
                        pads = attrs.get("pads") or (0, 0, 0, 0)
                        dilations = attrs.get("dilations") or (1, 1)
                        groups = int(attrs.get("group") or 1)
                        out_pad = attrs.get("output_padding") or (0, 0)
                        pad_pair = (pads[0], pads[1]) if len(pads) >= 2 else (0, 0)
                        inp = args[0]
                        if self.using_gpu and inp.ndim == 4 and not inp.is_contiguous(
                            memory_format=torch.channels_last
                        ):
                            inp = inp.contiguous(memory_format=torch.channels_last)
                        out = F.conv_transpose2d(
                            inp, weight, bias, stride=strides, padding=pad_pair,
                            output_padding=out_pad, groups=groups, dilation=dilations,
                        )
                    elif op == "BatchNormalization":
                        eps = float(attrs.get("epsilon", 1e-5))
                        out = F.batch_norm(
                            args[0].float(), args[3], args[4], args[1], args[2], training=False, eps=eps
                        ).to(args[0].dtype)
                    elif op == "Relu":
                        inplace = ins[0] not in weights and last_use.get(ins[0]) == idx
                        out = F.relu(args[0], inplace=inplace)
                    elif op == "MatMul":
                        out = torch.matmul(args[0], args[1])
                    elif op == "Add":
                        out = args[0] + args[1]
                    elif op == "Mul":
                        out = args[0] * args[1]
                    elif op == "Transpose":
                        perm = attrs["perm"]
                        out = args[0].permute(*perm).contiguous()
                    else:
                        raise ValueError(f"Unsupported op: {op}")
                    env[outs[0]] = out
                    for inp in ins:
                        if inp in env and last_use.get(inp) == idx and inp != outs[0]:
                            del env[inp]
                result = env[self.output_name].contiguous().float().cpu().numpy()
        finally:
            if prev_benchmark:
                cudnn.benchmark = True
        return result

    def separate(self, pcm: bytes, rate: int = RATE) -> bytes:
        """Extract vocals from 16-bit mono PCM bytes and return 16-bit mono PCM at the same rate."""
        return separate_pcm(pcm, self._run_chunk, rate=rate)

    def close(self) -> None:
        self.weights.clear()
        if self.using_gpu:
            self.torch.cuda.empty_cache()
