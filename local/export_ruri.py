"""Convert a verified local snapshot of Ruri v3 130M to an offline ONNX model."""
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys

import onnx
import torch
from transformers import AutoModel, AutoTokenizer

MODEL_SHA = "1c342581efc23d0b50b92fb11ac1eeb02719691bcc59bdc0dc0b09a36b4fc6d1"


class Pooled(torch.nn.Module):
    def __init__(self, directory):
        super().__init__()
        self.model = AutoModel.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False,
            use_safetensors=True, attn_implementation="eager", reference_compile=False,
        ).eval()

    def forward(self, input_ids, attention_mask):
        hidden = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        return torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1)


def export(source, dest):
    weights = source / "model.safetensors"
    with weights.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != MODEL_SHA:
            raise ValueError("unexpected Ruri weights")
    with weights.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
    dest.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(weights, dest / weights.name)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    tokenizer.backend_tokenizer.save(str(dest / "tokenizer.json"))
    model = Pooled(source).eval()
    tokens = tokenizer(["検索クエリ: 例です", "検索文書: もう少し長い文です。"], padding=True, return_tensors="pt")
    model_path = dest / "ruri.onnx"
    axes = {0: "batch", 1: "length"}
    with torch.inference_mode():
        torch.onnx.export(
            model, (tokens.input_ids, tokens.attention_mask), str(model_path),
            input_names=["input_ids", "attention_mask"], output_names=["embeddings"],
            dynamic_axes={"input_ids": axes, "attention_mask": axes, "embeddings": {0: "batch"}},
            export_params=False, do_constant_folding=False, opset_version=18, dynamo=False,
        )
    # Reference the original, checked safetensors payload without copying weights into the graph.
    graph = onnx.load(model_path)
    for node in list(graph.graph.input)[2:]:
        key = node.name.removeprefix("model.")
        if key not in header:
            raise ValueError(f"unmapped parameter: {node.name}")
        meta = header[key]
        data_type = node.type.tensor_type
        shape = [dim.dim_value for dim in data_type.shape.dim]
        if meta["dtype"] != "F32" or meta["shape"] != shape or data_type.elem_type != onnx.TensorProto.FLOAT:
            raise ValueError("inconsistent export")
        first, last = meta["data_offsets"]
        tensor = graph.graph.initializer.add()
        tensor.name = node.name
        tensor.data_type = data_type.elem_type
        tensor.dims.extend(shape)
        tensor.raw_data = b"x"
        onnx.external_data_helper.set_external_data(
            tensor, location=weights.name, offset=8 + size + first, length=last - first
        )
        tensor.ClearField("raw_data")
        graph.graph.input.remove(node)
    if not graph.graph.initializer:
        raise ValueError("expected external weights")
    onnx.save(graph, str(model_path))
    onnx.checker.check_model(str(model_path))
    print("model exported", len(graph.graph.initializer), tokenizer.pad_token_id, tokenizer.padding_side)


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
