"""Offline, request-scoped worker for vault-lite. No secrets or downloads."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

PREFIXES = {"query": "検索クエリ: ", "document": "検索文書: "}


class Model:
    def __init__(self, root):
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 3
        opt.inter_op_num_threads = 1
        opt.enable_cpu_mem_arena = False
        opt.enable_mem_pattern = False
        opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opt.add_session_config_entry("session.disable_prepacking", "1")
        self.session = ort.InferenceSession(
            str(root / "ruri.onnx"), sess_options=opt, providers=["CPUExecutionProvider"]
        )

    def encode(self, role, texts):
        items = self.tokenizer.encode_batch([PREFIXES[role] + t for t in texts])
        if not items or max(len(x.ids) for x in items) > 8192:
            raise ValueError("invalid input length")
        result = np.empty((len(items), 512), dtype="<f4")
        order = sorted(range(len(items)), key=lambda i: len(items[i].ids))
        while order:
            # Avoid padding every short item to the size of a long document.
            n = 1
            while n < len(order) and (n + 1) * len(items[order[n]].ids) <= 640:
                n += 1
            group, order = order[:n], order[n:]
            ids = np.full((n, len(items[group[-1]].ids)), 3, dtype=np.int64)
            mask = np.zeros_like(ids)
            for row, i in enumerate(group):
                seq = items[i].ids
                ids[row, :len(seq)] = seq
                mask[row, :len(seq)] = 1
            out = self.session.run(None, {"input_ids": ids, "attention_mask": mask})[0]
            if out.shape != (n, 512) or not np.isfinite(out).all():
                raise ValueError("invalid model output")
            result[group] = out
        return result


def serve(model, role):
    for line in sys.stdin.buffer:
        texts = json.loads(line)
        if not isinstance(texts, list) or not 1 <= len(texts) <= 64:
            raise ValueError("invalid request")
        vec = model.encode(role, texts)
        sys.stdout.buffer.write(vec.nbytes.to_bytes(4, "little"))
        sys.stdout.buffer.write(vec.tobytes())
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    try:
        serve(Model(Path("/model")), sys.argv[1])
    except Exception:
        # No payloads, exception chains or note paths in logs.
        os._exit(1)
