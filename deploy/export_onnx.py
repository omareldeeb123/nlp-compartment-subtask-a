"""Export the trained model to one quantized ONNX file for the web service.

Usage (repository root, after `python src/train_final.py --seeds 42`):
    pip install onnx onnxruntime onnxscript huggingface_hub
    python deploy/export_onnx.py --weights models/seed42/model.pt --out models/onnx
    python deploy/export_onnx.py ... --upload <user>/<model-repo>     # also publish the files

Writes model.onnx (a third of the PyTorch file) and tokenizer.json, then compares it with the
PyTorch model on training sentences. Two things make the file small:
  - the word-embedding table is stored with 8-bit values;
  - all other weights are stored as 16-bit floats and converted back to 32-bit when the file loads.
Quantizing the encoder layers themselves to 8 bits was tried and rejected: it changed the scores by
more than 0.5 points.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from data import load_data  # noqa: E402
from predict import BASE_MODEL, Predictor  # noqa: E402
from text_utils import mark_compound  # noqa: E402
from train_main import MARKERS  # noqa: E402


class Exportable(torch.nn.Module):
    """The model as one function of three tensors, returning the two scores."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, span_mask):
        return self.model([input_ids, attention_mask, span_mask])[0]


def onnx_predict(session, tokenizer, pairs):
    start_id, end_id = (tokenizer.token_to_id(m) for m in MARKERS)
    out = []
    for compound, sentence in pairs:
        mod, head = compound.split(" ", 1)
        ids = tokenizer.encode(mark_compound(mod, head, sentence, *MARKERS), compound).ids
        span = np.zeros(len(ids), dtype=np.int64)
        span[ids.index(start_id) + 1:ids.index(end_id)] = 1
        feed = {"input_ids": np.array([ids], dtype=np.int64),
                "attention_mask": np.ones((1, len(ids)), dtype=np.int64), "span_mask": span[None, :]}
        out.append(np.clip(session.run(None, feed)[0][0], 0, 5))
    return np.array(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="models/seed42/model.pt")
    parser.add_argument("--out", default="models/onnx")
    parser.add_argument("--data", default="data/en-nn-train.tsv")
    parser.add_argument("--check", type=int, default=300, help="sentences used for the comparison")
    parser.add_argument("--upload", help="Hugging Face model repository to upload the files to")
    args = parser.parse_args()

    import onnxruntime as ort
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from tokenizers import Tokenizer

    os.makedirs(args.out, exist_ok=True)
    predictor = Predictor([args.weights], device="cpu")
    predictor.tokenizer.save_pretrained(args.out)
    full, small = os.path.join(args.out, "model.float32.onnx"), os.path.join(args.out, "model.onnx")
    df = load_data(args.data).sample(args.check, random_state=0)
    pairs = list(zip(df["Compound"], df["Context"]))
    reference = predictor.predict(pairs)

    example = predictor.collate([{"text": f"We went to the {MARKERS[0]} flea market {MARKERS[1]}.",
                                  "alone": None, "compound": "flea market", "labels": [0, 0],
                                  "base_labels": [0, 0], "stds": [0, 0], "group": 0}])["sentence"]
    dynamic = {name: {0: "batch", 1: "tokens"} for name in ["input_ids", "attention_mask", "span_mask"]}
    torch.onnx.export(Exportable(predictor.models[0]), tuple(example), full,
                      input_names=list(dynamic), output_names=["scores"],
                      dynamic_axes={**dynamic, "scores": {0: "batch"}}, opset_version=17, dynamo=False)
    quantize_dynamic(full, small, op_types_to_quantize=["Gather"], weight_type=QuantType.QUInt8)
    graph = onnx.load(small)
    casts = []
    for tensor in graph.graph.initializer:
        if tensor.data_type == TensorProto.FLOAT and int(np.prod(tensor.dims)) >= 4096:
            name = tensor.name
            half = numpy_helper.to_array(tensor).astype(np.float16)
            tensor.CopyFrom(numpy_helper.from_array(half, name + "_fp16"))
            casts.append(helper.make_node("Cast", [name + "_fp16"], [name], to=TensorProto.FLOAT))
    nodes = casts + list(graph.graph.node)
    del graph.graph.node[:]
    graph.graph.node.extend(nodes)
    onnx.save(graph, small)

    tokenizer = Tokenizer.from_file(os.path.join(args.out, "tokenizer.json"))
    tokenizer.enable_truncation(max_length=256, strategy="only_first")
    tokenizer.no_padding()
    for name, path in [("onnx float32", full), ("onnx small  ", small)]:
        session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        started = time.time()
        scores = onnx_predict(session, tokenizer, pairs)
        ms = 1000 * (time.time() - started) / len(pairs)
        gold = df[["ModAvg", "HeadAvg"]].to_numpy()
        print(f"{name}: {os.path.getsize(path) / 1e6:.0f} MB, {ms:.0f} ms per sentence, "
              f"mean abs difference to PyTorch {np.abs(scores - reference).mean():.3f}, "
              f"Spearman with PyTorch {spearmanr(scores[:, 0], reference[:, 0])[0]:.3f} (modifier) "
              f"{spearmanr(scores[:, 1], reference[:, 1])[0]:.3f} (head), "
              f"RMSE to the human ratings {np.sqrt(((scores - gold) ** 2).mean()):.3f} "
              f"(PyTorch {np.sqrt(((reference - gold) ** 2).mean()):.3f})")

    if args.upload:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.upload, repo_type="model", exist_ok=True)
        for name in ["model.onnx", "tokenizer.json"]:
            api.upload_file(path_or_fileobj=os.path.join(args.out, name), path_in_repo=name,
                            repo_id=args.upload, repo_type="model")
        print("uploaded to https://huggingface.co/" + args.upload)


if __name__ == "__main__":
    main()
