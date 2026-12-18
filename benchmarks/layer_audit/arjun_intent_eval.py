"""Evaluate the Phase 3.5.3 MobileBERT candidate using pre-provisioned local files.

Input is a JSON array of fictional cases with question, reference, recognized and intent.
This entry point runs offline and is never imported by the live interview pipeline.
"""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter


HYPOTHESES = {
    "available": "The caller agrees to speak now for the requested interview duration.",
    "unavailable": "The caller cannot take the interview now and declines or needs another time.",
    "conditional": "The caller is only available under a condition or gives a shorter time limit.",
    "uncertain": "The caller is unsure whether they can take the interview now or has not agreed.",
    "caller_question": "The caller asks for information about the call, the job or the recruiter.",
    "connection_check": "The caller is checking whether the recruiter is still on the line or can hear them.",
}
MODEL_DIGEST = "1dc36bc1f41b1d1da9e8f28f69f8dc6fa316410b2cde057756ddfb7083a48021"
VOCAB_DIGEST = "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"


def checked_bytes(path: Path, size: int, digest: str) -> bytes:
    if path.stat().st_size != size:
        raise ValueError(f"Unexpected artifact size for {path.name}")
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected artifact checksum for {path.name}")
    return data


def evaluate(model_path: Path, vocabulary_path: Path, cases: list[dict]) -> dict:
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

    vocabulary = checked_bytes(vocabulary_path, 231_508, VOCAB_DIGEST).decode().splitlines()
    vocab = {word: index for index, word in enumerate(vocabulary)}
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    start = perf_counter()
    session = ort.InferenceSession(checked_bytes(model_path, 26_967_165, MODEL_DIGEST),
                                   sess_options=options, providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer(models.WordPiece(vocab=vocab, unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.BertNormalizer(lowercase=True)
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[(name, vocab[name]) for name in ("[CLS]", "[SEP]")],
    )
    tokenizer.enable_truncation(max_length=128)
    tokenizer.enable_padding(pad_id=vocab["[PAD]"])
    cold_init_ms = (perf_counter() - start) * 1000

    def predict(question: str, reply: str) -> tuple[str, float, float, float]:
        start = perf_counter()
        premise = f'The recruiter asked: "{question}" The caller replied: "{reply}"'
        encoded = tokenizer.encode_batch([(premise, hypothesis) for hypothesis in HYPOTHESES.values()])
        features = {
            "input_ids": np.asarray([row.ids for row in encoded], dtype=np.int64),
            "attention_mask": np.asarray([row.attention_mask for row in encoded], dtype=np.int64),
            "token_type_ids": np.asarray([row.type_ids for row in encoded], dtype=np.int64),
        }
        logits = session.run(None, features)[0]
        probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
        scores = probabilities[:, 0] / probabilities.sum(axis=1)  # MobileBERT MNLI entailment
        first, second, *_ = np.argsort(scores)[::-1]
        return list(HYPOTHESES)[first], float(scores[first]), float(scores[first] - scores[second]), (perf_counter() - start) * 1000

    predict(cases[0]["question"], cases[0]["reference"])
    results: dict = {"cold_init_ms": round(cold_init_ms, 2), "cases": len(cases)}
    for arm in ("reference", "recognized"):
        counts: Counter = Counter()
        latencies = []
        for case in cases:
            intent, score, lead, elapsed = predict(case["question"], case[arm])
            expected = case["intent"]
            if intent == expected:
                counts["top_result_correct"] += 1
            if intent == "available" and expected != "available":
                counts["raw_false_available"] += 1
            if score < .90 or lead < .20:
                counts["abstained"] += 1
            elif intent == "available":
                counts["accepted_available" if expected == "available" else "unsafe_available"] += 1
            latencies.append(elapsed)
        results[arm] = dict(counts) | {
            "median_ms": round(float(np.median(latencies)), 2),
            "p95_ms": round(float(np.percentile(latencies, 95, method="inverted_cdf")), 2),
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("model", "vocab", "cases"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    args = parser.parse_args()
    examples = json.loads(args.cases.read_text(encoding="utf-8"))
    if not examples or any(case["intent"] not in HYPOTHESES for case in examples):
        parser.error("Supply at least one fictional reference/recognition pair with a supported intent.")
    print(json.dumps(evaluate(args.model, args.vocab, examples), indent=2))
