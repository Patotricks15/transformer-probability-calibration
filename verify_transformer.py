"""Reproduce one recorded ARC inference through the calibrated Transformer."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from calibrated_transformer import AdaptiveTemperature, CalibratedTransformer
from study import INPUT, load_observations

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
VALIDATION_SHA256 = "395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-data", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    if hashlib.sha256(args.validation_data.read_bytes()).hexdigest() != VALIDATION_SHA256:
        raise ValueError("Unexpected ARC validation file hash")
    torch.set_num_threads(args.threads)
    observations, _ = load_observations(INPUT)
    observation = observations[0]
    matches = pd.read_parquet(args.validation_data)
    matches = matches[matches["id"] == observation["id"]]
    if len(matches) != 1:
        raise ValueError("Validation question is missing or duplicated")
    item = matches.iloc[0]
    lines = "\n".join(f"{letter}. {text}" for letter, text in
                      zip("ABCD", item["choices"]["text"], strict=True))
    prompt = f"Answer the science question. Reply with only the letter.\nQuestion: {item['question']}\n{lines}\nAnswer:"
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    token_ids = [tokenizer.encode(label, add_special_tokens=False) for label in "ABCD"]
    if any(len(ids) != 1 for ids in token_ids) or len({ids[0] for ids in token_ids}) != 4:
        raise ValueError("Answer labels are not four distinct tokens")
    decoder = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32,
                                                    local_files_only=True)
    saved = json.loads(args.summary.read_text())
    state = saved["runs"][0]["adaptive_state"]
    head = AdaptiveTemperature(0.).double()
    head.load_state_dict({key: torch.tensor(value, dtype=torch.float64) for key, value in state.items()})
    model = CalibratedTransformer(decoder, [ids[0] for ids in token_ids], head).eval()
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                         tokenize=False, add_generation_prompt=True)
    batch = tokenizer(text, return_tensors="pt")
    with torch.inference_mode():
        result = model(batch["input_ids"], batch["attention_mask"])
        expected_probs = (torch.tensor(observation["logits"], dtype=torch.float64)
                          / head(torch.tensor([observation["logits"]], dtype=torch.float64))[0]).softmax(dim=-1)
    np.testing.assert_allclose(result["logits"][0].numpy(), observation["logits"], atol=2e-4, rtol=0)
    np.testing.assert_allclose(result["probabilities"][0].numpy(), expected_probs.numpy(), atol=2e-5, rtol=0)
    print(f"Verified live logits and calibrated probabilities for {observation['id']}.")


if __name__ == "__main__":
    main()
