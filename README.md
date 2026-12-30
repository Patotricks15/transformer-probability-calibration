# Calibrated Transformer for multiple-choice NLP

An exploratory PyTorch study of a frozen Transformer with a probability-calibration
head. The head is fitted **after** the language model; this is not end-to-end
Transformer training, a new pretrained model, or a guarantee of calibration.

## Research question

Can an input-dependent temperature improve the probabilities of a
multiple-choice Transformer over an uncalibrated model and a single global
temperature? What happens when answer labels or their presentation order change?

## Architecture

[`CalibratedTransformer`](calibrated_transformer.py) wraps a frozen
Qwen2.5-0.5B-Instruct causal Transformer. Its last-token logits for the four
answer-letter tokens are fed to either:

1. **Uncalibrated:** softmax of the four logits.
2. **Global:** divide all logits by one learned positive temperature.
3. **Adaptive:** subtract the per-example mean, sort the four logits, and pass
   them through a 4→8→1 `Linear`/`Tanh` network. Its scalar output is clamped
   in log space to `[-3, 4]` and exponentiated to give a positive per-example
   temperature; all four logits are divided by that same temperature.

Sorting makes this temperature invariant to permutation of the *given* logits;
it does not make the Transformer invariant to changes in the prompt. Positive
scalar temperature preserves the predicted answer for every example, though
relative confidence between different questions can change. The Transformer
is frozen and kept in evaluation mode. Only the small temperature heads are
fitted. The four probabilities are conditional on choosing A, B, C or D; they
are not probabilities that an unconstrained answer is true.

## Experiment

The inputs are the **previously recorded** logits from the
[LLM calibration audit](https://github.com/Patotricks15/llm-calibration-audit),
not a fresh dataset collection. They cover 128 ARC-Challenge validation
questions and the same 256 test questions, with four counterbalanced test
presentations each. The JSONL contains IDs, mappings and logits, not question
text. Its SHA-256 and model revision are checked. The original audit verified
the 1,152 observation mappings and data hashes; this project additionally
checked one original validation inference through the real Transformer wrapper.
Neither check proves independent provenance for every recorded logit.

For five seeds, randomly partition the **same 128 validation questions** into
96 head-fitting questions and 32 adaptive-head selection questions. Fit global
temperature by NLL on the 96. Initialize the adaptive head from that temperature,
fit using NLL plus a squared log-temperature deviation penalty, and select
among penalties `0.01`, `0.1`, `1.0` and steps `0, 10, ..., 200` using NLL
on the 32. The chosen head is not refit on the selection set. Test labels are
not used for fitting or selection. The same 256 test questions and four
conditions are reused for every seed, so the five runs are overlapping
calibration splits, **not five independent test replications**.

Report accuracy, multiclass NLL, multiclass Brier score and 10-bin top-label
ECE. NLL and Brier measure more than calibration; ECE depends on binning and
small bins. The JSON also includes paired 95% query-bootstrap intervals for NLL
contrasts for the first split only, resampling whole questions. Those intervals
condition on the chosen heads, the recorded test set and benchmark; they omit
calibrator-selection, model and dataset uncertainty and are not adjusted for
multiple comparisons. Test interventions were not used to select the heads.

## Results

Means across the five overlapping calibration splits, on the **original**
presentation:

| Method | Accuracy | NLL | Brier | ECE (10 bins) |
|---|---:|---:|---:|---:|
| Uncalibrated | 52.34% | 1.4952 | 0.6726 | 0.2028 |
| Global temperature | 52.34% | 1.1475 | 0.6100 | 0.0462 |
| Adaptive temperature | 52.34% | 1.1989 | 0.6165 | 0.0696 |

Both calibrated heads preserve every answer prediction. The adaptive head was
**worse on average than the global head** on original-condition NLL, Brier and
ECE in this experiment; its first-split paired adaptive-minus-global NLL
interval is `[0.0517, 0.4316]`. One split produced temperatures from 0.357 to
52.117 on the original test questions, illustrating possible overfitting or
instability. These are exploratory observations, not proof of a universal
ordering.

For reversed order, mean NLL was 1.3794 uncalibrated, 1.2860 global and
1.2828 adaptive. For reversed label assignment, it was 1.4262, 1.2897 and
1.2946. Reversing just one factor displays the labels in D–C–B–A order;
reversing both restores A–B–C–D while changing answer order. Consequently these
interventions do not isolate label identity from displayed label sequence.

![Test NLL and reliability](results/calibration.png)
![Calibration split sensitivity](results/sensitivity.png)

[Results and fitted head parameters](results/summary.json)

## Limitations

One small model, one benchmark, a small calibration pool and one reused test
sample cannot support general claims about Transformers, probability
calibration, factuality or safety. This test set was already analyzed in the
earlier audit; it is **not a fresh confirmatory holdout**. The adaptive
selection examines many candidates on only 32 questions and can overfit.
The model and benchmark may have training-data contamination. Input-dependent
temperature cannot correct a wrong answer or fix label/order dependence; it
only rescales probabilities. A frozen output head is not equivalent to changing
attention or jointly training the Transformer. No comparisons with other
calibrators, model families, datasets or natural distribution shifts were
performed.

## Reproduce

Python 3.12 and the packages in [`requirements.txt`](requirements.txt) were used.
The published experiment runs offline from the recorded logits:

```bash
python -m unittest -v
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 \
  python study.py --output reproduced-results --threads 3
python verify_results.py --summary reproduced-results/summary.json
```

`study.py` refuses to overwrite a nonempty output directory. The independent
NumPy verifier reconstructs each saved head and recomputes 60 metric sets from
the recorded logits; it does not rerun inference or establish logit provenance.
The source model and dataset are not included. With the pinned model revision
cached locally and the ARC validation parquet file from the earlier audit, test
the actual wrapper on one question:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 \
  python verify_transformer.py --validation-data /path/to/validation.parquet \
    --summary results/summary.json --threads 3
```

That command checks the dataset file hash and matches the wrapper's logits and
probabilities to one recorded observation. See the [earlier audit](https://github.com/Patotricks15/llm-calibration-audit)
for the inference protocol and original data preparation. Model and dataset
have their own terms and licenses.

For inference on a new question, the first fitted adaptive head can be loaded
without retraining:

```python
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from calibrated_transformer import AdaptiveTemperature, CalibratedTransformer

name = "Qwen/Qwen2.5-0.5B-Instruct"
revision = "7ae557604adf67be50417f59c2c2f167def9a775"
tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True)
answer_ids = [tokenizer.encode(label, add_special_tokens=False) for label in "ABCD"]
if any(len(ids) != 1 for ids in answer_ids) or len({ids[0] for ids in answer_ids}) != 4:
    raise ValueError("Answer labels must be distinct single tokens")
decoder = AutoModelForCausalLM.from_pretrained(
    name, revision=revision, dtype=torch.float32, local_files_only=True
)
with open("results/summary.json") as f:
    state = json.load(f)["runs"][0]["adaptive_state"]
head = AdaptiveTemperature(0.).double()
head.load_state_dict({key: torch.tensor(value, dtype=torch.float64) for key, value in state.items()})
model = CalibratedTransformer(decoder, [ids[0] for ids in answer_ids], head).eval()
prompt = ("Answer the science question. Reply with only the letter.\n"
          "Question: What is frozen water called?\n"
          "A. Ice\nB. Steam\nC. Sand\nD. Smoke\nAnswer:")
text = tokenizer.apply_chat_template(
    [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
)
batch = tokenizer(text, return_tensors="pt")
with torch.inference_mode():
    result = model(batch["input_ids"], batch["attention_mask"])
print(result["probabilities"][0])
```

These are normalized probabilities over the four letter tokens, not unrestricted
answer probabilities. This example does not validate calibration on the new
question. For batches, use left padding and supply the matching attention mask.

## References

- Guo et al. (2017), [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599).
- Clark et al. (2018), [Think you have Solved Question Answering? Try ARC](https://arxiv.org/abs/1803.05457).
- [Qwen2.5-0.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
