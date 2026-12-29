# RESCUE

RESCUE locates MLP rows associated with reasoning errors and fine-tunes only those rows. This example uses Llama-3.1-8B-Instruct on GSM8K.

## Setup

Use Python 3.12 with CUDA and BF16 support.

```bash
pip install -r requirements.txt
```

Set the model, judge, data and output paths in [rescue/config.py](rescue/config.py). The RL stage uses Qwen2.5-14B-Instruct as the judge.

Supply two ordered JSON arrays. Each row needs an integer `id`, a `question` and a numeric answer string in `ground_truth`.

- **Repair** — 205 incorrectly answered questions with a corrected solution in `corrected_reasoning`.
- **Clean** — at least 150 correctly answered questions with the original response in `generation`.

End each solution with `Final Answer: <number>`. The default repair split uses the first 155 rows for training and the last 50 for validation. Keep test questions separate.

The number of examples used for training and internal evaluation may vary across tasks, models, and repair stages.

## Usage

Run each stage separately from the repository root. Inspect its outputs before starting the next stage.

```bash
python rescue/sft.py      # Learn the initial mask
python rescue/rl.py       # Refine the mask with generation rewards
python rescue/prune.py    # Reopen redundant rows
python rescue/tune.py     # Tune the selected rows on the original model
```

Check the checkpoint names in `config.py` after each stage. By default, RL loads the best SFT mask and pruning uses RL epoch 3. The merged model is saved in `outputs/tune/final_model/`.
