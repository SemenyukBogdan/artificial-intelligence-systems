import csv
import json
import sys
from pathlib import Path

from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler
from sklearn.metrics import accuracy_score, f1_score

MODEL = "Qwen/Qwen3-0.6B"
CATEGORIES = [
    "BACKUP", "BILLING", "NETWORK",
    "PERFORMANCE", "SSH", "STORAGE"
]

mode = sys.argv[1]
if mode not in ("baseline", "lora"):
    raise SystemExit("Використання: python evaluate_local.py baseline|lora")

adapter = "./adapters" if mode == "lora" else None
model, tokenizer = load(MODEL, adapter_path=adapter)

# Для початкової моделі даємо перелік допустимих категорій.
# Після LoRA використовуємо короткий промпт.
if mode == "baseline":
    system_prompt = (
        "Classify VPS technical support requests. "
        f"Choose one category: {', '.join(CATEGORIES)}. "
        'Reply with JSON only: {"category": "CATEGORY"}'
    )
else:
    system_prompt = "Classify the VPS support request. Reply with JSON only."

predictions = []
targets = []
rows = []

with open("ft_data/test.jsonl", encoding="utf-8") as f:
    examples = [json.loads(line) for line in f if line.strip()]

for index, example in enumerate(examples, 1):
    messages = example["messages"]
    ticket = next(m["content"] for m in messages if m["role"] == "user")
    expected = json.loads(
        next(m["content"] for m in messages if m["role"] == "assistant")
    )["category"]

    prompt = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": ticket},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    answer = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=50,
        sampler=make_sampler(temp=0),
        verbose=False,
    ).strip()

    try:
        predicted = json.loads(answer)["category"]
    except (ValueError, KeyError, TypeError):
        predicted = "INVALID"

    if predicted not in CATEGORIES:
        predicted = "INVALID"

    targets.append(expected)
    predictions.append(predicted)

    rows.append({
        "ticket": ticket,
        "expected": expected,
        "predicted": predicted,
        "correct": expected == predicted,
        "raw_answer": answer,
    })

    print(f"{index:02d}/24 | {expected:12} | {predicted:12} | {ticket}")

metrics = {
    "accuracy": accuracy_score(targets, predictions),
    "macro_f1": f1_score(
        targets, predictions,
        labels=CATEGORIES,
        average="macro",
        zero_division=0,
    ),
}

Path("results").mkdir(exist_ok=True)

with open(f"results/{mode}.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

with open(f"results/{mode}.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

print(f"\nРезультати {mode}:")
print(f"Accuracy: {metrics['accuracy']:.2%}")
print(f"Macro-F1: {metrics['macro_f1']:.4f}")
print(f"Правильних відповідей: {sum(targets[i] == predictions[i] for i in range(len(targets)))}/24")
