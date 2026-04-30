"""
eval.py — Mini Mythos
Evaluación del modelo en benchmarks estándar.

Uso:
    python eval.py
    python eval.py --benchmark mmlu gsm8k
    python eval.py --samples 200  # evaluación rápida
"""

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Optional

import torch
import yaml
from datasets import load_dataset
from rich.console import Console
from rich.table import Table
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

console = Console()
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Carga del modelo
# ---------------------------------------------------------------------------

def load_eval_model(model_path: str, base_model: str):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    from peft import PeftModel
    base = AutoModelForCausalLM.from_pretrained(
        base_model, quantization_config=bnb_config,
        device_map="auto", torch_dtype=torch.bfloat16,
    )
    # Si hay adaptadores LoRA, cargarlos
    if (Path(model_path) / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(base, model_path)
    else:
        model = base

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.pad_token    = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model.eval()
    return model, tokenizer


# ---------------------------------------------------------------------------
# Benchmark: MMLU (razonamiento general)
# ---------------------------------------------------------------------------

MMLU_SUBJECTS = [
    "abstract_algebra", "anatomy", "astronomy", "business_ethics",
    "clinical_knowledge", "college_computer_science", "college_mathematics",
    "computer_security", "econometrics", "high_school_mathematics",
    "high_school_physics", "high_school_statistics", "logical_fallacies",
    "machine_learning", "moral_scenarios", "philosophy", "professional_law",
    "professional_medicine", "virology", "world_religions",
]


def eval_mmlu(model, tokenizer, n_samples: int = 100) -> dict:
    """Evalúa en MMLU con few-shot prompting."""
    console.print("\n[bold]Evaluando MMLU...[/bold]")
    correct, total = 0, 0
    choices = ["A", "B", "C", "D"]

    subjects = random.sample(MMLU_SUBJECTS, min(5, len(MMLU_SUBJECTS)))

    for subject in subjects:
        try:
            ds = load_dataset("cais/mmlu", subject, split="test", trust_remote_code=False)
            samples = ds.shuffle(seed=42).select(range(min(n_samples // len(subjects), len(ds))))
        except Exception as e:
            log.warning(f"No se pudo cargar MMLU/{subject}: {e}")
            continue

        for sample in tqdm(samples, desc=f"MMLU/{subject}", leave=False):
            prompt = (
                f"[INST] Question: {sample['question']}\n"
                f"A) {sample['choices'][0]}\n"
                f"B) {sample['choices'][1]}\n"
                f"C) {sample['choices'][2]}\n"
                f"D) {sample['choices'][3]}\n"
                f"Answer with just the letter (A, B, C, or D). [/INST]"
            )
            inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

            with torch.no_grad():
                output = model.generate(
                    **inputs, max_new_tokens=5, do_sample=False, temperature=None, top_p=None,
                    pad_token_id=tokenizer.eos_token_id,
                )

            new_tokens = output[0][inputs["input_ids"].shape[1]:]
            response   = tokenizer.decode(new_tokens, skip_special_tokens=True).strip().upper()

            # Extrae la primera letra válida
            predicted = next((c for c in response if c in choices), None)
            correct_answer = choices[sample["answer"]]

            if predicted == correct_answer:
                correct += 1
            total += 1

    accuracy = correct / total if total > 0 else 0
    console.print(f"MMLU: {correct}/{total} = [bold]{accuracy*100:.1f}%[/bold]")
    return {"mmlu_accuracy": accuracy, "mmlu_correct": correct, "mmlu_total": total}


# ---------------------------------------------------------------------------
# Benchmark: GSM8K (matemáticas)
# ---------------------------------------------------------------------------

def eval_gsm8k(model, tokenizer, n_samples: int = 100) -> dict:
    """Evalúa en GSM8K con chain-of-thought prompting."""
    console.print("\n[bold]Evaluando GSM8K...[/bold]")

    try:
        ds = load_dataset("gsm8k", "main", split="test", trust_remote_code=False)
        samples = ds.shuffle(seed=42).select(range(min(n_samples, len(ds))))
    except Exception as e:
        log.warning(f"No se pudo cargar GSM8K: {e}")
        return {}

    correct, total = 0, 0

    for sample in tqdm(samples, desc="GSM8K"):
        prompt = (
            f"[INST] {sample['question']}\n"
            f"Resolví paso a paso y terminá con 'La respuesta es: <número>' [/INST]"
        )
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

        with torch.no_grad():
            output = model.generate(
                **inputs, max_new_tokens=512, do_sample=False,
                temperature=None, top_p=None,
                pad_token_id=tokenizer.eos_token_id,
            )

        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        response   = tokenizer.decode(new_tokens, skip_special_tokens=True)

        # Extraer número de la respuesta
        import re
        expected = sample["answer"].split("####")[-1].strip().replace(",", "")
        predicted_matches = re.findall(r"respuesta es:?\s*([\d,\.]+)", response, re.IGNORECASE)

        if predicted_matches:
            predicted = predicted_matches[-1].replace(",", "").strip()
            if predicted == expected:
                correct += 1
        total += 1

    accuracy = correct / total if total > 0 else 0
    console.print(f"GSM8K: {correct}/{total} = [bold]{accuracy*100:.1f}%[/bold]")
    return {"gsm8k_accuracy": accuracy, "gsm8k_correct": correct, "gsm8k_total": total}


# ---------------------------------------------------------------------------
# Benchmark: HellaSwag (comprensión de contexto)
# ---------------------------------------------------------------------------

def eval_hellaswag(model, tokenizer, n_samples: int = 100) -> dict:
    """Evalúa en HellaSwag con scoring de log-probabilidad."""
    console.print("\n[bold]Evaluando HellaSwag...[/bold]")

    try:
        ds = load_dataset("Rowan/hellaswag", split="validation", trust_remote_code=False)
        samples = ds.shuffle(seed=42).select(range(min(n_samples, len(ds))))
    except Exception as e:
        log.warning(f"No se pudo cargar HellaSwag: {e}")
        return {}

    correct, total = 0, 0

    for sample in tqdm(samples, desc="HellaSwag"):
        ctx = sample["ctx"]
        endings = sample["endings"]
        label   = int(sample["label"])

        # Scoring: elegir la continuación con mayor log-probabilidad
        scores = []
        for ending in endings:
            full_text = f"{ctx} {ending}"
            inputs    = tokenizer(full_text, return_tensors="pt").to("cuda")
            with torch.no_grad():
                out   = model(**inputs, labels=inputs["input_ids"])
                score = -out.loss.item()   # log-prob negativo → mayor es mejor
            scores.append(score)

        predicted = scores.index(max(scores))
        if predicted == label:
            correct += 1
        total += 1

    accuracy = correct / total if total > 0 else 0
    console.print(f"HellaSwag: {correct}/{total} = [bold]{accuracy*100:.1f}%[/bold]")
    return {"hellaswag_accuracy": accuracy, "hellaswag_correct": correct, "hellaswag_total": total}


# ---------------------------------------------------------------------------
# Reporte final
# ---------------------------------------------------------------------------

def print_report(results: dict, model_path: str):
    table = Table(title=f"Resultados de evaluación — {Path(model_path).name}")
    table.add_column("Benchmark",   style="cyan",  min_width=14)
    table.add_column("Correcto",    justify="right")
    table.add_column("Total",       justify="right")
    table.add_column("Accuracy",    justify="right", style="bold green")
    table.add_column("Referencia",  style="dim")

    references = {
        "MMLU":      "Mistral 7B base: ~64%",
        "GSM8K":     "Mistral 7B base: ~52%",
        "HellaSwag": "Mistral 7B base: ~81%",
    }

    for benchmark, ref in references.items():
        key_acc = f"{benchmark.lower()}_accuracy"
        key_cor = f"{benchmark.lower()}_correct"
        key_tot = f"{benchmark.lower()}_total"

        if key_acc in results:
            acc = results[key_acc]
            cor = results.get(key_cor, "?")
            tot = results.get(key_tot, "?")
            table.add_row(benchmark, str(cor), str(tot), f"{acc*100:.1f}%", ref)

    console.print(table)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",      default=None)
    p.add_argument("--config",     default="config.yaml")
    p.add_argument("--benchmark",  nargs="+",  default=["mmlu", "gsm8k", "hellaswag"])
    p.add_argument("--samples",    type=int,   default=100)
    p.add_argument("--output",     default="./outputs/eval_results.json")
    return p.parse_args()


if __name__ == "__main__":
    args   = parse_args()
    random.seed(42)

    with open(args.config) as f:
        config = yaml.safe_load(f)

    model_path = args.model or Path(config["training"]["output_dir"]) / "final"
    base_model = config["model"]["base_model"]

    model, tokenizer = load_eval_model(str(model_path), base_model)
    results = {}

    if "mmlu"      in args.benchmark: results.update(eval_mmlu(model, tokenizer, args.samples))
    if "gsm8k"     in args.benchmark: results.update(eval_gsm8k(model, tokenizer, args.samples))
    if "hellaswag" in args.benchmark: results.update(eval_hellaswag(model, tokenizer, args.samples))

    print_report(results, str(model_path))

    # Guardar JSON
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    console.print(f"\nResultados guardados en {out_path}")
