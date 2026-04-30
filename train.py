"""
train.py — Mini Mythos
Fine-tuning de Mistral 7B con QLoRA sobre RTX 5060 (8 GB VRAM).

Uso:
    python train.py
    python train.py --config config.yaml
    python train.py --resume ./outputs/mini_mythos/checkpoint-400
"""

import argparse
import logging
import os
from pathlib import Path

import torch
import yaml
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from rich.console import Console
from rich.panel import Panel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    set_seed,
)
from trl import SFTTrainer

console = Console()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Verificación de hardware
# ---------------------------------------------------------------------------

def check_hardware():
    """Verifica que el entorno es compatible con el entrenamiento."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA no disponible. Necesitás una GPU NVIDIA con CUDA 12.1+."
        )

    device     = torch.cuda.get_device_name(0)
    vram_gb    = torch.cuda.get_device_properties(0).total_memory / 1e9
    cuda_ver   = torch.version.cuda

    console.print(Panel(
        f"[bold green]GPU:[/bold green] {device}\n"
        f"[bold green]VRAM:[/bold green] {vram_gb:.1f} GB\n"
        f"[bold green]CUDA:[/bold green] {cuda_ver}\n"
        f"[bold green]PyTorch:[/bold green] {torch.__version__}",
        title="Hardware detectado",
        border_style="green",
    ))

    if vram_gb < 7:
        log.warning(f"Solo {vram_gb:.1f} GB de VRAM. Podrías necesitar reducir max_seq_length a 2048.")

    return device, vram_gb


# ---------------------------------------------------------------------------
# Carga del modelo
# ---------------------------------------------------------------------------

def load_model_and_tokenizer(model_cfg: dict, quant_cfg: dict):
    """Carga el modelo base cuantizado y el tokenizador."""
    base_model = model_cfg["base_model"]
    console.print(f"\nCargando [bold]{base_model}[/bold] en 4-bit...")

    # Configuración de cuantización NF4
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=quant_cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=quant_cfg.get("bnb_4bit_use_double_quant", True),
    )

    # Determinar si usar Flash Attention 2
    attn_impl = "flash_attention_2" if model_cfg.get("use_flash_attention", True) else "eager"
    try:
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=model_cfg.get("trust_remote_code", False),
            attn_implementation=attn_impl,
            torch_dtype=torch.bfloat16,
        )
        console.print("[green]Flash Attention 2 activado[/green]")
    except Exception as e:
        log.warning(f"Flash Attention no disponible ({e}), usando implementación estándar.")
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=model_cfg.get("trust_remote_code", False),
            torch_dtype=torch.bfloat16,
        )

    # Preparar modelo para entrenamiento en kbit
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},  # más estable
    )
    model.config.use_cache = False  # incompatible con gradient checkpointing

    # Tokenizador
    tokenizer = AutoTokenizer.from_pretrained(
        base_model,
        trust_remote_code=model_cfg.get("trust_remote_code", False),
    )
    tokenizer.pad_token     = tokenizer.eos_token
    tokenizer.padding_side  = "right"  # evita overflow en attention

    # Reporte de memoria
    used_vram = torch.cuda.memory_allocated() / 1e9
    console.print(f"[green]Modelo cargado. VRAM usada: {used_vram:.2f} GB[/green]")

    return model, tokenizer


# ---------------------------------------------------------------------------
# Configuración de LoRA
# ---------------------------------------------------------------------------

def setup_lora(model, lora_cfg: dict):
    """Aplica LoRA al modelo y reporta parámetros entrenables."""
    lora_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        target_modules=lora_cfg["target_modules"],
        bias=lora_cfg.get("bias", "none"),
        task_type=lora_cfg.get("task_type", "CAUSAL_LM"),
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    total, trainable = 0, 0
    for _, p in model.named_parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()

    console.print(
        f"[cyan]Parámetros totales:[/cyan] {total/1e9:.2f}B | "
        f"[cyan]Entrenables (LoRA):[/cyan] {trainable/1e6:.1f}M "
        f"({100*trainable/total:.2f}%)"
    )

    return model


# ---------------------------------------------------------------------------
# Entrenamiento
# ---------------------------------------------------------------------------

def train(config: dict, resume_from: str = None):
    """Pipeline completo de entrenamiento."""
    set_seed(42)

    # Hardware check
    check_hardware()

    # Cargar modelo y tokenizador
    model, tokenizer = load_model_and_tokenizer(
        config["model"],
        config["quantization"],
    )

    # Aplicar LoRA
    model = setup_lora(model, config["lora"])

    # Cargar dataset
    data_path = Path(config["dataset"]["processed_path"])
    train_ds  = load_from_disk(str(data_path / "train"))
    val_ds    = load_from_disk(str(data_path / "val"))
    console.print(f"\nDataset cargado: {len(train_ds):,} train | {len(val_ds):,} val")

    # TrainingArguments
    train_cfg = config["training"]
    training_args = TrainingArguments(
        output_dir=train_cfg["output_dir"],
        num_train_epochs=train_cfg["num_train_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        optim=train_cfg["optim"],
        save_steps=train_cfg["save_steps"],
        logging_steps=train_cfg["logging_steps"],
        eval_steps=train_cfg.get("eval_steps", 200),
        evaluation_strategy=train_cfg.get("evaluation_strategy", "steps"),
        save_total_limit=train_cfg.get("save_total_limit", 3),
        load_best_model_at_end=train_cfg.get("load_best_model_at_end", True),
        learning_rate=train_cfg["learning_rate"],
        weight_decay=train_cfg.get("weight_decay", 0.001),
        fp16=train_cfg.get("fp16", False),
        bf16=train_cfg.get("bf16", True),
        max_grad_norm=train_cfg["max_grad_norm"],
        warmup_ratio=train_cfg["warmup_ratio"],
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        group_by_length=train_cfg.get("group_by_length", True),
        report_to=train_cfg.get("report_to", "wandb"),
        run_name=train_cfg.get("run_name", "mini-mythos"),
        dataloader_num_workers=train_cfg.get("dataloader_num_workers", 4),
        gradient_checkpointing=train_cfg.get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
    )

    # SFT Trainer
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        peft_config=None,           # LoRA ya aplicado antes
        dataset_text_field="text",
        max_seq_length=config["dataset"].get("max_seq_length", 4096),
        args=training_args,
    )

    # Callback para loggear VRAM en cada paso
    class VRAMCallback:
        def on_log(self, args, state, control, logs=None, **kwargs):
            used = torch.cuda.memory_allocated() / 1e9
            peak = torch.cuda.max_memory_allocated() / 1e9
            if logs is not None:
                logs["vram_used_gb"]  = round(used, 2)
                logs["vram_peak_gb"]  = round(peak, 2)

    trainer.add_callback(VRAMCallback())

    # Entrenar
    console.print("\n[bold green]Iniciando entrenamiento...[/bold green]\n")
    trainer.train(resume_from_checkpoint=resume_from)

    # Guardar modelo final
    final_path = Path(train_cfg["output_dir"]) / "final"
    trainer.save_model(str(final_path))
    tokenizer.save_pretrained(str(final_path))
    console.print(f"\n[bold green]Modelo guardado en {final_path}[/bold green]")

    return trainer


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Entrenamiento de Mini Mythos con QLoRA")
    p.add_argument("--config",   default="config.yaml", help="Config YAML")
    p.add_argument("--resume",   default=None,          help="Checkpoint para resumir")
    p.add_argument("--no-wandb", action="store_true",   help="Desactivar wandb")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.no_wandb:
        os.environ["WANDB_DISABLED"] = "true"
    else:
        import wandb
        wandb.init(project="mini-mythos")

    with open(args.config) as f:
        config = yaml.safe_load(f)

    train(config, resume_from=args.resume)
