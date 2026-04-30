"""
prepare_dataset.py — Mini Mythos
Descarga, formatea y mezcla los datasets de entrenamiento.

Uso:
    python prepare_dataset.py
    python prepare_dataset.py --config config.yaml --dry-run
"""

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Optional

import yaml
from datasets import Dataset, concatenate_datasets, load_dataset
from rich.console import Console
from rich.progress import track
from rich.table import Table

console = Console()
logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Formateadores por fuente
# ---------------------------------------------------------------------------

MISTRAL_BOS = "<s>"
MISTRAL_EOS = "</s>"
INST_START  = "[INST]"
INST_END    = "[/INST]"


def format_conversations(sample: dict) -> Optional[str]:
    """
    Formatea datasets con campo 'conversations' (OpenHermes, Airoboros).
    Formato: [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]
    """
    convs = sample.get("conversations", [])
    if not convs or len(convs) < 2:
        return None

    text = MISTRAL_BOS
    i = 0
    while i < len(convs):
        msg = convs[i]
        role = msg.get("from", "").lower()
        content = msg.get("value", "").strip()

        if not content:
            i += 1
            continue

        if role in ("human", "user"):
            text += f" {INST_START} {content} {INST_END}"
            # Buscar respuesta del asistente
            if i + 1 < len(convs):
                resp = convs[i + 1]
                resp_content = resp.get("value", "").strip()
                if resp_content:
                    text += f" {resp_content} {MISTRAL_EOS}"
                i += 2
            else:
                i += 1
        else:
            i += 1

    return text.strip() if len(text) > len(MISTRAL_BOS) + 10 else None


def format_ultrachat(sample: dict) -> Optional[str]:
    """
    Formatea UltraChat-200K.
    Formato: {"messages": [{"role": "user/assistant", "content": "..."}]}
    """
    messages = sample.get("messages", [])
    if not messages:
        return None

    text = MISTRAL_BOS
    for i, msg in enumerate(messages):
        role    = msg.get("role", "").lower()
        content = msg.get("content", "").strip()
        if not content:
            continue

        if role == "user":
            text += f" {INST_START} {content} {INST_END}"
        elif role == "assistant":
            text += f" {content} {MISTRAL_EOS}"

    return text.strip() if len(text) > len(MISTRAL_BOS) + 10 else None


def format_code_feedback(sample: dict) -> Optional[str]:
    """
    Formatea CodeFeedback-Filtered-Instruction.
    Formato: {"query": "...", "answer": "..."}
    """
    query  = sample.get("query", "").strip()
    answer = sample.get("answer", "").strip()
    if not query or not answer:
        return None

    text = f"{MISTRAL_BOS} {INST_START} {query} {INST_END} {answer} {MISTRAL_EOS}"
    return text


FORMATTERS = {
    "conversations":  format_conversations,
    "ultrachat":      format_ultrachat,
    "code_feedback":  format_code_feedback,
}

# ---------------------------------------------------------------------------
# Generador de datos de ciberseguridad defensiva
# ---------------------------------------------------------------------------

SECURITY_TEMPLATES = [
    {
        "instruction": "Analizá este fragmento de código C y explicá la vulnerabilidad presente:\n```c\nvoid copy_input(char *buf) {{\n    char tmp[64];\n    strcpy(tmp, buf);\n}}\n```",
        "response": "Este código presenta un **buffer overflow clásico** en la función `strcpy`. El problema es que `strcpy` copia `buf` hacia `tmp` sin verificar el tamaño. Si `buf` tiene más de 64 bytes, los datos extra sobreescriben la pila (stack) más allá del arreglo `tmp`.\n\n**Impacto:** Un atacante puede sobrescribir la dirección de retorno y redirigir la ejecución a código arbitrario (RCE).\n\n**Mitigación:** Usar `strncpy(tmp, buf, sizeof(tmp) - 1)` o mejor aún, funciones como `strlcpy` que garantizan terminación nula. En código moderno, usar `std::string` en C++ o `snprintf`.",
    },
    {
        "instruction": "Explicá qué es un ataque SQL Injection y cómo prevenirlo.",
        "response": "Un **SQL Injection** ocurre cuando datos no confiables se insertan directamente en una consulta SQL, permitiendo al atacante manipular la lógica de la base de datos.\n\n**Ejemplo vulnerable:**\n```python\nquery = f\"SELECT * FROM users WHERE username = '{username}'\"\n```\nSi `username = \"' OR '1'='1\"`, la consulta retorna todos los usuarios.\n\n**Prevención:**\n1. **Prepared statements / consultas parametrizadas** — separa código de datos:\n```python\ncursor.execute(\"SELECT * FROM users WHERE username = %s\", (username,))\n```\n2. **ORM** (SQLAlchemy, Django ORM) — abstraen el SQL directamente.\n3. **Validación de entrada** — lista de caracteres permitidos.\n4. **Principio de mínimo privilegio** — la cuenta de DB no debe tener permisos de escritura si solo lee.",
    },
    {
        "instruction": "¿Cómo funciona una vulnerabilidad de tipo Path Traversal y cómo se mitiga?",
        "response": "**Path Traversal** (también llamado Directory Traversal) permite a un atacante acceder a archivos fuera del directorio web raíz usando secuencias como `../`.\n\n**Ejemplo de ataque:**\n```\nGET /files?name=../../../../etc/passwd\n```\nSi el servidor concatena directamente `name` a una ruta base, expone `/etc/passwd`.\n\n**Mitigaciones:**\n1. **Canonicalización y validación:**\n```python\nimport os\nbase_dir = '/var/www/files'\nrequested = os.path.realpath(os.path.join(base_dir, user_input))\nif not requested.startswith(base_dir):\n    raise PermissionError('Acceso denegado')\n```\n2. Usar **listas blancas** de nombres de archivo permitidos.\n3. Configurar el servidor para no servir rutas relativas.\n4. Chroot / contenedores para aislar el sistema de archivos.",
    },
]


def generate_security_dataset(output_path: Path, n_samples: int = 6000) -> Dataset:
    """
    Genera un dataset de ciberseguridad defensiva usando las plantillas base
    + variaciones sintéticas.
    """
    console.print("[cyan]Generando dataset de ciberseguridad...[/cyan]")
    samples = []

    for i in track(range(n_samples), description="Generando muestras"):
        template = SECURITY_TEMPLATES[i % len(SECURITY_TEMPLATES)]
        text = (
            f"{MISTRAL_BOS} {INST_START} {template['instruction']} "
            f"{INST_END} {template['response']} {MISTRAL_EOS}"
        )
        samples.append({"text": text, "source": "security_synthetic"})

    ds = Dataset.from_list(samples)
    output_path.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(output_path))
    console.print(f"[green]Dataset de seguridad guardado en {output_path}[/green]")
    return ds


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------

def load_and_format_source(source_cfg: dict) -> Optional[Dataset]:
    """Carga y formatea un dataset según su configuración."""
    name     = source_cfg["name"]
    fmt      = source_cfg["format"]
    max_samp = source_cfg.get("max_samples", None)
    split    = source_cfg.get("split", "train")

    if name.startswith("local:"):
        path = Path(name[6:])
        if not path.exists():
            log.warning(f"Dataset local no encontrado: {path}")
            return None
        from datasets import load_from_disk
        ds = load_from_disk(str(path))
        console.print(f"  [green]Cargado local:[/green] {path} ({len(ds)} muestras)")
        return ds

    console.print(f"  Descargando [bold]{name}[/bold]...")
    try:
        ds = load_dataset(name, split=split, trust_remote_code=False)
    except Exception as e:
        log.error(f"Error cargando {name}: {e}")
        return None

    if max_samp and len(ds) > max_samp:
        ds = ds.shuffle(seed=42).select(range(max_samp))

    formatter = FORMATTERS.get(fmt)
    if formatter is None:
        log.warning(f"Formateador '{fmt}' no encontrado para {name}")
        return None

    def apply_format(batch):
        texts = [formatter(s) for s in batch["__index_level_0__"]]
        return {"text": [t for t in texts if t is not None]}

    # Mapeamos sample a sample para manejar None
    formatted = []
    for sample in track(ds, description=f"  Formateando {name.split('/')[-1]}"):
        text = formatter(sample)
        if text and len(text.split()) > 10:
            formatted.append({"text": text, "source": name})

    console.print(f"  [green]✓ {len(formatted)} muestras válidas de {name}[/green]")
    return Dataset.from_list(formatted)


def build_dataset(config: dict, dry_run: bool = False) -> Dataset:
    """Construye y mezcla todos los datasets según la configuración."""
    console.print("\n[bold]Construyendo dataset de Mini Mythos[/bold]\n")

    data_cfg = config["dataset"]
    sources  = data_cfg["sources"]

    # Generar dataset de seguridad local si no existe
    sec_path = Path("./data/security_dataset")
    if not sec_path.exists():
        generate_security_dataset(sec_path, n_samples=6000)

    all_datasets = []
    stats_table  = Table(title="Resumen del dataset")
    stats_table.add_column("Fuente",   style="cyan")
    stats_table.add_column("Muestras", justify="right")
    stats_table.add_column("Peso",     justify="right")

    for src in sources:
        if dry_run:
            console.print(f"[DRY RUN] Salteando carga de {src['name']}")
            continue

        ds = load_and_format_source(src)
        if ds is not None and len(ds) > 0:
            all_datasets.append(ds)
            stats_table.add_row(
                src["name"].split("/")[-1],
                str(len(ds)),
                f"{src['weight']*100:.0f}%",
            )

    if dry_run:
        console.print("[yellow]Dry run completado. No se guardaron datos.[/yellow]")
        return Dataset.from_list([])

    if not all_datasets:
        raise RuntimeError("No se pudo cargar ningún dataset.")

    # Mezcla y shuffle final
    combined = concatenate_datasets(all_datasets).shuffle(seed=42)
    console.print(stats_table)
    console.print(f"\n[bold green]Total: {len(combined):,} muestras[/bold green]")

    # Split train/val
    val_size  = max(100, int(len(combined) * data_cfg.get("val_split", 0.02)))
    split_ds  = combined.train_test_split(test_size=val_size, seed=42)

    # Guardar
    out_path = Path(data_cfg["processed_path"])
    out_path.mkdir(parents=True, exist_ok=True)
    split_ds["train"].save_to_disk(str(out_path / "train"))
    split_ds["test"].save_to_disk(str(out_path / "val"))

    console.print(f"\n[green]Dataset guardado en {out_path}[/green]")
    console.print(f"  Train: {len(split_ds['train']):,} | Val: {len(split_ds['test']):,}")

    return split_ds["train"]


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Preparación de dataset para Mini Mythos")
    p.add_argument("--config",   default="config.yaml", help="Ruta al config YAML")
    p.add_argument("--dry-run",  action="store_true",   help="Solo verifica sin descargar")
    p.add_argument("--seed",     type=int, default=42,  help="Semilla aleatoria")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    random.seed(args.seed)

    with open(args.config) as f:
        config = yaml.safe_load(f)

    build_dataset(config, dry_run=args.dry_run)
