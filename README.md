# Mini Mythos

LLM personalizado basado en Mistral 7B + QLoRA, inspirado en las capacidades de Claude Mythos.
Diseñado para correr en una **RTX 5060 (8 GB VRAM)**.

---

## Qué es

Mini Mythos es un proyecto de fine-tuning que replica las capacidades clave de Claude Mythos a escala accesible:

- **Razonamiento avanzado** — entrenado en OpenHermes-2.5 y Airoboros
- **Ciberseguridad defensiva** — análisis de vulnerabilidades, CTF-style reasoning
- **Código** — generación y debugging con CodeFeedback
- **Bajas alucinaciones** — cuantización NF4 + dataset de alta calidad

---

## Estructura del proyecto

```
mini_mythos/
├── requirements.txt      ← dependencias
├── config.yaml           ← configuración completa
├── prepare_dataset.py    ← descarga y mezcla datasets
├── train.py              ← entrenamiento con QLoRA
├── inference.py          ← servidor Gradio + API REST
├── eval.py               ← evaluación en benchmarks
├── data/                 ← datasets procesados (generado)
└── outputs/              ← checkpoints y modelos (generado)
```

---

## Instalación

```bash
# Clonar / crear directorio
mkdir mini_mythos && cd mini_mythos

# Instalar dependencias
pip install -r requirements.txt

# Flash Attention 2 (opcional pero recomendado, ahorra ~20% VRAM)
pip install flash-attn --no-build-isolation

# Verificar GPU
python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory/1e9, 'GB')"
```

---

## Paso 1 — Preparar el dataset

```bash
python prepare_dataset.py
```

Descarga ~110K muestras de:

| Dataset                      | Capacidad        | Peso |
|------------------------------|------------------|------|
| teknium/OpenHermes-2.5       | Razonamiento     | 40%  |
| HuggingFaceH4/ultrachat_200k | Instrucción      | 25%  |
| jondurbin/airoboros-3.2      | Razonamiento complejo | 20% |
| m-a-p/CodeFeedback           | Código           | 10%  |
| Local (generado)             | Ciberseguridad   |  5%  |

Tiempo estimado: **30-60 minutos** (descarga + procesamiento).

---

## Paso 2 — Entrenar

```bash
# Con wandb (recomendado para monitoreo)
wandb login
python train.py

# Sin wandb
python train.py --no-wandb

# Resumir desde un checkpoint
python train.py --resume ./outputs/mini_mythos/checkpoint-400
```

**Parámetros clave** (en `config.yaml`):

| Parámetro                   | Valor por defecto | Explicación                  |
|-----------------------------|-------------------|------------------------------|
| `per_device_train_batch_size` | 1               | Máximo seguro para 8 GB VRAM |
| `gradient_accumulation_steps` | 16              | Batch efectivo = 16          |
| `max_seq_length`              | 4096            | Reducir a 2048 si hay OOM    |
| `num_train_epochs`            | 3               | ~18-24 hs en RTX 5060        |
| `lora.r`                      | 32              | Aumentar a 64 si VRAM alcanza|

**Si te quedás sin VRAM (OOM):**

```yaml
# En config.yaml, reducir:
training:
  max_seq_length: 2048       # era 4096
  gradient_accumulation_steps: 32  # compensar batch efectivo
lora:
  r: 16                      # era 32
```

---

## Paso 3 — Inferencia

```bash
# Interfaz web Gradio en http://localhost:7860
python inference.py

# API REST en http://localhost:8000
python inference.py --api

# Mergear LoRA primero (modelo standalone, más rápido)
python inference.py --merge
```

**Ejemplo de uso de la API:**

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Analizá este código buscando vulnerabilidades", "max_new_tokens": 512}'
```

---

## Paso 4 — Evaluación

```bash
# Benchmarks completos
python eval.py

# Solo MMLU y GSM8K con 200 muestras (rápido)
python eval.py --benchmark mmlu gsm8k --samples 200
```

Resultados esperados post fine-tuning:

| Benchmark  | Mistral 7B base | Mini Mythos esperado |
|------------|-----------------|----------------------|
| MMLU       | ~64%            | 65-70%               |
| GSM8K      | ~52%            | 55-65%               |
| HellaSwag  | ~81%            | 80-83%               |

---

## Personalización avanzada

### Agregar tu propio dataset

```python
# En prepare_dataset.py, agregar un formateador:
def format_mi_dataset(sample: dict) -> Optional[str]:
    q = sample.get("pregunta", "")
    a = sample.get("respuesta", "")
    return f"<s>[INST] {q} [/INST] {a} </s>"

FORMATTERS["mi_formato"] = format_mi_dataset
```

Y en `config.yaml`:
```yaml
dataset:
  sources:
    - name: "local:./data/mi_dataset"
      format: "mi_formato"
      max_samples: 5000
      weight: 0.1
```

### Aumentar capacidad (si tenés más VRAM)

Para una RTX 3090/4090 (24 GB), podés usar rank 64 y batch size 2:
```yaml
lora:
  r: 64
  lora_alpha: 128
training:
  per_device_train_batch_size: 2
  gradient_accumulation_steps: 8
  max_seq_length: 8192
```

---

## Hardware recomendado

| Config        | GPU            | VRAM    | Tiempo/epoch |
|---------------|----------------|---------|--------------|
| Esta config   | RTX 5060       | 8 GB    | ~6-8 hs      |
| Mejorada      | RTX 4090       | 24 GB   | ~2-3 hs      |
| Óptima        | A100 40GB      | 40 GB   | ~45 min      |

---

## Licencia

Este proyecto es para uso educativo y de investigación.
El modelo base Mistral 7B tiene licencia Apache 2.0.
Los datasets tienen sus propias licencias — verificar antes de uso comercial.
