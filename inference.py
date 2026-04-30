"""
inference.py — Mini Mythos
Servidor de inferencia con FastAPI + interfaz Gradio.

Uso:
    python inference.py                        # modo Gradio (interfaz web)
    python inference.py --api                  # modo API REST en :8000
    python inference.py --merge                # mergear LoRA antes de inferir
    python inference.py --model ./outputs/mini_mythos/final
"""

import argparse
import logging
import time
from pathlib import Path
from typing import Generator, Optional

import torch
import yaml
from peft import PeftModel
from rich.console import Console
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextIteratorStreamer,
)
from threading import Thread

console = Console()
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Carga del modelo
# ---------------------------------------------------------------------------

class MiniMythos:
    """Wrapper del modelo Mini Mythos para inferencia."""

    def __init__(
        self,
        model_path: str,
        base_model:  str = "mistralai/Mistral-7B-Instruct-v0.3",
        load_in_4bit: bool = True,
        device: str = "auto",
    ):
        self.model_path = model_path
        self.base_model  = base_model
        self.device      = device

        console.print(f"Cargando Mini Mythos desde [bold]{model_path}[/bold]...")

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=load_in_4bit,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        ) if load_in_4bit else None

        # Intentar cargar como modelo mergeado primero
        merged_path = Path(model_path) / ".." / ".." / "mini_mythos_merged"
        if merged_path.exists():
            console.print("  Usando modelo mergeado (más rápido)")
            self.model = AutoModelForCausalLM.from_pretrained(
                str(merged_path),
                quantization_config=bnb_config,
                device_map=device,
                torch_dtype=torch.bfloat16,
            )
        else:
            # Cargar base + adaptadores LoRA
            console.print("  Cargando base + adaptadores LoRA...")
            self.model = AutoModelForCausalLM.from_pretrained(
                base_model,
                quantization_config=bnb_config,
                device_map=device,
                torch_dtype=torch.bfloat16,
            )
            self.model = PeftModel.from_pretrained(self.model, model_path)

        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model if not (Path(model_path) / "tokenizer_config.json").exists()
            else model_path
        )
        self.tokenizer.pad_token    = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"   # mejor para generación

        self.model.eval()
        vram_used = torch.cuda.memory_allocated() / 1e9
        console.print(f"[green]Modelo listo. VRAM: {vram_used:.1f} GB[/green]")

    def format_prompt(self, user_message: str, system: Optional[str] = None) -> str:
        """Aplica el template de instrucción de Mistral."""
        if system:
            prompt = f"<s>[INST] <<SYS>>\n{system}\n<</SYS>>\n\n{user_message} [/INST]"
        else:
            prompt = f"<s>[INST] {user_message} [/INST]"
        return prompt

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.1,
        system: Optional[str] = None,
    ) -> str:
        """Genera una respuesta completa."""
        formatted = self.format_prompt(prompt, system)
        inputs = self.tokenizer(formatted, return_tensors="pt").to("cuda")

        t0 = time.time()
        output = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            do_sample=temperature > 0,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        elapsed = time.time() - t0

        # Decodificar solo los tokens nuevos
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        response   = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        tokens_per_sec = len(new_tokens) / elapsed
        log.info(f"Generados {len(new_tokens)} tokens en {elapsed:.1f}s ({tokens_per_sec:.1f} tok/s)")

        return response.strip()

    def stream(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        system: Optional[str] = None,
    ) -> Generator[str, None, None]:
        """Genera respuesta en streaming (para Gradio)."""
        formatted = self.format_prompt(prompt, system)
        inputs    = self.tokenizer(formatted, return_tensors="pt").to("cuda")
        streamer  = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True
        )

        gen_kwargs = dict(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=temperature > 0,
            streamer=streamer,
            pad_token_id=self.tokenizer.eos_token_id,
        )

        thread = Thread(target=self.model.generate, kwargs=gen_kwargs)
        thread.start()

        for token in streamer:
            yield token

        thread.join()


# ---------------------------------------------------------------------------
# API REST (FastAPI)
# ---------------------------------------------------------------------------

def run_api(model: MiniMythos, host: str = "0.0.0.0", port: int = 8000):
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel
    import uvicorn

    app = FastAPI(title="Mini Mythos API", version="1.0")

    class GenerateRequest(BaseModel):
        prompt: str
        system: Optional[str] = None
        max_new_tokens: int = 512
        temperature: float = 0.7
        top_p: float = 0.9
        top_k: int = 50
        repetition_penalty: float = 1.1
        stream: bool = False

    @app.post("/generate")
    async def generate(req: GenerateRequest):
        if req.stream:
            def event_generator():
                for token in model.stream(
                    req.prompt, req.max_new_tokens, req.temperature, req.top_p, req.system
                ):
                    yield token
            return StreamingResponse(event_generator(), media_type="text/plain")

        response = model.generate(
            req.prompt, req.max_new_tokens, req.temperature,
            req.top_p, req.top_k, req.repetition_penalty, req.system
        )
        return {"response": response}

    @app.get("/health")
    async def health():
        vram = torch.cuda.memory_allocated() / 1e9
        return {"status": "ok", "vram_used_gb": round(vram, 2)}

    console.print(f"\n[bold green]API disponible en http://{host}:{port}[/bold green]")
    uvicorn.run(app, host=host, port=port)


# ---------------------------------------------------------------------------
# Interfaz Gradio
# ---------------------------------------------------------------------------

def run_gradio(model: MiniMythos):
    import gradio as gr

    SYSTEM_DEFAULT = (
        "Sos Mini Mythos, un asistente de IA avanzado especializado en razonamiento, "
        "código y ciberseguridad defensiva. Respondés en español de Argentina."
    )

    def chat_fn(message, history, system_prompt, temperature, max_tokens):
        response = ""
        for token in model.stream(
            message, max_new_tokens=max_tokens,
            temperature=temperature, system=system_prompt
        ):
            response += token
            yield response

    with gr.Blocks(title="Mini Mythos") as demo:
        gr.Markdown("## Mini Mythos\nTu LLM personalizado · Basado en Mistral 7B + QLoRA")

        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.ChatInterface(
                    fn=chat_fn,
                    additional_inputs=[
                        gr.Textbox(value=SYSTEM_DEFAULT, label="System prompt", lines=3),
                        gr.Slider(0.1, 1.5, value=0.7, step=0.05, label="Temperature"),
                        gr.Slider(64, 2048, value=512, step=64, label="Max tokens"),
                    ],
                    title="",
                    description="Hacé una pregunta o dale un task",
                    examples=[
                        ["Analizá este código Python y encontrá vulnerabilidades: import os; eval(input())"],
                        ["Explicá qué es un transformer en términos simples"],
                        ["Escribí un script para detectar puertos abiertos en una red local"],
                    ],
                )

    console.print("\n[bold green]Interfaz Gradio iniciando...[/bold green]")
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)


# ---------------------------------------------------------------------------
# Merge de pesos LoRA
# ---------------------------------------------------------------------------

def merge_lora_weights(lora_path: str, base_model: str, output_path: str):
    """Mergea los pesos LoRA en el modelo base y lo guarda."""
    console.print(f"Mergeando LoRA desde {lora_path}...")

    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="cpu",   # merge en CPU para no explotar VRAM
    )
    model = PeftModel.from_pretrained(base, lora_path)
    model = model.merge_and_unload()

    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.save_pretrained(str(out))

    console.print(f"[green]Modelo mergeado guardado en {out}[/green]")
    console.print(f"[dim]Tamaño: ~{sum(p.numel()*2 for p in model.parameters())/1e9:.1f} GB (bf16)[/dim]")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",   default=None,   help="Ruta al checkpoint final o mergeado")
    p.add_argument("--config",  default="config.yaml")
    p.add_argument("--api",     action="store_true", help="Lanzar API REST en lugar de Gradio")
    p.add_argument("--merge",   action="store_true", help="Mergear LoRA primero")
    p.add_argument("--host",    default="0.0.0.0")
    p.add_argument("--port",    type=int, default=8000)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    inf_cfg    = config.get("inference", {})
    base_model = config["model"]["base_model"]
    model_path = args.model or Path(config["training"]["output_dir"]) / "final"

    if args.merge:
        merged_out = inf_cfg.get("merged_model_path", "./outputs/mini_mythos_merged")
        merge_lora_weights(str(model_path), base_model, merged_out)
        model_path = merged_out

    mini_mythos = MiniMythos(
        model_path=str(model_path),
        base_model=base_model,
        load_in_4bit=True,
    )

    if args.api:
        run_api(mini_mythos, host=args.host, port=args.port)
    else:
        run_gradio(mini_mythos)
