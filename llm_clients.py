

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Union, Tuple

from huggingface_hub import InferenceClient
from transformers import AutoModelForCausalLM, AutoTokenizer, TextGenerationPipeline, BitsAndBytesConfig
import torch

# Compatibility shim: handle older torch builds where is_autocast_enabled takes no args.
if hasattr(torch, "is_autocast_enabled"):
    try:
        torch.is_autocast_enabled("cpu")  # type: ignore[arg-type]
    except TypeError:
        _orig_is_autocast_enabled = torch.is_autocast_enabled

        def _shim_is_autocast_enabled(device_type: str | None = None):
            return _orig_is_autocast_enabled()

        torch.is_autocast_enabled = _shim_is_autocast_enabled  # type: ignore[assignment]

class LLMClient(ABC):
    """Abstract base for all LLM clients."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate text from a prompt."""
        raise NotImplementedError


class HFClient(LLMClient):
    """HuggingFace Inference API client."""

    def __init__(self, model: str, api_token: str = "YOUR_KEY_HERE", max_new_tokens: int = 512, temperature: float = 0.2):
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.client = InferenceClient(model=model, token=api_token)

    def generate(self, prompt: str) -> str:
        generated = self.client.text_generation(
            prompt,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            return_full_text=False,
        )
        return generated or ""


MODEL_ALIASES: Dict[str, Tuple[str, str]] = {
    "llama-3.1-8b": ("local", "meta-llama/Llama-3.1-8B-Instruct"),
    "llama-3.3-70b": ("local", "meta-llama/Llama-3.3-70B-Instruct"),
    "qwen-1.5b": ("local", "Qwen/Qwen2.5-1.5B-Instruct"),
}


class LocalHFClient(LLMClient):
    """Local inference client using transformers for open-weight models."""

    def __init__(
        self,
        model: str,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ):
        self.model_name = model
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        token = os.environ.get("HUGGINGFACEHUB_API_TOKEN")
        use_cuda = torch.cuda.is_available()
        device_map = "auto" if use_cuda else None
        dtype = torch.float16 if use_cuda else torch.float32
        offload_folder = os.environ.get("OFFLOAD_FOLDER", "/app/offload_cache")
        quant_4bit = os.environ.get("LLM_4BIT", "1") == "1" and use_cuda

        # Patch missing set_submodule for older torch builds (needed by some models such as Qwen2).
        if not hasattr(torch.nn.Module, "set_submodule"):
            def set_submodule(self, target: str, module: torch.nn.Module) -> torch.nn.Module:
                if target is None or target == "":
                    raise ValueError("target must be a non-empty string")
                atoms = target.split(".")
                mod = self
                for item in atoms[:-1]:
                    mod = getattr(mod, item)
                setattr(mod, atoms[-1], module)
                return self
            torch.nn.Module.set_submodule = set_submodule  # type: ignore[attr-defined]

        self.tokenizer = AutoTokenizer.from_pretrained(model, token=token, trust_remote_code=True)
        quant_config = None
        if quant_4bit:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        self.model = AutoModelForCausalLM.from_pretrained(
            model,
            token=token,
            trust_remote_code=True,
            device_map=device_map,
            dtype=None if quant_config else dtype,
            quantization_config=quant_config,
            low_cpu_mem_usage=not use_cuda,
            offload_folder=offload_folder if not use_cuda else None,
        )
        # When loaded with accelerate/device_map, pipeline must not force device
        self.pipeline = TextGenerationPipeline(
            model=self.model,
            tokenizer=self.tokenizer,
        )

    def generate(self, prompt: str) -> str:
        torch.manual_seed(0)
        chat_prompt = prompt
        if hasattr(self.tokenizer, "apply_chat_template"):
            chat_prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        outputs = self.pipeline(
            chat_prompt,
            max_new_tokens=self.max_new_tokens,
            do_sample=self.temperature > 0,
            temperature=max(self.temperature, 1e-5),
            return_full_text=True,
        )
        text = outputs[0]["generated_text"]
        if text.startswith(chat_prompt):
            text = text[len(chat_prompt) :].lstrip()
        return text


def load_model(provider: str, model: str) -> LLMClient:
    """
    Factory for loading LLM clients.

    provider options: "gpt", "hf", "together", "claude"
    """

    # Allow shorthand aliases for the selected model set.
    alias = MODEL_ALIASES.get(model.lower())
    if alias:
        provider, model = alias

    provider = provider.lower()
    if provider == "local":
        return LocalHFClient(model=model)
    if provider == "hf":
        return HFClient(model=model)
    raise ValueError(f"Unknown provider: {provider}")


def _parse_json_safely(text: str) -> Union[Dict, List, None]:
    """Parse JSON from a model response, tolerating stray text."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                return None
    return None


def score_analogy_quality(llm: LLMClient, story_a: str, story_b: str) -> float:
    """
    Uses the model to output a 0–10 quality score for analogy aptness.
    """

    prompt = (
        "You are an expert judge of analogies. Rate the analogy quality between two stories from 0 to 10.\n"
        "Return only JSON: {\"quality\": <float>}.\n"
        f"Story A:\n{story_a}\n\nStory B:\n{story_b}"
    )
    response = llm.generate(prompt)
    parsed = _parse_json_safely(response) or {}
    try:
        return float(parsed.get("quality", 0.0))
    except (TypeError, ValueError):
        return 0.0


def extract_mapping(llm: LLMClient, story_a: str, story_b: str) -> Dict[str, List[str]]:
    """
    Returns a dictionary with mapped nouns, verbs, relations.
    """

    prompt = (
        "You are extracting analogy mappings between two stories. "
        "Identify mapped nouns, verbs, and relations as string pairs.\n"
        "Return JSON:\n"
        '{"mapped_nouns": ["source -> target", ...], "mapped_verbs": [...], "mapped_relations": [...]}.\n'
        f"Story A:\n{story_a}\n\nStory B:\n{story_b}"
    )
    response = llm.generate(prompt)
    parsed = _parse_json_safely(response) or {}
    return {
        "mapped_nouns": list(parsed.get("mapped_nouns", [])),
        "mapped_verbs": list(parsed.get("mapped_verbs", [])),
        "mapped_relations": list(parsed.get("mapped_relations", [])),
    }


def generate_inferences(llm: LLMClient, story_a: str, story_b: str) -> List[str]:
    """
    Returns a list of candidate inferences the model derives.
    """

    prompt = (
        "Derive plausible inferences that transfer from Story A to Story B based on their relational structure. "
        "Return JSON: {\"inferences\": [\"...\", \"...\"]}.\n"
        f"Story A:\n{story_a}\n\nStory B:\n{story_b}"
    )
    response = llm.generate(prompt)
    parsed = _parse_json_safely(response) or {}
    inferences = parsed.get("inferences", [])
    return list(inferences) if isinstance(inferences, list) else []


if __name__ == "__main__":
    # Example: use LLaMA-3-70B for primary analysis, GPT-4 anchor as reference.
    llm = load_model("hf", "llama-3-70b")
    score = score_analogy_quality(llm, "story A text", "story B text")
    print("Analogy quality score:", score)
