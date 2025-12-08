import json
import os
from typing import Dict, Iterable, List, Optional

import torch

try:
    import open_clip
except ImportError as exc:  # pragma: no cover - handled at runtime
    open_clip = None


def _cfg_get(cfg, key, default=None):
    """Robust getter that works for dict / Config / namespace objects."""
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    if hasattr(cfg, "get"):
        try:
            return cfg.get(key, default)
        except TypeError:
            pass
    if hasattr(cfg, key):
        return getattr(cfg, key)
    return default


def _normalize_key(name: str) -> str:
    return "".join(name.lower().split())


def _resolve_path(path: Optional[str], base_dir: Optional[str]) -> Optional[str]:
    if not path:
        return None
    if os.path.isabs(path):
        return path
    if base_dir:
        candidate = os.path.join(base_dir, path)
        if os.path.exists(candidate):
            return candidate
    return path


class PromptBank:
    """Container for pre-computed text embeddings."""

    def __init__(self, embedding_map: Dict[str, torch.Tensor], default_embedding: torch.Tensor):
        self._embedding_map = embedding_map
        self._default_embedding = default_embedding
        self.embedding_dim = int(default_embedding.shape[-1])
        self._zero_embedding = torch.zeros_like(default_embedding)

    def get(self, key: str) -> torch.Tensor:
        return self._embedding_map.get(_normalize_key(key), self._default_embedding)

    def default(self) -> torch.Tensor:
        return self._default_embedding

    def dropout_embedding(self) -> torch.Tensor:
        return self._zero_embedding


def _build_default_prompts(cat_names: Iterable[str], language: str) -> Dict[str, str]:
    prompts = {}
    if language.lower().startswith("zh"):
        template = "一个放在桌面上的{}"
    else:
        template = "a photo of a {} on a tabletop"
    for name in cat_names:
        prompts[name] = template.format(name.replace("_", " "))
    return prompts


def _load_prompt_overrides(path: Optional[str]) -> Dict[str, str]:
    if not path:
        return {}
    if not os.path.exists(path):
        raise FileNotFoundError(f"Prompt override file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        overrides = json.load(f)
    return {str(k): str(v) for k, v in overrides.items()}


def _load_text_encoder(text_cfg, base_dir):
    model_name = _cfg_get(text_cfg, "clip_model", "ViT-H-14")
    pretrained = _cfg_get(text_cfg, "pretrained", "laion2b_s32b_b79k")
    device = _cfg_get(text_cfg, "device", "cuda" if torch.cuda.is_available() else "cpu")
    local_ckpt = _resolve_path(_cfg_get(text_cfg, "local_pretrained_path", None), base_dir)
    local_ckpt = local_ckpt if local_ckpt and os.path.exists(local_ckpt) else None

    if local_ckpt:
        print(f"[TextPrompt] Loading local CLIP checkpoint from {local_ckpt}")
        model = open_clip.create_model(model_name, pretrained=None)
        state = torch.load(local_ckpt, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            print(f"[TextPrompt] Warning: missing keys when loading CLIP: {missing}")
        if unexpected:
            print(f"[TextPrompt] Warning: unexpected keys when loading CLIP: {unexpected}")
        tokenizer = open_clip.get_tokenizer(model_name)
    else:
        model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        tokenizer = open_clip.get_tokenizer(model_name)
    model = model.to(device)
    model.eval()
    return model, tokenizer, device


def _encode_prompts(prompts: Dict[str, str], text_cfg, base_dir) -> Dict[str, torch.Tensor]:
    if open_clip is None:
        raise ImportError(
            "open_clip_torch is required for text prompts. "
            "Install via `pip install open_clip_torch`."
        )
    model, tokenizer, device = _load_text_encoder(text_cfg, base_dir)

    prompt_items: List[str] = list(prompts.keys())
    tokenized = tokenizer(list(prompts.values()))
    with torch.no_grad():
        text_features = model.encode_text(tokenized.to(device))
        text_features = text_features / text_features.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    embeddings: Dict[str, torch.Tensor] = {}
    for idx, key in enumerate(prompt_items):
        embeddings[key] = text_features[idx : idx + 1].cpu()

    model.to("cpu")
    if "cuda" in str(device):
        torch.cuda.empty_cache()
    return embeddings


def create_prompt_bank(
    cat_names: Iterable[str],
    text_cfg,
    *,
    base_dir: Optional[str] = None,
) -> Optional[PromptBank]:
    cfg_enabled = _cfg_get(text_cfg, "enable", False)
    if not cfg_enabled:
        return None

    language = _cfg_get(text_cfg, "prompt_language", "en")
    prompts = _build_default_prompts(cat_names, language)

    overrides_path = _resolve_path(_cfg_get(text_cfg, "prompt_overrides", None), base_dir)
    if overrides_path:
        prompts.update(_load_prompt_overrides(overrides_path))

    default_prompt = _cfg_get(text_cfg, "default_prompt", "an unknown tabletop object")
    prompt_map = {**prompts, "__default__": default_prompt}

    embeddings = _encode_prompts(prompt_map, text_cfg, base_dir)
    default_embedding = embeddings.pop("__default__")
    normalized_embeddings = {
        _normalize_key(name): tensor.squeeze(0) for name, tensor in embeddings.items()
    }
    prompt_bank = PromptBank(normalized_embeddings, default_embedding.squeeze(0))

    expected_dim = _cfg_get(text_cfg, "embedding_dim", None)
    if expected_dim is not None and expected_dim != prompt_bank.embedding_dim:
        raise ValueError(
            f"Configured embedding_dim={expected_dim}, "
            f"but CLIP produced dim={prompt_bank.embedding_dim}."
        )
    return prompt_bank


__all__ = [
    "PromptBank",
    "create_prompt_bank",
    "_cfg_get",
]

