"""Thin wrapper around a frozen Hugging Face causal LM.

Provides
  * batched chat generation (left padding, length-sorted batches) with optional
    steering hooks active during generation;
  * teacher-forced extraction of residual-stream activations averaged over the
    assistant-response tokens only (prompt/system/padding tokens excluded).

Layer convention: "layer l" means the residual stream at the *output* of decoder
block l (0-indexed), captured with forward hooks on ``model.model.layers[l]``.
The same modules are used for steering, so extraction and intervention sites match.
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Callable, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def pick_device(pref: str = "auto") -> str:
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class GenConfig:
    max_new_tokens: int = 160
    do_sample: bool = False
    temperature: float = 0.7
    top_p: float = 0.95
    seed: int = 0
    batch_size: int = 16


class HFModel:
    def __init__(self, model_id: str, dtype: str = "bf16", device: str = "auto",
                 revision: str | None = None):
        self.model_id = model_id
        self.device = pick_device(device)
        self.dtype_name = dtype
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, dtype=DTYPES[dtype]
        ).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.revision = getattr(self.model.config, "_commit_hash", None) or revision or "unknown"

    # ------------------------------------------------------------------ info
    @property
    def layers(self) -> torch.nn.ModuleList:
        return self.model.model.layers

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    @property
    def d_model(self) -> int:
        return self.model.config.hidden_size

    def info(self) -> dict:
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "dtype": self.dtype_name,
            "device": self.device,
            "n_layers": self.n_layers,
            "d_model": self.d_model,
        }

    # ------------------------------------------------------------- formatting
    def prompt_text(self, messages: list[dict]) -> str:
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    # ------------------------------------------------------------- generation
    @torch.no_grad()
    def generate(
        self,
        conversations: Sequence[list[dict]],
        gen: GenConfig | None = None,
        hook_factory: Callable[[], contextlib.AbstractContextManager] | None = None,
        progress: bool = False,
        on_batch: Callable[[list[int], list[str]], None] | None = None,
        prefills: Sequence[str] | None = None,
    ) -> list[str]:
        """Generate one reply per conversation. ``hook_factory`` returns a context
        manager that installs steering hooks; it is entered freshly for every batch
        so hooks are always removed even if generation raises. ``on_batch(indices, texts)``
        is called after every batch (used to persist partial results)."""
        gen = gen or GenConfig()
        texts = [self.prompt_text(c) for c in conversations]
        if prefills is not None:  # force the start of the assistant turn; returned text includes it
            texts = [t + p for t, p in zip(texts, prefills)]
        lengths = [len(self.tokenizer(t, add_special_tokens=False).input_ids) for t in texts]
        order = sorted(range(len(texts)), key=lambda i: -lengths[i])
        outputs: list[str | None] = [None] * len(texts)
        n_batches = math.ceil(len(texts) / gen.batch_size)
        for b in range(n_batches):
            idx = order[b * gen.batch_size:(b + 1) * gen.batch_size]
            batch = self.tokenizer([texts[i] for i in idx], return_tensors="pt",
                                   padding=True, add_special_tokens=False).to(self.device)
            kwargs = dict(
                max_new_tokens=gen.max_new_tokens,
                do_sample=gen.do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            if gen.do_sample:
                kwargs.update(temperature=gen.temperature, top_p=gen.top_p)
                torch.manual_seed(gen.seed + b)
            else:
                kwargs.update(temperature=None, top_p=None, top_k=None)
            ctx = hook_factory() if hook_factory else contextlib.nullcontext()
            with ctx:
                out = self.model.generate(**batch, **kwargs)
            new = out[:, batch.input_ids.shape[1]:]
            dec = self.tokenizer.batch_decode(new, skip_special_tokens=True)
            for i, t in zip(idx, dec):
                outputs[i] = ((prefills[i] if prefills is not None else "") + t).strip()
            if on_batch is not None:
                on_batch(idx, [outputs[i] for i in idx])
            del out, new, batch
            if self.device == "mps":
                torch.mps.empty_cache()
            if progress:
                print(f"  gen batch {b + 1}/{n_batches}", flush=True)
        return outputs  # type: ignore[return-value]

    # ------------------------------------------------------------ activations
    @torch.no_grad()
    def response_activations(
        self,
        conversations: Sequence[list[dict]],
        responses: Sequence[str],
        batch_size: int = 8,
        layers: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Mean residual activation over response tokens, for every layer.

        Returns float32 tensor [N, n_layers_selected, d_model]. The conversation
        (system+user) is given as context but its positions are excluded from the
        average, as is padding. The response is tokenized separately and appended to
        the prompt ids, mirroring how generated tokens are appended at inference.
        """
        layers = list(range(self.n_layers)) if layers is None else list(layers)
        tok = self.tokenizer
        seqs, resp_starts = [], []
        for conv, resp in zip(conversations, responses):
            p_ids = tok(self.prompt_text(conv), add_special_tokens=False).input_ids
            r_ids = tok(resp, add_special_tokens=False).input_ids
            if len(r_ids) == 0:
                r_ids = tok(" ", add_special_tokens=False).input_ids
            seqs.append(p_ids + r_ids)
            resp_starts.append(len(p_ids))
        N = len(seqs)
        out = torch.zeros(N, len(layers), self.d_model, dtype=torch.float32)
        order = sorted(range(N), key=lambda i: -len(seqs[i]))
        for b in range(0, N, batch_size):
            idx = order[b:b + batch_size]
            T = max(len(seqs[i]) for i in idx)
            ids = torch.full((len(idx), T), tok.pad_token_id, dtype=torch.long)
            attn = torch.zeros((len(idx), T), dtype=torch.long)
            rmask = torch.zeros((len(idx), T), dtype=torch.float32)
            for j, i in enumerate(idx):  # right padding
                L = len(seqs[i])
                ids[j, :L] = torch.tensor(seqs[i])
                attn[j, :L] = 1
                rmask[j, resp_starts[i]:L] = 1.0
            rmask_d = rmask.to(self.device)
            denom = rmask_d.sum(1, keepdim=True).clamp(min=1.0)
            captured: dict[int, torch.Tensor] = {}

            def make_hook(li):
                def hook(_m, _inp, output):
                    h = output[0] if isinstance(output, tuple) else output
                    s = (h.float() * rmask_d.unsqueeze(-1)).sum(1) / denom
                    captured[li] = s.cpu()
                return hook

            handles = [self.layers[l].register_forward_hook(make_hook(l)) for l in layers]
            try:
                self.model(input_ids=ids.to(self.device), attention_mask=attn.to(self.device),
                           use_cache=False)
            finally:
                for h in handles:
                    h.remove()
            for k, l in enumerate(layers):
                out[idx, k] = captured[l]
        return out

    @torch.no_grad()
    def prompt_last_activations(self, conversations: Sequence[list[dict]], batch_size: int = 16) -> torch.Tensor:
        """Residual stream at the final prompt position (the generation-prompt token), all
        layers: float32 [N, n_layers, d]. Left padding makes index -1 the last real token."""
        texts = [self.prompt_text(c) for c in conversations]
        out = torch.zeros(len(texts), self.n_layers, self.d_model, dtype=torch.float32)
        for b in range(0, len(texts), batch_size):
            enc = self.tokenizer(texts[b:b + batch_size], return_tensors="pt", padding=True,
                                 add_special_tokens=False).to(self.device)
            cap = {}

            def make_hook(li):
                def hook(_m, _i, output):
                    h = output[0] if isinstance(output, tuple) else output
                    cap[li] = h[:, -1].float().cpu()
                return hook

            hs = [self.layers[l].register_forward_hook(make_hook(l)) for l in range(self.n_layers)]
            try:
                self.model(**enc, use_cache=False)
            finally:
                for h in hs:
                    h.remove()
            for l in range(self.n_layers):
                out[b:b + batch_size, l] = cap[l]
        return out

    @torch.no_grad()
    def residual_norms(self, conversations, responses, batch_size: int = 8) -> torch.Tensor:
        """Median per-token residual L2 norm on response tokens, per layer [n_layers].
        Used as the reference scale for steering magnitudes."""
        tok = self.tokenizer
        per_layer: dict[int, list[torch.Tensor]] = {l: [] for l in range(self.n_layers)}
        for b in range(0, len(conversations), batch_size):
            convs = conversations[b:b + batch_size]
            resps = responses[b:b + batch_size]
            for conv, resp in zip(convs, resps):
                p_ids = tok(self.prompt_text(conv), add_special_tokens=False).input_ids
                r_ids = tok(resp, add_special_tokens=False).input_ids
                ids = torch.tensor([p_ids + r_ids], device=self.device)
                start = len(p_ids)

                def make_hook(li):
                    def hook(_m, _inp, output):
                        h = output[0] if isinstance(output, tuple) else output
                        per_layer[li].append(h[0, start:].float().norm(dim=-1).cpu())
                    return hook

                handles = [self.layers[l].register_forward_hook(make_hook(l))
                           for l in range(self.n_layers)]
                try:
                    self.model(input_ids=ids, use_cache=False)
                finally:
                    for h in handles:
                        h.remove()
        return torch.tensor([torch.cat(per_layer[l]).median().item() for l in range(self.n_layers)])
