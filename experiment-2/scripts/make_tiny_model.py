"""Build a tiny random-weight Qwen2 model (real Qwen2.5 tokenizer/chat template) for CPU
end-to-end pipeline tests: python -m scripts.make_tiny_model  ->  results/tiny_model/"""
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from src.utils import REPO_ROOT

out = REPO_ROOT / "results" / "tiny_model"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                  tie_word_embeddings=True, eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"),
                  pad_token_id=tok.pad_token_id)
torch.manual_seed(0)
Qwen2ForCausalLM(cfg).to(torch.bfloat16).save_pretrained(out)
tok.save_pretrained(out)
print("saved", out)
