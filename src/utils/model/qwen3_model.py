"""
Qwen3-0.6B 解释器：显式重写 forward，暴露每层每头的注意力中间张量，
命名与项目现有 GPT-2 完全一致（block_{i}_attn_head_{j}_{attn,attn_scaled,
attn_masked,attn_softmax,attn_dropout}），以便前端可视化组件零改动复用。

权重来自 HuggingFace Qwen/Qwen3-0.6B（真实权重，bf16 原始，导出为 fp16）。
架构：28层 / 16查询头 / 8键值头(GQA) / head_dim=128 / hidden=1024 /
RMSNorm / RoPE(theta=1e6) / QK-Norm / SwiGLU / tied embeddings。

ONNX 输出顺序：
  for i in layers: for j in heads: [attn, attn_scaled, attn_masked, attn_softmax, attn_dropout]
  然后 linear_output（末位 logits [B,1,vocab]）, all_logits（全位置 [B,T,vocab]，供 infolens 页）
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(q, k, cos, sin):
    # q,k: [B, n_heads, T, head_dim]; cos,sin: [B, T, head_dim] -> unsqueeze to [B,1,T,head_dim]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_e = (q * cos) + (_rotate_half(q) * sin)
    k_e = (k * cos) + (_rotate_half(k) * sin)
    return q_e, k_e


def _repeat_kv(t, n_rep):
    B, n_kv, T, hd = t.shape
    if n_rep == 1:
        return t
    return t[:, :, None, :, :].expand(B, n_kv, n_rep, T, hd).reshape(B, n_kv * n_rep, T, hd)


class Qwen3Explainer(nn.Module):
    """包装 HF Qwen3ForCausalLM，复用其真实子层权重，显式计算并捕获中间张量。"""

    def __init__(self, hf_model):
        super().__init__()
        # 注意：不存储 self.hf，否则会把整个 HF 模型重复注册为子模块，拖累导出。
        self.config = hf_model.config
        m = hf_model.model  # Qwen3Model
        self.embed_tokens = m.embed_tokens
        self.layers = m.layers
        self.norm = m.norm
        self.lm_head = hf_model.lm_head

        self.n_layer = self.config.num_hidden_layers
        self.n_head = self.config.num_attention_heads
        self.n_kv_head = self.config.num_key_value_heads
        self.head_dim = getattr(self.config, "head_dim", None) or (
            self.config.hidden_size // self.n_head
        )
        assert self.n_head % self.n_kv_head == 0
        self.n_rep = self.n_head // self.n_kv_head
        self.rope_theta = getattr(self.config, "rope_theta", 1_000_000.0)

        # 自包含 RoPE inv_freq（default rope，attention_scaling=1.0），避免 HF 装饰器影响 ONNX 追踪
        inv_freq = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )  # [head_dim/2]
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    # ---- 输出名生成（与前端 data.ts targetTensors 一致）----
    def output_names(self):
        names = []
        for i in range(self.n_layer):
            for j in range(self.n_head):
                for s in (
                    "attn",
                    "attn_scaled",
                    "attn_masked",
                    "attn_softmax",
                    "attn_dropout",
                ):
                    names.append(f"block_{i}_attn_head_{j}_{s}")
        names.append("linear_output")
        names.append("all_logits")
        return names

    def _compute_rope(self, x, position_ids):
        # 复刻 Qwen3RotaryEmbedding.forward（fp32 计算，再转 x.dtype）
        inv_freq = self.inv_freq[None, :, None].float().to(x.device)  # [1, hd/2, 1]
        pos = position_ids[:, None, :].float()  # [1, 1, T]
        freqs = (inv_freq @ pos).transpose(1, 2)  # [1, T, hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [1, T, hd]
        cos = emb.cos()
        sin = emb.sin()
        return cos.to(x.dtype), sin.to(x.dtype)

    def forward(self, input_ids):
        B, T = input_ids.shape
        device = input_ids.device
        x = self.embed_tokens(input_ids)
        position_ids = torch.arange(T, device=device).unsqueeze(0)  # [1, T]
        cos, sin = self._compute_rope(x, position_ids)

        # 因果加法掩码 [1,1,T,T]：下三角(含对角)=0，上三角=-inf
        neg_inf = torch.finfo(x.dtype).min
        mask = torch.triu(
            torch.full((T, T), neg_inf, device=device, dtype=x.dtype), diagonal=1
        ).view(1, 1, T, T)

        outs = []
        for layer in self.layers:
            attn = layer.self_attn
            residual = x
            h = layer.input_layernorm(x)
            Bb, Tt, _ = h.shape
            q = attn.q_proj(h).view(Bb, Tt, self.n_head, self.head_dim).transpose(1, 2)
            k = attn.k_proj(h).view(Bb, Tt, self.n_kv_head, self.head_dim).transpose(1, 2)
            v = attn.v_proj(h).view(Bb, Tt, self.n_kv_head, self.head_dim).transpose(1, 2)
            q = attn.q_norm(q)
            k = attn.k_norm(k)
            q, k = _apply_rope(q, k, cos, sin)
            k_rep = _repeat_kv(k, self.n_rep)
            v_rep = _repeat_kv(v, self.n_rep)

            scaling = attn.scaling
            scores = torch.matmul(q, k_rep.transpose(2, 3))  # [B, n_head, T, T] 预缩放
            scores_scaled = scores * scaling
            scores_masked = scores_scaled + mask
            probs = F.softmax(scores_masked, dim=-1, dtype=torch.float32).to(x.dtype)
            probs_d = probs  # eval 模式 dropout 恒等

            for j in range(self.n_head):
                outs.append(scores[:, j])  # attn
                outs.append(scores_scaled[:, j])  # attn_scaled
                outs.append(scores_masked[:, j])  # attn_masked
                outs.append(probs[:, j])  # attn_softmax
                outs.append(probs_d[:, j])  # attn_dropout

            o = torch.matmul(probs, v_rep)  # [B, n_head, T, hd]
            o = o.transpose(1, 2).contiguous().view(Bb, Tt, -1)
            o = attn.o_proj(o)
            x = residual + o

            residual = x
            h2 = layer.post_attention_layernorm(x)
            x = residual + layer.mlp(h2)

        x = self.norm(x)
        linear_output = self.lm_head(x[:, -1:, :])  # [B, 1, vocab]
        all_logits = self.lm_head(x)  # [B, T, vocab]
        outs.append(linear_output)
        outs.append(all_logits)
        return tuple(outs)


# 修复0b：HF 权重目录统一在项目根 downloaded_models/（不随源码上传）
_DEFAULT_MODEL_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "downloaded_models", "Qwen3-0.6B"
)


def load_explainer(model_dir=_DEFAULT_MODEL_DIR, dtype=torch.float16):
    """加载 HF Qwen3ForCausalLM 真实权重并包装为解释器。"""
    from transformers import Qwen3ForCausalLM

    hf = Qwen3ForCausalLM.from_pretrained(model_dir, torch_dtype=dtype)
    hf.eval()
    return Qwen3Explainer(hf)


def verify(model_dir=_DEFAULT_MODEL_DIR, dtype=torch.float32):
    """对比解释器 linear_output 与 HF 原模型 logits，验证数值一致性。"""
    from transformers import Qwen3ForCausalLM

    torch.manual_seed(0)
    hf = Qwen3ForCausalLM.from_pretrained(model_dir, torch_dtype=dtype)
    hf.eval()
    explainer = Qwen3Explainer(hf)

    # 用 tokenizer 编码一句中文
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    text = "现役最强足球运动员是谁？"
    ids = tok.encode(text, return_tensors="pt")

    with torch.no_grad():
        hf_out = hf(ids).logits  # [1, T, vocab] 全位置
        expl_outs = explainer(ids)
        names = explainer.output_names()
        linear = expl_outs[names.index("linear_output")]  # [1,1,vocab]
        all_l = expl_outs[names.index("all_logits")]  # [1,T,vocab]

    last_hf = hf_out[:, -1, :].float()
    last_exp = linear[:, -1, :].float()
    max_diff = (last_hf - last_exp).abs().max().item()
    all_diff = (hf_out.float() - all_l.float()).abs().max().item()
    # argmax 一致性
    hf_top = last_hf.argmax(-1).item()
    exp_top = last_exp.argmax(-1).item()
    print(f"[verify] last-pos logits max abs diff = {max_diff:.6e}")
    print(f"[verify] all-pos  logits max abs diff = {all_diff:.6e}")
    print(f"[verify] argmax: HF={hf_top}({tok.decode([hf_top])!r})  expl={exp_top}({tok.decode([exp_top])!r})")
    ok = max_diff < 1e-2 and hf_top == exp_top
    print("[verify] PASS" if ok else "[verify] FAIL")
    return ok


if __name__ == "__main__":
    import sys

    if "--verify" in sys.argv:
        ok = verify()
        sys.exit(0 if ok else 1)
    print("Qwen3Explainer module loaded. Use --verify to validate against HF.")
