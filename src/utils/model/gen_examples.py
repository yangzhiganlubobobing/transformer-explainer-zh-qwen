"""
用 Qwen3Explainer 真实权重为 5 条示例生成前端缓存（ex0..ex4.js），
与 src/constants/examples/exN.js 同构，供模型未就绪时主页兜底显示。

输出结构（与 data.ts 的 ModelData 一致）：
  {
    prompt, tokens, tokenIds,
    logits: number[vocab],              // linear_output 末位
    outputs: { block_i_attn_head_j_*: { data: number[T][T] } },
    probabilities: [{ tokenId, logit, scaledLogit, topKLogit, rank, token, expLogit, probability }],
    sampled: { ... }                    // 概率对象之一
  }

概率逻辑复刻 data.ts topKSampling（temperature=0.8, top-k=5, max=50）。
"""
import json
import math
import os
import random
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from qwen3_model import load_explainer  # noqa: E402

MODEL_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "downloaded_models", "Qwen3-0.6B"
)
DTYPE = torch.float16
OUT_DIR = os.path.normpath(os.path.join(HERE, "..", "..", "constants", "examples"))

# 5 条示例（与 store/index.ts inputTextExample 对齐；ex5 中文由模型运行时生成，不缓存）
PROMPTS = [
    "Data visualization empowers users to",
    "Artificial Intelligence is transforming the",
    "As the spaceship was approaching the",
    "On the deserted planet they discovered a",
    "IEEE VIS conference highlights the",
]

# 与 data.ts 一致
TEMPERATURE = 0.8
TOP_K = 5
MAX_DISPLAY = 50


def format_token(tokenizer, token_id: int) -> str:
    """复刻 data.ts formatTokenForDisplay（Qwen3 原生支持中文，无需字节级回退）。"""
    token = tokenizer.decode([token_id])
    token = token.replace("\n", "[换行]").replace("\t", "[制表]").replace("\r", "[回车]")
    # 多空格标记
    import re

    token = re.sub(r" {2,}", lambda m: f"[{len(m.group(0))}个空格]", token)
    return token


def softmax(logits):
    max_logit = max(logits)
    exp_logits = [(0.0 if l == float("-inf") else math.exp(l - max_logit)) for l in logits]
    s = sum(exp_logits)
    probs = [e / s for e in exp_logits]
    return exp_logits, probs


def top_k_sampling(tokenizer, logits, k, temperature):
    """复刻 data.ts topKSampling。"""
    indexed = sorted(enumerate(logits), key=lambda x: x[1], reverse=True)[:MAX_DISPLAY]
    items = []
    for rank, (tid, logit) in enumerate(indexed):
        scaled = logit / temperature
        topk = scaled if rank < k else float("-inf")
        items.append({"tokenId": tid, "logit": logit, "scaledLogit": scaled, "topKLogit": topk, "rank": rank})

    exp_logits, probs = softmax([it["topKLogit"] for it in items])
    for i, it in enumerate(items):
        it["token"] = format_token(tokenizer, it["tokenId"])
        it["expLogit"] = exp_logits[i]
        it["probability"] = probs[i]
    return items


def to_js_number(v):
    """把 torch 标量转成 JS 可写的浮点（-inf 保持 -Infinity）。"""
    f = float(v)
    if math.isinf(f) or math.isnan(f):
        return "null"
    return repr(f)


def write_js(path, obj, name):
    """把 dict/list 写成 JS 模块，数值用 repr 保证精度，-Infinity 字面量保留。"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"export const {name} = ")

        def emit(o):
            if isinstance(o, dict):
                f.write("{")
                first = True
                for k, v in o.items():
                    if not first:
                        f.write(", ")
                    f.write(f"{k}: ")
                    emit(v)
                    first = False
                f.write("}")
            elif isinstance(o, list):
                f.write("[")
                for i, v in enumerate(o):
                    if i:
                        f.write(", ")
                    emit(v)
                f.write("]")
            elif isinstance(o, bool):
                f.write("true" if o else "false")
            elif isinstance(o, (int,)):
                f.write(str(o))
            elif isinstance(o, float):
                if math.isinf(o) or math.isnan(o):
                    f.write("-Infinity" if o < 0 else "Infinity")
                else:
                    f.write(repr(o))
            elif o is None:
                f.write("null")
            else:
                f.write(json.dumps(o, ensure_ascii=False))

        emit(obj)
        f.write(";\n")
    print(f"[gen] wrote {path} ({os.path.getsize(path)} bytes)")


def main():
    os.chdir(HERE)
    os.makedirs(OUT_DIR, exist_ok=True)

    print("[gen] loading Qwen3Explainer (fp16) ...")
    explainer = load_explainer(MODEL_DIR, dtype=DTYPE)
    explainer.eval()
    out_names = explainer.output_names()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)

    # 只缓存注意力张量名（前 28*16*5 个），不含 linear_output/all_logits
    attn_names = [n for n in out_names if n not in ("linear_output", "all_logits")]

    for idx, prompt in enumerate(PROMPTS):
        print(f"[gen] ex{idx}: {prompt!r}")
        ids = tok.encode(prompt, return_tensors="pt")  # [1, T]
        with torch.no_grad():
            outs = explainer(ids)
        name_to_tensor = dict(zip(out_names, outs))

        T = ids.shape[1]
        # display tokens（Qwen3 原生中文，逐 token decode）
        ids_list = ids[0].tolist()
        display = [format_token(tok, i) for i in ids_list]
        groups = [[i] for i in range(len(ids_list))]

        # logits = linear_output 末位 [vocab]
        linear = name_to_tensor["linear_output"][0, -1, :].float().tolist()

        # outputs: 每个注意力张量 [1, T, T] -> [T][T]
        outputs = {}
        for n in attn_names:
            t = name_to_tensor[n][0].float()  # [T, T]
            outputs[n] = {"data": [row.tolist() for row in t]}

        # probabilities + sampled（复刻 topKSampling，固定种子可复现）
        probs = top_k_sampling(tok, linear, TOP_K, TEMPERATURE)
        rng = random.Random(42 + idx)
        r = rng.random()
        cum = 0.0
        sampled = probs[-1]
        for p in probs:
            cum += p["probability"]
            if r < cum:
                sampled = p
                break

        obj = {
            "prompt": prompt,
            "tokens": display,
            "tokenIds": ids_list,
            "logits": linear,
            "outputs": outputs,
            "probabilities": probs,
            "sampled": sampled,
        }
        write_js(os.path.join(OUT_DIR, f"ex{idx}.js"), obj, f"ex{idx}")

    print("[gen] DONE")


if __name__ == "__main__":
    main()
