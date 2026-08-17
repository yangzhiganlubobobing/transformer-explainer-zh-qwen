"""
准备前端 tokenizer 资产：把 Qwen3-0.6B 的 tokenizer 文件复制到
static/models/Xenova/qwen3-0.6b/，供 @xenova/transformers 加载。

注意：Qwen3 的 tokenizer 类是 Qwen2Tokenizer（与 Qwen2 完全兼容的 BPE），
@xenova/transformers v2.17.1 原生支持 Qwen2Tokenizer。此处为前端 config.json
使用 model_type=qwen2（仅用于 tokenizer 解析，真实模型走 ONNX，与此无关），
避免旧版库不识别 qwen3 这个 model_type。
"""
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(
    os.path.normpath(os.path.join(HERE, "..", "..", "..", "downloaded_models")), "Qwen3-0.6B"
)
DST_DIR = os.path.normpath(os.path.join(HERE, "..", "..", "..", "static", "models", "Xenova", "qwen3-0.6b"))

NEEDED = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]


def main():
    os.makedirs(DST_DIR, exist_ok=True)

    # 1. 复制 tokenizer.json / tokenizer_config.json
    for fname in ["tokenizer.json", "tokenizer_config.json"]:
        src = os.path.join(MODEL_DIR, fname)
        dst = os.path.join(DST_DIR, fname)
        shutil.copyfile(src, dst)
        print(f"[setup] copied {fname} ({os.path.getsize(dst)} bytes)")

    # 1b. 修复 tokenizer.json 的 merges 格式（pairs -> space-joined strings）
    # @xenova/transformers v2.17.1 的 BPE 期望 merges 为字符串列表，
    # 新版 HF tokenizers 导出的是字符对列表，会导致 "x.split is not a function"。
    tok_path = os.path.join(DST_DIR, "tokenizer.json")
    with open(tok_path, "r", encoding="utf-8") as f:
        tj = json.load(f)
    merges = tj.get("model", {}).get("merges", [])
    if merges and isinstance(merges[0], list):
        tj["model"]["merges"] = [" ".join(m) if isinstance(m, list) else m for m in merges]
        with open(tok_path, "w", encoding="utf-8") as f:
            json.dump(tj, f, ensure_ascii=False)
        print(f"[setup] converted {len(tj['model']['merges'])} merges to strings for @xenova compat")

    # 2. 生成前端专用 config.json（model_type=qwen2 以兼容 @xenova/transformers）
    cfg = {
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "vocab_size": 151936,
        "tokenizer_class": "Qwen2Tokenizer",
        "bos_token_id": 151643,
        "eos_token_id": 151645,
    }
    with open(os.path.join(DST_DIR, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    print(f"[setup] wrote config.json (model_type=qwen2 for tokenizer compat)")

    # 3. 生成 special_tokens_map.json
    special = {
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "unk_token": None,
        "bos_token": None,
    }
    with open(os.path.join(DST_DIR, "special_tokens_map.json"), "w", encoding="utf-8") as f:
        json.dump(special, f, ensure_ascii=False, indent=2)
    print(f"[setup] wrote special_tokens_map.json")

    print(f"[setup] DONE -> {DST_DIR}")
    for f in os.listdir(DST_DIR):
        print(f"  {f}  ({os.path.getsize(os.path.join(DST_DIR, f))} bytes)")


if __name__ == "__main__":
    main()
