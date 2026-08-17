"""检查 Qwen3 tokenizer.json 结构，定位 @xenova/transformers 兼容性问题。"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
p = os.path.join(HERE, "..", "..", "..", "static", "models", "Xenova", "qwen3-0.6b", "tokenizer.json")

with open(p, "r", encoding="utf-8") as f:
    j = json.load(f)

print("top-level keys:", list(j.keys()))
print()
print("model.type:", j.get("model", {}).get("type"))
print("model keys:", list(j.get("model", {}).keys()))
print("model.unk_token:", j.get("model", {}).get("unk_token"))
print("model.continuing_subword_prefix:", j.get("model", {}).get("continuing_subword_prefix"))
print("model.byte_fallback:", j.get("model", {}).get("byte_fallback"))
print()
print("normalizer:", json.dumps(j.get("normalizer"), ensure_ascii=False))
print()
print("pre_tokenizer:", json.dumps(j.get("pre_tokenizer"), ensure_ascii=False))
print()
print("post_processor:", json.dumps(j.get("post_processor"), ensure_ascii=False)[:800])
print()
print("decoder:", json.dumps(j.get("decoder"), ensure_ascii=False)[:800])
print()
# vocab / merges 概况
vocab = j.get("model", {}).get("vocab")
merges = j.get("model", {}).get("merges")
print("vocab type:", type(vocab).__name__, "len:", len(vocab) if vocab else None)
print("merges type:", type(merges).__name__, "len:", len(merges) if merges else None)
if merges:
    print("merges[0:3]:", merges[:3])
    print("merges[0] type:", type(merges[0]).__name__)
