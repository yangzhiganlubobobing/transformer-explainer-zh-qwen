"""
修复 Qwen3 tokenizer.json 的 merges 字段格式。

@xenova/transformers v2.17.1 的 BPE 实现期望 merges 是「空格分隔字符串」列表
（如 ['Ġ Ġ', 'i n']），但新版 HuggingFace tokenizers 导出的 merges 是「字符串对」
列表（如 [['Ġ','Ġ'], ['i','n']]）。后者会导致 BPE 初始化时 x.split(' ') 报
"x.split is not a function"。

本脚本把 merges 从 pairs 转成 space-joined strings，使其兼容 @xenova/transformers。
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
p = os.path.join(HERE, "..", "..", "..", "static", "models", "Xenova", "qwen3-0.6b", "tokenizer.json")

with open(p, "r", encoding="utf-8") as f:
    j = json.load(f)

merges = j["model"]["merges"]
changed = False
if merges and isinstance(merges[0], list):
    new_merges = []
    for m in merges:
        if isinstance(m, list):
            # 把字符对 join 成空格分隔字符串；空格本身在 BPE 词表中用 'Ġ' 表示，
            # 故这里用普通空格作分隔符不会与 token 内容冲突。
            new_merges.append(" ".join(m))
        else:
            new_merges.append(m)
    j["model"]["merges"] = new_merges
    changed = True
    print(f"[fix] converted {len(new_merges)} merges from pairs to strings")
    print(f"[fix] sample: {new_merges[:3]}")
else:
    print(f"[fix] merges already strings (or empty), no change. sample: {merges[:3] if merges else '[]'}")

if changed:
    with open(p, "w", encoding="utf-8") as f:
        json.dump(j, f, ensure_ascii=False)
    print(f"[fix] wrote fixed tokenizer.json ({os.path.getsize(p)} bytes)")
else:
    print("[fix] nothing to do")
