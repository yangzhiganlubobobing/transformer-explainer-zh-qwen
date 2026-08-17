"""诊断 Qwen3 tokenizer 的 token 与 byte-to-unicode 映射关系。"""
import json
import sys

TOK_PATH = r"c:\Users\simon\Desktop\Creates\transformer-explainer\static\models\Xenova\qwen3-0.6b\tokenizer.json"

with open(TOK_PATH, "r", encoding="utf-8") as f:
    tj = json.load(f)

vocab = tj["model"]["vocab"]
id_to_tok = {v: k for k, v in vocab.items()}

print(f"Tokenizer type: {tj['model']['type']}")
print(f"Vocab size: {len(vocab)}")
print(f"Model config keys: {list(tj['model'].keys())}")
print(f"Decoder: {tj.get('decoder', {})}")
print(f"Normalizer: {tj.get('normalizer', {})}")
print(f"Pre-tokenizer: {tj.get('pre_tokenizer', {})}")

print("\n--- Sample tokens ---")
for tid in [0, 1, 2, 100, 1000, 10000, 50000, 100000, 120000, 150000, len(vocab) - 1]:
    tok = id_to_tok.get(tid, "???")
    codes = [ord(c) for c in tok]
    print(f"  id={tid:>6} token={tok!r:>20} charCodes={codes}")

# GPT-2 byte-to-unicode 映射
def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    cs = [chr(n) for n in cs]
    return dict(zip(bs, cs))


b2u = bytes_to_unicode()
u2b = {v: k for k, v in b2u.items()}

print("\n--- byte-to-unicode reverse mapping check ---")
# 测试 id=100000 的 token
for tid in [100000, 150000, len(vocab) - 1]:
    tok = id_to_tok.get(tid, "???")
    # 反映射
    byte_vals = []
    ok = True
    for ch in tok:
        b = u2b.get(ch)
        if b is None:
            ok = False
            byte_vals.append(f"?({ord(ch)})")
        else:
            byte_vals.append(b)
    if ok:
        try:
            decoded = bytes(byte_vals).decode("utf-8")
            print(f"  id={tid} token={tok!r} bytes={byte_vals} decoded={decoded!r}")
        except Exception as e:
            print(f"  id={tid} token={tok!r} bytes={byte_vals} decode_error={e}")
    else:
        print(f"  id={tid} token={tok!r} byte_vals={byte_vals} (部分字符无法反映射)")

# 检查有多少 token 单独 decode 会产生 U+FFFD
# 用 transformers 库测试（如果可用）
try:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        r"c:\Users\simon\Desktop\Creates\transformer-explainer\src\utils\model\Qwen3-0.6B"
    )
    print("\n--- transformers decode test ---")
    # 测试 top-50 常见 token（用示例句的 token ids）
    test_text = "现役最强足球运动员是谁？"
    ids = tok.encode(test_text)
    print(f"Test text: {test_text}")
    print(f"Token ids: {ids}")
    for tid in ids:
        decoded = tok.decode([tid])
        original = id_to_tok.get(tid, "???")
        print(f"  id={tid} original={original!r} decode={decoded!r}")
except Exception as e:
    print(f"\ntransformers not available: {e}")
