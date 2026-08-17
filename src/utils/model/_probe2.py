import inspect
from transformers.models.qwen3 import modeling_qwen3 as q

def show(name, obj):
    print(f"\n===== {name} =====")
    try:
        print(inspect.getsource(obj))
    except Exception as e:
        print("ERR", e)

show("Qwen3RotaryEmbedding.forward", q.Qwen3RotaryEmbedding.forward)
show("Qwen3RotaryEmbedding.__init__", q.Qwen3RotaryEmbedding.__init__)
show("apply_rotary_pos_emb", getattr(q, "apply_rotary_pos_emb", None))
show("repeat_kv", getattr(q, "repeat_kv", None))
show("Qwen3RMSNorm.forward", q.Qwen3RMSNorm.forward)
show("Qwen3Model.forward", q.Qwen3Model.forward)
show("Qwen3MLP.forward", q.Qwen3MLP.forward)
print("\n--- Qwen3Attention public attrs (instance-level later) ---")
print("module-level names with 'attention' or 'scaling' or 'num_key':")
for n in dir(q.Qwen3Attention):
    if any(s in n.lower() for s in ["scaling","num_key","head_dim","sliding","rotary"]):
        print("  ", n)
