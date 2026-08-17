import inspect
from transformers.models.qwen3 import modeling_qwen3 as q

def show(name, obj):
    print(f"\n===== {name} =====")
    try:
        print(inspect.getsource(obj))
    except Exception as e:
        print("ERR", e)

# 1. eager attention forward (the function referenced in Qwen3Attention.forward)
show("eager_attention_forward (attr of qwen3 module)", getattr(q, "eager_attention_forward", None))

# 2. ALL_ATTENTION_FUNCTIONS
show("ALL_ATTENTION_FUNCTIONS", getattr(q, "ALL_ATTENTION_FUNCTIONS", None))

# 3. DecoderLayer.forward
show("Qwen3DecoderLayer.forward", q.Qwen3DecoderLayer.forward)

# 4. RotaryEmbedding
show("Qwen3RotaryEmbedding.forward", q.Qwen3RotaryEmbedding.forward)

# 5. Qwen3Model.forward (how position_embeddings are built and layers called)
mdl = q.Qwen3Model
show("Qwen3Model.forward", mdl.forward)

# 6. RMSNorm
show("Qwen3RMSNorm.forward", q.Qwen3RMSNorm.forward)

# 7. apply_rotary_pos_emb + repeat_kv
show("apply_rotary_pos_emb", getattr(q, "apply_rotary_pos_emb", None))
show("repeat_kv", getattr(q, "repeat_kv", None))
