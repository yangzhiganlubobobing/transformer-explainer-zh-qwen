"""
将 Qwen3Explainer 导出为 ONNX（fp16）。
输出张量命名与 GPT-2 一致，前端组件零改动复用。
导出后由 chunk_onnx.py 切成 10MB 分块供浏览器加载。

用法（可参数化，供 setup_qwen3_4b.py 复用）：
  python export_qwen3_onnx.py                     # 默认 Qwen3-0.6B -> params_output/qwen3.onnx
  python export_qwen3_onnx.py Qwen3-4B qwen3-4b   # 指定模型目录与输出文件名
"""
import os
import sys
import time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen3_model import load_explainer


def main():
    # 可选位置参数：<模型目录> <输出文件名（不带 .onnx）>
    # 修复0b：默认模型目录在项目根 downloaded_models/（绝对路径，不依赖 cwd）
    default_model_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "downloaded_models", "Qwen3-0.6B"
    )
    model_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.normpath(default_model_dir)
    out_name = sys.argv[2] if len(sys.argv) > 2 else "qwen3"
    out_dir = "params_output"
    out_path = os.path.join(out_dir, f"{out_name}.onnx")

    os.makedirs(out_dir, exist_ok=True)
    print(f"[export] loading {model_dir} fp16 ...")
    t0 = time.time()
    explainer = load_explainer(model_dir, dtype=torch.float16)
    explainer.eval()
    print(f"[export] loaded in {time.time()-t0:.1f}s")

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    # 用中文示例句做 dummy 输入（含多字节字符，验证 RoPE/注意力在真实输入下的图正确性）
    dummy = tok.encode("现役最强足球运动员是谁？", return_tensors="pt")  # [1, T]
    print(f"[export] dummy input shape = {tuple(dummy.shape)}, ids = {dummy.tolist()[0]}")

    output_names = explainer.output_names()
    print(f"[export] #outputs = {len(output_names)} (attn) + linear_output + all_logits")

    dyn = {"input": {0: "batch", 1: "seq"}}
    for n in output_names:
        if n == "linear_output":
            dyn[n] = {0: "batch", 1: "seq", 2: "vocab"}
        elif n == "all_logits":
            dyn[n] = {0: "batch", 1: "seq", 2: "vocab"}
        else:
            dyn[n] = {0: "batch", 1: "seq", 2: "seq"}

    print("[export] tracing ONNX (opset 17) ...")
    t1 = time.time()
    with torch.no_grad():
        # dynamo=False 走经典 JIT tracing，避免 torch 2.13+ 新版导出器自动
        # 将大模型权重切为 external data（.onnx.data），确保产物为单文件内嵌权重 ONNX，
        # 直接被 chunk_onnx.py → 前端 fetchAndMergeChunks 单文件分块逻辑复用。
        torch.onnx.export(
            explainer,
            dummy,
            out_path,
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["input"],
            output_names=output_names,
            dynamic_axes=dyn,
            dynamo=False,
        )
    sz = os.path.getsize(out_path)
    print(f"[export] DONE in {time.time()-t1:.1f}s, size = {sz/1024/1024:.1f} MB -> {out_path}")


if __name__ == "__main__":
    main()
