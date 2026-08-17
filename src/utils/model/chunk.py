"""
将导出的 GPT-2 ONNX 切成 10MB 分块，写入 downloaded_models/model-gpt2/gpt2.onnx.partN
（修复：分块目录原位于 static/model-v2/，已随 Qwen3 系列迁至项目根 downloaded_models/
统一管理 —— vite.config.ts 的 serve-downloaded-models 中间件在 dev 下把 /model-gpt2/*
映射到该目录，前端 fetchAndMergeChunks 合并逻辑不变）。
同时写入 chunks.json（{"total": N}）—— 前端 modelLoader 优先读取清单确定分块数，
模型体积/切分大小变化时无需改前端代码（与 chunk_onnx.py 产出规范一致）。

用法：
  python src/utils/model/export_to_onnx.py   # 先导出 params_output/gpt2.onnx
  python src/utils/model/chunk.py            # 再切块 -> downloaded_models/model-gpt2/
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

modelname = "gpt2"
src = os.path.join(HERE, "params_output", modelname + ".onnx")
dst_dir = os.path.normpath(
    os.path.join(HERE, "..", "..", "..", "downloaded_models", "model-gpt2")
)
prefix = modelname + ".onnx.part"  # 与前端 modelMetaMap.gpt2.chunkPrefix 对应
chunk_size = 10 * 1024 * 1024  # chunk by 10MB


def split_file(file_path, chunk_size):
    if not os.path.exists(file_path):
        print(f"[chunk] 源文件不存在: {file_path}（请先运行 export_to_onnx.py）")
        raise SystemExit(1)
    os.makedirs(dst_dir, exist_ok=True)
    # 清理旧分块（仅删除本前缀的 part* 文件）
    for f in os.listdir(dst_dir):
        if f.startswith(prefix):
            os.remove(os.path.join(dst_dir, f))

    file_number = 0
    with open(file_path, "rb") as file:
        chunk = file.read(chunk_size)
        while chunk:
            with open(os.path.join(dst_dir, f"{prefix}{file_number}"), "wb") as chunk_file:
                chunk_file.write(chunk)
            file_number += 1
            chunk = file.read(chunk_size)

    # 分块清单：前端 modelLoader 读取（存在即优先生效），分块数变化无需改前端
    with open(os.path.join(dst_dir, "chunks.json"), "w", encoding="utf-8") as fj:
        json.dump({"total": file_number}, fj)
    total_mb = os.path.getsize(file_path) / 1024 / 1024
    print(f"[chunk] {file_path} ({total_mb:.1f} MB) -> {file_number} parts @ 10MB -> {dst_dir}")
    print(f"[chunk] DONE, {file_number} parts written (+ chunks.json). chunkTotal={file_number}")


split_file(src, chunk_size)
