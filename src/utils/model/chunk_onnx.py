"""
将导出的 ONNX 切成 10MB 分块，写入 downloaded_models/model-qwen3/qwen3.onnx.partN
（修复0：大体积分块不入库，vite.config.ts 的 serve-downloaded-models 中间件在 dev 下
把 /model-qwen3/* 映射到该目录，前端 fetchAndMergeChunks 合并逻辑不变）。
同时写入 chunks.json（{"total": N}）—— 前端 modelLoader 优先读取清单确定分块数，
模型体积/切分大小变化时无需改前端代码。

用法（可参数化，供 setup_qwen3_4b.py 复用）：
  python chunk_onnx.py                                              # 默认 0.6B 路径
  python chunk_onnx.py <src.onnx> <dst_dir> [chunk_mb] [prefix]
    prefix：分块文件名前缀（默认 qwen3.onnx.part）。
    4B 外部数据权重文件用 qwen3.onnx.data.part（前端 externalData 分支对应）。
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "params_output", "qwen3.onnx")
    dst_dir = (
        sys.argv[2]
        if len(sys.argv) > 2
        else os.path.normpath(
            os.path.join(HERE, "..", "..", "..", "downloaded_models", "model-qwen3")
        )
    )
    chunk_mb = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    prefix = sys.argv[4] if len(sys.argv) > 4 else "qwen3.onnx.part"
    chunk = chunk_mb * 1024 * 1024

    if not os.path.exists(src):
        print(f"[chunk] 源文件不存在: {src}（请先运行 export_qwen3_onnx.py）")
        sys.exit(1)
    os.makedirs(dst_dir, exist_ok=True)
    # 清理旧分块（仅删除本前缀的 part* 文件）
    for f in os.listdir(dst_dir):
        if f.startswith(prefix):
            os.remove(os.path.join(dst_dir, f))
    total = os.path.getsize(src)
    n = (total + chunk - 1) // chunk
    print(f"[chunk] {src} ({total/1024/1024:.1f} MB) -> {n} parts @ {chunk_mb}MB -> {dst_dir}")
    with open(src, "rb") as fi:
        for i in range(n):
            data = fi.read(chunk)
            with open(os.path.join(dst_dir, f"{prefix}{i}"), "wb") as fo:
                fo.write(data)
    # 分块清单：前端 modelLoader 读取（存在即优先生效），分块数变化无需改前端
    with open(os.path.join(dst_dir, "chunks.json"), "w", encoding="utf-8") as fj:
        json.dump({"total": n}, fj)
    print(f"[chunk] DONE, {n} parts written (+ chunks.json). chunkTotal={n}")
    # 输出供前端 modelMetaMap 使用
    print(f"CHUNK_TOTAL={n}")


if __name__ == "__main__":
    main()
