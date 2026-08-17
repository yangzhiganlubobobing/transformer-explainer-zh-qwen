"""
Qwen3-4B 一键配置脚本（下载 → 导出 → 外部数据分卷合并 → 分块 → 就绪）。

在项目根目录运行：
  python src/utils/model/setup_qwen3_4b.py

步骤：
  1. 从 HuggingFace 下载 Qwen/Qwen3-4B 权重（约 8GB，已存在则跳过；
     国内可设 HF_ENDPOINT=https://hf-mirror.com 走镜像）。
  2. 复用 export_qwen3_onnx.py 导出为带注意力输出的 fp16 ONNX
     （前端可视化所需的 block_N_attn / all_logits 张量由 qwen3_model.py 注入）。
     注意：8.1GB 权重超 protobuf 单文件 2GB 硬限制，torch 导出会自动把权重
     拆成数百个外部数据散件（onnx__MatMul_*、layers.*.weight…）散落在
     params_output/ 目录 —— 这是正常现象，由下一步合并。
  3. 【修复3 新增】外部数据分卷合并：onnx.load 全量载入 → 手动把每个外置
     initializer 重新分配到 ≤1.5GB 的分卷，产出 params_output/qwen3-4b-merged/：
       qwen3.onnx          主文件（图结构 + 小张量内联，几 MB）
       qwen3.onnx.data0…N  每卷 ≤1.5GB 的权重分卷（共约 8.2GB）
     前端 ORT Web 经 session option externalData:[{path:'qwen3.onnx.dataN',data}]
     逐卷挂载（transformers.js 官方大模型 ONNX 仓库同款分卷格式）。
  4. 复用 chunk_onnx.py 把每卷切成 50MB 分块写入 downloaded_models/model-qwen3-4b/
     （修复0：大体积分块不入库，vite.config.ts 的 serve-downloaded-models 中间件
     在 dev 下把 /model-qwen3-4b/* 映射到该目录，前端 fetch URL 不变），
     主文件直接复制过去，并生成 chunks.json 清单
     （{"total": 全部分块数, "volumes": [{"name","total"}…]}，前端自动识别）。

完成后：打开页面 → 顶栏模型切换器选 Qwen3-4B 即可（同一套前端渲染，
36层/32头由 modelMetaMap 自动适配，tokenizer 与 0.6B 相同无需下载）。

环境要求：python >= 3.9，pip install torch transformers huggingface_hub onnx
内存要求：导出+合并 4B fp16 峰值约需 24GB+ 可用内存（权重多副本驻留）。
"""
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# 修复0b：HF 权重目录统一放在项目根 downloaded_models/（已加入 .gitignore 不上传）
DOWNLOADS = os.path.normpath(os.path.join(HERE, "..", "..", "..", "downloaded_models"))
MODEL_DIR = os.path.join(DOWNLOADS, "Qwen3-4B")
OUT_ONNX = os.path.join(HERE, "params_output", "qwen3-4b.onnx")
# 合并产物目录（与导出散件隔离，重跑本脚本可安全清理重建）
MERGED_DIR = os.path.join(HERE, "params_output", "qwen3-4b-merged")
MERGED_MAIN = os.path.join(MERGED_DIR, "qwen3.onnx")
DST_DIR = os.path.normpath(os.path.join(DOWNLOADS, "model-qwen3-4b"))
CHUNK_MB = 50  # 每分块 50MB（浏览器并发缓存友好）
# 每卷 1536MB：兼顾浏览器单个 ArrayBuffer 分配压力（8GB 级连续分配实测失败）
# 与 ORT Web 的 WASM Memory 回退上限（4GB）。见 step_merge_external 文档。
VOLUME_MB = 1536


def step_download():
    """下载 Qwen/Qwen3-4B 到本地 HF 格式目录（已存在 config.json 则跳过）。"""
    if os.path.exists(os.path.join(MODEL_DIR, "config.json")):
        print(f"[setup] 权重已存在，跳过下载：{MODEL_DIR}")
        return
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("[setup] 缺少 huggingface_hub：pip install huggingface_hub")
        sys.exit(1)
    print("[setup] 下载 Qwen/Qwen3-4B（约 8GB，可用 HF_ENDPOINT=https://hf-mirror.com 加速）…")
    snapshot_download(
        repo_id="Qwen/Qwen3-4B",
        local_dir=MODEL_DIR,
        # 只取权重与配置：跳过 original/、GGUF 等无关大文件
        allow_patterns=["*.json", "*.safetensors", "tokenizer*", "merges.txt", "vocab*"],
    )
    print(f"[setup] 下载完成：{MODEL_DIR}")


def step_export():
    """复用参数化的导出脚本（Qwen3-4B 目录 + 输出名 qwen3-4b）。"""
    if os.path.exists(OUT_ONNX):
        print(f"[setup] ONNX 已存在，跳过导出：{OUT_ONNX}")
        return
    print("[setup] 导出 ONNX（fp16，带注意力输出，约需 10-30 分钟与 20GB+ 内存）…")
    subprocess.run(
        [sys.executable, os.path.join(HERE, "export_qwen3_onnx.py"), MODEL_DIR, "qwen3-4b"],
        check=True,
        cwd=HERE,
    )


def step_merge_external():
    """把导出散落的数百个外部数据文件合并为「主文件 + 若干分卷 data 文件」。

    为什么分卷（每卷 1.5GB）而不是单一 data 文件：
      浏览器 V8 单个 ArrayBuffer 分配 8GB 级连续内存大概率失败（实测
      "Array buffer allocation failed"）；ORT Web 的 externalData 处理在
      ArrayBuffer 分配失败时回退 WebAssembly.Memory（硬上限 4GB）。
      1.5GB/卷让两条路径都可行 —— 这是 transformers.js 官方大模型 ONNX
      仓库的标准做法（多个 .onnx_data 分卷）。

    产出（MERGED_DIR）：
      qwen3.onnx         主文件（图结构 + 小张量内联，几 MB）
      qwen3.onnx.data0…N 每卷 ≤1.5GB 的权重分卷
    每个外置 initializer 记录 external_data{location=卷名, offset, length}。
    """
    vol_files = sorted(
        f for f in (os.listdir(MERGED_DIR) if os.path.isdir(MERGED_DIR) else [])
        if re.fullmatch(r"qwen3\.onnx\.data\d+", f)
    )
    if os.path.exists(MERGED_MAIN) and vol_files:
        print(f"[setup] 合并产物已存在，跳过合并：{MERGED_DIR}（{len(vol_files)} 卷）")
        return
    try:
        import onnx
        from onnx.external_data_helper import set_external_data
    except ImportError:
        print("[setup] 缺少 onnx：pip install onnx")
        sys.exit(1)

    # 清理上次未完成的合并残留（目录内只有本步骤产物，安全）
    if os.path.isdir(MERGED_DIR):
        for f in os.listdir(MERGED_DIR):
            os.remove(os.path.join(MERGED_DIR, f))
    os.makedirs(MERGED_DIR, exist_ok=True)

    vol_mb = VOLUME_MB
    print(
        f"[setup] 合并外部数据为 {vol_mb}MB 分卷（全量载入 ~8GB → 写出，"
        "峰值内存 24GB+，耗时数分钟）…"
    )
    # load_external_data=True：把散件内容读进 tensor.raw_data（否则是空引用）
    model = onnx.load(OUT_ONNX, load_external_data=True)

    vol_idx = 0
    vol_off = 0
    vol_bytes = vol_mb * 1024 * 1024
    vol_path = os.path.join(MERGED_DIR, "qwen3.onnx.data0")
    fvol = open(vol_path, "wb")
    externalized = 0
    try:
        for tensor in model.graph.initializer:
            data = tensor.raw_data
            if not data or len(data) < 1024:
                continue  # 小张量保持内联
            if vol_off + len(data) > vol_bytes:
                fvol.close()
                vol_idx += 1
                vol_off = 0
                fvol = open(os.path.join(MERGED_DIR, f"qwen3.onnx.data{vol_idx}"), "wb")
            loc = f"qwen3.onnx.data{vol_idx}"
            # set_external_data：清空 raw_data、写 location/offset/length、置 EXTERNAL
            set_external_data(tensor, location=loc, offset=vol_off, length=len(data))
            fvol.write(data)
            vol_off += len(data)
            externalized += 1
    finally:
        fvol.close()

    # 主文件：不再触发 save_model 的自动外置（张量已手动外置/内联完成）
    onnx.save_model(model, MERGED_MAIN)
    n_vols = vol_idx + 1
    main_mb = os.path.getsize(MERGED_MAIN) / 1024 / 1024
    total_gb = sum(
        os.path.getsize(os.path.join(MERGED_DIR, f"qwen3.onnx.data{i}")) for i in range(n_vols)
    ) / 1024 / 1024 / 1024
    print(
        f"[setup] 合并完成：qwen3.onnx {main_mb:.1f}MB + {n_vols} 卷共 {total_gb:.2f}GB"
        f"（外置张量 {externalized} 个）"
    )


def step_chunk():
    """部署到 downloaded_models/model-qwen3-4b/：主文件复制 + 各卷切 50MB 分块 + chunks.json。"""
    os.makedirs(DST_DIR, exist_ok=True)
    # 清理历史错误产物：旧版单文件路线分块、卷分块（重跑重建）、散件残留目录
    for f in os.listdir(DST_DIR):
        if re.match(r"qwen3\.onnx\.(data\d+\.)?part", f):
            os.remove(os.path.join(DST_DIR, f))
    stale_data_dir = os.path.join(DST_DIR, "data")
    if os.path.isdir(stale_data_dir):
        shutil.rmtree(stale_data_dir)

    # 主文件（图结构，几 MB）
    shutil.copyfile(MERGED_MAIN, os.path.join(DST_DIR, "qwen3.onnx"))
    print(f"[setup] 主文件已复制 → {DST_DIR}/qwen3.onnx")

    # 各卷切块：qwen3.onnx.dataN.part0…M（前缀与前端 externalData 分支对应）
    vol_files = sorted(
        (f for f in os.listdir(MERGED_DIR) if re.fullmatch(r"qwen3\.onnx\.data\d+", f)),
        key=lambda f: int(f.rsplit("data", 1)[1]),
    )
    volumes = []
    grand_total = 0
    for vf in vol_files:
        print(f"[setup] 分块（{CHUNK_MB}MB/块）→ {DST_DIR}/{vf}")
        proc = subprocess.run(
            [
                sys.executable,
                os.path.join(HERE, "chunk_onnx.py"),
                os.path.join(MERGED_DIR, vf),
                DST_DIR,
                str(CHUNK_MB),
                f"{vf}.part",
            ],
            check=True,
            capture_output=True,
            text=True,
            cwd=HERE,
        )
        # 从输出解析本卷分块数（CHUNK_TOTAL=N 行）
        m = re.search(r"CHUNK_TOTAL=(\d+)", proc.stdout)
        if not m:
            print(f"[setup] 错误：无法解析分块输出：{proc.stdout}")
            sys.exit(1)
        vol_total = int(m.group(1))
        volumes.append({"name": vf, "total": vol_total})
        grand_total += vol_total

    # 汇总清单：volumes 供前端 externalData 分支逐卷挂载；total 为全部分块总数
    with open(os.path.join(DST_DIR, "chunks.json"), "w", encoding="utf-8") as fj:
        json.dump({"total": grand_total, "volumes": volumes}, fj)
    print(
        f"[setup] chunks.json 已写入：{len(volumes)} 卷 / {grand_total} 分块"
        f" → {os.path.join(DST_DIR, 'chunks.json')}"
    )


def main():
    print("=" * 60)
    print("Qwen3-4B 一键配置（下载 → 导出 → 外部数据分卷合并 → 分块）")
    print("=" * 60)
    step_download()
    step_export()
    step_merge_external()
    step_chunk()
    print()
    print("[setup] 全部完成！顶栏模型切换器选择「Qwen3-4B」即可使用。")
    print(f"        分块目录：{DST_DIR}")
    print("        产物：qwen3.onnx + qwen3.onnx.dataN.part0…M + chunks.json")
    print("        首次加载约 8.2GB（分卷挂载），浏览器缓存后秒级读取（需 WebGPU 显存 ≥ 10GB）。")


if __name__ == "__main__":
    main()
