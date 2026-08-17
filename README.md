# Transformer 交互式讲解器（Qwen3 中文增强版）

> **一句话介绍**：把 Qwen3-0.6B 大模型装进浏览器，实时可视化 Transformer 内部每一步预测，中文全量汉化。

[![MIT license](https://img.shields.io/badge/license-MIT-brightgreen.svg)](http://opensource.org/licenses/MIT)
[![论文 arXiv](https://img.shields.io/badge/arXiv-2408.04619-red)](https://arxiv.org/abs/2408.04619)
[![Qwen3 (阿里达摩院)](https://img.shields.io/badge/Model-Qwen3--0.6B-ff7d00?logo=Modelscope&logoColor=white)](https://huggingface.co/Qwen/Qwen3-0.6B)
[![WebGPU 支持](https://img.shields.io/badge/Backend-WebGPU-5C2D91?logo=WebGL&logoColor=white)](#环境要求)
[![Node 版本](https://img.shields.io/badge/node-%E2%89%A520.0.0-43853d?logo=nodedotjs&logoColor=white)](https://github.com/yangzhiganlubobobing/transformer-explainer-zh-qwen/blob/main/package.json#L61)
[![维护状态](https://img.shields.io/badge/Status-%E4%BA%A4%E4%BB%98%E5%8F%AF%E7%94%A8-success)](#快速开始)

<a href="https://youtu.be/TFUc41G2ikY" target="_blank"><img width="100%" src="static/preview/teaser.png" alt="Transformer Explainer 主界面预览：加载 Qwen3-0.6B 后 7 个词元输入，输出概率 47.99% / 18.07% …"></a>

## ✨ 为什么用这个项目？

| 原版 poloclub/transformer-explainer (GPT-2 124M 英文) | **👉 本仓库 transformer-explainer-zh-qwen（Qwen3 中文增强）** |
|---|---|
| GPT-2 小模型示例权重（英文、脱离教学） | **Qwen3-0.6B 真实权重**（约 6 亿参数，中英文双语词表 151,936，分组查询注意力 GQA + SwiGLU MLP + RoPE 位置编码，对齐现代 LLM 主流架构） |
| 远程托管静态 demo | **浏览器 WebGPU 本地推理**（GPU 直驱推理 1.44GB fp16 模型，无需连外网服务器，断网后也能观察全流程） |
| 安装后还需手工补 tokenizer / 分块路径 | **零配置自动下载**：Vite 中间件 + Python 一键脚本，自动从国内镜像（HF 镜像 / ModelScope）拉模型 → 导出 ONNX → 10 MB 切分块 → 写入清单，前端开箱即读 |
| 英文界面与英文讲解长文 | **界面、帮助弹窗、教科书讲解全部中文汉化**，中文院校课堂演示零障碍 |
| — | 真实 Qwen3 架构标注：GQA 头数（16Q × 8KV）、SwiGLU 中间维、Pre-LN 去除 bias 原理、RoPE 旋转位置编码说明 |
| — | InfoLens 页与主页共享模型会话，避免重复下载 1.44 GB 分块 |

> 💡 教学场景效果：在 45 分钟的 AI 导论课上，教师从“分词”一路讲到“词概率预测”，每一步都有向量、矩阵、热力图、桑基图同步可视化；学生可敲入“天生我材必有用，”等中文例句，观察模型**在自己的电脑里**怎么给出下一个词的 47.99% 最高概率 —— 这是远程静态 demo 无法取代的体验。

---

## 🚀 快速开始（3 步跑起来）

> 整个过程约 10–20 分钟（取决于网络和 GPU；首次加载模型 1.44 GB 后，Vite IndexedDB 会缓存，下次秒级恢复）。

### 环境要求

| 依赖 | 最低版本 | 作用 |
|---|---|---|
| **Node.js** | ≥ 20.0.0（推荐 LTS 20.15+） | 运行 Vite 开发服务器 |
| **NPM** | ≥ 10.0.0 | 随 Node 一起安装 |
| **Python** | ≥ 3.10（推荐 3.12） | 模型下载、ONNX 导出、分块脚本（一键脚本自动调用） |
| **pip** | ≥ 23 | 装 `torch / transformers / onnx` |
| 浏览器 | Chrome / Edge ≥ 113 | **必须支持 WebGPU**（Firefox 需手动开启 flag，Safari 暂不支持） |
| 内存 | ≥ 16 GB | 导出 0.6B 峰值 ≈ 8 GB；若要跑 4B 模型建议 ≥ 32 GB |
| 硬盘 | ≥ 8 GB 可用空间 | 0.6B：safetensors 1.4 GB + ONNX 1.4 GB + 分块 1.4 GB ≈ 共 4 GB |
| GPU / 显卡 | 支持 WebGPU 的核显/独显均可 | 无 GPU 会退回 WASM（慢、易 OOM，不推荐） |

### 步骤 1 / 3：克隆本仓库 + 安装 Node 依赖

```bash
git clone https://github.com/yangzhiganlubobobing/transformer-explainer-zh-qwen.git
cd transformer-explainer-zh-qwen
npm install
```

> ⚙️ **国内加速建议**（中国大陆网络环境推荐执行，可跳过）：
> ```bash
> npm config set registry https://registry.npmmirror.com
> pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
> ```

### 步骤 2 / 3：安装 Python 依赖 + 一键生成模型分块（0.6B，默认模型）

> 第一次执行会：从国内镜像下载 Qwen3-0.6B → 导出 fp16 ONNX（opset 17，单文件内嵌权重 1.44 GB）→ 按 10 MB 切成 144 分块 → 写 `chunks.json` 清单。
>
> 前端启动后会自动读取 `downloaded_models/model-qwen3/`，所有路径已在 Vite 中间件中映射好，**不用改前端代码**。

```bash
# 安装 PyTorch + Hugging Face 生态 + ModelScope（国内镜像源，自动下载用）
pip install torch transformers huggingface_hub modelscope onnx onnxscript tqdm safetensors

# ======== Qwen3-0.6B（默认模型，推荐先跑通这个）========
# 方式 A：命令行友好的分步命令（逐条可观察，出错好定位）
python src/utils/model/setup_frontend.py           # 1) 复制 tokenizer 到 static/models/Xenova/qwen3-0.6b
python src/utils/model/export_qwen3_onnx.py        # 2) 导出 fp16 ONNX -> params_output/qwen3.onnx (≈1434.7 MB)
python src/utils/model/chunk_onnx.py  params_output/qwen3.onnx  downloaded_models/model-qwen3
                                                    # 3) 切 10 MB 分块 + chunks.json -> downloaded_models/model-qwen3/

# 方式 B：国内网络遇到 huggingface.co 无法访问时 → 优先走 ModelScope SDK 从阿里镜像下载，再导出+切分
python -c "from modelscope import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B', cache_dir='downloaded_models/.modelscope_cache', local_dir='downloaded_models/Qwen3-0.6B', ignore_file_pattern=['*.gguf'])"
python src/utils/model/export_qwen3_onnx.py
python src/utils/model/chunk_onnx.py  params_output/qwen3.onnx  downloaded_models/model-qwen3

# ======== Qwen3-4B（大模型，一键脚本：下载 → 导出 → 分卷 external data → 分块；峰值内存 ≈ 24 GB）========
python src/utils/model/setup_qwen3_4b.py
```

### 步骤 3 / 3：启动 Vite 开发服务器

```bash
npm run dev:clean
```

然后在浏览器打开：**http://localhost:5173**（或 http://127.0.0.1:5173）。
会看到顶部弹窗「Qwen3-0.6B 模型加载中」，走完这四个勾：

```
✓ WebGPU  ✓ 下载分块  ✓ 创建会话  ✓ 就绪
```

之后就能在输入框打字，实时看 Transformer 的嵌入、QKV、注意力矩阵、MLP、输出概率全流程动画了！

---

## 🤖 首次加载：模型分块自动下载机制

### 为什么有分块？
浏览器端 `onnxruntime-web` 直接加载 1.44 GB ONNX 单文件会遇到：
1. **HTTP 2GB 缓冲区限制**；
2. **WASM 32 位 2GB 堆上限**（会触发 `Aborted()`）；
3. **下载中断不可恢复**。

所以我们把它切成 **10 MB 一片**的 `qwen3.onnx.part0 … qwen3.onnx.part143`，前端 `fetchAndMergeChunks` 并行下载、并发写入 IndexedDB。下次打开页面直接从缓存读 144 块的 Blob，秒级合并、秒级挂载 WebGPU 会话。

### 三层自动兜底（再也不怕 404 了）

| 顺序 | 触发条件 | 机制 | 代码入口 |
|---|---|---|---|
| 1 | 正常路径（你按上面「步骤 2/3」生成过） | Vite 中间件 `serveDownloadedModels` 直接把 `/model-qwen3/*` → 映射到 `downloaded_models/model-qwen3/` 读磁盘 | `vite.config.ts` |
| 2 | 某一块不存在（手工删了、复制漏了） | Vite 中间件**懒下载**：自动尝试从 HF 镜像（`hf-mirror.com`）/ ModelScope 取该 chunk 的远程源，503 失败返回结构化错误码 `MODEL_CHUNK_NOT_AVAILABLE` | `src/server/model-download-manager.ts` → `ensureChunkFile()` |
| 3 | 2 返回 404/503 → 前端**自动改走服务端批量 prepare** | 前端发 `GET /api/model/prepare?dir=model-qwen3&concurrency=6` 触发后台并发下载，同时轮询 `/api/model/status`；加载进度 UI 会持续推送「服务端准备中 X/144 块」直到 stage=`ready`，然后重新走分块加载 | `src/utils/modelLoader.ts` → `serverPrepareAndPoll()` |

> 👆 这就是你之前遇到的 **`Failed to fetch /model-qwen3/qwen3.onnx.part0: 404 Not Found`** 的终极修复 —— 哪怕 `downloaded_models/` 是空的，只要联网、能访问国内镜像，npm run dev 后首次打开页面，**第 2 + 3 层组合拳会把 144 个分块自动补齐**，无需你去终端跑 Python。但更稳妥推荐先按步骤 2/3 在终端预生成（断点可复现，错误更直观）。

### 生成产物清单（验证是否完整）

生成成功后，你会看到以下文件：

```
downloaded_models/
├─ Qwen3-0.6B/                         ← HF/ModelScope 原始下载目录（safetensors 1.4 GB）
│   ├─ model.safetensors
│   ├─ config.json / generation_config.json
│   └─ tokenizer.json / tokenizer_config.json / merges.txt / vocab.json
└─ model-qwen3/                        ← Vite 中间件实际读取的分块目录
    ├─ chunks.json                     ← {"total": 144} （前端优先生效，分块数变更无需改代码）
    ├─ qwen3.onnx.part0                ← 10.0 MB
    ├─ qwen3.onnx.part1                ← 10.0 MB
    ├─ ...
    ├─ qwen3.onnx.part142              ← 10.0 MB
    └─ qwen3.onnx.part143              ← 尾块 ≈ 4.89 MB（1434.7 MB = 143 × 10 + 4.89）
```

以及前端直接从仓库 static 读取的 tokenizer（随仓库提供，无需再生成）：

```
static/models/Xenova/qwen3-0.6b/       ← @xenova/transformers 本地 tokenizer（已修复 merges 格式）
    ├─ tokenizer.json                  ← 5.2 MB
    ├─ tokenizer_config.json
    ├─ special_tokens_map.json
    └─ config.json                     ← model_type=qwen2（@xenova 词元加载器兼容别名）
```

---

## 🛠️ 项目脚本速查

### Node / NPM（前端）

| 命令 | 作用 |
|---|---|
| `npm install` | 安装所有 SvelteKit + Vite + onnxruntime-web 依赖 |
| `npm run dev` / `npm run dev:clean` | 启动 Vite 开发服务器（先自动杀掉旧占用的 5173 端口进程再开）；入口 http://localhost:5173 |
| `npm run build` | 生产构建产物到 `build/`（静态部署包，可用 gh-pages） |
| `npm run preview` | 本地预览 `build/` 构建产物 |
| `npm run check` | 类型检查（Svelte 5 + TypeScript） |
| `npm run lint` | Prettier + ESLint 检查，建议发 PR 前跑 |
| `npm run format` | Prettier 自动格式化 |
| `npm run deploy` | 用 `gh-pages` 发布 `build/` 到 gh-pages 分支 |

### Python（模型侧）

脚本路径统一在 `src/utils/model/`：

| 脚本 | 作用 | 依赖（pip install） |
|---|---|---|
| `setup_frontend.py` | 把 `downloaded_models/Qwen3-0.6B/` 里的 tokenizer 复制为 `static/models/Xenova/qwen3-0.6b/`，并**修复 merges 为 @xenova 兼容字符串格式**（否则报 `x.split is not a function`） | 无需额外 pip 依赖 |
| `export_qwen3_onnx.py [模型目录] [输出名]` | 加载 fp16 safetensors → 使用自定义 `Qwen3Explainer` 包装 2242 个注意力输出 + linear_output + all_logits → `torch.onnx.export(dynamo=False)` 导出**单文件内嵌权重 ONNX**（torch 2.13 兼容，强制 JIT tracing，避免新版 dynamo 把权重拆为 external data），默认 opset 17 | `torch`, `transformers`, `onnx`, `onnxscript` |
| `chunk_onnx.py <src.onnx> <dst_dir> [chunk_mb] [prefix]` | 按 10 MB（可调 chunk_mb）切片 → 写 `chunks.json`，chunk 名前缀默认 `qwen3.onnx.part`；Qwen3-4B external data 传 `prefix=qwen3.onnx.data.part` | 无额外依赖 |
| `setup_qwen3_4b.py` | Qwen3-4B 一键：下载 → 导出 → 分卷 external data → 切片 → chunks.json volumes 清单（峰值内存 ≥ 24 GB） | `torch`, `transformers`, `huggingface_hub`, `onnx` |
| `export_to_onnx.py` + `chunk.py` | GPT-2（休眠模型，同架构），从 HF 下载 gpt2 → 导出 → 切片写入 `downloaded_models/model-gpt2/` | `torch`, `transformers` |
| `qwen3_model.py` | `Qwen3Explainer` 主类：Embedding + 14×Qwen3Block(RMSNorm + GQA Attn + SwiGLU MLP + Residual) + Final RMSNorm + lm_head，与前端 ONNX 输出命名 1:1 对齐，`output_names()` 供 `torch.onnx.export` 绑定张量名 | `torch`, `transformers` |

---

## 🏗️ 项目结构

```
transformer-explainer-zh-qwen/
├─ src/
│  ├─ routes/                       ← SvelteKit 页面：主页 (+page) + InfoLens 页 (/infolens)
│  ├─ components/                   ← 可视化组件（Attention 矩阵、桑基图、滑块、权重弹窗…）
│  │   ├─ textbook/                 ← 教科书式讲解卡片（全部汉化）
│  │   └─ Popovers/                 ← 点击权重矩阵时弹出的帮助面板（全中文）
│  ├─ utils/
│  │   ├─ modelLoader.ts            ← 客户端模型加载核心（WebGPU 探测 + chunks.json 优先 + 分块合并 + 服务端 prepare 轮询回退）
│  │   ├─ fetchChunks.ts            ← IndexedDB 缓存 + 并发 fetch 分块 + 断点续传
│  │   └─ model/                    ← 上述 Python 脚本（下载、导出、切片）
│  ├─ server/
│  │   └─ model-download-manager.ts ← Vite 中间件调用的服务端懒下载 + 批量后台准备 + 进度持久化
│  ├─ store/index.ts                ← Svelte 5 store：会话 / 加载进度 / 选中模型 / 用户 UUID
│  ├─ constants/                    ← 教学例句 ex0~ex4、透明度/颜色变量
│  └─ styles/                       ← Tailwind + SCSS 全局样式
├─ static/
│  ├─ models/Xenova/{gpt2,qwen3-0.6b}/  ← @xenova/transformers 本地 tokenizer（随库提供）
│  ├─ article_assets/               ← 讲解文章插图（QKV、embedding、mlp …）
│  └─ preview/                      ← README 预览图
├─ vite.config.ts                   ← Vite 6 配置 + serve-downloaded-models 中间件（/model-qwen3 映射、/api/model 路由）
├─ svelte.config.js                 ← adapter-static（纯静态可部署）
├─ package.json                     ← Node ≥ 20，onnxruntime-web 1.23.0，@xenova/transformers 2.17.1
├─ .gitignore                       ← 已忽略：node_modules、downloaded_models、params_output、.svelte-kit、__pycache__
└─ README.md                        ← 本文档
```

---

## 📄 研究论文

原版 Transformer Explainer 发表于 **CHI 2026**，是迄今最完整的 LLM Transformer 交互可视化教学系统：

> [**Transformer Explainer: Learning LLM Transformers with Interactive Visual Explanation and Experimentations**](https://dl.acm.org/doi/pdf/10.1145/3772318.3791725)（CHI 2026）
> Aeree Cho, Grace C. Kim, Alexander Karpekov, Seongmin Lee, Alec Helbling, Benjamin Hoover, Zijie J. Wang, Minsuk Kahng, Duen Horng Chau.

```bibtex
@inproceedings{cho2026transformer,
  title     = {Transformer Explainer: Learning LLM Transformers with Interactive Visual Explanation and Experimentation},
  author    = {Cho, Aeree and Kim, Grace C and Karpekov, Alexander and Lee, Seongmin and Helbling, Alec and Hoover, Benjamin and Wang, Zijie J and Kahng, Minsuk and Chau, Duen Horng},
  booktitle = {Proceedings of the 2026 CHI Conference on Human Factors in Computing Systems},
  pages     = {1--21},
  year      = {2026}
}
```

---

## 🙏 致谢与署名

### 原版团队

Transformer Explainer 原版由佐治亚理工学院（Georgia Institute of Technology）Polo Club 团队创建：

**Aeree Cho** · **Grace C. Kim** · **Alexander Karpekov** · **Alec Helbling** · **Jay (Zijie J.) Wang** · **Seongmin Lee** · **Benjamin Hoover** · **Minsuk Kahng** · **Duen Horng (Polo) Chau**

没有他们的原始工作，本项目无从谈起。

### 汉化增强（本仓库）

**Yang Jie 杨婕**（上海市控江中学）—— 本项目汉化与增强主理人。
负责工作：全面汉化界面与教科书讲解、接入 Qwen3-0.6B / Qwen3-4B 真实大模型权重（ONNX + WebGPU EP 浏览器端推理），按真实 Qwen3 Pre-LN 架构移除 bias 展示、GQA/SwiGLU/RoPE 标注、实现三层自动下载兜底并端到端验证，使项目在中文课堂上做到开箱即用、零外网依赖也可演示。

---

## 📜 许可证

本项目代码在 **MIT License** 下开源（继承上游 poloclub/transformer-explainer），详见 [LICENSE](LICENSE)。

Qwen3 模型原始权重由阿里巴巴达摩院发布，遵守 **Qwen3 模型许可协议**（Apache 2.0 商用友好）：
- Hugging Face 发布页：<https://huggingface.co/Qwen/Qwen3-0.6B>
- ModelScope 国内镜像：<https://www.modelscope.cn/models/Qwen/Qwen3-0.6B>

---

## 💬 反馈与参与

- 任何 Bug / 新模型支持建议（例如 Llama-3.2-1B、Gemma-2-2B）/ 课堂应用心得 → **[开启新 Issue](https://github.com/yangzhiganlubobobing/transformer-explainer-zh-qwen/issues/new)**
- 欢迎 **PR 贡献**：新加语种 tokenizer、新分块托管 CDN 源（七牛 / 阿里 OSS）、打包成一键 Docker 镜像等均可
- 联系汉化作者：yangjie_050806 @ 163.com（问题请优先开 Issue，公开讨论更有助大家）

---

## 🔗 更多 AI 可视化教学工具

- [Diffusion Explainer](https://poloclub.github.io/diffusion-explainer) —— Stable Diffusion 文本→图像原理交互讲解
- [CNN Explainer](https://poloclub.github.io/cnn-explainer) —— 卷积神经网络每一层怎么走
- [GAN Lab](https://poloclub.github.io/ganlab) —— 生成对抗网络可视化实验场

> 把 Transformer Explainer 介绍给更多老师和同学，让每一个第一次听说「大模型」的人，都能在自己的电脑里亲眼看到它从 token 一步步算出下一个词的瞬间 ✨
