# transformer-explainer-zh-qwen：Transformer 交互式讲解器（中文增强版）

Transformer Explainer（transformer-explainer-zh-qwen）是一个交互式可视化教学工具，帮助学习者直观理解 GPT 等文本生成模型中的 Transformer 工作原理。本仓库在其基础上完成**全面中文汉化**，并接入相对更新的大模型 **Qwen3-0.6B / Qwen3-4B 真实权重**在浏览器中实时推理：你可以输入自己的文本，实时观察 Transformer 内部各组件与运算如何协同预测下一个词元。原版体验地址 http://poloclub.github.io/transformer-explainer ，演示视频 https://youtu.be/TFUc41G2ikY 。<br/><br/>
[![MIT license](http://img.shields.io/badge/license-MIT-brightgreen.svg)](http://opensource.org/licenses/MIT)
[![arxiv badge](https://img.shields.io/badge/arXiv-2408.04619-red)](https://arxiv.org/abs/2408.04619)

<a href="https://youtu.be/TFUc41G2ikY" target="_blank"><img width="100%" src='https://github.com/user-attachments/assets/0a4d8888-6555-4df5-bc71-77f1299115c3'></a>

## 汉化增强署名

本项目由 **Yang Jie 杨婕**（来自上海市控江中学）汉化增强，接入相对更新的大模型（QWEN3-0.6B、QWEN3-4B）真实权重，以满足教学实战演示需求。

汉化增强主要内容包括：

- 界面、提示、帮助弹窗与讲解文章的全面中文汉化；
- 接入 Qwen3-0.6B（默认）与 Qwen3-4B 真实权重（ONNX，浏览器内 WebGPU 推理）；
- 权重演示弹窗按真实架构展示（GQA 键值头数、SwiGLU 中间维、词表大小等）；
- 按 Pre-LN Transformer 真实结构移除线性层 bias 的展示，并标注其原理说明。

## Live Demo

Try Transformer Explainer: http://poloclub.github.io/transformer-explainer

## Research Paper

[**Transformer Explainer: Learning LLM Transformers with Interactive Visual Explanation and Experimentations**](https://dl.acm.org/doi/pdf/10.1145/3772318.3791725).
Aeree Cho, Grace C. Kim, Alexander Karpekov, Seongmin Lee, Alec Helbling, Benjamin Hoover, Zijie J. Wang, Minsuk Kahng, Duen Horng Chau.
_Proceedings of the 2026 CHI Conference on Human Factors in Computing Systems._

## How to run locally

#### Prerequisites

- Node.js v20 or higher
- NPM v10 or higher

#### Steps

```bash
git clone https://github.com/poloclub/transformer-explainer.git
cd transformer-explainer
npm install
npm run dev
```

Then, on your web browser, access http://localhost:5173.

## Download Qwen3 Model Weights（模型权重需自行下载）

Qwen3 ONNX 推理权重体积巨大（0.6B ≈ 1.4GB、4B ≈ 8.2GB），**不在本仓库内**（`downloaded_models/` 已被 `.gitignore` 排除）。克隆后请自行运行脚本下载并生成到本机 `downloaded_models/` 目录，Vite 开发服务器会自动映射该目录（无需改前端代码）：

```bash
pip install torch transformers huggingface_hub onnx

# —— Qwen3-0.6B（默认模型，浏览器内推理约 1.4GB）——
# 1. 下载 HF 权重到 downloaded_models/Qwen3-0.6B（国内可先设 HF_ENDPOINT=https://hf-mirror.com）
huggingface-cli download Qwen/Qwen3-0.6B --local-dir downloaded_models/Qwen3-0.6B
# 2. 导出带注意力输出的 fp16 ONNX
python src/utils/model/export_qwen3_onnx.py
# 3. 切成 10MB 分块写入 downloaded_models/model-qwen3/
python src/utils/model/chunk_onnx.py

# —— Qwen3-4B（一键：下载 → 导出 → 分卷 → 分块，导出峰值内存约 24GB）——
python src/utils/model/setup_qwen3_4b.py

# —— GPT-2（休眠模型，约 0.63GB，同样由 downloaded_models/ 统一管理）——
# 分块原位于 static/model-v2/（曾入库），已迁至 downloaded_models/model-gpt2/ 并解除跟踪。
# 重新生成方式：
python src/utils/model/export_to_onnx.py   # 需先 pip install torch transformers（HF 下载 gpt2）
python src/utils/model/chunk.py            # 切成 10MB 分块 + chunks.json -> downloaded_models/model-gpt2/
```

完成后启动 `npm run dev`，在页面顶栏模型切换器中选择对应模型即可。tokenizer 体积小，已随仓库提供（`static/models/`），无需额外下载。

## Credits

Transformer Explainer was created by <a href="https://aereeeee.github.io/" target="_blank">Aeree Cho</a>, <a href="https://www.linkedin.com/in/chaeyeonggracekim/" target="_blank">Grace C. Kim</a>, <a href="https://alexkarpekov.com/" target="_blank">Alexander Karpekov</a>, <a href="https://alechelbling.com/" target="_blank">Alec Helbling</a>, <a href="https://zijie.wang/" target="_blank">Jay Wang</a>, <a href="https://seongmin.xyz/" target="_blank">Seongmin Lee</a>, <a href="https://bhoov.com/" target="_blank">Benjamin Hoover</a>, and <a href="https://poloclub.github.io/polochau/" target="_blank">Polo Chau</a> at the Georgia Institute of Technology.

中文汉化增强版（transformer-explainer-zh-qwen）由 **Yang Jie 杨婕**（上海市控江中学）制作并维护：全面汉化界面与讲解内容，接入 Qwen3-0.6B / Qwen3-4B 真实权重，以满足教学实战演示需求。

## Citation

```bibTeX
@inproceedings{cho2026transformer,
  title={Transformer Explainer: Learning LLM Transformers with Interactive Visual Explanation and Experimentation},
  author={Cho, Aeree and Kim, Grace C and Karpekov, Alexander and Lee, Seongmin and Helbling, Alec and Hoover, Benjamin and Wang, Zijie J and Kahng, Minsuk and Chau, Duen Horng},
  booktitle={Proceedings of the 2026 CHI Conference on Human Factors in Computing Systems},
  pages={1--21},
  year={2026}
}
```

## License

The software is available under the [MIT License](https://github.com/poloclub/transformer-explainer/blob/main/LICENSE).

## Contact

If you have any questions, feel free to [open an issue](https://github.com/poloclub/transformer-explainer/issues/new/choose) or contact [Aeree Cho](https://aereeeee.github.io/) or any of the contributors listed above.

## More AI explainers to check out

- [**Diffusion Explainer**](https://poloclub.github.io/diffusion-explainer) for learning how Stable Diffusion transforms text prompt into image
- [**CNN Explainer**](https://poloclub.github.io/cnn-explainer)
- [**GAN Lab**](https://poloclub.github.io/ganlab) for playing with Generative Adversarial Networks in browser
