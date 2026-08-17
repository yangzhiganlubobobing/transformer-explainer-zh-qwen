// Google Tag Manager / 分析数据层：原项目各组件直接使用 window.dataLayer，
// 在此全局声明类型，避免 TS 报 "Property 'dataLayer' does not exist on type 'Window'"。
interface Window {
	dataLayer: any[];
}

// Google Analytics gtag global
declare const gtag: (...args: any[]) => void;

type Flow = {
	type?: 'path' | 'node';
	id: string;
	from?: string;
	to?: string;
	match?: boolean;
	arrow?: boolean;
	anchor?: { from?: 'l' | 'r' | 't' | 'b'; to?: 'l' | 'r' | 't' | 'b' };
	stroke?: { width?: number };
	transition?: gsap.TweenVars & { position?: gsap.Position };
	curve?: 'vh' | 'hv';
};

type MatrixData = number[][];

type ModelMetaData = {
	layer_num: number;
	attention_head_num: number;
	dimension: number;
	chunkTotal?: number;
	// Req 2：模型切换支持 —— 分块子目录名（downloaded_models/<chunkDir>/<chunkPrefix>N，
	// dev 下由 vite 中间件映射为 /<chunkDir>/...）。缺省 'model-qwen3'（Qwen3-0.6B 默认）。
	chunkDir?: string;
	// 分块文件名前缀（含 .onnx.part，前端拼 URL 用）。缺省 'qwen3.onnx.part'；
	// GPT-2 系列为 'gpt2.onnx.part'（迁移修复：资产移至 downloaded_models/model-gpt2/）。
	chunkPrefix?: string;
	// 修复2（公式维度与真实模型一致）：以下四项驱动演示公式/形状标签，
	// 不再沿用 GPT-2 的 dimension*4 / vocab 50257 / hidden÷heads 等错误推导。
	head_dim: number; // 每个注意力头的维度（Qwen3 显式配置 128；GPT-2=hidden/heads）
	kv_head_num: number; // 键值头数（GQA；Qwen3 为 8，GPT-2 与查询头相同）
	intermediate_size: number; // FFN 中间维度（GPT-2=4×hidden；Qwen3 SwiGLU 独立配置）
	vocab_size: number; // 词表大小（GPT-2=50257；Qwen3 全系=151936）
	// 修复3（4B）：ONNX protobuf 单文件硬限制 2GB，超过该体积的模型（如 Qwen3-4B 8.1GB）
	// 必须用「主文件(小) + 单一外部数据文件」格式（transformers.js 官方 ONNX 仓库同款）。
	// true 时加载器走 externalData 分支：
	//   主文件  downloaded_models/<chunkDir>/qwen3.onnx        （图结构，几 MB，直接 fetch）
	//   权重块  downloaded_models/<chunkDir>/qwen3.onnx.data.partN（分块下载合并后经 ORT 的
	//           session option externalData:[{path:'qwen3.onnx.data',data}] 挂载）
	externalData?: boolean;
	// 展示名与体积标签（ModelLoadingOverlay / Topbar 徽章动态显示）
	name?: string;
	sizeLabel?: string;
	// 线性层是否带偏置（bias）：GPT-2 为 true；Qwen3 为 Pre-LN Transformer，
	// QKV/输出投影与 MLP 全部线性层均已取消 bias（RMSNorm 亦无 bias），故为 false。
	// false 时权重弹窗隐藏偏置矩阵与公式 +Bias 项，并展示无偏置原理说明。
	hasLinearBias?: boolean;
};

type HighlightedToken = {
	index: number | string | null;
	value?: string | null;
	fix?: boolean;
};

type HighlightedHead = {
	index: number | string | null;
	value?: string | null;
	fix?: boolean;
};

type ExpandedBlock = { id: number | string | null };

type Probability = {
	rank: number;
	tokenId: number;
	token: string;
	logit: number;
	scaledLogit: number;
	expLogit: number;
	probability: number;
	topKLogit?: number;
	topPProbability?: number;
	cumulativeProbability?: number;
	cutoffIndex?: number;
};
type Probabilities = Probability[];
type ModelData = {
	logits: number[];
	outputs: Record<string, { data: number[][]; dims?: number[]; size?: number }>;
	probabilities: Probabilities;
	sampled: Probability;
	// 每 token 惊讶度 surprisal_i = -log2(p(token_i | 前文))，来自 all_logits([1,T,vocab])。
	// 仅在 attentionObservation 开启时由 getData 计算（对齐 InfoLens informative 着色）。
	// undefined 表示未计算（面板关闭或 all_logits 不可用），AttentionPanel 此时回退到注意力引用度代理。
	surprisal?: number[];
};

type Sampling = { type: 'top-k' | 'top-p'; value: number };
