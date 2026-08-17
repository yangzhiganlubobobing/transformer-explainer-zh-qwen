import { writable, derived, readable } from 'svelte/store';
// 必须使用 'onnxruntime-web/webgpu' 子路径以启用 WebGPU EP（含 JSEP 构建的 WASM）
import * as ort from 'onnxruntime-web/webgpu';
import tailwindConfig from '../../tailwind.config';
import resolveConfig from 'tailwindcss/resolveConfig';
import { ex0 } from '~/constants/examples';
import { textPages } from '~/utils/textbookPages';

const { theme } = resolveConfig(tailwindConfig);

export const attentionHeadIdxTemp = writable(0);
export const attentionHeadIdx = writable(0);
export const blockIdxTemp = writable(0);
export const blockIdx = writable(0);
export const isOnBlockTransition = writable(false);

export const isOnAnimation = writable(false);

// Textbook state management
export const textbookCurrentPage = writable<number>(0);
export const textbookPreviousPage = writable<number>(-1);
export const textbookCurrentPageId = writable<string>(textPages[0].id);
export const textbookPreviousPageId = writable<string>('');
export const isTextbookOpen = writable<boolean>(true);

// is transformer running?
export const isModelRunning = writable(false);
export const isFetchingModel = writable(true);
export const isLoaded = writable(false);

export const inputTextExample = [
	// 中文示例（默认，模型就绪后实时推理；古诗续写场景）
	'天生我材必有用，',           // 默认示例：李白《将进酒》开头，续写观察下一个字
	// 英文示例（对应 ex0/ex1 缓存，模型未就绪时也可展示）
	'Data visualization empowers users to',
	'Artificial Intelligence is transforming the',
	// 中文示例（模型就绪后实时推理；涵盖词级分词、对话、文学等场景）
	'Transformer的由来?',        // 对话默认示例：与文章主题呼应
	'人工智能的未来在于',         // 科技续写
	'背诵出师表：'               // 文学（生僻词回退为单字分词，可观察分词差异）
];

const initialExIdx = 0;
export const selectedExampleIdx = writable<number>(initialExIdx);

// 生成模式：'continuation' = 续写补全（输入半句，预测下一个 token）；
// 'chat' = 对话问答（输入完整问题，模型生成回答）。
// 对话模式下用户一次性提完问题，配合多 token 生成观察模型回答时的状态。
export type GenMode = 'continuation' | 'chat';
export const genMode = writable<GenMode>('continuation');

// 续写模式示例（半句补全）。默认示例：李白《将进酒》
export const continuationExamples = [
	'天生我材必有用，',
	'床前明月光，',
	'人工智能的未来在于',
	'数据可视化让用户能够',
	'The capital of France is'
];
// 对话模式示例（完整问题，模型从回答开始逐字生成）。默认示例：呼应文章主题
export const chatExamples = [
	'Transformer的由来?',
	'什么是人工智能？',
	'中国首都是哪里？',
	'请解释什么是 Transformer',
	'如何学习编程？'
];
// 当前模式下的示例列表（InputForm 的示例下拉按此动态切换）
// 注意：保留 inputTextExample 以兼容 ex0/ex1 缓存映射逻辑

// 自回归生成 token 数量（1/10/100/自定义）。默认 1，与原行为一致。
// >1 时一次性生成多个 token，追加到输入框，最后做一次可视化前向推理。
export const genTokenCount = writable<number>(1);

// 多 token 生成完成后的结果（对象结构，供续写/对话两种模式分别消费）。
// InputForm 订阅它来更新输入框/对话（不经过 inputText store，避免触发 runModel 重新订阅）。
//  - fullText：续写模式下「输入 + 生成」的完整文本，用于填回输入框。
//  - appendedText：仅生成的文本，对话模式下用于追加为 assistant 消息。
// 设为 null 表示无待处理结果；InputForm 读取后会清空。
export type MultiTokenResult = { fullText: string; appendedText: string };
export const multiTokenResult = writable<MultiTokenResult | null>(null);

// 多 token 生成进度（供 UI 显示进度条）。null 表示未在生成。
export const genProgress = writable<{ step: number; total: number; appendedText: string } | null>(null);

// Req 3：本次推理「原始输入」的 token 数（生成边界）。
// tokens 数组 = 输入 + 已生成 token；inputTokenCount 标记输入结束位置，
// 之后的位置 [inputTokenCount, T-1] 即模型本轮生成的 token（DAG 生成节点）。
// 单 token 续写：inputTokenCount === tokens.length（无已生成 token，仅预测下一个 chip）。
// 由 runModel 在 tokenize 后设置；AttentionPanel 据此绘制 context-attribution DAG 的
// 逐生成 token 归因边（链式关联），而非只看最后一个预测词。
export const inputTokenCount = writable<number>(0);

// ---- 对话模式状态 ----
// 对话历史：{ role: 'user' | 'assistant', text: string }[]
export type ChatMessage = { role: 'user' | 'assistant'; text: string };
export const chatHistory = writable<ChatMessage[]>([]);
// 对话模式「已请求生成」守卫：handleSubmit(chat) 置 true，runModelOrCache 据此放行推理；
// multiTokenResult 响应式块和 isModelRunning 转换处重置 false。
// 防止切换到对话模式 / 防抖同步时自动触发模型生成回答（Req 3②）。
export const chatGenerationRequested = writable<boolean>(false);
// pendingAssistantNew：本轮是否要新建 assistant 消息（有用户输入=true，续接回答=false）
export const pendingAssistantNew = writable<boolean>(false);
// 修复1：对话回合结束标记 —— assistant 回答以 <|im_end|>/<|endoftext|> 收尾后置 true。
// 此时点「生成」且无新输入会被 UI 阻拦（视觉提示等待用户输入），防止模型从结束
// 标记后继续生成下一轮 user/other 角色内容。用户提交新消息 / 刷新 / 切模式时重置。
export const chatTurnEnded = writable<boolean>(false);

// ---- TAB 补全（Req 3⑤）----
// forceSingleToken：TAB 补全应始终只生成 1 个词元，不受 ×N 选择影响。
// handleTabComplete 置 true，runModelOrCache 读取后用 numTokens=1 覆盖并重置。
export const forceSingleToken = writable<boolean>(false);

// ---- 注意力观察（Req 2：InfoLens 重做）----
// 开启后在对话面板/续写演示面板上对 token 做注意力相关性深浅着色 + 箭头连线。
// 功能入口为 Topbar 中 Qwen 徽章右侧的放大镜图标。
// 充分利用本项目演示过程中已计算的 modelData.outputs 注意力张量，不额外触发模型推理。
export const attentionObservation = writable<boolean>(false);

// 显式声明为可空（InferenceSession | undefined）：
// releaseModel 时需 set(undefined) 重置；初始值也是 undefined。
// writable<ort.InferenceSession>() 推断为不可空类型，会导致 set(undefined) 报 ts2345。
export const modelSession = writable<ort.InferenceSession | undefined>(undefined);

/**
 * 模型加载进度（Req 10：Qwen3-0.6B 加载等待动效）。
 * ModelLoadingOverlay.svelte 订阅此 store，展示 4 阶段步骤指示器 + shimmer 进度条。
 *
 * stage 取值：
 *  - 'webgpu-check'   正在检测 WebGPU 是否可用
 *  - 'downloading'    正在下载/读取模型分块（144 块，约 1.44GB）
 *  - 'creating-session' 正在创建 ONNX InferenceSession（WebGPU EP 初始化）
 *  - 'ready'          加载完成（遮罩 1.2s 后淡出）
 *  - 'error'          加载失败（显示错误信息，提供重试入口）
 */
export type ModelLoadStage = 'idle' | 'webgpu-check' | 'downloading' | 'creating-session' | 'ready' | 'error';
export type ModelLoadProgress = {
	stage: ModelLoadStage;
	percent: number; // 0-100 总进度
	chunksLoaded: number;
	chunksTotal: number;
	error?: string;
};
export const modelLoadProgress = writable<ModelLoadProgress>({
	stage: 'idle',
	percent: 0,
	chunksLoaded: 0,
	chunksTotal: 0
});

// transformer model output
export const modelData = writable<ModelData>(ex0);
export const predictedToken = writable<Probability>();
export const tokens = writable<string[]>(ex0?.tokens);
export const tokenIds = writable<number[]>(ex0?.tokenIds);
// 字符级分组：每个显示字符对应哪些原始 token 的索引。
// 英文每 token 一组；中文把同字的多个字节 token 合并为一组（显示为一个字）。
export const tokenGroups = writable<number[][]>(ex0?.tokens?.map((_, i) => [i]) ?? []);

export const modelMetaMap: Record<string, ModelMetaData> = {
	// Qwen3-0.6B（默认）：28层 / 16查询头 / 8键值头(GQA) / hidden=1024 / head_dim=128
	// FFN(SwiGLU) 中间维 3072 / vocab 151936（修复2：演示公式按真实架构显示）
	'qwen3-0.6b': {
		layer_num: 28,
		attention_head_num: 16,
		dimension: 1024,
		head_dim: 128,
		kv_head_num: 8,
		intermediate_size: 3072,
		vocab_size: 151936,
		chunkTotal: 144,
		chunkDir: 'model-qwen3',
		name: 'Qwen3-0.6B',
		sizeLabel: '约1.44GB',
		// Qwen3 为 Pre-LN Transformer：QKV/输出投影/MLP 线性层均无 bias（RMSNorm 亦无）
		hasLinearBias: false
	},
	// Req 2：Qwen3-4B —— 同架构更大模型，同一套前端渲染（可视化由 layer_num/
	// attention_head_num/dimension 驱动，Qwen3 系列输出张量名一致）。
	// 36层 / 32查询头 / 8键值头(GQA) / hidden=2560 / head_dim=128 / FFN 9728 / vocab 151936。
	// 修复3（4B 加载方式）：fp16 约 8.1GB，超 ONNX protobuf 单文件 2GB 硬限制，
	// 不可能像 0.6B 那样「分块合并成单 buffer 喂 ORT」。改为官方外部数据格式：
	//   static/model-qwen3-4b/qwen3.onnx            （主文件：图结构，几 MB）
	//   static/model-qwen3-4b/qwen3.onnx.data.partN （权重单一 data 文件分块，≈50MB/块）
	//   static/model-qwen3-4b/chunks.json           （{"total": N} 清单，优先生效）
	// 由 setup_qwen3_4b.py 自动产出（导出 → 外部数据合并为单文件 → 分块）。
	// tokenizer 与 0.6B 完全相同（Qwen3 全系共享词表），无需额外下载。
	'qwen3-4b': {
		layer_num: 36,
		attention_head_num: 32,
		dimension: 2560,
		head_dim: 128,
		kv_head_num: 8,
		intermediate_size: 9728,
		vocab_size: 151936,
		chunkTotal: 163,
		chunkDir: 'model-qwen3-4b',
		externalData: true,
		name: 'Qwen3-4B',
		sizeLabel: '约8.1GB(fp16)',
		hasLinearBias: false
	},
	// GPT-2 系列（休眠，代码/资产保留，非破坏性替换）
	// 修复2：补齐 head_dim/kv_head_num/intermediate_size/vocab_size（GPT-2: FFN=4×hidden,
	// head_dim=hidden/heads, kv=查询头, vocab=50257 —— GPT-2 约定恰好成立）
	gpt2: {
		layer_num: 12,
		attention_head_num: 12,
		dimension: 768,
		head_dim: 64,
		kv_head_num: 12,
		intermediate_size: 3072,
		vocab_size: 50257,
		chunkTotal: 63,
		// 迁移修复：分块资产已从 static/model-v2/ 移至 downloaded_models/model-gpt2/
		// （63 块 ×10MB + chunks.json，与 model-qwen3 同一管理模式）。
		chunkDir: 'model-gpt2',
		chunkPrefix: 'gpt2.onnx.part',
		name: 'GPT-2',
		sizeLabel: '约630MB'
	},
	'gpt2-medium': {
		layer_num: 24,
		attention_head_num: 16,
		dimension: 1024,
		head_dim: 64,
		kv_head_num: 16,
		intermediate_size: 4096,
		vocab_size: 50257
	},
	'gpt2-large': {
		layer_num: 36,
		attention_head_num: 20,
		dimension: 1280,
		head_dim: 64,
		kv_head_num: 20,
		intermediate_size: 5120,
		vocab_size: 50257
	}
};

// selected token vector
export const highlightedToken = writable<HighlightedToken>({
	index: null,
	value: null,
	fix: false
});

export const highlightedHead = writable<HighlightedToken>({
	index: null,
	value: null,
	fix: false
});

// expanded block
export const expandedBlock = writable<ExpandedBlock>({ id: null });
export const isExpandOrCollapseRunning = writable(false);

// user input text
export const inputText = writable(inputTextExample[initialExIdx]);
// export const tokens = derived(inputText, ($inputText) => $inputText.trim().split(' '));

// selected model and meta data
const initialSelectedModel = 'qwen3-0.6b';
export const selectedModel = writable(initialSelectedModel);
export const modelMeta = derived(selectedModel, ($selectedModel) => modelMetaMap[$selectedModel]);

// Temperature setting
export const initialTemperature = 0.8;
export const temperature = writable(initialTemperature);

// Sampling
export const sampling = writable<Sampling>({ type: 'top-k', value: 5 });

// Prediction visual
export const highlightedIndex = writable(null);
export const finalTokenIndex = writable(null);

// Visual element style
export const rootRem = 16;
// Req 4：minVectorHeight 从 12 增大到 20。流式布局后超出视口内容可向下展示，
// 不需要极小的向量；过小的向量会让 token 标签文字（0.9rem≈14px）被垂直裁剪。
export const minVectorHeight = 20;
export const maxVectorHeight = 30;
export const maxVectorScale = 3.4;

export const vectorHeight = writable(0);
export const headContentHeight = writable(0);
export const headGap = { x: 5, y: 8, scale: 0 };

export const isBoundingBoxActive = writable(false);

export const predictedColor = theme.colors.purple[600];

// Interactivity
export const hoveredPath = writable();
export const hoveredMatrixCell = writable({ row: null, col: null });
export const weightPopover = writable();
export const tooltip = writable();

export const isMobile = readable(false, (set) => {
	if (typeof window !== 'undefined') {
		// Only run in browser environment
		const userAgent = navigator.userAgent.toLowerCase();
		set(/android|iphone|ipad|ipod/i.test(userAgent));
	}
	return () => {}; // Cleanup function
});

// User identification
export const userId = writable<string | null>(null);