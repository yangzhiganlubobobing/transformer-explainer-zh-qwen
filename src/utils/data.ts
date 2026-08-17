import { PreTrainedTokenizer } from '@xenova/transformers';
// 必须使用 'onnxruntime-web/webgpu' 子路径以启用 WebGPU EP（含 JSEP 构建的 WASM）
import * as ort from 'onnxruntime-web/webgpu';
import {
	modelData,
	tokens,
	tokenIds,
	tokenGroups,
	isModelRunning,
	predictedToken,
	modelSession,
	modelMeta,
	blockIdx,
	multiTokenResult,
	genProgress,
	inputTokenCount,
	attentionObservation
} from '~/store';
import { get } from 'svelte/store';
import { reshapeArray } from './array';
import { showFlowAnimation } from './animation';

export const fakeRunWithCachedData = async ({
	cachedData,
	tokenizer,
	temperature,
	sampling
}: {
	cachedData: any;
	tokenizer: PreTrainedTokenizer;
	temperature: number;
	sampling: Sampling;
}) => {
	isModelRunning.set(true);

	modelData.set(cachedData);
	tokens.set(cachedData.tokens);
	tokenIds.set(cachedData.tokenIds);
	// 缓存数据为英文示例，每 token 单独一组（不合并）
	tokenGroups.set(cachedData.tokens?.map((_: string, i: number) => [i]) ?? []);
	// Req 3：缓存/演示数据无生成 token，边界 = tokens.length（仅预测 chip 一跳）。
	inputTokenCount.set(cachedData.tokens?.length ?? 0);

	setTimeout(async () => {
		await showFlowAnimation(cachedData.tokens.length, true);
		adjustTemperature({
			tokenizer,
			logits: cachedData.logits,
			temperature,
			sampling
		});
		isModelRunning.set(false);
	}, 0);
};

/**
 * 仅分词（不运行模型）：tokenizer 就绪但模型未下载完成时调用，
 * 用输入框当前文本填充 tokens/tokenIds/tokenGroups，
 * 让初始 token 条与输入框中文示例保持一致（Req 2）。
 *
 * 不设置 modelData（保持 ex0 英文缓存），避免空 logits 导致 ProbabilityBars 崩溃。
 * 模型就绪后 runModel 会用真实推理结果覆盖这些 store。
 */
export const tokenizeOnly = async (tokenizer: PreTrainedTokenizer, input: string) => {
	try {
		const text = input === '' ? ' ' : input;
		const { token_ids, input_tokens, token_groups } = await getTokenization(tokenizer, text);
		tokens.set(input_tokens);
		tokenIds.set(token_ids);
		tokenGroups.set(token_groups);
	} catch (e) {
		console.warn('[tokenizeOnly] 分词失败（非致命）：', e);
	}
};

/**
 * 清空模型输出数据（Req 4）：模式切换/重置时调用，避免旧注意力矩阵、logits、
 * 概率分布残留在网络演示中产生「乱七八糟的网络形状」。
 *
 * 同时清空 predictedToken，避免上一上下文的预测词元串到新上下文。
 * 仅在非生成状态下调用（调用方已用 isModelRunning 守卫）。
 */
export const clearModelData = () => {
	modelData.set({ logits: [], outputs: {}, probabilities: [], sampled: null as any, surprisal: [] });
	predictedToken.set(null as any);
};

export const runModel = async ({
	tokenizer,
	input,
	temperature,
	sampling,
	numTokens = 1,
	genMode = 'continuation'
}: {
	tokenizer: PreTrainedTokenizer;
	input: string;
	temperature: number;
	sampling: Sampling;
	// 自回归生成 token 数（默认 1，与原行为一致；>1 时一次性生成多个 token）
	numTokens?: number;
	// 生成模式：continuation（续写）/ chat（对话）。
	// 对话模式即使 numTokens=1 也走多 token 路径，以设置 multiTokenResult 触发 assistant 消息追加；
	// 续写模式 ×1 走单 token 路径（仅显示 predicted token 供 TAB 补全，不立即追加）。
	genMode?: 'continuation' | 'chat';
}) => {
	try {
	isModelRunning.set(true);

	const { token_ids, input_tokens, token_groups } = await getTokenization(
		tokenizer,
		input === '' ? ' ' : input
	);

	let isOneTokenAdded: boolean;
	tokens.set(input_tokens);
	tokenGroups.set(token_groups);
	tokenIds.update((prev) => {
		isOneTokenAdded =
			prev.length === token_ids.length - 1 && prev.every((id, idx) => id === token_ids[idx]);
		return token_ids;
	});

	// ---- 多 token 自回归生成 ----
	// 当 numTokens > 1：循环生成 N 个 token（含防重复），追加到输入文本，
	// 最后再做一次单 token 前向推理供可视化（attention/embedding 矩阵）。
	// 这样可视化始终对应"输入 + 已生成 N token"后的状态，与单 token 模式一致。
	// 对话模式（genMode==='chat'）即使 numTokens=1 也走此路径：必须设置 multiTokenResult
	// 才能触发 InputForm 的 assistant 消息追加（Req 3②）。续写 ×1 走单 token 路径以支持 TAB 补全。
	if (numTokens > 1 || genMode === 'chat') {
		genProgress.set({ step: 0, total: numTokens, appendedText: '' });
		const generated = await autoRegressiveGenerate({
			tokenizer,
			initTokenIds: token_ids,
			numTokens,
			temperature,
			sampling,
			onProgress: (state) => {
				genProgress.set({
					step: state.step,
					total: state.total,
					appendedText: state.appendedText
				});
			}
		});
		genProgress.set(null);

		// Req 1：用真实 token id 序列做最终前向推理，避免「重新分词显示文本」导致子词
		// 片段乱码（如 "Ġå¤"/"ľ"）。formatTokenForDisplay 对部分 token 会做 [换行] 等替换，
		// 把替换后的文本再喂给 tokenizer 重新分词会产生与原序列不同的子词片段，显示为乱码。
		// 这里直接复用 initTokenIds + generated.tokenIds，保证 token 条与模型输入一致。
		const newTokenIds = [...token_ids, ...generated.tokenIds];
		const newTokens = newTokenIds.map((id) => formatTokenForDisplay(tokenizer, id));
		const newGroups = newTokenIds.map((_, i) => [i]);
		// Req 3：记录生成边界——newTokens 1:1 对应 newTokenIds（字节级），
		// 输入部分占前 token_ids.length 个，其后为本轮生成 token（DAG 生成节点）。
		inputTokenCount.set(token_ids.length);

		// Req 5 修复：不在此时设置 tokens/tokenIds/tokenGroups —— 须等待 getData 返回后
		// 与 modelData.set 在同一同步块内一起设置，避免出现「token 数已更新到 N+100 但
		// 注意力矩阵仍是旧 [N][N]」的时序空窗。该空窗内 computeAttentionRelevance 因
		// mat[N+99] 不存在而返回 null，注意力面板瞬间清空，用户看到「前 100 token 没了」。
		const { logits: rawLogits, outputs, surprisal } = await getData(newTokenIds);
		// 复制到可写数组，应用防重复（保持与生成阶段一致）
		const logits = Array.from(rawLogits);
		applyAntiRepetition(logits, newTokenIds, tokenizer);

		const mergedOutputs = mergeAttentionOutputs(outputs, newGroups);
		const { probabilities, sampled } = getProbabilities({
			tokenizer,
			logits,
			sampling,
			temperature
		});

		// 同步块内一次性设置所有 store：Svelte 会批量处理，computeAttentionRelevance
		// 看到的 $tokens 与 $modelData 维度始终匹配，注意力面板无空窗。
		// surprisal 来自 getData 的 all_logits（attentionObservation 开启时），与 tokens 同长。
		modelData.set({ logits, outputs: mergedOutputs, probabilities, sampled, surprisal });
		tokens.set(newTokens);
		tokenGroups.set(newGroups);
		tokenIds.set(newTokenIds);

		// 通知 InputForm 更新输入框/对话显示（对象结构：续写用 fullText，对话用 appendedText）。
		// appendedText 用真实解码文本（保留换行/空格，不含 [换行] 占位），供续写输入框与对话气泡使用。
		const appendedRaw = generated.tokenIds.map((id) => decodeTokenFromVocab(tokenizer, id)).join('');
		// Req 3①：续写模式若输入不以空白结尾，去除生成文本前导空白（BPE "Ġ" 前缀解码为空格，
		// 在中文场景下会在上一字位置错误插入空格）。
		// 对话模式（genMode==='chat'）保留原样：assistant 文本独立成气泡，前导空格无影响，
		// 且首字若是换行/空格（如 "?" 后的自然续接），保留可让用户知道模型确实在生成。
		let appendedText: string;
		if (genMode === 'chat') {
			appendedText = appendedRaw;
		} else {
			const prevEndsWithSpace = input.length > 0 && /\s$/.test(input);
			appendedText = prevEndsWithSpace ? appendedRaw : appendedRaw.replace(/^\s+/, '');
		}
		const fullText = (input === ' ' ? '' : input) + appendedText;
		multiTokenResult.set({ fullText, appendedText });

		setTimeout(async () => {
			try {
				await showFlowAnimation(newTokens.length, false);
			} catch (animErr) {
				console.error('[debug] showFlowAnimation error (non-fatal, multi)', animErr);
			}
			predictedToken.set(sampled);
			isModelRunning.set(false);
		}, 0);
		return;
	}

	// ---- 单 token 生成（原逻辑 + 防重复）----
	const { logits: rawLogits, outputs, surprisal: rawSurprisal } = await getData(token_ids);
	// 复制到可写数组（rawLogits 可能是只读 Float32Array 视图），再应用防重复。
	// 防重复三件套修复「霜霜」「出出师师表表」等连续重复 bug：
	//  1. 重复惩罚 2. 禁止重复 n-gram 3. 连续相同 token 硬禁令（标点/数字除外）
	const logits = Array.from(rawLogits);
	applyAntiRepetition(logits, token_ids, tokenizer);

	// 把字节级 attention 矩阵（[N][N]，N=token_ids.length）按字符分组合并为
	// 字符级矩阵（[M][M]，M=input_tokens.length），使显示与 attention 矩阵维度一致。
	const mergedOutputs = mergeAttentionOutputs(outputs, token_groups);
	// surprisal 同为字节级，按 token_groups 聚合到字符显示级（与 tokens 同长）。
	const surprisal = mergeSurprisalByGroups(rawSurprisal, token_groups);

	const { probabilities, sampled } = getProbabilities({ tokenizer, logits, sampling, temperature });

	modelData.set({ logits, outputs: mergedOutputs, probabilities, sampled, surprisal });
	// Req 3：单 token 续写——tokens 即输入，无已生成 token，边界 = tokens.length。
	// AttentionPanel 仅画「上下文 → 预测 chip」一跳归因。
	inputTokenCount.set(input_tokens.length);

	// To ensure the animation starts after all elements have been rendered
	setTimeout(async () => {
		try {
			await showFlowAnimation(input_tokens.length, isOneTokenAdded);
		} catch (animErr) {
			console.error('[debug] showFlowAnimation error (non-fatal)', animErr);
		}
		predictedToken.set(sampled);
		// setPredictedTokenForAnimation(probabilities, sampled, sampling);

		isModelRunning.set(false);
	}, 0);
	} catch (err) {
		console.error('[debug] runModel ERROR', err);
		isModelRunning.set(false);
	}
};

const setPredictedTokenForAnimation = (
	probabilities: Probabilities,
	sampled: Probability,
	sampling: Sampling
) => {
	let delay = 10;
	let topK = probabilities.slice(0, sampling.value);
	let animationTokens = [...topK, ...topK.slice(sampled.rank).reverse()];

	for (let i = 0; i < animationTokens.length; i++) {
		setTimeout(() => {
			predictedToken.set(animationTokens[i]);
		}, i * delay);
	}
};

export const adjustTemperature = async ({
	tokenizer,
	logits,
	temperature,
	sampling
}: {
	tokenizer: PreTrainedTokenizer;
	logits: number[];
	temperature: number;
	sampling: Sampling;
}) => {
	const { probabilities, sampled } = getProbabilities({ tokenizer, logits, sampling, temperature });

	modelData.update((d) => ({ ...d, probabilities, sampled }));

	predictedToken.set(sampled);
	// setPredictedTokenForAnimation(probabilities, sampled, sampling);
};

export const getTokenization = async (tokenizer: PreTrainedTokenizer, input: string) => {
	const token_ids = tokenizer.encode(input);
	const { display: input_tokens, groups: token_groups } = getDisplayTokens(
		tokenizer,
		token_ids,
		input
	);

	return {
		token_ids,
		input_tokens,
		token_groups
	};
};

/**
 * 判断 token 字符串是否为标点或数字（此类 token 允许连续重复，不触发硬禁令）。
 * 自然语言中标点（如 。，！？…）和数字（如 1, 2, 3, 二〇二四）可合法重复，
 * 若一律禁止会破坏正常文本生成，故作为「连续相同 token 硬禁令」的例外。
 */
function isPunctuationOrNumber(tokenStr: string): boolean {
	if (!tokenStr) return false;
	// 去除 formatTokenForDisplay 可能附加的占位标记（如 [换行]）
	const trimmed = tokenStr.trim();
	if (!trimmed) return false;
	// 纯数字（阿拉伯数字、全角数字、中文数字）
	if (/^[\d０-９零一二三四五六七八九十百千万壹贰叁肆伍陆柒捌玖拾佰仟万亿两]+$/.test(trimmed)) {
		return true;
	}
	// 标点（中英文常见标点）
	if (
		/^[。，！？、；：""''（）【】《》〈〉「」『』…—·•·,\.\!\?\;\:\'\"\(\)\[\]\{\}<>\-\–—~`@#$%^&*_+=|\\/]+$/.test(
			trimmed
		)
	) {
		return true;
	}
	return false;
}

/**
 * 防重复三件套（修复「霜霜」「出出师师表表」等中文连续重复 bug）：
 *  1. 重复惩罚（repetition_penalty）：对 historyTokenIds 中出现过的 token 的 logit 做除法衰减
 *     （正 logit 除以 penalty，负 logit 乘以 penalty，保持符号一致，与 HF Transformers 标准实现一致）。
 *  2. 禁止重复 n-gram（no_repeat_ngram_size）：硬性禁止生成会形成已出现 n-gram 的 token，
 *     从源头阻断「X Y X Y X Y」式周期性重复。
 *  3. 连续相同 token 硬禁令：若候选 token == 末位 token 且该 token 非标点/数字，直接置 -Infinity，
 *     阻断「霜霜」「表表」式紧邻重复（repetition_penalty 单独不足以阻止强重复倾向）。
 *
 * 原地修改 logits 并返回。
 */
function applyAntiRepetition(
	logits: number[] | Float32Array,
	historyTokenIds: number[],
	tokenizer: any,
	options: {
		repetitionPenalty?: number;
		noRepeatNgramSize?: number;
		banConsecutiveIdentical?: boolean;
	} = {}
): void {
	const repetitionPenalty = options.repetitionPenalty ?? 1.3;
	const noRepeatNgramSize = options.noRepeatNgramSize ?? 3;
	const banConsecutiveIdentical = options.banConsecutiveIdentical ?? true;
	const vocab = logits.length;

	// 1. 重复惩罚
	if (repetitionPenalty > 1 && historyTokenIds.length > 0) {
		const seen = new Set<number>(historyTokenIds);
		for (const id of seen) {
			if (id < 0 || id >= vocab) continue;
			if (logits[id] > 0) {
				logits[id] = logits[id] / repetitionPenalty;
			} else {
				logits[id] = logits[id] * repetitionPenalty;
			}
		}
	}

	// 2. 禁止重复 n-gram
	if (noRepeatNgramSize > 0 && historyTokenIds.length >= noRepeatNgramSize) {
		const n = noRepeatNgramSize;
		const suffixLen = n - 1;
		const suffixStart = historyTokenIds.length - suffixLen;
		const banned = new Set<number>();
		for (let i = 0; i <= historyTokenIds.length - n; i++) {
			let match = true;
			for (let j = 0; j < suffixLen; j++) {
				if (historyTokenIds[i + j] !== historyTokenIds[suffixStart + j]) {
					match = false;
					break;
				}
			}
			if (match) {
				banned.add(historyTokenIds[i + suffixLen]);
			}
		}
		for (const id of banned) {
			if (id >= 0 && id < vocab) logits[id] = -Infinity;
		}
	}

	// 3. 连续相同 token 硬禁令（标点/数字除外）
	// 这是阻止「霜霜」式紧邻重复的关键：即便 repetition_penalty 衰减后该 token 仍可能是 top-1，
	// 硬禁令直接将其排除，强制模型选择不同的下一个 token。
	if (banConsecutiveIdentical && historyTokenIds.length > 0) {
		const lastId = historyTokenIds[historyTokenIds.length - 1];
		if (lastId >= 0 && lastId < vocab) {
			const lastTokenStr = formatTokenForDisplay(tokenizer, lastId);
			if (!isPunctuationOrNumber(lastTokenStr)) {
				logits[lastId] = -Infinity;
			}
		}
	}
}

/**
 * 多 token 自回归生成（用于「生成 N 个 token」功能）。
 * 逐步贪心解码 + 防重复三件套，每步让出 UI 线程保证响应。
 * 与 generateContinuation 不同：此处用采样（受 temperature/sampling 控制），
 * 并返回生成的 token 字符串列表（供 UI 追加到输入框），不涉及注意力关联表。
 */
async function autoRegressiveGenerate({
	tokenizer,
	initTokenIds,
	numTokens,
	temperature,
	sampling,
	onProgress
}: {
	tokenizer: PreTrainedTokenizer;
	initTokenIds: number[];
	numTokens: number;
	temperature: number;
	sampling: Sampling;
	onProgress?: (state: { appendedText: string; step: number; total: number }) => void;
}): Promise<{ tokens: string[]; tokenIds: number[] }> {
	const session = get(modelSession);
	if (!session) throw new Error('Model session is not initialized.');

	const currentIds = [...initTokenIds];
	const generatedTokens: string[] = [];
	const generatedIds: number[] = [];

	for (let step = 0; step < numTokens; step++) {
		const T = currentIds.length;
		const inputTensor = new ort.Tensor('int64', currentIds, [1, T]);
		// 仅需 linear_output（无需 attention 张量，加速生成循环）
		const results = await session.run({ input: inputTensor }, ['linear_output']);

		const rawLogits = (results['linear_output'] as any).data as ArrayLike<number>;
		const vocab = rawLogits.length;
		// 复制到可写数组
		const logits = new Float32Array(vocab);
		for (let v = 0; v < vocab; v++) logits[v] = rawLogits[v];

		// 应用防重复三件套
		applyAntiRepetition(logits, currentIds, tokenizer);

		// 通过 getProbabilities 采样（受 temperature/sampling 控制，与单 token 模式一致）
		const logitsArr = Array.from(logits);
		const { sampled } = getProbabilities({
			tokenizer,
			logits: logitsArr,
			sampling,
			temperature
		});

		const nextId = sampled.tokenId;
		const nextToken = formatTokenForDisplay(tokenizer, nextId);

		generatedTokens.push(nextToken);
		generatedIds.push(nextId);
		currentIds.push(nextId);

		// 结束标记提前停止（Req 1）：模型生成 <|endoftext|> / <|im_end|> 即本回合结束。
		// 当前批次可能只生成了部分 token —— 保留结束标记本身（对话模式 chatContext 拼接
		// 需要它），但不再继续采样，等待用户新输入后才开始下一回合。
		if (nextToken === '<|endoftext|>' || nextToken === '<|im_end|>') {
			if (onProgress) {
				onProgress({
					appendedText: generatedTokens.join(''),
					step: step + 1,
					total: numTokens
				});
			}
			break;
		}

		if (onProgress) {
			onProgress({
				appendedText: generatedTokens.join(''),
				step: step + 1,
				total: numTokens
			});
		}

		// 让出 UI 线程一帧，保证按钮/动画可响应
		await new Promise<void>((resolve) => {
			if (typeof requestAnimationFrame === 'function') {
				requestAnimationFrame(() => resolve());
			} else {
				setTimeout(resolve, 0);
			}
		});
	}

	return { tokens: generatedTokens, tokenIds: generatedIds };
}

/**
 * 计算每个 token 的可读显示文本。
 * Qwen3-0.6B 的 BPE 词表原生覆盖中英文：每个汉字/词片都是独立的原子 token，
 * 逐 token decode 即可得到完整可读文本，无需 GPT-2 那种字节级 BPE 的拆字回退。
 * 因此每个 token 单独成组（1:1），attention 矩阵无需按字符合并。
 */
function getDisplayTokens(
	tokenizer: any,
	token_ids: number[],
	input: string
): { display: string[]; groups: number[][] } {
	const display = token_ids.map((id) => formatTokenForDisplay(tokenizer, id));
	const groups = token_ids.map((_, i) => [i]);
	return { display, groups };
}

/**
 * 把 [N][N] 的 attention 矩阵按 token 分组合并为 [M][M]（M = groups.length）。
 * 对每个字符组 (i, j)：把所有 r∈group[i], c∈group[j] 的有限值求和；
 * 若全为 -Infinity（掩码区）则保持 -Infinity。
 */
function mergeMatrix(matrix: number[][], groups: number[][]): number[][] {
	return groups.map((rowGroup) =>
		groups.map((colGroup) => {
			let sum = 0;
			let hasFinite = false;
			for (const r of rowGroup) {
				for (const c of colGroup) {
					const v = matrix[r]?.[c];
					if (Number.isFinite(v)) {
						sum += v;
						hasFinite = true;
					}
				}
			}
			return hasFinite ? sum : -Infinity;
		})
	);
}

/**
 * 合并 modelData.outputs 中所有 attention 矩阵为字符级。
 * outputs 的每个值形如 { data: number[][] }，对二维矩阵按 groups 合并。
 */
function mergeAttentionOutputs(outputs: any, groups: number[][]): any {
	if (!groups || groups.length === 0) return outputs;
	const merged: any = {};
	for (const [key, val] of Object.entries(outputs)) {
		const data = (val as any)?.data;
		if (Array.isArray(data) && Array.isArray(data[0]) && !Array.isArray(data[0][0])) {
			merged[key] = { data: mergeMatrix(data, groups) };
		} else {
			merged[key] = val;
		}
	}
	return merged;
}

/**
 * 注意力观察（InfoLens 风格重构）—— 充分利用演示过程中已计算的注意力张量。
 *
 * 严格对齐 InfoLens 的两套可视化概念：
 *  ① context-attribution DAG（causal_flow）：上下文 token → 每个「生成 token」的归因边，
 *     边筛选复刻 genAttributeDagPreprocess.ts 的 top-p(0.7) + 阈值(0.1) 剪枝。
 *     关键修正：不再只看「最后一个预测词」，而是对每个生成 token（含预测 chip）各自做归因，
 *     自然形成 Y → X₁ → X₂ → … 的链式 DAG（InfoLens 的链式关联即多生成步归因的图结构，
 *     而非独立的 chain 画法）。对话/续写多轮都能展现历史积累。
 *  ② highlight informative parts（analysis）：用 surprisal 风格红色（rgba(255,71,64,α)，
 *     SurprisalColorConfig：SURPRISAL_RED_RGB=255,71,64，SURPRISAL_MAX_ALPHA=0.7）着色上下文 token。
 *
 *     InfoLens 原版用「token 惊讶度」-log2(p(token|前文)) 驱动 α（每个 token 自身的信息量）。
 *     本项目 ONNX 模型的 linear_output 仅暴露【末位】logits（非 [1,T,vocab] 全位置），
 *     无法从单次前向拿到每个上下文 token 的预测概率；逐前缀重跑 O(T) 次代价过高。
 *     故采用「注意力引用度」作代理：relevance[i] = Σ_{p∈生成步} mat[p][i]（被后续生成 token
 *     反复引用的上下文 token）。语义上从「token 自身信息量」转为「模型生成时依赖的程度」，
 *     二者都是「informative」的合理度量；α=(rel/maxRel)^0.7*0.7 用幂曲线拉开对比度。
 *
 * 因果归因方向：From 上下文 → To 生成/预测 token（与 InfoLens genAttributeDagGraphEdges 一致）。
 *  - relevance[i] = Σ_{p∈生成步, p>i} mat[p][i]：token i 被后续生成 token 引用的总注意力，
 *    归一化作「informative」底色深浅（自注意力 p=i 不计入，避免生成 token 自染色）。
 *  - edges：每个生成 token p 的入边（上下文 token → p），按 top-p 0.7 + 阈值 0.1 自适应筛选。
 *  - chipEdges：预测 chip（位置 T，不在矩阵中）用 mat[T-1] 作代理，画「上下文 → 下一个预测」。
 *
 * 层选择策略：优先末层（layer_num - 1）注意力——末层最贴近最终预测，因果归因最直观；
 * 末层张量未就绪时回退到当前 blockIdx，再回退到第 0 层。
 * +page.svelte 在 attentionObservation 开启时会主动 fetchAttentionForLayer(末层) 补齐张量。
 *
 * 不触发任何新的模型推理，仅消费 runModel/fetchAttentionForLayer 已填充的数据。
 */
// InfoLens 边筛选常量（genAttributeDagEdgeDisplay.ts / genAttributeDagPreprocess.ts）
const DAG_EDGE_MIN_NORMALIZED_SCORE = 0.1;
const DAG_EDGE_TOP_P_COVERAGE = 0.7;
const DAG_EDGE_TOP_N = 10;
// 单次面板最多为多少个生成 token 画归因边（避免 ×100 时边过密看不清）。
// 超出时只画最近的 MAX_EDGE_TARGETS 个生成 token 的边；informative 底色仍用全部生成步。
const MAX_EDGE_TARGETS = 8;
// ---- 链式归因（对齐 InfoLens genAttributeDagFocusAttribution.ts 实测源码）----
// 聚焦 token 后按 offset 降序单遍传播（因果边 src<tgt 单调 ⇒ 先下游后上游）：
//   edgeShare = min(1, nodeShare × 归一边权)；
//   nodeShare[src] += edgeShare（sum 汇合 —— 多路径到达同一节点时份额回升，链传得远）；
//   depthLeft[src] = max(旧值, depth-1)。
// InfoLens 源码核实结论（非猜测）：
//  - 无跨批次/时间衰减设计；唯一衰减是可选的「decay to high-surprisal targets」（MI ratio 乘子，默认关）。
//  - 传播阈值 DAG_MIN_ATTRIBUTION_SHARE = 0.0001（极低，深度内几乎全保留）；
//  - 深度由 maxIncomingDepth 控制（传播模式 = Infinity，链条可传很远）；
//  - 建边剪枝 = 池内 max 归一阈值 0.1 + top-p 累积覆盖（UI 滑块）；
//  - 渲染强度 = 链内 max 归一（最强边=1，深链不因乘性份额衰减而视觉消失）。
const CHAIN_MAX_DEPTH = 32; // InfoLens 传播模式 maxIncomingDepth=∞；取 32 覆盖长 CoT 链（边数上限兜底）
const CHAIN_BRANCH_TOP_K = 3; // 每个链上节点最多向上展开的来源数（保分支扇形）
const CHAIN_MIN_SHARE = 0.001; // InfoLens 为 0.0001；注意力代理下略高以控视觉噪声
const CHAIN_MAX_EDGES = 96; // InfoLens 无硬上限，靠阈值控制；96 在长上下文下仍可渲染（防 SVG 爆炸）

/**
 * 判断 token 文本是否为 ChatML 结构标记（对话模式的不可见 token）。
 * 这些 token 在对话模式面板中不渲染为 DOM 元素（parseChatMLSegments 标记为 isMarker），
 * 若被选为归因源，其 center 为 null → 边被跳过。此处提前过滤，让下一最佳非标记 token 入选。
 *
 * 与 AttentionPanel.parseChatMLSegments 的 isMarker 判定保持一致：
 *  - <|im_start|> / <|im_end|>：ChatML 角色边界
 *  - system / user / assistant：角色标签（<|im_start|> 后紧邻）
 *  - [换行] / \n / 空白：换行/空格占位
 */
function isChatStructuralToken(text: string): boolean {
	if (!text) return true;
	const t = text.trim();
	if (t === '') return true;
	if (t === '<|im_start|>' || t === '<|im_end|>') return true;
	if (t === 'system' || t === 'user' || t === 'assistant') return true;
	// Qwen3 思考模式标记（关闭思考模式后 prompt 会预置空 <think></think> 块）
	if (t === '<think>' || t === '</think>') return true;
	if (t === '[换行]' || t === '\n') return true;
	return false;
}

/** InfoLens phase2RankAndSparsify 的等价实现：池内 max 归一 + 阈值剪枝 + 累积 top-p。
 * minK：至少保留的前 K 个来源（仍受归一阈值 0.1 约束）。
 * 链式归因必须传 minK≥2 —— 中文强局部注意力下首个来源常独占 ≥70% 质量，
 * top-p 截断会让每层只返回 1 条边，链退化为单线（无分支、无衰减扇形）。 */
function selectAttributionSources(
	row: number[],
	targetPos: number,
	T: number,
	skipIndices?: Set<number>,
	minK = 1
): { index: number; weight: number }[] {
	// 候选：比 target 更早的 token（因果方向：只能看前文），权重 > 0
	// skipIndices：对话模式下 ChatML 结构标记（不渲染 DOM，center 为 null）——提前过滤，
	// 让下一最佳非标记 token 入选归因，避免「marker 占了 top-k 名额但边画不出来」。
	const pool = row
		.map((weight, index) => ({ index, weight }))
		.filter(
			(t) =>
				t.index < targetPos &&
				t.index >= 0 &&
				Number.isFinite(t.weight) &&
				t.weight > 0 &&
				!(skipIndices && skipIndices.has(t.index))
		)
		.sort((a, b) => b.weight - a.weight);
	if (pool.length === 0) return [];
	// Top-N 候选池（避免长上下文长尾稀释）
	const topN = pool.slice(0, Math.min(DAG_EDGE_TOP_N, pool.length));
	const maxW = topN[0]?.weight || 1;
	const totalMass = topN.reduce((a, b) => a + b.weight, 0) || 1;
	const out: { index: number; weight: number }[] = [];
	let cumMass = 0;
	for (let i = 0; i < topN.length; i++) {
		const t = topN[i];
		// 阈值剪枝仅在已满足 minK 个来源后才生效（链式归因需要 top-k 分支 ——
		// 强局部注意力下第 2/3 来源相对权重常 < 0.1，硬截断会把链砍成单线）
		if (out.length >= minK && t.weight / maxW < DAG_EDGE_MIN_NORMALIZED_SCORE) break;
		out.push({ index: t.index, weight: t.weight });
		cumMass += t.weight / totalMass;
		// top-p 截断同理：仅在已满足 minK 个来源后才生效
		if (out.length >= minK && cumMass >= DAG_EDGE_TOP_P_COVERAGE) break;
	}
	return out;
}

export const computeAttentionRelevance = (
	modelDataVal: ModelData,
	blockIdxVal: number,
	meta: ModelMetaData,
	tokenCount: number,
	inputBoundary: number,
	tokenTexts?: string[],
	// InfoLens 焦点归因：指定焦点 token 位置（0..T-1），仅计算该 token 的前文归因边。
	// focusPos = T 表示「下一个预测」chip（用 mat[T-1] 行作代理，与 InfoLens 一致）。
	// undefined / -1：回退到旧行为（最近 MAX_EDGE_TARGETS 个生成 token 的多目标边 + chip 边）。
	focusPos?: number
): {
	relevance: number[];
	edges: { from: number; to: number; weight: number; strength: number }[];
	chipEdges: { from: number; weight: number; strength: number }[];
	generatedPositions: number[];
	predictedPos: number;
	maxRel: number;
	usedLayer: number;
	inputBoundary: number;
} | null => {
	const outputs = (modelDataVal as any)?.outputs;
	if (!outputs) return null;
	const T = tokenCount;
	if (!T || T < 1) return null;
	const headNum = meta?.attention_head_num ?? 0;
	if (!headNum) return null;

	// 对话模式：ChatML 结构标记（<|im_start|>, system/user/assistant, <|im_end|>, 换行等）
	// 不渲染为 DOM 元素 → center 为 null → 归因边被跳过。提前识别并传入 selectAttributionSources
	// 过滤，让下一最佳非标记 token 入选，避免「marker 占了 top-k 名额但边画不出来」。
	const skipIndices = new Set<number>();
	if (tokenTexts && tokenTexts.length === T) {
		for (let i = 0; i < T; i++) {
			if (isChatStructuralToken(tokenTexts[i])) skipIndices.add(i);
		}
	}

	// 层选择——优先末层，回退到当前 blockIdx，再回退到第 0 层。
	// 末层最贴近最终预测，因果归因最直观；InfoLens 风格注意力观察均使用末层。
	const lastLayer = Math.max(0, (meta?.layer_num ?? 1) - 1);
	const tryLayers = [lastLayer, blockIdxVal, 0];
	let usedLayer = -1;
	// 完整 T×T 注意力矩阵两份（修复3：跨头聚合方式区分用途）：
	//  - fullMatrix：跨头平均。informative 底色用 —— 平均抗单头噪声，分布稳定。
	//  - maxMatrix：跨头逐元素最大。DAG 边选择用 —— 长程归纳/复制头（如 问题关键词→
	//    答案关键词 的语义连接通常只集中在少数头）不被大量局部头稀释。跨头平均下
	//    邻接 token（局部头恒高权重 ~0.3×多数头）压倒长程信号（~0.6×少数头），
	//    链条只会一格一格向后爬行且到不了早期 token —— 即「早期连线消失 + 邻近无效
	//    连线扎堆」的根因。InfoLens 边权来自 logit 归因无此问题；注意力代理下
	//    max 池化 + 汇聚抑制（见下）最接近其连接质量。
	let fullMatrix: number[][] | null = null;
	let maxMatrix: number[][] | null = null;
	let headFound = 0;
	for (const layer of tryLayers) {
		if (layer < 0) continue;
		const matSum: number[][] = [];
		const matMax: number[][] = [];
		for (let i = 0; i < T; i++) {
			matSum.push(new Array(T).fill(0));
			matMax.push(new Array(T).fill(0));
		}
		let found = 0;
		for (let h = 0; h < headNum; h++) {
			const key = `block_${layer}_attn_head_${h}_attn_dropout`;
			const entry = outputs[key];
			const mat = entry?.data;
			// mat 是 [T][T] 二维数组（reshapeArray 已去掉 batch 维）
			if (!Array.isArray(mat) || !Array.isArray(mat[T - 1])) continue;
			// 聚合完整矩阵（因果掩码：c > r 恒为 0，只累加 c <= r）
			for (let r = 0; r < T; r++) {
				if (!Array.isArray(mat[r])) continue;
				const srcRow = mat[r];
				const sumRow = matSum[r];
				const maxRow = matMax[r];
				for (let c = 0; c <= r; c++) {
					const v = srcRow[c];
					if (typeof v === 'number' && Number.isFinite(v)) {
						sumRow[c] += v;
						if (v > maxRow[c]) maxRow[c] = v;
					}
				}
			}
			found++;
		}
		if (found > 0) {
			headFound = found;
			usedLayer = layer;
			fullMatrix = matSum.map((r) => r.map((v) => v / found));
			maxMatrix = matMax;
			break;
		}
	}
	if (!fullMatrix || !maxMatrix || headFound === 0) return null;

	// 注意力汇聚（attention sink）抑制（修复3 配套）：max 池化会把「几乎所有行都以极高
	// 权重指向同一列」的 sink 列（典型：首 token —— Qwen3 各层普遍存在 BOS 汇聚）
	// 放大成万能归因源，导致全部边指向同一 token、真实链路被淹没。
	// 检测：列 c 在 ≥60% 的后续行(r>c)中达到该行 max 的 90% 以上，且样本 ≥5 行
	// → 判定 sink，从归因源中剔除（informative 底色不受影响，仅不参与连线）。
	{
		const rowMax = maxMatrix.map((row) => {
			let m = 0;
			for (let c = 0; c < row.length; c++) if (row[c] > m) m = row[c];
			return m;
		});
		for (let c = 0; c < T - 1; c++) {
			if (skipIndices.has(c)) continue;
			let rows = 0;
			let hits = 0;
			for (let r = c + 1; r < T; r++) {
				const rm = rowMax[r];
				if (rm <= 0) continue;
				rows++;
				if (maxMatrix[r][c] >= 0.9 * rm) hits++;
			}
			if (rows >= 5 && hits / rows > 0.6) skipIndices.add(c);
		}
	}

	// 输入边界兜底：inputBoundary<=0 表示未设置（初始 ex0 状态）——此时视为全部为输入（无生成），
	// 避免 boundary=0 把所有 token 误判为生成 token。正常输入至少 1 token，故 boundary>=1。
	const boundary =
		Number.isFinite(inputBoundary) && inputBoundary > 0
			? Math.max(0, Math.min(T, inputBoundary))
			: T;
	// 生成 token 位置：[boundary, T-1]（本轮模型生成的 token，DAG 生成节点）。
	// 单 token 续写：boundary === T → generatedPositions 为空，仅画 chip 一跳。
	const allGenerated: number[] = [];
	for (let p = boundary; p < T; p++) allGenerated.push(p);

	// 焦点归因模式判定：focusPos ∈ [0, T] 时启用单焦点归因（InfoLens 风格）。
	// focusPos = T 表示「下一个预测」chip（用 mat[T-1] 行作代理）。
	const focusTarget =
		focusPos !== undefined && Number.isFinite(focusPos) && focusPos >= 0 && focusPos <= T
			? Math.floor(focusPos)
			: -1;

	// ---- ① context-attribution DAG：归因入边 ----
	// 焦点模式（InfoLens Propagated）：聚焦 token 的直接来源（hop1）+ 沿注意力图向上游
	// 递归展开的链式边（hop2+，份额乘性衰减 → 深层连线自然淡化）。
	//   strength ∈ [0,1] 为最终渲染不透明度（InfoLens genAttributeDagEdgeRenderStrength：
	//   池内 max 归一 × cap；hop1 最强边=1，深层边=衰减份额）。
	// 默认模式（focusPos 缺省）：最近 MAX_EDGE_TARGETS 个生成 token 的多目标边 + chip 边。
	const edges: { from: number; to: number; weight: number; strength: number }[] = [];
	let chipEdges: { from: number; weight: number; strength: number }[] = [];

	if (focusTarget >= 0) {
		// 焦点模式：链式归因（点击任意 token / 预测 chip）
		// 对齐 InfoLens computeFocusAttributionState：按 offset 降序单遍传播。
		// 因果边严格 src < tgt，降序处理保证某节点的全部下游贡献累加完成后再展开它。
		// 与旧 BFS 乘性衰减的关键差异：nodeShare 汇合用 sum（多路径到达时份额回升），
		// 历史早期 token 经多条路径汇合仍可保持可观份额 → 长链可见（InfoLens 长链效果来源）。
		const chip = focusTarget >= T;
		const focusRowPos = chip ? T - 1 : focusTarget;
		const row1 = maxMatrix[focusRowPos];
		if (row1) {
			const nodeShare = new Map<number, number>([[focusRowPos, 1]]);
			const depthLeft = new Map<number, number>([[focusRowPos, CHAIN_MAX_DEPTH]]);
			for (let pos = focusRowPos; pos >= 0; pos--) {
				const share = Math.min(1, Math.max(0, nodeShare.get(pos) ?? 0));
				if (share < CHAIN_MIN_SHARE) continue;
				const depth = depthLeft.get(pos) ?? 0;
				if (depth <= 0) continue;
				const row = pos === focusRowPos ? row1 : maxMatrix[pos];
				if (!row) continue;
				const isFocusRow = pos === focusRowPos;
				// 邻接降权（修复3）：链上节点展开时对紧邻前 token（距离 1）×0.5 ——
				// 局部注意力头让相邻 token 恒高权重，链会一格一格爬行，既产生大量
				// 无效短线又耗尽深度预算，到不了早期关键词。hop1（焦点直接来源）
				// 不降权，保留真实紧邻依赖。
				let srcRow = row;
				if (!isFocusRow && pos >= 1) {
					srcRow = row.slice();
					srcRow[pos - 1] *= 0.5;
				}
				// hop1 至少 3 个直接来源（minK）：保证焦点有扇形入边而非单线；
				// 链上节点取 CHAIN_BRANCH_TOP_K 个来源。
				const srcs = selectAttributionSources(
					srcRow,
					pos,
					T,
					skipIndices,
					isFocusRow ? 3 : CHAIN_BRANCH_TOP_K
				);
				const maxW = srcs[0]?.weight || 1;
				for (const s of srcs.slice(0, isFocusRow ? srcs.length : CHAIN_BRANCH_TOP_K)) {
					// InfoLens edgeShare = min(1, upstreamBudget × attributionShare)
					const edgeShare = Math.min(1, share * (maxW > 0 ? s.weight / maxW : 0));
					if (edgeShare < CHAIN_MIN_SHARE) continue;
					if (edges.length + chipEdges.length >= CHAIN_MAX_EDGES) break;
					if (isFocusRow) {
						if (chip) {
							chipEdges.push({ from: s.index, weight: s.weight, strength: edgeShare });
						} else {
							edges.push({ from: s.index, to: focusTarget, weight: s.weight, strength: edgeShare });
						}
					} else {
						edges.push({ from: s.index, to: pos, weight: s.weight, strength: edgeShare });
					}
					// sum 汇合（InfoLens nodeShareById[src] += edgeShare）
					nodeShare.set(s.index, Math.min(1, (nodeShare.get(s.index) ?? 0) + edgeShare));
					// 深度预算取 max（InfoLens remainingDepthByNodeId 同款）
					depthLeft.set(s.index, Math.max(depthLeft.get(s.index) ?? 0, depth - 1));
				}
			}
			// 链内 max 归一（修复3，InfoLens 焦点蓝边同款）：渲染强度 = edgeShare / 链内
			// 最强 edgeShare（最强边=1）。乘性份额只用于「链能延伸多远」的筛选，不直接
			// 当不透明度 —— 否则深层边 0.01~0.05 全部压在保底线上，深链视觉消失。
			// InfoLens 原版默认关闭 MI 衰减（用户要求保留不衰减），渲染即链内归一。
			const pool = chip ? chipEdges : edges;
			let chainMaxStrength = 0;
			for (const e of pool) if (e.strength > chainMaxStrength) chainMaxStrength = e.strength;
			if (chainMaxStrength > 0) {
				for (const e of pool) e.strength = e.strength / chainMaxStrength;
			}
		}
	} else {
		// 默认模式：多生成 token 链 + chip（保留向后兼容）
		const edgeTargets = allGenerated.slice(-MAX_EDGE_TARGETS);
		for (const p of edgeTargets) {
			const row = maxMatrix[p];
			if (!row) continue;
			const sources = selectAttributionSources(row, p, T, skipIndices);
			const maxW = sources[0]?.weight || 1;
			for (const s of sources) {
				edges.push({
					from: s.index,
					to: p,
					weight: s.weight,
					strength: maxW > 0 ? s.weight / maxW : 0
				});
			}
		}
		const chipRow = maxMatrix[T - 1];
		if (chipRow) {
			const srcs = selectAttributionSources(chipRow, T, T, skipIndices);
			const maxW = srcs[0]?.weight || 1;
			chipEdges = srcs.map((s) => ({
				from: s.index,
				weight: s.weight,
				strength: maxW > 0 ? s.weight / maxW : 0
			}));
		}
	}

	// ---- ② informative 底色：token i 被各生成步引用的总注意力 ----
	// relevance[i] = Σ_{p∈生成步, p>i} mat[p][i]：被后续生成 token 反复引用的上下文
	// 即「informative」。自注意力(p=i)不计入，避免生成 token 自身被染色。
	// 覆盖全部生成步（不限 MAX_EDGE_TARGETS），保证多轮历史积累的 informative 分布完整。
	// 单 token 续写（无生成 token）时用 [T-1] 行（最后一个输入 token 的注意力）作代理。
	// 对话模式跳过 ChatML 结构标记（不渲染 DOM，不该被高亮，也不该稀释 maxRel）。
	const relevance = new Array(T).fill(0);
	const aggRows = allGenerated.length > 0 ? allGenerated : [T - 1];
	for (const p of aggRows) {
		const row = fullMatrix[p];
		if (!row) continue;
		for (let i = 0; i < p; i++) {
			// 只累加 i < p（前文被引用），i === p 的自注意力跳过
			// 跳过 ChatML 结构标记（不渲染 DOM，不该参与 informative 底色）
			if (skipIndices.has(i)) continue;
			const v = row[i];
			if (typeof v === 'number' && Number.isFinite(v)) relevance[i] += v;
		}
	}
	let maxRel = 0;
	for (const r of relevance) if (r > maxRel) maxRel = r;
	if (maxRel <= 0) maxRel = 1e-6;

	const predictedPos = T - 1;
	return {
		relevance,
		edges,
		chipEdges,
		generatedPositions: allGenerated,
		predictedPos,
		maxRel,
		usedLayer,
		inputBoundary: boundary
	};
};

/**
 * 从 all_logits([1,T,vocab]) 计算每个 token 的惊讶度：surprisal_i = -log2(p(token_i | 前文))。
 * 对齐 InfoLens SurprisalColorConfig —— informative 着色的真实驱动量（非注意力引用度代理）。
 * 模型导出时已显式提供 all_logits「供 infolens 页」（见 qwen3_model.py:152 all_logits = lm_head(x)）。
 *
 * 算法（数值稳定的 logsumexp，两遍 + 阈值剪枝）：
 *  - 位置 i 的 token 由 all_logits[i-1] 预测（位置 0 无前文 → surprisal=0）。
 *  - p(token_i) = softmax(all_logits[i-1])[token_id_i] = exp(logit_i - logsumexp(row))。
 *  - surprisal_i = -log2(p) = (logsumexp(row) - logit_i) / ln2。
 *
 * 性能：vocab=151936。两遍扫描用比较（无 exp，快）；第二遍仅对 |x-max|<THRESH 做 exp
 * （远端 logit 贡献可忽略），大幅减少 Math.exp 调用。T=100 时约 100ms，可接受。
 * 不复制全量 all_logits（60MB@T=100），直接在张量 data 视图上原地计算，仅存 T 长度结果。
 */
const SURPRISAL_EXP_THRESH = 40; // exp(-40)≈4e-18，低于此值的 logit 对 softmax 归一贡献可忽略
function computeSurprisalFromAllLogits(tensor: any, tokenIds: number[]): number[] {
	const T = tokenIds.length;
	if (!T) return [];
	const raw = (tensor as any).cpuData ?? tensor.data;
	const dims = (tensor as any).dims ?? tensor.dims ?? [];
	// dims 形如 [1, T, vocab]；取末位作 vocab，兜底用 raw.length / T
	let vocab: number;
	if (Array.isArray(dims) && dims.length >= 1) {
		vocab = dims[dims.length - 1];
	} else {
		vocab = raw.length / T;
	}
	if (!vocab || vocab <= 0) return [];
	const surprisal = new Array<number>(T).fill(0);
	const LN2 = Math.log(2);
	for (let i = 1; i < T; i++) {
		const rowOffset = (i - 1) * vocab;
		// pass 1：行内 max（纯比较，无 exp）
		let maxL = -Infinity;
		for (let v = 0; v < vocab; v++) {
			const val = raw[rowOffset + v];
			if (val > maxL) maxL = val;
		}
		if (!Number.isFinite(maxL)) {
			surprisal[i] = 0;
			continue;
		}
		// pass 2：Σ exp(x - max)，仅累加 |x-max|<THRESH 的项（跳过远端负 logit）
		let sumExp = 0;
		for (let v = 0; v < vocab; v++) {
			const d = raw[rowOffset + v] - maxL;
			if (d > -SURPRISAL_EXP_THRESH) sumExp += Math.exp(d);
		}
		const logsumexp = maxL + Math.log(sumExp);
		const tid = tokenIds[i];
		const logitI = tid >= 0 && tid < vocab ? raw[rowOffset + tid] : -Infinity;
		surprisal[i] = Number.isFinite(logitI) ? Math.max(0, (logsumexp - logitI) / LN2) : 0;
	}
	return surprisal;
}

/**
 * 按 token_groups 把字节级 surprisal 聚合到字符显示级。
 * 单 token 续写路径中 tokens 为字符级（input_tokens），但 surprisal 来自 token_ids（字节级），
 * 需按 groups 合并：每组取 max（组内任一字节惊讶即该显示 token 惊讶，保留信息重点）。
 * 多 token 路径 groups 为单例 [[0],[1],...]，本函数为恒等映射，故也可安全调用。
 */
function mergeSurprisalByGroups(
	surprisal: number[] | undefined,
	groups: number[][]
): number[] | undefined {
	if (!surprisal || surprisal.length === 0) return surprisal;
	return groups.map((g) => {
		let max = 0;
		for (const idx of g) {
			const s = surprisal[idx] || 0;
			if (s > max) max = s;
		}
		return max;
	});
}

export const getData = async (token_ids: number[], layerIdx?: number) => {
	try {
		// Convert token_ids to tensor
		const inputTensor = new ort.Tensor('int64', token_ids, [1, token_ids.length]);

		// Get the session from the store
		const session = get(modelSession);
		if (!session) {
			throw new Error('Model session is not initialized.');
		}

		// Prepare the feeds (inputs)
		const feeds = { input: inputTensor };

		const meta = get(modelMeta);
		// 仅请求当前层（blockIdx）的注意力张量：16头 × 3变体 = 48 个，
		// 而非全部 28层 × 16头 × 5变体 = 2240 个。
		// GPU→CPU 传输与 reshape 计算量降低约 46 倍，避免页面卡死。
		// 切换层时由 fetchAttentionForLayer 懒加载补齐。
		const layer = layerIdx ?? get(blockIdx);
		const targetTensors = getAttentionTensorsForLayer(meta, layer);

		// Req 3 修复：attentionObservation 开启时，computeAttentionRelevance 优先用末层做因果归因。
		// 若 getData 仅返回当前 blockIdx 层，则生成完成的同步块里末层缺失 → 先用 blockIdx 算 DAG，
		// 随后 fetchAttentionForLayer(末层) 异步到达又触发重算 → 箭头跳转/连线关系改变/瞬间清空。
		// 这里在「同一次前向推理」里一并请求末层张量（去重），让同步块直接含末层，杜绝层切换抖动。
		// blockIdx===末层时去重避免重复 key；额外仅 16头×3变体=48 个张量，单次前向开销可忽略。
		const requestTensors = [...targetTensors];
		if (get(attentionObservation)) {
			const lastLayer = Math.max(0, (meta?.layer_num ?? 1) - 1);
			if (lastLayer !== layer) {
				for (const k of getAttentionTensorsForLayer(meta, lastLayer)) {
					if (!requestTensors.includes(k)) requestTensors.push(k);
				}
			}
		}

		// 请求输出：注意力张量 + linear_output（末位 logits [1,1,vocab]）。
		// attentionObservation 开启且模型导出了 all_logits 时，额外请求 all_logits([1,T,vocab])
		// 用于计算真正的 token 惊讶度（InfoLens informative 着色）——仅在面板开启时承担其传输开销，
		// 不影响正常网络运算（面板关闭时与原行为完全一致）。
		const sessionOutputs: readonly string[] = (session as any).outputNames ?? [];
		const wantsSurprisal =
			get(attentionObservation) && sessionOutputs.includes('all_logits');
		const requestOutputs = wantsSurprisal
			? [...requestTensors, 'linear_output', 'all_logits']
			: [...requestTensors, 'linear_output'];

		// Run inference（只请求所需输出，避免计算/传输冗余）
		const results = await session.run(feeds, requestOutputs);

		// Extract the logits（末位 logits，[vocab]）
		const logits = results['linear_output'].data as unknown as number[];

		// Extract the dictionary values（用 requestTensors：含 attentionObservation 时纳入末层）
		const outputs = requestTensors.reduce(
			(obj, key) => {
				const out = results[key];
				// onnxruntime-web 的 Tensor 类型声明只有 .data，但运行时也存在 .cpuData 别名；
				// 两者择一，保证不同版本兼容。
				const raw = (out as any).cpuData ?? out.data;
				const dims = (out as any).dims ?? out.dims ?? [];
				// 用 Array.from 替代 [...raw]：对 Float32Array 走类数组快路径而非迭代器，更高效
				const processedData = {
					data: reshapeArray(Array.from(raw), dims),
					dims,
					size: raw.length
				};
				obj[key] = processedData;
				return obj;
			},
			{} as ModelData['outputs']
		);

		// ② informative：从 all_logits 计算 token 惊讶度（仅 attentionObservation 开启时）。
		// 失败时回退到 undefined（AttentionPanel 自动回退到注意力引用度代理，不报错）。
		let surprisal: number[] | undefined;
		if (wantsSurprisal && results['all_logits']) {
			try {
				surprisal = computeSurprisalFromAllLogits(results['all_logits'], token_ids);
			} catch (e) {
				console.warn('[getData] surprisal 计算失败（非致命，回退到注意力代理）：', e);
			}
		}

		return {
			logits,
			outputs,
			surprisal
		};
	} catch (error) {
		console.error('Error during inference:', (error as Error)?.message ?? error);
		throw error;
	}
};

/**
 * 懒加载指定层的注意力张量并合并到 modelData.outputs。
 * 当用户切换 blockIdx 时调用，避免初始推理时请求全部 28 层导致页面卡死。
 * 若该层张量已存在且尺寸与当前 tokenIds 匹配则跳过（去重 + 防止用旧矩阵）。
 *
 * Req 5 修复：原仅检查 key 是否存在，未校验矩阵尺寸。多轮对话中 runModel 用新 outputs
 * 替换 modelData.outputs，但 fetchAttentionForLayer 早期补齐的末层矩阵会保留旧尺寸
 * （如 round 1 的 [100][100]），round 2 用 T=200 时访问 mat[199] 会失败 → 注意力面板缺数据。
 * 现额外校验矩阵首维 === ids.length，不匹配则强制重拉。
 */
export const fetchAttentionForLayer = async (layerIdx: number) => {
	const session = get(modelSession);
	if (!session) return;
	const ids = get(tokenIds);
	if (!ids || ids.length === 0) return;

	const meta = get(modelMeta);
	const targetTensors = getAttentionTensorsForLayer(meta, layerIdx);

	// 若该层所有张量已存在且尺寸匹配当前 tokenIds，则跳过（避免重复请求）
	const current = get(modelData).outputs ?? {};
	const T = ids.length;
	const allPresentAndSized = targetTensors.every((k) => {
		const entry = current[k];
		const mat = entry?.data;
		// 注意力矩阵应为 [T][T]（reshapeArray 已去掉 batch 维）。
		// 校验首维长度匹配当前 tokenIds，避免用上一轮的旧矩阵。
		return Array.isArray(mat) && Array.isArray(mat[0]) && mat.length === T;
	});
	if (allPresentAndSized) return;

	try {
		const inputTensor = new ort.Tensor('int64', ids, [1, ids.length]);
		const results = await session.run({ input: inputTensor }, targetTensors);

		const newOutputs: ModelData['outputs'] = {};
		for (const key of targetTensors) {
			const out = results[key];
			const raw = (out as any).cpuData ?? out.data;
			const dims = (out as any).dims ?? out.dims ?? [];
			newOutputs[key] = {
				data: reshapeArray(Array.from(raw), dims),
				dims,
				size: raw.length
			};
		}

		// 合并到现有 outputs（保留其他层的缓存）
		modelData.update((d) => ({
			...d,
			outputs: { ...(d.outputs ?? {}), ...newOutputs }
		}));
	} catch (error) {
		console.error('Error fetching attention for layer', layerIdx, ':', (error as Error)?.message ?? error);
	}
};

export const getProbabilities = ({
	tokenizer,
	logits,
	sampling = { type: 'top-k', value: 10 },
	temperature = 1
}: {
	tokenizer: PreTrainedTokenizer;
	logits: number[];
	sampling: Sampling;
	temperature: number;
}): { probabilities: Probabilities; sampled: Probability } => {
	if (sampling.type === 'top-p') {
		return topPSampling(tokenizer, logits, sampling.value, temperature);
	} else {
		return topKSampling(tokenizer, logits, sampling.value, temperature);
	}
};

/**
 * 从全量 logits 中取可读的 top-N 候选 token。
 *
 * Qwen3 采用 ByteLevel BPE，词表中大量 token 是字节片段（byte-to-unicode 编码后形如 "ä¹"），
 * 这些子词片段在 UI 中显示为乱码，且作为「下一个候选词」对用户无意义。
 * 扩大候选池到 top-200，用 decodeTokenClean 过滤掉子词片段（返回 null），
 * 再取 top-20 可读 token，确保候选词队列全部可读且数量适中（Req 5：20 个足够展示）。
 *
 * @param logits 全量 logits（长度 = vocab，约 15 万）
 * @param tokenizer 分词器（用于 decodeTokenClean 判定可读性）
 * @param poolSize 候选池大小（默认 200，扩大以提高过滤后剩余数量）
 * @param maxReturn 最终返回的最大数量（默认 20，避免概率条区域过长）
 */
function getReadableTopTokens(
	logits: number[],
	tokenizer: PreTrainedTokenizer,
	poolSize = 200,
	maxReturn = 20
): { tokenId: number; logit: number }[] {
	const sorted = Array.from(logits)
		.map((logit, index) => ({ tokenId: index, logit }))
		.sort((a, b) => b.logit - a.logit)
		.slice(0, poolSize);

	const filtered = sorted.filter((item) => decodeTokenClean(tokenizer, item.tokenId) !== null);
	return filtered.slice(0, maxReturn);
}

function topKSampling(
	tokenizer: PreTrainedTokenizer,
	logits: number[],
	k: number,
	temperature: number
): { probabilities: Probabilities; sampled: Probability } {
	// 先取可读的 top-50 候选（已过滤子词片段乱码），再做 top-k 采样
	const readableTop = getReadableTopTokens(logits, tokenizer);

	// Temperature Scaling
	const scaledLogits = readableTop.map((item) => ({
		...item,
		scaledLogit: item.logit / temperature
	}));

	// Apply Top-k: Keep topK logits and set others to -Infinity
	const filteredLogits = scaledLogits.map((item, index) => ({
		...item,
		topKLogit: index < k ? item.scaledLogit : -Infinity
	}));

	// Softmax Normalization
	const topKLogits = filteredLogits.map((item) => item.topKLogit);
	const { expLogits, probabilities } = softmax(topKLogits);

	const output = filteredLogits.map((item, i) => ({
		...item,
		rank: i,
		token: formatTokenForDisplay(tokenizer, item.tokenId),
		expLogit: expLogits[i],
		probability: probabilities[i]
	}));

	// Sample from the top-k tokens
	const sampled = randomChoice(output);

	return { probabilities: output, sampled };
}

function topPSampling(
	tokenizer: PreTrainedTokenizer,
	logits: number[],
	p: number,
	temperature: number
): { probabilities: Probabilities; sampled: Probability } {
	// 先取可读的 top-50 候选（已过滤子词片段乱码），再做 top-p 采样
	const readableTop = getReadableTopTokens(logits, tokenizer);

	// Temperature Scaling
	const scaledLogits = readableTop.map((item) => ({
		...item,
		scaledLogit: item.logit / temperature
	}));

	// Softmax Normalization
	const { expLogits, probabilities } = softmax(scaledLogits.map((item) => item.scaledLogit));

	// Compute cumulative probabilities
	const cumulativeProbabilities: number[] = [];
	probabilities.reduce((acc, prob, idx) => {
		cumulativeProbabilities[idx] = acc + prob;
		return cumulativeProbabilities[idx];
	}, 0);

	let cutoffIndex = cumulativeProbabilities.findIndex((cumProb) => cumProb >= p);
	cutoffIndex = cutoffIndex === -1 ? cumulativeProbabilities.length - 1 : cutoffIndex;

	const topIndices = scaledLogits.slice(0, cutoffIndex + 1);
	const topProbabilities = topIndices.map((d, i) => probabilities[i]);

	// Renormalize probabilities for top-p tokens
	const sumTopProbabilities = topProbabilities.reduce((sum, val) => sum + val, 0);
	const newProbabilities = topProbabilities.map((val) => val / sumTopProbabilities);

	// Sample from the top-p tokens
	const output = scaledLogits.map((item, i) => ({
		...item,
		rank: i,
		token: formatTokenForDisplay(tokenizer, item.tokenId),
		expLogit: expLogits[i],
		probability: newProbabilities[i] || 0,
		topPProbability: probabilities[i], //original
		cumulativeProbability: cumulativeProbabilities[i],
		cutoffIndex
	}));

	const nextToken = randomChoice(output);
	return { probabilities: output, sampled: nextToken };
}

function softmax(logits: number[]): { expLogits: number[]; probabilities: number[] } {
	const maxLogit = Math.max(...logits);
	const expLogits = logits.map((logit) => (logit === -Infinity ? 0 : Math.exp(logit - maxLogit)));
	const sumExpLogits = expLogits.reduce((sum, val) => sum + val, 0);
	const probabilities = expLogits.map((val) => val / sumExpLogits);

	return { expLogits, probabilities };
}

// ---- GPT-2 风格 byte-to-unicode 反映射 ----
// Qwen3 采用 ByteLevel BPE：词表中的 token 字符串是 byte-to-unicode 映射后的形式。
// 例：vocab 中 "ä¹Łæĺ¯" 实际表示 UTF-8 字节 [0xE4,0xB9,0x9F,0xE6,0x98,0xAF]，
// 解码后为中文 "也是"。@xenova/transformers 的 decode 对单 token 未能正确反映射，
// 这里手动实现反映射 + UTF-8 解码。
//
// 映射规则（与 GPT-2 / HuggingFace tokenizers 一致）：
//   - 可打印字节 (33-126, 161-172, 174-255) 映射到自身码点
//   - 其余字节 (0-32, 127-160, 173) 映射到 256+n（n 从 0 递增）
const U2B_MAP: Map<number, number> = (() => {
	const printable = new Set<number>();
	for (let b = 33; b <= 126; b++) printable.add(b);
	for (let b = 161; b <= 172; b++) printable.add(b);
	for (let b = 174; b <= 255; b++) printable.add(b);
	const m = new Map<number, number>();
	// 可打印字节：码点 == 字节值
	for (const b of printable) m.set(b, b);
	// 非可打印字节：码点 = 256 + n
	let n = 0;
	for (let b = 0; b < 256; b++) {
		if (!printable.has(b)) {
			m.set(256 + n, b);
			n++;
		}
	}
	return m;
})();

// 复用单个 TextDecoder 实例（避免每次调用都新建）
const UTF8_DECODER = typeof TextDecoder !== 'undefined' ? new TextDecoder('utf-8', { fatal: false }) : null;

// 缓存：tokenizer → 反向词表（id → token 字符串），避免每次调用都重建
const VOCAB_CACHE = new WeakMap<object, Map<number, string>>();

/**
 * 从 tokenizer 内部获取 id → 原始 token 字符串的映射。
 * 兼容多种 @xenova/transformers 版本：
 *  1. tokenizer.model.tokens 数组（最快）
 *  2. tokenizer.model.id_to_token 方法
 *  3. tokenizer.model.vocab Map 反转（兜底，仅构建一次并缓存）
 *  4. tokenizer.model.vocab 普通对象 {token: id} 反转（Qwen3 用此结构）
 */
function getReverseVocab(tokenizer: any): Map<number, string> | null {
	const model = tokenizer?.model;
	if (!model) return null;

	// 优先用 tokens 数组（O(1) 查找，无需构建 Map）
	if (Array.isArray(model.tokens)) {
		const m = new Map<number, string>();
		for (let i = 0; i < model.tokens.length; i++) m.set(i, model.tokens[i]);
		return m;
	}

	// 兜底：从 vocab 反转（构建一次，缓存复用）
	const cached = VOCAB_CACHE.get(model);
	if (cached) return cached;

	const vocab = model.vocab;
	if (vocab instanceof Map) {
		const m = new Map<number, string>();
		for (const [tok, id] of vocab) m.set(id, tok);
		VOCAB_CACHE.set(model, m);
		return m;
	}

	// Qwen3 等 tokenizer：vocab 是普通 JS 对象
	// 有两种可能的格式：
	//  - GPT-2 风格 {token: id}（key 是 token 字符串，value 是数字 id）
	//  - Qwen3 风格 {id_str: token}（key 是 id 的字符串形式，value 是 token 字符串）
	// 通过检查第一个 entry 判定格式
	if (vocab && typeof vocab === 'object') {
		const m = new Map<number, string>();
		const firstKey = Object.keys(vocab)[0];
		const firstVal = vocab[firstKey];
		if (typeof firstVal === 'number') {
			// GPT-2 风格 {token: id}
			for (const tok of Object.keys(vocab)) {
				const id = vocab[tok];
				if (typeof id === 'number') m.set(id, tok);
			}
		} else if (typeof firstVal === 'string') {
			// Qwen3 风格 {id_str: token}
			for (const idStr of Object.keys(vocab)) {
				const id = parseInt(idStr, 10);
				if (!isNaN(id)) m.set(id, vocab[idStr]);
			}
		}
		VOCAB_CACHE.set(model, m);
		return m;
	}

	return null;
}

/**
 * 从词表取原始 token 字符串，做 byte-to-unicode 反映射后用 UTF-8 解码为可读文本。
 * 若任何环节失败（如特殊 token 不在 byte-to-unicode 范围内），回退到 tokenizer.decode。
 * 对不完整 UTF-8 序列（子词片段），回退显示原始 byte-to-unicode 字符串而非 "?"。
 */
function decodeTokenFromVocab(tokenizer: any, tokenId: number): string {
	// 1. 取词表中的原始 token 字符串
	let rawToken: string | undefined;
	try {
		const model = tokenizer?.model;
		// 方式 1: tokens 数组直接索引
		rawToken = model?.tokens?.[tokenId];
		// 方式 2: id_to_token 方法
		if (rawToken == null && typeof model?.id_to_token === 'function') {
			rawToken = model.id_to_token(tokenId);
		}
		// 方式 3: 反向词表缓存
		if (rawToken == null) {
			const revVocab = getReverseVocab(tokenizer);
			rawToken = revVocab?.get(tokenId);
		}
	} catch {
		// ignore
	}
	if (rawToken == null || rawToken === '') {
		// 回退到 tokenizer.decode（适用于特殊 token 或无法访问词表的情况）
		try {
			return tokenizer.decode([tokenId]);
		} catch {
			return '';
		}
	}

	// 2. byte-to-unicode 反映射 -> 字节数组
	const bytes: number[] = [];
	let allMapped = true;
	for (const ch of rawToken) {
		const code = ch.codePointAt(0);
		if (code === undefined) {
			allMapped = false;
			break;
		}
		const b = U2B_MAP.get(code);
		if (b === undefined) {
			// 该字符不在 byte-to-unicode 表中（如特殊 token "<|endoftext|>" 的尖括号/字母）
			allMapped = false;
			break;
		}
		bytes.push(b);
	}

	// 3. 若全部字符都成功反映射，则 UTF-8 解码
	if (allMapped && UTF8_DECODER) {
		try {
			const decoded = UTF8_DECODER.decode(new Uint8Array(bytes));
			// 检查是否含替换字符（U+FFFD）——不完整 UTF-8 序列会产生它。
			// 对子词片段（如中文的多字节字符被拆分到多个 token），回退显示原始字符串
			// 而非 "?"，让用户至少能看到 byte-to-unicode 编码形式。
			if (!decoded.includes('\uFFFD')) {
				return decoded;
			}
		} catch {
			// fallthrough
		}
	}

	// 特殊 token（含 < / > / 字母等非 byte-to-unicode 字符）直接返回原始字符串。
	// 对于不完整 UTF-8 序列也返回原始字符串（如 "ä¹" 而非 "?"）。
	return rawToken;
}

// Helper function to format tokens for display
// Qwen3 的 ByteLevel BPE：词表字符串需经 byte-to-unicode 反映射 + UTF-8 解码，
// 不能直接用 @xenova/transformers 的 decode（其对单 token 反映射不完整，会产生乱码）。
function formatTokenForDisplay(tokenizer: PreTrainedTokenizer, tokenId: number): string {
	const token = decodeTokenFromVocab(tokenizer, tokenId);
	return token
		.replace(/\n/g, '[换行]')
		.replace(/\t/g, '[制表]')
		.replace(/\r/g, '[回车]')
		.replace(/\s{2,}/g, (match) => `[${match.length}个空格]`); // Multiple spaces
}

/**
 * 解码 token 为可读文本；若为子词片段（byte-to-unicode 不完整 UTF-8 序列）返回 null。
 * 用于候选词队列过滤：子词片段的 byte-to-unicode 字符串（如 "ä¹"）在 UI 中显示为乱码，
 * 且作为「下一个候选词」对用户无意义，应跳过，取排名靠后的可读 token 替代。
 *
 * 判定逻辑（修复中文 token 误判 bug）：
 *  1. 完整 UTF-8 解码成功（无 U+FFFD）→ 返回解码文本（byte-to-unicode 编码的完整 token）
 *  2. rawToken 不含任何 byte-to-unicode 高位字符（256-323 范围）→ 直接存储的 Unicode
 *     文本（如 Qwen3 vocab 中的中文字符 "疑"、"是"），返回 rawToken
 *  3. 含 byte-to-unicode 高位字符但 UTF-8 解码失败 → 子词片段，返回 null
 *
 * 之前的 bug：第 2 步缺失，所有非 ASCII 字符（含完整中文 token）都被判为子词片段返回 null，
 * 导致 getReadableTopTokens 过滤掉所有候选，probabilities.length=0，候选词区域空白。
 */
function decodeTokenClean(tokenizer: any, tokenId: number): string | null {
	let rawToken: string | undefined;
	try {
		const model = tokenizer?.model;
		rawToken = model?.tokens?.[tokenId];
		if (rawToken == null && typeof model?.id_to_token === 'function') {
			rawToken = model.id_to_token(tokenId);
		}
		if (rawToken == null) {
			const revVocab = getReverseVocab(tokenizer);
			rawToken = revVocab?.get(tokenId);
		}
	} catch {
		return null;
	}
	if (rawToken == null || rawToken === '') return null;

	// 检查 rawToken 是否含 byte-to-unicode 高位字符（256-323 范围）。
	// 这些字符是 ByteLevel BPE 对非可打印字节（0-32, 127-160, 173）的编码结果，
	// 是判定「子词片段」的关键标志。中文字符（如 U+7591 "疑"）不在此范围。
	let hasByteToUnicodeChar = false;
	for (const ch of rawToken) {
		const code = ch.codePointAt(0);
		if (code !== undefined && U2B_MAP.has(code) && code >= 256) {
			hasByteToUnicodeChar = true;
			break;
		}
	}

	// byte-to-unicode 反映射 → 字节数组
	const bytes: number[] = [];
	let allMapped = true;
	for (const ch of rawToken) {
		const code = ch.codePointAt(0);
		if (code === undefined) {
			allMapped = false;
			break;
		}
		const b = U2B_MAP.get(code);
		if (b === undefined) {
			allMapped = false;
			break;
		}
		bytes.push(b);
	}

	// 全部反映射成功 → 尝试 UTF-8 解码
	if (allMapped && UTF8_DECODER) {
		try {
			const decoded = UTF8_DECODER.decode(new Uint8Array(bytes));
			// 无替换字符 → 完整 UTF-8 → 可读
			if (!decoded.includes('\uFFFD')) {
				return decoded;
			}
		} catch {
			// fallthrough 到下面的判定
		}
	}

	// 关键修复：rawToken 不含 byte-to-unicode 高位字符 → 是直接存储的 Unicode 文本
	// （ASCII 文本、特殊 token 如 "<|endoftext|>"、或 Qwen3 vocab 中的中文字符 "疑"）
	// 这类 token 本身就可读，不应判为子词片段。
	if (!hasByteToUnicodeChar) {
		// 排除控制字符和替换字符 U+FFFD（这些不是有效文本）
		for (const ch of rawToken) {
			const code = ch.codePointAt(0);
			if (code !== undefined && (code === 0xFFFD || (code < 0x20 && code !== 0x09 && code !== 0x0A && code !== 0x0D))) {
				return null;
			}
		}
		return rawToken;
	}

	// 含 byte-to-unicode 高位字符但反映射/解码失败 → 子词片段，不可读
	return null;
}

// Simulates the np.random.choice function in Python.
function randomChoice(items: Probabilities): Probability {
	const probabilities = items.map((d) => d.probability);

	// Ensure probabilities sum to 1
	// const totalProb = probabilities.reduce((sum, p) => sum + p, 0);
	// if (Math.abs(totalProb - 1.0) > 1e-6) {
	// 	throw new Error('Probabilities must sum to 1.');
	// }

	// Generate a random number between 0 and 1
	const random = Math.random();

	// Accumulate probabilities and find the corresponding item
	let cumulativeProbability = 0;
	for (let i = 0; i < probabilities.length; i++) {
		cumulativeProbability += probabilities[i];
		if (random < cumulativeProbability) {
			return items[i];
		}
	}

	// Fallback in case of numerical issues
	return items[items.length - 1];
}

// 按模型元数据生成每层每头的 5 个注意力张量名（与 qwen3_model.py output_names 一致）
// 注意：此函数保留用于完整枚举（如诊断），但实际推理不再请求全部 5 种变体。
const ATTN_SUFFIXES = ['attn', 'attn_scaled', 'attn_masked', 'attn_softmax', 'attn_dropout'] as const;

export const getAttentionTensors = (meta: ModelMetaData): string[] =>
	Array(meta.layer_num)
		.fill(0)
		.flatMap((_: number, i: number) =>
			Array(meta.attention_head_num)
				.fill(0)
				.flatMap((_: number, j: number) => ATTN_SUFFIXES.map((s) => `block_${i}_attn_head_${j}_${s}`))
		);

// UI 实际只用到 3 种注意力变体（AttentionMatrix.svelte 读取 attn / attn_masked / attn_dropout）。
// 不请求 attn_scaled / attn_softmax 以减少 GPU→CPU 传输量。
const ATTN_SUFFIXES_NEEDED = ['attn', 'attn_masked', 'attn_dropout'] as const;

/** 生成指定单层所有头的注意力张量名（仅 UI 所需的 3 种变体）。 */
const getAttentionTensorsForLayer = (meta: ModelMetaData, layerIdx: number): string[] =>
	Array(meta.attention_head_num)
		.fill(0)
		.flatMap((_: number, j: number) =>
			ATTN_SUFFIXES_NEEDED.map((s) => `block_${layerIdx}_attn_head_${j}_${s}`)
		);

// 生成指定层范围内所有头的 attn_softmax 张量名（供 infolens 上下文相关性使用）
const getLayerAttnSoftmaxNames = (meta: ModelMetaData, fromLayer: number, toLayer: number): string[] => {
	const names: string[] = [];
	for (let i = fromLayer; i < toLayer; i++) {
		for (let j = 0; j < meta.attention_head_num; j++) {
			names.push(`block_${i}_attn_head_${j}_attn_softmax`);
		}
	}
	return names;
};

function softmax1d(logits: number[]): number[] {
	// 用循环求 max，避免 Math.max(...logits) 在 15 万+ 词表上栈溢出
	let maxLogit = -Infinity;
	for (let i = 0; i < logits.length; i++) {
		if (logits[i] > maxLogit) maxLogit = logits[i];
	}
	const exps = logits.map((l) => (l === -Infinity ? 0 : Math.exp(l - maxLogit)));
	let sum = 0;
	for (let i = 0; i < exps.length; i++) sum += exps[i];
	return exps.map((e) => e / sum);
}

/**
 * 用缓存的 all_logits 本地重算某候选词的置信演化（无需重跑模型）。
 * @param allLogitsData 扁平 [T * vocab]
 * @param vocab 词表大小
 * @param T 序列长度
 * @param candidateId 候选词 token id
 */
export const computeConfidenceEvolution = (
	allLogitsData: ArrayLike<number>,
	vocab: number,
	T: number,
	candidateId: number
): { position: number; probability: number }[] => {
	const result: { position: number; probability: number }[] = [];
	for (let t = 0; t < T; t++) {
		const offset = t * vocab;
		const posLogits: number[] = [];
		for (let v = 0; v < vocab; v++) posLogits.push(allLogitsData[offset + v]);
		const posProbs = softmax1d(posLogits);
		result.push({ position: t, probability: posProbs[candidateId] });
	}
	return result;
};

/**
 * InfoLens 风格演示数据（基于 Qwen3 真实权重的前向推理，非梯度归因）。
 * 浏览器 ONNX Runtime 只能前向，无法反向传播，故采用三件套：
 *  1. 候选词队列：softmax(末位 logits) 的 top-k，真实概率条。
 *  2. 上下文注意力相关性：末若干层跨头聚合的注意力，从预测位（末位）看向各输入 token。
 *  3. 候选词置信演化：选中候选 v 后，各位置 softmax(all_logits[t])[v] 沿输入位置的变化。
 *
 * 返回结构：
 *  { tokens, candidates, relevance, confidenceEvolution }
 */
export const getInfolensData = async (
	tokenizer: PreTrainedTokenizer,
	token_ids: number[],
	options: { topK?: number; lastLayers?: number; candidateId?: number } = {}
): Promise<{
	tokens: string[];
	candidates: { tokenId: number; token: string; probability: number; logit: number }[];
	relevance: number[]; // 长度 T，预测位对每个输入 token 的相关性（已归一化）
	confidenceEvolution: { position: number; probability: number }[]; // 各位置对候选 v 的置信
	selectedCandidateId: number;
	allLogitsData: ArrayLike<number>; // [T * vocab] 扁平，供页面本地重算置信演化
	vocab: number;
	seqLen: number;
}> => {
	const topK = options.topK ?? 15;
	const lastLayers = options.lastLayers ?? 4;

	const meta = get(modelMeta);
	const session = get(modelSession);
	if (!session) throw new Error('Model session is not initialized.');

	const T = token_ids.length;
	const inputTensor = new ort.Tensor('int64', token_ids, [1, T]);
	const feeds = { input: inputTensor };

	// 只请求 all_logits + 末若干层的 attn_softmax（高效）
	const layerFrom = Math.max(0, meta.layer_num - lastLayers);
	const attnNames = getLayerAttnSoftmaxNames(meta, layerFrom, meta.layer_num);
	const results = await session.run(feeds, [...attnNames, 'all_logits']);

	// ---- 1. 候选词队列：softmax(末位 logits) top-k ----
	// 过滤子词片段（byte-to-unicode 不完整 UTF-8 序列）：这类 token 在 UI 中显示为乱码，
	// 且作为「下一个候选词」对用户无意义。扩大候选池到 top-200，过滤后取 top-k 个可读 token。
	const allLogits = results['all_logits']; // [1, T, vocab]
	const vocab = allLogits.dims[2] as number;
	const data = allLogits.data as Float32Array | number[];
	// 末位 logits 偏移
	const lastOffset = (T - 1) * vocab;
	const lastLogits: number[] = [];
	for (let v = 0; v < vocab; v++) lastLogits.push(data[lastOffset + v]);
	const lastProbs = softmax1d(lastLogits);

	const ranked = lastLogits
		.map((logit, tokenId) => ({ tokenId, logit, probability: lastProbs[tokenId] }))
		.sort((a, b) => b.probability - a.probability)
		.slice(0, Math.max(topK * 4, 200));

	// 过滤掉子词片段，只保留可读 token；从可读 token 中取 top-k
	const candidates = ranked
		.filter((c) => decodeTokenClean(tokenizer, c.tokenId) !== null)
		.slice(0, topK)
		.map((c) => ({
			tokenId: c.tokenId,
			token: formatTokenForDisplay(tokenizer, c.tokenId),
			probability: c.probability,
			logit: c.logit
		}));

	// ---- 2. 上下文注意力相关性 ----
	// 末若干层、跨头聚合：取每个 attn_softmax [1,T,T] 的末行（预测位 T-1 看向 0..T-1），
	// 对所选层与头求平均，得到长度 T 的相关性向量，再归一化为概率分布。
	const relSum = new Array(T).fill(0);
	let relCount = 0;
	for (const name of attnNames) {
		const t = results[name];
		// reshapeArray 去掉 batch 维 -> [T][T]；这里直接从 cpuData 取末行
		const arr = (t as any).cpuData ?? t.data;
		// 布局 [1, T, T]，末行偏移 = (T-1)*T
		const rowOffset = (T - 1) * T;
		for (let c = 0; c < T; c++) {
			relSum[c] += arr[rowOffset + c];
		}
		relCount++;
	}
	const relevance = relCount > 0 ? relSum.map((s) => s / relCount) : relSum;
	// 归一化（attention 末行本就softmax过，这里再归一一次以稳定数值）
	const relSumTotal = relevance.reduce((a, b) => a + b, 0);
	const relevanceNorm = relSumTotal > 0 ? relevance.map((r) => r / relSumTotal) : relevance;

	// ---- 3. 候选词置信演化 ----
	// 选中候选 v：优先用 options.candidateId，否则取 top-1
	const selectedCandidateId =
		options.candidateId ?? candidates[0]?.tokenId ?? ranked[0]?.tokenId ?? 0;
	const confidenceEvolution: { position: number; probability: number }[] = [];
	for (let t = 0; t < T; t++) {
		// 位置 t 的 logits -> softmax -> 取候选 v 的概率
		const offset = t * vocab;
		const posLogits: number[] = [];
		for (let v = 0; v < vocab; v++) posLogits.push(data[offset + v]);
		const posProbs = softmax1d(posLogits);
		confidenceEvolution.push({ position: t, probability: posProbs[selectedCandidateId] });
	}

	// 显示 token
	const tokens = token_ids.map((id) => formatTokenForDisplay(tokenizer, id));

	return {
		tokens,
		candidates,
		relevance: relevanceNorm,
		confidenceEvolution,
		selectedCandidateId,
		allLogitsData: data,
		vocab,
		seqLen: T
	};
};

/**
 * 自循环续写：基于 Qwen3 真实权重，逐步贪心解码（argmax）生成续写 token。
 * 每步记录末层注意力（跨头平均）从生成位指向各前序 token 的权重，
 * 用于构建「箭头文字联系表」——展示每个生成词与上下文的关联。
 *
 * 防重复机制（修复「出出师师表表」bug）：
 *  - 重复惩罚（repetition_penalty）：对已出现 token 的 logits 做除法衰减。
 *    纯贪心解码在字符级模型上极易陷入重复循环，惩罚打破该循环。
 *  - 禁止重复 n-gram（no_repeat_ngram_size）：硬性禁止生成会形成已出现 n-gram 的 token。
 *    双重保险：即使惩罚不够，n-gram 禁令也能阻断「X X Y」式重复。
 *
 * 性能要点：
 *  - 浏览器端 ONNX Runtime 无 KV cache，每步需对增长中的全序列做完整前向传播，
 *    单步约 1-3 秒（WebGPU）。若一次性跑完所有步骤再返回，UI 会长时间无响应，
 *    看似「超时」。故通过 onProgress 回调逐步推送结果，并在每步之间让出 UI 线程。
 *  - argmax 直接循环 vocab（~15万），避免 Math.max(...logits) 栈溢出。
 *  - 复用 attnNames 数组，避免每步重建。
 *
 * @param tokenizer 分词器
 * @param initTokenIds 初始输入的 token ids
 * @param numTokens 要生成的 token 数
 * @param options.layerForRel 用于相关性的层（默认倒数第 2 层）
 * @param options.onProgress 每完成一步即回调，参数为当前 { sequence, steps, step, total }
 * @param options.signal 可选 AbortSignal，支持中途取消
 * @param options.repetitionPenalty 重复惩罚系数（默认 1.3，>1 惩罚，1=关闭）
 * @param options.noRepeatNgramSize 禁止重复 n-gram（默认 3，0=关闭）
 * @returns 生成历史：每步包含 { token, tokenId, attentionTo: [{index, token, weight}] }
 */
export const generateContinuation = async (
	tokenizer: PreTrainedTokenizer,
	initTokenIds: number[],
	numTokens: number,
	options: {
		layerForRel?: number;
		onProgress?: (state: {
			sequence: { tokenId: number; token: string; isGenerated: boolean }[];
			steps: {
				tokenId: number;
				token: string;
				position: number;
				attentionTo: { index: number; token: string; weight: number }[];
			}[];
			step: number; // 已完成的步数（1-indexed）
			total: number;
			elapsedMs: number;
		}) => void;
		signal?: AbortSignal;
		repetitionPenalty?: number;
		noRepeatNgramSize?: number;
	} = {}
): Promise<{
	// Req 9：sequence 项补充 position 字段（生成词的生成位，输入 token 无），
	// 消除 infolens 页面访问 item.position 的 TS 报错并让位置显示准确。
	sequence: { tokenId: number; token: string; isGenerated: boolean; position?: number }[];
	steps: {
		tokenId: number;
		token: string;
		position: number;
		attentionTo: { index: number; token: string; weight: number }[];
	}[];
}> => {
	const meta = get(modelMeta);
	const session = get(modelSession);
	if (!session) throw new Error('Model session is not initialized.');

	// 防重复参数（默认开启，修复中文 token 连续重复 bug）
	const repetitionPenalty = options.repetitionPenalty ?? 1.3;
	const noRepeatNgramSize = options.noRepeatNgramSize ?? 3;

	// 相关性使用的层（默认倒数第 2 层，避免末层过度关注自身）
	const relLayer = options.layerForRel ?? Math.max(0, meta.layer_num - 2);
	const relHeadNum = meta.attention_head_num;

	// 序列初始化：输入 tokens + 逐步生成的 tokens
	// Req 9：输入 token 无 position（undefined），生成 token 在 push 时填入生成位。
	const sequence: { tokenId: number; token: string; isGenerated: boolean; position?: number }[] =
		initTokenIds.map((id) => ({ tokenId: id, token: formatTokenForDisplay(tokenizer, id), isGenerated: false }));
	const steps: any[] = [];

	let currentIds = [...initTokenIds];

	// 预构建注意力张量名（每步都一样，只是序列长度增长）
	const attnNames: string[] = [];
	for (let h = 0; h < relHeadNum; h++) {
		attnNames.push(`block_${relLayer}_attn_head_${h}_attn_softmax`);
	}
	const outputNames = [...attnNames, 'linear_output'];

	const startTime = performance.now();

	for (let step = 0; step < numTokens; step++) {
		// 支持中途取消
		if (options.signal?.aborted) {
			throw new DOMException('续写已取消', 'AbortError');
		}

		const T = currentIds.length;
		const stepT0 = performance.now();
		const inputTensor = new ort.Tensor('int64', currentIds, [1, T]);

		const results = await session.run({ input: inputTensor }, outputNames);

		// 取末位 logits → 应用防重复 → argmax 得到下一个 token
		// linear_output 形状 [1, 1, vocab]，data 扁平为 vocab 长度
		const rawLogits = (results['linear_output'] as any).data as ArrayLike<number>;
		const vocab = rawLogits.length;

		// 复制到可写数组（rawLogits 可能是只读 Float32Array 视图）
		const logits = new Float32Array(vocab);
		for (let v = 0; v < vocab; v++) logits[v] = rawLogits[v];

		// 应用防重复三件套（与主页 runModel 共用同一函数，确保行为一致）
		// 1. 重复惩罚 2. 禁止重复 n-gram 3. 连续相同 token 硬禁令（标点/数字除外）
		applyAntiRepetition(logits, currentIds, tokenizer, {
			repetitionPenalty,
			noRepeatNgramSize,
			banConsecutiveIdentical: true
		});

		// argmax（循环求最大，避免 Math.max(...logits) 在 15 万词表上栈溢出）
		let nextId = 0;
		let maxLogit = -Infinity;
		for (let v = 0; v < vocab; v++) {
			if (logits[v] > maxLogit) {
				maxLogit = logits[v];
				nextId = v;
			}
		}

		// 聚合该层所有头的注意力：末行（生成位 T-1 → 各位置 0..T-1）
		const attnSum = new Array(T).fill(0);
		for (const name of attnNames) {
			const t = results[name];
			const arr = (t as any).cpuData ?? t.data;
			// 布局 [1, T, T]，末行偏移 = (T-1)*T
			const rowOffset = (T - 1) * T;
			for (let c = 0; c < T; c++) {
				attnSum[c] += arr[rowOffset + c];
			}
		}
		const attnAvg = attnSum.map((s) => s / relHeadNum);

		// 构建注意力关联：生成位对每个前序 token 的权重（按权重降序取 top-5）
		const attentionTo = attnAvg
			.map((weight, index) => ({
				index,
				token: sequence[index]?.token ?? '',
				weight
			}))
			.filter((a) => a.index < T) // 只看前序（包括当前位置）
			.sort((a, b) => b.weight - a.weight)
			.slice(0, 5);

		const nextToken = formatTokenForDisplay(tokenizer, nextId);
		steps.push({
			tokenId: nextId,
			token: nextToken,
			position: T, // 生成位（0-indexed）
			attentionTo
		});
		// Req 9：生成 token 同步填入 position，供 UI 直接读取
		sequence.push({ tokenId: nextId, token: nextToken, isGenerated: true, position: T });
		currentIds.push(nextId);

		const stepMs = performance.now() - stepT0;
		// 诊断日志：显示防重复机制是否生效（原始 top1 vs 调整后 top1）
		// 若两者不同，说明惩罚/n-gram 禁令改变了选择，防重复正在起作用
		let rawTopId = 0;
		let rawTopLogit = -Infinity;
		for (let v = 0; v < vocab; v++) {
			if (rawLogits[v] > rawTopLogit) {
				rawTopLogit = rawLogits[v];
				rawTopId = v;
			}
		}
		const rawTopToken = formatTokenForDisplay(tokenizer, rawTopId);
		const antiRepeatHit = rawTopId !== nextId;
		console.log(
			`[generateContinuation] step ${step + 1}/${numTokens} in ${stepMs.toFixed(0)}ms → "${nextToken}" (id=${nextId}, T=${T})` +
				(antiRepeatHit
					? `  ⚠️防重复生效: 原始top1="${rawTopToken}"(id=${rawTopId}) 被惩罚/禁用，改选 "${nextToken}"`
					: `  (原始top1=调整后top1，未触发防重复)`)
		);

		// 逐步推送进度，让 UI 即时显示已生成的 token 与箭头联系表
		if (options.onProgress) {
			options.onProgress({
				sequence: [...sequence],
				steps: [...steps],
				step: step + 1,
				total: numTokens,
				elapsedMs: performance.now() - startTime
			});
		}

		// 让出 UI 线程一帧，保证按钮/动画/取消操作可响应（关键：避免长时间阻塞主线程）
		// 用 requestAnimationFrame 优先对齐渲染帧，回退到 setTimeout(0)
		await new Promise<void>((resolve) => {
			if (typeof requestAnimationFrame === 'function') {
				requestAnimationFrame(() => resolve());
			} else {
				setTimeout(resolve, 0);
			}
		});
	}

	const totalMs = performance.now() - startTime;
	console.log(
		`[generateContinuation] all ${numTokens} steps done in ${(totalMs / 1000).toFixed(2)}s`
	);

	return { sequence, steps };
};

// const targetTensors = [
// 'tok_emb',
// 'transformer_wpe_weight',
// 'pos_emb',
// 'input_emb',
// 'input_emb_dropout',
// 'block_0_ln_1_input_mean',
// 'block_0_ln_1_input_var',
// 'block_0_ln_1_input_normalized',
// 'block_0_ln_1_weight',
// 'block_0_ln_1_bias',
// 'block_0_ln_1_output',
// 'block_0_attn_head_0_q_weights',
// 'block_0_attn_head_0_k_weights',
// 'block_0_attn_head_0_v_weights',
// 'block_0_attn_head_0_q_bias',
// 'block_0_attn_head_0_k_bias',
// 'block_0_attn_head_0_v_bias',
// 'block_0_attn_head_0_q',
// 'block_0_attn_head_0_k',
// 'block_0_attn_head_0_v',
// 'block_0_attn_head_0_q_transposed',
// 'block_0_attn_head_0_k_transposed',
// 'block_0_attn_head_0_v_transposed',
// 'block_0_attn_head_0_attn',
// 'block_0_attn_head_0_attn_scaled',
// 'block_0_attn_head_0_attn_masked',
// 'block_0_attn_head_0_attn_softmax',
// 'block_0_attn_head_0_attn_dropout',
// 'block_0_attn_head_0_v_output',
// 'block_0_attn_v_output_combined',
// 'block_0_attn_proj_weights',
// 'block_0_attn_proj_bias',
// 'block_0_attn_attn_output',
// 'block_0_res_1',
// 'block_0_ln_2_input_mean',
// 'block_0_ln_2_input_var',
// 'block_0_ln_2_input_normalized',
// 'block_0_ln_2_weight',
// 'block_0_ln_2_bias',
// 'block_0_ln_2_output',
// 'block_0_mlp_linear_1_weight',
// 'block_0_mlp_linear_1_bias',
// 'block_0_mlp_linear_1_output',
// 'block_0_mlp_gelu_output',
// 'block_0_mlp_linear_2_weight',
// 'block_0_mlp_linear_2_bias',
// 'block_0_mlp_linear_2_output',
// 'block_0_mlp_output_after_dropout',
// 'block_0_res_2',
// 'ln_f_input_mean',
// 'ln_f_input_var',
// 'ln_f_input_normalized',
// 'ln_f_weight',
// 'ln_f_bias',
// 'ln_f_output',
// 'linear_weight',
// 	'linear_output'
// ];
