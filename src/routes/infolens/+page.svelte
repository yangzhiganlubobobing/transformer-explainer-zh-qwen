<script lang="ts">
	import { onMount } from 'svelte';
	import { get } from 'svelte/store';
	import { isFetchingModel, modelSession, modelMeta } from '~/store';
	import { getTokenizer, loadModel } from '~/utils/modelLoader';
	import { getInfolensData, computeConfidenceEvolution, generateContinuation } from '~/utils/data';
	import type { PreTrainedTokenizer } from '@xenova/transformers';

	type Candidate = { tokenId: number; token: string; probability: number; logit: number };
	type GenStep = {
		tokenId: number;
		token: string;
		position: number;
		attentionTo: { index: number; token: string; weight: number }[];
	};
	// Req 9：补充 position?: number 字段，消除「Property 'position' does not exist on type 'SeqItem'」报错。
	// 序列展示中生成词的位置（生成位）从 generateContinuation 的 steps 中映射而来，
	// 输入 token（isGenerated=false）无 position，故为可选字段。
	type SeqItem = { tokenId: number; token: string; isGenerated: boolean; position?: number };

	let tokenizer: PreTrainedTokenizer | null = null;
	let inputText = '现役最强足球运动员是谁？';
	let topK = 15;
	let lastLayers = 4;
	let genLength = 6;

	// 生成模式：'continuation' = 续写补全；'chat' = 对话问答
	// 对话模式下用户一次性提完问题，模型从回答开始逐字生成，观察大模型推理过程
	type GenMode = 'continuation' | 'chat';
	let genMode: GenMode = 'continuation';

	let isRunning = false;
	// Req 1：顶栏大布标折叠为右上角小图标，点击展开信息卡片，节约顶行控件空间
	let showInfo = false;
	let errorMsg = '';
	let loadProgress = '';

	let tokens: string[] = [];
	let candidates: Candidate[] = [];
	let relevance: number[] = [];
	let confidenceEvolution: { position: number; probability: number }[] = [];
	let selectedCandidateId: number | null = null;

	// 缓存上次推理的 all_logits，用于本地重算置信演化（无需重跑模型）
	let cachedAllLogits: ArrayLike<number> | null = null;
	let cachedVocab = 0;
	let cachedT = 0;

	// 自循环续写 + 箭头联系表
	let isGenerating = false;
	let genSequence: SeqItem[] = [];
	let genSteps: GenStep[] = [];
	// 进度状态：逐步推送，避免长时间无响应
	let genProgress = 0; // 已完成步数
	let genTotal = 0; // 总步数
	let genElapsedMs = 0;
	let genAbortController: AbortController | null = null;

	// Req 6：注意力箭头连线图（生成词 → 其最关注的前序 token）
	// 上下文 token 按聚合注意力做深浅底色着色；重点 token 用曲线箭头指回。
	let arrowStage: HTMLDivElement;
	let tokenEls: (HTMLElement | null)[] = [];
	type ArrowPath = { d: string; w: number; opacity: number };
	let arrowPaths: ArrowPath[] = [];

	// 续写模式示例（半句补全）
	const continuationExamples = [
		'现役最强足球运动员是谁？',
		'人工智能的未来在于',
		'The capital of France is',
		'数据可视化让用户能够'
	];
	// 对话模式示例（完整问题，模型从回答开始逐字生成）
	const chatExamples = [
		'中国首都是哪里？',
		'什么是人工智能？',
		'请解释什么是 Transformer',
		'如何学习编程？'
	];
	// 当前模式下的示例列表
	$: examples = genMode === 'chat' ? chatExamples : continuationExamples;

	onMount(async () => {
		try {
			loadProgress = '加载 tokenizer…';
			tokenizer = await getTokenizer();
			loadProgress = '加载 Qwen3-0.6B 模型（约 1.4GB，首次需下载分块）…';
			await loadModel();
			loadProgress = '';
			// 首次推理由下方响应式块在 $modelSession 就绪后触发
		} catch (e: any) {
			errorMsg = `初始化失败：${e?.message ?? e}`;
			loadProgress = '';
		}
	});

	async function runAnalysis() {
		if (!tokenizer || !$modelSession) return;
		isRunning = true;
		errorMsg = '';
		try {
			// Req 3：对话模式用 ChatML 格式包装输入，让模型正确区分 user/assistant 角色。
			// 关闭思考链（Qwen3 no-think 预填）：assistant 段先置空 <think></think> 块，直接输出答案。
			const textToEncode =
				genMode === 'chat'
					? `<|im_start|>system\n你是一个有帮助的助手。请简洁地回答问题。<|im_end|>\n<|im_start|>user\n${inputText.trim()}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`
					: inputText.trim() || ' ';
			const ids = tokenizer.encode(textToEncode);
			const res = await getInfolensData(tokenizer, ids, { topK, lastLayers });
			tokens = res.tokens;
			candidates = res.candidates;
			relevance = res.relevance;
			confidenceEvolution = res.confidenceEvolution;
			selectedCandidateId = res.selectedCandidateId;
			cachedAllLogits = res.allLogitsData;
			cachedVocab = res.vocab;
			cachedT = res.seqLen;
		} catch (e: any) {
			errorMsg = `推理失败：${e?.message ?? e}`;
		} finally {
			isRunning = false;
		}
	}

	function selectCandidate(c: Candidate) {
		selectedCandidateId = c.tokenId;
		if (cachedAllLogits && cachedVocab && cachedT) {
			confidenceEvolution = computeConfidenceEvolution(
				cachedAllLogits,
				cachedVocab,
				cachedT,
				c.tokenId
			);
		}
	}

	async function runContinuation() {
		if (!tokenizer || !$modelSession) return;
		isGenerating = true;
		errorMsg = '';
		genSequence = [];
		genSteps = [];
		genProgress = 0;
		genTotal = genLength;
		genElapsedMs = 0;
		genAbortController = new AbortController();
		try {
			// Req 3：对话模式用 ChatML 格式包装，让模型以 assistant 身份生成回答。
			// 关闭思考链（Qwen3 no-think 预填）：assistant 段先置空 <think></think> 块，直接输出答案。
			const textToEncode =
				genMode === 'chat'
					? `<|im_start|>system\n你是一个有帮助的助手。请简洁地回答问题。<|im_end|>\n<|im_start|>user\n${inputText.trim()}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`
					: inputText.trim() || ' ';
			const ids = tokenizer.encode(textToEncode);
			await generateContinuation(tokenizer, ids, genLength, {
				signal: genAbortController.signal,
				onProgress: (state) => {
					// 逐步更新 UI：用户能即时看到已生成的 token 和箭头联系表
					genSequence = state.sequence;
					genSteps = state.steps;
					genProgress = state.step;
					genTotal = state.total;
					genElapsedMs = state.elapsedMs;
				}
			});
		} catch (e: any) {
			// 用户主动取消不当作错误
			if (e?.name === 'AbortError') {
				errorMsg = '';
			} else {
				errorMsg = `续写失败：${e?.message ?? e}`;
			}
		} finally {
			isGenerating = false;
			genAbortController = null;
		}
	}

	function cancelContinuation() {
		genAbortController?.abort();
	}

	// 切换生成模式：清空旧结果，避免不同模式的序列混显
	function switchMode(mode: GenMode) {
		if (isGenerating || mode === genMode) return;
		genMode = mode;
		genSequence = [];
		genSteps = [];
		genProgress = 0;
		genTotal = 0;
		genElapsedMs = 0;
	}

	function fmtWeight(w: number): string {
		return `${(w * 100).toFixed(1)}%`;
	}

	// 响应式：tokenizer / modelSession / 输入变化时防抖触发推理（$modelSession 自动订阅）
	let debounceTimer: ReturnType<typeof setTimeout> | undefined;
	let firstRun = true;
	$: if (tokenizer && $modelSession && inputText) {
		if (debounceTimer) clearTimeout(debounceTimer);
		const delay = firstRun ? 0 : 600;
		firstRun = false;
		debounceTimer = setTimeout(() => runAnalysis(), delay);
	}

	function setExample(text: string) {
		inputText = text;
	}

	// 相关性归一化到 0..1 用于背景色强度
	let relMax = 0;
	$: relMax = relevance.length ? Math.max(...relevance) : 0;
	function relIntensity(v: number): number {
		return relMax > 0 ? v / relMax : 0;
	}

	// 置信演化折线图坐标
	let chartW = 640;
	let chartH = 200;
	let padL = 40;
	let padB = 28;
	let padT = 12;
	let padR = 12;
	$: probMax = confidenceEvolution.length
		? Math.max(...confidenceEvolution.map((d) => d.probability), 1e-6)
		: 1;
	$: linePoints = confidenceEvolution
		.map((d, i) => {
			const x = padL + (i / Math.max(1, confidenceEvolution.length - 1)) * (chartW - padL - padR);
			const y = chartH - padB - (d.probability / probMax) * (chartH - padB - padT);
			return `${x},${y}`;
		})
		.join(' ');

	const fmtPct = (p: number) => `${(p * 100).toFixed(2)}%`;

	// Req 6：聚合生成阶段各步注意力 → 每个上下文 token 的「被关注度」。
	// 值越高表示该 token 在生成过程中被反复关注，用作底色深浅着色依据。
	$: genRelevance = (() => {
		const arr: number[] = new Array(genSequence.length).fill(0);
		for (const step of genSteps) {
			for (const rel of step.attentionTo) {
				if (rel.index < arr.length) arr[rel.index] += rel.weight;
			}
		}
		return arr;
	})();
	$: genRelMax = Math.max(...genRelevance, 1e-6);
	function genRelIntensity(v: number): number {
		return v / genRelMax;
	}

	// Req 6：测量 token DOM 位置并生成 SVG 曲线箭头路径。
	// 每个生成词 → 其 top-2 关注的前序 token（index < position），曲线向上拱起，
	// 线宽/不透明度按权重归一化，凸显「重点关注的注意力 token」。
	function measureArrows() {
		if (!arrowStage) {
			arrowPaths = [];
			return;
		}
		const stageRect = arrowStage.getBoundingClientRect();
		const centers = tokenEls.map((el) => {
			// 跳过未绑定或已脱离 DOM 的残留引用（序列缩短时 bind:this 可能留下旧值）
			if (!el || !el.isConnected) return null;
			const r = el.getBoundingClientRect();
			return {
				x: r.left - stageRect.left + r.width / 2,
				y: r.top - stageRect.top + r.height / 2,
				h: r.height
			};
		});
		const paths: ArrowPath[] = [];
		for (const step of genSteps) {
			const from = centers[step.position];
			if (!from) continue;
			// 仅画回溯箭头：指向当前生成位之前的前序 token
			const targets = step.attentionTo
				.filter((r) => r.index < step.position && centers[r.index])
				.slice(0, 2);
			const maxW = targets[0]?.weight || 1;
			for (const rel of targets) {
				const to = centers[rel.index]!;
				const midX = (from.x + to.x) / 2;
				const lift = Math.min(50, Math.abs(from.x - to.x) * 0.3 + 16);
				const ctrlY = Math.min(from.y, to.y) - lift;
				const startX = from.x.toFixed(1);
				const startY = (from.y - from.h / 2).toFixed(1);
				const endX = to.x.toFixed(1);
				const endY = (to.y - to.h / 2).toFixed(1);
				const d = `M ${startX} ${startY} Q ${midX.toFixed(1)} ${ctrlY.toFixed(1)} ${endX} ${endY}`;
				const norm = rel.weight / maxW;
				paths.push({
					d,
					w: 1 + norm * 3,
					opacity: 0.35 + norm * 0.5
				});
			}
		}
		arrowPaths = paths;
	}
	function scheduleMeasure() {
		if (typeof requestAnimationFrame !== 'undefined') {
			requestAnimationFrame(measureArrows);
		} else {
			measureArrows();
		}
	}
	// 序列/步进变化时（含生成中逐步推送）下一帧重测重绘
	$: if (genSequence.length || genSteps.length) {
		scheduleMeasure();
	}
</script>

<!-- Req 6：窗口尺寸变化时重新测量 token 位置并重绘箭头 -->
<svelte:window on:resize={scheduleMeasure} />
<div class="infolens-page">
	<!-- Req 1：顶栏大布标折叠为右上角小图标 + 可折叠信息卡片，节约顶行控件空间 -->
	<div class="il-icon-bar">
		<a href="/" class="il-icon-btn" title="返回主页" aria-label="返回主页">
			<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
				<path d="M19 12H5" /><path d="M12 19l-7-7 7-7" />
			</svg>
		</a>
		<button
			class="il-icon-btn"
			class:active={showInfo}
			on:click={() => (showInfo = !showInfo)}
			title="InfoLens 演示说明"
			aria-label="演示说明"
			aria-expanded={showInfo}
		>
			<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
				<circle cx="12" cy="12" r="10" /><line x1="12" y1="16" x2="12" y2="12" /><line x1="12" y1="8" x2="12.01" y2="8" />
			</svg>
		</button>
		{#if showInfo}
			<!-- 透明 backdrop：点击外部关闭信息卡片 -->
			<button class="il-info-backdrop" on:click={() => (showInfo = false)} aria-label="关闭说明"></button>
			<div class="il-info-popover">
				<div class="il-info-head">
					<h1>InfoLens 演示 · Qwen3-0.6B</h1>
					<button class="il-close" on:click={() => (showInfo = false)} aria-label="关闭">×</button>
				</div>
				<p class="il-subtitle">
					基于 Qwen3-0.6B <strong>真实权重</strong>的前向推理，展示 LLM 推理时的<strong>上下文相关性</strong>与<strong>候选词队列</strong>。
				</p>
				<p class="il-note">
					⚠️ 方法说明：浏览器端 ONNX Runtime 只能前向推理、无法反向传播，故此处「上下文相关性」采用<strong>末层注意力聚合</strong>（注意力相关性，<em>非</em>梯度归因），候选词与置信曲线均为真实前向计算结果。
				</p>
			</div>
		{/if}
	</div>

	<section class="il-controls">
		<textarea
			bind:value={inputText}
			rows="2"
			placeholder={genMode === 'chat'
				? '输入完整问题，模型将从回答开始逐字生成（如：中国首都是哪里？）…'
				: '输入文本，观察模型预测下一个词时的上下文相关性…'}
			class="il-input"
		></textarea>
		<div class="il-example-row">
			<span class="il-example-label">示例：</span>
			{#each examples as ex}
				<button class="il-example-btn" on:click={() => setExample(ex)}>{ex}</button>
			{/each}
		</div>
		<div class="il-slider-row">
			<label class="il-slider">
				候选词数 (top-k)：{topK}
				<input type="range" min="5" max="30" bind:value={topK} on:change={runAnalysis} />
			</label>
			<label class="il-slider">
				相关性层数（末 N 层）：{lastLayers}
				<input type="range" min="1" max="14" bind:value={lastLayers} on:change={runAnalysis} />
			</label>
			<button class="il-run-btn" on:click={runAnalysis} disabled={isRunning}>
				{isRunning ? '推理中…' : '运行推理'}
			</button>
		</div>
	</section>

	{#if loadProgress}
		<div class="il-loading">
			<div class="il-spinner"></div>
			<span>{loadProgress}</span>
		</div>
	{/if}

	{#if errorMsg}
		<div class="il-error">{errorMsg}</div>
	{/if}

	{#if candidates.length}
		<section class="il-results">
			<!-- 候选词队列 -->
			<div class="il-panel il-candidates">
				<h2>候选词队列 <span class="il-panel-sub">softmax(末位 logits) top-{topK}</span></h2>
				<div class="il-cand-list">
					{#each candidates as c, i}
						<button
							class="il-cand-item"
							class:selected={c.tokenId === selectedCandidateId}
							on:click={() => selectCandidate(c)}
						>
							<span class="il-cand-rank">{i + 1}</span>
							<span class="il-cand-token">{c.token}</span>
							<div class="il-cand-bar-wrap">
								<div class="il-cand-bar" style={`width:${c.probability * 100}%`}></div>
							</div>
							<span class="il-cand-pct">{fmtPct(c.probability)}</span>
						</button>
					{/each}
				</div>
				<p class="il-hint">点击候选词，查看其置信演化曲线。</p>
			</div>

			<!-- 上下文相关性 + 置信演化 -->
			<div class="il-panel il-right-stack">
				<div class="il-subpanel">
					<h2>上下文注意力相关性 <span class="il-panel-sub">末 {lastLayers} 层 · 跨 {get(modelMeta).attention_head_num} 头聚合 · 预测位 → 各 token</span></h2>
					<div class="il-relevance">
						{#each tokens as tok, i}
							<div class="il-rel-cell" style={`background: rgba(147, 51, 234, ${0.12 + relIntensity(relevance[i] || 0) * 0.85});`}>
								<span class="il-rel-tok">{tok}</span>
								<span class="il-rel-val">{((relevance[i] || 0) * 100).toFixed(1)}%</span>
							</div>
						{/each}
					</div>
					<p class="il-hint">颜色越深，预测下一个词时模型对该 token 关注越高。</p>
				</div>

				<div class="il-subpanel">
					<h2>
						候选词置信演化
						<span class="il-panel-sub">
							{selectedCandidateId !== null ? `候选「${candidates.find((c) => c.tokenId === selectedCandidateId)?.token ?? ''}」` : ''}
						</span>
					</h2>
					<svg viewBox={`0 0 ${chartW} ${chartH}`} class="il-chart" preserveAspectRatio="xMidYMid meet">
						<!-- y 轴刻度 -->
						{#each [0, 0.25, 0.5, 0.75, 1] as t}
							{@const y = chartH - padB - t * (chartH - padB - padT)}
							<line x1={padL} y1={y} x2={chartW - padR} y2={y} class="il-grid" />
							<text x={padL - 6} y={y + 3} class="il-axis-text" text-anchor="end">
								{(t * probMax * 100).toFixed(1)}%
							</text>
						{/each}
						<!-- x 轴 token 标签 -->
						{#each tokens as tok, i}
							{@const x = padL + (i / Math.max(1, tokens.length - 1)) * (chartW - padL - padR)}
							<text x={x} y={chartH - padB + 16} class="il-axis-text il-tick-text" text-anchor="middle">{tok.trim().slice(0, 4)}</text>
						{/each}
						<!-- 折线 -->
						{#if linePoints}
							<polyline points={linePoints} class="il-line" />
							{#each confidenceEvolution as d, i}
								{@const x = padL + (i / Math.max(1, confidenceEvolution.length - 1)) * (chartW - padL - padR)}
								{@const y = chartH - padB - (d.probability / probMax) * (chartH - padB - padT)}
								<circle cx={x} cy={y} r="3" class="il-dot" />
							{/each}
						{/if}
						<text x={padL} y={padT} class="il-axis-label">概率</text>
					</svg>
					<p class="il-hint">每个位置预测「下一个词」时，模型对选中候选词的置信概率随上下文累积的变化。</p>
				</div>
			</div>
		</section>
		{:else if !loadProgress && !errorMsg}
			<div class="il-loading"><span>等待模型就绪…</span></div>
		{/if}

	<!-- 自循环续写 · 箭头文字联系表 -->
	{#if candidates.length}
		<section class="il-panel il-continuation">
			<div class="il-cont-header">
				<h2>
					{genMode === 'chat' ? '对话问答 · 逐字生成' : '自循环续写 · 箭头文字联系表'}
				</h2>
				<div class="il-cont-controls">
					<!-- 模式切换：续写 / 对话 -->
					<div class="il-mode-switch" role="tablist">
						<button
							class="il-mode-btn"
							class:active={genMode === 'continuation'}
							on:click={() => switchMode('continuation')}
							disabled={isGenerating}
						>续写模式</button>
						<button
							class="il-mode-btn"
							class:active={genMode === 'chat'}
							on:click={() => switchMode('chat')}
							disabled={isGenerating}
						>对话模式</button>
					</div>
					<label class="il-slider">
						生成长度：{genLength}
						<input type="range" min="3" max="16" bind:value={genLength} disabled={isGenerating} />
					</label>
					{#if isGenerating}
						<button class="il-cancel-btn" on:click={cancelContinuation}>取消</button>
					{:else}
						<button class="il-run-btn" on:click={runContinuation}>
							{genMode === 'chat' ? '生成回答' : '生成续写'}
						</button>
					{/if}
				</div>
			</div>
			<p class="il-hint">
				{genMode === 'chat'
					? '用户一次性提完问题，模型从回答的第一个词开始逐步贪心解码（argmax）。每个生成词通过末层注意力指向其最关注的前序 token，观察大模型如何「思考」回答。'
					: '基于 Qwen3 真实权重逐步贪心解码（argmax）。每个生成词通过末层注意力（跨头平均）指向其最关注的前序 token，箭头粗细 = 注意力权重。'}
			</p>

				{#if isGenerating}
					<!-- 进度条：逐步显示已完成步数与耗时 -->
					<div class="il-progress">
						<div class="il-progress-bar">
							<div
								class="il-progress-fill"
								style={`width:${genTotal > 0 ? (genProgress / genTotal) * 100 : 0}%`}
							></div>
						</div>
						<span class="il-progress-text">
							{genProgress}/{genTotal} 步 · 已用 {(genElapsedMs / 1000).toFixed(1)}s
							{#if genProgress > 0}
								· 约 {((genElapsedMs / genProgress) * (genTotal - genProgress) / 1000).toFixed(1)}s 剩余
							{/if}
						</span>
					</div>
				{/if}

				{#if genSequence.length}
					{#if genMode === 'chat'}
						<!-- 对话模式：分「问题」和「回答」两行展示 -->
						<div class="il-seq-row il-chat-row">
							<span class="il-seq-label il-q-label">问题：</span>
							<div class="il-seq-tokens">
								{#each genSequence.filter((it) => !it.isGenerated) as item, i}
									<span class="il-seq-tok il-q-tok" title={`位置 ${i} · ID ${item.tokenId}`}>{item.token}</span>
								{/each}
							</div>
						</div>
						<div class="il-seq-row il-chat-row">
							<span class="il-seq-label il-a-label">回答：</span>
							<div class="il-seq-tokens">
								{#each genSequence.filter((it) => it.isGenerated) as item, i}
									<span class="il-seq-tok il-a-tok" title={`位置 ${item.position ?? i} · ID ${item.tokenId}`}>{item.token}</span>
									{#if i < genSequence.filter((it) => it.isGenerated).length - 1}
										<span class="il-seq-arrow">→</span>
									{/if}
								{/each}
								{#if isGenerating}
									<span class="il-seq-cursor">▍</span>
								{/if}
							</div>
						</div>
					{:else}
						<!-- 续写模式：单行展示输入+续写 -->
						<div class="il-seq-row">
							<span class="il-seq-label">续写序列：</span>
							<div class="il-seq-tokens">
								{#each genSequence as item, i}
									<span
										class="il-seq-tok"
										class:generated={item.isGenerated}
										title={`位置 ${i} · ID ${item.tokenId}`}
									>{item.token}</span>
									{#if i < genSequence.length - 1}
										<span class="il-seq-arrow">→</span>
									{/if}
								{/each}
								{#if isGenerating}
									<span class="il-seq-cursor">▍</span>
								{/if}
				</div>
			</div>
		{/if}

					<!-- Req 6：注意力箭头连线图 -->
					{#if genSequence.length && genSteps.length}
						<div class="il-arrow-panel">
							<h3>
								注意力箭头连线
								<span class="il-panel-sub">生成词 → 其最关注的前序 token（曲线粗细/深浅 = 权重）</span>
							</h3>
							<div class="il-arrow-stage" bind:this={arrowStage}>
								<svg class="il-arrow-svg" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
									<defs>
										<marker
											id="il-arrow-head"
											viewBox="0 0 10 10"
											refX="8"
											refY="5"
											markerWidth="5"
											markerHeight="5"
											orient="auto-start-reverse"
										>
											<path d="M 0 0 L 10 5 L 0 10 z" fill="#7c3aed" />
										</marker>
									</defs>
									{#each arrowPaths as p}
										<path
											d={p.d}
											stroke="#7c3aed"
											stroke-width={p.w}
											stroke-opacity={p.opacity}
											fill="none"
											stroke-linecap="round"
											marker-end="url(#il-arrow-head)"
										/>
									{/each}
								</svg>
								<div class="il-arrow-tokens">
									{#each genSequence as item, i}
										{@const isGen = item.isGenerated}
										{@const rel = !isGen ? genRelIntensity(genRelevance[i] || 0) : 0}
										<span
											class="il-arrow-tok"
											class:generated={isGen}
											class:context={!isGen}
											style={isGen
												? ''
												: `background: rgba(147, 51, 234, ${0.08 + rel * 0.78}); border-color: rgba(147, 51, 234, ${0.2 + rel * 0.5});`}
											bind:this={tokenEls[i]}
											data-index={i}
											title={isGen
												? `生成词（位置 ${item.position ?? i}）`
												: `上下文 token · 生成阶段被关注度 ${(rel * 100).toFixed(0)}%`}
										>{item.token}</span>
									{/each}
								</div>
							</div>
							<p class="il-hint">
								底色深浅 = 该上下文 token 在生成过程中被反复关注的程度；箭头 = 每个生成词注意力指回的前序 token（top-2）。
							</p>
						</div>
					{/if}

					<!-- 箭头文字联系表 -->
					<div class="il-rel-table-wrap">
						<table class="il-rel-table">
							<thead>
								<tr>
									<th class="il-col-step">步骤</th>
									<th class="il-col-gen">生成词</th>
									<th class="il-col-rel">主要关注（箭头 = 注意力指向）</th>
								</tr>
							</thead>
							<tbody>
								{#each genSteps as step, si}
									<tr>
										<td class="il-col-step">{si + 1}</td>
										<td class="il-col-gen">
											<span class="il-gen-token">{step.token}</span>
										</td>
										<td class="il-col-rel">
											<div class="il-rel-chips">
												{#each step.attentionTo as rel, ri}
													{#if ri > 0}
														<span class="il-rel-arrow">←</span>
													{/if}
													<span
														class="il-rel-chip"
														style={`--rel-w: ${Math.min(1, rel.weight / (step.attentionTo[0]?.weight || 1))};`}
														title={`位置 ${rel.index} · 权重 ${fmtWeight(rel.weight)}`}
													>
														<span class="il-rel-chip-tok">{rel.token || '[空]'}</span>
														<span class="il-rel-chip-w">{fmtWeight(rel.weight)}</span>
													</span>
												{/each}
											</div>
										</td>
									</tr>
								{/each}
							</tbody>
						</table>
					</div>
				{:else if !isGenerating}
					<div class="il-loading"><span>点击「生成续写」查看箭头文字联系表</span></div>
				{/if}
			</section>
		{/if}
	</div>

<style lang="scss">
	.infolens-page {
		position: relative; // Req 1：作为右上角图标条的定位锚点
		max-width: 1200px;
		margin: 0 auto;
		padding: 1.5rem 1.5rem 4rem;
		font-family: system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
		color: #334155;
	}
	/* Req 1：顶栏大布标 → 右上角小图标 + 可折叠信息卡片 */
	.il-icon-bar {
		position: absolute;
		top: 1rem;
		right: 1rem;
		z-index: 50;
		display: inline-flex;
		gap: 0.4rem;
	}
	.il-icon-btn {
		display: inline-flex;
		align-items: center;
		justify-content: center;
		width: 2rem;
		height: 2rem;
		border-radius: 0.45rem;
		border: 1px solid #e2e8f0;
		background: #fff;
		color: #64748b;
		cursor: pointer;
		transition: all 0.15s;
		text-decoration: none;
		&:hover {
			border-color: #8b5cf6;
			color: #7c3aed;
			background: #f5f3ff;
		}
		&.active {
			border-color: #8b5cf6;
			color: #7c3aed;
			background: #f5f3ff;
		}
	}
	.il-info-backdrop {
		position: fixed;
		inset: 0;
		z-index: 55;
		background: transparent;
		border: none;
		cursor: default;
		padding: 0;
	}
	.il-info-popover {
		position: absolute;
		top: calc(100% + 0.4rem);
		right: 0;
		width: 24rem;
		max-width: calc(100vw - 2rem);
		background: #fff;
		border: 1px solid #e2e8f0;
		border-radius: 0.6rem;
		box-shadow: 0 8px 28px rgba(0, 0, 0, 0.14);
		padding: 0.9rem 1rem;
		z-index: 60;
		h1 {
			font-size: 1.1rem;
			font-weight: 700;
			margin: 0;
			background: linear-gradient(to right, #3b82f6 0%, #8b5cf6 60%);
			-webkit-background-clip: text;
			background-clip: text;
			-webkit-text-fill-color: transparent;
		}
		.il-info-head {
			display: flex;
			align-items: center;
			justify-content: space-between;
			gap: 0.5rem;
			margin-bottom: 0.5rem;
		}
		.il-close {
			border: none;
			background: transparent;
			font-size: 1.3rem;
			line-height: 1;
			color: #94a3b8;
			cursor: pointer;
			&:hover {
				color: #475569;
			}
		}
		.il-subtitle {
			margin: 0 0 0.5rem;
			font-size: 0.85rem;
			color: #475569;
		}
		.il-note {
			margin: 0;
			font-size: 0.78rem;
			color: #b45309;
			background: #fef3c7;
			border: 1px solid #fde68a;
			border-radius: 0.4rem;
			padding: 0.5rem 0.7rem;
			line-height: 1.5;
		}
	}
	.il-controls {
		background: #f8fafc;
		border: 1px solid #e2e8f0;
		border-radius: 0.6rem;
		padding: 1rem;
		margin-bottom: 1.25rem;
	}
	.il-input {
		width: 100%;
		resize: vertical;
		border: 1px solid #cbd5e1;
		border-radius: 0.4rem;
		padding: 0.6rem 0.7rem;
		font-size: 0.95rem;
		font-family: inherit;
		&:focus {
			outline: none;
			border-color: #6366f1;
			box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.2);
		}
	}
	.il-example-row {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.4rem;
		margin: 0.6rem 0;
		.il-example-label {
			font-size: 0.8rem;
			color: #64748b;
		}
	}
	.il-example-btn {
		font-size: 0.8rem;
		padding: 0.25rem 0.6rem;
		border: 1px solid #c7d2fe;
		background: #eef2ff;
		color: #4338ca;
		border-radius: 1rem;
		cursor: pointer;
		&:hover {
			background: #e0e7ff;
		}
	}
	.il-slider-row {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 1.25rem;
		margin-top: 0.5rem;
	}
	.il-slider {
		font-size: 0.85rem;
		color: #475569;
		display: flex;
		align-items: center;
		gap: 0.5rem;
		input[type='range'] {
			width: 140px;
		}
	}
	.il-run-btn {
		margin-left: auto;
		padding: 0.5rem 1.2rem;
		background: linear-gradient(to right, #6366f1, #8b5cf6);
		color: white;
		border: none;
		border-radius: 0.4rem;
		font-size: 0.9rem;
		font-weight: 600;
		cursor: pointer;
		&:disabled {
			opacity: 0.6;
			cursor: not-allowed;
		}
	}
	.il-cancel-btn {
		margin-left: auto;
		padding: 0.5rem 1.2rem;
		background: #fef2f2;
		color: #dc2626;
		border: 1px solid #fecaca;
		border-radius: 0.4rem;
		font-size: 0.9rem;
		font-weight: 600;
		cursor: pointer;
		transition: all 0.15s;
		&:hover {
			background: #fee2e2;
			border-color: #fca5a5;
		}
	}
	.il-progress {
		display: flex;
		align-items: center;
		gap: 0.75rem;
		margin: 0.75rem 0;
		padding: 0.6rem 0.8rem;
		background: #f5f3ff;
		border: 1px solid #ddd6fe;
		border-radius: 0.4rem;
		.il-progress-bar {
			flex: 1;
			height: 8px;
			background: #ede9fe;
			border-radius: 4px;
			overflow: hidden;
			.il-progress-fill {
				height: 100%;
				background: linear-gradient(to right, #6366f1, #8b5cf6);
				border-radius: 4px;
				transition: width 0.3s ease;
			}
		}
		.il-progress-text {
			font-size: 0.8rem;
			color: #5b21b6;
			font-weight: 500;
			white-space: nowrap;
		}
	}
	.il-loading {
		display: flex;
		align-items: center;
		justify-content: center;
		gap: 0.75rem;
		padding: 2rem;
		color: #64748b;
		font-size: 0.9rem;
	}
	.il-spinner {
		width: 22px;
		height: 22px;
		border: 3px solid #e2e8f0;
		border-top-color: #6366f1;
		border-radius: 50%;
		animation: il-spin 0.8s linear infinite;
	}
	@keyframes il-spin {
		to {
			transform: rotate(360deg);
		}
	}
	.il-error {
		color: #b91c1c;
		background: #fee2e2;
		border: 1px solid #fecaca;
		border-radius: 0.4rem;
		padding: 0.7rem;
		font-size: 0.85rem;
	}
	.il-results {
		display: grid;
		grid-template-columns: 360px 1fr;
		gap: 1.25rem;
		align-items: start;
	}
	.il-panel {
		background: white;
		border: 1px solid #e2e8f0;
		border-radius: 0.6rem;
		padding: 1rem;
		h2 {
			font-size: 1rem;
			font-weight: 600;
			margin: 0 0 0.75rem;
			color: #1e293b;
		}
		.il-panel-sub {
			font-size: 0.75rem;
			font-weight: 400;
			color: #94a3b8;
		}
	}
	.il-right-stack {
		display: flex;
		flex-direction: column;
		gap: 1.25rem;
	}
	.il-subpanel {
		background: white;
		border: 1px solid #e2e8f0;
		border-radius: 0.6rem;
		padding: 1rem;
		h2 {
			font-size: 1rem;
			font-weight: 600;
			margin: 0 0 0.75rem;
			color: #1e293b;
		}
		.il-panel-sub {
			font-size: 0.75rem;
			font-weight: 400;
			color: #94a3b8;
		}
	}
	.il-cand-list {
		display: flex;
		flex-direction: column;
		gap: 0.3rem;
		max-height: 560px;
		overflow-y: auto;
	}
	.il-cand-item {
		display: grid;
		// 中文候选 token 较宽，token 列从 5.5rem 放宽到 8rem，避免裁剪
		grid-template-columns: 1.5rem 8rem 1fr 3.5rem;
		align-items: center;
		gap: 0.5rem;
		padding: 0.35rem 0.5rem;
		border: 1px solid transparent;
		border-radius: 0.35rem;
		background: #f8fafc;
		cursor: pointer;
		text-align: left;
		font-size: 0.85rem;
		&:hover {
			background: #f1f5f9;
		}
		&.selected {
			border-color: #8b5cf6;
			background: #f5f3ff;
		}
		.il-cand-rank {
			color: #94a3b8;
			font-size: 0.75rem;
			text-align: center;
		}
		.il-cand-token {
			font-weight: 600;
			color: #1e293b;
			overflow: hidden;
			text-overflow: ellipsis;
			white-space: nowrap;
		}
		.il-cand-bar-wrap {
			height: 10px;
			background: #e2e8f0;
			border-radius: 5px;
			overflow: hidden;
		}
		.il-cand-bar {
			height: 100%;
			background: linear-gradient(to right, #6366f1, #8b5cf6);
		}
		.il-cand-pct {
			font-size: 0.75rem;
			color: #475569;
			text-align: right;
			font-family: monospace;
		}
	}
	.il-relevance {
		display: flex;
		flex-wrap: wrap;
		gap: 0.3rem;
	}
	.il-rel-cell {
		display: flex;
		flex-direction: column;
		align-items: center;
		padding: 0.4rem 0.55rem;
		border-radius: 0.35rem;
		// 中文 token 较宽，min-width 从 2.6rem 放宽到 3.2rem，避免拥挤遮挡
		min-width: 3.2rem;
		border: 1px solid #e2e8f0;
		.il-rel-tok {
			font-size: 0.9rem;
			font-weight: 600;
			color: #1e293b;
			// 允许长 token 完整显示，不换行不裁剪
			white-space: nowrap;
		}
		.il-rel-val {
			font-size: 0.7rem;
			color: #475569;
			font-family: monospace;
			margin-top: 0.15rem;
		}
	}
	.il-chart {
		width: 100%;
		height: 220px;
	}
	.il-grid {
		stroke: #e2e8f0;
		stroke-width: 1;
	}
	.il-line {
		fill: none;
		stroke: #8b5cf6;
		stroke-width: 2.5;
		stroke-linejoin: round;
	}
	.il-dot {
		fill: #8b5cf6;
	}
	.il-axis-text {
		font-size: 10px;
		fill: #94a3b8;
	}
	.il-tick-text {
		fill: #64748b;
	}
	.il-axis-label {
		font-size: 11px;
		fill: #64748b;
	}
	.il-hint {
		font-size: 0.75rem;
		color: #94a3b8;
		margin: 0.6rem 0 0;
	}
	@media (max-width: 860px) {
		.il-results {
			grid-template-columns: 1fr;
		}
	}

	/* ---- 自循环续写 · 箭头文字联系表 ---- */
	.il-continuation {
		margin-top: 1.25rem;
	}
	.il-cont-header {
		display: flex;
		align-items: center;
		justify-content: space-between;
		flex-wrap: wrap;
		gap: 0.75rem;
		margin-bottom: 0.5rem;
		h2 {
			margin: 0;
		}
		.il-cont-controls {
			display: flex;
			align-items: center;
			gap: 1rem;
			flex-wrap: wrap;
		}
	}
	/* 模式切换按钮组（续写 / 对话） */
	.il-mode-switch {
		display: inline-flex;
		border: 1px solid #c7d2fe;
		border-radius: 0.4rem;
		overflow: hidden;
		background: #eef2ff;
	}
	.il-mode-btn {
		padding: 0.35rem 0.85rem;
		font-size: 0.82rem;
		font-weight: 500;
		color: #4338ca;
		background: transparent;
		border: none;
		cursor: pointer;
		transition: all 0.15s;
		&.active {
			background: linear-gradient(135deg, #6366f1, #8b5cf6);
			color: white;
		}
		&:disabled {
			opacity: 0.5;
			cursor: not-allowed;
		}
		&:not(.active):not(:disabled):hover {
			background: #e0e7ff;
		}
	}
	.il-seq-row {
		display: flex;
		align-items: flex-start;
		gap: 0.5rem;
		margin: 1rem 0;
		flex-wrap: wrap;
		.il-seq-label {
			font-size: 0.85rem;
			color: #64748b;
			padding-top: 0.25rem;
			flex-shrink: 0;
		}
		.il-seq-tokens {
			display: flex;
			flex-wrap: wrap;
			align-items: center;
			gap: 0.2rem;
		}
		.il-seq-tok {
			display: inline-block;
			padding: 0.25rem 0.5rem;
			border-radius: 0.3rem;
			font-size: 0.9rem;
			font-weight: 500;
			background: #f1f5f9;
			color: #475569;
			border: 1px solid #e2e8f0;
			&.generated {
				background: linear-gradient(135deg, #ede9fe, #ddd6fe);
				color: #5b21b6;
				border-color: #c4b5fd;
				font-weight: 600;
			}
		}
		/* 对话模式：问题/回答 行样式 */
		.il-chat-row {
			margin: 0.5rem 0;
		}
		.il-q-label {
			color: #475569 !important;
			font-weight: 500;
		}
		.il-a-label {
			color: #5b21b6 !important;
			font-weight: 600;
		}
		.il-q-tok {
			/* 问题 token：灰底，非高亮 */
			background: #f1f5f9;
			color: #64748b;
			border-color: #e2e8f0;
			font-weight: 500;
		}
		.il-a-tok {
			/* 回答 token：紫色高亮，逐字生成时突出显示 */
			background: linear-gradient(135deg, #ede9fe, #ddd6fe);
			color: #5b21b6;
			border-color: #c4b5fd;
			font-weight: 600;
		}
		.il-seq-arrow {
			color: #cbd5e1;
			font-size: 0.75rem;
		}
		.il-seq-cursor {
			color: #8b5cf6;
			font-size: 0.9rem;
			animation: il-blink 1s step-end infinite;
		}
	}
	@keyframes il-blink {
		50% {
			opacity: 0;
		}
	}
	.il-rel-table-wrap {
		overflow-x: auto;
		margin-top: 0.5rem;
		border-radius: 0.4rem;
		border: 1px solid #e2e8f0;
	}
	.il-rel-table {
		width: 100%;
		border-collapse: collapse;
		font-size: 0.88rem;
		thead {
			background: #f8fafc;
			th {
				padding: 0.55rem 0.7rem;
				text-align: left;
				font-weight: 600;
				color: #475569;
				border-bottom: 1px solid #e2e8f0;
				font-size: 0.8rem;
			}
		}
		tbody {
			tr {
				border-bottom: 1px solid #f1f5f9;
				&:last-child {
					border-bottom: none;
				}
				&:hover {
					background: #fafbff;
				}
			}
			td {
				padding: 0.55rem 0.7rem;
				vertical-align: middle;
			}
		}
		.il-col-step {
			width: 3rem;
			text-align: center;
			color: #94a3b8;
			font-family: monospace;
		}
		.il-col-gen {
			width: 5rem;
			text-align: center;
		}
		.il-gen-token {
			display: inline-block;
			padding: 0.2rem 0.55rem;
			border-radius: 0.3rem;
			background: linear-gradient(135deg, #ede9fe, #ddd6fe);
			color: #5b21b6;
			font-weight: 600;
			font-size: 0.92rem;
		}
	}
	.il-rel-chips {
		display: flex;
		align-items: center;
		flex-wrap: wrap;
		gap: 0.25rem;
	}
	.il-rel-arrow {
		color: #cbd5e1;
		font-size: 0.8rem;
	}
	.il-rel-chip {
		display: inline-flex;
		align-items: center;
		gap: 0.3rem;
		padding: 0.2rem 0.5rem;
		border-radius: 0.3rem;
		background: rgba(139, 92, 246, calc(0.08 + var(--rel-w, 0.3) * 0.25));
		border: 1px solid rgba(139, 92, 246, calc(0.15 + var(--rel-w, 0.3) * 0.35));
		.il-rel-chip-tok {
			font-weight: 500;
			color: #1e293b;
			font-size: 0.88rem;
		}
		.il-rel-chip-w {
			font-size: 0.72rem;
			color: #7c3aed;
			font-family: monospace;
		}
	}

	/* Req 6：注意力箭头连线图 */
	.il-arrow-panel {
		margin: 1rem 0 0.5rem;
		padding: 0.9rem 1rem 1rem;
		background: #fafaff;
		border: 1px solid #ddd6fe;
		border-radius: 0.5rem;
		h3 {
			font-size: 0.95rem;
			font-weight: 600;
			margin: 0 0 0.6rem;
			color: #5b21b6;
		}
		.il-panel-sub {
			font-size: 0.72rem;
			font-weight: 400;
			color: #94a3b8;
		}
	}
	.il-arrow-stage {
		position: relative;
		// 顶部留出曲线拱起的绘制空间（lift 上限约 50px）
		padding: 2.75rem 0.3rem 0.5rem;
		background: #fff;
		border: 1px solid #ede9fe;
		border-radius: 0.4rem;
		overflow: visible;
	}
	.il-arrow-svg {
		position: absolute;
		top: 0;
		left: 0;
		width: 100%;
		height: 100%;
		pointer-events: none;
		overflow: visible;
	}
	.il-arrow-tokens {
		position: relative;
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.25rem;
	}
	.il-arrow-tok {
		display: inline-block;
		padding: 0.22rem 0.45rem;
		border-radius: 0.3rem;
		font-size: 0.9rem;
		font-weight: 500;
		line-height: 1.2;
		border: 1px solid #e2e8f0;
		background: #f8fafc;
		color: #334155;
		white-space: nowrap;
		&.context {
			// 上下文 token：底色由内联 style 按聚合注意力深浅着色
			color: #1e293b;
		}
		&.generated {
			// 生成词：紫色高亮，作为箭头起点突出
			background: linear-gradient(135deg, #8b5cf6, #7c3aed);
			color: #fff;
			border-color: #6d28d9;
			font-weight: 600;
			box-shadow: 0 1px 3px rgba(124, 58, 237, 0.35);
		}
	}
</style>
