<script lang="ts">
	// 上下文关系 / 文本自身信息 面板（InfoLens 风格重构 v3）
	//
	// 两大主线（极简清晰）：
	//  ① 上下文关系（Context-attribution DAG，InfoLens Propagated 模式）：
	//     点击任意 token → 展示其直接来源（hop1，画圈）+ 沿注意力图向上游递归展开的
	//     链式边（hop2+，份额乘性衰减 → 深层连线自然淡化），形成「衰减淡化的前序链式连线」。
	//     边强度 = InfoLens genAttributeDagEdgeRenderStrength（池内 max 归一）。
	//     箭头不透明度与线逐边同值（原版逐边 marker），杜绝「浅线深箭头」。
	//     同行 token → 顶部贝塞尔弧线（绕开 token，不遮挡）；跨行 → 边界剪裁直线。
	//  ② 文本自身信息（surprisal）：InfoLens SurprisalColorConfig——绝对线性色标，
	//     normalized = clamp01(surprisal / 18 bits)，α = normalized × 0.7。
	//     （18 bits = ZERO_CONFIDENCE_PROBABILITY_BASELINE 2^-18，非 3bits 误标）
	//     高 surprisal token → 红色底色；函数词（<1 bit）几乎不染色 → 高亮稀疏聚焦。
	import { tokens, modelData, blockIdx, modelMeta, predictedToken, inputTokenCount } from '~/store';
	import { computeAttentionRelevance } from '~/utils/data';

	type AttnResult = {
		relevance: number[];
		edges: { from: number; to: number; weight: number; strength: number }[];
		chipEdges: { from: number; weight: number; strength: number }[];
		generatedPositions: number[];
		predictedPos: number;
		maxRel: number;
		usedLayer: number;
		inputBoundary: number;
	};

	export let embedded = false;
	export let mode: 'continuation' | 'chat' = 'continuation';

	$: tokenList = $tokens ?? [];
	$: T = tokenList.length;

	// ---- 焦点归因状态 ----
	// userFocus = null：默认焦点（最后一个生成 token，或预测 chip）。
	// userFocus = 0..T-1：聚焦该 token；userFocus = T：聚焦预测 chip。
	let userFocus: number | null = null;
	let prevT = 0;
	// token 数变化（新推理 / 生成完成）时重置焦点为默认，避免索引越界。
	$: if (T !== prevT) {
		userFocus = null;
		prevT = T;
	}

	// 缓存：生成过程中 tokens 可能被重置，保留上一次有效结果。
	let cachedAttn: AttnResult | null = null;
	let cachedTokens: string[] = [];
	let cachedSurprisal: number[] | null = null;
	let cachedFocus: number | null = null;

	// ChatML 结构标记判定（与 parseChatMLSegments 的 isMarker 保持一致）。
	// 这些 token 在对话模式不渲染 DOM → center 为 null → 归因边被跳过。
	// 默认焦点必须跳过它们，否则面板无连线（用户看到空白归因）。
	function isMarkerToken(text: string): boolean {
		if (!text) return true;
		const t = text.trim();
		if (t === '') return true;
		if (t === '<|im_start|>' || t === '<|im_end|>') return true;
		if (t === 'system' || t === 'user' || t === 'assistant') return true;
		if (t === '<think>' || t === '</think>') return true;
		if (t === '[换行]' || t === '\n') return true;
		return false;
	}

	// 默认焦点：有生成 token → 最后一个非标记生成 token；无 → 预测 chip（T）。
	// inputTokenCount 标记输入边界，T > inputTokenCount 表示有生成 token。
	// 对话模式下跳过 ChatML 结构标记（不渲染 DOM，聚焦它们无归因可展示）。
	$: defaultFocus = (() => {
		if (T <= 0) return -1;
		if ($inputTokenCount > 0 && T > $inputTokenCount) {
			if (mode === 'chat') {
				for (let p = T - 1; p >= $inputTokenCount; p--) {
					if (!isMarkerToken(tokenList[p])) return p;
				}
			}
			return T - 1;
		}
		return T;
	})();
	$: effectiveFocus =
		userFocus !== null && userFocus >= 0 && userFocus <= T ? userFocus : defaultFocus;

	$: liveAttn = computeAttentionRelevance(
		$modelData,
		$blockIdx,
		$modelMeta,
		tokenList.length,
		$inputTokenCount,
		tokenList,
		effectiveFocus
	);
	$: effectiveLive = liveAttn && liveAttn.maxRel > 0 ? liveAttn : null;
	$: if (effectiveLive) {
		cachedAttn = effectiveLive;
		cachedTokens = tokenList;
		cachedSurprisal =
			liveSurprisal && liveSurprisal.length === tokenList.length ? liveSurprisal : null;
		cachedFocus = effectiveFocus;
	}
	$: attn = effectiveLive ?? cachedAttn;
	// 重置/模式切换清空面板（Req 4）：clearModelData 后 outputs 为空对象且 tokens 被清空，
	// 此时缓存已失效，必须一并清除，否则面板残留上一次推理的连线/底色。
	$: if (!effectiveLive && (!$modelData?.outputs || Object.keys($modelData?.outputs ?? {}).length === 0)) {
		cachedAttn = null;
		cachedTokens = [];
		cachedSurprisal = null;
		cachedFocus = null;
	}
	$: displayTokens = effectiveLive ? tokenList : cachedAttn ? cachedTokens : tokenList;
	$: displayFocus = effectiveLive ? effectiveFocus : cachedFocus ?? defaultFocus;
	$: predictedTok = $predictedToken?.token || '';

	// ---- ② 文本自身信息（surprisal 着色） ----
	// InfoLens SurprisalColorConfig：绝对线性色标，18 bits 顶格（2^-18 零置信基线）。
	const SURPRISAL_RED_RGB = '255, 71, 64';
	const SURPRISAL_MAX_ALPHA = 0.7;
	const SURPRISAL_COLOR_MAP_MAX = 18;

	$: liveSurprisal =
		$modelData?.surprisal && $modelData.surprisal.length > 0 ? $modelData.surprisal : null;
	$: effectiveSurprisal =
		liveSurprisal && liveSurprisal.length === displayTokens.length
			? liveSurprisal
			: cachedSurprisal && cachedSurprisal.length === displayTokens.length
				? cachedSurprisal
				: null;

	function informativeIntensity(i: number): number {
		if (effectiveSurprisal) {
			const s = effectiveSurprisal[i] || 0;
			if (s <= 0) return 0;
			// 修复4：感知曲线 γ=0.65 —— 绝对 18bit 标尺锚定不变（InfoLens 同款），
			// 非线性提亮中低 surprisal 区间：2bit 0.11→0.23、4bit 0.22→0.35、
			// 8bit 0.44→0.58。线性映射下真实关键词（模型对其有 2~4 bit 不确定度）
			// 几乎不可辨，只有开头几个高 surprisal token 可见 —— 即「后文大量
			// 没信息含量，包括关键词」的观感来源。
			return Math.max(0, Math.min(1, (s / SURPRISAL_COLOR_MAP_MAX) ** 0.65));
		}
		if (!attn || attn.maxRel <= 0) return 0;
		return Math.min(1, (attn.relevance[i] || 0) / attn.maxRel);
	}
	// 纯标点/符号 token（引号、顿号、省略号、装饰符等）与显示占位符（[换行]/[制表]/
	// [回车] —— 含字母故不被 \p{P} 匹配，此前以全强度高亮，即「[换行]获得高亮很多」
	// 的直接原因）：surprisal 数值保留（tooltip 展示真实 bits），但视觉降权 ×0.15 ——
	// 标点不承载语义重点，高亮应稀疏聚焦在实义词上。InfoLens demo 数据标点
	// avg surprisal 仅 ~0.19 bits 几乎不染色；本项目对用户输入计算 surprisal，
	// 手输标点概率天然偏低，需在渲染层补偿。
	const PUNCT_ONLY_RE = /^[\p{P}\p{S}\s「」『』“”‘’…—·]+$/u;
	const STRUCT_PLACEHOLDER_RE = /^\[(换行|制表|回车|空格)\]$/;
	function tokenStructFactor(text: string): number {
		if (STRUCT_PLACEHOLDER_RE.test(text)) return 0.15;
		return PUNCT_ONLY_RE.test(text) ? 0.15 : 1;
	}
	function tokenBgStyle(i: number): string {
		const text = displayTokens[i] ?? '';
		const punctFactor = tokenStructFactor(text);
		const intensity = informativeIntensity(i) * punctFactor;
		if (intensity <= 0) return '';
		const alpha = intensity * SURPRISAL_MAX_ALPHA;
		return `background: rgba(${SURPRISAL_RED_RGB}, ${alpha.toFixed(3)});`;
	}
	function isGeneratedToken(i: number): boolean {
		if (!attn) return false;
		return i >= attn.inputBoundary && i < displayTokens.length;
	}
	function isFocusToken(i: number): boolean {
		return displayFocus === i;
	}
	// 焦点 token 的直接来源集合（hop1，用于画圈高亮 + tooltip）。
	// value = 归一强度 [0,1]（InfoLens 池内 max 归一）。
	// displayFocus 与 displayTokens/attn 同步（live 或 cached），用 displayTokens.length 判 chip。
	$: focusSources = (() => {
		const m = new Map<number, number>();
		if (!attn) return m;
		for (const e of attn.edges) {
			if (e.to === displayFocus) {
				m.set(e.from, Math.max(m.get(e.from) ?? 0, e.strength ?? e.weight));
			}
		}
		if (displayFocus === displayTokens.length) {
			for (const e of attn.chipEdges) {
				m.set(e.from, Math.max(m.get(e.from) ?? 0, e.strength ?? e.weight));
			}
		}
		return m;
	})();
	function isSourceToken(i: number): boolean {
		return focusSources.has(i);
	}
	function sourceNorm(i: number): number {
		// hop1 强度已按池内 max 归一（最强来源 = 1）
		return focusSources.get(i) ?? 0;
	}

	// ---- 对话模式 ChatML 角色分段 ----
	type AttnToken = { text: string; index: number; isMarker: boolean };
	type AttnSegment = {
		role: 'system' | 'user' | 'assistant' | 'other';
		tokens: AttnToken[];
		isPending?: boolean;
	};
	$: segments = mode === 'chat' ? parseChatMLSegments(displayTokens) : [];

	function parseChatMLSegments(list: string[]): AttnSegment[] {
		const segs: AttnSegment[] = [];
		let cur: AttnSegment | null = null;
		let i = 0;
		const isNL = (t: string) => t === '[换行]' || t === '\n' || t === ' ';
		// Qwen3 关闭思考模式后 prompt 预置空 <think></think> 块 —— 面板中隐藏
		const isMarker = (t: string) =>
			t === '<|im_start|>' || t === '<|im_end|>' || t === '<think>' || t === '</think>' || isNL(t);
		while (i < list.length) {
			const tok = list[i];
			if (tok === '<|im_start|>') {
				if (cur) segs.push(cur);
				const roleTok = list[i + 1] || '';
				const role: AttnSegment['role'] =
					roleTok === 'system' || roleTok === 'user' || roleTok === 'assistant'
						? (roleTok as AttnSegment['role'])
						: 'other';
				cur = { role, tokens: [] };
				cur.tokens.push({ text: tok, index: i, isMarker: true });
				cur.tokens.push({ text: roleTok, index: i + 1, isMarker: true });
				i += 2;
				if (i < list.length && isNL(list[i])) {
					cur.tokens.push({ text: list[i], index: i, isMarker: true });
					i++;
				}
			} else if (tok === '<|im_end|>') {
				if (cur) {
					cur.tokens.push({ text: tok, index: i, isMarker: true });
					segs.push(cur);
					cur = null;
				}
				i++;
				if (i < list.length && isNL(list[i])) {
					if (segs.length > 0) {
						segs[segs.length - 1].tokens.push({
							text: list[i],
							index: i,
							isMarker: true
						});
					}
					i++;
				}
			} else {
				if (!cur) cur = { role: 'other', tokens: [] };
				cur.tokens.push({ text: tok, index: i, isMarker: isMarker(tok) });
				i++;
			}
		}
		if (cur) {
			cur.isPending = true;
			segs.push(cur);
		}
		return segs;
	}

	// ---- ① 上下文关系 DAG：连线 + 画圈测量 ----
	// SVG 嵌入滚动容器内部（.attn-content），与 token 同步滚动，画圈永不脱离。
	// 路由策略（InfoLens linear-arc + linkSegment 混合）：
	//  - 同行（中心 y 接近）：三次贝塞尔弧线从 token 顶部上方越过（弧高随距离增长、
	//    控制点内收 25%），绕开中间 token，不遮挡文字，多条弧线高低错开。
	//  - 跨行：直线 + 端点剪裁到 token 矩形边界（InfoLens genAttributeDagLinkSegment）。
	// 箭头为逐边手绘 V 形（不透明度与线同值），复刻原版「浅线浅箭头、深线深箭头」。
	let stage: HTMLDivElement;
	let scrollEl: HTMLElement;
	let predictedChipEl: HTMLElement;
	type ArrowPath = { d: string; head: string; opacity: number; width: number };
	type CircleRect = { x: number; y: number; w: number; h: number; opacity: number };
	let arrows: ArrowPath[] = [];
	let circles: CircleRect[] = [];

	function centerOf(el: HTMLElement | null, stageRect: DOMRect) {
		if (!el || !el.isConnected) return null;
		const r = el.getBoundingClientRect();
		return {
			x: r.left - stageRect.left + r.width / 2,
			y: r.top - stageRect.top + r.height / 2,
			w: r.width,
			h: r.height
		};
	}

	// InfoLens linkSegmentThroughNodeRects：直线端点剪裁到 token 矩形边界 + outsideInset。
	function distCenterToRectEdgeAlongRay(hw: number, hh: number, ux: number, uy: number): number {
		const ax = Math.abs(ux);
		const ay = Math.abs(uy);
		let t = Infinity;
		if (ax > 1e-12) t = Math.min(t, hw / ax);
		if (ay > 1e-12) t = Math.min(t, hh / ay);
		return Number.isFinite(t) ? t : 0;
	}
	function linkSegment(
		src: { x: number; y: number; w: number; h: number },
		tgt: { x: number; y: number; w: number; h: number },
		inset: number
	): { x1: number; y1: number; x2: number; y2: number } | null {
		const dx = tgt.x - src.x;
		const dy = tgt.y - src.y;
		const L = Math.hypot(dx, dy);
		if (L < 1e-9) return null;
		const ux = dx / L;
		const uy = dy / L;
		const tA = distCenterToRectEdgeAlongRay(src.w / 2, src.h / 2, ux, uy);
		const tB = distCenterToRectEdgeAlongRay(tgt.w / 2, tgt.h / 2, ux, uy);
		const eps = 1e-6;
		let g = inset;
		if (tA + tB + 2 * g >= L - eps) g = 0;
		if (tA + tB + 2 * g >= L - eps) return null;
		return {
			x1: src.x + (tA + g) * ux,
			y1: src.y + (tA + g) * uy,
			x2: tgt.x - (tB + g) * ux,
			y2: tgt.y - (tB + g) * uy
		};
	}

	// 手绘 V 形箭头：终点 (ex,ey)，切向单位向量 (ux,uy)，两翼后掠 ±26°。
	function arrowHead(ex: number, ey: number, ux: number, uy: number, len = 5): string {
		const a = Math.atan2(uy, ux);
		const wing = 0.45; // ≈26°
		const p1x = ex - len * Math.cos(a - wing);
		const p1y = ey - len * Math.sin(a - wing);
		const p2x = ex - len * Math.cos(a + wing);
		const p2y = ey - len * Math.sin(a + wing);
		return `M ${p1x.toFixed(1)} ${p1y.toFixed(1)} L ${ex.toFixed(1)} ${ey.toFixed(1)} L ${p2x.toFixed(1)} ${p2y.toFixed(1)}`;
	}

	const ARC_MAX_HEIGHT = 26; // 弧顶最大高度（px），受 .attn-content 顶部 padding 约束
	const ARC_MIN_HEIGHT = 9;

	function measureArrows() {
		const newArrows: ArrowPath[] = [];
		const newCircles: CircleRect[] = [];
		if (!stage || !attn) {
			arrows = newArrows;
			circles = newCircles;
			return;
		}
		const stageRect = stage.getBoundingClientRect();
		// 从 DOM 读取 token 元素（data-index 映射），包含预测 chip（data-index=T）
		const tokenElMap = new Map<number, HTMLElement>();
		stage.querySelectorAll<HTMLElement>('.attn-tok[data-index]').forEach((el) => {
			const idx = parseInt(el.dataset.index || '0', 10);
			tokenElMap.set(idx, el);
		});
		// 中心点数组：0..T（T = 预测 chip）
		const displayT = displayTokens.length;
		const centers: ({ x: number; y: number; w: number; h: number } | null)[] = [];
		for (let i = 0; i <= displayT; i++) {
			centers.push(centerOf(tokenElMap.get(i) ?? null, stageRect));
		}

		// 统一处理 edges + chipEdges（chipEdges 的 to = T）。strength 已是最终渲染强度。
		const allEdges: { from: number; to: number; strength: number }[] = [
			...attn.edges.map((e) => ({ from: e.from, to: e.to, strength: e.strength })),
			...attn.chipEdges.map((e) => ({ from: e.from, to: displayT, strength: e.strength }))
		];

		if (allEdges.length === 0) {
			arrows = newArrows;
			circles = newCircles;
			return;
		}

		// 深浅映射（连线要求深浅清晰）：幂曲线 s^1.5 拉开中/强边差距 ——
		// 弱边更浅（保底 0.12）、强边顶满 1.0，重点关联一眼可辨（InfoLens 风格）。
		const edgeOpacity = (strength: number) => {
			const s = Math.min(1, Math.max(0, Number.isFinite(strength) ? strength : 0));
			return 0.12 + 0.88 * Math.pow(s, 1.5);
		};

		// 同行弧线错峰：按边水平跨度排序画弧，跨度大的弧更高，减少视觉重叠。
		const routed: { e: typeof allEdges[0]; src: NonNullable<typeof centers[0]>; tgt: NonNullable<typeof centers[0]>; sameRow: boolean }[] = [];
		for (const e of allEdges) {
			const src = centers[e.from];
			const tgt = centers[e.to];
			if (!src || !tgt) continue;
			routed.push({ e, src, tgt, sameRow: Math.abs(src.y - tgt.y) < 4 });
		}

		for (const r of routed) {
			const { src, tgt, sameRow } = r;
			const opacity = edgeOpacity(r.e.strength);
		// 修复2：线宽整体减细（原 1.1~2.0px → 0.7~1.2px），对齐 InfoLens ≈1px 的
		// 细线风格 —— 粗线会在密集 DAG 中相互糊成一团，细线才能看清长程因果链。
		const width = 0.7 + 0.5 * Math.min(1, opacity);
			if (sameRow) {
				// 同行：顶部贝塞尔弧线（弧高随跨度增长，控制点内收 25%）
				const dx = tgt.x - src.x;
				const adx = Math.abs(dx);
				const lift = Math.min(ARC_MAX_HEIGHT, Math.max(ARC_MIN_HEIGHT, adx * 0.22));
				const y0 = Math.min(src.y - src.h / 2, tgt.y - tgt.h / 2) - 2;
				const sx = src.x;
				const tx = tgt.x;
				const cx1 = sx + dx * 0.25;
				const cx2 = tx - dx * 0.25;
				const d =
					`M ${sx.toFixed(1)} ${(y0).toFixed(1)} ` +
					`C ${cx1.toFixed(1)} ${(y0 - lift).toFixed(1)}, ${cx2.toFixed(1)} ${(y0 - lift).toFixed(1)}, ${tx.toFixed(1)} ${(y0).toFixed(1)}`;
				// 箭头方向 = 弧线末端切向（c2 → 终点）
				const tux = tx - cx2;
				const tuy = y0 - (y0 - lift);
				const tl = Math.hypot(tux, tuy) || 1;
				newArrows.push({
					d,
					head: arrowHead(tx, y0, tux / tl, tuy / tl),
					opacity,
					width
				});
			} else {
				// 跨行：直线 + 矩形边界剪裁
				const seg = linkSegment(src, tgt, 3);
				if (!seg) continue;
				const ux = seg.x2 - seg.x1;
				const uy = seg.y2 - seg.y1;
				const ul = Math.hypot(ux, uy) || 1;
				newArrows.push({
					d: `M ${seg.x1.toFixed(1)} ${seg.y1.toFixed(1)} L ${seg.x2.toFixed(1)} ${seg.y2.toFixed(1)}`,
					head: arrowHead(seg.x2, seg.y2, ux / ul, uy / ul),
					opacity,
					width
				});
			}
		}

		// 画圈：仅焦点 token 的直接来源（hop1，非批量）。
		// stroke-opacity = 0.3 + share×0.7（InfoLens DAG_NODE_STROKE_OPACITY_BASE=0.3）。
		// 阈值 0.15：过滤极弱来源（非关键不画圈），保持极简。
		const CIRCLE_THRESHOLD = 0.15;
		for (const [from, norm] of focusSources) {
			if (norm < CIRCLE_THRESHOLD) continue;
			const c = centers[from];
			if (!c) continue;
			const pad = 3;
			newCircles.push({
				x: c.x - c.w / 2 - pad,
				y: c.y - c.h / 2 - pad,
				w: c.w + pad * 2,
				h: c.h + pad * 2,
				opacity: 0.3 + norm * 0.7
			});
		}

		arrows = newArrows;
		circles = newCircles;
	}

	function scheduleMeasure() {
		if (typeof requestAnimationFrame !== 'undefined') {
			requestAnimationFrame(() => requestAnimationFrame(measureArrows));
		} else {
			measureArrows();
		}
	}

	// DOM 渲染 / 焦点 / 数据变化 → 重新测量
	$: if (displayTokens.length || attn || displayFocus || predictedTok) {
		scheduleMeasure();
	}

	function setFocus(pos: number) {
		userFocus = userFocus === pos ? null : pos;
	}

	function onScroll() {
		// SVG 嵌入滚动容器内部，连线/画圈随 token 同步滚动，无需重测。
		// 但滚动时 token 可视性变化可能影响布局（罕见），延迟重测兜底。
		scheduleMeasure();
	}

	// 焦点 token 文本（用于 tooltip / 状态提示）
	$: focusTokenText = (() => {
		if (displayFocus < 0 || displayFocus >= displayTokens.length) {
			return displayFocus === displayTokens.length && predictedTok ? predictedTok : '';
		}
		return displayTokens[displayFocus] || '';
	})();

	function tokenTooltip(i: number): string {
		const intensity = informativeIntensity(i);
		const parts: string[] = [];
		// 有真实 surprisal 时直接展示 bits（-log₂p(token|前文)，便于核查算法正确性）；
		// 无（面板关闭或 all_logits 不可用）回退到注意力引用度百分比。
		const s = effectiveSurprisal?.[i];
		if (typeof s === 'number' && s > 0) {
			parts.push(`文本自身信息：${s.toFixed(1)} bits（-log₂p）`);
		} else {
			parts.push(`文本自身信息：${(intensity * 100).toFixed(0)}%`);
		}
		if (isGeneratedToken(i)) parts.push('生成词元');
		if (isFocusToken(i)) parts.push('★ 当前焦点');
		if (isSourceToken(i)) {
			const norm = sourceNorm(i);
			parts.push(`归因贡献：${(norm * 100).toFixed(0)}%`);
		}
		parts.push('点击查看此词元的上下文归因');
		return parts.join(' · ');
	}
</script>

<svelte:window on:resize={scheduleMeasure} />

<div class="attn-panel" class:embedded data-mode={mode}>
	{#if !attn}
		<!-- Req 4：对话模式未点「生成」前面板完全空白（不要任何默认内容）；
		     续写模式保留提示（推理自动运行，提示有帮助）。 -->
		{#if mode === 'chat'}
			<div class="attn-empty blank" aria-hidden="true"></div>
		{:else}
			<div class="attn-empty">
				点击「生成」运行推理后，面板将展示<span class="hl-red">文本自身信息</span>与<span class="hl-line">上下文关系</span>。
			</div>
		{/if}
	{:else}
		<div class="attn-stage">
			<!-- 滚动容器：SVG + token 内容均在内部，同步滚动 -->
			<div class="attn-scroll" bind:this={scrollEl} on:scroll={onScroll}>
				<div class="attn-content" bind:this={stage}>
				<svg class="attn-svg" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
					<!-- 画圈（底层）：仅焦点 token 的直接来源 -->
					{#each circles as c}
						<rect
							x={c.x}
							y={c.y}
							width={c.w}
							height={c.h}
							rx="4"
							ry="4"
							fill="none"
							stroke="#6366f1"
							stroke-width="1.2"
							stroke-opacity={c.opacity}
						/>
					{/each}
					{#each arrows as p}
						<!-- 逐边手绘 V 形箭头：不用 SVG marker —— marker 内容不继承引用路径的
						     stroke-opacity，且 Chrome/Edge 不支持 context-stroke（会回退成黑色），
						     造成「浅色连线 + 黑色箭头」。head 与线同色/同透明度/同线宽，完美一致。 -->
						<path
							d={p.d}
							stroke="#333"
							stroke-width={p.width}
							stroke-opacity={p.opacity}
							fill="none"
							stroke-linecap="round"
						/>
						<path
							d={p.head}
							stroke="#333"
							stroke-width={p.width}
							stroke-opacity={p.opacity}
							fill="none"
							stroke-linecap="round"
							stroke-linejoin="round"
						/>
					{/each}
				</svg>

					{#if mode === 'chat'}
						<div class="attn-segments">
							{#each segments as seg, si (si)}
								<div class="attn-msg {seg.role}" class:pending={seg.isPending}>
									<span class="attn-role">{seg.role}</span>
									<div class="attn-msg-tokens">
										{#each seg.tokens as t}
											{#if !t.isMarker}
												{@const gen = isGeneratedToken(t.index)}
												{@const focus = isFocusToken(t.index)}
												{@const src = isSourceToken(t.index)}
												<span
													class="attn-tok"
													class:generated={gen}
													class:focus={focus}
													class:source={src}
													style={tokenBgStyle(t.index)}
													data-index={t.index}
													role="button"
													tabindex="0"
													title={tokenTooltip(t.index)}
													on:click={() => setFocus(t.index)}
													on:keydown={(e) => {
														if (e.key === 'Enter' || e.key === ' ') {
															e.preventDefault();
															setFocus(t.index);
														}
													}}
												>{t.text}</span>
											{/if}
										{/each}
									</div>
								</div>
							{/each}
							<!-- 预测 chip：并列展示（不强调），可点击聚焦 -->
							{#if predictedTok}
								<div class="attn-msg assistant pending">
									<span class="attn-role">next</span>
									<div class="attn-msg-tokens">
										<span
											class="attn-tok chip"
											class:focus={displayFocus === displayTokens.length}
											data-index={displayTokens.length}
											role="button"
											tabindex="0"
											title={`预测下一个词元：${predictedTok}（点击查看其上下文归因）`}
											bind:this={predictedChipEl}
											on:click={() => setFocus(displayTokens.length)}
											on:keydown={(e) => {
												if (e.key === 'Enter' || e.key === ' ') {
													e.preventDefault();
													setFocus(displayTokens.length);
												}
											}}
										>{predictedTok}</span>
									</div>
								</div>
							{/if}
						</div>
					{:else}
						<div class="attn-tokens">
							{#each displayTokens as tok, i (i)}
								{@const gen = isGeneratedToken(i)}
								{@const focus = isFocusToken(i)}
								{@const src = isSourceToken(i)}
								<span
									class="attn-tok"
									class:generated={gen}
									class:focus={focus}
									class:source={src}
									style={tokenBgStyle(i)}
									data-index={i}
									role="button"
									tabindex="0"
									title={tokenTooltip(i)}
									on:click={() => setFocus(i)}
									on:keydown={(e) => {
										if (e.key === 'Enter' || e.key === ' ') {
											e.preventDefault();
											setFocus(i);
										}
									}}
								>{tok}</span>
							{/each}
							<!-- 预测 chip：并列在 token 流末尾（不强调），可点击聚焦 -->
							{#if predictedTok}
								<span
									class="attn-tok chip"
									class:focus={displayFocus === displayTokens.length}
									data-index={displayTokens.length}
									role="button"
									tabindex="0"
									title={`预测下一个词元：${predictedTok}（点击查看其上下文归因）`}
									bind:this={predictedChipEl}
									on:click={() => setFocus(displayTokens.length)}
									on:keydown={(e) => {
										if (e.key === 'Enter' || e.key === ' ') {
											e.preventDefault();
											setFocus(displayTokens.length);
										}
									}}
								>{predictedTok}</span>
							{:else}
								<span
									class="attn-tok chip empty"
									data-index={displayTokens.length}
									bind:this={predictedChipEl}
								>▍</span>
							{/if}
						</div>
					{/if}
				</div>
			</div>

			<!-- 极简图例：仅两项，悬停说明 -->
			<div class="attn-legend">
				<span
					class="lg-item"
					title="文本自身信息（surprisal）：红色越深 = 该词元信息量越大（越不可预测）。基于 -log₂ p(token|前文) 计算。"
				>
					<i class="lg-dot lg-red"></i>文本自身信息
				</span>
				<span
					class="lg-item"
					title="上下文关系（Context-attribution DAG）：灰色连线 = 前文词元对焦点词元的信息贡献。点击任意词元查看其归因链。线越深 = 贡献越强。"
				>
					<i class="lg-line lg-gray"></i>上下文关系
				</span>
				{#if focusTokenText}
					<span class="lg-focus">焦点：{focusTokenText}</span>
				{/if}
			</div>
		</div>
	{/if}
</div>

<style lang="scss">
	.attn-panel {
		background: #fffafa;
		border: 1px solid #fecaca;
		border-radius: 0.55rem;
		padding: 0.55rem 0.7rem 0.5rem;
		&.embedded {
			background: transparent;
			border: none;
			border-radius: 0;
			padding: 0.35rem 0.2rem 0.3rem;
		}
	}
	.attn-empty {
		font-size: 0.78rem;
		color: #94a3b8;
		line-height: 1.5;
		text-align: center;
		padding: 0.5rem 0.3rem;
		/* Req 4：对话模式未生成前的完全空白态（无任何默认内容） */
		&.blank {
			padding: 0;
			min-height: 0;
			font-size: 0;
		}
		.hl-red {
			color: #ef4444;
		}
		.hl-line {
			color: #475569;
		}
	}
	.attn-stage {
		position: relative;
	}
	.attn-scroll {
		position: relative;
		// 可滚动，SVG + token 均在内部同步滚动（画圈永不脱离 token）
		max-height: 16rem;
		overflow-y: auto;
		scrollbar-width: thin;
		scrollbar-color: #fecaca transparent;
		&::-webkit-scrollbar {
			width: 5px;
		}
		&::-webkit-scrollbar-thumb {
			background: #fecaca;
			border-radius: 3px;
		}
	}
	// 嵌入模式：由外层 .attn-body / .demo-body 提供滚动，避免双重滚动条
	.attn-panel.embedded .attn-scroll {
		max-height: none;
		overflow-y: visible;
	}
	.attn-content {
		position: relative;
		// SVG 覆盖全部内容高度，随滚动同步移动
		min-height: 100%;
	}
	.attn-svg {
		position: absolute;
		top: 0;
		left: 0;
		width: 100%;
		height: 100%;
		pointer-events: none;
		overflow: visible;
		z-index: 1;
	}
	.attn-tokens {
		position: relative;
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		// 增大间距：让连线箭头分开重叠较少（对齐 InfoLens token 分隔距离充分）
		gap: 0.32rem;
		padding: 0.3rem 0.15rem;
	}

	/* 对话模式 ChatML 角色分段 */
	.attn-segments {
		position: relative;
		display: flex;
		flex-direction: column;
		gap: 0.4rem;
		padding: 0.2rem 0.1rem;
	}
	.attn-msg {
		display: flex;
		align-items: flex-start;
		gap: 0.4rem;
		.attn-role {
			flex-shrink: 0;
			font-size: 0.64rem;
			font-weight: 700;
			text-transform: uppercase;
			letter-spacing: 0.4px;
			padding: 0.16rem 0.32rem;
			border-radius: 0.25rem;
			margin-top: 0.1rem;
			min-width: 3rem;
			text-align: center;
			font-family: 'JetBrains Mono', Consolas, monospace;
		}
		.attn-msg-tokens {
			display: flex;
			flex-wrap: wrap;
			align-items: center;
			gap: 0.24rem;
			flex: 1 1 auto;
		}
		&.system .attn-role {
			color: #64748b;
			background: #f1f5f9;
		}
		&.user .attn-role {
			color: #fff;
			background: linear-gradient(135deg, #3b82f6, #6366f1);
		}
		&.assistant .attn-role {
			color: #fff;
			background: linear-gradient(135deg, #f97316, #ea580c);
		}
		&.other .attn-role {
			color: #94a3b8;
			background: #f8fafc;
		}
		&.pending .attn-role {
			animation: attn-blink 1.2s ease-in-out infinite;
		}
	}
	@keyframes attn-blink {
		50% {
			opacity: 0.55;
		}
	}

	.attn-tok {
		display: inline-block;
		padding: 0.18rem 0.4rem;
		border-radius: 0.28rem;
		font-size: 0.82rem;
		font-weight: 500;
		line-height: 1.2;
		border: none;
		background: transparent;
		color: #334155;
		white-space: nowrap;
		position: relative;
		z-index: 2;
		cursor: pointer;
		transition: box-shadow 0.15s ease, color 0.15s ease;
		user-select: none;
		// 生成 token：极细琥珀色下划线（非框），不遮挡 informative 底色
		&.generated {
			box-shadow: inset 0 -1.5px 0 rgba(249, 115, 22, 0.5);
		}
		// 焦点 token：靛蓝下划线指示（非框，极简）
		&.focus {
			box-shadow: inset 0 -2px 0 #4f46e5;
			color: #4f46e5;
			font-weight: 600;
		}
		// 来源 token：靛蓝极细左标（圈划由 SVG 绘制，CSS 不重复画框）
		&.source {
			color: #4338ca;
		}
		// 预测 chip：并列展示（不强调），仅微弱底色区分
		&.chip {
			background: rgba(255, 165, 0, 0.18);
			border: 1px dashed #fdba74;
			color: #9a3412;
			&.empty {
				background: #fff7ed;
				color: #fdba74;
				border-color: #fed7aa;
				animation: attn-cursor 1s step-end infinite;
				cursor: default;
			}
			&.focus {
				background: rgba(79, 70, 229, 0.12);
				border-color: #6366f1;
				border-style: solid;
				color: #4f46e5;
			}
		}
		&:hover {
			box-shadow: inset 0 0 0 1px rgba(79, 70, 229, 0.3);
		}
	}
	@keyframes attn-cursor {
		50% {
			opacity: 0.4;
		}
	}

	/* 极简图例 */
	.attn-legend {
		display: flex;
		align-items: center;
		flex-wrap: wrap;
		gap: 0.6rem;
		margin-top: 0.35rem;
		padding-top: 0.3rem;
		border-top: 1px dashed #fecaca;
		font-size: 0.62rem;
		color: #94a3b8;
		.lg-item {
			display: inline-flex;
			align-items: center;
			gap: 0.2rem;
			white-space: nowrap;
			cursor: help;
		}
		.lg-dot {
			display: inline-block;
			width: 0.55rem;
			height: 0.55rem;
			border-radius: 0.15rem;
			&.lg-red {
				background: rgba(255, 71, 64, 0.6);
			}
		}
		.lg-line {
			display: inline-block;
			width: 0.8rem;
			height: 0;
			border-top: 2px solid #333;
		}
		.lg-focus {
			margin-left: auto;
			color: #4f46e5;
			font-weight: 600;
			font-size: 0.6rem;
		}
	}
</style>
