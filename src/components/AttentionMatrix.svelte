<script lang="ts">
	import {
		expandedBlock,
		tokens,
		modelData,
		modelMeta,
		rootRem,
		attentionHeadIdx,
		hoveredMatrixCell,
		blockIdx,
		isExpandOrCollapseRunning,
		userId
	} from '~/store';
	import classNames from 'classnames';
	import Matrix from '~/components/common/Matrix.svelte';
	import { gsap } from '~/utils/gsap';
	import { maskArray } from '~/utils/array';
	import { getContext, onMount, afterUpdate } from 'svelte';
	import resolveConfig from 'tailwindcss/resolveConfig';
	import tailwindConfig from '../../tailwind.config';
	import * as d3 from 'd3';
	import Katex from '~/utils/Katex.svelte';
	import { ATTENTION_OUT } from '~/constants/opacity';
	import { ga } from '~/utils/event';
	import { ZoomInOutline } from 'flowbite-svelte-icons';
	import TextbookTooltip from '~/components/common/TextbookTooltip.svelte';
	import { textPages } from '~/utils/textbookPages';
	import { highlightAttentionPath, removeAttentionPathHighlight } from '~/utils/textbook';

	const { theme } = resolveConfig(tailwindConfig);

	// 缩放因子 √d_k 的来源与当前模型数值：d_k（头维度）= 隐藏维度 d_model ÷ 注意力头数 h。
	// Qwen3-0.6B: 1024/16=64，√64=8；Qwen3-4B: 2560/32=80，√80≈8.9；GPT-2 系: 均为 64。
	$: dkMath = `d_k=\\frac{d_{\\text{model}}}{h}=\\frac{${$modelMeta.dimension}}{${$modelMeta.attention_head_num}}=${$modelMeta.head_dim}`;
	// 完全平方时显示精确值（如 √64=8），否则显示近似值（如 √80≈8.9）
	$: dkSqrt = Math.sqrt($modelMeta.head_dim);
	$: sqrtDkMath = Number.isInteger(dkSqrt)
		? `\\sqrt{d_k}=\\sqrt{${$modelMeta.head_dim}}=${dkSqrt}`
		: `\\sqrt{d_k}=\\sqrt{${$modelMeta.head_dim}}\\approx${dkSqrt.toFixed(1)}`;

	$: placeHolderData = Array($tokens.length)
		.fill(0)
		.map((col) => Array($tokens.length).fill(-Infinity));
	$: queryKey =
		$modelData?.outputs?.[`block_${$blockIdx}_attn_head_${$attentionHeadIdx}_attn`]?.data ||
		placeHolderData;
	$: masked =
		$modelData?.outputs?.[`block_${$blockIdx}_attn_head_${$attentionHeadIdx}_attn_masked`]?.data ||
		placeHolderData;
	$: softmaxed =
		$modelData?.outputs?.[`block_${$blockIdx}_attn_head_${$attentionHeadIdx}_attn_dropout`]?.data ||
		placeHolderData;

	let factor = 1; //todo
	let maxCellSize = 20 * factor;
	let minCellSize = 5 * factor; // Req 1：从 10 降到 5，长上下文时矩阵更紧凑
	// Req 1：限制矩阵最大宽度，防止长上下文 N×N 矩阵过宽挤占其他组件。
	// 根据可用空间和 token 数动态计算 cellSize，使矩阵宽度不超过 maxMatrixWidth。
	let maxMatrixWidth = 400; // 单个矩阵最大宽度（px）
	$: cellSize = (() => {
		const n = $tokens.length;
		if (n <= 0) return maxCellSize;
		// 矩阵宽度 ≈ n * cellSize + (n-1) * colGap + 2 * padding
		// 反解 cellSize = (maxWidth - (n-1)*colGap - 2*padding) / n
		const colGap = 3;
		const padding = 8; // Matrix 组件的 padding: 0.5rem
		const fitCellSize = (maxMatrixWidth - (n - 1) * colGap - 2 * padding) / n;
		// 原始缩放公式（随 N 增大自动缩小）
		const scaledCellSize = (1 / n) * rootRem * 6 * factor;
		// 取 fitCellSize 和 scaledCellSize 中较小的（更紧凑），但不低于 minCellSize
		return Math.min(maxCellSize, Math.max(Math.min(fitCellSize, scaledCellSize), minCellSize));
	})();

	let attentionQK: HTMLDivElement;
	let attentionMask: HTMLDivElement;
	let attentionSoftmax: HTMLDivElement;
	let attentionResult: HTMLDivElement;

	let attentionMatrixWidth = 0;

	let isAttentionExpanded = false;

	const blockId = getContext<string>('block-id');

	// event handling

	$: if ($expandedBlock.id !== blockId && isAttentionExpanded) {
		isAttentionExpanded = false;
		collapseAttention();
	}
	$: if ($expandedBlock.id === blockId && !isAttentionExpanded) {
		isAttentionExpanded = true;
		expandAttention();
	}

	const onClickAttention = (e: any) => {
		e.stopPropagation();
		e.preventDefault();
		textPages.find((page) => page.id === 'masked-self-attention')?.complete?.();

		if (!isAttentionExpanded) {
			expandedBlock.set({ id: blockId });
		}
	};

	let expandableEl: HTMLDivElement;

	function handleOutsideClick(e: any) {
		if (isAttentionExpanded && !expandableEl.contains(e.target)) {
			expandedBlock.set({ id: null });
		}
	}
	onMount(() => {
		document.querySelector('.main-section')?.addEventListener('click', handleOutsideClick);
		return () => {
			document.querySelector('.main-section')?.removeEventListener('click', handleOutsideClick);
		};
	});

	// animation
	let expandTl = gsap.timeline();
	let collapseTl = gsap.timeline();

	// google analytics
	let startTime: number | undefined = undefined;

	const expandAttention = () => {
		highlightAttentionPath();

		isAttentionExpanded = true;
		isExpandOrCollapseRunning.set(true);
		collapseTl.progress(1);

		const keyPaths = document.querySelectorAll('div.sankey g.attention path.key-to-attention');
		const queryPaths = document.querySelectorAll('div.sankey g.attention path.query-to-attention');
		const outPaths = document.querySelectorAll('div.sankey g.attention path.to-attention-out');

		[...keyPaths, ...queryPaths].forEach((pathEl) => {
			const path = pathEl as SVGPathElement;
			const length = path.getTotalLength();
			path.style.strokeDasharray = String(length);
			path.style.strokeDashoffset = String(length);
		});

		const QKDuration = 1.2;
		const stagger = Number((QKDuration / $tokens.length).toFixed(2));

		expandTl
			.set([attentionMask.querySelector('.prev'), attentionSoftmax.querySelector('.prev')], {
				opacity: 1
			})
			.set([attentionMask.querySelector('.main'), attentionSoftmax.querySelector('.main')], {
				opacity: 0
			});
		expandTl.set(outPaths, { opacity: 0 });

		expandTl.to(attentionResult, {
			opacity: 0,
			display: 'none',
			duration: 0.2
		});

		// show QK
		expandTl
			.set(attentionQK, {
				width: 'auto',
				display: 'flex',
				opacity: 0
			})
			.to(attentionQK, {
				opacity: 1,
				duration: 0.5
			})
			.to(keyPaths, {
				strokeDashoffset: 0,
				stagger,
				duration: QKDuration,
				ease: 'power2.out'
				// ease: 'back.out(1.7)'
			})
			.to(
				queryPaths,
				{
					strokeDashoffset: 0,
					stagger,
					duration: QKDuration,
					// ease: 'back.out(1.7)'
					ease: 'power2.out'
				},
				'<'
			)
			.from(
				attentionQK.querySelectorAll('svg circle'),
				{
					scale: 0,
					transformOrigin: '50% 50%',
					opacity: 0,
					delay: QKDuration / $tokens.length,
					stagger: Number((QKDuration / Math.pow($tokens.length, 2)).toFixed(2)),
					ease: 'power2.out',
					// ease: 'back.out(1.7)',
					duration: QKDuration
				},
				'<'
			);

		// show Masked
		expandTl
			.set(attentionMask, { width: 0, x: attentionMatrixWidth * -1, opacity: 0 })
			.to(attentionMask, {
				opacity: 1,
				display: 'flex',
				width: attentionMatrixWidth,
				x: 0,
				duration: 0.5
			})
			.to(attentionMask.querySelector('.prev'), {
				opacity: 0,
				duration: 1
			})
			.to(
				attentionMask.querySelector('.main'),
				{
					opacity: 1,
					duration: 1
				},
				'<'
			);

		// show Softmaxed
		expandTl
			.set(attentionSoftmax, { width: 0, x: attentionMatrixWidth * -1, opacity: 0 })
			.to(attentionSoftmax, {
				opacity: 1,
				display: 'flex',
				width: attentionMatrixWidth,
				x: 0,
				duration: 0.4
			})
			.to(attentionSoftmax.querySelector('.prev'), {
				opacity: 0,
				duration: 1
			})
			.to(
				attentionSoftmax.querySelector('.main'),
				{
					opacity: 1,
					duration: 1
				},
				'<'
			);

		expandTl.to(outPaths, {
			opacity: ATTENTION_OUT,
			onComplete: () => {
				isExpandOrCollapseRunning.set(false);
			}
		});

		startTime = performance.now();
		window.dataLayer?.push({
			event: 'visibility-show',
			visible_name: 'attention-expansion',
			start_time: startTime,
			user_id: $userId
		});
	};

	const collapseAttention = () => {
		removeAttentionPathHighlight();
		let endTime = performance.now();
		let visibleDuration = endTime - (startTime ?? 0);

		window.dataLayer?.push({
			event: 'visibility-hide',
			visible_name: 'attention-expansion',
			end_time: endTime,
			visible_duration: visibleDuration,
			user_id: $userId
		});

		isAttentionExpanded = false;
		isExpandOrCollapseRunning.set(true);
		expandTl.progress(1);
		collapseTl.to([attentionQK, attentionMask, attentionSoftmax], {
			opacity: 0,
			display: 'none',
			width: 0,
			duration: 0.5
		});

		collapseTl.to(
			attentionResult,
			{
				opacity: 1,
				display: 'flex',
				duration: 0.5,
				onComplete: () => {
					isExpandOrCollapseRunning.set(false);
				}
			},
			0
		);
	};

	// color scale
	$: qkColorScaleDomain = d3.extent(queryKey.flat() as Iterable<number>);
	$: qkColorScale = (d: number) => {
		return d3
			.scaleLinear<string, string>()
			.domain(qkColorScaleDomain as [number, number])
			.range(['white', theme.colors['purple'][700]])(d);
	};
	const maskedColorScale = (d: number) => {
		return d3.scaleLinear<string, string>().domain([-3, 3]).range(['white', theme.colors['purple'][700]])(d);
	};
	const softmaxColorScale = (d: number) => {
		return d3.interpolate('white', theme.colors['purple'][700])(d);
	};

	const onMouseOverCell = (e: any, d: any, el?: any) => {
		const rowIdx = d.rowIndex;
		const colIdx = d.colIndex;
		hoveredMatrixCell.set({ row: rowIdx, col: colIdx });
		if (Number.isFinite(d.cell)) {
			d3.select(el).attr('stroke', theme.colors.gray[400]);
		}
	};
	const onMouseOutCell = (e: any, d: any, el?: any) => {
		hoveredMatrixCell.set({ row: null, col: null });
		if (Number.isFinite(d.cell)) {
			d3.select(el).attr('stroke', !Number.isFinite(d.cell) ? 'none' : theme.colors.gray[200]);
		}
	};

	const showTooltip = (e: any, d: any, el?: any) => {
		if (!Number.isFinite(d)) return;
		return d.toFixed(2);
	};

	// 悬浮公式讲解框：挂到 <body> 顶层 + fixed 定位。
	// 根因修复：原 Tooltip 就地渲染在 GSAP transform 容器内，绝对定位被困在
	// 变换层叠上下文中，会被后续矩阵遮挡；portal 到 body 后层级天然置顶。
	type FormulaTipKind = 'qk' | 'mask' | 'softmax';
	let activeTip: FormulaTipKind | null = null;
	let tipTriggerEl: HTMLElement | null = null;
	let tipEl: HTMLDivElement | null = null;
	let tipX = 0;
	let tipYCss = '';

	const portalTipToBody = (node: HTMLElement) => {
		document.body.appendChild(node);
		const reposition = () => positionTip();
		window.addEventListener('scroll', reposition, true);
		window.addEventListener('resize', reposition);
		return {
			destroy() {
				window.removeEventListener('scroll', reposition, true);
				window.removeEventListener('resize', reposition);
				node.remove();
			}
		};
	};

	const showFormulaTip = (kind: FormulaTipKind, e: Event) => {
		tipTriggerEl = e.currentTarget as HTMLElement;
		activeTip = kind;
		positionTip();
	};

	const hideFormulaTip = () => {
		activeTip = null;
		tipTriggerEl = null;
	};

	// 收起注意力展开区时同步隐藏（标签 display:none 不会触发 mouseleave）
	$: if (!isAttentionExpanded && activeTip) {
		hideFormulaTip();
	}

	function positionTip() {
		if (!activeTip || !tipTriggerEl || !tipEl) return;
		const r = tipTriggerEl.getBoundingClientRect();
		const vw = window.innerWidth;
		const vh = window.innerHeight;
		const w = tipEl.offsetWidth || 280;
		// 水平：对齐标签中心，并夹在视口内
		tipX = Math.max(8, Math.min(r.left + r.width / 2 - w / 2, vw - w - 8));
		// 垂直：优先显示在标签上方，空间不足则改为下方
		tipYCss = r.top >= 250 ? `bottom:${vh - r.top + 10}px` : `top:${r.bottom + 10}px`;
	}

	// 内容渲染后按实际宽度修正位置（在绘制前执行，无闪烁）
	afterUpdate(() => {
		if (activeTip) positionTip();
	});
</script>

<div
	class="flex items-center gap-8 px-5"
	style={`--attention-matrix-width: ${attentionMatrixWidth}px;`}
	data-click="attention-matrix"
>
	<!-- QK -->
	<div
		role="none"
		class={classNames('attention-matrix-container relative flex', {
			active: isAttentionExpanded
		})}
		bind:this={expandableEl}
		on:click={onClickAttention}
		on:keydown={onClickAttention}
	>
		<div
			class={classNames('attention-matrix attention-qk flex flex-col items-center', {
				'attention-initial': isAttentionExpanded
			})}
			bind:this={attentionQK}
		>
			<Matrix
				className="main"
				data={queryKey}
				showSize={false}
				cellHeight={cellSize}
				cellWidth={cellSize}
				rowGap={3}
				colGap={3}
				shape={'circle'}
				colorScale={qkColorScale}
				{onMouseOverCell}
				{onMouseOutCell}
				{showTooltip}
			/>
			<TextbookTooltip id="masked-self-attention">
			<div
				class="matrix-label"
				on:mouseenter={(e) => showFormulaTip('qk', e)}
				on:mouseleave={hideFormulaTip}
			>
				点积
			</div>
		</TextbookTooltip>

			<div class="color-scale">
				<span class="val">{qkColorScaleDomain[0]?.toFixed(1)}</span>
				<div class="bar"></div>
				<span class="val">{qkColorScaleDomain[1]?.toFixed(1)}</span>
			</div>
		</div>
		<!-- Scaling · Mask -->
		<div
			class="attention-matrix attention-mask flex flex-col items-center"
			bind:this={attentionMask}
		>
			<svg
				class="arrow"
				aria-hidden="true"
				xmlns="http://www.w3.org/2000/svg"
				width="24"
				height="24"
				fill="none"
				viewBox="0 0 24 24"
			>
				<path
					stroke="currentColor"
					stroke-linecap="round"
					stroke-linejoin="round"
					stroke-width="2"
					d="M19 12H5m14 0-4 4m4-4-4-4"
				/>
			</svg>

			<div>
				<Matrix
					className="prev absolute top-0 left-0 pointer-events-none"
					data={queryKey}
					showSize={false}
					cellHeight={cellSize}
					cellWidth={cellSize}
					rowGap={3}
					colGap={3}
					shape={'circle'}
					colorScale={qkColorScale}
					{onMouseOverCell}
					{onMouseOutCell}
					{showTooltip}
				/>
				<Matrix
					className="main opacity-0"
					data={maskArray(masked)}
					showSize={false}
					cellHeight={cellSize}
					cellWidth={cellSize}
					rowGap={3}
					colGap={3}
					shape={'circle'}
					colorScale={maskedColorScale}
					{onMouseOverCell}
					{onMouseOutCell}
					{showTooltip}
				/>
			</div>
			<TextbookTooltip id="masked-self-attention">
			<div
				class="matrix-label"
				on:mouseenter={(e) => showFormulaTip('mask', e)}
				on:mouseleave={hideFormulaTip}
			>
				缩放 · 掩码
			</div>
		</TextbookTooltip>

			<div class="color-scale">
				<span class="val">-3.0</span>
				<div class="bar"></div>
				<span class="val">3.0</span>
			</div>
		</div>

		<!-- Softmax -->
		<div
			class={classNames('attention-matrix attention-softmax flex flex-col items-center', {
				'attention-out': isAttentionExpanded
			})}
			bind:this={attentionSoftmax}
		>
			<svg
				class="arrow"
				aria-hidden="true"
				xmlns="http://www.w3.org/2000/svg"
				width="24"
				height="24"
				fill="none"
				viewBox="0 0 24 24"
			>
				<path
					stroke="currentColor"
					stroke-linecap="round"
					stroke-linejoin="round"
					stroke-width="2"
					d="M19 12H5m14 0-4 4m4-4-4-4"
				/>
			</svg>
			<div>
				<Matrix
					className="prev absolute top-0 left-0  pointer-events-none"
					data={maskArray(masked)}
					showSize={false}
					cellHeight={cellSize}
					cellWidth={cellSize}
					rowGap={3}
					colGap={3}
					shape={'circle'}
					colorScale={maskedColorScale}
					{onMouseOverCell}
					{onMouseOutCell}
					{showTooltip}
				/>
				<Matrix
					className="main opacity-0"
					data={maskArray(softmaxed)}
					showSize={false}
					cellHeight={cellSize}
					cellWidth={cellSize}
					rowGap={3}
					colGap={3}
					shape={'circle'}
					colorScale={softmaxColorScale}
					{onMouseOverCell}
					{onMouseOutCell}
					{showTooltip}
				/>
			</div>

			<TextbookTooltip id="masked-self-attention">
			<div
				class="matrix-label"
				on:mouseenter={(e) => showFormulaTip('softmax', e)}
				on:mouseleave={hideFormulaTip}
			>
				Softmax 归一化
			</div>
		</TextbookTooltip>
			<div class="color-scale">
				<span class="val">0.0</span>
				<div class="bar"></div>
				<span class="val">1.0</span>
			</div>
		</div>
		<div
			class={classNames('attention-matrix attention-result flex flex-col items-center', {
				'attention-initial': !isAttentionExpanded,
				'attention-out': !isAttentionExpanded
			})}
			bind:this={attentionResult}
			bind:offsetWidth={attentionMatrixWidth}
		>
			<Matrix
				className="main"
				data={maskArray(softmaxed)}
				showSize={false}
				cellHeight={cellSize}
				cellWidth={cellSize}
				rowGap={3}
				colGap={3}
				shape={'circle'}
				colorScale={softmaxColorScale}
				{onMouseOverCell}
				{onMouseOutCell}
				{showTooltip}
			/>

			<div class="matrix-label flex items-center gap-1">
			注意力 <ZoomInOutline></ZoomInOutline>
		</div>
		</div>

	<!-- 悬浮公式讲解框（点积 / 缩放·掩码 / Softmax）：portal 到 body 顶层，fixed 定位不被遮挡 -->
	{#if activeTip}
		<div
			class="formula-tip"
			bind:this={tipEl}
			use:portalTipToBody
			role="tooltip"
			style={`left:${tipX}px;${tipYCss}`}
		>
			{#if activeTip === 'qk'}
				<div class="tip-main"><Katex math={'Q \\cdot K^{T}'} /></div>
				<div class="tip-note">
					<div class="tip-text">
						<Katex math={'a \\cdot b = \\sum_{i=1}^{n} a_i b_i'} />  逐维相乘再求和
					</div>
					<div class="tip-text">每行 Query 与每列 Key 配对得一个分数，越大越相关</div>
				</div>
			{:else if activeTip === 'mask'}
				<div class="tip-main"><Katex math={'\\frac{Q \\cdot K^{T}}{\\sqrt{d_k}} + M'} /></div>
				<div class="tip-note">
					<div class="tip-title">掩码 · 不许看未来</div>
					<div class="tip-text">
						<Katex math={'M_{ij}=\\begin{cases}0, & j\\le i\\\\ -\\infty, & j>i\\end{cases}'} />
						：词元 <Katex math={'i'} /> 只能看到 <Katex math={'j\\le i'} />
					</div>
					<div class="tip-title">缩放 · 防梯度消失(概率输出分布尖锐)</div>
					<div class="tip-text"><Katex math={dkMath} />（头维度），<Katex math={sqrtDkMath} /></div>
					<div class="tip-text">点积方差 ≈ d<sub>k</sub>，除以缩放因子后标准差拉回≈1，输入数值分布更多在±3以内(3σ三倍标准差内)，避免进入梯度消失区间，训练更稳定</div>
				</div>
			{:else if activeTip === 'softmax'}
				<div class="tip-main">
					<Katex math={'\\text{softmax}\\left(\\frac{Q \\cdot K^{T}}{\\sqrt{d_k}} + M\\right)'} />
				</div>
				<div class="tip-note">
					<div class="tip-text">
						<Katex math={'\\text{softmax}(x_i)=\\frac{e^{x_i}}{\\sum_{j}{e^{x_j}}}'} />
						：每行归一化为概率，各行和为 1
					</div>
					<div class="tip-text">被掩码处 <Katex math={'e^{-\\infty}=0'} /> → 概率为 0</div>
				</div>
			{/if}
		</div>
	{/if}
	</div>
</div>

<style lang="scss">
	.attention-matrix-container {
		cursor: pointer;
		border-radius: 0.5rem;
		transition: 0.2s background-color;
		gap: 1rem;
		padding: 1rem;
	}

	.attention-matrix-container {
		.attention-qk,
		.attention-mask,
		.attention-softmax {
			display: none;
		}

		:global(.matrix) {
			padding: 0.5rem;
		}
		.matrix-label {
			white-space: nowrap;
			color: theme('colors.gray.400');
		}
		.attention-result {
			.matrix-label:hover {
				color: theme('colors.gray.600');
			}
		}
		.arrow {
			position: absolute;
			left: -1rem;
			top: calc(var(--attention-matrix-width) / 2 - 0.5rem);
			width: 1.2rem;
			height: 1.2rem;
			color: theme('colors.gray.300');
		}

		.attention-matrix {
			position: relative;
		}
	}
	.color-scale {
		position: absolute;
		bottom: -1.2rem;
		height: 1rem;
		display: flex;
		justify-content: space-between;
		align-items: center;
		width: 100%;
		padding: 0 1rem;
		gap: 0.2rem;

		.bar {
			height: 0.4rem;
			flex: 1 0 0;
			border: 1px solid theme('colors.gray.200');
			background: linear-gradient(90deg, white 0%, theme('colors.purple.700') 100%);
		}
		.val {
			flex-shrink: 0;
			font-family: monospace;
			font-size: 0.7rem;
			color: theme('colors.gray.600');
		}
	}

	/* 悬浮公式讲解框：portal 到 <body> 顶层 + fixed 定位，
	   ① 层级置顶，显示时不被任何元素遮挡；
	   ② white-space:normal + 限宽，文本在框内正常换行不溢出。 */
	.formula-tip {
		position: fixed;
		z-index: 99999;
		width: max-content;
		max-width: 20.5rem;
		white-space: normal;
		overflow-wrap: anywhere;
		background: white;
		border: 1px solid theme('colors.gray.200');
		border-radius: 0.6rem;
		box-shadow: 0 10px 28px rgba(17, 24, 39, 0.14);
		padding: 0.65rem 0.85rem;
		font-size: 0.72rem;
		text-align: left;
		color: theme('colors.gray.500');
		animation: formula-tip-in 0.15s ease-out;

		/* 主公式：放大居中，与说明用虚线分隔，突出层级 */
		.tip-main {
			display: flex;
			justify-content: center;
			padding-bottom: 0.45rem;
			margin-bottom: 0.45rem;
			border-bottom: 1px dashed theme('colors.gray.200');
			color: theme('colors.gray.900');

			:global(.katex) {
				font-size: 1.05rem;
			}
		}

		/* 次级说明：小字浅色，行内公式与文字自然混排换行 */
		.tip-note {
			display: flex;
			flex-direction: column;
			gap: 0.3rem;
			line-height: 1.7;

			.tip-title {
				font-weight: 600;
				color: theme('colors.gray.600');
				margin-top: 0.1rem;
			}

			.tip-text {
				color: theme('colors.gray.500');

				:global(.katex) {
					font-size: 0.78rem;
				}
			}
		}
	}

	@keyframes formula-tip-in {
		from {
			opacity: 0;
			transform: translateY(3px);
		}
		to {
			opacity: 1;
			transform: none;
		}
	}
</style>
