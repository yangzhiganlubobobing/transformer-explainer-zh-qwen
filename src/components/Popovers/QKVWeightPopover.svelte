<script lang="ts">
	import { modelMeta, tokens, rootRem } from '~/store';
	import * as d3 from 'd3';
	import { gsap } from '~/utils/gsap';
	import Matrix from '~/components/common/Matrix.svelte';
	import { onDestroy, onMount } from 'svelte';
	import resolveConfig from 'tailwindcss/resolveConfig';
	import tailwindConfig from '../../../tailwind.config';
	import HelpPopover from '../common/HelpPopover.svelte';
	import WeightPopoverCard from '../common/WeightPopoverCard.svelte';
	import Katex from '~/utils/Katex.svelte';

	const { theme } = resolveConfig(tailwindConfig);

	const tokenGap = 6;

	// generate data
	const visibleDimension = 18;
	$: tokenLen = $tokens.length;
	$: embeddingData = Array(tokenLen)
		.fill(0)
		.map((col) =>
			Array(visibleDimension)
				.fill(0)
				.map((d) => Math.random())
		);

	const qkvWeightData = Array(visibleDimension * 3)
		.fill(0)
		.map((col) =>
			Array(visibleDimension)
				.fill(0)
				.map((d) => Math.random())
		);
	const qkvBiasData = Array(1)
		.fill(0)
		.map((col) =>
			Array(visibleDimension * 3)
				.fill(0)
				.map((d) => Math.random())
		);

	$: qkvOutData = Array(tokenLen)
		.fill(0)
		.map((col) =>
			Array(visibleDimension * 3)
				.fill(0)
				.map((d) => Math.random())
		);

	// color scale
	const embeddingColorScale = (d: number, i: number) => {
		return d3.interpolate(theme.colors['gray'][100], theme.colors['gray'][400])(d);
	};

	const qkvColorScale = (d: number, i: number) => {
		let color = i < visibleDimension ? 'blue' : i < visibleDimension * 2 ? 'red' : 'green';
		return d3.interpolate((theme.colors as any)[color][100], (theme.colors as any)[color][400])(d);
	};

	// 修复（bias 展示）：Qwen3 等 Pre-LN Transformer 线性层无 bias（见 modelMeta.hasLinearBias）。
	// 无 bias 时隐藏偏置矩阵与「+」算符，公式去掉 +Bias 项；GSAP 动画相应守卫避免空目标告警。
	$: hasLinearBias = $modelMeta.hasLinearBias !== false;

	// animation
	let isAnimationActive = false;
	let progress = 0;
	let timeline = gsap.timeline();

	onMount(() => {
		timeline.eventCallback('onUpdate', () => {
			progress = timeline.progress();
			if (progress === 1) isAnimationActive = false;
		});

		setTimeout(() => {
			isAnimationActive = true;
			draw();
		}, 300);
	});

	onDestroy(() => {
		if (timeline) {
			timeline.kill();
		}
	});

	const draw = () => {
		const embeddingRows = d3.selectAll('.weight-popover-content .token-embedding g.g-row').nodes();
		const weightCols = d3.selectAll('.weight-popover-content .qkv-weights g.g-col').nodes();
		const weightBiasCells = hasLinearBias
			? d3.selectAll('.weight-popover-content .qkv-bias rect').nodes()
			: [];

		const outRows = d3.selectAll('.weight-popover-content .qkv-output g.g-row').nodes();

		const mulSymbol = d3.select('.weight-popover-content .symbol.mul').node();
		const plusSymbol = hasLinearBias
			? d3.select('.weight-popover-content .symbol.plus').node()
			: undefined;
		const equalSymbol = d3.select('.weight-popover-content .symbol.equal').node();

		const highlight = '#94a3b8';

		// first row detail animation
		timeline.set(weightBiasCells, { opacity: 0.1 });
		timeline.set('.formula .first-row', { opacity: 1 });
		timeline.set('.formula .total', { opacity: 0 });

		const firstOutputRowRects = d3.select(outRows[0]).selectAll('rect').nodes();
		const firstEmbeddingRowRects = d3.select(embeddingRows[0]).selectAll('rect').nodes();

		firstOutputRowRects.forEach((outputRect, outCellIdx) => {
			const isFirstOutCell = outCellIdx === 0;
			const firstWeightColRects = d3.select(weightCols[outCellIdx]).selectAll('rect').nodes();
			timeline.set(firstEmbeddingRowRects, { opacity: 0.1 });

			firstEmbeddingRowRects.forEach((embeddingRect, i) => {
				//embedding
				timeline
					.fromTo(
						embeddingRect,
						{ opacity: 0.1, strokeWidth: 0 },
						{
							opacity: 1,
							duration: isFirstOutCell ? 0.1 : 0.002,
							strokeWidth: 10,
							stroke: highlight
						}
					)
					.to(
						embeddingRect,
						{
							strokeWidth: 0,
							duration: isFirstOutCell ? 0.1 : 0.002
						},
						'<50%'
					);

				//weights
				timeline
					.fromTo(
						firstWeightColRects[i],
						{ opacity: 0.1, strokeWidth: 0 },
						{
							opacity: 1,
							duration: isFirstOutCell ? 0.1 : 0.002,
							strokeWidth: 10,
							stroke: highlight
						},
						'<-50%'
					)
					.to(
						firstWeightColRects[i],
						{
							strokeWidth: 0,
							duration: isFirstOutCell ? 0.1 : 0.002
						},
						'<50%'
					);
			});

			//symbol
			if (isFirstOutCell) {
				timeline.from(
					[
						mulSymbol,
						equalSymbol,
						...(hasLinearBias ? [plusSymbol] : []),

						'.formula .first-row .part1',
						'.formula .first-row .part2'
					],
					{
						duration: 0.05,
						opacity: 1
					},
					'<50%'
				);
			}
			//bias
			if (hasLinearBias) {
				timeline
					.fromTo(
						weightBiasCells[outCellIdx],

						{ opacity: 0.1, strokeWidth: 0 },
						{
							opacity: 1,
							duration: isFirstOutCell ? 0.4 : 0.002,
							strokeWidth: 10,
							stroke: highlight
						},
						'<'
					)
					.to(
						weightBiasCells[outCellIdx],

						{
							strokeWidth: 0,
							duration: isFirstOutCell ? 0.4 : 0.002
						},
						'<50%'
					);
			}

			//out
			timeline
				.fromTo(
					outputRect,
					{ opacity: 0, strokeWidth: 0 },
					{
						opacity: 1,
						duration: isFirstOutCell ? 0.4 : 0.002,
						strokeWidth: 10,
						stroke: highlight
					},
					'<-50%'
				)
				.to(
					outputRect,

					{
						strokeWidth: 0,
						duration: isFirstOutCell ? 0.4 : 0.002
					},
					'<50%'
				);

			if (isFirstOutCell) {
				timeline.to('.formula .first-row', { opacity: 0, duration: 0.3 }, '>+1');
				timeline.to('.formula .total', { opacity: 1, duration: 0.3 }, `<`);
			}
		});

		// rest row animation
		let previousRowIdx = 0;

		// out vectors
		outRows.forEach(function (row, rowIdx) {
			if (rowIdx === 0) return;

			const outputCells = d3.select(row).selectAll('rect').nodes();
			const embeddingRowRects = d3.select(embeddingRows[rowIdx]).selectAll('rect').nodes();

			// Check if rowIdx has changed
			if (previousRowIdx !== null && previousRowIdx !== rowIdx) {
				timeline.fromTo(
					embeddingRowRects,
					{ opacity: 0.1 },
					{
						opacity: 1,
						duration: 0.01
					},
					'<'
				);

				const weightColRects = d3
					.selectAll('.weight-popover-content .qkv-weights g.g-col rect')
					.nodes();
				timeline.set(weightColRects, { opacity: 0.1 });
				timeline.set(weightBiasCells, { opacity: 0.1 });
			}

			outputCells.forEach((d, colIdx) => {
				const weightColRects = d3.select(weightCols[colIdx]).selectAll('rect').nodes();

				timeline.fromTo(
					weightColRects,
					{ opacity: 0.1 },
					{
						opacity: 1,
						duration: 0.01
					},
					`<50%`
				);

				timeline.from(
					d,
					{
						opacity: 0,
						duration: 0.01
					},
					`<50%`
				);
				if (hasLinearBias) {
					timeline.fromTo(
						weightBiasCells[colIdx],
						{ opacity: 0.1 },
						{
							opacity: 1,
							duration: 0.01
						},
						'<'
					);
				}
			});
			previousRowIdx = rowIdx;
		});
	};

	// event
	let highlightCol: number | undefined = undefined;
	let highlightRow: number | undefined = undefined;

	const onMouseOverCell = (e: Event, d: any) => {
		if (isAnimationActive) return;
		highlightRow = d.rowIndex;
		highlightCol = d.colIndex;
	};
	const onMouseOutSvg = () => {
		highlightCol = undefined;
		highlightRow = undefined;
	};

	// const showTooltip = (e, d) => {
	// return `(${highlightRow},${highlightCol})`;
	// return `(i,j)`;
	// };
</script>

<WeightPopoverCard id="qkv" title={'Q·K·V 投影（Query Key Value）'} bind:isAnimationActive {timeline}>
	<div class="weight-popover-content flex items-center justify-start">
		<div class="matrix flex flex-col items-center">
			<div class="tokens" style={`gap:${tokenGap}px`}>
				{#each $tokens as token, index}
					<div class="token-label"><span>{token}</span></div>
				{/each}
			</div>
		</div>
		<div class="matrix flex flex-col items-center">
			<div class="title flex items-center gap-1 self-end">
				嵌入向量<HelpPopover id="qkv-emgeddings"
					>{`嵌入向量源自词元，\n但随层层传递不断演化，\n成为更抽象的表示。`}</HelpPopover
				>
			</div>
			<!-- (tokenLen, dimension) — 维度跟随当前模型，见下方 size 标签 -->
			<Matrix
				className="token-embedding"
				data={embeddingData}
				showSize={false}
				cellHeight={rootRem * 0.8}
				cellWidth={2}
				rowGap={tokenGap}
				colorScale={embeddingColorScale}
				{highlightRow}
			/>
			<div class="size">({tokenLen}, {$modelMeta.dimension})</div>
		</div>
		<div class="operator"><div class="symbol mul">&times;</div></div>
		<div class="matrix flex flex-col items-center">
			<div class="title flex items-center gap-1">
				Q·K·V 权重<HelpPopover id="qkv-weights"
					>{`将嵌入向量变换为 Query、Key、Value 向量。\n参数在训练中学习得到，预测时固定不变。`}</HelpPopover
				>
			</div>
			<div class="flex gap-0">
				<Matrix
					className="qkv-weights"
					data={qkvWeightData}
					showSize={false}
					groupBy={'col'}
					cellHeight={3}
					cellWidth={3}
					rowGap={0}
					colorScale={qkvColorScale}
					{highlightCol}
				/>
			</div>

			<!-- 修复2：QKV 合并输出维 = head_dim×(heads+2×kv_heads)（Qwen3-0.6B=128×32=4096；
			     GPT-2 无 GQA 恰为 3×hidden，旧 dimension*3 推导对 Qwen3 不成立） -->
			<div class="size">({$modelMeta.dimension}, {$modelMeta.head_dim * ($modelMeta.attention_head_num + 2 * $modelMeta.kv_head_num)})</div>
		</div>
		{#if hasLinearBias}
			<div class="operator"><div class="symbol plus">+</div></div>
			<div class="matrix flex flex-col items-center">
				<div class="title flex items-center gap-1">
					Q·K·V 偏置<HelpPopover id="qkv-bias"
						>{`变换后加上的偏移量。\n参数在训练中学习得到，预测时固定不变。`}</HelpPopover
					>
				</div>
				<Matrix
					className="qkv-bias"
					data={qkvBiasData}
					showSize={false}
					groupBy={'col'}
					cellHeight={2}
					cellWidth={8}
					rowGap={0}
					colorScale={embeddingColorScale}
					highlightRow={highlightCol}
				/>
				<div class="size">({$modelMeta.head_dim * ($modelMeta.attention_head_num + 2 * $modelMeta.kv_head_num)})</div>
			</div>
		{:else}
			<!-- 修复（bias 展示）：保留灰色「+」号提示该位置原为偏置项（Pre-LN 已移除），避免看不懂 -->
			<div class="operator"><div class="plus-disabled">+</div></div>
			<div class="flex flex-col items-center justify-center gap-1 px-1">
				<span class="whitespace-nowrap text-xs text-gray-400">无偏置</span>
				<HelpPopover id="qkv-bias-none"
					>{`当前模型（Qwen3）为 Pre-LN Transformer，\nQKV 投影等线性层均已移除 bias：\n归一化层的缩放与平移已能提供逐维偏移，\n线性层再加 bias 属参数冗余，还会加大训练难度，\n故现代主流大模型普遍取消线性层 bias。`}</HelpPopover
				>
			</div>
		{/if}
		<div class="operator"><div class="symbol equal">=</div></div>
		<div class="matrix flex flex-col items-center">
			<div class="tokens" style={`gap:${tokenGap}px`}>
				{#each $tokens as token, index}
					<div class="token-label"><span>{token}</span></div>
				{/each}
			</div>
		</div>
		<div class="matrix flex flex-col items-center">
			<div class="title">Q·K·V</div>
			<div class="flex">
				<Matrix
					className="qkv-output"
					data={qkvOutData}
					showSize={false}
					cellHeight={rootRem * 0.8}
					cellWidth={2}
					rowGap={tokenGap}
					colorScale={qkvColorScale}
					{onMouseOverCell}
					{onMouseOutSvg}
					{highlightCol}
					{highlightRow}
				/>
			</div>
			<div class="size">({tokenLen}, {$modelMeta.head_dim * ($modelMeta.attention_head_num + 2 * $modelMeta.kv_head_num)})</div>
		</div>
	</div>
	<div class="formula">
		<div class="first-row flex items-center justify-center gap-1">
			<span class="part1">
				<Katex
					displayMode
					math={`
	(\\text{Emb}_{1,1}\\times\\text{W}_{1,1} + \\cdots + \\text{Emb}_{1,${$modelMeta.dimension}}\\times\\text{W}_{${$modelMeta.dimension},1})`}
				/>
			</span>
			<span class="part2">
			{#if hasLinearBias}
				<Katex displayMode math={`+ \\text{Bias}_1 = \\text{QKV}_{1,1}`} />
			{:else}
				<Katex displayMode math={`= \\text{QKV}_{1,1}`} />
			{/if}
		</span>
	</div>
	<div class="total">
		<Katex
			displayMode
			math={hasLinearBias
				? `
\\sum_{d=1}^{${$modelMeta.dimension}} \\text{Emb}_{i,d} \\cdot \\text{W}_{d,j} + \\text{Bias}_j = \\text{QKV}_{i,j}
`
				: `
\\sum_{d=1}^{${$modelMeta.dimension}} \\text{Emb}_{i,d} \\cdot \\text{W}_{d,j} = \\text{QKV}_{i,j}
`}
		/>
	</div>
	</div>
</WeightPopoverCard>

<style lang="scss">
	/* 无偏置提示左侧的灰色「+」号（不复用 .symbol.plus，避免被 GSAP 动画选择器误选） */
	.operator {
		position: relative;
	}
	.plus-disabled {
		color: theme('colors.gray.400');
		font-size: 0.9rem;
	}
</style>
