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

	export let isOpen = true;

	const { theme } = resolveConfig(tailwindConfig);

	const tokenGap = 6;

	// generate data
	const visibleDimension = 18;
	$: tokenLen = $tokens.length;
	$: inputData = Array(1)
		.fill(0)
		.map((col) =>
			Array(visibleDimension)
				.fill(0)
				.map((d) => Math.random())
		);

	const weightData = Array(visibleDimension * 5)
		.fill(0)
		.map((col) =>
			Array(visibleDimension)
				.fill(0)
				.map((d) => Math.random())
		);
	const biasData = Array(1)
		.fill(0)
		.map((col) =>
			Array(visibleDimension * 5)
				.fill(0)
				.map((d) => Math.random())
		);

	$: logitData = Array(1)
		.fill(0)
		.map((col) =>
			Array(visibleDimension * 5)
				.fill(0)
				.map((d) => Math.random())
		);

	// color scale
	const embeddingColorScale = (d: number) => {
		return d3.interpolate(theme.colors['blue'][100], theme.colors['blue'][400])(d);
	};
	const weightColorScale = (d: number) => {
		return d3.interpolate(theme.colors['gray'][100], theme.colors['gray'][400])(d);
	};
	const logitColorScale = (d: number) => {
		return d3.interpolate(theme.colors['blue'][100], theme.colors['gray'][400])(d);
	};

	// 修复（bias 展示）：Qwen3 等 Pre-LN Transformer 输出投影无 bias（见 modelMeta.hasLinearBias）。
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
		const embeddingRows = d3.selectAll('.weight-popover-content .hidden-state g.g-row').nodes();
		const weightCols = d3.selectAll('.weight-popover-content .lm-head-weights g.g-col').nodes();
		const weightBiasCells = hasLinearBias
			? d3.selectAll('.weight-popover-content .lm-head-bias rect').nodes()
			: [];

		const outRows = d3.selectAll('.weight-popover-content .logits g.g-row').nodes();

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
						'.formula .first-row .part1',
						...(hasLinearBias ? [plusSymbol, equalSymbol] : []),
						'.formula .first-row .part2'
					],
					{
						duration: 0.05,
						opacity: 1
					},
					'<50%'
				);

				// timeline.from(
				// 	[plusSymbol, equalSymbol, '.formula .first-row .part2'],
				// 	{
				// 		duration: 0.5,
				// 		opacity: 0.1
				// 	},
				// 	'<'
				// );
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
					.selectAll('.weight-popover-content .lm-head-weights g.g-col rect')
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
</script>

<WeightPopoverCard id="logits" title={'Logits'} bind:isAnimationActive {timeline} bind:isOpen>
	<div class="weight-popover-content flex items-center justify-start">
		<div class="matrix flex flex-col items-center">
			<div class="title flex items-center gap-1">
				<span>输出<br />嵌入向量</span>
				<HelpPopover id="hidden-states"
					>{`经过所有模块处理后，\n最后一个词元的嵌入向量\n包含了前文全部上下文信息。`}</HelpPopover
				>
			</div>
			<Matrix
				className="hidden-state"
				data={inputData}
				showSize={false}
				cellHeight={rootRem * 0.8}
				cellWidth={2}
				rowGap={tokenGap}
				colorScale={embeddingColorScale}
				{highlightRow}
			/>
			<div class="size">(1, {$modelMeta.dimension})</div>
		</div>
		<div class="operator"><div class="symbol mul pl-3">&times;</div></div>
		<div class="matrix flex flex-col items-center">
			<div class="title flex items-center gap-1">
				输出投影权重
				<HelpPopover id="lm-head-weights"
					>{`将最终嵌入向量变换为词表上的得分分布。\n参数在训练中学习得到，预测时固定不变。`}</HelpPopover
				>
			</div>
			<div class="flex gap-0">
				<Matrix
					className="lm-head-weights"
					data={weightData}
					showSize={false}
					groupBy={'col'}
					cellHeight={2}
					cellWidth={2}
					rowGap={0}
					colorScale={weightColorScale}
					{highlightCol}
				/>
			</div>

			<!-- 修复2：vocab 跟随当前模型（Qwen3=151,936；GPT-2=50,257），不再硬编码 GPT-2 词表 -->
			<div class="size">({$modelMeta.dimension}, {$modelMeta.vocab_size.toLocaleString('en-US')})</div>
		</div>
		{#if hasLinearBias}
			<div class="operator"><div class="symbol plus">+</div></div>
			<div class="matrix flex flex-col items-center">
				<div class="title flex items-center gap-1">
					输出投影偏置<HelpPopover id="lm-head-bias"
						>{`变换后加上的偏移量。\n参数在训练中学习得到，预测时固定不变。`}</HelpPopover
					>
				</div>
				<Matrix
					className="lm-head-bias"
					data={biasData}
					showSize={false}
					groupBy={'col'}
					cellHeight={1}
					cellWidth={8}
					rowGap={0}
					colorScale={weightColorScale}
					highlightRow={highlightCol}
				/>
				<div class="size">({$modelMeta.vocab_size.toLocaleString('en-US')})</div>
			</div>
		{:else}
			<!-- 修复（bias 展示）：保留灰色「+」号提示该位置原为偏置项（Pre-LN 已移除），避免看不懂 -->
			<div class="operator"><div class="plus-disabled">+</div></div>
			<div class="flex flex-col items-center justify-center gap-1 px-1">
				<span class="whitespace-nowrap text-xs text-gray-400">无偏置</span>
				<HelpPopover id="lm-head-bias-none"
					>{`当前模型（Qwen3）为 Pre-LN Transformer，\n输出投影层已移除 bias（且与输入嵌入权重绑定）：\n归一化层的缩放与平移已能提供逐维偏移，\n线性层再加 bias 属参数冗余，还会加大训练难度，\n故现代主流大模型普遍取消线性层 bias。`}</HelpPopover
				>
			</div>
		{/if}
		<div class="operator"><div class="symbol equal">=</div></div>
		<div class="matrix flex flex-col items-center">
			<div class="title flex items-center gap-1">
				Logits
				<HelpPopover id="logits"
					>{`经 softmax 之前，表示模型对每个词表词元\n偏好程度的原始得分。`}</HelpPopover
				>
			</div>
			<div class="flex">
				<Matrix
					className="logits"
					data={logitData}
					showSize={false}
					cellHeight={rootRem * 0.8}
					cellWidth={2}
					rowGap={tokenGap}
					colorScale={logitColorScale}
					{onMouseOverCell}
					{onMouseOutSvg}
					{highlightCol}
					{highlightRow}
				/>
			</div>
			<div class="size">(1, {$modelMeta.vocab_size.toLocaleString('en-US')})</div>
		</div>
	</div>
	<div class="formula">
		<div class="first-row flex items-center justify-center gap-1">
			<span class="part1">
				<Katex
					displayMode
					math={`
	(\\text{Emb}_{1}\\times\\text{W}_{1,1} + \\cdots + \\text{Emb}_{${$modelMeta.dimension}}\\times\\text{W}_{${$modelMeta.dimension},1})`}
				/>
			</span>
			<span class="part2">
			{#if hasLinearBias}
				<Katex displayMode math={`+ \\text{Bias}_1 = \\text{Logits}_{1}`} />
			{:else}
				<Katex displayMode math={`= \\text{Logits}_{1}`} />
			{/if}
		</span>
	</div>
	<div class="total">
		<Katex
			displayMode
			math={hasLinearBias
				? `
\\sum_{d=1}^{${$modelMeta.dimension}} \\text{Emb}_{d} \\cdot \\text{W}_{d,i} + \\text{Bias}_i = \\text{Logits}_{i}
`
				: `
\\sum_{d=1}^{${$modelMeta.dimension}} \\text{Emb}_{d} \\cdot \\text{W}_{d,i} = \\text{Logits}_{i}
`}
		/>
	</div>
	</div>
</WeightPopoverCard>

<style lang="scss">
	.weight-popover-content {
		padding: 3rem 2rem 1.5rem 3.5rem;
		gap: 0.5rem;
	}
	/* 无偏置提示左侧的灰色「+」号（不复用 .symbol.plus，避免被 GSAP 动画选择器误选） */
	.operator {
		position: relative;
	}
	.plus-disabled {
		color: theme('colors.gray.400');
		font-size: 0.9rem;
	}
	.matrix .title {
		text-align: center;
		line-height: 1.2;
	}
</style>
