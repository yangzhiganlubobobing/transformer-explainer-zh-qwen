<script lang="ts">
	import { onMount } from 'svelte';
	import * as d3 from 'd3';
	import { modelData, rootRem, predictedToken, predictedColor, temperature } from '~/store';

	import tailwindConfig from '../../tailwind.config';
	import resolveConfig from 'tailwindcss/resolveConfig';
	const { theme } = resolveConfig(tailwindConfig);

	export let rowHeight: number;
	export let rowGap: number;
	export let hoveredIndex: number | null = null;

	const barHeight = 4;
	// 候选词展示数量上限，与 getReadableTopTokens 的 maxReturn 一致
	const maxDisplay = 20;

	let svgEl: SVGSVGElement;

	let percentPrecision = 2;

	let normalColor = theme.colors.gray[300];
	let hoverColor = theme.colors.purple[400];

	export let drawBars = () => {
		// Req 5：候选词元数量控制在 20 个以内，避免概率条区域过长铺满面板。
		// 即便 ex0 缓存或采样返回更多条目，这里也做一次 slice 兜底。
		const data = $modelData?.probabilities?.slice(0, maxDisplay);

		// 空数据保护：modelData 初始为 ex0 缓存，但在某些时序下 probabilities 可能为
		// undefined 或空数组（如模型未就绪、推理异常）。d3.max(data, ...) 在空数组上返回
		// undefined，导致 xScale domain 为 [0, undefined] → NaN，后续渲染崩溃。
		if (!data || data.length === 0) {
			const svg = d3.select(svgEl);
			svg.selectAll('*').remove();
			return;
		}

		const svg = d3.select(svgEl);

		// d3.max 在 data 非空时返回有效数值；fallback 到 1 避免 domain 为 [0, undefined]
		const maxProb = d3.max(data, (d) => d.probability) ?? 1;
		let xScale = d3
			.scaleLinear()
			.domain([0, maxProb])
			.range([0, svgEl?.clientWidth - rootRem * 3]);

		const groups = svg
			.selectAll('g.probability')
			.data(data)
			.join('g')
			.attr('class', 'probability')
			.attr('transform', (d, i) => {
				const x = 0;
				const y = i * rowHeight + i * rowGap;
				return `translate(${x}, ${y})`;
			});

		groups
			.selectAll('rect.bar')
			.data((d) => [d])
			.join('rect')
			.classed('bar', true)
			// .attr('x', 0)
			.attr('y', (d, i) => rowHeight / 2 - barHeight / 2)
			.attr('height', barHeight)
			.attr('width', (d) => xScale(d.probability))
			.attr('rx', 1)
			.attr('ry', 1)
			.on('mouseenter', function (event, d) {
				hoveredIndex = d.rank;
				d3.select(this).style('cursor', 'pointer');
			})
			.on('mouseleave', () => (hoveredIndex = null))
			.transition()
			.ease(d3.easeCubic)
			.duration(500)
			.attr('width', (d) => xScale(d.probability));

		//label
		groups
			.selectAll('text.label')
			.data((d) => [d])
			.join('text')
			.classed('label', true)
			.on('mouseenter', function (event, d) {
				hoveredIndex = d.rank;
			})
			.on('mouseleave', () => {
				hoveredIndex = null;
			})
			.attr('x', (d) => 0.4 * rootRem + xScale(d.probability))
			.attr('dy', rootRem)
			.attr('text-anchor', 'start')
			.style('font-size', '0.95rem')
			.style('letter-spacing', '-0.02em')
			// .style('font-family', 'monospace')
			.transition()
			.duration(500)
			.tween('text', function (d) {
				const that = d3.select(this);
				if (d.probability === 0) {
					return () => {
						that.text(`0%`);
					};
				}
				if (d.probability < 0.01) {
					return () => {
						that.text(`<0.01%`);
					};
				}
				const i = d3.interpolateNumber(
					Number(that.text().replace('%', '').replace('<', '')),
					Number((d.probability * 100).toFixed(percentPrecision))
				);
				return function (t) {
					let text = i(t).toFixed(percentPrecision) + '%';
					that.text(text);
				};
			});

		// 「更多 N 个词元」提示由 LinearSoftmax.svelte 的 HTML .more-indicator 统一渲染，
		// 此处不再用 SVG text.more-label 绘制（避免与 HTML 版本重复显示两遍）。
		// 保留 remove() 兜底，清理可能残留的旧 SVG more-label 节点（HMR/缓存场景）。
		svg.selectAll('text.more-label').remove();

		updateColor();
	};

	// Initial draw without transition
	onMount(() => {
		drawBars();
	});

	$: if ($modelData && svgEl) {
		drawBars();
	}

	$: if (hoveredIndex !== undefined) {
		updateColor();
	}

	$: if ($predictedToken !== undefined) {
		updateColor();
	}

	// for hover and sampling
	const updateColor = () => {
		if (!svgEl) return;
		const svg = d3.select(svgEl);
		const groups = svg.selectAll('g.probability');

		groups.each(function (d, i) {
			let color;
			if (i === hoveredIndex) {
				color = hoverColor;
			} else if ($predictedToken?.rank === i) {
				color = predictedColor;
			} else {
				color = normalColor;
			}

			d3.select(this).select('rect').attr('fill', color);
			d3.select(this).select('text').attr('fill', color);
		});
	};
</script>

<div class="content-box probability-col grow">
	<svg bind:this={svgEl} class="h-full w-full"> </svg>
</div>

<style lang="scss">
	.probability-col {
		min-width: 6rem;
		z-index: $COLUMN_TITLE_INDEX;
		user-select: none;

		:global(rect.highlighted) {
			fill: theme('colors.purple.500');
		}
	}
</style>
