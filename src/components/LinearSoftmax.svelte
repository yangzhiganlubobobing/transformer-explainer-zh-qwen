<script lang="ts">
	import { Tooltip } from 'flowbite-svelte';
	import { setContext, getContext, onMount } from 'svelte';
	import classNames from 'classnames';
	import { gsap, Flip } from '~/utils/gsap';
	import { tick } from 'svelte';
	import tailwindConfig from '../../tailwind.config';
	import resolveConfig from 'tailwindcss/resolveConfig';
	import {
		rootRem,
		temperature,
		sampling,
		isExpandOrCollapseRunning,
		isTextbookOpen,
		textbookCurrentPageId,
		userId
	} from '~/store';
	import { expandedBlock, predictedToken, highlightedIndex, modelData } from '~/store';
	import ProbabilityBars from './ProbabilityBars.svelte';
	import Katex from '~/utils/Katex.svelte';
	import { ga } from '~/utils/event';
	import { EyeOutline, ZoomInOutline } from 'flowbite-svelte-icons';
	import { fade } from 'svelte/transition';
	import SoftmaxPopover from './popovers/SoftmaxPopover.svelte';
	import LogitWeightPopover from './popovers/LogitWeightPopover.svelte';
	import { textPages } from '~/utils/textbookPages';
	import TextbookTooltip from '~/components/common/TextbookTooltip.svelte';

	export let className: string | undefined = undefined;

	setContext('block-id', 'softmax');

	// getContext 返回 unknown，需显式泛型断言为 string，否则 expandedBlock.set({ id: blockId })
	// 会报「Type 'unknown' is not assignable to type 'string | number | null'」。
	const blockId = getContext<string>('block-id');

	let isSoftmaxExpanded = false;
	let showLogitPopover = false;

	// event handling
	$: if ($expandedBlock.id !== blockId && isSoftmaxExpanded) {
		isSoftmaxExpanded = false;
		collapseSoftmax();
	}
	$: if ($expandedBlock.id === blockId && !isSoftmaxExpanded) {
		isSoftmaxExpanded = true;
		expandSoftmax();
	}

	const onClickSoftmax = () => {
		if (!isSoftmaxExpanded) {
			expandedBlock.set({ id: blockId });
		}
	};

	// onClickSoftmaxTitle 同时绑定到 click 与 keydown：用联合类型兼容两种事件。
	// 旧实现签名为 (e: MouseEvent)，绑到 on:keydown 时 KeyboardEvent 与 MouseEvent 不兼容报错。
	const onClickSoftmaxTitle = (e: MouseEvent | KeyboardEvent) => {
		e.stopPropagation();
		e.preventDefault();
		textPages.find((page) => page.id === 'output-probabilities')?.out();

		if (!isSoftmaxExpanded) {
			expandedBlock.set({ id: blockId });
			expandSoftmax();
		} else {
			expandedBlock.set({ id: null });
			collapseSoftmax();
		}
	};
	let expandableEl: HTMLDivElement;

	// handleOutsideClick 绑到 Element.addEventListener('click', ...)。
	// 旧实现参数类型为 MouseEvent，与 ElementEventMap 的 Event 不兼容（Element 没有 HTMLElementEventMap）；
	// 改用 Event 类型并在内部断言为 Node，同时把 mainSection 泛型断言为 HTMLElement 以匹配 'click' 事件键。
	function handleOutsideClick(e: Event) {
		const target = e.target;
		if (
			isSoftmaxExpanded &&
			expandableEl &&
			target instanceof Node &&
			!expandableEl.contains(target)
		) {
			expandedBlock.set({ id: null });
		}
	}
	onMount(() => {
		const mainSection = document.querySelector<HTMLElement>('.main-section');
		mainSection?.addEventListener('click', handleOutsideClick);
		return () => {
			mainSection?.removeEventListener('click', handleOutsideClick);
		};
	});

	// animation
	let containerState: any;

	let drawBars: () => void;

	// google analytics
	let startTime: number | null = null;

	const expandSoftmax = async () => {
		containerState = Flip.getState('.softmax .softmax-detail.expandable');
		isSoftmaxExpanded = true;
		await tick();

		isExpandOrCollapseRunning.set(true);

		gsap.set('.steps', { justifyContent: 'end' });
		gsap.set('.softmax-detail', { opacity: 0 });

		Flip.from(containerState, {
			duration: 0.5,
			ease: 'power2.inOut',
			onComplete: () => {
				drawBars?.();
				isExpandOrCollapseRunning.set(false);
			}
		});
		gsap.to('.softmax-detail', {
			opacity: 1,
			duration: 0.2,
			delay: 0.5
		});

		startTime = performance.now();
		window.dataLayer?.push({
			event: 'visibility-show',
			visible_name: 'prob-expansion',
			start_time: startTime,
			user_id: $userId
		});
	};

	const collapseSoftmax = async () => {
		const endTime = performance.now();
		const visibleDuration: number = startTime != null ? endTime - startTime : 0;

		window.dataLayer?.push({
			event: 'visibility-hide',
			visible_name: 'prob-expansion',
			end_time: endTime,
			visible_duration: visibleDuration,
			user_id: $userId
		});

		showLogitPopover = false;

		containerState = Flip.getState('.softmax .softmax-detail.expandable');
		isSoftmaxExpanded = false;
		await tick();

		isExpandOrCollapseRunning.set(true);

		await Flip.from(containerState, {
			duration: 0.5,
			ease: 'power2.inOut',
			onComplete: () => {
				drawBars?.();
				isExpandOrCollapseRunning.set(false);
			}
		});
		gsap.to('.softmax-detail', {
			opacity: 0,
			duration: 0.2
		});

		gsap.set('.steps', { justifyContent: 'start' });
	};

	let rowHeight = rootRem * 1.4;
	let rowGap = 0.5 * rootRem;

	let hoveredIndex: number | null = null;

	// Req 7：候选词展示上限统一为 20，与 ProbabilityBars 的 slice(0,20) 对齐。
	// ex0 缓存可能含 50 条，但实际推理（getReadableTopTokens）返回 ≤20 条；
	// 统一截到 20 保证候选词列、logits 列、概率条三处行数一致，避免错位。
	const maxDisplay = 20;
	$: data = ($modelData?.probabilities || []).slice(0, maxDisplay);
	$: tokenIds = data?.map((d) => d.tokenId);
	$: logits = data?.map((d) => d.logit) || [];
	$: scaledLogits = data?.map((d) => d.scaledLogit) || [];
	// Req 7：词表总量（Qwen3-0.6B 为 151,936）。候选词仅展示 top-20 可读 token，
	// 末尾追加「更多」指示，避免用户误以为概率输出只有这 20 个候选词。
	$: vocabSize = $modelData?.logits?.length || 0;
	$: moreCount = vocabSize > maxDisplay ? vocabSize - maxDisplay : 0;

	// top-k
	$: topKLogits = data?.map((d) => d.topKLogit) || [];

	// top-p
	$: topPProbabilities = data?.map((d) => d.topPProbability) || [];
	$: cumulativeProbabilities = data?.map((d) => d.cumulativeProbability) || [];
	// cutoffIndex 表示 top-p 采样的累积概率截断位置；无 top-p 数据时为 undefined。
	// 用 ?? -1 给出兜底值，避免后续 cutoffIndex === idx / >= idx / < idx 比较时 TS 报「possibly undefined」。
	// -1 不会等于任何 idx（idx >= 0），保证无 top-p 数据时所有 cutoff/filtered/zero class 均不触发。
	$: cutoffIndex = data?.[0]?.cutoffIndex ?? -1;

	let isHovered = false;

	function handleMouseEnter() {
		isHovered = true;
	}

	function handleMouseLeave() {
		isHovered = false;
	}

	// onClickLogits 绑到 div 的 click + keydown：用联合类型兼容两种事件类型。
	const onClickLogits = (e: MouseEvent | KeyboardEvent) => {
		e.stopPropagation();
		e.preventDefault();
		showLogitPopover = !showLogitPopover;
	};
</script>

<div
	class={classNames('softmax', className, {
		expanded: isSoftmaxExpanded,
		'textbook-highlight': $isTextbookOpen && $textbookCurrentPageId === 'transformer-architecture'
	})}
	role="none"
	bind:this={expandableEl}
	on:click={onClickSoftmax}
	on:keydown={onClickSoftmax}
	data-click="prob-step"
>
	<div
		class="title expandable"
		role="none"
		on:click={onClickSoftmaxTitle}
		on:keydown={onClickSoftmaxTitle}
		on:mouseenter={handleMouseEnter}
		on:mouseleave={handleMouseLeave}
		data-click="prob-step-title"
	>
		<div class="title-text flex w-max items-center gap-1">
			概率输出
			<ZoomInOutline></ZoomInOutline>
		</div>
	</div>

	<div
		class="content resize-watch relative"
		style={`--softmax-row-height: ${rowHeight}px;--softmax-row-gap: ${rowGap}px`}
	>
		<div class="bounding softmax-bounding" class:active={isHovered && !isSoftmaxExpanded}></div>
		<div class="first-column relative flex justify-end">
			<div class="content-box token-string">
				{#each data as item, idx}
					<div
						role="group"
						class="text-box"
						on:mouseenter={() => (hoveredIndex = idx)}
						on:mouseleave={() => (hoveredIndex = null)}
						class:highlight={idx === hoveredIndex}
						class:sample_highlight={$highlightedIndex === idx}
						class:final_token_highlight={$predictedToken?.rank === idx}
					>
						<span>{item.token.trim() === '' ? '\u00A0' : item.token}</span>
							<Tooltip class="softmax-tooltip" type="light">
								词元 ID: <span class="number">{tokenIds[idx]}</span>
							</Tooltip>
						</div>
					{/each}
				</div>
				<div class="vector vocab opacity-1 w-0"></div>
		</div>

		<div class="second-column flex flex-col">
			{#if isSoftmaxExpanded}
				<div class="softmax-subtitle softmax-detail flex text-center text-xs opacity-0">
					<div class="title-box token-string !justify-end">
						<div class="title-text">候选词元</div>
					</div>
					<div class="title-box logits">
						<button
							type="button"
							class="title-text btn shadow-sm"
							on:click={onClickLogits}
							on:keydown={onClickLogits}
							title="查看 Logits 详情"
							aria-label="切换 Logits 详情"
							data-click="prob-expansion-logit-btn"
						>
							Logits <EyeOutline class="icon text-gray-400" size="sm" />
						</button>
					</div>
					<div class="title-box scaled">
						<TextbookTooltip id="temperature"
							><div class="title-text">缩放后 Logits</div></TextbookTooltip
						>
					</div>
					<div class="title-box sampling">
						<TextbookTooltip id="sampling"
							><div class="title-text">
								{$sampling.type === 'top-k' ? 'Top-k' : 'Softmax & Top-p'}
							</div></TextbookTooltip
						>
					</div>
					<div class="title-box probability">
						<div class="title-text mr-1">
							{$sampling.type === 'top-k' ? 'Softmax' : '归一化'}
						</div>
					</div>
				</div>
			{/if}
			<div class="content-row flex gap-2">
				<div class="softmax-detail expandable flex gap-2 opacity-0">
					{#if isSoftmaxExpanded}
						<div class="content-box vector-box logits ml-2">
							{#each logits as logit, idx}
								{#if logit !== undefined}
									<div
										role="group"
										class="text-box text-center"
										on:mouseenter={() => (hoveredIndex = idx)}
										on:mouseleave={() => (hoveredIndex = null)}
										class:highlight={idx === hoveredIndex}
										class:sample_highlight={$highlightedIndex === idx}
										class:final_token_highlight={$predictedToken?.rank === idx}
									>
										<span class="number">{logit?.toFixed(2)}</span>
									</div>
									<Tooltip class="softmax-tooltip" type="light">
											<Katex math={`\\text{logit}_{${tokenIds[idx]}}`}></Katex>
										</Tooltip>
									{/if}
														{/each}
													</div>
						<div class="content-box vector-box scaled">
							{#each scaledLogits as logit, idx}
								{#if logit !== undefined}
									<div
										role="group"
										class="text-box text-center"
										on:mouseenter={() => (hoveredIndex = idx)}
										on:mouseleave={() => (hoveredIndex = null)}
										class:highlight={idx === hoveredIndex}
										class:sample_highlight={$highlightedIndex === idx}
										class:final_token_highlight={$predictedToken?.rank === idx}
									>
										<span class="number">{logit?.toFixed(2)}</span>
									</div>
									<Tooltip class="softmax-tooltip" type="light">
											<Katex math={`${logits[idx]?.toFixed(2)} / ${$temperature}`}></Katex>
										</Tooltip>
									{/if}
														{/each}
													</div>
						<div class="content-box vector-box sampling">
							{#if $sampling.type === 'top-k'}
								{#each topKLogits as logit, idx}
									{#if logit !== undefined}
										<div
											role="group"
											class="text-box text-center"
											on:mouseenter={() => (hoveredIndex = idx)}
											on:mouseleave={() => (hoveredIndex = null)}
											class:highlight={idx === hoveredIndex}
											class:sample_highlight={$highlightedIndex === idx}
											class:final_token_highlight={$predictedToken?.rank === idx}
											class:cutoff={$sampling.value === idx + 1}
											class:filtered={$sampling.value > idx}
										>
											{#if logit === Infinity}
												<span class="infinity"><Katex math={'\\infty'} /></span>
											{:else if logit === -Infinity}
												<span class="infinity"><Katex math={'-\\infty'} /></span>
											{:else}
												<span class="number">{logit?.toFixed(2)}</span>
											{/if}
										</div>
									{/if}
								{/each}
							{:else}
								{#each topPProbabilities as prob, idx}
									{#if prob !== undefined}
										<div
											role="group"
											class="text-box text-center"
											on:mouseenter={() => (hoveredIndex = idx)}
											on:mouseleave={() => (hoveredIndex = null)}
											class:highlight={idx === hoveredIndex}
											class:sample_highlight={$highlightedIndex === idx}
											class:final_token_highlight={$predictedToken?.rank === idx}
											class:cutoff={cutoffIndex === idx}
											class:filtered={cutoffIndex >= idx}
											class:zero={cutoffIndex < idx}
										>
											<span class="number" class:strike={cutoffIndex < idx}>{prob.toFixed(2)}</span>
											{#if cutoffIndex === idx}
												<span class="cutoff-label"
													>sum={cumulativeProbabilities[idx]?.toFixed(2)}</span
												>
											{/if}
										</div>
										<Tooltip class="softmax-tooltip" type="light">
											sum=<Katex math={`${cumulativeProbabilities[idx]?.toFixed(2)}`}></Katex>
										</Tooltip>
									{/if}
								{/each}
							{/if}
						</div>
					{/if}
				</div>
				<ProbabilityBars bind:hoveredIndex {rowGap} {rowHeight} bind:drawBars />
					{#if moreCount > 0}
						<!-- Req 1：词表总量提示移至概率条右侧尾部，做一个小标签，
						     不再并列到候选词列（避免白框横条遮住 Transformer 网络区域） -->
						<div
							class="vocab-more-tag"
							title={`词表共 ${vocabSize} 个候选词元，仅展示概率最高的 ${data.length} 个`}
						>
							<span class="vm-label">更多</span>
							<span class="vm-count">+{moreCount.toLocaleString()}</span>
							<span class="vm-unit">个词元</span>
						</div>
					{/if}
			</div>
		</div>
		{#if isSoftmaxExpanded && !!$predictedToken}
			<div class="softmax-popover">
				<SoftmaxPopover bind:hoveredIndex />
			</div>
		{/if}
		{#if isSoftmaxExpanded && showLogitPopover}
			<div class="softmax-weight-popover weight-popover logit-popover" in:fade={{ duration: 300 }}>
				<LogitWeightPopover bind:isOpen={showLogitPopover}></LogitWeightPopover>
			</div>
		{/if}
	</div>
</div>

<style lang="scss">
	.softmax-popover {
		position: absolute;
		top: 0;
		right: calc(100% + 6rem);
	}
	.logit-popover {
		z-index: $POPOVER_INDEX;
		width: max-content !important;
		position: absolute;
		top: 15rem;
		right: calc(100% + 6rem);
	}
	:global(.frac-line) {
		border-color: black;
	}

	:global(.softmax-tooltip) {
		z-index: $TOOLTIP_INDEX;
	}
	.softmax {
		&.expanded {
			.title,
			.content {
				z-index: $EXPANDED_CONTENT_INDEX;
			}
		}

		.content {
			.softmax-bounding {
				top: -0.5rem;
				padding: 0.5rem 0;
				left: -5rem;
				width: calc(100% + 3rem);
				height: 100%;
			}

			padding-right: 3rem;
			display: grid;
			grid-template-columns: 0 auto;

			.content-box {
					flex-shrink: 0;
					display: flex;
					flex-direction: column;
					color: theme('colors.gray.400');
					gap: var(--softmax-row-gap);

					span.number {
						font-family: monospace;
						font-size: 0.85rem;
					}


				.text-box {
					cursor: default;
					position: relative;
					flex-shrink: 0;
					text-align: right;
					font-size: 1rem;
					padding-right: 4px;
					display: flex;
					justify-content: center;
					align-items: center;
					width: 100%;
					height: var(--softmax-row-height);

					&.zero {
						color: theme('colors.gray.300');
					}

					&.filtered {
						background-color: theme('colors.purple.100');
						color: theme('colors.gray.500');
					}

					&.highlight {
						color: theme('colors.purple.600');
						transition: background-color 0.2s;
					}

					&.sample_highlight {
						color: white;
						background-color: theme('colors.purple.400');
					}

					&.final_token_highlight {
						color: var(--predicted-color);
						font-weight: 600;
						transition: background-color 1s;
					}

					&.cutoff {
						position: relative;

						.cutoff-label {
							position: absolute;
							color: theme('colors.purple.500');
							top: 1rem;
							transform: translate(0, 50%);
							font-size: 0.9rem;
							font-weight: 600;
							font-family: serif;
							line-height: 1;
							background-color: theme('colors.gray.50');
						}
					}
				}
			}

			.second-column {
				padding-left: 2px;
			}

			.content-row {
				.vector-box {
					background-color: theme('colors.gray.50');
					border-right: 1px solid theme('colors.gray.200');
					border-left: 1px solid theme('colors.gray.200');
				}
			}

			.token-string {
				// 中文候选 token 较宽（如「运动员」「可视化」），6.5rem 会裁剪；
				// 放宽到 10rem，与全局 .label max-width 协调，避免边缘裁剪。
				width: 10rem;

				.text-box {
					justify-content: end;
					// Req 2：去掉白色长方形背景（原白底会形成整列白框遮挡左侧 Transformer 网络演示）。
					// 改回深色字体无背景；保留相对定位 + 高 z-index 让文字浮于 Sankey 连线之上，
					// 并加轻微 text-shadow 作为光晕，保证文字在连线穿插下仍可读，但不形成实体框。
					position: relative;
					z-index: $COLUMN_TITLE_INDEX;
					background: transparent;
					color: theme('colors.gray.700');
					text-shadow: 0 0 3px rgba(255, 255, 255, 0.92), 0 0 2px rgba(255, 255, 255, 0.8);

					span {
						// 允许长 token 在容器内完整显示，不换行不裁剪
						white-space: nowrap;
						overflow: visible;
					}
				}
			}
			.logits,
			.scaled,
			.sampling {
				width: 5.5rem;
			}
			.strike {
				text-decoration: line-through;
			}

			.softmax-subtitle {
				gap: 0.5rem;
				position: absolute;
				left: -5rem;
				top: 0;
				transform: translateY(calc(-100% - 1rem));

				.title-box {
					flex-shrink: 0;
					display: flex;
					justify-content: center;
					border-radius: 0.5rem;
					top: 0;
					align-items: end;

					.title-text {
						display: flex;
						align-items: end;
						gap: 2px;
						color: theme('colors.gray.400');

						&:hover {
							background-color: theme('colors.gray.50');
						}

						&.btn {
							color: theme('colors.gray.500');
							height: max-content;
							border: 1px solid theme('colors.gray.300');
							border-radius: 0.3rem;
							padding: 0.1rem 0.3rem;
							cursor: pointer;
						}
					}
				}
			}
		}

		.second-column {
			position: relative;

			// Req 1：词表总量小标签——定位在概率条右下角，做柔和渐变胶囊，
			// 不占用候选词列宽度。三段式排版：更多 / +N / 个词元，重点突出数量。
			.vocab-more-tag {
				position: absolute;
				bottom: -1.25rem;
				right: 0;
				display: inline-flex;
				align-items: center;
				gap: 0.2rem;
				font-size: 0.62rem;
				line-height: 1;
				color: theme('colors.gray.500');
				background: linear-gradient(
					135deg,
					theme('colors.slate.100'),
					theme('colors.indigo.50')
				);
				border: 1px solid theme('colors.indigo.200');
				padding: 0.18rem 0.42rem;
				border-radius: 0.55rem;
				white-space: nowrap;
				user-select: none;
				box-shadow: 0 1px 2px rgba(99, 102, 241, 0.08);
				z-index: $COLUMN_TITLE_INDEX;

				.vm-label {
					color: theme('colors.gray.400');
					font-weight: 500;
				}
				.vm-count {
					color: theme('colors.indigo.600');
					font-weight: 700;
					font-family: 'JetBrains Mono', Consolas, monospace;
					letter-spacing: -0.02em;
				}
				.vm-unit {
					color: theme('colors.gray.400');
					font-weight: 500;
				}
			}
		}
	}
</style>
