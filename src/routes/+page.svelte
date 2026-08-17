<script lang="ts">
	import {
		tokens,
		expandedBlock,
		vectorHeight,
		inputText,
		rootRem,
		sampling,
		maxVectorHeight,
		minVectorHeight,
		maxVectorScale,
		headContentHeight,
		temperature,
		modelData,
		modelSession,
		modelMeta,
		isFetchingModel,
		selectedExampleIdx,
		isMobile,
		isOnBlockTransition,
		blockIdx,
		isTextbookOpen,
		userId,
		isModelRunning,
		tokenIds,
		tokenGroups,
		genTokenCount,
		genMode,
		chatGenerationRequested,
		forceSingleToken,
		attentionObservation
	} from '~/store';
	import { PreTrainedTokenizer } from '@xenova/transformers';
	import Sankey from '~/components/Sankey.svelte';
	import Attention from '~/components/Attention.svelte';
	import SubsequentBlocks from '~/components/SubsequentBlocks.svelte';
	import LinearSoftmax from '~/components/LinearSoftmax.svelte';
	import Embedding from '~/components/Embedding.svelte';
	import Mlp from '~/components/Mlp.svelte';

	import { onMount } from 'svelte';
	import { get } from 'svelte/store';
	import classNames from 'classnames';

	import { adjustTemperature, runModel, fakeRunWithCachedData, fetchAttentionForLayer, tokenizeOnly, clearModelData } from '~/utils/data';
	import { getTokenizer, loadModel } from '~/utils/modelLoader';
	import WeightPopovers from '~/components/WeightPopovers.svelte';
	import { fade } from 'svelte/transition';
	import { ex0, ex1 } from '~/constants/examples';
	import BlockTransition from '~/components/BlockTransition.svelte';
	import QKV from '~/components/QKV.svelte';
	import Textbook from '~/components/textbook/Textbook.svelte';

	let active = false;
	let appStartTime = Date.now();

	// fetch model
	// 注意：onMount 若传入 async 函数，其返回值会被 Svelte 视为 Promise 而忽略，
	// 导致返回的清理函数永不执行。故用同步 onMount 包裹异步初始化，并显式返回清理函数。
	onMount(() => {
		let unsubscribe: (() => void) | undefined;

		(async () => {
			const tokenizer = await getTokenizer();
			active = true;

			// Req 2：tokenizer 就绪后立即用输入框当前文本（中文示例）分词，
			// 填充 tokens/tokenIds/tokenGroups，让初始 token 条与输入框内容一致。
			// 模型未就绪时不运行推理（runModelOrCache 会因 isFetchingModel 提前 return），
			// 但 token 条至少展示了正确的分词结果，而非 ex0 英文缓存。
			await tokenizeOnly(tokenizer, $inputText);

			unsubscribe = subscribeInputs(tokenizer);

			if (!$isMobile) {
				await loadModel(appStartTime);
			}
		})();

		return () => {
			unsubscribe?.();
		};
	});

	// Subscribe inputs
	// 缓存映射：按示例文本（而非索引）查找预缓存。
	// 仅 2 个英文示例有预缓存（ex0/ex1），用于模型未就绪时的即时展示。
	// 中文示例（如"床前明月光，"）无缓存，模型未就绪时不展示，等待下载完成后实时推理。
	// 按文本查找可避免示例顺序调整后缓存错配（如把中文示例放到索引 0 后误用英文缓存）。
	const cachedDataMap: Record<string, ModelData> = {
		'Data visualization empowers users to': ex0,
		'Artificial Intelligence is transforming the': ex1
	};
	const subscribeInputs = (tokenizer: PreTrainedTokenizer) => {
		const runModelOrCache = () => {
				// 空输入守卫（Req 3③/刷新后）：刷新后 inputText 设为空，此处不运行模型，
				// 并清空 tokens/tokenIds/tokenGroups，让用户在干净界面开始。
				const trimmed = $inputText.trim();
				if (trimmed === '') {
					tokens.set([]);
					tokenIds.set([]);
					tokenGroups.set([]);
					// Req 4：同时清空 modelData/predictedToken，避免旧网络形状残留
					clearModelData();
					// 重置残留的防重复/对话标志
					chatGenerationRequested.set(false);
					forceSingleToken.set(false);
					return;
				}

			if ($isFetchingModel || !$modelSession) {
				const cachedData = cachedDataMap[trimmed];

				// 中文等无缓存示例：模型未就绪时不使用缓存，等待模型下载完成后真正运行
				if (!cachedData) {
					return;
				}
				fakeRunWithCachedData({
					cachedData,
					tokenizer,
					temperature: $temperature,
					sampling: $sampling
				});
				return;
			}

			// 对话模式守卫（Req 3②）：仅当用户点击「生成」(chatGenerationRequested=true) 时才运行模型。
			// 切换到对话模式 / 防抖同步输入时只分词不推理，避免自动生成回答。
			if ($genMode === 'chat' && !$chatGenerationRequested) {
				tokenizeOnly(tokenizer, $inputText);
				return;
			}

			// TAB 补全守卫（Req 3⑤）：forceSingleToken=true 时强制 numTokens=1，不受 ×N 影响。
			const numTokens = $forceSingleToken ? 1 : $genTokenCount;
			if ($forceSingleToken) forceSingleToken.set(false);

			// 对话模式保留尾部空白（生成的 token 可能是空格/换行）：
			// 若 trim 掉，续接生成时模型会再次生成同样的空白 token，陷入「只生成空格」循环。
			// 续写模式用 trimmed（避免输入框显示多余空格）。
			const modelInput = $genMode === 'chat' ? $inputText : trimmed;

			// run model when input has changed
			runModel({
				tokenizer,
				input: modelInput,
				temperature: $temperature,
				sampling: $sampling,
				numTokens,
				genMode: $genMode
			});
		};

		const unsubscribeInputText = inputText.subscribe((value) => {
			runModelOrCache();
		});

		// 模型加载完成后重新触发推理：
		// 页面初始化时模型可能尚未就绪（中文示例无缓存，runModelOrCache 会提前 return）。
		// 订阅 isFetchingModel（而非 modelSession）：modelLoader 中先 modelSession.set(session) 再
		// isFetchingModel.set(false)，若订阅 modelSession，回调触发时 isFetchingModel 仍为 true，
		// runModelOrCache 会因 $isFetchingModel || !$modelSession 提前 return。
		// 订阅 isFetchingModel 可确保回调触发时两个状态都已就绪。
		let initialFetch = true;
		const unsubscribeFetch = isFetchingModel.subscribe((fetching) => {
			if (initialFetch) {
				initialFetch = false;
				return;
			}
			if (!fetching && $modelSession) {
				runModelOrCache();
			}
		});

		let initialTemperature = true; // prevent initial redundant rendering
		const unsubscribeTemperature = temperature.subscribe((value) => {
			if (initialTemperature) {
				initialTemperature = false;
				return;
			}
			adjustTemperature({
				tokenizer,
				logits: $modelData.logits,
				temperature: value,
				sampling: $sampling
			});
		});

		let initialSampling = true; // prevent initial redundant rendering
		const unsubscribeSmapling = sampling.subscribe((value) => {
			if (initialSampling) {
				initialSampling = false;
				return;
			}
			adjustTemperature({
				tokenizer,
				logits: $modelData.logits,
				temperature: $temperature,
				sampling: value
			});
		});

		return () => {
			unsubscribeInputText();
			unsubscribeFetch();
			unsubscribeTemperature();
			unsubscribeSmapling();
		};
	};

	// visual elements
	let vizHeight = 0;
	let titleHeight = rootRem * 5;

	// 懒加载：当用户切换 blockIdx 时，按需拉取该层的注意力张量。
	// 初始推理（runModel）仅加载当前层，避免一次请求全部 28 层导致页面卡死。
	// fetchAttentionForLayer 内部有缓存检查，已存在的层会跳过。
	let lastFetchedLayer = -1;
	$: if (
		$modelSession &&
		!$isModelRunning &&
		$tokenIds?.length > 0 &&
		$blockIdx !== lastFetchedLayer
	) {
		lastFetchedLayer = $blockIdx;
		// 不 await：让 UI 继续响应，张量到达后 AttentionMatrix 会自动更新
		fetchAttentionForLayer($blockIdx);
	}

	// Req 2：注意力观察开启时主动拉取末层注意力张量。
	// runModel 默认只加载当前 blockIdx 层；computeAttentionRelevance 优先使用末层（layer_num-1）
	// 做因果归因，故需在 attentionObservation 开启且模型空闲时补齐末层张量。
	// fetchAttentionForLayer 内部有缓存检查，已存在的层会跳过，可安全重复触发。
	// Req 5 修复：runModel 会用新 outputs 替换 modelData.outputs（仅含当前 blockIdx 层），
	// 上一轮 fetchAttentionForLayer 补齐的末层张量会丢失。因此除了「层切换」之外，
	// 还需在「token 数变化」时重新拉取末层张量，避免 2 轮起末层缺失 → 注意力面板 fallback 到 blockIdx。
	let lastFetchedAttnLayer = -1;
	let lastFetchedAttnTokenCount = -1;
	$: lastLayerIdx = $modelMeta ? Math.max(0, ($modelMeta.layer_num ?? 1) - 1) : -1;
	$: if (
		$modelSession &&
		!$isModelRunning &&
		$attentionObservation &&
		$tokenIds?.length > 0 &&
		lastLayerIdx >= 0 &&
		(lastLayerIdx !== lastFetchedAttnLayer ||
			$tokenIds.length !== lastFetchedAttnTokenCount)
	) {
		lastFetchedAttnLayer = lastLayerIdx;
		lastFetchedAttnTokenCount = $tokenIds.length;
		fetchAttentionForLayer(lastLayerIdx);
	}

	const calculateVectorHeight = () => {
		const gaps = rootRem * 0.5 * ($tokens.length - 1);
		const vectorHeightVal = Math.min(
			Math.max((vizHeight - titleHeight - gaps) / $tokens.length / maxVectorScale, minVectorHeight),
			maxVectorHeight
		);
		vectorHeight.set(vectorHeightVal);
		headContentHeight.set(Math.max($tokens.length * vectorHeightVal * 3 + gaps, rootRem * 20));
	};

	$: if (vizHeight || $tokens.length) {
		calculateVectorHeight();
	}
</script>

<div
	class:active
	class="main-section h-full w-full"
	style={`--vector-height: ${$vectorHeight}px;--title-height: ${titleHeight}px;--content-height:${vizHeight - titleHeight}px;`}
>
	{#if !!$expandedBlock.id}
		<div
			class={classNames('dim', `${$expandedBlock.id || ''}`)}
			transition:fade={{ duration: 100 }}
		></div>
		<div
			class={classNames('dim-partial left', `${$expandedBlock.id || ''}`)}
			transition:fade={{ duration: 100 }}
		></div>
		<div
			class={classNames('dim-partial right', `${$expandedBlock.id || ''}`)}
			transition:fade={{ duration: 100 }}
		></div>
	{/if}
	<div class="sankey opacity-1" class:attention={$expandedBlock.id === 'attention'}>
		<Sankey />
	</div>
	<div class="nodes resize-watch">
		<div class="steps" class:expanded={!!$expandedBlock.id} bind:offsetHeight={vizHeight}>
			<Embedding className="step" />
			<!-- 修复1②：.blocks 加 resize-watch —— 长上下文使其宽度自适应增长时，
			     BlockTransition（Transformer 块虚线框）/ Sankey 连线 / WeightPopovers
			     监听 .resize-watch 重测，虚线框范围随列平移正确增大。 -->
			<div class="blocks relative resize-watch">
				<div class="block-steps main" class:initial={$blockIdx === 0}>
					<QKV className="step" />
					<Attention className="step" />
					<Mlp className="step" />
				</div>
				<div
					class="block-steps next"
					class:hide={!$isOnBlockTransition}
					class:initial={$blockIdx === 0}
				>
					<QKV className="step" />
					<Attention className="step" />
					<Mlp className="step" />
				</div>
				<div class="transition-watch" class:hide={!$isOnBlockTransition}></div>
			</div>
			<SubsequentBlocks className="step" />
			<LinearSoftmax className="step" />
		</div>
		<WeightPopovers />
		<BlockTransition />
		{#if !$isMobile}
			<Textbook showTextCard={$isTextbookOpen} />
		{/if}
	</div>
</div>

<style lang="scss">
	.main-section {
		opacity: 0;
		&.active {
			opacity: 1;
		}
	}
	.nodes {
		height: 100%;
		width: 100%;
		padding: 1rem 0 3rem 0;
		position: relative;
	}
	.steps {
		position: relative;
		width: 100%;
		height: 100%;
		position: relative;
		display: grid;
		grid-template-columns: auto 3.5fr 0.5fr 0.5fr;

		&.expanded {
			:global(.step > .title) {
				padding-bottom: 3rem;
			}
		}

		.blocks {
			position: relative;
			width: 100%;
			height: 100%;

			.block-steps {
				height: 100%;
				width: 100%;
				display: grid;
				grid-template-columns: 0.5fr 2fr 1fr;
			}
			.block-steps.main {
				// 修复1①：main 由 absolute 改常规流 —— 原绝对定位使 .blocks 的
				// min-content 恒为 0，注意力矩阵随 token 数变宽后内部网格轨道溢出
				// .blocks 宽度，直接压叠右侧「后续块 / 概率输出」列。
				// 改常规流后 .blocks 的 min-content 跟随 QKV/注意力/MLP 实际宽度增长，
				// 父级 .steps 中列（3.5fr，min-width:auto）自适应变宽，
				// 右侧组件整体向右平移，Transformer 结构完整展示不被遮挡。
				position: static;
				width: auto;
				transform-origin: 3rem center;
			}
			.block-steps.next {
				// 过渡动画叠加层：保持绝对定位（贴 .blocks 右缘）
				position: absolute;
				transform-origin: right center;
				justify-content: end;
				top: 0;
				right: 0;
				pointer-events: none;
			}

			.transition-watch {
				position: absolute;
				top: 0;
				left: 0;
				height: 100%;
				width: 100%;
				pointer-events: none;
			}

			.hide {
				display: none;
			}
			&.animate-forward {
				.block-steps,
				.transition-watch {
					animation-duration: 800ms;
					animation-timing-function: ease-in;
				}
				.block-steps.main {
					animation-name: collapse;
					&.initial {
						transform-origin: left center;
					}
				}
				.block-steps.next {
					animation-name: expand;
				}
				.transition-watch {
					animation-name: width-collapse;
				}
			}

			&.animate-backward {
				.block-steps,
				.transition-watch {
					animation-duration: 800ms;
					animation-timing-function: ease-in;
				}
				.block-steps.main {
					animation-name: expand;
					&.initial {
						transform-origin: left center;
					}
				}
				.block-steps.next {
					animation-name: collapse;
				}
				.transition-watch {
					animation-name: width-collapse;
				}
			}
		}
	}
	@keyframes width-collapse {
		0% {
			width: 100%;
		}
		100% {
			width: 0%;
		}
	}
	@keyframes expand {
		0% {
			transform: scaleX(0);
		}
		100% {
			transform: scaleX(1);
		}
	}
	@keyframes collapse {
		0% {
			transform: scaleX(1);
		}
		100% {
			transform: scaleX(0);
		}
	}

	:global(.step) {
		height: 100%;
		display: grid;
		grid-template-rows: var(--title-height) 1fr;
	}

	:global(.step > .title) {
		z-index: $COLUMN_TITLE_INDEX;
		display: flex;
		flex-direction: column;
		justify-content: end;
		grid-row: 1;
		color: theme('colors.gray.400');
		white-space: nowrap;
		padding-bottom: 2rem;
		overflow: visible;
		min-width: 0;
		transition: all 0.5s;
		cursor: default;

		&:hover {
			color: theme('colors.gray.600');
		}
	}

	:global(.step > .title.expandable) {
		cursor: pointer;
	}

	:global(.step .content) {
		grid-row: 2;
		height: fit-content;
	}

	:global(.column) {
		display: flex;
		flex-direction: column;
		gap: 0.5rem;
		position: relative;

		:global(.cell) {
			height: var(--vector-height);
			display: flex;
			gap: 1rem;
			align-items: center;
			position: relative;
		}

		:global(.subtitle) {
			position: absolute;
			top: 0;
			transform: translateY(calc(-100% - 1rem));
			text-align: center;
			font-size: 0.8rem;
			color: theme('colors.gray.400');
			width: 100%;
			z-index: $COLUMN_TITLE_INDEX;
		}
	}

	:global(.vector),
	:global(.sub-vector) {
		position: relative;
		z-index: $VECTOR_INDEX;
		width: 12px;
		height: var(--vector-height);
		flex-shrink: 0;
		justify-content: start;
	}
	:global(.cell.x1-12),
	:global(.vector.x1-12),
	:global(.sub-vector.x1-12) {
		height: calc(var(--vector-height) / 12);
	}

	:global(.cell.x3),
	:global(.vector.x3),
	:global(.sub-vector.x3) {
		height: calc(var(--vector-height) * 3);
	}
	:global(.cell.x4),
	:global(.vector.x4),
	:global(.sub-vector.x4) {
		height: calc(var(--vector-height) * 3.1);
	}

	:global(.vector.vocab),
	:global(.sub-vector.vocab) {
		height: 100%;
		width: 0;
	}

	:global(.sub-vector.head-rest) {
		flex: 1 0 0;
	}

	:global(.label) {
		font-size: 0.9rem;
		color: theme('colors.gray.700');
		z-index: $VECTOR_INDEX;
		display: inline;
		// 中文 token（如「运动员」「可视化」）比英文宽，7rem 会裁剪；
		// 放宽到 11rem 并允许换行，避免边缘被剪裁或互相遮挡。
		max-width: 11rem;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
		text-align: right;
		// Req 4：用 min-height 替代 height，line-height 用 1.3 而非 var(--vector-height)。
		// 多 token 场景向量较小时（如 20px），原 height+line-height=vector-height 会让
		// 标签文字（0.9rem≈14px）被垂直裁剪。min-height 让标签至少与向量等高但文字完整显示。
		line-height: 1.3;
		min-height: var(--vector-height);
		flex-shrink: 0;
	}
	:global(.label.float) {
		position: absolute;
		left: -0.8rem;
		transform: translateX(-100%);
	}
	:global(.label.float-right) {
		position: absolute;
		left: -0.8rem;
	}

	:global(.ellipsis) {
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
	}

	:global(.bounding) {
		position: absolute;
		box-sizing: content-box;
		top: -0.5rem;
		padding: 0.5rem 0;
		left: 0;
		height: 100%;
		border: 2px dashed theme('colors.gray.300');
		border-radius: 0.5rem;
		transition: opacity 0.5s;
		opacity: 0;
		pointer-events: none;
	}
	:global(.bounding.active) {
		opacity: 0.8;
	}

	:global(.popover) {
		z-index: $POPOVER_INDEX;
		width: max-content;
	}

	:global(.tooltip) {
		z-index: $TOOLTIP_INDEX;
		background-color: white !important;
		color: theme('colors.gray.600') !important;
		border: 1px solid theme('colors.gray.200') !important;
		padding: 0.2rem 0.5rem !important;
		font-size: 0.8rem !important;
		white-space: nowrap;
		font-weight: 300 !important;
		border-color: theme('colors.gray.200') !important;
	}
	.dim {
		position: absolute;
		top: 0;
		left: 0;
		width: 100%;
		height: 100%;
		z-index: $DIM_INDEX;
		background-color: white;
		opacity: 0.7;
		user-select: none;

		&.attention {
			z-index: 0;
		}
	}
	.dim-partial {
		user-select: none;
		z-index: $PARTIAL_DIM_INDEX;
		position: absolute;
		top: 0;
		height: 100%;

		&.right {
			right: 0;
			background: linear-gradient(90deg, rgba(255, 255, 255, 0) 0%, rgba(255, 255, 255, 1) 80%);
		}
		&.left {
			left: 0;
			background: linear-gradient(-90deg, rgba(255, 255, 255, 0) 0%, rgba(255, 255, 255, 1) 80%);
		}

		&.embedding {
			&.left {
				display: none;
			}
			&.right {
				width: 60%;
			}
		}
		&.attention {
			&.left {
				width: 20%;
			}
			&.right {
				width: 20%;
			}
		}
		&.softmax {
			&.left {
				width: 60%;
			}
			&.right {
				display: none;
			}
		}
	}
	.sankey {
		position: absolute;
		left: 0;
		top: 0;
		width: 100%;
		height: 100%;

		&.attention {
			:global(.sankey-top) {
				z-index: $EXPANDED_ATTENTION_INDEX !important;
				pointer-events: none;
			}
			// :global(.sankey-top > g) {
			// 	opacity: 0.3;
			// }
			// :global(.sankey-top > g.attention) {
			// 	opacity: 1;
			// }
		}
	}

	:global(svg g.path-group) {
		transition: opacity 0.5s;
	}
	:global(div.step > div) {
		transition: opacity 0.5s;
	}
	:global(div.step .column) {
		transition: opacity 0.5s;
	}
</style>
