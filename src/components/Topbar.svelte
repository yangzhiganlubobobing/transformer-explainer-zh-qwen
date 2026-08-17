<script lang="ts">
	import { onMount } from 'svelte';
	import { fade } from 'svelte/transition';
	import { page } from '$app/stores';
	import { base } from '$app/paths';
	import InputForm from '~/components/InputForm.svelte';
	import { ga } from '~/utils/event';
	import Sampling from '~/components/Sampling.svelte';
	import {
		attentionObservation,
		selectedModel,
		isModelRunning,
		blockIdx,
		blockIdxTemp
	} from '~/store';
	import { releaseModel, loadModel } from '~/utils/modelLoader';
	import { get } from 'svelte/store';

	export let isActive: boolean;

	// Check if current page is about page
	$: isAboutPage = ($page.url.pathname as string) === '/about';

	// Req 2：切换注意力观察开关（放大镜图标）
	const toggleAttentionObservation = () => {
		attentionObservation.update((v) => !v);
	};

	// Req 2：模型切换（Qwen3-0.6B / Qwen3-4B，同一套前端渲染）。
	// 切换流程：releaseModel 释放旧会话显存并重置 sessionPromise → selectedModel
	// 驱动 modelMeta（层数/头数/维度/分块目录）→ loadModel 按新元数据下载分块。
	// 前端组件全部由 $modelMeta 驱动（注意力头数、层数导航等），切换后自动适配，
	// 无需另一套渲染代码。Qwen3 全系共享同一 tokenizer，无需重新加载分词器。
	// Req 3：原生 select 太丑且无展开提示 —— 换成自定义下拉菜单（badge 按钮 + ▾ + 项卡片）。
	const modelOptions = [
		{
			value: 'qwen3-0.6b',
			label: 'Qwen3-0.6B',
			meta: '28层 · 16头 · 1.44GB',
			ready: true
		},
		{
			value: 'qwen3-4b',
			label: 'Qwen3-4B',
			meta: '36层 · 32头 · 约8.1GB(fp16)',
			ready: false,
			hint: '首次使用：python src/utils/model/setup_qwen3_4b.py'
		}
	];
	// 修复0c：4B 就绪状态运行时检测 —— static/model-qwen3-4b/chunks.json 可访问即视为
	// 已配置（setup_qwen3_4b.py 产出）。就绪后隐藏「首次使用」提示行，避免下载完成后
	// 仍显示误导性 hint / ready:false（切换本身由修复0a 的 $store 订阅保证生效：
	// 头数 16→32、层数 28→36 即 4B 已加载的证据，与 config.json 一致）。
	let qwen4bReady = false;
	onMount(async () => {
		try {
			const res = await fetch(`${base}/model-qwen3-4b/chunks.json`, { method: 'GET' });
			qwen4bReady = res.ok;
		} catch {
			qwen4bReady = false;
		}
	});
	let modelMenuOpen = false;
	let modelMenuBtn: HTMLElement;
	const toggleModelMenu = () => {
		modelMenuOpen = !modelMenuOpen;
	};
	const closeModelMenu = () => {
		modelMenuOpen = false;
	};
	const onModelMenuKeydown = (e: KeyboardEvent) => {
		if (e.key === 'Escape') {
			e.preventDefault();
			modelMenuOpen = false;
			modelMenuBtn?.focus();
		}
	};
	// 修复0a：必须用 $store 自动订阅写法 —— 原先 get(selectedModel) 在 $: 里
	// 不构成响应式依赖，切换模型后徽章/菜单高亮永远停留在初始值（模型实际已
	// 切换成功：头数/层数随 $modelMeta 生效），仅 UI 不刷新。
	$: currentModel = $selectedModel;
	$: currentOption = modelOptions.find((o) => o.value === currentModel) ?? modelOptions[0];

	const onSwitchModel = (value: string) => {
		modelMenuOpen = false;
		if (value === get(selectedModel)) return;
		if (get(isModelRunning)) return; // 生成中禁止切换，避免与会话释放竞态
		selectedModel.set(value);
		// 层数变化（4B 36层 ↔ 0.6B 28层）时回到第 0 层，避免 blockIdx 越界
		blockIdx.set(0);
		blockIdxTemp.set(0);
		releaseModel(); // 释放旧会话 GPU 显存 + 重置加载单例
		loadModel().catch(() => {
			// 错误已通过 modelLoadProgress(error) 在加载遮罩中展示，此处吞掉未处理拒绝
		});
	};
</script>

<div class="top-bar flex w-full items-center gap-3 px-6 py-2 pb-3" class:active={isActive}>
		<div class="logo text-bold text-gray-700" data-click="logo">
			Transformer<span class="small"> 讲解器</span>
		</div>
		<!-- 当前使用的模型切换器（Req 2：Qwen3-0.6B / Qwen3-4B 同一套前端渲染）。
	     Req 3：自定义下拉菜单 —— 徽章按钮带 ▾ 展开提示，菜单项含架构/体积信息，
	     4B 附「一键配置脚本」提示行；点外部/Esc 关闭。 -->
	<span class="model-switcher">
		<button
			type="button"
			class="model-badge model-btn"
			bind:this={modelMenuBtn}
			on:click={toggleModelMenu}
			disabled={$isModelRunning}
			aria-haspopup="listbox"
			aria-expanded={modelMenuOpen}
			aria-label={`选择模型（当前 ${currentOption.label}）`}
			title={`当前模型：${currentOption.label} · ${currentOption.meta} · 8键值头(GQA)`}
			data-click="model-select"
		>
			<svg class="model-badge-icon" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true">
				<path d="M12 2L2 7v10l10 5 10-5V7L12 2zm0 2.236L19.764 8 12 11.764 4.236 8 12 4.236zM4 9.618l7 3.5v7.764l-7-3.5V9.618zm9 11.264v-7.764l7-3.5v7.764l-7 3.5z"/>
			</svg>
			{currentOption.label}
			<svg class="model-caret" class:open={modelMenuOpen} viewBox="0 0 12 12" width="10" height="10" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
				<path d="M2.5 4.5 L6 8 L9.5 4.5" />
			</svg>
		</button>
		{#if modelMenuOpen}
			<div class="model-menu-backdrop" on:click={closeModelMenu} on:keydown={onModelMenuKeydown} role="presentation"></div>
			<div class="model-menu" role="listbox" aria-label="模型列表" on:keydown={onModelMenuKeydown}>
				<div class="model-menu-title">选择模型</div>
				{#each modelOptions as opt (opt.value)}
					<button
						type="button"
						class="model-item"
						class:active={opt.value === currentModel}
						role="option"
						aria-selected={opt.value === currentModel}
						on:click={() => onSwitchModel(opt.value)}
					>
						<span class="model-item-check">{#if opt.value === currentModel}<svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M2.5 8.5 L6 12 L13.5 4"/></svg>{/if}</span>
						<span class="model-item-body">
							<span class="model-item-name">{opt.label}</span>
							<span class="model-item-meta">{opt.meta}</span>
							{#if opt.value === 'qwen3-4b' && !qwen4bReady && opt.hint}
								<span class="model-item-hint">{opt.hint}</span>
							{:else if opt.value === 'qwen3-4b' && qwen4bReady}
								<span class="model-item-hint ready">已就绪（分块文件检测通过）</span>
							{/if}
						</span>
					</button>
				{/each}
				<div class="model-menu-foot">Qwen3 全系共享分词器；切换即释放旧会话并按新元数据加载</div>
			</div>
		{/if}
	</span>
		<!-- 上下文关系 / 文本自身信息 开关（放大镜图标，紧邻 Qwen 徽章右侧）。
			开启后展示 token 信息量着色 + 上下文归因连线，充分利用演示过程中已计算的张量。 -->
		<button
			type="button"
			class="attn-observe-btn"
			class:active={$attentionObservation}
			on:click={toggleAttentionObservation}
			title="上下文关系 / 文本自身信息：开启后展示 token 信息量着色 + 归因连线（点击词元查看上下文归因）"
			aria-label="切换上下文关系 / 文本自身信息面板"
			aria-pressed={$attentionObservation}
			data-click="attn-observe-btn"
		>
			<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
				<circle cx="11" cy="11" r="7" />
				<line x1="16.5" y1="16.5" x2="21" y2="21" />
				<!-- Req 6：镜片中央改为五角星，撑满放大镜镜片（外径 6.5 ≈ 镜片半径 7）。
				     原星形仅占镜片约 40%，过小不显眼；按 InfoLens 风格放大到接近镜片边缘。 -->
				<path
					d="M 11 4.5 L 12.91 8.37 L 17.18 8.99 L 14.09 12.00 L 14.82 16.26 L 11 14.25 L 7.18 16.26 L 7.91 12.00 L 4.82 8.99 L 9.09 8.37 Z"
					fill="currentColor"
					stroke="none"
				/>
			</svg>
		</button>
		<div class="inputs flex grow items-center">
			<div class="input-wrapper w-full" class:active={isActive}>
				{#if !isAboutPage}
					<InputForm />
				{/if}
			</div>
		</div>
		<div class="icons flex items-center gap-3">
		<!-- arxiv -->
		<a
			href="https://dl.acm.org/doi/pdf/10.1145/3772318.3791725"
			target="_blank"
			data-click="pdf-btn"
		>
			<svg
				class="h-6 w-6 text-gray-800 dark:text-white"
				aria-hidden="true"
				xmlns="http://www.w3.org/2000/svg"
				width="24"
				height="24"
				fill="currentColor"
				viewBox="0 0 24 24"
			>
				<path
					fill-rule="evenodd"
					d="M9 2.221V7H4.221a2 2 0 0 1 .365-.5L8.5 2.586A2 2 0 0 1 9 2.22ZM11 2v5a2 2 0 0 1-2 2H4a2 2 0 0 0-2 2v7a2 2 0 0 0 2 2 2 2 0 0 0 2 2h12a2 2 0 0 0 2-2 2 2 0 0 0 2-2v-7a2 2 0 0 0-2-2V4a2 2 0 0 0-2-2h-7Zm-6 9a1 1 0 0 0-1 1v5a1 1 0 1 0 2 0v-1h.5a2.5 2.5 0 0 0 0-5H5Zm1.5 3H6v-1h.5a.5.5 0 0 1 0 1Zm4.5-3a1 1 0 0 0-1 1v5a1 1 0 0 0 1 1h1.376A2.626 2.626 0 0 0 15 15.375v-1.75A2.626 2.626 0 0 0 12.375 11H11Zm1 5v-3h.375a.626.626 0 0 1 .625.626v1.748a.625.625 0 0 1-.626.626H12Zm5-5a1 1 0 0 0-1 1v5a1 1 0 1 0 2 0v-1h1a1 1 0 1 0 0-2h-1v-1h1a1 1 0 1 0 0-2h-2Z"
					clip-rule="evenodd"
				/>
			</svg>
		</a>
		<!-- video -->
		<a href="https://www.youtube.com/watch?v=ECR4oAwocjs" target="_blank" data-click="ytb-btn">
			<svg
				class="h-6 w-6 text-gray-800 dark:text-white"
				aria-hidden="true"
				xmlns="http://www.w3.org/2000/svg"
				width="24"
				height="24"
				fill="currentColor"
				viewBox="0 0 24 24"
			>
				<path
					fill-rule="evenodd"
					d="M21.7 8.037a4.26 4.26 0 0 0-.789-1.964 2.84 2.84 0 0 0-1.984-.839c-2.767-.2-6.926-.2-6.926-.2s-4.157 0-6.928.2a2.836 2.836 0 0 0-1.983.839 4.225 4.225 0 0 0-.79 1.965 30.146 30.146 0 0 0-.2 3.206v1.5a30.12 30.12 0 0 0 .2 3.206c.094.712.364 1.39.784 1.972.604.536 1.38.837 2.187.848 1.583.151 6.731.2 6.731.2s4.161 0 6.928-.2a2.844 2.844 0 0 0 1.985-.84 4.27 4.27 0 0 0 .787-1.965 30.12 30.12 0 0 0 .2-3.206v-1.516a30.672 30.672 0 0 0-.202-3.206Zm-11.692 6.554v-5.62l5.4 2.819-5.4 2.801Z"
					clip-rule="evenodd"
				/>
			</svg>
		</a>
		<!-- repo -->
		<a
			href="https://github.com/poloclub/transformer-explainer"
			target="_blank"
			data-click="github_btn"
		>
			<svg
				class="h-6 w-6 text-gray-800 dark:text-white"
				aria-hidden="true"
				xmlns="http://www.w3.org/2000/svg"
				width="24"
				height="24"
				fill="currentColor"
				viewBox="0 0 24 24"
			>
				<path
					fill-rule="evenodd"
					d="M12.006 2a9.847 9.847 0 0 0-6.484 2.44 10.32 10.32 0 0 0-3.393 6.17 10.48 10.48 0 0 0 1.317 6.955 10.045 10.045 0 0 0 5.4 4.418c.504.095.683-.223.683-.494 0-.245-.01-1.052-.014-1.908-2.78.62-3.366-1.21-3.366-1.21a2.711 2.711 0 0 0-1.11-1.5c-.907-.637.07-.621.07-.621.317.044.62.163.885.346.266.183.487.426.647.71.135.253.318.476.538.655a2.079 2.079 0 0 0 2.37.196c.045-.52.27-1.006.635-1.37-2.219-.259-4.554-1.138-4.554-5.07a4.022 4.022 0 0 1 1.031-2.75 3.77 3.77 0 0 1 .096-2.713s.839-.275 2.749 1.05a9.26 9.26 0 0 1 5.004 0c1.906-1.325 2.74-1.05 2.74-1.05.37.858.406 1.828.101 2.713a4.017 4.017 0 0 1 1.029 2.75c0 3.939-2.339 4.805-4.564 5.058a2.471 2.471 0 0 1 .679 1.897c0 1.372-.012 2.477-.012 2.814 0 .272.18.592.687.492a10.05 10.05 0 0 0 5.388-4.421 10.473 10.473 0 0 0 1.313-6.948 10.32 10.32 0 0 0-3.39-6.165A9.847 9.847 0 0 0 12.007 2Z"
					clip-rule="evenodd"
				/>
			</svg>
		</a>
	</div>
</div>

<style lang="scss">
	.top-bar {
		background: linear-gradient(to bottom, rgba(255, 255, 255, 1) 60%, rgba(255, 255, 255, 0) 100%);
		// Req 4：统一 QWEN 徽章与右侧五角星按钮的高度基准。
		// 定义在 .top-bar（公共父级）上，兄弟节点 .attn-observe-btn 才能继承
		// （原先定义在 .model-switcher 上，兄弟节点取不到，只靠 fallback 兜底）。
		--model-btn-h: 1.7rem;
		.input-wrapper {
			&.active {
				opacity: 1;
				pointer-events: initial;
			}
			opacity: 0;
			transition: opacity 0.2s;
			pointer-events: none;
		}
		.logo {
			flex-shrink: 0;
			white-space: nowrap;
			font-family: 'Jersey 10', sans-serif;

			font-optical-sizing: auto;
			font-style: normal;

			font-size: 1.5rem;
			// color: theme('colors.blue.800');

			background: linear-gradient(
				to right,
				theme('colors.blue.500') 0%,
				theme('colors.purple.500') 60%
			);
			-webkit-background-clip: text;
			-webkit-text-fill-color: transparent;

			.small {
				font-size: 1.2rem;
				margin-left: 0.15rem;
			}
		}
		/* Req 2：注意力观察开关（放大镜图标，紧邻 Qwen 徽章右侧） */
		.attn-observe-btn {
			flex-shrink: 0;
			display: inline-flex;
			align-items: center;
			justify-content: center;
			// Req 4：与左侧 QWEN 徽章同高（--model-btn-h）的正方形
			width: var(--model-btn-h, 1.7rem);
			height: var(--model-btn-h, 1.7rem);
			aspect-ratio: 1;
			padding: 0;
			border-radius: 0.4rem;
			border: 1px solid theme('colors.gray.300');
			background: #fff;
			color: theme('colors.gray.600');
			cursor: pointer;
			transition: all 0.15s;
			&:hover {
				border-color: theme('colors.purple.400');
				color: theme('colors.purple.600');
				background: theme('colors.purple.50');
			}
			&.active {
				border-color: theme('colors.purple.500');
				color: #fff;
				background: linear-gradient(135deg, theme('colors.purple.500'), theme('colors.indigo.500'));
				box-shadow: 0 1px 4px rgba(124, 58, 237, 0.4);
			}
		}
		/* 当前模型标记：醒目的蓝色徽章，紧邻 logo，让用户一眼看到正在运行的是哪个模型。
	   Req 2/3：徽章即下拉按钮（带 ▾ 展开提示），菜单项含架构/体积/配置脚本提示。 */
	.model-switcher {
		position: relative;
		flex-shrink: 0;
		display: inline-flex;
	}
	.model-badge.model-btn {
		display: inline-flex;
		align-items: center;
		gap: 0.3rem;
		font-size: 0.78rem;
		font-weight: 700;
		padding: 0.28rem 0.55rem;
		min-height: var(--model-btn-h, 1.7rem);
		border-radius: 0.4rem;
		color: theme('colors.blue.700');
		background: linear-gradient(135deg, theme('colors.blue.50'), theme('colors.indigo.50'));
		border: 1px solid theme('colors.blue.200');
		font-family: 'JetBrains Mono', 'Consolas', monospace;
		letter-spacing: 0.2px;
		cursor: pointer;
		user-select: none;
		transition: border-color 0.15s, box-shadow 0.15s;
		&:hover:not(:disabled) {
			border-color: theme('colors.blue.400');
			box-shadow: 0 1px 4px rgb(59 130 246 / 0.18);
		}
		&:focus-visible {
			outline: 2px solid theme('colors.blue.300');
			outline-offset: 1px;
		}
		&:disabled {
			cursor: not-allowed;
			opacity: 0.6;
		}
		.model-badge-icon {
			color: theme('colors.blue.500');
			flex-shrink: 0;
		}
		.model-caret {
			color: theme('colors.blue.500');
			flex-shrink: 0;
			transition: transform 0.15s ease;
			&.open {
				transform: rotate(180deg);
			}
		}
	}
	.model-menu-backdrop {
		position: fixed;
		inset: 0;
		z-index: 60;
	}
	.model-menu {
		position: absolute;
		top: calc(100% + 6px);
		left: 0;
		z-index: 61;
		min-width: 17rem;
		background: #fff;
		border: 1px solid theme('colors.gray.200');
		border-radius: 0.6rem;
		box-shadow: 0 8px 28px rgb(15 23 42 / 0.14);
		padding: 0.35rem;
		animation: modelMenuIn 0.12s ease-out;
	}
	@keyframes modelMenuIn {
		from {
			opacity: 0;
			transform: translateY(-4px);
		}
		to {
			opacity: 1;
			transform: translateY(0);
		}
	}
	.model-menu-title {
		font-size: 0.68rem;
		color: theme('colors.gray.400');
		padding: 0.25rem 0.55rem 0.35rem;
		border-bottom: 1px solid theme('colors.gray.100');
		margin-bottom: 0.3rem;
	}
	.model-item {
		display: flex;
		align-items: flex-start;
		gap: 0.45rem;
		width: 100%;
		text-align: left;
		background: transparent;
		border: none;
		border-radius: 0.45rem;
		padding: 0.45rem 0.55rem;
		cursor: pointer;
		font-family: inherit;
		transition: background 0.12s;
		&:hover {
			background: theme('colors.blue.50');
		}
		&.active {
			background: theme('colors.indigo.50');
		}
		.model-item-check {
			width: 14px;
			flex-shrink: 0;
			padding-top: 2px;
			color: theme('colors.indigo.600');
		}
		.model-item-body {
			display: flex;
			flex-direction: column;
			gap: 2px;
		}
		.model-item-name {
			font-family: 'JetBrains Mono', 'Consolas', monospace;
			font-size: 0.8rem;
			font-weight: 700;
			color: theme('colors.gray.800');
		}
		.model-item-meta {
			font-size: 0.68rem;
			color: theme('colors.gray.500');
		}
		.model-item-hint {
			font-size: 0.65rem;
			color: theme('colors.amber.600');
			background: theme('colors.amber.50');
			border-radius: 0.3rem;
			padding: 1px 5px;
			width: fit-content;
			font-family: 'JetBrains Mono', 'Consolas', monospace;

			&.ready {
				color: theme('colors.emerald.600');
				background: theme('colors.emerald.50');
			}
		}
	}
	.model-menu-foot {
		font-size: 0.64rem;
		color: theme('colors.gray.400');
		padding: 0.35rem 0.55rem 0.2rem;
		border-top: 1px solid theme('colors.gray.100');
		margin-top: 0.3rem;
	}
		.icons {
			flex-shrink: 0;
			svg {
				fill: theme('colors.gray.600');
			}
		}
	}
</style>
