<script lang="ts">
	import { fade, fly } from 'svelte/transition';
	import { writable } from 'svelte/store';
	import { onMount } from 'svelte';
	import { modelLoadProgress, modelMeta } from '~/store';

	// 用 writable store 管理 visible（而非 let 变量），确保 setTimeout 回调中的
	// 赋值能可靠触发重渲染。Svelte 5 legacy 模式下 let 变量在异步回调中的赋值
	// 偶发不触发更新，store.set() 则总是通知订阅者。
	const overlayVisible = writable(true);
	let hideTimer: ReturnType<typeof setTimeout> | null = null;

	$: stage = $modelLoadProgress.stage;
	$: percent = $modelLoadProgress.percent;
	$: chunksLoaded = $modelLoadProgress.chunksLoaded;
	$: chunksTotal = $modelLoadProgress.chunksTotal;
	$: errorMsg = $modelLoadProgress.error;
	$: visible = $overlayVisible;

	// 用 onMount + store 订阅管理淡出计时器（onMount 仅在客户端运行，SSR 时不执行，
	// 避免 setTimeout 在服务端报错；store.subscribe 保证捕获所有状态变更）。
	onMount(() => {
		const unsubscribe = modelLoadProgress.subscribe((progress) => {
			const s = progress.stage;
			if (s === 'ready') {
				// 加载完成 → 1.2s 后淡出
				if (!hideTimer) {
					hideTimer = setTimeout(() => {
						overlayVisible.set(false);
						hideTimer = null;
					}, 1200);
				}
			} else if (s === 'error') {
				// 出错时保持可见，清除淡出计时器
				if (hideTimer) {
					clearTimeout(hideTimer);
					hideTimer = null;
				}
				overlayVisible.set(true);
			} else if (s === 'webgpu-check' || s === 'downloading' || s === 'creating-session') {
				// 重新开始加载 → 重置 visible，让遮罩再次显示
				overlayVisible.set(true);
			}
		});

		return () => {
			unsubscribe();
			if (hideTimer) {
				clearTimeout(hideTimer);
				hideTimer = null;
			}
		};
	});

	// 阶段步骤定义。
	// Req 3 修复：标签统一为 4 字（原「下载模型分块」6 字、「初始化推理会话」7 字），
	// 4 步骤 + 3 连接线固定单行不换行、不因 emoji→✓ 切换而重排。
	const steps = [
		{ key: 'webgpu-check', label: 'WebGPU', icon: '🖥️' },
		{ key: 'downloading', label: '下载分块', icon: '📦' },
		{ key: 'creating-session', label: '创建会话', icon: '⚡' },
		{ key: 'ready', label: '就绪', icon: '✓' }
	];

	$: stageOrder = ['webgpu-check', 'downloading', 'creating-session', 'ready'];
	$: currentStepIdx = stageOrder.indexOf(stage);

	// 阶段副标题
	// Req 2：模型名/体积从 $modelMeta 动态读取（Qwen3-0.6B ↔ Qwen3-4B 切换）
	$: modelName = $modelMeta?.name ?? 'Qwen3-0.6B';
	$: sizeLabel = $modelMeta?.sizeLabel ?? '约1.44GB';
	$: stageSubtitle = (() => {
		switch (stage) {
			case 'webgpu-check':
				return '正在确认浏览器 GPU 适配器可用…';
			case 'downloading':
				return chunksTotal > 0
					? `已加载 ${chunksLoaded} / ${chunksTotal} 个分块（${sizeLabel}）`
					: '准备下载模型分块…';
			case 'creating-session':
				return '正在 WebGPU 上构建 ONNX 推理会话（约 5-15 秒）…';
			case 'ready':
				return '模型已就绪，即将进入讲解器…';
			case 'error':
				return '加载失败';
			default:
				return '';
		}
	})();
</script>

{#if visible && stage !== 'idle'}
	<div
		class="overlay"
		transition:fade={{ duration: 250 }}
		role="dialog"
		aria-modal="true"
		aria-label="{modelName} 模型加载中"
	>
		<div class="overlay-card" in:fly={{ y: 12, duration: 280 }}>
			<!-- 顶部：旋转环 + brand icon。
			     Req 3 修复：就绪/出错时隐藏紫色 brand icon —— 它与绿色 ✓ / 红色 ! 在
			     ring 中心绝对定位重叠，视觉上两图标叠在一起，只保留状态图标。 -->
			<div class="ring-wrap">
				{#if stage === 'ready'}
					<div class="ring ring-done">✓</div>
				{:else if stage === 'error'}
					<div class="ring ring-error">!</div>
				{:else}
					<div class="ring"></div>
					<div class="brand-icon" aria-hidden="true">
						<svg viewBox="0 0 24 24" width="22" height="22" fill="currentColor">
							<path
								d="M12 2L2 7v10l10 5 10-5V7L12 2zm0 2.236L19.764 8 12 11.764 4.236 8 12 4.236zM4 9.618l7 3.5v7.764l-7-3.5V9.618zm9 11.264v-7.764l7-3.5v7.764l-7 3.5z"
							/>
						</svg>
					</div>
				{/if}
			</div>

			<!-- 标题 -->
			<h2 class="title">
				{#if stage === 'ready'}
					模型已就绪
				{:else if stage === 'error'}
					模型加载失败
				{:else}
					正在加载 {modelName}
				{/if}
			</h2>
			<p class="subtitle">{stageSubtitle}</p>

			{#if stage !== 'error' && stage !== 'ready'}
				<!-- shimmer 进度条 -->
				<div class="progress-track">
					<div class="progress-fill" style="width: {percent}%"></div>
					<div class="progress-shimmer" style="width: {percent}%"></div>
				</div>
				<div class="progress-meta">
					<span class="percent">{percent}%</span>
					{#if stage === 'downloading' && chunksTotal > 0}
						<span class="chunks">{chunksLoaded} / {chunksTotal} 块</span>
					{/if}
				</div>
			{:else if stage === 'ready'}
				<div class="progress-track">
					<div class="progress-fill progress-fill-done" style="width: 100%"></div>
				</div>
				<div class="progress-meta">
					<span class="percent done">100%</span>
				</div>
			{/if}

			<!-- 4 阶段步骤指示器 -->
			{#if stage !== 'error'}
				<div class="steps">
					{#each steps as step, i}
						<div
							class="step"
							class:active={i === currentStepIdx}
							class:done={i < currentStepIdx || stage === 'ready'}
						>
							<span class="step-icon">
								{#if i < currentStepIdx || stage === 'ready'}✓{:else}{step.icon}{/if}
							</span>
							<span class="step-label">{step.label}</span>
						</div>
						{#if i < steps.length - 1}
							<div class="step-connector" class:done={i < currentStepIdx || stage === 'ready'}></div>
						{/if}
					{/each}
				</div>
			{/if}

			{#if stage === 'error'}
				<div class="error-box">
					<pre>{errorMsg}</pre>
				</div>
				<button
					class="retry-btn"
					on:click={() => window.location.reload()}
					type="button"
				>重新加载页面</button>
			{/if}

			<p class="hint">
				{modelName} {sizeLabel}，首次加载耗时取决于网速与 GPU；已缓存的分块秒级读取。
			</p>
		</div>
	</div>
{/if}

<style lang="scss">
	.overlay {
		position: fixed;
		inset: 0;
		z-index: 99999;
		display: flex;
		align-items: center;
		justify-content: center;
		background: rgba(15, 23, 42, 0.55);
		backdrop-filter: blur(4px);
		-webkit-backdrop-filter: blur(4px);
	}

	.overlay-card {
		width: min(92vw, 30rem);
		padding: 1.8rem 1.6rem 1.4rem;
		background: #fff;
		border-radius: 0.8rem;
		box-shadow: 0 20px 60px rgba(0, 0, 0, 0.25);
		text-align: center;
	}

	.ring-wrap {
		position: relative;
		width: 4.5rem;
		height: 4.5rem;
		margin: 0 auto 0.9rem;
		display: flex;
		align-items: center;
		justify-content: center;
	}
	.ring {
		position: absolute;
		inset: 0;
		border-radius: 50%;
		border: 3px solid theme('colors.purple.100');
		border-top-color: theme('colors.purple.500');
		animation: spin 1s linear infinite;
	}
	.ring-done {
		border: 3px solid theme('colors.green.500');
		animation: none;
		color: theme('colors.green.500');
		font-size: 2rem;
		font-weight: 800;
		display: flex;
		align-items: center;
		justify-content: center;
	}
	.ring-error {
		border: 3px solid theme('colors.red.500');
		animation: none;
		color: theme('colors.red.500');
		font-size: 2rem;
		font-weight: 800;
		display: flex;
		align-items: center;
		justify-content: center;
	}
	.brand-icon {
		position: relative;
		color: theme('colors.purple.500');
		display: flex;
		align-items: center;
		justify-content: center;
		z-index: 1;
	}
	@keyframes spin {
		to {
			transform: rotate(360deg);
		}
	}

	.title {
		font-size: 1.15rem;
		font-weight: 700;
		color: theme('colors.gray.800');
		margin: 0 0 0.3rem;
	}
	.subtitle {
		font-size: 0.85rem;
		color: theme('colors.gray.500');
		margin: 0 0 1.1rem;
		min-height: 1.2rem;
	}

	.progress-track {
		position: relative;
		height: 0.5rem;
		background: theme('colors.gray.100');
		border-radius: 999px;
		overflow: hidden;
		margin-bottom: 0.4rem;
	}
	.progress-fill {
		height: 100%;
		background: linear-gradient(
			90deg,
			theme('colors.blue.500'),
			theme('colors.purple.500')
		);
		border-radius: 999px;
		transition: width 0.3s ease;
	}
	.progress-fill-done {
		background: theme('colors.green.500');
	}
	.progress-shimmer {
		position: absolute;
		top: 0;
		left: 0;
		height: 100%;
		background: linear-gradient(
			90deg,
			transparent,
			rgba(255, 255, 255, 0.55),
			transparent
		);
		background-size: 200% 100%;
		animation: shimmer 1.4s linear infinite;
		border-radius: 999px;
	}
	@keyframes shimmer {
		0% {
			background-position: 200% 0;
		}
		100% {
			background-position: -200% 0;
		}
	}

	.progress-meta {
		display: flex;
		justify-content: space-between;
		align-items: center;
		font-size: 0.78rem;
		color: theme('colors.gray.500');
		margin-bottom: 1.3rem;
		font-variant-numeric: tabular-nums;
		.percent {
			font-weight: 700;
			color: theme('colors.purple.600');
			&.done {
				color: theme('colors.green.600');
			}
		}
	}

	.steps {
		display: flex;
		align-items: center;
		justify-content: center;
		gap: 0.2rem;
		margin-bottom: 1.1rem;
		// Req 3 修复：4 步骤固定单行 —— 禁止换行 + 允许整体收缩（不溢出卡片）。
		// 原 flex-wrap: wrap 在 ready 阶段图标/字重变化导致步骤跳到第二行重排。
		flex-wrap: nowrap;
		white-space: nowrap;
	}
	.step {
		display: inline-flex;
		align-items: center;
		gap: 0.3rem;
		padding: 0.2rem 0.5rem;
		border-radius: 0.35rem;
		font-size: 0.72rem;
		color: theme('colors.gray.400');
		background: theme('colors.gray.50');
		border: 1px solid theme('colors.gray.100');
		transition: color 0.2s, background 0.2s, border-color 0.2s;
		flex-shrink: 0;

		// Req 3 修复：图标定宽居中 —— emoji 与 ✓ 宽度不同，就绪时切换会让后续
		// 标签整体平移（重新排版感）。固定宽度后图标切换零位移。
		.step-icon {
			font-size: 0.75rem;
			width: 1.1em;
			display: inline-flex;
			justify-content: center;
		}

		&.active {
			color: theme('colors.purple.700');
			background: theme('colors.purple.50');
			border-color: theme('colors.purple.200');
			font-weight: 600;
		}
		&.done {
			color: theme('colors.green.600');
			background: theme('colors.green.50');
			border-color: theme('colors.green.200');
		}
	}
	.step-connector {
		width: 0.5rem;
		height: 1px;
		flex-shrink: 0;
		background: theme('colors.gray.200');
		&.done {
			background: theme('colors.green.300');
		}
	}

	.error-box {
		background: theme('colors.red.50');
		border: 1px solid theme('colors.red.200');
		border-radius: 0.4rem;
		padding: 0.6rem 0.7rem;
		margin-bottom: 0.9rem;
		text-align: left;
		pre {
			margin: 0;
			white-space: pre-wrap;
			word-break: break-word;
			font-size: 0.75rem;
			color: theme('colors.red.700');
			font-family: 'JetBrains Mono', Consolas, monospace;
		}
	}
	.retry-btn {
		display: inline-block;
		padding: 0.4rem 1.1rem;
		font-size: 0.85rem;
		font-weight: 600;
		color: #fff;
		background: theme('colors.purple.500');
		border: none;
		border-radius: 0.35rem;
		cursor: pointer;
		margin-bottom: 0.6rem;
		&:hover {
			background: theme('colors.purple.600');
		}
	}

	.hint {
		font-size: 0.72rem;
		color: theme('colors.gray.400');
		margin: 0.6rem 0 0;
		line-height: 1.4;
	}
</style>
