<script lang="ts">
	import '~/styles/app.css';
	import '~/styles/global.scss';
	import Topbar from '~/components/Topbar.svelte';
	import ModelLoadingOverlay from '~/components/ModelLoadingOverlay.svelte';
	import { isLoaded, predictedColor, rootRem, userId, tokens } from '~/store';
	import Article from '~/components/article/Article.svelte';
	import { onMount, afterUpdate } from 'svelte';
	import { Spinner } from 'flowbite-svelte';
	import Alert from '~/components/Alert.svelte';
	import GTM from '~/utils/gtm.svelte';
	import { page } from '$app/stores';
	import { releaseModel } from '~/utils/modelLoader';

	let topBarHeight = 0;
	let scrollLeft = 0;

	let minScreenWidth = 1300;
	let minColumWidth = Math.floor(minScreenWidth / 24) - rootRem * 2;

	let intersectionObserver: IntersectionObserver;
	let tobBarActive = false;
	let target: HTMLElement;

	// Req 4：流式布局溢出补偿。main 用 overflow:visible 让超出视口的演示内容可见，
	// 但溢出部分会与下方 Article 重叠。用一个 .overflow-spacer 占位 div（高度 = 溢出量）
	// 把 Article 推到溢出内容之下，实现「自适应完整向下展示 Transformer 网络板块」。
	let contentOverflow = 0;

	// InfoLens 等内容页不需要 1300px 最小宽度，也不应被 overflow:hidden 裁剪
	$: isContentPage = $page.url.pathname.startsWith('/infolens');

	function measureOverflow() {
		// SSR 守卫：Node.js 无 requestAnimationFrame
		if (typeof window === 'undefined') return;
		if (typeof requestAnimationFrame !== 'undefined') {
			requestAnimationFrame(() => {
				if (!target) return;
				const sh = target.scrollHeight;
				const ch = target.clientHeight;
				contentOverflow = sh > ch ? sh - ch : 0;
			});
		}
	}

	// token 条变化时（生成/编辑）重新测量溢出
	$: if (target && $tokens) {
		measureOverflow();
	}
	afterUpdate(() => {
		measureOverflow();
	});

	onMount(() => {
		isLoaded.set(true);

		const userIdParam = $page.url.searchParams.get('userId');

		if (userIdParam) {
			userId.set(userIdParam);
			(window as any).dataLayer?.push({
				event: 'user_identified',
				user_id: userIdParam,
				timestamp: new Date().toISOString()
			});
		}

		intersectionObserver = new IntersectionObserver(handleIntersection, {
			root: null,
			rootMargin: '0px',
			threshold: 0.2
		});

		if (target) {
			intersectionObserver.observe(target);
		}
		window.addEventListener('scroll', handleMobileScrollX);
		window.addEventListener('resize', measureOverflow);

		// Req 0：页面真正卸载时（刷新/关闭标签页/导航到外部）释放 GPU 显存，
		// 避免 WebGPU 缓冲区残留导致下次启动 OOM。
		// 注意：beforeunload 不会在 SvelteKit 客户端内部导航时触发，
		// 因此 / → /about → / 的切换不会重载模型（modelLoader 是单例）。
		const onBeforeUnload = () => {
			releaseModel();
		};
		window.addEventListener('beforeunload', onBeforeUnload);

		return () => {
			intersectionObserver.disconnect();
			window.removeEventListener('scroll', handleMobileScrollX);
			window.removeEventListener('resize', measureOverflow);
			window.removeEventListener('beforeunload', onBeforeUnload);
		};
	});

	function handleIntersection(entries: any[]) {
		entries.forEach((entry: any) => {
			if (entry.isIntersecting) {
				tobBarActive = true;
			} else {
				tobBarActive = false;
			}
		});
	}

	const handleMobileScrollX = () => {
		scrollLeft = window.scrollX || document.documentElement.scrollLeft;
	};
</script>

<GTM />
<ModelLoadingOverlay />
<div
	id="app"
	class:content-page={isContentPage}
	style={`--min-screen-width:${minScreenWidth}px;--min-column-width:${minColumWidth}px;--predicted-color:${predictedColor};`}
>
	<div id="landing" class:content-page={isContentPage}>
		<header bind:offsetHeight={topBarHeight} style="transform: translateX({-1 * scrollLeft}px);">
			<Topbar isActive={tobBarActive} />
		</header>
		<main id="main" class:content-page={isContentPage} style={`padding-top:${topBarHeight}px;--topbar-height:${topBarHeight}px`} bind:this={target}>
			{#if $isLoaded}
				<slot />
			{:else}
				<div class="flex h-full w-full items-center justify-center"><Spinner color="purple" /></div>
			{/if}
		</main>
	</div>
	<!-- Req 4：溢出补偿占位，把 Article 推到 main 溢出内容之下 -->
	{#if contentOverflow > 0 && !isContentPage}
		<div class="overflow-spacer" style={`height:${contentOverflow}px;`}></div>
	{/if}
	<div class="article h-auto w-full">
		<Article></Article>
	</div>
</div>

<!-- <div class="alert">
	<Alert />
</div> -->

<style lang="scss">
	.alert {
		position: fixed;
		bottom: 1rem;
		left: 1rem;
		z-index: 9999;
	}

	#app {
		// Req 4：用 min-height 而非 height:100vh，让 #app 可向下生长，
		// Article 板块才能在演示板块下方流式排列（不被视口高度卡死）。
		min-height: 100vh;
		min-width: 900px;

		// 内容页（如 InfoLens）不需要固定视口高度，允许整页滚动
		&.content-page {
			min-height: 100vh;
		}
	}

	#landing {
		// Req 4：显式 100vh（非 100%）。#app 改 min-height 后，height:100% 会退化为 auto，
		// 导致 main 的 height:95% 失去参照。100vh 让 #landing 固定一屏，main 在其中布局。
		height: 100vh;
		width: 100%;
		min-width: var(--min-screen-width);

		// 内容页取消 1300px 最小宽度约束，避免横向滚动条
		&.content-page {
			min-width: 0;
			height: auto;
		}
	}

	header {
		min-width: var(--min-screen-width);
		width: 100%;
		position: fixed;
		z-index: $TOP_BAR_INDEX;
	}
	main {
		position: relative;
		height: 95%;
		width: 100%;
		display: flex;
		justify-content: start;
		// Req 4：overflow:visible（非 hidden）。CSS overflow 不影响父元素高度，
		// 超出视口的演示内容可见不被裁剪；溢出量由 .overflow-spacer 占位补偿，
		// 把 Article 推到溢出内容之下。水平方向也可见，不出现横向滚动条。
		overflow: visible;

		// 内容页需要纵向滚动以展示全部内容（避免下部被裁剪）
		&.content-page {
			display: block;
			height: auto;
			min-height: calc(100vh - var(--topbar-height, 60px));
			overflow: visible;
		}
	}
	// Req 4：溢出补偿占位（透明，仅占高度）
	.overflow-spacer {
		width: 100%;
		flex-shrink: 0;
	}
	.article {
		padding-top: 2rem;
	}
</style>
