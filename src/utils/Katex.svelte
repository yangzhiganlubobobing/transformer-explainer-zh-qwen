<script>
	import katex from 'katex';
	// 从 npm 包引入 CSS，保证 CSS 与 JS 版本一致（package.json 中 katex@0.16.10）。
	// 之前用 CDN 锁定 0.12.0 的 CSS，与 0.16.10 的 JS 不匹配会导致字体/间距渲染异常。
	import 'katex/dist/katex.min.css';

	export let math;
	export let displayMode = false;
	export let style = '';

	// 关键修复：options 必须是响应式的（$:），否则 displayMode/style 变更后
	// katex.renderToString 仍用旧 options → 公式不随 displayMode 切换更新。
	// 同时：style 仅在非空时传入（空字符串 '' 不是 KaTeX 合法 style 值，
	// displayMode/text/script/scriptscript 才是），避免潜在解析异常。
	// math 为 undefined/null 时回退到空串，防止 renderToString 抛 JS 错误
	// （throwOnError:false 只捕获 LaTeX 语法错误，不捕获 undefined 入参）。
	$: options = {
		displayMode,
		throwOnError: false,
		...(style ? { style } : {})
	};
	$: katexString = katex.renderToString(math ?? '', options);
</script>

{@html katexString}
