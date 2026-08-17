/**
 * ONNX 模型分块下载与合并。
 *
 * Qwen3-0.6B 模型约 1.44GB，被切成 144 个 ~10MB 分块存放在 downloaded_models/model-qwen3/
 * （dev 下由 vite 中间件映射为 /model-qwen3/* 请求）。
 * 浏览器 fetch 单个大文件易超时且无法断点续传，分块下载更稳健；
 * 配合 Cache API 缓存每个分块，二次加载直接从缓存读取（hasCache=true）。
 *
 * onProgress 回调：每次完成一个分块下载/读取后调用，供 ModelLoadingOverlay
 * 显示「已加载 X / 144」分块进度。
 */

const CACHE_PREFIX = 'onnx-model-cache';
// v3: Qwen3-0.6B 模型分块缓存（与 GPT-2 的 v2 隔离，避免旧缓存干扰）
const CACHE_NAME = `${CACHE_PREFIX}-v3`;

export type FetchProgress = {
	loaded: number;
	total: number;
	hasCache: boolean;
};

async function fetchModelChunks(
	chunkUrls: string[],
	onProgress?: (loaded: number, total: number, hasCache: boolean) => void
): Promise<{ hasCache: boolean; modelBuffers: ArrayBuffer[] }> {
	await clearOldCaches();

	let hasCache = false;
	const cache = await caches.open(CACHE_NAME);
	const cachedResponses = await Promise.all(chunkUrls.map((url) => cache.match(url)));

	const total = chunkUrls.length;
	let loaded = 0;

	// 串行下载分块（并行 144 个 fetch 会被浏览器限流，且每个分块写入 cache 也需排队；
	// 串行更稳定，配合 onProgress 用户能看到进度推进）。
	const modelBuffers: ArrayBuffer[] = [];
	for (let i = 0; i < chunkUrls.length; i++) {
		const url = chunkUrls[i];
		if (!cachedResponses[i]) {
			const response = await fetch(url);
			if (!response.ok) {
				throw new Error(`Failed to fetch ${url}: ${response.status} ${response.statusText}`);
			}
			// 先克隆一份写入 cache，再读取 arrayBuffer
			cache.put(url, response.clone());
			modelBuffers.push(await response.arrayBuffer());
		} else {
			hasCache = true;
			// 命中缓存分支：cachedResponses[i] 必为 Response（上方 if 已排除 falsy）。
			// 显式取局部变量让 TS 收窄类型，避免「对象可能为未定义」(ts2532)。
			const cached = cachedResponses[i]!;
			modelBuffers.push(await cached.arrayBuffer());
		}
		loaded++;
		onProgress?.(loaded, total, hasCache);
	}

	return { hasCache, modelBuffers };
}

export async function fetchAndMergeChunks(
	urls: string[],
	onProgress?: (loaded: number, total: number, hasCache: boolean) => void
): Promise<{ hasCache: boolean; mergedArray: ArrayBuffer }> {
	const { hasCache, modelBuffers: chunks } = await fetchModelChunks(urls, onProgress);
	const totalSize = chunks.reduce((acc, chunk) => acc + chunk.byteLength, 0);
	const mergedArray = new Uint8Array(totalSize);
	let offset = 0;
	for (const chunk of chunks) {
		mergedArray.set(new Uint8Array(chunk), offset);
		offset += chunk.byteLength;
	}
	return { hasCache, mergedArray: mergedArray.buffer };
}

async function clearOldCaches(): Promise<void> {
	const cacheNames = await caches.keys();
	await Promise.all(
		cacheNames.map((name) => {
			if (name !== CACHE_NAME && name.includes(CACHE_PREFIX)) {
				console.log(`Deleting old cache: ${name}`);
				return caches.delete(name);
			}
			return Promise.resolve();
		})
	);
}
