/**
 * 模型加载工具：把 +page.svelte 中的 tokenizer 初始化与 ONNX 分块加载逻辑抽出，
 * 供主页与 /infolens 页复用，避免重复下载模型（共享 store 中的 modelSession）。
 *
 * 关键：必须从 'onnxruntime-web/webgpu' 导入，该子路径包含 JSEP 构建的 WASM
 * (ort-wasm-simd-threaded.jsep.wasm)，才能启用 WebGPU 执行提供程序。
 * 默认的 'onnxruntime-web' 仅包含 WASM EP，无法加载 1.44GB 的 Qwen3-0.6B 模型
 * (WASM 32 位堆 ~2GB 上限不足以容纳模型 + 运行时开销，会触发 Aborted())。
 */
import * as ort from 'onnxruntime-web/webgpu';
import { AutoTokenizer, env, PreTrainedTokenizer } from '@xenova/transformers';
import { base } from '$app/paths';
import { modelSession, modelMeta, isFetchingModel, modelLoadProgress, userId } from '~/store';
import { get } from 'svelte/store';
import { fetchAndMergeChunks } from './fetchChunks';

// ONNX Runtime wasm 路径：JSEP 构建的 WASM 文件需从 CDN 加载
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.0/dist/';
ort.env.logLevel = 'warning';

/**
 * 异步检测 WebGPU 是否真正可用。
 * 仅检查 navigator.gpu 存在不够 —— 必须确认 requestAdapter() 能返回有效适配器，
 * 否则可能因驱动问题或无 GPU 硬件导致 WebGPU EP 初始化时才失败（错误信息含糊）。
 */
async function checkWebGPUAvailable(): Promise<{ available: boolean; reason?: string }> {
	if (typeof navigator === 'undefined') {
		return { available: false, reason: '非浏览器环境' };
	}
	if (!(navigator as any).gpu) {
		return {
			available: false,
			reason: '浏览器不支持 WebGPU（需 Chrome/Edge 113+，Firefox 需手动开启 flag）'
		};
	}
	try {
		const adapter = await (navigator as any).gpu.requestAdapter();
		if (!adapter) {
			return {
				available: false,
				reason: 'WebGPU 适配器请求返回空（GPU 驱动不可用或硬件不支持）'
			};
		}
		return { available: true };
	} catch (e: any) {
		return { available: false, reason: `WebGPU 适配器请求异常: ${e?.message ?? e}` };
	}
}

// 从本地静态资源加载 tokenizer，避免运行时依赖 HuggingFace 网络
env.allowLocalModels = true;
env.allowRemoteModels = false;
env.localModelPath = `${base}/models/`;
// 禁用浏览器缓存：避免使用修复 merges 格式之前从远程加载并缓存的旧 tokenizer.json
// （旧缓存中 merges 为字符对列表，会导致 "x.split is not a function"）。
// tokenizer 仅 5MB，从 localhost 加载耗时可忽略。
env.useBrowserCache = false;

// tokenizer 单例（避免重复加载）
let tokenizerPromise: Promise<PreTrainedTokenizer> | null = null;

/** 加载 Qwen3-0.6B tokenizer（单例，多次调用复用同一实例）。 */
export const getTokenizer = (): Promise<PreTrainedTokenizer> => {
	if (!tokenizerPromise) {
		tokenizerPromise = AutoTokenizer.from_pretrained('Xenova/qwen3-0.6b');
	}
	return tokenizerPromise;
};

// ---------- 首次加载自动下载：服务端模型分块准备 ----------
// 当本地 downloaded_models/ 缺少分块，vite 中间件会尝试懒下载；若失败
// （远程未托管 / 404 / 网络问题），会返回结构化 503 MODEL_CHUNK_NOT_AVAILABLE。
// 此时前端改调用 /api/model/prepare 触发服务端后台批量下载，轮询
// /api/model/status 直到 stage=ready，再重试 fetchAndMergeChunks。
// 整个过程通过 modelLoadProgress 持续推送「服务器端准备中 X/Y 块」进度，
// 无需用户手动退出页面运行 Python 脚本。

type ServerModelStatus = {
	dir: string;
	stage: 'idle' | 'downloading' | 'ready' | 'error';
	downloaded: number;
	total: number;
	currentIndex: number;
	currentFile: string;
	currentBytes: number;
	currentBytesTotal: number;
	message?: string;
	lastError?: string;
	readyCount?: number;
};

let _prepareInFlight: Promise<void> | null = null;

function shouldTriggerServerPrepare(msg: string): boolean {
	// vite 中间件返回 MODEL_CHUNK_NOT_AVAILABLE 或单块懒下载失败（body 里带错误码）
	if (msg.includes('MODEL_CHUNK_NOT_AVAILABLE')) return true;
	// 裸 fetch 404 且是模型分块文件（.partN）的情况（兼容中间件旧 404 路径）
	if (/404\b/.test(msg) && /\.part\d+\b/.test(msg)) return true;
	// 明确 HTTP 503（结构化 JSON 错误在抛错前已被转换为字符串）
	if (/503\b/.test(msg)) return true;
	return false;
}

async function serverPrepareAndPoll(
	chunkDir: string,
	chunkTotal: number
): Promise<void> {
	if (_prepareInFlight) return _prepareInFlight;
	_prepareInFlight = (async () => {
		// 1) 触发后台批量下载（并发 6）
		const concurrency = 6;
		const prepUrl = `${base}/api/model/prepare?dir=${encodeURIComponent(
			chunkDir
		)}&concurrency=${concurrency}`;
		const prepRes = await fetch(prepUrl, { cache: 'no-store' });
		if (!prepRes.ok && prepRes.status !== 202) {
			throw new Error(
				`调用 /api/model/prepare 失败：${prepRes.status} ${prepRes.statusText}`
			);
		}

		// 2) 轮询 status（每 1.5s），直到 ready / error / 2h 超时
		const startTs = Date.now();
		const TIMEOUT_MS = 2 * 60 * 60 * 1000;
		let lastStage: ServerModelStatus['stage'] = 'idle';
		while (Date.now() - startTs < TIMEOUT_MS) {
			const statusRes = await fetch(
				`${base}/api/model/status?dir=${encodeURIComponent(chunkDir)}`,
				{ cache: 'no-store' }
			);
			if (statusRes.ok) {
				const s: ServerModelStatus = await statusRes.json();
				lastStage = s.stage;
				const total = Math.max(s.total, chunkTotal, 1);
				const downloaded = Math.min(s.downloaded, total);
				const pct = 5 + Math.round((downloaded / total) * 80);
				const curMB =
					s.currentBytesTotal > 0
						? ` ${(s.currentBytes / 1024 / 1024).toFixed(1)}/${(
								s.currentBytesTotal /
								1024 /
								1024
							).toFixed(1)}MB`
						: s.currentBytes > 0
							? ` ${(s.currentBytes / 1024 / 1024).toFixed(1)}MB`
							: '';
				const fileLabel = s.currentFile
					? `（当前：${s.currentFile}${curMB}）`
					: '';
				modelLoadProgress.set({
					stage: 'downloading',
					percent: pct,
					chunksLoaded: downloaded,
					chunksTotal: total,
					error:
						s.stage === 'error'
							? undefined
							: `服务器端正在准备模型分块 ${downloaded}/${total}${fileLabel}。首次加载较慢（自动从远程下载），完成后无需重复下载。`
				});
				if (s.stage === 'ready') {
					console.log(
						`[modelLoader] 服务端 ${chunkDir} 分块就绪：共 ${total} 块 / 已完成 ${s.readyCount ?? downloaded}。`
					);
					return;
				}
				if (s.stage === 'error') {
					throw new Error(
						`服务端模型准备失败：${s.lastError || s.message || '未知错误'}\n` +
							`解决方式（任选其一）：\n` +
							`  1) 把预编译分块上传到 HuggingFace 仓库（默认 yangzhiganlubobobing/qwen3-0.6b-explainer-onnx），\n` +
							`     或设置环境变量 MODEL_REMOTE_BASE 指向已托管的 <repo-root>/resolve/main 地址；\n` +
							`  2) 国内网络可设置 MODEL_USE_CN_MIRROR=1 使用 hf-mirror.com 镜像；\n` +
							`  3) 本地生成：python src/utils/model/export_qwen3_onnx.py 后运行 src/utils/model/chunk_onnx.py。`
					);
				}
			}
			await new Promise((r) => setTimeout(r, 1500));
		}
		throw new Error(`服务端模型准备超时（>2h）：last stage=${lastStage}`);
	})();
	return _prepareInFlight.finally(() => {
		_prepareInFlight = null;
	});
}

let sessionPromise: Promise<void> | null = null;

/**
 * 加载 Qwen3-0.6B ONNX 模型（分块合并 → Blob → InferenceSession）。
 * 共享 store 中的 modelSession，多次调用复用同一会话，不重复下载。
 *
 * 策略：
 *  1. 先异步检测 WebGPU 是否真正可用（requestAdapter 返回非空）。
 *  2. 若 WebGPU 可用，仅尝试 WebGPU EP（不回退 WASM —— 1.44GB 必然 OOM）。
 *  3. 若 WebGPU 不可用，直接抛错（避免 WASM Aborted 的含糊错误）。
 *
 * 加载进度通过 modelLoadProgress store 上报（Req 10 加载动效）：
 *  - webgpu-check（5%）
 *  - downloading（5%-85%，按 144 分块线性映射）
 *  - creating-session（85%-95%）
 *  - ready（100%，遮罩 1.2s 后淡出）
 *
 * @param appStartTime 用于统计加载耗时（可选）
 */
export const loadModel = (appStartTime: number = Date.now()): Promise<void> => {
	if (sessionPromise) return sessionPromise;

	sessionPromise = (async () => {
		// 阶段 1：WebGPU 检测
		modelLoadProgress.set({
			stage: 'webgpu-check',
			percent: 5,
			chunksLoaded: 0,
			chunksTotal: 0
		});

		// 1. 先确认 WebGPU 真正可用（adapter 非空）
		// Req 2：提前读取当前模型元数据，错误提示按所选模型动态显示体积。
		const meta = get(modelMeta);
		const sizeLabel = meta.sizeLabel ?? '约1.44GB';
		const modelName = meta.name ?? 'Qwen3-0.6B';
		const webgpu = await checkWebGPUAvailable();
		if (!webgpu.available) {
			const errMsg =
				`WebGPU 不可用：${webgpu.reason}\n` +
				`${modelName} ${sizeLabel}，超过 WASM 32 位堆内存上限，必须使用 WebGPU 后端。\n` +
				`请使用支持 WebGPU 的浏览器（Chrome/Edge 113+）并确保 GPU 驱动正常。`;
			modelLoadProgress.set({
				stage: 'error',
				percent: 0,
				chunksLoaded: 0,
				chunksTotal: 0,
				error: errMsg
			});
			// 失败后清空 sessionPromise，允许重试
			sessionPromise = null;
			throw new Error(errMsg);
		}
		console.log('[modelLoader] WebGPU 适配器可用，开始加载模型分块');

		// 阶段 2：下载分块（5% → 85%）
		modelLoadProgress.set({
			stage: 'downloading',
			percent: 5,
			chunksLoaded: 0,
			chunksTotal: 0
		});

		// Req 2：按当前 selectedModel 读取元数据（chunkDir/chunkTotal 随模型切换）。
		// meta 已在 WebGPU 检测前读取（错误提示也用它），此处不再重复声明。
		const chunkDir = meta.chunkDir ?? 'model-qwen3';
		// 分块文件名前缀：Qwen3 系列缺省 qwen3.onnx.part；GPT-2 为 gpt2.onnx.part
		// （迁移修复：GPT-2 分块资产已从 static/model-v2/ 移至 downloaded_models/model-gpt2/）。
		const chunkPrefix = meta.chunkPrefix ?? 'qwen3.onnx.part';
		// 修复3（4B）：超 2GB 的模型走「主文件 + 分卷外部数据」格式，
		// 权重分卷文件名为 qwen3.onnx.dataN.partM（由 chunks.json 的 volumes 声明）。
		const useExternalData = meta.externalData === true;
		let chunkTotal = meta.chunkTotal ?? 144;
		// 分卷清单（externalData 模式）：[{name:'qwen3.onnx.data0', total: 31}, …]
		let volumeList: { name: string; total: number }[] = [];
		// 分块清单优先：static/<chunkDir>/chunks.json。
		// Qwen3-4B 等大模型的分块数取决于用户导出时的切分大小，清单可覆盖缺省值，
		// 无清单则回退到 modelMetaMap 中的 chunkTotal。
		try {
			const manifestRes = await fetch(`${base}/${chunkDir}/chunks.json`, { cache: 'no-store' });
			if (manifestRes.ok) {
				const manifest = await manifestRes.json();
				if (Array.isArray(manifest?.volumes) && manifest.volumes.length > 0) {
					volumeList = manifest.volumes;
					chunkTotal = manifest.total ?? volumeList.reduce((a, v) => a + v.total, 0);
					console.log(
						`[modelLoader] 使用分卷清单 ${chunkDir}/chunks.json: ${volumeList.length} 卷 / ${chunkTotal} 块`
					);
				} else if (Number.isFinite(manifest?.total) && manifest.total > 0) {
					chunkTotal = manifest.total;
					console.log(`[modelLoader] 使用分块清单 ${chunkDir}/chunks.json: total=${chunkTotal}`);
				}
			}
		} catch {
			// 清单不存在是正常情况（0.6B 默认无清单），静默回退
		}
		if (useExternalData && volumeList.length === 0) {
			// 无分卷清单的 externalData 模型无法定位卷文件（脚本未跑完/清单被删）
			const errMsg =
				`模型分卷清单缺失：${chunkDir}/chunks.json 未声明 volumes。\n` +
				`请重新运行 python src/utils/model/setup_qwen3_4b.py 生成分卷产物与清单。`;
			modelLoadProgress.set({
				stage: 'error',
				percent: 0,
				chunksLoaded: 0,
				chunksTotal: chunkTotal,
				error: errMsg
			});
			sessionPromise = null;
			throw new Error(errMsg);
		}
		modelLoadProgress.set({
			stage: 'downloading',
			percent: 5,
			chunksLoaded: 0,
			chunksTotal: chunkTotal
		});

		let hasCache = false;
		let mergedArray: ArrayBuffer | null = null;
		let session: ort.InferenceSession;
		// 修复3（4B 分卷）：主文件 buffer（图结构，几 MB）+ 各卷合并后的权重
		// Uint8Array（全部驻留直到 create 完成，ORT mountExternalData 引用它们）。
		let mainModelBuffer: ArrayBuffer | null = null;
		const volumeBuffers: { path: string; data: Uint8Array }[] = [];
		try {
			if (useExternalData) {
				// 主文件（几 MB，图结构 + 内联小张量）
				const mainUrl = `${base}/${chunkDir}/qwen3.onnx`;
				const mainRes = await fetch(mainUrl, { cache: 'no-store' });
				if (!mainRes.ok) {
					throw new Error(`Failed to fetch ${mainUrl}: ${mainRes.status} ${mainRes.statusText}`);
				}
				mainModelBuffer = await mainRes.arrayBuffer();

				// 逐卷下载合并（每卷 ≤1.5GB：单次 ArrayBuffer 分配压力可控，
				// 处理下一卷时上一卷的临时分块数组已可 GC）
				let doneChunks = 0;
				for (const vol of volumeList) {
					const volUrls = Array(vol.total)
						.fill(0)
						.map((_: number, i: number) => `${base}/${chunkDir}/${vol.name}.part${i}`);
					const merged = await fetchAndMergeChunks(volUrls, (loaded) => {
						// 5% ~ 85% 线性映射全局分块进度（跨卷累计）
						const pct = 5 + Math.round(((doneChunks + loaded) / chunkTotal) * 80);
						modelLoadProgress.set({
							stage: 'downloading',
							percent: pct,
							chunksLoaded: doneChunks + loaded,
							chunksTotal: chunkTotal
						});
					});
					hasCache = hasCache || merged.hasCache;
					volumeBuffers.push({ path: vol.name, data: new Uint8Array(merged.mergedArray) });
					doneChunks += vol.total;
				}
			} else {
				const chunkUrls = Array(chunkTotal)
				.fill(0)
				.map((_: number, i: number) => `${base}/${chunkDir}/${chunkPrefix}${i}`);
				const merged = await fetchAndMergeChunks(chunkUrls, (loaded, total) => {
					// 5% ~ 85% 线性映射分块进度
					const pct = 5 + Math.round((loaded / total) * 80);
					modelLoadProgress.set({
						stage: 'downloading',
						percent: pct,
						chunksLoaded: loaded,
						chunksTotal: total
					});
				});
				hasCache = merged.hasCache;
				mergedArray = merged.mergedArray;
			}
		} catch (err) {
			const msg = err instanceof Error ? err.message : String(err);
			// ── 首次加载自动下载：分块缺失时走服务端 prepare + 轮询 ──
			if (shouldTriggerServerPrepare(msg)) {
				console.warn(
					`[modelLoader] 分块缺失/不可达（${msg.slice(0, 80)}…），切换到服务端后台准备模型。`
				);
				try {
					await serverPrepareAndPoll(chunkDir, chunkTotal);
					// 服务端就绪后，用相同的 useExternalData / volumeList / chunkTotal 分支重新下载分块。
					// （prepare 已把 chunks.json 也拉到本地，所以 manifest + chunks 都存在了。）
					if (useExternalData) {
						const mainUrl2 = `${base}/${chunkDir}/qwen3.onnx`;
						const mainRes2 = await fetch(mainUrl2, { cache: 'no-store' });
						if (!mainRes2.ok) {
							throw new Error(
								`Failed to fetch ${mainUrl2}: ${mainRes2.status} ${mainRes2.statusText}`
							);
						}
						mainModelBuffer = await mainRes2.arrayBuffer();
						let done2 = 0;
						for (const vol of volumeList) {
							const volUrls = Array(vol.total)
								.fill(0)
								.map(
									(_: number, i: number) =>
										`${base}/${chunkDir}/${vol.name}.part${i}`
								);
							const merged = await fetchAndMergeChunks(volUrls, (loaded) => {
								const pct =
									5 +
									Math.round(((done2 + loaded) / chunkTotal) * 80);
								modelLoadProgress.set({
									stage: 'downloading',
									percent: pct,
									chunksLoaded: done2 + loaded,
									chunksTotal: chunkTotal
								});
							});
							hasCache = hasCache || merged.hasCache;
							volumeBuffers.push({
								path: vol.name,
								data: new Uint8Array(merged.mergedArray)
							});
							done2 += vol.total;
						}
					} else {
						const chunkUrls = Array(chunkTotal)
							.fill(0)
							.map(
								(_: number, i: number) =>
									`${base}/${chunkDir}/${chunkPrefix}${i}`
							);
						const merged = await fetchAndMergeChunks(
							chunkUrls,
							(loaded, total) => {
								const pct = 5 + Math.round((loaded / total) * 80);
								modelLoadProgress.set({
									stage: 'downloading',
									percent: pct,
									chunksLoaded: loaded,
									chunksTotal: total
								});
							}
						);
						hasCache = merged.hasCache;
						mergedArray = merged.mergedArray;
					}
					// retry 成功 → 跳过原错误处理，继续下方 creating-session
				} catch (prepareErr) {
					// prepare 本身失败（远程无托管等）→ 组合文案后抛错
					const prepMsg =
						prepareErr instanceof Error ? prepareErr.message : String(prepareErr);
					const placeHint = useExternalData
						? `请确认 downloaded_models/${chunkDir}/ 下存在 qwen3.onnx 与各卷 dataN.part* 分块（chunks.json volumes 声明）。`
						: `请确认 downloaded_models/${chunkDir}/ 下存在 ${chunkPrefix}0 … ${chunkPrefix}${chunkTotal - 1} 分块；或放置 chunks.json:{"total": N}。\n` +
							`生成方式：Qwen3 → export_qwen3_onnx.py 后运行 chunk_onnx.py；GPT-2 → export_to_onnx.py 后运行 chunk.py。`;
					const errMsg = `模型分块不可达，且服务端自动准备失败。\n原下载错误：${msg}\n准备错误：${prepMsg}\n${placeHint}`;
					modelLoadProgress.set({
						stage: 'error',
						percent: 0,
						chunksLoaded: 0,
						chunksTotal: chunkTotal,
						error: errMsg
					});
					sessionPromise = null;
					throw new Error(errMsg);
				}
			} else {
				// 非自动下载场景（普通网络错误 / 其它）→ 保留原有文案
				const placeHint = useExternalData
					? `请确认 downloaded_models/${chunkDir}/ 下存在 qwen3.onnx 与 qwen3.onnx.data0.part0 … ` +
						`（各卷分块，见 chunks.json 的 volumes），` +
						`或重新运行 python src/utils/model/setup_qwen3_4b.py。`
					: `请确认 downloaded_models/${chunkDir}/ 下存在 ${chunkPrefix}0 … ${chunkPrefix}${chunkTotal - 1} ` +
						`（可在目录下放 chunks.json：{"total": N} 声明实际分块数）；` +
						`生成方式：GPT-2 运行 export_to_onnx.py 后运行 chunk.py；` +
						`Qwen3 运行 export_qwen3_onnx.py 后运行 chunk_onnx.py。`;
				const errMsg = `模型分块下载失败：${msg}\n${placeHint}`;
				modelLoadProgress.set({
					stage: 'error',
					percent: 0,
					chunksLoaded: 0,
					chunksTotal: chunkTotal,
					error: errMsg
				});
				sessionPromise = null;
				throw new Error(errMsg);
			}
		}

		// 阶段 3：创建 InferenceSession（85% → 95%）
		modelLoadProgress.set({
			stage: 'creating-session',
			percent: 85,
			chunksLoaded: chunkTotal,
			chunksTotal: chunkTotal
		});

		// 修复3（4B externalData 分卷挂载）：
		//   主文件 buffer（图结构）直接传 create()，各卷权重经 externalData
		//   session option 挂载 —— ORT Web 1.23 运行时支持（mountExternalData
		//   挂入虚拟文件系统，解析 initializer 时按 path+offset+length 命中），
		//   仅 SessionOptions .d.ts 未声明，故 as any。
		//   path 必须与模型内 external_data location 逐字一致（setup 脚本产出
		//   qwen3.onnx.data0…N）。
		if (useExternalData && mainModelBuffer) {
			console.log(
				`[modelLoader] 创建 InferenceSession（externalData ×${volumeBuffers.length} 卷），后端: webgpu`
			);
			try {
				session = await ort.InferenceSession.create(mainModelBuffer, {
					executionProviders: ['webgpu'],
					externalData: volumeBuffers
				} as any);
			} catch (err) {
				const msg = err instanceof Error ? err.message : String(err);
				const hint =
					msg.includes('Out of memory') || msg.includes('OOM')
						? `\n可能原因：GPU 显存不足（${modelName} ${sizeLabel}，需相应更大的显存）`
						: msg.includes('Aborted')
							? '\n可能原因：JSEP WASM 加载失败或模型图含不支持的算子'
							: '';
				const errMsg = `WebGPU 模型加载失败: ${msg}${hint}`;
				modelLoadProgress.set({
					stage: 'error',
					percent: 0,
					chunksLoaded: chunkTotal,
					chunksTotal: chunkTotal,
					error: errMsg
				});
				sessionPromise = null;
				throw new Error(errMsg);
			}
		} else {
			const blob = new Blob([mergedArray!], { type: 'application/octet-stream' });
			const url = URL.createObjectURL(blob);

			// 2. 仅尝试 WebGPU EP（不再回退 WASM，因为 WASM 必然 OOM）
			console.log('[modelLoader] 创建 InferenceSession，后端: webgpu');

			try {
				session = await ort.InferenceSession.create(url, {
					executionProviders: ['webgpu']
				});
			} catch (err) {
				URL.revokeObjectURL(url);
				const msg = err instanceof Error ? err.message : String(err);
				// 常见失败：GPU 显存不足、ONNX 图含 WebGPU 不支持的算子
				const hint =
					msg.includes('Out of memory') || msg.includes('OOM')
						? `\n可能原因：GPU 显存不足（${modelName} ${sizeLabel}，需相应更大的显存）`
						: msg.includes('Aborted')
							? '\n可能原因：JSEP WASM 加载失败或模型图含不支持的算子'
							: '';
				const errMsg = `WebGPU 模型加载失败: ${msg}${hint}`;
				modelLoadProgress.set({
					stage: 'error',
					percent: 0,
					chunksLoaded: chunkTotal,
					chunksTotal: chunkTotal,
					error: errMsg
				});
				sessionPromise = null;
				throw new Error(errMsg);
			}

			// 会话创建成功后释放 Blob URL，帮助 GC 回收 1.44GB 合并缓冲区
			URL.revokeObjectURL(url);
		}

		// 打印实际使用的执行提供程序，便于确认 WebGPU 真正生效
		const eps = (session as any).executionProviders ?? [];
		console.log(`[modelLoader] InferenceSession 创建成功，实际 EP: ${eps.join(', ') || '(未知)'}`);

		modelSession.set(session);
		isFetchingModel.set(false);

		// 阶段 4：就绪
		modelLoadProgress.set({
			stage: 'ready',
			percent: 100,
			chunksLoaded: chunkTotal,
			chunksTotal: chunkTotal
		});

		const loadTime = Date.now() - appStartTime;
		(window as any).dataLayer?.push({
			event: 'model-loaded',
			use_cache: hasCache,
			load_time_ms: loadTime,
			user_id: get(userId)
		});
	})();

	return sessionPromise;
};

/**
 * 释放模型会话占用的 GPU 显存与相关资源（Req 0）。
 *
 * 关闭 dev server / 离开页面时调用，避免 WebGPU 缓冲区残留导致下次启动 OOM。
 * onnxruntime-web 的 InferenceSession 提供 release() 方法释放底层 GPU 资源。
 *
 * 同时重置 sessionPromise/tokenizerPromise，允许下次重新加载。
 * 重置 isFetchingModel=true，让 UI 回到"模型未就绪"状态。
 */
export const releaseModel = (): void => {
	try {
		const session = get(modelSession);
		if (session) {
			// onnxruntime-web 的 InferenceSession 有 release() 方法释放 GPU 缓冲区
			const s = session as any;
			if (typeof s.release === 'function') {
				s.release();
			}
			console.log('[modelLoader] 模型会话已释放，GPU 缓冲区回收');
		}
	} catch (e) {
		console.warn('[modelLoader] releaseModel 异常（非致命）：', e);
	}

	modelSession.set(undefined);
	sessionPromise = null;
	tokenizerPromise = null;
	isFetchingModel.set(true);
	modelLoadProgress.set({
		stage: 'idle',
		percent: 0,
		chunksLoaded: 0,
		chunksTotal: 0
	});
};

/** 模型是否已就绪（session 非空）。 */
export const isModelReady = (): boolean => get(modelSession) != null;
