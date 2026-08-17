/**
 * 模型分块自动下载管理器（Node.js 服务端，vite dev 中间件使用）。
 *
 * 设计目标：解决「首次加载 404」问题——当 downloaded_models/<chunkDir>/ 下
 * 缺少模型分块时，服务器自动从远程预编译分块源（HuggingFace Hub、
 * 国内 HF 镜像 hf-mirror.com、ModelScope、或用户自定义 base URL）
 * 拉取分块，缓存到本地后再提供服务。用户无需手动运行 Python 导出脚本。
 *
 * 三种工作方式（任意一种生效即可）：
 *  1. Lazy per-request：收到 /model-qwen3/qwen3.onnx.part0 请求
 *     但本地文件不存在时，立即下载该单块，完成后返回。适合只有少数块
 *     缺失或带宽充沛时逐块补齐。
 *  2. Bulk background：客户端请求 /api/model/prepare?dir=model-qwen3
 *     触发后台批量下载所有分块（先读 chunks.json 确定数量），进度通过
 *     /api/model/status 轮询返回。适合首次打开页面时由 client 主动
 *     发起，服务器端顺序/并发下载，模型加载遮罩展示「服务端准备中 X/Y 块」。
 *  3. chunks.json fallback：如果连 chunks.json 都不存在，先从远程拉取
 *     chunks.json（优先）；没有 manifest 时按 modelMeta 中的 chunkTotal
 *     兜底（144 块 for 0.6B / 163 块 for 4B external / 63 块 for GPT-2）。
 *
 * 远程源选择优先级（支持环境变量覆盖，国内用户可配 MODEL_REMOTE_BASE）：
 *   MODEL_REMOTE_BASE  >  hf-mirror.com(CN 探测)  >  huggingface.co
 *   例如：
 *     set MODEL_REMOTE_BASE=https://hf-mirror.com/yangzhiganlubobobing/qwen3-0.6b-explainer-onnx/resolve/main
 *     set MODEL_REMOTE_BASE=https://www.modelscope.cn/api/v1/models/<user>/<repo>/repo-files/main
 *
 * 每个远程仓库应保持与 downloaded_models/ 相同的目录结构：
 *   <repo-root>/model-qwen3/qwen3.onnx.part0 ... qwen3.onnx.part143
 *   <repo-root>/model-qwen3/chunks.json
 *   <repo-root>/model-qwen3-4b/...
 *
 * 故障转移：若主源 404/超时，依次尝试备用镜像（最多 3 次重试，指数退避）。
 * 断点续传：下载中途写入 .part 临时文件，下载完成后原子 rename；已完成
 * 的部分下次按 Content-Length 校验，大小正确直接复用，Range 请求续传剩余字节。
 */

import fs from 'node:fs';
import path from 'node:path';
import https from 'node:https';
import http from 'node:http';
import { URL } from 'node:url';

// ---------- 常量与配置 ----------

export const ALLOWED_DIRS = ['model-qwen3', 'model-qwen3-4b', 'model-gpt2'] as const;
export type ChunkDirName = (typeof ALLOWED_DIRS)[number];

/** 每个模型目录的默认分块数（manifest 缺失时的兜底，与前端 modelMetaMap 一致）。 */
export const DEFAULT_CHUNK_TOTALS: Record<ChunkDirName, number> = {
	'model-qwen3': 144,
	'model-qwen3-4b': 163,
	'model-gpt2': 63
};

/** 默认的 HuggingFace 仓库模式：用户可在 env 覆盖为自定义 repo。 */
const DEFAULT_HF_REPO = (process.env.MODEL_HF_REPO ||
	'yangzhiganlubobobing/qwen3-0.6b-explainer-onnx') as string;
/** 国内用户常用镜像：访问快，无需代理。 */
const HF_MIRROR = 'https://hf-mirror.com';
const HF_OFFICIAL = 'https://huggingface.co';
/** 显式 MODEL_REMOTE_BASE 最高优先级（含路径，形如 https://host/user/repo/resolve/main ）。 */
const EXPLICIT_BASE = process.env.MODEL_REMOTE_BASE?.replace(/\/$/, '') || '';

/** 分块文件名前缀映射（与前端 modelLoader 的 chunkPrefix 对应）。 */
const CHUNK_PREFIXES: Record<ChunkDirName, string> = {
	'model-qwen3': 'qwen3.onnx.part',
	'model-qwen3-4b': 'qwen3.onnx.data.part', // external data volume 主前缀（实际由 chunks.json volumes 覆盖）
	'model-gpt2': 'gpt2.onnx.part'
};

// ---------- 类型 ----------

export type VolumeInfo = { name: string; total: number };
export type ChunksManifest = { total?: number; volumes?: VolumeInfo[] };

export type DownloadStatus = {
	/** 所在目录（model-qwen3 / model-qwen3-4b / model-gpt2） */
	dir: ChunkDirName;
	/** 正在/已下载多少个分块 */
	downloaded: number;
	/** 总块数（来自 chunks.json 或默认值） */
	total: number;
	/** 正在下载的当前块索引，-1 表示未在下载 */
	currentIndex: number;
	/** 当前块的文件名 */
	currentFile: string;
	/** 当前块已下载字节数 */
	currentBytes: number;
	/** 当前块总字节数（Content-Length，-1 表示未知） */
	currentBytesTotal: number;
	/** 当前阶段：idle / downloading / ready / error */
	stage: 'idle' | 'downloading' | 'ready' | 'error';
	/** 阶段附加说明（如错误信息） */
	message?: string;
	/** 最近一次错误 */
	lastError?: string;
	/** 已下载的分块文件名集合（用于快速判断） */
	readyFiles: Set<string>;
};

export type DownloadResult = {
	success: boolean;
	filePath?: string;
	error?: string;
	source?: 'local' | 'downloaded';
};

// ---------- 下载状态管理 ----------

const statuses = new Map<ChunkDirName, DownloadStatus>();

export function getStatus(dir: ChunkDirName): DownloadStatus {
	if (!statuses.has(dir)) {
		const readyFiles = new Set<string>();
		const dirPath = localDir(dir);
		if (fs.existsSync(dirPath)) {
			for (const f of fs.readdirSync(dirPath)) readyFiles.add(f);
		}
		statuses.set(dir, {
			dir,
			downloaded: 0,
			total: DEFAULT_CHUNK_TOTALS[dir],
			currentIndex: -1,
			currentFile: '',
			currentBytes: 0,
			currentBytesTotal: -1,
			stage: 'idle',
			readyFiles
		});
	}
	return statuses.get(dir)!;
}

// ---------- 路径与 manifest ----------

export function localDir(dir: ChunkDirName): string {
	return path.join(process.cwd(), 'downloaded_models', dir);
}

export function localPath(dir: ChunkDirName, filename: string): string {
	return path.join(localDir(dir), filename);
}

/** 读取本地 chunks.json；不存在返回 null。 */
export function readLocalManifest(dir: ChunkDirName): ChunksManifest | null {
	const p = localPath(dir, 'chunks.json');
	if (!fs.existsSync(p)) return null;
	try {
		return JSON.parse(fs.readFileSync(p, 'utf8')) as ChunksManifest;
	} catch {
		return null;
	}
}

/** 写入本地 chunks.json。 */
export function writeLocalManifest(dir: ChunkDirName, m: ChunksManifest): void {
	const d = localDir(dir);
	fs.mkdirSync(d, { recursive: true });
	fs.writeFileSync(path.join(d, 'chunks.json'), JSON.stringify(m, null, 2), 'utf8');
}

// ---------- 远程 URL 构建 ----------

/** 返回按优先级排序的远程 base URL 列表（都带路径、不带末尾 /）。 */
function resolveRemoteBases(): string[] {
	const bases: string[] = [];
	if (EXPLICIT_BASE) bases.push(EXPLICIT_BASE);
	// 镜像探测（简单策略：都尝试，按速度/成功率在 fetch 层取舍）
	if (process.env.MODEL_USE_CN_MIRROR !== '0') {
		bases.push(`${HF_MIRROR}/${DEFAULT_HF_REPO}/resolve/main`);
	}
	bases.push(`${HF_OFFICIAL}/${DEFAULT_HF_REPO}/resolve/main`);
	return Array.from(new Set(bases));
}

/** 构建某文件的所有候选 URL（按 base 优先级）。 */
export function candidateUrls(dir: ChunkDirName, filename: string): string[] {
	const bases = resolveRemoteBases();
	const rel = `${dir}/${filename}`;
	return bases.map((b) => `${b}/${rel}`);
}

// ---------- 低级别 HTTP fetch（带重试与断点续传） ----------

type HttpFetchOpts = {
	expectSize?: number;
	onProgress?: (bytes: number, total: number) => void;
	timeoutMs?: number;
};

function request(url: string): http.ClientRequest {
	const u = new URL(url);
	const opts: http.RequestOptions = {
		method: 'GET',
		hostname: u.hostname,
		port: u.port,
		path: u.pathname + u.search,
		headers: {
			'User-Agent': 'transformer-explainer-downloader/1.0',
			Accept: '*/*'
		},
		timeout: 30_000
	};
	return u.protocol === 'https:' ? https.request(opts) : http.request(opts);
}

/**
 * 从远程 url 下载到 dst 路径。支持 .part 临时文件 + 按已有字节数续传
 * （Range 请求）。失败时抛出字符串错误信息。
 */
function downloadSingleUrl(
	url: string,
	dst: string,
	opts: HttpFetchOpts = {}
): Promise<{ bytes: number; total: number }> {
	return new Promise((resolve, reject) => {
		const tmp = dst + '.part';
		let existing = 0;
		if (fs.existsSync(tmp)) {
			const s = fs.statSync(tmp);
			existing = s.isFile() ? s.size : 0;
		} else if (fs.existsSync(dst)) {
			const s = fs.statSync(dst);
			if (s.isFile() && (opts.expectSize == null || s.size === opts.expectSize)) {
				resolve({ bytes: s.size, total: s.size });
				return;
			}
			existing = 0;
		}

		const req = request(url);
		if (existing > 0) req.setHeader('Range', `bytes=${existing}-`);
		const timeout = setTimeout(() => {
			try { req.destroy(new Error('timeout')); } catch { /* ignore */ }
		}, opts.timeoutMs ?? 120_000);

		req.on('response', (res) => {
			const code = res.statusCode ?? 0;
			const isPartial = code === 206;
			if (code === 404 || code >= 500 || (code !== 200 && !isPartial)) {
				res.resume();
				clearTimeout(timeout);
				reject(new Error(`HTTP ${code} for ${url}`));
				return;
			}
			const contentLen = res.headers['content-length'];
			const totalHeader = contentLen ? parseInt(String(contentLen), 10) : NaN;
			const total = isPartial && Number.isFinite(totalHeader) ? totalHeader + existing : totalHeader;
			fs.mkdirSync(path.dirname(dst), { recursive: true });
			const flag = isPartial ? 'a' : 'w';
			const out = fs.createWriteStream(tmp, { flags: flag as 'w' | 'a' });
			let bytes = existing;
			res.on('data', (chunk: Buffer) => {
				bytes += chunk.length;
				out.write(chunk);
				opts.onProgress?.(bytes, Number.isFinite(total) ? total : -1);
			});
			res.on('error', (e) => {
				clearTimeout(timeout);
				out.close(() => reject(e));
			});
			res.on('end', () => {
				clearTimeout(timeout);
				out.close(() => {
					try { fs.renameSync(tmp, dst); } catch (e) { reject(e); return; }
					resolve({ bytes, total: Number.isFinite(total) ? total : bytes });
				});
			});
		});
		req.on('error', (e) => {
			clearTimeout(timeout);
			reject(e);
		});
		req.end();
	});
}

async function fetchWithFallback(
	urls: string[],
	dst: string,
	opts: HttpFetchOpts = {}
): Promise<{ bytes: number; total: number; usedUrl: string }> {
	let lastErr: unknown;
	const maxRetry = 3;
	for (const url of urls) {
		for (let attempt = 1; attempt <= maxRetry; attempt++) {
			try {
				const r = await downloadSingleUrl(url, dst, opts);
				return { ...r, usedUrl: url };
			} catch (e) {
				lastErr = e;
				const msg = e instanceof Error ? e.message : String(e);
				// 404 不重试当前 URL（直接换下一个 base）
				if (msg.includes('HTTP 404')) break;
				await new Promise((res) => setTimeout(res, 500 * attempt * attempt));
			}
		}
	}
	const msg = lastErr instanceof Error ? lastErr.message : String(lastErr ?? 'unknown');
	throw new Error(`All remotes failed for ${dst}: ${msg}`);
}

// ---------- 高层 API ----------

/**
 * 懒下载单块：本地不存在则从远程拉取，返回本地路径。
 * 供 vite 中间件在 serve 文件前调用。
 */
export async function ensureChunkFile(
	dir: ChunkDirName,
	filename: string
): Promise<DownloadResult> {
	const abs = localPath(dir, filename);
	const st = getStatus(dir);

	if (fs.existsSync(abs)) {
		const s = fs.statSync(abs);
		if (s.isFile() && s.size > 0) {
			st.readyFiles.add(filename);
			return { success: true, filePath: abs, source: 'local' };
		}
	}

	// manifest 本身缺失也会在这里触发下载（chunks.json 也是"文件"）
	const urls = candidateUrls(dir, filename);
	st.stage = 'downloading';
	st.currentFile = filename;
	const m = filename.match(/\.part(\d+)$/);
	st.currentIndex = m ? parseInt(m[1], 10) : -1;
	st.currentBytes = 0;
	st.currentBytesTotal = -1;
	st.message = `正在下载 ${filename} ...`;

	try {
		const r = await fetchWithFallback(urls, abs, {
			onProgress: (b, t) => {
				st.currentBytes = b;
				st.currentBytesTotal = t;
			}
		});
		st.readyFiles.add(filename);
		if (st.currentIndex >= 0) st.downloaded = Math.max(st.downloaded, st.currentIndex + 1);
		st.message = `下载完成 ${filename} (${(r.bytes / 1024 / 1024).toFixed(1)} MB)`;
		if (st.downloaded >= st.total && st.total > 0) st.stage = 'ready';
		else st.stage = 'idle';
		st.currentIndex = -1;
		return { success: true, filePath: abs, source: 'downloaded' };
	} catch (e) {
		st.stage = 'error';
		st.lastError = e instanceof Error ? e.message : String(e);
		st.message = `下载失败 ${filename}: ${st.lastError}`;
		return { success: false, error: st.lastError };
	}
}

/**
 * 后台批量下载整个模型目录（按 manifest）。
 * 客户端通过 /api/model/prepare 触发，进度通过 getStatus 轮询。
 *
 * @param concurrency 并发下载数（默认 4，平衡带宽与稳定性）
 */
export async function prepareModelBulk(
	dir: ChunkDirName,
	concurrency: number = 4
): Promise<void> {
	const st = getStatus(dir);
	if (st.stage === 'downloading') return; // 已有后台任务在跑，跳过

	// 1) 先保证 chunks.json 到位
	st.stage = 'downloading';
	st.message = `正在获取 ${dir}/chunks.json ...`;
	const manifest = readLocalManifest(dir);
	if (!manifest) {
		const r = await ensureChunkFile(dir, 'chunks.json');
		if (r.success) {
			const m = readLocalManifest(dir);
			if (m) {
				if (Array.isArray(m.volumes) && m.volumes.length > 0) {
					st.total = m.total ?? m.volumes.reduce((a, v) => a + v.total, 0);
				} else if (Number.isFinite(m.total) && m.total! > 0) {
					st.total = m.total!;
				}
			}
		}
	} else {
		if (Array.isArray(manifest.volumes) && manifest.volumes.length > 0) {
			st.total = manifest.total ?? manifest.volumes.reduce((a, v) => a + v.total, 0);
		} else if (Number.isFinite(manifest.total) && manifest.total! > 0) {
			st.total = manifest.total!;
		}
	}

	// 2) 枚举所有需下载的文件名
	const local = readLocalManifest(dir);
	let files: string[] = [];
	const prefix = CHUNK_PREFIXES[dir];
	if (local && Array.isArray(local.volumes) && local.volumes.length > 0) {
		// 4B 分卷模式
		for (const v of local.volumes) {
			for (let i = 0; i < v.total; i++) files.push(`${v.name}.part${i}`);
		}
		// 同时需要主文件 qwen3.onnx（externalData=true 时）
		files.push('qwen3.onnx');
	} else {
		const total = (local?.total as number) ?? st.total;
		st.total = total;
		for (let i = 0; i < total; i++) files.push(`${prefix}${i}`);
	}

	// 3) 并发队列下载
	const queue = files.filter((f) => !st.readyFiles.has(f));
	let done = st.readyFiles.size;
	const running = new Set<Promise<void>>();

	async function worker(next: () => string | undefined) {
		while (true) {
			const fn = next();
			if (!fn) return;
			await ensureChunkFile(dir, fn);
			done++;
			st.downloaded = done;
		}
	}

	let idx = 0;
	const next = () => queue[idx++];
	const workers = Array.from({ length: Math.min(concurrency, queue.length || 1) }, () =>
		worker(next)
	);
	await Promise.all(workers);

	const allOk = files.every((f) => st.readyFiles.has(f));
	st.stage = allOk ? 'ready' : st.stage === 'error' ? 'error' : 'idle';
	st.message = allOk
		? `${dir} 所有 ${files.length} 个分块就绪。`
		: `批量下载完成：${done}/${files.length}（${st.lastError ?? 'OK'}）`;
}

// ---------- HTTP 路由辅助（供 vite 中间件暴露 /api/model/*） ----------

export type ApiHandlerResult = { handled: boolean; status?: number; body?: unknown; contentType?: string };

/** 处理 /api/model/status | /api/model/prepare | /api/model/ensure GET/POST 请求。 */
export async function handleModelApi(rawUrl: string): Promise<ApiHandlerResult> {
	const u = rawUrl.split('?')[0];
	const query = new URLSearchParams(rawUrl.includes('?') ? rawUrl.split('?')[1] : '');
	const dirParam = (query.get('dir') || query.get('model') || 'model-qwen3') as ChunkDirName;
	const dir = ALLOWED_DIRS.includes(dirParam as any) ? dirParam : ('model-qwen3' as ChunkDirName);
	const fileParam = query.get('file') || '';

	if (u.endsWith('/api/model/status')) {
		const s = getStatus(dir);
		return {
			handled: true,
			status: 200,
			contentType: 'application/json',
			body: JSON.stringify({
				dir: s.dir,
				stage: s.stage,
				downloaded: s.downloaded,
				total: s.total,
				currentIndex: s.currentIndex,
				currentFile: s.currentFile,
				currentBytes: s.currentBytes,
				currentBytesTotal: s.currentBytesTotal,
				message: s.message,
				lastError: s.lastError,
				readyCount: s.readyFiles.size
			})
		};
	}
	if (u.endsWith('/api/model/prepare')) {
		// fire-and-forget，状态通过 /api/model/status 轮询
		const concurrency = Math.max(1, Math.min(16, parseInt(query.get('concurrency') || '4', 10)));
		prepareModelBulk(dir, concurrency).catch((e) => {
			const s = getStatus(dir);
			s.stage = 'error';
			s.lastError = e instanceof Error ? e.message : String(e);
		});
		return {
			handled: true,
			status: 202,
			contentType: 'application/json',
			body: JSON.stringify({ ok: true, dir, message: '后台批量下载已启动，请轮询 /api/model/status' })
		};
	}
	if (u.endsWith('/api/model/ensure') && fileParam) {
		const r = await ensureChunkFile(dir, fileParam);
		return {
			handled: true,
			status: r.success ? 200 : 404,
			contentType: 'application/json',
			body: JSON.stringify(r)
		};
	}
	return { handled: false };
}
