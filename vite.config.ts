import { sveltekit } from '@sveltejs/kit/vite';
import { defineConfig, type Plugin } from 'vite';
import path from 'node:path';
import fs from 'node:fs';
import {
	ALLOWED_DIRS,
	handleModelApi,
	ensureChunkFile,
	getStatus,
	localPath,
	type ChunkDirName
} from './src/server/model-download-manager';

/**
 * 修复0（GitHub 上传准备）+ 自动下载修复：
 *
 * 模型分块目录已从 static/ 迁至项目根 downloaded_models/（gitignored）。
 * SvelteKit dev 只服务 static/，此插件把 /model-qwen3/*、/model-qwen3-4b/*、
 * /model-gpt2/* 请求映射到 downloaded_models/ 下，前端 URL 保持不变。
 *
 * ─── 新增：首次加载自动下载（修复 404）───
 * 当本地 downloaded_models/<dir>/<file> 缺失时，不再直接 404，而是：
 *   1) 先让 vite 中间件懒下载该单文件块（支持 HF / HF-mirror / MODEL_REMOTE_BASE 源，
 *      断点续传 + .part 临时文件，可恢复）。
 *   2) 下载完成后立即服务（流式返回），前端 fetch 看起来像一次普通请求（多了几十秒
 *      到几分钟的首次等待，具体取决于带宽）。
 *   3) 若单块懒下载失败（远程 404、连接问题），返回结构化 503 JSON 错误，前端
 *      modelLoader 据此调用 /api/model/prepare 触发后台批量下载，遮罩层改显示
 *      「服务器端准备中 X/Y 块」进度条（通过 /api/model/status 轮询）。
 *
 * 同时暴露：
 *   GET  /api/model/status?dir=model-qwen3      当前下载进度 JSON
 *   GET  /api/model/prepare?dir=model-qwen3&concurrency=4   触发后台批量下载（202 Accepted）
 *   GET  /api/model/ensure?dir=model-qwen3&file=qwen3.onnx.part0   懒下载单块
 *
 * 远程源优先级（覆盖默认 HF 仓库 / 开启国内加速）：
 *   MODEL_REMOTE_BASE=https://your.host/<repo>/resolve/main
 *   MODEL_HF_REPO=your-hf-user/qwen3-0.6b-explainer-onnx   （替换默认 yangzhiganlubobobing）
 *   MODEL_USE_CN_MIRROR=0   （关闭 hf-mirror.com，默认开启）
 */
function serveDownloadedModels(): Plugin {
	const BASE_PREFIXES = ['', '/transformer-explainer'];
	const DIR_PATTERN = ALLOWED_DIRS.join('|');

	async function sendFile(res: any, abs: string, rel: string): Promise<void> {
		const st = fs.statSync(abs);
		res.statusCode = 200;
		res.setHeader(
			'Content-Type',
			rel.endsWith('.json') ? 'application/json' : 'application/octet-stream'
		);
		res.setHeader('Content-Length', st.size);
		res.setHeader('Cache-Control', 'no-cache');
		fs.createReadStream(abs).pipe(res);
	}

	function sendJson(res: any, status: number, obj: unknown): void {
		const body = JSON.stringify(obj);
		res.statusCode = status;
		res.setHeader('Content-Type', 'application/json; charset=utf-8');
		res.setHeader('Content-Length', Buffer.byteLength(body));
		res.end(body);
	}

	return {
		name: 'serve-downloaded-models',
		configureServer(server) {
			// 先注册 /api/model/* 路由（精确匹配）
			server.middlewares.use(async (req, res, next) => {
				const url = req.url ?? '';
				if (url.startsWith('/api/model/')) {
					try {
						const result = await handleModelApi(url);
						if (result.handled) {
							sendJson(res, result.status ?? 200, result.body);
							return;
						}
					} catch (e) {
						sendJson(res, 500, {
							error: e instanceof Error ? e.message : String(e)
						});
						return;
					}
				}
				next();
			});

			// 再注册 /<model-dir>/<file> 分块服务 + 懒下载
			server.middlewares.use(async (req, res, next) => {
				const url = (req.url ?? '').split('?')[0];
				let matched: RegExpMatchArray | null = null;
				for (const prefix of BASE_PREFIXES) {
					const m = url.match(
						new RegExp(`^${prefix}/(${DIR_PATTERN})/([\\w.\\-]+)$`)
					);
					if (m) {
						matched = m;
						break;
					}
				}
				if (!matched) return next();
				const dir = matched[1] as ChunkDirName;
				const rel = decodeURIComponent(matched[2]);
				if (!/^[\w.\-]+$/.test(rel)) return next();
				const abs = localPath(dir, rel);

				// 1) 本地已有 → 直接返回
				try {
					const s = fs.statSync(abs);
					if (s.isFile() && s.size > 0) {
						await sendFile(res, abs, rel);
						return;
					}
				} catch {
					/* 本地不存在 */
				}

				// 2) 本地缺失 → 尝试自动下载（单块懒下载）
				//    浏览器 fetch 对模型分块会有超时，因此前端 modelLoader 识别 503
				//    时会改走「后台批量下载 + 轮询」路径。但小文件（chunks.json、
				//    首个小 part）直接在请求内同步完成即可。
				try {
					const startedAt = Date.now();
					const result = await ensureChunkFile(dir, rel);
					if (!result.success) {
						const s = getStatus(dir);
						sendJson(res, 503, {
							error: 'MODEL_CHUNK_NOT_AVAILABLE',
							message:
								(result.error ?? '远程未找到该分块或下载失败') +
								'（请确认已把预编译分块上传到 MODEL_HF_REPO/MODEL_REMOTE_BASE，' +
								'或本地已运行 export/chunk 脚本）',
							dir,
							file: rel,
							status: {
								stage: s.stage,
								downloaded: s.downloaded,
								total: s.total,
								lastError: s.lastError
							},
							hint:
								'客户端应调用 GET /api/model/prepare?dir=' +
								dir +
								' 触发后台批量下载，然后轮询 GET /api/model/status?dir=' +
								dir +
								' 直到 stage=ready。'
						});
						return;
					}
					const elapsed = Date.now() - startedAt;
					server.config.logger.info(
						`[model] ${rel} 自动下载完成 (${((fs.statSync(abs).size ?? 0) / 1024 / 1024).toFixed(1)}MB, ${elapsed}ms) -> ${abs}`
					);
					await sendFile(res, abs, rel);
				} catch (e) {
					server.config.logger.error(`[model] serve ${dir}/${rel} 异常: ${e}`);
					sendJson(res, 500, {
						error: 'SERVE_ERROR',
						message: e instanceof Error ? e.message : String(e)
					});
				}
			});
		}
	};
}

export default defineConfig({
	plugins: [serveDownloadedModels(), sveltekit()],
	css: {
		preprocessorOptions: {
			scss: {
				// Vite 6 使用现代 Sass API，需要 loadPaths 让 additionalData 中的
				// 项目根相对导入 'src/styles/variables.scss' 能被解析。
				loadPaths: [path.resolve(process.cwd(), 'src/styles')],
				additionalData: `@import 'variables.scss';`
			}
		}
	},
	server: {
		strictPort: true,
		port: 5173,
		host: '127.0.0.1',
		fs: {
			allow: ['..']
		},
		watch: {
			usePolling: true,
			interval: 100
		},
		hmr: {
			overlay: true
		}
	}
});
