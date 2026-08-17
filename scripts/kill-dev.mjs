/**
 * 清理残留的 dev server 进程，释放 5173 端口（及可能漂移到的 5174/5175）。
 *
 * 用法：npm run dev:kill
 *
 * 背景：strictPort:true 后，若 5173 已被占用，vite 会直接报错退出而非漂移。
 * 但开发中常有孤儿 node 进程（崩溃/HMR 残留/多终端启动）仍监听 5173，
 * 此时再启 dev 会失败。此脚本查找并终止监听 5173/5174/5175 的 node 进程。
 *
 * 仅终止监听这些端口的进程，不影响 VSCode/MCP/其他 node 进程。
 * 跨平台：Windows 用 netstat + taskkill；Linux/macOS 用 lsof/fuser。
 */
import { execSync } from 'node:child_process';
import os from 'node:os';

const PORTS = [5173, 5174, 5175];
const isWin = os.platform() === 'win32';

function findPidsOnPorts() {
	const pids = new Set();
	for (const port of PORTS) {
		try {
			if (isWin) {
				// netstat -ano | findstr :PORT，取 LISTENING 行的最后一列 PID
				const out = execSync(`netstat -ano | findstr :${port}`, {
					encoding: 'utf8',
					stdio: ['ignore', 'pipe', 'ignore']
				});
				for (const line of out.split(/\r?\n/)) {
					if (!line) continue;
					const parts = line.trim().split(/\s+/);
					if (parts.length < 5) continue;
					// 仅终止 LISTENING 状态的 socket（避免误杀到 5173 的客户端连接）
					if (parts[3] !== 'LISTENING') continue;
					const pid = parseInt(parts[parts.length - 1], 10);
					if (Number.isFinite(pid) && pid > 0) pids.add(pid);
				}
			} else {
				// lsof -ti :PORT 返回监听该端口的 PID 列表
				const out = execSync(`lsof -ti :${port} 2>/dev/null || true`, {
					encoding: 'utf8',
					stdio: ['ignore', 'pipe', 'ignore']
				});
				for (const line of out.split(/\r?\n/)) {
					const pid = parseInt(line, 10);
					if (Number.isFinite(pid) && pid > 0) pids.add(pid);
				}
			}
		} catch {
			// netstat/findstr 无匹配会返回非零，忽略
		}
	}
	return [...pids];
}

function killPids(pids) {
	for (const pid of pids) {
		try {
			if (isWin) {
				execSync(`taskkill /PID ${pid} /F`, { stdio: 'ignore' });
			} else {
				process.kill(pid, 'SIGTERM');
			}
			console.log(`  ✓ 已终止 PID ${pid}`);
		} catch (e) {
			console.log(`  · PID ${pid} 终止失败（可能已退出）：${e.message}`);
		}
	}
}

console.log('[dev:kill] 扫描端口 5173/5174/5175 上的监听进程...');
const pids = findPidsOnPorts();
if (pids.length === 0) {
	console.log('[dev:kill] 未发现占用进程，端口已空闲。');
	process.exit(0);
}
console.log(`[dev:kill] 发现 ${pids.length} 个进程：${pids.join(', ')}`);
killPids(pids);
console.log('[dev:kill] 完成。');
