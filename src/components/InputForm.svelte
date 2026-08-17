<script lang="ts">
	import Temperature from './Temperature.svelte';
	import { fly } from 'svelte/transition';

	import { ChevronDownOutline } from 'flowbite-svelte-icons';
	import {
		inputText,
		isModelRunning,
		predictedToken,
		isFetchingModel,
		modelSession,
		expandedBlock,
		isLoaded,
		isMobile,
		weightPopover,
		sampling,
		attentionHeadIdx,
		blockIdx,
		temperature,
		tokenIds,
		userId,
		genMode,
		genTokenCount,
		continuationExamples,
		chatExamples,
		multiTokenResult,
		genProgress,
		chatHistory,
		chatGenerationRequested,
		pendingAssistantNew,
		chatTurnEnded,
		forceSingleToken,
		attentionObservation,
		modelMeta
	} from '~/store';
	import LoadingDots from './common/LoadingDots.svelte';
	import classNames from 'classnames';
	import Sampling from './Sampling.svelte';
	import { completeCurrentAnimation } from '~/utils/animation';
	import { textPages } from '~/utils/textbookPages';
	import { clearModelData } from '~/utils/data';
	import AttentionPanel from './AttentionPanel.svelte';

	let inputRef: HTMLDivElement;
	let predictRef: HTMLDivElement;
	let chatDialogRef: HTMLDivElement;
	// Req 1：对话面板折叠状态。面板悬浮于输入框下方，不挤占顶行控件。
	// 切换到对话模式时自动展开；用户可点击「对话」按钮折叠/展开。
	let chatPanelOpen = false;

	// 修复1：回合结束后的「等待输入」视觉提示状态（输入框橙色脉冲 + 提示文案）。
	// 用户开始输入或提交新消息后清除；由 awaitInputTimer 定时自动消失。
	let awaitInputHint = false;
	let awaitInputTimer: ReturnType<typeof setTimeout> | null = null;
	// 修复1b：短暂浮窗文字提示（toast）—— 脉冲边框 + 底部小字之外，再在输入框上方
	// 弹出一枚带图标的浮窗 2.6s，明确告知「需要输入新内容才可继续」，避免用户
	// 只看到黄框闪烁却不明所以。
	let toastVisible = false;
	let toastTimer: ReturnType<typeof setTimeout> | null = null;
	const showToast = () => {
		toastVisible = true;
		if (toastTimer) clearTimeout(toastTimer);
		toastTimer = setTimeout(() => (toastVisible = false), 2600);
	};
	const showAwaitInputHint = () => {
		awaitInputHint = true;
		if (awaitInputTimer) clearTimeout(awaitInputTimer);
		// 提示保留 5s；即便超时未输入，chatTurnEnded 守卫依然阻拦（提示可由再次点击唤起）
		awaitInputTimer = setTimeout(() => (awaitInputHint = false), 5000);
		showToast();
	};
	const clearAwaitInputHint = () => {
		if (awaitInputTimer) {
			clearTimeout(awaitInputTimer);
			awaitInputTimer = null;
		}
		awaitInputHint = false;
	};

	// manualEdited 标志位：用户手动修改输入框后置 true，清空 predictedTokenTemp。
	// onFocusInput 仅在 !manualEdited 时合并 predictedTokenTemp，避免「用户改输入 → 点生成
	// → 旧预测被错误拼到新输入后」的 bug。handleSubmit/handleRefresh/multiTokenResult 完成后重置。
	let manualEdited = false;

	// 续写模式下输入同步的防抖计时器（Req 1）
	let inputSyncTimer: ReturnType<typeof setTimeout> | null = null;

	// inputTextTemp / predictedTokenTemp 必须用 let 显式声明并初始化：
	// reactive 语句在首次 SSR 渲染前可能未触发，未声明会导致 ReferenceError(500)。
	let inputTextTemp = continuationExamples[0];
	let predictedTokenTemp = '';
	$: predictedTokenTemp = $predictedToken?.token || '';

	// 对话模式：累积的「问题 + 已生成回答」上下文，作为下一次推理的 input。
	// 空输入点生成时，用 chatContext 续接回答。
	//
	// Req 3 修复：chatContext 使用 Qwen3 ChatML 格式（<|im_start|>role\n...<|im_end|>），
	// 让模型正确区分 user/assistant 角色。原实现仅用 raw text 拼接（question\nanswer\nquestion2），
	// 模型将其视为文本补全任务，在问题后生成「：」等格式字符而非直接回答。
	// ChatML 格式：<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{Q}<|im_end|>\n<|im_start|>assistant\n{A}<|im_end|>\n...
	// 末尾的 <|im_start|>assistant\n（无 <|im_end|>）触发模型生成 assistant 回答。
	let chatContext = '';

	// 从 chatHistory 构建 ChatML 格式的上下文字符串（不含末尾的 assistant 提示）。
	// Req 8：取消 system prompt 以节约对话模式 token。
	// Qwen3 已经过对话训练，user/assistant 角色交替足以触发回答，无需额外的 system 段。
	// 移除后每次请求节省约 30 token（system 段 + 包裹标记），让用户在有限上下文窗口内多轮对话。
	const buildChatML = (history: { role: string; text: string }[]): string => {
		let ctx = '';
		for (const msg of history) {
			const role = msg.role === 'user' ? 'user' : 'assistant';
			ctx += `<|im_start|>${role}\n${msg.text}<|im_end|>\n`;
		}
		return ctx;
	};

	// Req 4：移除原 12 词 wordLimit —— Qwen3-0.6B 上下文窗口 32768 token，12 词限制是原 GPT-2
	// 演示遗留，会在 x100 生成后（输入框累积生成文本）误判超限、禁用 Generate 按钮，
	// 导致用户「切换 x10 后点生成无反应」的体验，与「仍按旧数量生成」的描述一致。
	// 中文按空格分词恒为 1 词，限制实际只针对英文；这里彻底关闭以避免误判。
	const wordLimit = 12;
	$: exceedLimit = false;

	// 同步输入框内容到 inputText store。
	// 续写模式下 inputText 变化会触发 runModelOrCache 续写下个 token（无对话守卫）。
	// 对话模式由 onInput 直接 return，不走此函数（Req 4：不实时刷新网络）。
	// Req 3：防抖时长随 genTokenCount 缩放——×1=500ms、×10≈5s、×100 封顶 8s。
	// 删除/修改单个 token 不会立即刷新，给用户足够的编辑窗口，避免与生成竞速导致文本混乱。
	const syncInputToStore = (immediate = false) => {
		if (inputSyncTimer) {
			clearTimeout(inputSyncTimer);
			inputSyncTimer = null;
		}
		const doSync = () => {
			const next = inputTextTemp.trim();
			inputText.update((prev) => (prev === next ? next + ' ' : next));
		};
		if (immediate) {
			doSync();
		} else {
			const delay = Math.min(500 * $genTokenCount, 8000);
			inputSyncTimer = setTimeout(doSync, delay);
		}
	};

	// onFocusInput：续写模式下合并 predictedTokenTemp 到输入框（仅当用户未手动编辑时）。
	// Req 3①：不做 [\s\n]+ → ' ' 的空格规范化（会在上一字位置错误插入空格）。
	// 若 predictedTokenTemp 有前导空格且输入不以空白结尾，去除前导空格（BPE "Ġ" 前缀）。
	// 对话模式不合并预测（问答分离）。
	const onFocusInput = () => {
		if ($genMode !== 'continuation') return;
		if (manualEdited) return;
		if (!predictedTokenTemp) return;
		const endsWithSpace = inputTextTemp.length > 0 && /\s$/.test(inputTextTemp);
		const predicted = endsWithSpace
			? predictedTokenTemp
			: predictedTokenTemp.replace(/^\s+/, '');
		inputTextTemp = inputTextTemp + predicted;
		predictedTokenTemp = '';
		if (inputRef) inputRef.innerText = inputTextTemp;
	};

	const onInput = () => {
		inputTextTemp = inputRef.innerText;
		// 用户手动编辑：清空预测、置 manualEdited
		manualEdited = true;
		predictedTokenTemp = '';
		// 修复1：用户开始输入 → 清除「等待新输入」视觉提示（守卫由提交时的空输入判断）
		if (awaitInputHint) clearAwaitInputHint();
		// Req 4：对话模式不实时刷新网络——否则防抖同步会触发 tokenizeOnly，
		// 用输入框部分内容覆盖 chatContext 的 token 条。对话模式网络仅在点击「生成」时更新。
		if ($genMode === 'chat') return;
		syncInputToStore();
	};

	// 切换生成模式（续写 / 对话）
	// 切换时清空当前输入并加载该模式的第一个示例。
	// Req 3②：对话模式不自动触发模型生成（chatGenerationRequested 守卫拦截），
	// 只把示例填入输入框并分词；续写模式则正常触发续写推理。
	const onSwitchMode = (mode: 'continuation' | 'chat') => {
		if ($isModelRunning || mode === $genMode) return;
		if (inputSyncTimer) {
			clearTimeout(inputSyncTimer);
			inputSyncTimer = null;
		}
		genMode.set(mode);
		predictedTokenTemp = '';
		manualEdited = false;
		// 切换模式时重置对话上下文与历史，避免串模式污染
		chatContext = '';
		chatHistory.set([]);
		chatGenerationRequested.set(false);
		pendingAssistantNew.set(false);
		chatTurnEnded.set(false); // 修复1：回合结束状态随模式重置
		clearAwaitInputHint();
		// Req 4：清空旧模型输出（注意力矩阵/logits/概率/预测词元），
		// 避免上一模式的网络形状残留到新模式。续写模式会立即重新推理填充，
		// 对话模式保持空白直到用户点「生成」。
		clearModelData();
		const examples = mode === 'chat' ? chatExamples : continuationExamples;
		const newExample = examples[0];
		// Req 6 修复：不再直接写 inputRef.innerText —— contenteditable 已由
		// {#key $genMode} 重建，Svelte 会用此处的 inputTextTemp 渲染新节点内容；
		// 直接 innerText 赋值会替换掉刚创建的 Svelte 文本节点，让后续响应式
		// 更新再次失效（回到「切换后内容不刷新」的旧 bug）。
		inputTextTemp = newExample;
		// 立即同步：续写模式触发续写推理；对话模式因守卫只分词
		inputText.update((prev) => (prev === newExample.trim() ? newExample + ' ' : newExample.trim()));
		// Req 1：切换到对话模式时自动展开对话面板；切换到续写模式时折叠
		chatPanelOpen = mode === 'chat';
	};

	// Req 1：点击「对话」按钮 —— 已在对话模式则折叠/展开面板，否则切换到对话模式
	const onChatModeClick = () => {
		if ($genMode === 'chat') {
			chatPanelOpen = !chatPanelOpen;
		} else {
			onSwitchMode('chat');
		}
	};

	const handleSubmit = () => {
		// Complete any running animation before starting new generation
		completeCurrentAnimation();

		// 清除待触发的防抖同步，避免与本次显式提交冲突
		if (inputSyncTimer) {
			clearTimeout(inputSyncTimer);
			inputSyncTimer = null;
		}

		setTimeout(() => {
			textPages.find((page) => page.id === 'how-transformers-work')?.complete?.();

			if ($genMode === 'chat') {
				// ---- 对话模式 ----
				// 有输入：追加 user 消息，用 ChatML 重建 chatContext，清空输入框，新建 assistant 气泡
				// 无输入：续接上一轮回答（chatContext 不变，追加生成 token 到 assistant 气泡）
				const userText = inputTextTemp.trim();
				// 修复1：回合已结束（chatTurnEnded）且无新输入 —— 阻拦续写。
				// 否则模型会从 chatContext 尾部的 <|im_end|> 之后继续生成
				// 下一轮 user/other 角色内容（"Human:" 等），污染对话。
				if (!userText && $chatTurnEnded) {
					showAwaitInputHint();
					inputRef?.focus();
					return;
				}
				if (userText) {
					clearAwaitInputHint();
					chatTurnEnded.set(false);
					chatHistory.update((h) => [...h, { role: 'user', text: userText }]);
						// Req 3：用 ChatML 格式重建 chatContext（含完整对话历史 + <|im_start|>assistant\n 提示）
						// 关闭思考链（Qwen3 no-think 预填）：assistant 段先置空 <think>\n\n</think> 块，
						// 模型跳过 <think>…</think> 罗里吧嗦的推理直接给答案（Qwen3 官方推荐做法）。
						chatContext =
							buildChatML([...$chatHistory]) +
							'<|im_start|>assistant\n<think>\n\n</think>\n\n';
						inputTextTemp = '';
						if (inputRef) inputRef.innerText = '';
						pendingAssistantNew.set(true);
					} else {
						pendingAssistantNew.set(false);
					}
					// chatContext 作为模型输入；放行对话推理
					// 不 trim：保留生成 token 的尾部空白（空格/换行），否则续接生成时模型
					// 会再次生成同样的空白 token，陷入「只生成空格」循环。
					const next = chatContext;
				// 必须在 inputText.update 之前 set(true)：inputText 订阅会同步触发
				// runModelOrCache，若此时 chatGenerationRequested 仍为 false，对话守卫会
				// 提前 return（只分词不推理），导致 assistant 消息永远不生成。
				chatGenerationRequested.set(true);
				inputText.update((prev) => (prev === next ? next + ' ' : next));
			} else {
				// ---- 续写模式 ----
				// 用户点"生成"时，若未手动编辑，先合并预测 token
				onFocusInput();
				const next = inputTextTemp.trim();
				inputText.update((prev) => (prev === next ? next + ' ' : next));
			}

			manualEdited = false;

			window.dataLayer?.push({
				event: 'generate-next-token',
				attn_head_num: $attentionHeadIdx,
				transformer_block_num: $blockIdx,
				sampling_type: $sampling.type,
				sampling_value: $sampling.value,
				temperature_value: $temperature,
				current_token_length: $tokenIds.length,
				input_word_count: inputTextTemp
					.trim()
					.split(/\s+/)
					.filter((word) => word.length > 0).length,
				gen_mode: $genMode,
				gen_token_count: $genTokenCount,
				user_id: $userId
			});
		}, 0);
	};

	// Req 3③：刷新重置按钮 —— 重置大模型对话与输入框。
	// 续写模式与对话模式输入框都清空（含默认示例），对话历史/上下文重置。
	// 用 inputText.update(prev => prev===''?' ':'') 强制触发订阅，空输入守卫清空 token 条。
	const handleRefresh = () => {
		if ($isModelRunning) return;
		completeCurrentAnimation();
		if (inputSyncTimer) {
			clearTimeout(inputSyncTimer);
			inputSyncTimer = null;
		}
		predictedTokenTemp = '';
		manualEdited = false;
		chatContext = '';
		chatHistory.set([]);
		chatGenerationRequested.set(false);
		pendingAssistantNew.set(false);
		chatTurnEnded.set(false); // 修复1：刷新重置回合结束状态
		clearAwaitInputHint();
		forceSingleToken.set(false);
		// Req 4：清空模型输出，避免重置后网络演示保留旧形状
		clearModelData();
		inputTextTemp = '';
		if (inputRef) inputRef.innerText = '';
		// 强制触发空输入守卫：prev==='' 时设为 ' '（单空格，会被 trim 为空），否则设为 ''
		inputText.update((prev) => (prev === '' ? ' ' : ''));
		// Req 1：刷新时若处于对话模式则保持面板展开（仅清空内容）
		if ($genMode === 'chat') chatPanelOpen = true;
	};

	const handleKeyDown = (e: KeyboardEvent) => {
		if (e.key === 'Enter' && $genMode === 'continuation') {
			e.preventDefault();
			if (disabled || exceedLimit) return;
			handleSubmit();
			return;
		}
		// 对话模式下 Enter 允许换行（不触发提交）；任何按键都视为手动编辑
		if (e.key !== 'Tab') manualEdited = true;
	};

	// Req 3⑤：TAB 补全 —— 续写模式下按 Tab 接纳下一个预测 token，可多次按实现丝滑续写。
	// 模型生成步骤未完毕时冷却（isModelRunning=true 或无预测时不响应）。
	// forceSingleToken 保证 TAB 只生成 1 个词元，不受 ×N 影响。
	const handleTabComplete = () => {
		if ($genMode !== 'continuation') return;
		if ($isModelRunning) return;
		if (!predictedTokenTemp) return;
		// 合并预测（与 onFocusInput 一致的前导空格处理）
		const endsWithSpace = inputTextTemp.length > 0 && /\s$/.test(inputTextTemp);
		const predicted = endsWithSpace
			? predictedTokenTemp
			: predictedTokenTemp.replace(/^\s+/, '');
		inputTextTemp = inputTextTemp + predicted;
		predictedTokenTemp = '';
		manualEdited = false;
		if (inputRef) inputRef.innerText = inputTextTemp;
		// 强制只生成 1 个 token
		forceSingleToken.set(true);
		const next = inputTextTemp.trim();
		inputText.update((prev) => (prev === next ? next + ' ' : next));
		// 保持焦点在输入框末尾，便于连续按 TAB
		requestAnimationFrame(() => {
			if (inputRef) {
				inputRef.focus();
				moveCursorToEnd(inputRef);
			}
		});
	};

	// 全局 TAB 监听：点击「生成」后焦点在按钮上，仅绑定输入框的 keydown 不会触发。
	// 排除 INPUT 元素（自定义词元数输入框）以免干扰 Tab 键导航。
	const onGlobalKeydown = (e: KeyboardEvent) => {
		if (e.key !== 'Tab') return;
		const target = e.target as HTMLElement;
		if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA')) return;
		if ($genMode !== 'continuation') return;
		if ($isModelRunning) return;
		if (!predictedTokenTemp) return;
		e.preventDefault();
		handleTabComplete();
	};

	// token 数量下拉控件
	// Req 3：移除「自定义」二级层级——打开下拉时直接显示数字输入控件（与预设并排）。
	let tokenCountDropdownOpen = false;
	let tokenCountDropdownRef: HTMLDivElement;
	let customTokenCount = '';
	const tokenCountPresets = [1, 10, 100];
	$: selectedTokenCount = $genTokenCount;

	// 用透明 backdrop 拦截外部点击关闭下拉。
	// 不用 <svelte:window on:click>：与按钮 click 有竞态（即使 stopPropagation 也不可靠）。
	const onBackdropClick = () => {
		tokenCountDropdownOpen = false;
	};

	const toggleTokenCountDropdown = () => {
		tokenCountDropdownOpen = !tokenCountDropdownOpen;
		// Req 3：打开时同步当前值到输入框，方便直接修改
		if (tokenCountDropdownOpen) {
			customTokenCount = String($genTokenCount);
		}
	};

	const onSelectTokenCount = (n: number) => {
		genTokenCount.set(n);
		tokenCountDropdownOpen = false;
	};

	// Req 3：输入框失焦或回车即确认；非法值静默忽略（保持原 genTokenCount）
	const onConfirmCustomTokenCount = () => {
		const n = parseInt(customTokenCount, 10);
		if (!isNaN(n) && n >= 1 && n <= 500) {
			genTokenCount.set(n);
		}
		tokenCountDropdownOpen = false;
	};

	const onCustomInputKeydown = (e: KeyboardEvent) => {
		if (e.key === 'Enter') {
			e.preventDefault();
			onConfirmCustomTokenCount();
		} else if (e.key === 'Escape') {
			e.preventDefault();
			tokenCountDropdownOpen = false;
		}
		e.stopPropagation();
	};

	const moveCursorToEnd = (element: HTMLElement) => {
		const range = document.createRange();
		const sel = window.getSelection();
		if (!sel) return;
		range.selectNodeContents(element);
		range.collapse(false);
		sel.removeAllRanges();
		sel.addRange(range);
		element.focus();
	};

	$: isLoading = $isFetchingModel || $isModelRunning;
	$: disabled =
		$isFetchingModel ||
		$expandedBlock.id !== null ||
		!!$weightPopover;
	$: selectDisabled = $isModelRunning || $expandedBlock.id !== null || !!$weightPopover;
	$: parameterDisabled = !!$weightPopover;

	// 多 token 生成完成（对象结构）：续写模式用 fullText 更新输入框；对话模式用 appendedText
	// 追加 assistant 消息（pendingAssistantNew=true 新建，false 续接上一条）。
	// 完成后重置 manualEdited / chatGenerationRequested / pendingAssistantNew。
	$: if ($multiTokenResult !== null) {
		const result = $multiTokenResult;
		if ($genMode === 'chat') {
			// Req 3：剥离 <|im_end|> / <|endoftext|> 及其后的内容（模型已结束回答）。
		// 模型在回答末尾生成结束标记（Qwen3-Instruct 用 <|im_end|>，base 风格用 <|endoftext|>），
		// 生成循环已在结束标记处提前停止（autoRegressiveGenerate Req 1），此处再兜底截断，
		// 保持对话历史和 chatContext 干净（appendedText 是本轮生成文本，第一个结束标记
		// 是 assistant 的结束标记）。
		// 关闭思考链配套（Req 1③）：同时剥离 <think>…</think> 块、残留 think 标签与
		// 前导换行 —— 即使预填失效模型仍输出思考，聊天框也看不到标签和空行。
		const cleanAppended = result.appendedText
			.replace(/<\|im_end\|>[\s\S]*$/, '')
			.replace(/<\|endoftext\|>[\s\S]*$/, '')
			.replace(/<think>[\s\S]*?<\/think>/g, '')
			.replace(/<think>[\s\S]*$/, '')
			.replace(/<\/?think>/g, '')
			.replace(/^[\s\n]+/, '');
			// 对话模式：把生成文本作为 assistant 回答
			if ($pendingAssistantNew) {
				chatHistory.update((h) => [...h, { role: 'assistant', text: cleanAppended }]);
			} else {
				// 续接上一条 assistant 消息
				chatHistory.update((h) => {
					if (h.length === 0) return [...h, { role: 'assistant', text: cleanAppended }];
					const last = h[h.length - 1];
					if (last.role === 'assistant') {
						return [...h.slice(0, -1), { role: 'assistant', text: last.text + cleanAppended }];
					}
					return [...h, { role: 'assistant', text: cleanAppended }];
				});
			}
			// Req 5 修复：chatContext 必须保留 input + assistant 的结束标记，
		// 不能在 fullText 全文里取「第一个 <|im_end|>」截断 —— 那会切到 user 段的 <|im_end|>，
		// 导致 2 轮起 chatContext 丢失前一轮的 assistant 回答，token 序列错乱、注意力面板缺 token。
		// 正确做法：在 appendedText 中找第一个结束标记（assistant 的），统一归一为 <|im_end|>\n
		// （模型若用 <|endoftext|> 结束也转成 ChatML 的 <|im_end|>，保持后续轮次格式一致）；
		// 若无结束标记则保留 fullText（续接生成）。
		const cleanAppendedWithEnd = result.appendedText
			.replace(/<\|endoftext\|>[\s\S]*$/, '<|im_end|>\n')
			.replace(/<\|im_end\|>[\s\S]*$/, '<|im_end|>\n');
			const inputLen = result.fullText.length - result.appendedText.length;
			chatContext = result.fullText.slice(0, inputLen) + cleanAppendedWithEnd;
			// 修复1：本轮生成含结束标记 → 回合结束，等待用户新输入。
			// 视觉提示由 handleSubmit 阻拦时唤起（不在生成完成时打断用户阅读）。
			chatTurnEnded.set(/<\|im_end\|>|<\|endoftext\|>/.test(result.appendedText));
			if (/<\|im_end\|>|<\|endoftext\|>/.test(result.appendedText)) {
				showAwaitInputHint();
			}
		} else {
			// 续写模式：用完整文本填回输入框
			inputTextTemp = result.fullText;
			if (inputRef) inputRef.innerText = result.fullText;
		}
		predictedTokenTemp = '';
		manualEdited = false;
		chatGenerationRequested.set(false);
		pendingAssistantNew.set(false);
		multiTokenResult.set(null);
	}

	// isModelRunning 转换为 false 时（生成结束）兜底重置对话请求标志
	let prevRunning = false;
	$: if (prevRunning && !$isModelRunning) {
		chatGenerationRequested.set(false);
		pendingAssistantNew.set(false);
	}
	$: prevRunning = $isModelRunning;

	// 对话历史变化时，自动滚动到底部。
	// Req 2 修复：原条件 `$chatHistory.length >= 0` 恒为 true，导致每次响应式更新都强制滚到底，
	// 用户无法向上翻找历史。改为：
	//  1. 仅当最后一条消息文本变化（新消息或续接生成）时才自动滚动
	//  2. 若用户已向上滚动（userScrolledUp=true），不自动滚动，尊重用户的阅读位置
	//  3. 用户滚回底部附近时自动重置 userScrolledUp，恢复自动跟随
	let prevLastMsgTextLen = 0;
	let userScrolledUp = false;
	const onChatDialogScroll = () => {
		if (!chatDialogRef) return;
		const distFromBottom =
			chatDialogRef.scrollHeight - chatDialogRef.scrollTop - chatDialogRef.clientHeight;
		userScrolledUp = distFromBottom > 40;
	};
	$: if (chatDialogRef && $chatHistory) {
		const lastMsg = $chatHistory[$chatHistory.length - 1];
		const currentLastLen = lastMsg ? lastMsg.text.length : 0;
		if (currentLastLen !== prevLastMsgTextLen) {
			prevLastMsgTextLen = currentLastLen;
			if (!userScrolledUp) {
				if (typeof requestAnimationFrame !== 'undefined') {
					requestAnimationFrame(() => {
						if (chatDialogRef) chatDialogRef.scrollTop = chatDialogRef.scrollHeight;
					});
				}
			}
		}
	}

	// Req 3：对话模式下输入框自适应高度。contenteditable 内容变化时调整高度。
	$: if (inputRef && $genMode) {
		// 响应模式切换：重置高度，让浏览器重新计算
		adjustInputHeight();
	}
	$: if (inputRef && inputTextTemp) {
		// 内容变化时调整高度
		adjustInputHeight();
	}
	function adjustInputHeight() {
		if (!inputRef) return;
		if ($genMode === 'chat') {
			// 对话模式：允许换行，自适应高度（最多 6 行约 9rem）
			inputRef.style.height = 'auto';
			inputRef.style.height = `${Math.min(inputRef.scrollHeight, 144)}px`;
		} else {
			// 续写模式：单行，固定高度
			inputRef.style.height = '';
		}
	}
</script>

<svelte:window on:keydown={onGlobalKeydown} />

<div class="input-area" data-click="input-area" class:chat-mode={$genMode === 'chat'}>
	<form class="input-form" data-click="input-form" on:submit|preventDefault={handleSubmit}>
		<!-- 模式切换：续写 / 对话 -->
		<div class="mode-switch" role="tablist">
			<button
				type="button"
				class="mode-btn"
				class:active={$genMode === 'continuation'}
				on:click={() => onSwitchMode('continuation')}
				disabled={selectDisabled}
				title="续写模式：输入半句，模型预测下一个词元"
				data-click="mode-continuation"
			>续写</button>
			<button
				type="button"
				class="mode-btn"
				class:active={$genMode === 'chat'}
				on:click={onChatModeClick}
				disabled={selectDisabled}
				title={$genMode === 'chat' ? '对话模式：点击折叠/展开对话面板' : '对话模式：输入完整问题，模型生成回答'}
				data-click="mode-chat"
				aria-expanded={$genMode === 'chat' ? chatPanelOpen : undefined}
			>
				对话
				{#if $genMode === 'chat'}
					<svg class="mode-chevron" class:open={chatPanelOpen} viewBox="0 0 24 24" width="10" height="10" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
						<polyline points="6 9 12 15 18 9" />
					</svg>
				{/if}
			</button>
		</div>

		<div
			data-click="text-input"
			class="input-container"
			class:disabled
			class:chat-mode={$genMode === 'chat'}
			class:await-input={awaitInputHint && $genMode === 'chat'}
			class:tab-hint-on={!$isModelRunning && $genMode === 'continuation' && predictedTokenTemp}
			role="none"
			on:keydown={(e) => {
			// Req 4 修复：Tab 不拦截 —— svelte:window 的全局 Tab 补全监听依赖冒泡，
			// 此处 stopPropagation 会把 Tab 事件截断在容器层，导致按 Tab 无法接纳预测词元。
			if (e.key !== 'Tab') e.stopPropagation();
			inputRef.focus();
		}}
			on:click={(e) => {
				e.stopPropagation();
				inputRef.focus();
			}}
		>
			<div class="editable w-full">
			<!-- Req 6 修复：{#key $genMode} 在模式切换时强制重建 contenteditable DOM。
			     根因：用户编辑或直接 innerText 赋值会替换掉 Svelte 管理的文本节点，
			     此后 inputTextTemp 的响应式更新写到游离节点上，文本框内容永不刷新
			     （表现为切换模式后输入框仍显示上一模式的内容）。key 重建保证新 DOM
			     带全新文本节点，onSwitchMode 设置的示例文本可靠渲染。 -->
			{#key $genMode}
				<div
					bind:this={inputRef}
					contenteditable={!disabled && !$isModelRunning}
					class="text-box"
					class:multiline={$genMode === 'chat'}
					class:locked={$isModelRunning}
					tabindex="0"
					placeholder={$genMode === 'chat'
					? $chatTurnEnded
						? '本轮回答已结束，输入新消息继续对话…'
						: '输入完整问题，模型将生成回答…'
					: '输入你自己的文本'}
					on:focus={onFocusInput}
					on:input={onInput}
					on:keydown={handleKeyDown}
					on:click={(e) => {
						e.stopPropagation();
					}}
					role="textbox"
					aria-multiline={$genMode === 'chat'}
					aria-label="输入文本"
				>
					{inputTextTemp}
				</div>
			{/key}
				{#if !$isModelRunning && $genMode === 'continuation'}
					<div
						bind:this={predictRef}
						class="predicted"
						role="none"
						on:click={(e) => {
							e.stopPropagation();
							onFocusInput();
							inputRef.focus();
							moveCursorToEnd(inputRef);
						}}
					>
						<span>{predictedTokenTemp}</span>
					</div>
				{/if}
			</div>
			<!-- Req 5：TAB 提示改为输入框右端悬浮（绝对定位），不再夹在输入框中间阻拦内容 -->
			{#if !$isModelRunning && $genMode === 'continuation' && predictedTokenTemp}
				<kbd class="tab-hint" title="按 Tab 接纳预测词元">Tab</kbd>
			{/if}
			{#if $isModelRunning}
				<div class="loading"><LoadingDots /></div>
			{/if}
			{#if $isMobile}
				<span class="helper-text"
					>请使用桌面端直接输入 Qwen3-0.6B 提示文本。</span
				>
			{:else if $isLoaded && $isFetchingModel}
			<span class="helper-text"
				>{$modelMeta?.name ?? 'Qwen3-0.6B'} 模型正在加载，可先输入文本；中文推理需等待加载完成。</span
			>
			{:else if exceedLimit}
			<span class="helper-text">最多可输入 {wordLimit} 个词。</span>
		{:else if awaitInputHint && $genMode === 'chat'}
			<!-- 修复1：回合结束视觉阻拦提示 —— 等待用户新输入才放行续写 -->
			<span class="helper-text await-input-text"
				>本轮回答已结束 · 请输入新消息后再点「生成」继续对话</span
			>
		{:else if $genProgress}
				<span class="helper-text progress-text"
					>生成中 {$genProgress.step}/{$genProgress.total}
					{#if $genProgress.appendedText}· 已生成：{$genProgress.appendedText.slice(-12)}{/if}
				</span>
			{:else if $genTokenCount > 1}
				<span class="helper-text"
					>将一次性生成 {$genTokenCount} 个词元{$genMode === 'chat' ? '（回答）' : '（续写）'}。</span
				>
			{/if}

			<!-- 对话模式 —— 对话记录与注意力观察分列两个独立面板，悬浮于输入框下方 -->
			{#if $genMode === 'chat' && chatPanelOpen}
				<div class="chat-panels" on:click|stopPropagation on:keydown|stopPropagation|preventDefault>
					<!-- 对话记录面板 -->
					<div class="chat-dialog chat-records-panel">
						<div class="chat-dialog-head">
							<span class="chat-dialog-title">对话记录 · {$chatHistory.length} 条</span>
							<button
								type="button"
								class="chat-collapse-btn"
								on:click|stopPropagation={() => (chatPanelOpen = false)}
								title="收起对话面板"
								aria-label="收起对话"
							>▾</button>
						</div>
						<div class="chat-dialog-body" bind:this={chatDialogRef} on:scroll={onChatDialogScroll}>
							{#if $chatHistory.length === 0}
								<div class="chat-empty">输入问题后点击「生成」开始对话。</div>
							{/if}
							{#each $chatHistory as msg, i (i)}
								<div class="chat-msg {msg.role}">
									<div class="chat-bubble">{msg.text}</div>
								</div>
							{/each}
						</div>
					</div>
					<!-- 上下文关系 / 文本自身信息 面板（InfoLens 风格：与对话记录 token 同步）。
					     embedded=true 去边框，由 .chat-dialog 提供单层边框。 -->
					{#if $attentionObservation}
						<div class="chat-dialog chat-attn-panel">
							<div class="chat-dialog-head">
								<span class="chat-dialog-title">上下文关系 / 文本自身信息</span>
							</div>
							<div class="chat-dialog-body attn-body">
								<AttentionPanel mode="chat" embedded={true} />
							</div>
						</div>
					{/if}
				</div>
			{/if}

			<!-- 续写模式：上下文关系 / 文本自身信息 面板（悬浮于输入框下方，embedded 单层边框） -->
			{#if $genMode === 'continuation' && $attentionObservation}
				<div class="chat-dialog demo-panel" on:click|stopPropagation on:keydown|stopPropagation|preventDefault>
					<div class="chat-dialog-head">
						<span class="chat-dialog-title">上下文关系 / 文本自身信息</span>
					</div>
					<div class="chat-dialog-body demo-body">
						<AttentionPanel mode="continuation" embedded={true} />
					</div>
				</div>
			{/if}
		</div>

		<!-- Req 4/5：操作按钮组 [生成][×N▾][↻刷新] -->
		<div class="action-group">
			<button
				data-click="generate-btn"
				disabled={disabled || exceedLimit}
				class={classNames('generate-button', {
					disabled: disabled || exceedLimit,
					active: !(disabled || exceedLimit)
				})}
				type="submit"
				title={$genMode === 'chat'
					? '生成/续写回答（输入框有内容则发送为新问题，空则续写当前回答）'
					: '生成下一个词元（按当前输入框内容）'}
			>
				生成
			</button>

			<!-- ×N 下拉：选择自回归生成词元数量 1/10/100/自定义 -->
			<div class="token-count-wrapper" bind:this={tokenCountDropdownRef}>
				<button
					type="button"
					class="token-count-btn"
					disabled={selectDisabled}
					on:click|stopPropagation={toggleTokenCountDropdown}
					title="选择一次性生成的词元数量"
					data-click="token-count-btn"
				>
					<span class="token-count-label">×{selectedTokenCount}</span>
					<ChevronDownOutline class="pointer-events-none h-3 w-3 text-gray-500" />
				</button>
				{#if tokenCountDropdownOpen}
					<!-- 透明 backdrop：拦截外部点击关闭下拉 -->
					<div class="dropdown-backdrop" on:click|stopPropagation={onBackdropClick}></div>
					<div class="custom-dropdown-menu token-count-dropdown">
						<!-- Req 3：预设快捷按钮（1/10/100），点击即选 -->
						{#each tokenCountPresets as n}
							<button
								type="button"
								class="custom-dropdown-item {$genTokenCount === n ? 'active' : ''}"
								on:click={() => onSelectTokenCount(n)}
							>
								<span class="token-count-item">生成 {n} 个词元</span>
								{#if $genTokenCount === n}<span class="check">✓</span>{/if}
							</button>
						{/each}
						<!-- Req 3：直接显示数字输入控件（移除原「自定义…」二级层级与「自定义」文字标签）。
						     Req 3②：placeholder 去掉「自定义」3 字，仅留取值范围提示；输入框给定 min-width
						     避免被「确定」按钮挤压。 -->
						<div class="custom-input-row">
							<input
								type="number"
								min="1"
								max="500"
								bind:value={customTokenCount}
								on:keydown={onCustomInputKeydown}
								on:click|stopPropagation
								on:input|stopPropagation
								class="custom-input"
								placeholder="1-500"
							/>
							<button type="button" class="custom-confirm" on:click|stopPropagation={onConfirmCustomTokenCount}>确定</button>
						</div>
					</div>
				{/if}
			</div>

			<!-- Req 5：刷新重置按钮 -->
			<button
				type="button"
				class="refresh-button"
				on:click={handleRefresh}
				disabled={disabled}
				title="刷新：清空输入框与对话，重置模型状态"
				data-click="refresh-btn"
				aria-label="刷新重置"
			>
				<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
					<polyline points="23 4 23 10 17 10" />
					<polyline points="1 20 1 14 7 14" />
					<path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15" />
				</svg>
			</button>
		</div>
	</form>
	<div class="parameters" data-click="input-parameters">
		<Temperature disabled={parameterDisabled} />
		<Sampling disabled={parameterDisabled} />
	</div>
</div>

<style lang="scss">
	.parameters {
		display: flex;
		gap: 1rem;
		// Req 1：固定宽度不收缩，避免对话模式下面板挤占导致温度/采样滑块变形
		flex-shrink: 0;
		// Req 1：让参数面板拉伸到首行整行高度，配合内部 Slider 的
		// justify-content: center 让「温度/采样」标签+滑块在首行内纵向居中（Req 4）。
		align-self: stretch;
	}
	.input-area {
		position: relative; // Req 1：作为悬浮面板的定位锚点
		width: 100%;
		flex-shrink: 0;
		display: flex;
		// Req 1：统一 flex-start 对齐——续写/对话两种模式下顶行控件（mode-switch、滑块、按钮组）
		// 始终顶部对齐，避免切换模式时滑块因垂直居中变化而「变形」错位。
		align-items: flex-start;
		gap: 1rem;
		padding-left: 1rem;
		padding-right: 1.25rem;
		// Req 1：固定首行高度（≈ 单行输入框 + padding）。
		// 续写/对话模式下输入框高度变化时，输入框视觉上向下「悬浮溢出」topbar 首行，
		// 但 .input-area 本身高度不变 → topbar 高度不变。
		// overflow: visible 让输入框/对话面板能绘制到 .input-area 之外。
		height: 2.6rem;
		overflow: visible;

		.input-form {
			width: 100%;
			flex: 1 0 0;
			min-width: 0; // 允许 flex 项目收缩，不被内容撑开
			display: flex;
			// Req 1：flex-start 让按钮组固定在顶部，输入框向下展开时
			// 不会把其他组件（mode-switch / action-group）垂直居中挤占。
			align-items: flex-start;
			gap: 0.4rem;
			// Req 1：填满 .input-area 的固定高度，让 .parameters 能 align-self: stretch 到首行高度。
			height: 100%;
			overflow: visible;
		}
	}

	/* Req 1/5：对话模式双面板容器 —— 悬浮于输入框下方，对话记录与注意力观察分列两侧 */
	.chat-panels {
		position: absolute;
		top: calc(100% + 0.35rem);
		left: 0;
		right: 0;
		max-width: calc(100vw - 2rem);
		max-height: 24rem;
		z-index: 200;
		display: flex;
		gap: 0.6rem;
		// 窄屏时堆叠为上下两列，避免单列过窄挤压
		flex-wrap: wrap;
	}
	/* Req 1：对话面板通用样式（视觉），定位由 .chat-panels / .demo-panel 各自承担 */
	.chat-dialog {
		display: flex;
		flex-direction: column;
		background: #fff;
		border: 1px solid theme('colors.gray.200');
		border-radius: 0.55rem;
		box-shadow: 0 8px 24px rgba(0, 0, 0, 0.14);
		overflow: hidden;
		// 对话模式下作为 .chat-panels 的子项：等分宽度
		flex: 1 1 16rem;
		min-width: 0;
		max-height: 24rem;
		.chat-dialog-head {
			display: flex;
			align-items: center;
			justify-content: space-between;
			padding: 0.4rem 0.6rem;
			border-bottom: 1px solid theme('colors.gray.100');
			background: theme('colors.gray.50');
			.chat-dialog-title {
				font-size: 0.76rem;
				font-weight: 600;
				color: theme('colors.gray.500');
				letter-spacing: 0.3px;
			}
			.chat-collapse-btn {
				border: none;
				background: transparent;
				color: theme('colors.gray.400');
				cursor: pointer;
				font-size: 0.9rem;
				line-height: 1;
				padding: 0.1rem 0.35rem;
				border-radius: 0.25rem;
				&:hover {
					color: theme('colors.gray.700');
					background: theme('colors.gray.100');
				}
			}
		}
		.chat-dialog-body {
			overflow-y: auto;
			padding: 0.5rem 0.6rem;
			display: flex;
			flex-direction: column;
			gap: 0.5rem;
			// Req 2：显示细滚动条，让用户知道可以上下滚动翻找历史
			scrollbar-width: thin;
			scrollbar-color: theme('colors.gray.300') transparent;
			&::-webkit-scrollbar {
				width: 6px;
			}
			&::-webkit-scrollbar-thumb {
				background: theme('colors.gray.300');
				border-radius: 3px;
			}
			&::-webkit-scrollbar-thumb:hover {
				background: theme('colors.gray.400');
			}
			&::-webkit-scrollbar-track {
				background: transparent;
			}
		}
		.chat-empty {
			color: theme('colors.gray.400');
			font-size: 0.85rem;
			text-align: center;
			padding: 1.2rem 0;
		}
		/* 注意力观察面板 body —— 不限单列宽度，允许 AttentionPanel 内部布局 */
		.attn-body {
			overflow-y: auto;
			padding: 0.5rem 0.6rem;
		}
		.chat-msg {
			display: flex;
			width: 100%;
			&.user {
				justify-content: flex-end;
			}
			&.assistant {
				justify-content: flex-start;
			}
			.chat-bubble {
				max-width: 80%;
				padding: 0.45rem 0.75rem;
				border-radius: 0.6rem;
				font-size: 0.9rem;
				line-height: 1.45rem;
				white-space: pre-wrap;
				word-break: break-word;
			}
			&.user .chat-bubble {
				background: linear-gradient(135deg, theme('colors.blue.500'), theme('colors.purple.500'));
				color: #fff;
				border-bottom-right-radius: 0.15rem;
			}
			&.assistant .chat-bubble {
				background: #fff;
				color: theme('colors.gray.800');
				border: 1px solid theme('colors.gray.200');
				border-bottom-left-radius: 0.15rem;
			}
		}
	}
	/* Req 2：续写模式演示面板 —— 独立悬浮（非 .chat-panels 子项），需自带绝对定位 */
	.chat-dialog.demo-panel {
		position: absolute;
		top: calc(100% + 0.35rem);
		left: 0;
		right: 0;
		width: auto;
		max-width: calc(100vw - 2rem);
		max-height: 26rem;
		z-index: 200;
		flex: none;
	}
	.demo-body {
		overflow: visible;
		padding: 0.5rem 0.6rem;
	}
	/* 模式切换按钮组（续写 / 对话）
	   Req 4：min-height 对齐单行输入框（0.4rem×2 padding + 1.4rem 行高 + 2px 边框 ≈ 2.35rem），
	   按钮组纵向长度始终与输入框一致，不再矮一截。 */
	.mode-switch {
		display: inline-flex;
		flex-shrink: 0;
		min-height: 2.35rem;
		border: 1px solid theme('colors.gray.300');
		border-radius: 0.5rem;
		overflow: hidden;
		background: #fff;
	}
	.mode-btn {
		padding: 0.4rem 0.75rem;
		font-size: 0.85rem;
		font-weight: 600;
		color: theme('colors.gray.600');
		background: transparent;
		border: none;
		cursor: pointer;
		transition: all 0.15s;
		display: inline-flex;
		align-items: center;
		gap: 0.25rem;
		&.active {
			background: linear-gradient(135deg, theme('colors.blue.500'), theme('colors.purple.500'));
			color: #fff;
		}
		&:disabled {
			opacity: 0.5;
			cursor: not-allowed;
		}
		&:not(.active):not(:disabled):hover {
			background: theme('colors.gray.100');
		}
	}
	/* Req 1：对话按钮上的折叠/展开指示器（chevron）。
	   收起时朝下 ▼（提示点击展开），展开时翻转朝上 ▲（提示点击收起）。 */
	.mode-chevron {
		transition: transform 0.2s ease;
		transform: rotate(0deg);
		&.open {
			transform: rotate(180deg);
		}
	}

	/* 操作按钮组 [生成][×N▾][↻刷新]
	   Req 4：min-height 与 mode-switch/输入框一致，按钮 stretch 填满整组高度。 */
	.action-group {
		flex-shrink: 0;
		display: inline-flex;
		align-items: stretch;
		min-height: 2.35rem;
		gap: 0; // 按钮紧邻形成按钮组
	}
	:global(.generate-button) {
		display: inline-flex; // Req 4：随 action-group 拉伸后文字仍垂直居中
		align-items: center;
		padding: 0.4rem 0.9rem;
		border: 1px solid theme('colors.gray.300');
		border-right: none; // 与右侧 ×N 紧邻
		border-radius: 0.4rem 0 0 0.4rem; // 左圆右直
		color: theme('colors.gray.900');
		background: #fff;
		transition: all 0.2s;
		font-size: 0.9rem;
		font-weight: 600;
		cursor: pointer;
		&.active:hover {
			border-color: var(--predicted-color);
			color: var(--predicted-color);
		}
		&.disabled {
			opacity: 1;
			background-color: theme('colors.gray.100');
			color: theme('colors.gray.400');
			cursor: not-allowed;
		}
		&:focus {
			outline: none;
			border-color: var(--predicted-color);
			color: var(--predicted-color);
		}
	}

	/* ×N token 数量下拉 */
	.token-count-wrapper {
		position: relative;
		display: inline-flex;
	}
	:global(.token-count-btn) {
		display: inline-flex;
		align-items: center;
		gap: 0.2rem;
		padding: 0.4rem 0.55rem;
		font-size: 0.85rem;
		font-weight: 600;
		color: theme('colors.gray.700');
		background: #fff;
		border: 1px solid theme('colors.gray.300');
		border-right: none; // 与右侧刷新紧邻
		border-radius: 0; // 左直右直
		cursor: pointer;
		transition: all 0.15s;
		font-family: 'JetBrains Mono', Consolas, monospace;
		&:hover:not(:disabled) {
			border-color: theme('colors.purple.400');
			color: theme('colors.purple.600');
		}
		&:disabled {
			opacity: 0.5;
			cursor: not-allowed;
		}
		.token-count-label {
			white-space: nowrap;
		}
	}
	:global(.token-count-dropdown) {
		// Req 3②：放宽下拉宽度，给输入框 + 确定按钮留出舒适空间，
		// 避免确定按钮挤压输入框导致竖列拥挤。
		min-width: 12.5rem;
		:global(.active) {
			background-color: theme('colors.purple.50') !important;
			color: theme('colors.purple.700') !important;
		}
		:global(.token-count-item) {
			flex: 1;
		}
		:global(.check) {
			color: theme('colors.purple.600');
			font-weight: 700;
			margin-left: auto;
		}
		:global(.custom-input-row) {
			display: flex;
			gap: 0.4rem;
			padding: 0.4rem 0.6rem;
			align-items: center;
			// Req 3：与上方预设项分隔，区分快捷预设与自定义输入
			border-top: 1px solid theme('colors.gray.100');
			margin-top: 0.15rem;
			padding-top: 0.5rem;
		}
		:global(.custom-input) {
			// Req 3②：输入框与确定按钮共用统一行高，避免确定按钮被竖向挤压；
			// 给定 min-width 5rem 防止被确定按钮挤压成竖列。
			flex: 1 1 auto;
			min-width: 5rem;
			height: 1.9rem;
			padding: 0 0.5rem;
			font-size: 0.85rem;
			border: 1px solid theme('colors.gray.300');
			border-radius: 0.3rem;
			&:focus {
				outline: none;
				border-color: theme('colors.purple.400');
				box-shadow: 0 0 0 2px rgba(139, 92, 246, 0.15);
			}
		}
		:global(.custom-confirm) {
			// Req 3：与输入框等高，固定高度不被挤压；横向紧凑不撑竖列
			height: 1.9rem;
			padding: 0 0.75rem;
			font-size: 0.8rem;
			font-weight: 600;
			color: #fff;
			background: theme('colors.purple.500');
			border: none;
			border-radius: 0.3rem;
			cursor: pointer;
			flex-shrink: 0;
			&:hover {
				background: theme('colors.purple.600');
			}
		}
	}

	/* Req 5：刷新按钮 */
	:global(.refresh-button) {
		display: inline-flex;
		align-items: center;
		justify-content: center;
		padding: 0.4rem 0.55rem;
		border: 1px solid theme('colors.gray.300');
		border-radius: 0 0.4rem 0.4rem 0; // 左直右圆
		background: #fff;
		color: theme('colors.gray.600');
		cursor: pointer;
		transition: all 0.15s;
		&:hover:not(:disabled) {
			border-color: theme('colors.blue.400');
			color: theme('colors.blue.600');
		}
		&:disabled {
			opacity: 0.5;
			cursor: not-allowed;
		}
		&:focus {
			outline: none;
			border-color: theme('colors.blue.400');
		}
	}

	/* 输入框容器 */
	.input-container {
		position: relative;
		// Req 4：z-index 置顶悬浮，输入框向下展开时浮于其他内容之上
		z-index: 50;
		display: flex;
		flex: 1 0 0;
		min-width: 0; // 允许 flex 项目收缩，不被内容撑开
		align-items: center;

		border: 1px solid theme('colors.gray.300');
		color: theme('colors.gray.900');
		border-radius: 0.5rem;
		font-size: 1rem;
		line-height: 1.4rem;
		padding: 0.4rem 0.5rem;

		// 修复1：对话回合结束后的「等待输入」视觉阻拦 —— 橙色边框脉冲，
		// 吸引注意但不刺眼；用户开始输入或提交新消息后随 awaitInputHint 消失。
		&.await-input {
			border-color: theme('colors.amber.400');
			box-shadow: 0 0 0 3px rgba(251, 191, 36, 0.25);
			animation: await-input-pulse 1.2s ease-in-out infinite;
		}
		white-space: pre-wrap;
		gap: 0.3rem;
		// Req 4：不透明背景，确保输入框向下展开时遮住下方内容（悬浮效果）
		background: #fff;

		.editable {
			overflow-y: hidden;
			// Req 3⑦：文本始终左对齐（不再 justify-content: end 右贴），
			// 长文本在左侧完整可见，点击「生成」时不会跳动到右边。
			justify-content: flex-start;

			display: flex;
			align-items: center;
			overflow-x: hidden;
			// Req 5：允许长内容换行（nowrap 会裁剪单字外圈），收紧行高
			white-space: normal;
			width: 100%;

			.text-box {
				// Req 4：续写模式长内容允许换行（不再 nowrap 裁剪），收紧行高，
				// 限高 ~5 行后内部滚动，避免撑高挤压其他控件。
				// z-index + 不透明背景让输入框悬浮向下展开（不破坏其他组件布局）。
				white-space: pre-wrap;
				word-break: break-word;
				overflow-y: auto;
				min-width: 0;
				flex: 1 1 auto;
				line-height: 1.3rem;
				max-height: 7rem; // ~5 行（5 × 1.3rem + padding）
				scrollbar-width: thin;
				scrollbar-color: theme('colors.gray.300') transparent;
				&::-webkit-scrollbar {
					width: 5px;
				}
				&::-webkit-scrollbar-thumb {
					background: theme('colors.gray.300');
					border-radius: 3px;
				}
				&::-webkit-scrollbar-track {
					background: transparent;
				}
				&:focus {
					outline: none;
				}
				// Req 3⑧：生成中锁定输入框（×10+ 删除/修改会与生成竞速导致混乱）
				&.locked {
					cursor: progress;
					user-select: none;
				}
				&.multiline {
					// 对话模式允许换行 + 自适应高度
					white-space: pre-wrap;
					word-break: break-word;
					overflow-y: auto;
					min-height: 1.4rem;
					max-height: 9rem; // 约 6 行
					line-height: 1.4rem;
					flex: 1 1 auto;
					:global(br) {
						display: block;
					}
				}
			}
			.predicted {
				// Req 5：改为紧凑宽度（tab-hint 已移出，悬浮于输入框右端）
				flex: 0 0 auto;
				color: var(--predicted-color);
				font-weight: 600;
				display: flex;
				align-items: center;
				span {
					white-space: pre;
				}
			}
		}
		// Req 5：TAB 提示悬浮于输入框右端（绝对定位），不再夹在中间阻拦内容
		.tab-hint {
			position: absolute;
			right: 0.5rem;
			top: 50%;
			transform: translateY(-50%);
			font-size: 0.65rem;
			font-family: 'JetBrains Mono', Consolas, monospace;
			color: theme('colors.gray.400');
			background: theme('colors.gray.100');
			border: 1px solid theme('colors.gray.300');
			border-radius: 0.25rem;
			padding: 0.05rem 0.3rem;
			line-height: 1.1;
			font-weight: 600;
			white-space: nowrap;
			z-index: 5;
			pointer-events: none; // 不阻拦下方文本编辑
		}

		// 修复3：Tab 提示可见时，为右端悬浮 kbd 预留空间，
		// 防止行末预测词元/文本被 kbd 遮挡（tab-hint 宽约 2rem + 边距）。
		&.tab-hint-on .editable {
			padding-right: 2.3rem;
		}

		// Req 3：对话模式输入框纵向对齐顶部，允许多行
		&.chat-mode {
			align-items: flex-start;
			.editable {
				align-items: flex-start;
				white-space: normal;
				justify-content: flex-start;
			}
		}

		&.disabled {
			cursor: not-allowed;
		}

		.loading {
			flex-shrink: 0;
		}
	}

	:global(.custom-dropdown-menu) {
		position: absolute;
		top: calc(100% + 0.2rem);
		right: 0;
		z-index: 101;
		min-width: 10rem;
		background: #fff;
		border: 1px solid theme('colors.gray.200');
		border-radius: 0.4rem;
		box-shadow: 0 6px 20px rgba(0, 0, 0, 0.12);
		overflow: hidden;
	}
	// Req 2：透明 backdrop，拦截下拉外部点击关闭（替代 svelte:window 竞态写法）。
	// wrapper 在 backdrop 之上（z-index:100），按钮 95，下拉菜单 101。
	.dropdown-backdrop {
		position: fixed;
		inset: 0;
		z-index: 90;
		background: transparent;
		cursor: default;
	}
	:global(.custom-dropdown-item) {
		display: flex;
		align-items: center;
		gap: 0.4rem;
		width: 100%;
		padding: 0.5rem 0.7rem;
		font-size: 0.85rem;
		color: theme('colors.gray.700');
		background: #fff;
		border: none;
		text-align: left;
		cursor: pointer;
		&:hover {
			background: theme('colors.gray.50');
		}
	}

	.helper-text {
		position: absolute;
		bottom: 0;
		right: 0;
		padding: 0.3rem 0;
		transform: translate(0, 100%);
		color: theme('colors.gray.400');
		font-size: 0.9rem;
	}

	/* 修复1：回合结束等待输入的提示文字（橙色，与输入框脉冲边框呼应） */
	.helper-text.await-input-text {
		color: theme('colors.amber.500');
		font-weight: 500;
	}

	@keyframes await-input-pulse {
		0%,
		100% {
			box-shadow: 0 0 0 3px rgba(251, 191, 36, 0.28);
		}
		50% {
			box-shadow: 0 0 0 5px rgba(251, 191, 36, 0.12);
		}
	}
</style>
