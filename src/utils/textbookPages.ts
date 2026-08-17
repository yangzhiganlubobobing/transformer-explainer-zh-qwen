import { get } from 'svelte/store';
import {
	expandedBlock,
	weightPopover,
	isBoundingBoxActive,
	textbookCurrentPageId,
	isExpandOrCollapseRunning,
	isFetchingModel,
	userId
} from '~/store';
import {
	highlightElements,
	removeHighlightFromElements,
	applyTransformerBoundingHeight,
	resetElementsHeight,
	highlightAttentionPath,
	removeAttentionPathHighlight,
	removeFingerFromElements
} from '~/utils/textbook';
import { drawResidualLine } from './animation';

export interface TextbookPage {
	id: string;
	title: string;
	content?: string;
	component?: any;
	timeoutId?: ReturnType<typeof setTimeout>;
	on: () => void;
	out: () => void;
	complete?: () => void;
}

const { drawLine, removeLine } = drawResidualLine();

export const textPages: TextbookPage[] = [
	{
		id: 'what-is-transformer',
		title: '什么是 Transformer？',
		content: `<p><strong>Transformer</strong> 是现代 AI 的核心架构，支撑着 ChatGPT、Gemini 等模型。它于 2017 年提出，彻底改变了 AI 处理信息的方式。无论是用海量数据训练，还是推理生成输出，用的都是同一套架构。这里我们使用 <strong>Qwen3-0.6B</strong>（通义千问 0.6B）——它是较新的轻量级大模型，原生支持中文，同时保持了适合学习的简洁结构。</p>
	`,
		on: () => {},
		out: () => {}
	},
	{
		id: 'how-transformers-work',
		title: 'Transformer 如何工作？',
		content: `<p>Transformer 并非魔法——它通过一步步地提出下面这个问题来构建文本：</p>
	<blockquote class="question">
		"在这段输入之后，最可能出现的下一个字是什么？"
	</blockquote>
	<p>这里我们探索一个已训练好的模型如何生成文本。输入你自己的文本，或使用示例，然后点击 <strong>生成</strong> 观察它的运作。如果模型尚未就绪，可以先试试其他 <strong>示例</strong>。</p>`,
		on: () => {
			highlightElements(['.input-form']);
			if (get(isFetchingModel)) {
				highlightElements(['.input-form .select-button']);
			} else {
				highlightElements(['.input-form .generate-button']);
			}
		},
		out: () => {
			removeHighlightFromElements([
				'.input-form',
				'.input-form .select-button',
				'.input-form .generate-button'
			]);
		},
		complete: () => {
			removeFingerFromElements(['.input-form .select-button', '.input-form .generate-button']);
			if (get(textbookCurrentPageId) === 'how-transformers-work') {
				window.dataLayer?.push({
					user_id: get(userId),
					event: `textbook-complete`,
					page_id: 'how-transformers-work'
				});
			}
		}
	},
	{
		id: 'transformer-architecture',
		title: 'Transformer 架构',
		content:
			'<p>Transformer 有三个主要部分：</p><div class="numbered-list"><div class="numbered-item"><span class="number-circle">1</span><div class="item-content"><strong>嵌入</strong> 把文本转换成数字。</div></div><div class="numbered-item"><span class="number-circle">2</span><div class="item-content"><strong>Transformer 块</strong> 通过自注意力混合信息，再用 MLP 精炼。</div></div><div class="numbered-item"><span class="number-circle">3</span><div class="item-content"><strong>概率</strong> 决定每个候选词元作为下一个字的可能性。</div></div></div>',
		on: () => {
			const selectors = [
				'.step.embedding',
				'.step.softmax',
				'.transformer-bounding',
				'.transformer-bounding-title'
			];
			highlightElements(selectors);
			applyTransformerBoundingHeight(['.softmax-bounding', '.embedding-bounding']);
		},
		out: () => {
			const selectors = [
				'.step.embedding',
				'.step.softmax',
				'.transformer-bounding',
				'.transformer-bounding-title'
			];
			removeHighlightFromElements(selectors);
			resetElementsHeight(['.softmax-bounding', '.embedding-bounding']);
		}
	},
	{
		id: 'embedding',
		title: '嵌入',
		content: `<p>在 Transformer 使用文本之前，它先把文本切分成小单元，并把每个单元表示成一串数字（向量）。这个过程叫做 <strong>嵌入</strong>，这个词既指这个过程，也指得到的向量本身。</p><p>在本工具中，每个向量显示为一个矩形，悬停可查看其维度大小。</p>`,
		on: () => {
			highlightElements(['.step.embedding .title']);
		},
		out: () => {
			removeHighlightFromElements(['.step.embedding .title']);
		},
		complete: () => {
			removeFingerFromElements(['.step.embedding .title']);
			if (get(textbookCurrentPageId) === 'embedding') {
				window.dataLayer?.push({
					user_id: get(userId),
					event: `textbook-complete`,
					page_id: 'embedding'
				});
			}
		}
	},
	{
		id: 'token-embedding',
		title: '词元嵌入',
		content: `<p><strong>分词</strong> 把输入文本切成词元——诸如单词、汉字或片段的小单元。Qwen3-0.6B 有 151,936 个词元的词表，每个都有唯一 ID，原生覆盖中英文。</p><p>在 <strong>词元嵌入</strong> 这一步，每个词元从一张巨大的查找表中匹配到一个 1024 维向量。这些向量在训练中学习得到，以最好地表示每个词元的含义。</p><p><strong>关于中文分词的说明</strong>：Qwen3 采用 <strong>ByteLevel BPE</strong> 分词，对中文采用「常见词合并 + 生僻字单字」的混合策略——词表内置了约 1.6 万个常用中文词级 token（如「中国」「我们」「数据」「可以」会被合并成单个 token），而文学词、生僻词（如「背诵」「出师表」）不在词表中，会回退为单字 token。这是现代大模型的常见设计：既节省词表空间，又能灵活处理未登录词。可在输入框尝试不同文本观察分词差异。</p>`,
		on: function () {
			const selectors = [
				'.token-column .column.token-string',
				'.token-column .column.token-embedding'
			];
			if (get(expandedBlock).id !== 'embedding') {
				expandedBlock.set({ id: 'embedding' });
				this.timeoutId = setTimeout(() => {
					highlightElements(selectors);
				}, 500);
			} else {
				highlightElements(selectors);
			}
		},
		out: function () {
			if (this.timeoutId) {
				clearTimeout(this.timeoutId);
				this.timeoutId = undefined;
			}
			const selectors = [
				'.token-column .column.token-string',
				'.token-column .column.token-embedding'
			];
			removeHighlightFromElements(selectors);
			if (get(textbookCurrentPageId) !== 'positional-encoding') expandedBlock.set({ id: null });
		}
	},
	{
		id: 'positional-encoding',
		title: '旋转位置编码 RoPE',
		content: `<p>语言中词的顺序很重要。<strong>旋转位置编码（RoPE）</strong> 告诉每个词元它在序列中的位置信息。</p><p>Qwen3-0.6B 采用 RoPE：它不把位置嵌入加到词元嵌入上，而是在注意力计算中按位置对 <span class="blue">查询 Q</span> 和 <span class="red">键 K</span> 施加旋转，从而编码词元之间的<strong>相对位置</strong>关系。这样既能理解文本顺序，又无需额外的位置嵌入表。</p>`,
		on: function () {
			const selectors = [
				'.token-column .column.position-embedding',
				'.token-column .column.symbol'
			];
			if (get(expandedBlock).id !== 'embedding') {
				expandedBlock.set({ id: 'embedding' });
				this.timeoutId = setTimeout(() => {
					highlightElements(selectors);
				}, 500);
			} else {
				highlightElements(selectors);
			}
		},
		out: function () {
			if (this.timeoutId) {
				clearTimeout(this.timeoutId);
				this.timeoutId = undefined;
			}
			const selectors = [
				'.token-column .column.position-embedding',
				'.token-column .column.symbol'
			];
			removeHighlightFromElements(selectors);
			if (get(textbookCurrentPageId) !== 'token-embedding') expandedBlock.set({ id: null });
		}
	},
	{
		id: 'blocks',
		title: '重复的 Transformer 块',
		content: `<p><strong>Transformer 块</strong> 是模型中主要的处理单元。它包含两部分：</p><ul><li><strong>多头自注意力</strong> —— 让词元之间交换信息</li><li><strong>MLP</strong> —— 精炼每个词元的细节</li></ul><p>模型把许多块堆叠起来，词元表示在层层传递中变得越来越丰富。Qwen3-0.6B 有 28 个这样的块。</p>`,
		on: function () {
			this.timeoutId = setTimeout(
				() => {
					highlightElements([
						'.transformer-bounding',
						'.step.transformer-blocks .guide',
						'.attention > .title',
						'.mlp > .title'
					]);
					highlightElements(['.transformer-bounding-title'], 'textbook-button-highlight');
					isBoundingBoxActive.set(true);
				},
				get(isExpandOrCollapseRunning) ? 500 : 0
			);
		},
		out: function () {
			if (this.timeoutId) {
				clearTimeout(this.timeoutId);
				this.timeoutId = undefined;
			}
			removeHighlightFromElements([
				'.transformer-bounding',
				'.step.transformer-blocks .guide',
				'.attention > .title',
				'.mlp > .title'
			]);
			removeHighlightFromElements(['.transformer-bounding-title'], 'textbook-button-highlight');
			isBoundingBoxActive.set(false);
		},
		complete: () => {
			removeFingerFromElements(['.transformer-bounding-title']);
			if (get(textbookCurrentPageId) === 'blocks') {
				window.dataLayer?.push({
					user_id: get(userId),
					event: `textbook-complete`,
					page_id: 'blocks'
				});
			}
		}
	},
	{
		id: 'self-attention',
		title: '多头自注意力',
		content:
			'<p><strong>自注意力</strong> 让模型决定输入中哪些部分与每个词元最相关。这帮助它捕捉含义和关系，即便是相距很远的词也能关联。</p><p>在 <strong>多头</strong> 形式下，模型并行运行多个注意力过程，每个关注文本中不同的模式。</p>',
		on: () => {
			highlightElements(['.step.attention']);
		},
		out: () => {
			removeHighlightFromElements(['.step.attention']);
		}
	},
	{
		id: 'qkv',
		title: '查询、键、值',
		content: `
	<p>为了进行自注意力，每个词元的嵌入被转换成 
  <span class="highlight">三个新的嵌入</span>——
  <span class="blue">查询 Query</span>、
  <span class="red">键 Key</span> 和
  <span class="green">值 Value</span>。
  这个转换通过对每个词元嵌入施加不同的权重和偏置来完成。这些参数（权重和偏置）在训练中被优化。</p>

<p>生成之后，<span class="blue">查询</span> 与 <span class="red">键</span> 比对以衡量相关性，再用这个相关性对 <span class="green">值</span> 进行加权。</p>
`,
		on: function () {
			this.timeoutId = setTimeout(
				() => {
					highlightElements(['g.path-group.qkv', '.step.qkv .qkv-column']);
				},
				get(isExpandOrCollapseRunning) ? 500 : 0
			);
		},
		out: function () {
			if (this.timeoutId) {
				clearTimeout(this.timeoutId);
				this.timeoutId = undefined;
			}
			removeHighlightFromElements(['g.path-group.qkv', '.step.qkv .qkv-column']);
			weightPopover.set(null);
		},
		complete: () => {
			removeFingerFromElements(['.step.qkv .qkv-column']);
			if (get(textbookCurrentPageId) === 'qkv') {
				window.dataLayer?.push({
					user_id: get(userId),
					event: `textbook-complete`,
					page_id: 'qkv'
				});
			}
		}
	},

	{
		id: 'multi-head',
		title: '多头',
		content:
			'<p>生成 <span class="blue">Q</span>、<span class="red">K</span>、<span class="green">V</span> 嵌入后，模型把它们切分成多个 <strong>头</strong>（Qwen3-0.6B 为 16 个查询头，配合 8 个键值头，即<strong>分组查询注意力 GQA</strong>）。每个头用自己的、更小的一组 <span class="blue">Q</span>/<span class="red">K</span>/<span class="green">V</span> 工作，关注文本中不同的模式——如语法、语义或长距离关联。</p><p>多个头让模型能并行学习多种关系，使其理解更加丰富。</p>',
		on: () => {
			highlightAttentionPath();
			highlightElements(['.multi-head .head-title']);
		},
		out: () => {
			removeAttentionPathHighlight();
			removeHighlightFromElements(['.multi-head .head-title']);
		},
		complete: () => {
			removeFingerFromElements(['.multi-head .head-title']);
			if (get(textbookCurrentPageId) === 'multi-head') {
				window.dataLayer?.push({
					user_id: get(userId),
					event: `textbook-complete`,
					page_id: 'multi-head'
				});
			}
		}
	},
	{
		id: 'masked-self-attention',
		title: '掩码自注意力',
		content: `<p>在每个头中，模型决定每个词元对其他词元的关注程度：</p><ul><li><strong>点积</strong> —— 把 <span class="blue">查询</span>/<span class="red">键</span> 向量中对应位置的数字相乘求和，得到 <span class="purple">注意力得分</span>。</li><li><strong>掩码</strong> —— 遮住未来的词元，使其无法"偷看"后面内容。</li><li><strong>Softmax</strong> —— 把得分转成概率，每行相加为 1，体现对之前词元的关注程度。</li></ul>`,
		on: () => {
			highlightAttentionPath();
			highlightElements(['.attention-matrix.attention-result']);
		},
		out: () => {
			removeAttentionPathHighlight();
			removeHighlightFromElements(['.attention-matrix.attention-result']);
			expandedBlock.set({ id: null });
		},
		complete: () => {
			removeFingerFromElements(['.attention-matrix.attention-result']);
			if (get(textbookCurrentPageId) === 'masked-self-attention') {
				window.dataLayer?.push({
					user_id: get(userId),
					event: `textbook-complete`,
					page_id: 'masked-self-attention'
				});
			}
		}
	},
	{
		id: 'output-concatenation',
		title: '注意力输出与拼接',
		content:
			'<p>每个头 <span class="highlight">把自己的 <span class="purple">注意力得分</span> 与 <span class="green">值</span> 嵌入相乘，得到自己的注意力输出</span>——这是每个词元在考虑上下文后得到的精炼表示。</p><p>Qwen3-0.6B 有这样的 16 个输出，它们被拼接成一个与原始大小相同的向量（1024 维）。</p>',
		on: function () {
			this.timeoutId = setTimeout(
				() => {
					highlightElements(['path.to-attention-out.value-to-out', '.attention .column.out']);
				},
				get(isExpandOrCollapseRunning) ? 500 : 0
			);
		},
		out: function () {
			if (this.timeoutId) {
				clearTimeout(this.timeoutId);
				this.timeoutId = undefined;
			}
			removeHighlightFromElements(['path.to-attention-out.value-to-out', '.attention .column.out']);
			weightPopover.set(null);
		},
		complete: () => {
			removeFingerFromElements(['.attention .column.out']);
			if (get(textbookCurrentPageId) === 'output-concatenation') {
				window.dataLayer?.push({
					user_id: get(userId),
					event: `textbook-complete`,
					page_id: 'output-concatenation'
				});
			}
		}
	},
	{
		id: 'mlp',
		title: 'MLP（多层感知机）',
		content:
			'<p>注意力输出会经过一个 <strong>MLP</strong> 来精炼词元表示。线性层用学习到的权重和偏置改变嵌入的值和大小，然后用一个非线性激活函数决定每个值通过多少。</p><p>激活函数有很多种；Qwen3-0.6B 使用 <strong>SwiGLU</strong>（门控线性单元，含门控与上投影相乘，图示为简化的 MLP 结构），有助于同时捕捉细微和强烈的模式。</p>',
		on: () => {
			highlightElements(['.step.mlp', '.operation-col.activation']);
		},
		out: () => {
			removeHighlightFromElements(['.step.mlp', '.operation-col.activation']);
		}
	},

	{
		id: 'output-logit',
		title: '输出 Logit',
		content: `<p>所有 Transformer 块走完后，最后一个词元的输出嵌入——已经融入了之前所有词元的上下文——在最后一层中乘以学习到的权重。</p><p>这会得到 <strong>logits</strong>，共 151,936 个数字——对应 Qwen3 词表中的每个词元——表示每个词元作为下一个字的可能性。</p>`,
		on: () => {
			highlightElements(['g.path-group.softmax', '.column.final']);
		},
		out: () => {
			removeHighlightFromElements(['g.path-group.softmax', '.column.final']);
			weightPopover.set(null);
		},
		complete: () => {
			removeFingerFromElements(['.column.final']);
			if (get(textbookCurrentPageId) === 'output-logit') {
				window.dataLayer?.push({
					user_id: get(userId),
					event: `textbook-complete`,
					page_id: 'output-logit'
				});
			}
		}
	},
	{
		id: 'output-probabilities',
		title: '概率',
		content:
			'<p>Logits 只是原始分数。为了便于解读，我们把它转换成 0 到 1 之间的 <strong>概率</strong>，所有概率相加为 1。这告诉我们每个词元作为下一个字的可能性。</p><p>我们不必总是选概率最高的那个词元，而可以用不同的选择策略，在生成文本的安全性和创造性之间取得平衡。</p>',
		on: () => {
			highlightElements(['.step.softmax .title']);
		},
		out: () => {
			removeHighlightFromElements(['.step.softmax .title']);
		},
		complete: () => {
			removeFingerFromElements(['.step.softmax .title']);
			if (get(textbookCurrentPageId) === 'output-probabilities') {
				window.dataLayer?.push({
					user_id: get(userId),
					event: `textbook-complete`,
					page_id: 'output-probabilities'
				});
			}
		}
	},
	{
		id: 'temperature',
		title: '温度',
		content:
			'<p><strong>温度</strong> 的原理是在把 logits 转成概率之前先对它进行缩放。<strong>低温度</strong>（如 0.2）会让大的 logit 更大、小的更小，偏向最高分的词元，带来更 <strong>可预测的选择</strong>。<strong>高温度</strong>（如 1.0 或更高）会抹平差异，让不太可能的词元更有竞争力，带来更 <strong>有创造性的输出</strong>。</p>',
		on: function () {
			if (get(expandedBlock).id !== 'softmax') {
				expandedBlock.set({ id: 'softmax' });
				this.timeoutId = setTimeout(() => {
					highlightElements([
						'.formula-step.scaled',
						'.title-box.scaled',
						'.content-box.scaled',
						'.temperature-input'
					]);
				}, 500);
			} else {
				highlightElements([
					'.formula-step.scaled',
					'.title-box.scaled',
					'.content-box.scaled',
					'.temperature-input'
				]);
			}
		},
		out: function () {
			if (this.timeoutId) {
				clearTimeout(this.timeoutId);
				this.timeoutId = undefined;
			}
			removeHighlightFromElements([
				'.formula-step.scaled',
				'.title-box.scaled',
				'.temperature-input',
				'.content-box.scaled'
			]);
			if (!['temperature', 'sampling'].includes(get(textbookCurrentPageId)))
				expandedBlock.set({ id: null });
		},
		complete: () => {
			removeFingerFromElements(['.temperature-input']);
			if (get(textbookCurrentPageId) === 'temperature') {
				window.dataLayer?.push({
					user_id: get(userId),
					event: `textbook-complete`,
					page_id: 'temperature'
				});
			}
		}
	},
	{
		id: 'sampling',
		title: '采样策略',
		content:
			'<p>最后，我们需要一个策略来挑选下一个词元。策略很多，这里介绍常见的：贪心搜索直接选最高分的那一个。<strong>Top-k</strong> 只保留概率最高的 k 个词元；<strong>Top-p</strong> 保留累计概率至少达到 p 的最小词元集合——尽早剔除不太可能的词元。</p><p>然后 softmax 把剩余的 logits 转成概率，再从允许的集合中随机挑出一个词元。</p>',
		on: function () {
			if (get(expandedBlock).id !== 'softmax') {
				expandedBlock.set({ id: 'softmax' });
				this.timeoutId = setTimeout(() => {
					highlightElements([
						'.formula-step.sampling',
						'.title-box.sampling',
						'.sampling-input',
						'.content-box.sampling'
					]);
				}, 500);
			} else {
				highlightElements([
					'.formula-step.sampling',
					'.title-box.sampling',
					'.sampling-input',
					'.content-box.sampling'
				]);
			}
		},
		out: function () {
			if (this.timeoutId) {
				clearTimeout(this.timeoutId);
				this.timeoutId = undefined;
			}
			removeHighlightFromElements([
				'.formula-step.sampling',
				'.title-box.sampling',
				'.sampling-input',
				'.content-box.sampling'
			]);
			if (!['temperature', 'sampling'].includes(get(textbookCurrentPageId)))
				expandedBlock.set({ id: null });
		},
		complete: () => {
			removeFingerFromElements(['.sampling-input']);
			if (get(textbookCurrentPageId) === 'sampling') {
				window.dataLayer?.push({
					user_id: get(userId),
					event: `textbook-complete`,
					page_id: 'sampling'
				});
			}
		}
	},
	{
		id: 'residual',
		title: '残差连接',
		content: `<p>Transformer 还有一些辅助特性来提升模型性能。例如 <strong>残差连接</strong> 把一层的输入加到它的输出上，防止信息在经过许多块后衰减。在 Qwen3 中，每个块同样使用两次残差连接，以便有效训练更深的堆叠。</p>`,
		on: function () {
			this.timeoutId = setTimeout(
				() => {
					highlightElements(['.operation-col.residual', '.residual-start']);
					drawLine();
				},
				get(isExpandOrCollapseRunning) ? 500 : 0
			);
		},
		out: function () {
			if (this.timeoutId) {
				clearTimeout(this.timeoutId);
				this.timeoutId = undefined;
			}
			removeHighlightFromElements(['.operation-col.residual', '.residual-start']);
			removeLine();
		}
	},
	{
		id: 'layer-normalization',
		title: 'RMSNorm 归一化',
		content: `<p><strong>归一化</strong> 通过调整输入数字使其分布保持稳定，从而稳定训练和推理。这让模型对初始权重不那么敏感，有助于更有效地学习。Qwen3-0.6B 使用 <strong>RMSNorm</strong>（均方根归一化，比传统 LayerNorm 更省算力、更稳定），分别用于自注意力之前、MLP 之前，以及最终输出之前。</p>`,
		on: () => {
			highlightElements(['.operation-col.ln']);
		},
		out: () => {
			removeHighlightFromElements(['.operation-col.ln']);
		}
	},
	{
		id: 'dropout',
		title: 'Dropout 随机失活',
		content: `<p>在训练时，<strong>Dropout</strong> 随机关闭一些数字之间的连接，防止模型过拟合到特定模式。这有助于它学到更通用的特征。Qwen3 在训练时也使用 Dropout 防止过拟合；在推理（eval）时，Dropout 会被关闭，输出保持确定性。</p>`,
		on: () => {
			highlightElements(['.operation-col.dropout']);
		},
		out: () => {
			removeHighlightFromElements(['.operation-col.dropout']);
		}
	}
	// {
	// 	id: 'final',
	// 	title: `Let's explore!`,
	// 	content: '',
	// 	on: () => {},
	// 	out: () => {}
	// }
];
