<script>
	import tailwindConfig from '../../../tailwind.config';
	import resolveConfig from 'tailwindcss/resolveConfig';
	import Katex from '~/utils/Katex.svelte';
	import { modelMeta } from '~/store';
</script>

<div id="description">
	<div class="article-section" data-click="article-intro">
		<h1>什么是 Transformer？</h1>

		<p>
			Transformer 是一种神经网络架构，它从根本上改变了人工智能（AI）的研究范式。Transformer 最早于 2017
			年在奠基性论文
			<a
				href="https://dl.acm.org/doi/10.5555/3295222.3295349"
				title="ACM Digital Library"
				target="_blank">《Attention is All You Need》</a
			>
			中提出，此后便成为深度学习模型的首选架构，驱动了 OpenAI 的 <strong>GPT</strong>、Meta 的
			<strong>Llama</strong> 和 Google 的 <strong>Gemini</strong> 等文本生成模型。除了文本领域，Transformer
			还被广泛应用于
			<a
				href="https://huggingface.co/learn/audio-course/en/chapter3/introduction"
				title="Hugging Face"
				target="_blank">音频生成</a
			>、
			<a
				href="https://huggingface.co/learn/computer-vision-course/unit3/vision-transformers/vision-transformers-for-image-classification"
				title="Hugging Face"
				target="_blank">图像识别</a
			>、
			<a href="https://elifesciences.org/articles/82819" title="eLife"
				>蛋白质结构预测</a
			>，乃至
			<a
				href="https://www.deeplearning.ai/the-batch/reinforcement-learning-plus-transformers-equals-efficiency/"
				title="Deep Learning AI"
				target="_blank">游戏博弈</a
			>，展现出跨众多领域的通用性。
		</p>
		<p>
			从根本上说，文本生成型 Transformer 模型遵循<strong>下一词元预测（next-token prediction）</strong>这一原理：给定用户输入的一段文本提示，<em
				>紧接着最可能出现的是哪个词元（token，即一个词或词的一部分）</em
			>？Transformer 的核心创新与力量在于其采用的自注意力（self-attention）机制，能够处理整个序列并比以往架构更有效地捕捉长程依赖关系。
		</p>
		<p>
			Qwen3（通义千问）系列模型是文本生成型 Transformer 的典型代表。Transformer Explainer 基于
			<a href="https://huggingface.co/Qwen/Qwen3-0.6B" title="Hugging Face" target="_blank"
				>Qwen3-0.6B</a
			>
			模型构建，该模型约含 0.6B（6 亿）参数。虽然它并非最新或最强大的 Transformer
			模型，但其架构组件和原理与当前最先进的模型高度一致，是入门理解 Transformer 基础的理想起点。
		</p>
	</div>

	<div class="article-section" data-click="article-overview">
		<h1>Transformer 架构</h1>

		<p>
			每一个文本生成型 Transformer 都由这 <strong>三个关键组件</strong> 构成：
		</p>
		<ol>
			<li>
				<strong class="bold-purple">嵌入（Embedding）</strong>：将文本输入切分为更小的单元，称为词元（token），可以是整词或子词。这些词元会被转换为数值向量，即嵌入（embedding），用以捕捉词语的语义信息。
			</li>
			<li>
				<strong class="bold-purple">Transformer 块</strong>是模型的基本构建单元，负责对输入数据进行处理与变换。每个块包含：
				<ul class="">
					<li>
						<strong>注意力机制（Attention Mechanism）</strong>，Transformer 块的核心组件。它让不同词元之间能够相互"交流"，捕捉上下文信息以及词与词之间的关系。
					</li>
					<li>
						<strong>MLP（多层感知机）层</strong>，一种前馈神经网络，对每个词元独立地进行处理。注意力层的目标是在词元之间路由信息，而 MLP 的目标则是细化每一个词元的表示。
					</li>
				</ul>
			</li>
			<li>
				<strong class="bold-purple">输出概率</strong>：最后的线性层与 softmax 层将处理后的嵌入变换为概率分布，使模型能够对序列中下一个词元做出预测。
			</li>
		</ol>
	</div>

	<div class="article-section" id="embedding" data-click="article-embedding">
		<h2>嵌入</h2>
		<p>
			假设你想用 Transformer 模型生成文本，你输入了这样一段提示：<code>“数据可视化让用户能够”</code>。这个输入需要被转换为模型能够理解和处理的格式。这就是嵌入发挥作用的地方：它将文本转换为模型能够处理的数值表示。要将一段提示转换为嵌入，我们需要：1）对输入进行分词；2）获取词元嵌入；3）加入位置信息；最后 4）将词元编码与位置编码相加，得到最终嵌入。下面我们逐一看看这些步骤是如何完成的。
		</p>
		<div class="figure">
			<img src="./article_assets/embedding.png" width="65%" />
		</div>
		<div class="figure-caption">
			图 <span class="attention">1</span>。展开嵌入层的视图，展示输入提示如何被转换为向量表示。该过程包括<span
				class="fig-numbering">(1)</span
			> 分词、(2) 词元嵌入、(3) 位置编码，以及 (4) 最终嵌入。
		</div>
		<div class="article-subsection">
			<h3>步骤 1：分词</h3>
			<p>
				分词（tokenization）是将输入文本切分成更小、更易处理的单元（即词元）的过程。这些词元可以是一个整词，也可以是一个子词。例如 <code>"数据可视化"</code> 这类词通常会被切分为多个子词词元。模型训练之前，完整的词表就已经确定了：Qwen3-0.6B 的词表共有 <code>151,936</code> 个不同的词元，原生支持中英文等多种语言。既然我们已经把输入文本切分为带有唯一 ID 的词元，接下来就可以从嵌入表中获取它们的向量表示了。
			</p>
		</div>
		<div class="article-subsection" id="article-token-embedding">
			<h3>步骤 2：词元嵌入</h3>
			<p>
				Qwen3-0.6B 将词表中的每个词元表示为一个 1024 维向量，向量的具体维度由模型决定。这些嵌入向量存储在一个形状为 <code>(151,936, 1024)</code> 的矩阵中，包含约 1.55 亿个参数！这一庞大的矩阵让模型能够为每个词元赋予语义含义：在语言中用法或含义相近的词元，会在这个高维空间中被放置得更接近；而含义不同的词元则相距更远。
			</p>
		</div>
		<div class="article-subsection" id="article-positional-embedding">
			<h3>步骤 3：位置编码</h3>
			<p>
				嵌入层还会对每个词元在输入提示中的位置信息进行编码。不同模型采用的位置编码方式各不相同。Qwen3-0.6B 采用旋转位置编码（Rotary Position Encoding, RoPE），通过对查询和键向量施加旋转操作来同时表达词元的绝对位置与相对位置关系，从而获得良好的长度外推能力。
			</p>

			<!-- <div class="article-subsection-l2">
		<h4>其他位置编码方案 <strong class='attention'>[可折叠内容]</strong></h4>
		<p>
		  其他模型（如原始 Transformer 和 BERT）使用正弦/余弦函数来进行位置编码。

		  这种正弦编码是确定性的，旨在反映每个词元的绝对位置以及相对位置。
		</p>
		<p>
		  序列中的每个位置都会通过正弦和余弦函数的组合，被赋予一个唯一的数学表示。

		  对于给定位置，正弦函数表示位置编码向量中的偶数维度，
		  余弦函数表示奇数维度。

		  这种周期性确保了每个位置都有一致的编码，
		  与周围的上下文无关。
		</p>

		<p>
		  其工作方式如下：
		</p>

		<span class='attention'>
		  正弦位置编码公式
		</span>

		<ul>
		  <li>
			<strong>正弦函数</strong>：用于嵌入向量的偶数索引。
		  </li>
		  <li>
			<strong>余弦函数</strong>：用于嵌入向量的奇数索引。
		</ul>

		<p>
		  将鼠标悬停在上方矩阵中的各个编码值上，
		  即可查看它是如何用正弦和余弦函数计算出来的。
		</p>
	  </div> -->
		</div>
		<div class="article-subsection">
			<h3>步骤 4：最终嵌入</h3>
			<p>
				最后，我们将词元嵌入与位置编码相加，得到最终的嵌入表示。这一组合表示同时包含了词元的语义信息以及它们在输入序列中的位置信息。
			</p>
		</div>
	</div>

	<div class="article-section" data-click="article-transformer-block">
		<h2>Transformer 块</h2>

		<p>
			Transformer 处理的核心在于 Transformer 块，它由多头自注意力（multi-head self-attention）和多层感知机（MLP）层构成。大多数模型由多个这样的块依次堆叠而成。词元的表示从第一个块流向最后一个块，逐层演化，使模型得以对每个词元建立起愈发精细的理解。这种分层结构最终形成对输入的高阶表示。经典的 GPT-2 (small) 模型由 <code>12</code> 个这样的块组成；而本项目所介绍的 Qwen3-0.6B 模型则使用 <code>28</code> 个这样的块，规模更大但核心思想一致。
		</p>
	</div>

	<div class="article-section" id="self-attention" data-click="article-attention">
		<h3>多头自注意力</h3>
		<p>
			自注意力机制使模型能够捕捉序列中各词元之间的关系，从而让每个词元的表示都受到其他词元的影响。多个注意力头让模型可以从不同视角来考量这些关系；例如，一个头可能捕捉短程的语法联系，而另一个头则追踪更宏观的语义上下文。在下面的章节里，我们将一步步讲解多头自注意力是如何计算的。
		</p>
		<div class="article-subsection-l2">
			<h4>步骤 1：查询、键、值矩阵</h4>

			<div class="figure pt-10">
				<img src="./article_assets/QKV.png" width="80%" />
				<div class="text-xs">
					<Katex
						displayMode
						math={`
	QKV_{ij} = ( \\sum_{d=1}^{${$modelMeta.dimension}} \\text{Embedding}_{i,d} \\cdot \\text{Weights}_{d,j}) + \\text{Bias}_j
`}
					/>
				</div>
			</div>
			<div class="figure-caption">
				图 <span class="attention">2</span>。从原始嵌入计算查询、键、值矩阵。
			</div>

			<p>
				每个词元的嵌入向量会被转换为三个向量：
				<span class="q-color">查询（Query, Q）</span>、<span class="k-color">键（Key, K）</span> 和
				<span class="v-color">值（Value, V）</span>。这三个向量是通过将输入嵌入矩阵与学习得到的
				<span class="q-color">Q</span>、<span class="k-color">K</span>、<span class="v-color">V</span>
				权重矩阵相乘得到的。下面用一个网络搜索的类比来帮助我们直观理解这些矩阵：
			</p>
			<ul>
				<li>
					<strong class="q-color font-medium">查询（Query, Q）</strong>就像你在搜索引擎输入框里敲下的搜索词，代表你<em>"想进一步了解"</em>的那个词元。
				</li>
				<li>
					<strong class="k-color font-medium">键（Key, K）</strong>则像搜索结果窗口中每个网页的标题，代表查询可能关注到的候选词元。
				</li>
				<li>
					<strong class="v-color font-medium">值（Value, V）</strong>是网页实际显示的内容。当我们将合适的搜索词（Query）与相关结果（Key）匹配上之后，就希望取出最相关网页的内容（Value）。
				</li>
			</ul>
			<p>
				借助这些 QKV 数值，模型可以计算出注意力分数，从而决定在生成预测时每个词元应当获得多少关注。
			</p>
		</div>
		<div class="article-subsection-l2">
			<h4>步骤 2：多头切分</h4>
			<p>
				<span class="q-color">查询</span>、<span class="k-color">键</span> 和
				<span class="v-color">值</span>
				向量会被切分为多个头——经典的 GPT-2 (small) 使用 <code>12</code> 个注意力头；而 Qwen3-0.6B 配置了 <code>16</code> 个查询头，并配合 <code>8</code> 个键值头，即采用分组查询注意力（Grouped-Query Attention, GQA），多个查询头共享同一组键值头，在不损失太多效果的情况下显著降低显存与计算开销。每个头独立地处理嵌入的一部分，捕捉不同的语法和语义关系。这种设计便于并行学习多样的语言特征，从而增强模型的表示能力。
			</p>
		</div>
		<div class="article-subsection-l2">
			<h4>步骤 3：带掩码的自注意力</h4>
			<p>
				在每个头内部，我们执行带掩码的自注意力（masked self-attention）计算。该机制让模型在生成序列时，可以聚焦于输入的相关部分，同时阻止它访问未来的词元。
			</p>

			<div class="figure">
				<img src="./article_assets/attention.png" width="80%" />
			</div>
			<div class="figure-caption">
				图 <span class="attention">3</span>。利用查询、键、值矩阵计算带掩码的自注意力。
			</div>

			<ul>
				<li>
					<strong>点积（Dot Product）</strong>：<span class="q-color">查询</span> 与 <span
						class="k-color">键</span
					> 矩阵的点积决定 <strong>注意力分数</strong>，得到一个方阵，反映所有输入词元之间的关系。
				</li>
				<li>
					<strong>缩放 · 掩码（Scaling · Mask）</strong>：对注意力分数进行缩放，并在注意力矩阵的上三角区域施加掩码，以防模型访问未来的词元——这些位置被设置为负无穷。模型必须学会在不"偷看"未来的情况下预测下一个词元。
				</li>
				<li>
					<strong>Softmax · Dropout</strong>：完成掩码与缩放之后，通过 softmax 运算将注意力分数转换为概率分布，再可选地用 dropout 进行正则化。矩阵每一行的和为 1，表示当前词元左侧的其他每个词元对它的相关程度。
				</li>
			</ul>
		</div>
		<div class="article-subsection-l2">
			<h4>步骤 4：输出与拼接</h4>
			<p>
				模型用带掩码的自注意力分数与 <span class="v-color">值</span> 矩阵相乘，得到自注意力机制的
				<span class="purple-color">最终输出</span>。经典的 GPT-2 (small) 拥有 <code>12</code> 个自注意力头，而 Qwen3-0.6B 拥有 <code>16</code> 个自注意力头，每个头捕捉词元之间不同的关系。这些头的输出会被拼接起来，再经过一个线性投影。
			</p>
		</div>
	</div>

	<div class="article-section" id="article-activation" data-click="article-mlp">
		<h3>MLP：多层感知机</h3>

		<div class="figure">
			<img src="./article_assets/mlp.png" width="70%" />
		</div>
		<div class="figure-caption">
			图 <span class="attention">4</span>。利用 MLP 层将自注意力表示投影到更高维度，以增强模型的表示能力。
		</div>

		<p>
			在多头自注意力捕捉到输入词元之间多样的关系之后，拼接得到的输出会被送入多层感知机（MLP）层，以进一步增强模型的表示能力。Qwen3-0.6B 的 MLP 块采用 SwiGLU 结构，由门控线性单元（Gated Linear Unit）将维度扩展，配合 <a
				href="https://en.wikipedia.org/wiki/Rectified_linear_unit#Gaussian-error_linear_unit_(GELU)"
				>GELU</a
			> 激活函数，再通过两个线性变换完成升维与降维。
		</p>
		<p>
			第一个线性变换通过门控机制将输入的维度扩展——以经典的 GPT-2 (small) 为例，会从 <code>768</code> 维扩展到 <code>3072</code> 维；Qwen3-0.6B 则从 <code>1024</code> 维升到一个更高的中间维度。这一扩展步骤让模型能够将词元表示投影到更高维的空间，在那里可以捕捉到原始维度中难以察觉的、更丰富更复杂的模式。
		</p>
		<p>
			第二个线性变换则将维度压缩回原来的大小——即 GPT-2 (small) 中的 <code>768</code> 维，或 Qwen3-0.6B 中的 <code>1024</code> 维。这一压缩步骤把表示恢复到便于处理的大小，同时保留了扩展阶段引入的有用的非线性变换。
		</p>
		<p>
			与自注意力机制跨词元整合信息不同，MLP 对每个词元独立处理，仅仅把每个词元的表示从一个空间映射到另一个空间，从而丰富模型的整体能力。
		</p>
	</div>

	<div class="article-section" id="article-prob" data-click="article-prob">
		<h2>输出概率</h2>
		<p>
			输入经过所有 Transformer 块处理之后，输出会被送入最后的线性层，为词元预测做准备。这一层将最终表示投影到一个与词表大小相同维度的空间——经典的 GPT-2 (small) 词表大小为 <code>50,257</code>，而 Qwen3-0.6B 的词表大小为 <code>151,936</code>。词表中的每个词元都对应一个值，称为 <code>logit</code>。由于任何一个词元都有可能成为下一个词，这一过程让我们可以简单地按"成为下一个词的可能性"对这些词元排序。随后我们应用 softmax 函数，把 logits 转换为一个总和为 1 的概率分布。这样就可以根据概率对下一个词元进行采样。
		</p>

		<div class="figure py-5">
			<img src="./article_assets/softmax.png" width="70%" />
		</div>
		<div class="figure-caption">
			图 <span class="attention">5</span>。基于模型输出的 logits，词表中每个词元都被赋予一个概率。这些概率决定了每个词元成为序列中下一个词的可能性。
		</div>

		<p id="article-temperature" data-click="article-temperature">
			最后一步是从该分布中采样生成下一个词元。此时 <code>温度（temperature）</code> 这一超参数起着关键作用。从数学上讲，它是一种非常简单的运算：将模型输出的 logits 直接除以 <code>temperature</code>：
		</p>

		<ul>
			<li>
				<code>temperature = 1</code>：将 logits 除以 1 不会改变 softmax 的输出。
			</li>
			<li>
				<code>temperature &lt; 1</code>：较低的温度会锐化概率分布，使模型更自信、更具确定性，输出更加可预测。
			</li>
			<li>
				<code>temperature &gt; 1</code>：较高的温度会产生更平缓的概率分布，让生成的文本更具随机性——也就是一些人所说的模型 <em>"创造力"</em>。
			</li>
		</ul>

		<p id="article-sampling" data-click="article-sampling">
			此外，采样过程还可以通过 <code>top-k</code> 和 <code>top-p</code> 参数进一步细化：
		</p>
		<ul>
			<li>
				<code>top-k 采样</code>：将候选词元限制在概率最高的前 k 个词元，过滤掉可能性较低的选项。
			</li>
			<li>
				<code>top-p 采样</code>：考虑累计概率超过阈值 p 的最小词元集合，确保只有最可能的词元参与采样，同时仍保留一定的多样性。
			</li>
		</ul>
		<p>
			通过调节 <code>temperature</code>、<code>top-k</code> 和 <code>top-p</code>，你可以在确定性输出和多样性输出之间取得平衡，根据具体需要调整模型的行为。
		</p>
	</div>

	<div class="article-section" data-click="article-advanced-features">
		<h2>辅助架构特性</h2>

		<p>
			Transformer 模型还包含若干辅助架构特性，用以提升模型性能。它们对整体性能固然重要，但对理解架构的核心概念而言并不那么关键。层归一化（Layer Normalization）、Dropout 和残差连接（Residual Connections）是 Transformer 模型中的关键组件，尤其在训练阶段不可或缺。层归一化能稳定训练、帮助模型更快收敛；Dropout 通过随机失活神经元来防止过拟合；残差连接则让梯度可以直接在网络中流动，缓解梯度消失问题。
		</p>
		<div class="article-subsection" id="article-ln">
			<h3>层归一化</h3>

			<p>
				层归一化（Layer Normalization）有助于稳定训练过程并改善收敛。它通过对特征维度进行归一化，确保激活值的均值和方差保持一致。这种归一化有助于缓解内部协变量偏移相关的问题，使模型能更有效地学习，并降低对初始权重的敏感度。每个 Transformer 块中会应用两次层归一化：一次在自注意力机制之前，一次在 MLP 层之前。
			</p>
		</div>
		<div class="article-subsection" id="article-dropout">
			<h3>Dropout 随机失活</h3>

			<p>
				Dropout 是一种用于防止神经网络过拟合的正则化技术，它会在训练时随机将一部分模型权重置为零。这促使模型学习更鲁棒的特征，降低对特定神经元的依赖，从而帮助网络更好地泛化到未见过的数据上。在模型推理阶段，Dropout 会被关闭。这本质上相当于我们使用了训练好的若干子网络的集成，因而能带来更好的模型性能。
			</p>
		</div>
		<div class="article-subsection" id="article-residual">
			<h3>残差连接</h3>

			<p>
				残差连接（Residual Connections）最早于 2015 年在 ResNet 模型中提出。这一架构创新让非常深的神经网络也能被训练成功，从而掀起了深度学习的革命。本质上，残差连接是一种绕过一层或多层的"捷径"，把某一层的输入直接加到它的输出上。这有助于缓解梯度消失问题，让多个 Transformer 块堆叠而成的深度网络更易训练。在 GPT-2、Qwen3-0.6B 等模型中，每个 Transformer 块内部都使用两次残差连接：一次在 MLP 之前、一次在其后，确保梯度更容易流动，并让较早的层在反向传播中获得充分的更新。
			</p>
		</div>
	</div>

	<div class="article-section" data-click="article-interactive-features">
		<h1>交互功能</h1>
		<p>
			Transformer Explainer 以交互为核心设计目标，让你能够亲手探索 Transformer 的内部工作原理。以下是一些你可以尝试的交互功能：
		</p>

		<ul>
			<li>
				<strong>输入你自己的文本序列</strong>，观察模型如何处理它并预测下一个词。探索注意力权重、中间计算过程，并查看最终输出概率是如何算出来的。
			</li>
			<li>
				<strong>使用温度滑块</strong>来控制模型预测的随机性。通过改变温度值，让模型输出更确定或更具创造力。
			</li>
			<li>
				<strong>选择 top-k 和 top-p 采样方法</strong>，调整推理时的采样行为。尝试不同的取值，观察概率分布如何变化并影响模型的预测。
			</li>
			<li>
				<strong>与注意力图交互</strong>，查看模型如何聚焦于输入序列中的不同词元。把鼠标悬停在词元上以高亮其注意力权重，探索模型是如何捕捉上下文和词与词之间关系的。
			</li>
		</ul>
	</div>

	<div class="article-section" data-click="article-video">
		<h2>视频教程</h2>
		<div class="video-container">
			<iframe
				src="https://www.youtube.com/embed/ECR4oAwocjs"
				frameborder="0"
				allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
				allowfullscreen
			>
			</iframe>
		</div>
	</div>

	<div class="article-section" data-click="article-implementation">
		<h2>Transformer Explainer 是如何实现的？</h2>
		<p>
			Transformer Explainer 最初基于经典的 GPT-2 (small) 模型构建，其实现源自 Andrej Karpathy 的
			<a href="https://github.com/karpathy/nanoGPT" title="Github" target="_blank"
				>nanoGPT 项目</a
			>中对 GPT 的 PyTorch 实现。本项目在此基础上进行了扩展，当前内置了一个在浏览器中直接运行的 Qwen3-0.6B 实时模型，并将其原始权重导出为
			<a href="https://onnxruntime.ai/" title="ONNX" target="_blank">ONNX Runtime</a>
			格式，从而能够在浏览器中无缝执行。前端界面使用 JavaScript 构建，采用
			<a href="https://kit.svelte.dev/" title="Svelte" target="_blank">Svelte</a>
			作为前端框架，并使用
			<a href="https://d3js.org/" title="D3" target="_blank">D3.js</a>
			创建动态可视化。所有数值会随用户输入实时更新。
		</p>
	</div>

	<div class="article-section" data-click="article-credit">
		<h2>谁开发了 Transformer Explainer？</h2>
		<p>
			Transformer Explainer 由以下人员创建：

			<a href="https://aereeeee.github.io/" target="_blank">Aeree Cho</a>、
			<a href="https://www.linkedin.com/in/chaeyeonggracekim/" target="_blank">Grace C. Kim</a>、
			<a href="https://alexkarpekov.com/" target="_blank">Alexander Karpekov</a>、
			<a href="https://alechelbling.com/" target="_blank">Alec Helbling</a>、
			<a href="https://zijie.wang/" target="_blank">Jay Wang</a>、
			<a href="https://seongmin.xyz/" target="_blank">Seongmin Lee</a>、
			<a href="https://bhoov.com/" target="_blank">Benjamin Hoover</a> 以及
			<a href="https://poloclub.github.io/polochau/" target="_blank">Polo Chau</a>

			，来自佐治亚理工学院（Georgia Institute of Technology）。
		</p>
	</div>

	<div class="article-section" data-click="article-localization-credit">
		<h2>汉化增强版（transformer-explainer-zh-qwen）</h2>
		<p>
			本项目由
			<strong>Yang Jie 杨婕</strong>（来自上海市控江中学）汉化增强，接入相对更新的大模型（QWEN3-0.6B、QWEN3-4B）真实权重，以满足教学实战演示需求。
		</p>
	</div>
</div>

<style lang="scss">
	a {
		color: theme('colors.blue.500');

		&:hover {
			color: theme('colors.blue.700');
		}
	}

	.bold-purple {
		color: theme('colors.purple.700');
		font-weight: bold;
	}

	code {
		color: theme('colors.gray.500');
		background-color: theme('colors.gray.50');
		font-family: theme('fontFamily.mono');
	}

	.q-color {
		color: theme('colors.blue.400');
	}

	.k-color {
		color: theme('colors.red.400');
	}

	.v-color {
		color: theme('colors.green.400');
	}

	.purple-color {
		color: theme('colors.purple.500');
	}

	.article-section {
		padding-bottom: 2rem;
	}
	.architecture-section {
		padding-top: 1rem;
	}
	.video-container {
		position: relative;
		padding-bottom: 56.25%; /* 16:9 aspect ratio */
		height: 0;
		overflow: hidden;
		max-width: 100%;
		background: #000;
	}

	.video-container iframe {
		position: absolute;
		top: 0;
		left: 0;
		width: 100%;
		height: 100%;
	}

	#description {
		padding-bottom: 3rem;
		margin-left: auto;
		margin-right: auto;
		max-width: 78ch;
	}

	#description h1 {
		color: theme('colors.purple.700');
		font-size: 2.2rem;
		font-weight: 300;
		padding-top: 1rem;
	}

	#description h2 {
		// color: #444;
		color: theme('colors.purple.700');
		font-size: 2rem;
		font-weight: 300;
		padding-top: 1rem;
	}

	#description h3 {
		color: theme('colors.gray.700');
		font-size: 1.6rem;
		font-weight: 200;
		padding-top: 1rem;
	}

	#description h4 {
		color: theme('colors.gray.700');
		font-size: 1.6rem;
		font-weight: 200;
		padding-top: 1rem;
	}

	#description p {
		margin: 1rem 0;
	}

	#description p img {
		vertical-align: middle;
	}

	#description .figure-caption {
		font-size: 0.8rem;
		margin-top: 0.5rem;
		text-align: center;
		margin-bottom: 2rem;
	}

	#description ol {
		margin-left: 3rem;
		list-style-type: decimal;
	}

	#description li {
		margin: 0.6rem 0;
	}

	#description p,
	#description div,
	#description li {
		color: theme('colors.gray.600');
		line-height: 1.6;
	}

	#description small {
		font-size: 0.8rem;
	}

	#description ol li img {
		vertical-align: middle;
	}

	#description .video-link {
		color: theme('colors.blue.600');
		cursor: pointer;
		font-weight: normal;
		text-decoration: none;
	}

	#description ul {
		list-style-type: disc;
		margin-left: 2.5rem;
		margin-bottom: 1rem;
	}

	#description a:hover,
	#description .video-link:hover {
		text-decoration: underline;
	}

	.figure,
	.video {
		width: 100%;
		display: flex;
		flex-direction: column;
		align-items: center;
	}
</style>
