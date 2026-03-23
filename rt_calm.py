"""
RT-CALM: Reasoning Transformer + Continuous Autoregressive Language Modeling

基于 GPT-2 骨架的结构级改造，融合 CALM 连续向量预测。

架构组件:
    1. AdaptiveIterativeCore — PonderNet 自适应迭代推理核
    2. CrossExampleComparator — 跨示例不变量提取器
    3. AnalogicalMemory — 输入调制的工作记忆
    4. MiniCALMAutoencoder — K tokens → 1 continuous vector (精简版 CALM)
    5. EnergyHead — 连续向量预测头 (替代 softmax)

两种运行模式:
    discrete — 标准离散 token 预测 (softmax)
    calm     — 连续向量预测 (CALM pipeline)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 基础组件: GPT-2 风格 Transformer Block
# ============================================================

class CausalSelfAttention(nn.Module):
    """因果自注意力 (GPT-2 风格)，支持额外 KV 注入"""

    def __init__(self, dim, num_heads, max_len=512, dropout=0.1):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)
        self.register_buffer(
            'causal_mask',
            torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1)
        )

    def forward(self, x, extra_kv=None):
        B, S, D = x.shape
        qkv = self.qkv(x).reshape(B, S, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        if extra_kv is not None:
            k_ext, v_ext = extra_kv
            M = k_ext.shape[1]
            k_ext = k_ext.reshape(B, M, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            v_ext = v_ext.reshape(B, M, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            k = torch.cat([k_ext, k], dim=2)
            v = torch.cat([v_ext, v], dim=2)

        scale = self.head_dim ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale

        total_kv = k.shape[2]
        prefix_len = total_kv - S
        if S <= self.causal_mask.shape[0]:
            mask = self.causal_mask[:S, :S]
            full_mask = torch.zeros(S, total_kv, dtype=torch.bool, device=x.device)
            full_mask[:, prefix_len:] = mask
            attn = attn.masked_fill(full_mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, S, D)
        return self.proj_drop(self.proj(out))


class TransformerBlock(nn.Module):
    """Pre-LN Transformer Block: LN → Attn → LN → FFN"""

    def __init__(self, dim, num_heads, mlp_ratio=4., max_len=512, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = CausalSelfAttention(dim, num_heads, max_len, dropout)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, extra_kv=None):
        x = x + self.attn(self.ln1(x), extra_kv=extra_kv)
        x = x + self.mlp(self.ln2(x))
        return x


# ============================================================
# 结构 1: 自适应迭代推理核 (PonderNet)
# ============================================================

class AdaptiveIterativeCore(nn.Module):
    """
    PonderNet 式自适应迭代推理核。

    核心: 共享权重 Transformer 层迭代 N 次，每次迭代输出
    停止概率 λ_n。模型自己决定"想几步"。

    训练:
        - 加权损失: L = Σ_n p(N=n) * L_n
        - 正则化: KL(p || Geom(λ_prior)) 鼓励合理迭代次数
    推理:
        - 贪心: 当累积停止概率 > 阈值时停止
        - 或取期望: 加权输出

    vs 固定迭代 (旧 IterativeReasoningCore):
        - 旧: T=3 训练, T=6 测试 → 结果更差 (模型只学了 T=3 的模式)
        - 新: 模型自己学什么时候停止, 泛化到不同难度
    """

    def __init__(self, dim, num_heads, num_shared_layers=2,
                 max_iterations=10, mlp_ratio=4., max_len=512,
                 dropout=0.1, lambda_prior=0.5):
        super().__init__()
        self.max_iterations = max_iterations
        self.lambda_prior = lambda_prior  # 几何先验的参数

        # 共享权重的 Transformer 层
        self.shared_blocks = nn.ModuleList([
            TransformerBlock(dim, num_heads, mlp_ratio, max_len, dropout)
            for _ in range(num_shared_layers)
        ])

        # 迭代位置编码: 告诉模型"这是第几步推理"
        self.iter_embed = nn.Embedding(max_iterations, dim)
        nn.init.normal_(self.iter_embed.weight, std=0.02)

        # 迭代间归一化
        self.iter_norm = nn.LayerNorm(dim)

        # 停止概率预测器: h_mean → σ(linear) → λ ∈ (0, 1)
        self.halt_head = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, h, extra_kv=None):
        """
        h: [B, S, D]
        返回: (output [B, S, D], ponder_cost scalar, halting_dist [B, max_iter])
        """
        B, S, D = h.shape
        device = h.device

        # 累积输出 (加权平均)
        output = torch.zeros_like(h)
        # 每步的停止概率
        lambdas = []
        # 尚未停止的 batch 项的剩余概率
        remainder = torch.ones(B, device=device)
        # 已累积的概率
        cum_prob = torch.zeros(B, device=device)

        for n in range(self.max_iterations):
            # 迭代位置编码
            iter_idx = min(n, self.max_iterations - 1)
            iter_pos = self.iter_embed(
                torch.tensor(iter_idx, device=device)
            ).unsqueeze(0).unsqueeze(0)  # [1, 1, D]

            # 通过共享层
            h_iter = self.iter_norm(h + iter_pos)
            for block in self.shared_blocks:
                h_iter = block(h_iter, extra_kv=extra_kv)

            # 迭代间残差 (防止幅值爆炸)
            h = (h + h_iter) * 0.5

            # 计算停止概率 λ_n
            h_mean = h.mean(dim=1)  # [B, D]
            lambda_n = torch.sigmoid(self.halt_head(h_mean).squeeze(-1))  # [B]

            # 最后一步强制停止
            if n == self.max_iterations - 1:
                lambda_n = torch.ones_like(lambda_n)

            lambdas.append(lambda_n)

            # 当步 n 的分布概率: p_n = λ_n * Π_{k<n}(1-λ_k) = λ_n * remainder
            p_n = lambda_n * remainder  # [B]

            # 加权累积输出
            output = output + p_n.unsqueeze(1).unsqueeze(2) * h

            # 更新剩余概率
            remainder = remainder * (1 - lambda_n)
            cum_prob = cum_prob + p_n

        # Ponder cost: 期望迭代次数 (用于正则化)
        # E[N] ≈ Σ_n n * p_n
        steps = torch.arange(1, len(lambdas) + 1, device=device, dtype=torch.float)
        halting_dist = torch.stack(lambdas, dim=1)  # [B, max_iter] — 这是 λ 值

        # 计算真实的 p_n 分布 (用于 KL)
        p_dist = self._compute_halting_distribution(halting_dist)  # [B, max_iter]
        expected_steps = (p_dist * steps.unsqueeze(0)).sum(dim=1)  # [B]
        ponder_cost = expected_steps.mean()

        # KL 正则化: KL(p || Geom(λ_prior))
        geom_prior = self._geometric_prior(len(lambdas), device)  # [max_iter]
        kl_reg = self._kl_divergence(p_dist, geom_prior)

        return output, ponder_cost, kl_reg

    def _compute_halting_distribution(self, lambdas):
        """从 λ 值计算停止概率分布 p(N=n)"""
        B, N = lambdas.shape
        p = torch.zeros_like(lambdas)
        remainder = torch.ones(B, device=lambdas.device)
        for n in range(N):
            p[:, n] = lambdas[:, n] * remainder
            remainder = remainder * (1 - lambdas[:, n])
        return p

    def _geometric_prior(self, N, device):
        """几何分布先验: p(N=n) = λ_p * (1-λ_p)^(n-1)"""
        lp = self.lambda_prior
        n = torch.arange(N, device=device, dtype=torch.float)
        prior = lp * ((1 - lp) ** n)
        prior = prior / prior.sum()  # 归一化 (截断后)
        return prior

    def _kl_divergence(self, p, q_prior):
        """KL(p || q) 对 batch 取平均"""
        # p: [B, N], q_prior: [N]
        q = q_prior.unsqueeze(0).expand_as(p)
        # 避免 log(0)
        p_safe = p.clamp(min=1e-8)
        q_safe = q.clamp(min=1e-8)
        kl = (p_safe * (p_safe.log() - q_safe.log())).sum(dim=1)
        return kl.mean()


# ============================================================
# 结构 2: 跨示例比较器 (改进版)
# ============================================================

class CrossExampleComparator(nn.Module):
    """
    跨示例比较器 — 提取 demo 间的不变变换模式。

    改进 (vs 旧版):
        - 窗口大小可配置
        - 差值编码增加残差连接
        - 不变量聚合使用多查询 attention (提取多个方面的不变量)
        - 零初始化门控 (训练初期不干扰主路径)
    """

    def __init__(self, dim, window_size=8, num_invariant_queries=4):
        super().__init__()
        self.window_size = window_size

        # 差值编码器 (带残差)
        self.diff_encoder = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

        # 多查询不变量聚合 (提取多个不变量方面)
        self.invariant_queries = nn.Parameter(
            torch.randn(1, num_invariant_queries, dim) * 0.02
        )
        self.invariant_attn = nn.MultiheadAttention(dim, num_heads=4, batch_first=True)

        # 不变量融合: 多个查询结果 → 1 个向量
        self.fusion = nn.Sequential(
            nn.Linear(dim * num_invariant_queries, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

        # 零初始化门控
        self.inject_norm = nn.LayerNorm(dim)
        self.inject_scale = nn.Parameter(torch.zeros(1))

    def forward(self, h):
        B, S, D = h.shape
        W = self.window_size
        num_windows = S // W
        if num_windows < 2:
            return h

        # 窗口化表示
        h_trunc = h[:, :num_windows * W, :].reshape(B, num_windows, W, D)
        window_repr = h_trunc.mean(dim=2)  # [B, num_windows, D]

        # 计算窗口对差值 (相邻窗口比较)
        diffs = []
        for i in range(num_windows - 1):
            diff = window_repr[:, i + 1, :] - window_repr[:, i, :]
            diffs.append(diff)

        if len(diffs) == 0:
            return h

        diff_stack = torch.stack(diffs, dim=1)  # [B, num_diffs, D]
        diff_encoded = self.diff_encoder(diff_stack) + diff_stack  # 残差

        # 多查询 attention 聚合: 提取不变量的多个方面
        queries = self.invariant_queries.expand(B, -1, -1)  # [B, Q, D]
        invariants, _ = self.invariant_attn(queries, diff_encoded, diff_encoded)
        # invariants: [B, Q, D]

        # 融合多个不变量 → 1 个向量
        inv_flat = invariants.reshape(B, -1)  # [B, Q*D]
        inv_fused = self.fusion(inv_flat).unsqueeze(1)  # [B, 1, D]

        # 门控注入
        inv_broadcast = inv_fused.expand(-1, S, -1)
        return h + self.inject_scale * self.inject_norm(inv_broadcast)


# ============================================================
# 结构 3: 类比记忆 (Analogical Memory)
# ============================================================

class AnalogicalMemory(nn.Module):
    """
    类比记忆 — 输入调制的工作记忆。

    vs 旧 FamiliarityGatedMemory:
        - 旧: 固定可学习 KV → 效果微弱 (3.5% 零样本)
        - 新: 记忆 KV 被输入动态调制 → 适应当前任务

    机制:
        1. 基础记忆模板 (可学习参数, 存储常见模式)
        2. 输入依赖的调制 (当前序列的摘要调制记忆, 激活相关模式)
        3. 门控注入 (记忆 KV 参与 decoder 层的注意力)

    用于认知测试:
        - T3 类比迁移: 记忆存储域无关的关系模板,
          输入调制激活与当前关系相匹配的记忆
    """

    def __init__(self, dim, num_slots=16):
        super().__init__()
        self.num_slots = num_slots
        self.dim = dim

        # 基础记忆模板
        self.base_keys = nn.Parameter(torch.randn(num_slots, dim) * 0.02)
        self.base_values = nn.Parameter(torch.randn(num_slots, dim) * 0.02)

        # 输入调制: 根据序列摘要生成 key/value 偏移
        self.key_modulator = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Tanh(),
            nn.Linear(dim, num_slots * dim),
        )
        self.value_modulator = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Tanh(),
            nn.Linear(dim, num_slots * dim),
        )

        # 门控 (零初始化, 训练初期记忆不参与)
        self.gate = nn.Parameter(torch.zeros(1))

    def get_memory_kv(self, h):
        """
        h: [B, S, D]
        返回: (K_mem, V_mem) 各 [B, M, D]
        """
        B = h.shape[0]
        h_summary = h.mean(dim=1)  # [B, D]

        # 基础模板扩展
        k_base = self.base_keys.unsqueeze(0).expand(B, -1, -1)  # [B, M, D]
        v_base = self.base_values.unsqueeze(0).expand(B, -1, -1)

        # 输入调制: 生成偏移量
        k_offset = self.key_modulator(h_summary).reshape(B, self.num_slots, self.dim)
        v_offset = self.value_modulator(h_summary).reshape(B, self.num_slots, self.dim)

        # 门控混合: base + gate * offset
        k_mem = k_base + self.gate * k_offset
        v_mem = v_base + self.gate * v_offset

        return k_mem, v_mem


# ============================================================
# CALM 组件: 连续向量预测
# ============================================================

class MiniCALMAutoencoder(nn.Module):
    """
    精简版 CALM Autoencoder: K tokens → 1 continuous vector → K tokens

    CALM 核心思想:
        用 autoencoder 将 K 个离散 token 压缩为 1 个连续向量,
        重建准确率 > 99%。之后 LM 在连续向量空间做自回归预测。

    精简版适配:
        - 我们的 vocab 很小 (~50), 不需要大 autoencoder
        - 2层 encoder + 2层 decoder 足够
        - K=2 (避免对短序列过度压缩)
    """

    def __init__(self, vocab_size, dim, latent_dim, K=2, num_heads=4, dropout=0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.latent_dim = latent_dim
        self.K = K

        # === Encoder: K tokens → 1 vector ===
        self.enc_embed = nn.Embedding(vocab_size, dim)
        self.enc_pos = nn.Embedding(K, dim)
        self.enc_layers = nn.ModuleList([
            TransformerBlock(dim, num_heads, mlp_ratio=2., max_len=K, dropout=dropout)
            for _ in range(2)
        ])
        self.enc_pool = nn.Linear(dim * K, latent_dim)

        # === Decoder: 1 vector → K tokens ===
        self.dec_expand = nn.Linear(latent_dim, dim * K)
        self.dec_pos = nn.Embedding(K, dim)
        self.dec_layers = nn.ModuleList([
            TransformerBlock(dim, num_heads, mlp_ratio=2., max_len=K, dropout=dropout)
            for _ in range(2)
        ])
        self.dec_head = nn.Linear(dim, vocab_size)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def encode(self, token_ids):
        """token_ids: [B, K] → z: [B, latent_dim]"""
        B = token_ids.shape[0]
        pos = torch.arange(self.K, device=token_ids.device).unsqueeze(0)
        x = self.enc_embed(token_ids) + self.enc_pos(pos)
        for layer in self.enc_layers:
            x = layer(x)
        x_flat = x.reshape(B, -1)  # [B, K*dim]
        return self.enc_pool(x_flat)

    def decode(self, z):
        """z: [B, latent_dim] → logits: [B, K, vocab_size]"""
        B = z.shape[0]
        x = self.dec_expand(z).reshape(B, self.K, self.dim)  # [B, K, dim]
        pos = torch.arange(self.K, device=z.device).unsqueeze(0)
        x = x + self.dec_pos(pos)
        for layer in self.dec_layers:
            x = layer(x)
        return self.dec_head(x)  # [B, K, vocab_size]

    def forward(self, token_ids):
        """token_ids: [B, K] → recon_logits: [B, K, V], z: [B, latent_dim]"""
        z = self.encode(token_ids)
        logits = self.decode(z)
        return logits, z

    def reconstruction_loss(self, token_ids):
        """token_ids: [B, K] → scalar loss"""
        logits, _ = self.forward(token_ids)
        return F.cross_entropy(logits.reshape(-1, self.vocab_size), token_ids.reshape(-1))


class EnergyHead(nn.Module):
    """
    Energy-Based 生成头 — CALM 的核心创新之一。

    替代传统 softmax:
        传统: hidden → Linear(vocab_size) → softmax → token
        CALM:  hidden → EnergyHead → continuous vector → decoder → tokens

    训练 (contrastive energy):
        真实 (h, z_true) 对 → 低能量
        噪声 (h, z_noise) 对 → 高能量

    推理 (single-step generation):
        z_pred = GenerativeNet(h, noise) → 一步生成, 无需迭代
    """

    def __init__(self, hidden_dim, latent_dim, num_negatives=8):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_negatives = num_negatives

        # 能量网络: E(h, z) → scalar
        self.energy_net = nn.Sequential(
            nn.Linear(hidden_dim + latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # 生成网络: G(h, noise) → z_pred (single-step)
        self.gen_net = nn.Sequential(
            nn.Linear(hidden_dim + latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def energy(self, h, z):
        """E(h, z) → [B, S, 1] 或 [B, 1]"""
        return self.energy_net(torch.cat([h, z], dim=-1))

    def generate(self, h):
        """G(h, noise) → z_pred: same shape as h but last dim = latent_dim"""
        noise = torch.randn(*h.shape[:-1], self.latent_dim, device=h.device)
        return self.gen_net(torch.cat([h, noise], dim=-1))

    def contrastive_loss(self, h, z_true):
        """
        InfoNCE 式 contrastive loss:
        真实对 (h, z_true) 应该有最低能量。

        h: [B, S, D], z_true: [B, S, latent_dim]
        """
        B, S, _ = h.shape

        # 正样本能量
        e_pos = self.energy(h, z_true).squeeze(-1)  # [B, S]

        # 负样本: 随机采样 + 序列内打乱
        total_loss = torch.zeros(1, device=h.device)
        for _ in range(self.num_negatives):
            # 50% 概率: 随机高斯噪声; 50% 概率: batch 内打乱
            if torch.rand(1).item() < 0.5:
                z_neg = torch.randn_like(z_true)
            else:
                perm = torch.randperm(B, device=h.device)
                z_neg = z_true[perm]
            e_neg = self.energy(h, z_neg).squeeze(-1)  # [B, S]
            # Hinge loss: E(pos) 应该比 E(neg) 低至少 margin=1
            total_loss = total_loss + F.relu(e_pos - e_neg + 1.0).mean()

        return total_loss / self.num_negatives


# ============================================================
# 完整架构: RT-CALM
# ============================================================

class RTCalm(nn.Module):
    """
    RT-CALM: Reasoning Transformer + Continuous Autoregressive LM

    架构:
        [Token Embedding + Position]
            ↓
        [编码层 × N_enc] — 标准 Transformer Block
            ↓
        [CrossExampleComparator] — 跨示例比较, 提取不变量
            ↓
        [AdaptiveIterativeCore] — PonderNet 自适应迭代推理
            ↓
        [输出层 × N_dec] — 带 AnalogicalMemory KV 的 Transformer Block
            ↓
        [Output Head]:
            discrete → Linear(vocab) + softmax
            calm → EnergyHead + CALMDecoder

    两种模式:
        mode='discrete': 标准离散 token 预测
        mode='calm': 连续向量预测 (需要预训练 autoencoder)
    """

    def __init__(self, vocab_size, dim=128, num_enc_layers=3,
                 num_dec_layers=3, num_shared_layers=2,
                 num_heads=8, mlp_ratio=4., max_len=256,
                 max_iterations=10, num_memory_slots=16,
                 comparator_window=8, num_invariant_queries=4,
                 lambda_prior=0.5, dropout=0.1,
                 mode='discrete', calm_latent_dim=64, calm_K=2):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.max_len = max_len
        self.mode = mode

        # === 离散模式: Token Embedding ===
        self.token_embed = nn.Embedding(vocab_size, dim)
        self.pos_embed = nn.Embedding(max_len, dim)
        self.embed_drop = nn.Dropout(dropout)
        nn.init.normal_(self.token_embed.weight, std=0.02)
        nn.init.normal_(self.pos_embed.weight, std=0.02)

        # === 编码层 ===
        self.encoder_blocks = nn.ModuleList([
            TransformerBlock(dim, num_heads, mlp_ratio, max_len, dropout)
            for _ in range(num_enc_layers)
        ])

        # === 结构 2: 跨示例比较器 ===
        self.comparator = CrossExampleComparator(
            dim, comparator_window, num_invariant_queries
        )

        # === 结构 1: 自适应迭代推理核 ===
        self.reasoning_core = AdaptiveIterativeCore(
            dim, num_heads, num_shared_layers,
            max_iterations, mlp_ratio, max_len,
            dropout, lambda_prior,
        )

        # === 结构 3: 类比记忆 ===
        self.memory = AnalogicalMemory(dim, num_memory_slots)

        # === 输出层 ===
        self.decoder_blocks = nn.ModuleList([
            TransformerBlock(dim, num_heads, mlp_ratio, max_len, dropout)
            for _ in range(num_dec_layers)
        ])

        # === 输出头 (离散模式) ===
        self.ln_f = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.token_embed.weight  # 权重绑定

        # === CALM 组件 (可选) ===
        if mode == 'calm':
            self.calm_ae = MiniCALMAutoencoder(
                vocab_size, dim, calm_latent_dim, calm_K,
                num_heads=min(num_heads, 4), dropout=dropout
            )
            self.energy_head = EnergyHead(dim, calm_latent_dim)
            # CALM 模式下需要将 latent 映射到 transformer dim
            self.calm_input_proj = nn.Linear(calm_latent_dim, dim)
            self.calm_pos_embed = nn.Embedding(max_len, dim)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, input_ids, labels=None):
        """
        input_ids: [B, S] — token IDs
        labels: [B, S] — 监督标签, -100 = ignore
        返回: (logits_or_vectors, total_loss, aux_info)
            aux_info: dict 包含 ponder_cost, kl_reg 等辅助信息
        """
        if self.mode == 'calm':
            return self._forward_calm(input_ids, labels)
        return self._forward_discrete(input_ids, labels)

    def _forward_discrete(self, input_ids, labels=None):
        """标准离散 token 预测"""
        B, S = input_ids.shape
        device = input_ids.device

        # Embedding
        pos_ids = torch.arange(S, device=device).unsqueeze(0)
        h = self.token_embed(input_ids) + self.pos_embed(pos_ids)
        h = self.embed_drop(h)

        # 编码层
        for block in self.encoder_blocks:
            h = block(h)

        # 跨示例比较器
        h = self.comparator(h)

        # 自适应迭代推理核
        h, ponder_cost, kl_reg = self.reasoning_core(h)

        # 记忆 KV
        mem_kv = self.memory.get_memory_kv(h)

        # 输出层
        for block in self.decoder_blocks:
            h = block(h, extra_kv=mem_kv)

        # LM head
        h = self.ln_f(h)
        logits = self.lm_head(h)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            ce_loss = F.cross_entropy(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            # 总损失 = CE + PonderNet 正则化
            loss = ce_loss + 0.01 * kl_reg

        aux = {'ponder_cost': ponder_cost.item(), 'kl_reg': kl_reg.item()}
        return logits, loss, aux

    def _forward_calm(self, input_ids, labels=None):
        """CALM 连续向量预测模式"""
        B, S = input_ids.shape
        device = input_ids.device
        K = self.calm_ae.K

        # 将 token 序列切成 K-token chunks
        num_chunks = S // K
        if num_chunks < 2:
            # 序列太短, fallback 到离散模式
            return self._forward_discrete(input_ids, labels)

        # 截断到 K 的倍数
        tokens_trunc = input_ids[:, :num_chunks * K]  # [B, num_chunks*K]
        chunks = tokens_trunc.reshape(B * num_chunks, K)  # [B*C, K]

        # Autoencoder 编码: K tokens → 1 vector
        with torch.no_grad():
            z_seq = self.calm_ae.encode(chunks)  # [B*C, latent_dim]
        z_seq = z_seq.reshape(B, num_chunks, -1)  # [B, C, latent_dim]

        # 映射到 transformer 维度
        pos_ids = torch.arange(num_chunks, device=device).unsqueeze(0)
        h = self.calm_input_proj(z_seq) + self.calm_pos_embed(pos_ids)
        h = self.embed_drop(h)

        # 编码层
        for block in self.encoder_blocks:
            h = block(h)

        # 比较器
        h = self.comparator(h)

        # 迭代核
        h, ponder_cost, kl_reg = self.reasoning_core(h)

        # 记忆
        mem_kv = self.memory.get_memory_kv(h)

        # 输出层
        for block in self.decoder_blocks:
            h = block(h, extra_kv=mem_kv)

        h = self.ln_f(h)

        # Energy head: 预测下一个连续向量
        z_pred = self.energy_head.generate(h[:, :-1, :])  # [B, C-1, latent]
        z_target = z_seq[:, 1:, :]  # [B, C-1, latent]

        loss = None
        if labels is not None:
            # Energy contrastive loss
            energy_loss = self.energy_head.contrastive_loss(
                h[:, :-1, :], z_target
            )
            # MSE loss (直接回归, 更稳定)
            mse_loss = F.mse_loss(z_pred, z_target)
            loss = energy_loss + mse_loss + 0.01 * kl_reg

        # 解码预测向量回 tokens (用于评估)
        with torch.no_grad():
            logits_chunks = self.calm_ae.decode(z_pred.reshape(-1, z_pred.shape[-1]))
            # 重组回 token 级别 logits
            recon_logits = logits_chunks.reshape(B, -1, self.vocab_size)

        aux = {'ponder_cost': ponder_cost.item(), 'kl_reg': kl_reg.item()}
        return recon_logits, loss, aux

    def count_params(self):
        return sum(p.numel() for p in self.parameters())


# ============================================================
# 对照: Vanilla Transformer (参数量匹配)
# ============================================================

class VanillaBaseline(nn.Module):
    """
    标准 Transformer — 无迭代/无比较/无记忆。
    参数量与 RTCalm 匹配。
    """

    def __init__(self, vocab_size, dim=128, num_layers=10,
                 num_heads=8, mlp_ratio=4., max_len=256, dropout=0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim

        self.token_embed = nn.Embedding(vocab_size, dim)
        self.pos_embed = nn.Embedding(max_len, dim)
        self.embed_drop = nn.Dropout(dropout)
        nn.init.normal_(self.token_embed.weight, std=0.02)
        nn.init.normal_(self.pos_embed.weight, std=0.02)

        self.blocks = nn.ModuleList([
            TransformerBlock(dim, num_heads, mlp_ratio, max_len, dropout)
            for _ in range(num_layers)
        ])

        self.ln_f = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.token_embed.weight

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, input_ids, labels=None):
        B, S = input_ids.shape
        device = input_ids.device

        pos_ids = torch.arange(S, device=device).unsqueeze(0)
        h = self.token_embed(input_ids) + self.pos_embed(pos_ids)
        h = self.embed_drop(h)

        for block in self.blocks:
            h = block(h)

        h = self.ln_f(h)
        logits = self.lm_head(h)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        aux = {'ponder_cost': 0.0, 'kl_reg': 0.0}
        return logits, loss, aux

    def count_params(self):
        return sum(p.numel() for p in self.parameters())
