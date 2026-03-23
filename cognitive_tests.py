"""
认知能力测试套件 — 真正测试推理/抽象/联想。

3 个认知测试:
    T1: 组合泛化推理 (Compositional Generalization)
        训练: 单操作 + 2步组合
        测试: 3步组合 (从未见过)
        → 测试"理解操作语义 + 组合规则"

    T2: 规则发现抽象 (Rule Discovery)
        训练: 算术规则 (max, min, first, last, sum)
        测试: 结构规则 (second_max, median, range) — 从未见过的规则类型
        → 测试"从少量示例中发现未知规则"

    T3: 跨域类比联想 (Cross-Domain Analogical Transfer)
        训练: 域内关系 (同域 demos + query)
        测试: 跨域关系 (A域 demos → B域 query)
        → 测试"提取抽象关系 + 跨域迁移"

用法:
    python cognitive_tests.py --steps 5000 --dim 128 --seed 42
"""

import math
import random
import time
import argparse
from collections import defaultdict

import torch
import torch.nn.functional as F

from rt_calm import RTCalm, VanillaBaseline


# ============================================================
# 词汇表 (所有测试共享)
# ============================================================

NUM_RANGE = 20  # 数字 0-19
# 特殊 token
SOS = 20
EOS = 21
SEP = 22
ARROW = 23
QUERY = 24
PAD = 25
LIST_START = 26
LIST_END = 27
DOM_A = 28
DOM_B = 29
# 操作 token (T1 用)
OP_INC = 30    # x → (x+1) % 20
OP_DBL = 31    # x → (x*2) % 20
OP_ADD3 = 32   # x → (x+3) % 20
OP_NEG = 33    # x → (20-x) % 20
OP_ADD5 = 34   # x → (x+5) % 20

VOCAB_SIZE = 35

# 操作函数表
OPS = {
    OP_INC:  lambda x: (x + 1) % NUM_RANGE,
    OP_DBL:  lambda x: (x * 2) % NUM_RANGE,
    OP_ADD3: lambda x: (x + 3) % NUM_RANGE,
    OP_NEG:  lambda x: (NUM_RANGE - x) % NUM_RANGE,
    OP_ADD5: lambda x: (x + 5) % NUM_RANGE,
}
OP_LIST = [OP_INC, OP_DBL, OP_ADD3, OP_NEG, OP_ADD5]
OP_NAMES = {OP_INC: '+1', OP_DBL: '*2', OP_ADD3: '+3', OP_NEG: 'neg', OP_ADD5: '+5'}


def apply_ops(ops, x):
    """顺序应用一组操作: ops=[op1, op2] → op2(op1(x))"""
    for op in ops:
        x = OPS[op](x)
    return x


# ============================================================
# T1: 组合泛化推理 (Compositional Generalization)
# ============================================================

def gen_t1_batch(ops_list, bs, num_demos=5, max_len=48):
    """
    生成 T1 测试 batch。

    序列格式:
        SOS [op1, op2, ..., x, ARROW, y] SEP [...] SEP QUERY [op1, op2, ..., x, ARROW, y] EOS

    ops_list: 包含操作序列的列表 (如 [[OP_INC], [OP_INC, OP_DBL], ...])
    每个 batch 随机选一个操作组合, 生成 num_demos + 1 个样本
    """
    input_ids = []
    labels = []
    answer_positions = []

    for _ in range(bs):
        # 随机选一个操作组合
        ops = random.choice(ops_list)
        # 随机选不重复的 x 值
        xs = random.sample(range(NUM_RANGE), min(num_demos + 1, NUM_RANGE))

        seq = [SOS]
        for i in range(num_demos):
            x = xs[i]
            y = apply_ops(ops, x)
            # 操作 tokens + 数字 + ARROW + 答案
            seq.extend(ops)
            seq.append(x)
            seq.append(ARROW)
            seq.append(y)
            seq.append(SEP)

        # Query
        qx = xs[num_demos]
        qy = apply_ops(ops, qx)
        seq.append(QUERY)
        seq.extend(ops)
        seq.append(qx)
        seq.append(ARROW)
        seq.append(qy)
        seq.append(EOS)

        # Padding
        if len(seq) > max_len:
            seq = seq[:max_len]
        seq_padded = seq + [PAD] * (max_len - len(seq))

        # Labels: 只监督 ARROW 后面的 y 值
        lab = [-100] * max_len
        for i in range(min(len(seq), max_len)):
            if i > 0 and seq[i - 1] == ARROW and seq[i] < NUM_RANGE:
                lab[i] = seq[i]

        # 最终答案位置
        final_pos = len(seq) - 3  # seq[-3] = qy 的前一位 (ARROW 位置)
        if final_pos >= max_len:
            final_pos = max_len - 2

        input_ids.append(seq_padded[:max_len])
        labels.append(lab[:max_len])
        answer_positions.append(final_pos)

    return {
        'input_ids': torch.tensor(input_ids, dtype=torch.long),
        'labels': torch.tensor(labels, dtype=torch.long),
        'answer_positions': answer_positions,
    }


def make_t1_train_ops():
    """训练集: 所有单操作 + 所有 2 步组合 = 5 + 25 = 30 种"""
    ops_list = []
    for op in OP_LIST:
        ops_list.append([op])
    for op1 in OP_LIST:
        for op2 in OP_LIST:
            ops_list.append([op1, op2])
    return ops_list


def make_t1_test_ops():
    """测试集: 所有 3 步组合 (训练中从未出现) = 125 种"""
    ops_list = []
    for op1 in OP_LIST:
        for op2 in OP_LIST:
            for op3 in OP_LIST:
                ops_list.append([op1, op2, op3])
    return ops_list


# ============================================================
# T2: 规则发现抽象 (Rule Discovery)
# ============================================================

# 训练规则 (算术类)
def rule_max(lst):
    return max(lst) % NUM_RANGE

def rule_min(lst):
    return min(lst) % NUM_RANGE

def rule_first(lst):
    return lst[0] % NUM_RANGE

def rule_last(lst):
    return lst[-1] % NUM_RANGE

def rule_sum(lst):
    return sum(lst) % NUM_RANGE

# 测试规则 (结构类 — 训练中从未见过)
def rule_second_max(lst):
    sorted_lst = sorted(lst, reverse=True)
    return sorted_lst[1] % NUM_RANGE if len(sorted_lst) > 1 else sorted_lst[0] % NUM_RANGE

def rule_median(lst):
    sorted_lst = sorted(lst)
    return sorted_lst[len(sorted_lst) // 2] % NUM_RANGE

def rule_range(lst):
    return (max(lst) - min(lst)) % NUM_RANGE

TRAIN_RULES = [
    (rule_max, 'max'), (rule_min, 'min'),
    (rule_first, 'first'), (rule_last, 'last'),
    (rule_sum, 'sum'),
]
TEST_RULES = [
    (rule_second_max, 'second_max'),
    (rule_median, 'median'),
    (rule_range, 'range'),
]


def gen_t2_batch(rules, bs, list_len=5, num_demos=5, max_len=64):
    """
    T2 batch 生成。

    序列格式:
        SOS [LIST_START, n1, n2, ..., LIST_END, ARROW, y] SEP [...] SEP
        QUERY [LIST_START, n1, n2, ..., LIST_END, ARROW, y] EOS

    rules: [(rule_fn, name), ...]
    """
    input_ids = []
    labels = []
    answer_positions = []

    for _ in range(bs):
        rule_fn, _ = random.choice(rules)
        seq = [SOS]

        demo_lists = []
        for _ in range(num_demos + 1):
            lst = [random.randint(0, NUM_RANGE - 1) for _ in range(list_len)]
            demo_lists.append(lst)

        for i in range(num_demos):
            lst = demo_lists[i]
            y = rule_fn(lst)
            seq.append(LIST_START)
            seq.extend(lst)
            seq.append(LIST_END)
            seq.append(ARROW)
            seq.append(y)
            seq.append(SEP)

        # Query
        qlst = demo_lists[num_demos]
        qy = rule_fn(qlst)
        seq.append(QUERY)
        seq.append(LIST_START)
        seq.extend(qlst)
        seq.append(LIST_END)
        seq.append(ARROW)
        seq.append(qy)
        seq.append(EOS)

        # Pad
        if len(seq) > max_len:
            seq = seq[:max_len]
        seq_padded = seq + [PAD] * (max_len - len(seq))

        # Labels
        lab = [-100] * max_len
        for i in range(min(len(seq), max_len)):
            if i > 0 and seq[i - 1] == ARROW and seq[i] < NUM_RANGE:
                lab[i] = seq[i]

        final_pos = len(seq) - 3
        if final_pos >= max_len:
            final_pos = max_len - 2

        input_ids.append(seq_padded[:max_len])
        labels.append(lab[:max_len])
        answer_positions.append(final_pos)

    return {
        'input_ids': torch.tensor(input_ids, dtype=torch.long),
        'labels': torch.tensor(labels, dtype=torch.long),
        'answer_positions': answer_positions,
    }


# ============================================================
# T3: 跨域类比联想 (Cross-Domain Analogical Transfer)
# ============================================================

# 域定义:
# 域A: 数字 0-9 (token 0-9)
# 域B: 数字 0-9 用 token 10-19 表示 (10=0_B, 11=1_B, ...)
DOMAIN_SIZE = 10

# 关系定义 (域无关: 在任何域内都可以应用)
def rel_succ(x):
    """后继: x → (x+1) % 10"""
    return (x + 1) % DOMAIN_SIZE

def rel_plus2(x):
    """+2: x → (x+2) % 10"""
    return (x + 2) % DOMAIN_SIZE

def rel_plus3(x):
    """+3: x → (x+3) % 10"""
    return (x + 3) % DOMAIN_SIZE

def rel_negate(x):
    """取反: x → (9-x) % 10"""
    return (DOMAIN_SIZE - 1 - x) % DOMAIN_SIZE

def rel_double(x):
    """翻倍: x → (2x) % 10"""
    return (x * 2) % DOMAIN_SIZE

RELATIONS = [
    (rel_succ, '+1'), (rel_plus2, '+2'), (rel_plus3, '+3'),
    (rel_negate, 'neg'), (rel_double, 'dbl'),
]


def domain_encode(x, domain_token):
    """
    将域内数字编码为 token:
        域A (DOM_A): x → x (0-9)
        域B (DOM_B): x → x + 10 (10-19)
    """
    if domain_token == DOM_A:
        return x
    return x + DOMAIN_SIZE


def domain_decode(token, domain_token):
    """token → 域内数字"""
    if domain_token == DOM_A:
        return token
    return token - DOMAIN_SIZE


def gen_t3_batch(relations, bs, num_demos=5, max_len=48,
                 cross_domain=False):
    """
    T3 batch 生成。

    序列格式:
        SOS [DOM, x, ARROW, y] SEP [...] SEP QUERY [DOM, x, ARROW, y] EOS

    cross_domain=False: demos 和 query 同域 (训练)
    cross_domain=True: demos 在域A, query 在域B (测试)
    """
    input_ids = []
    labels = []
    answer_positions = []

    for _ in range(bs):
        rel_fn, _ = random.choice(relations)

        if cross_domain:
            # 跨域: demos 用域A, query 用域B
            demo_domain = DOM_A
            query_domain = DOM_B
        else:
            # 同域: 随机选域A或域B
            domain = random.choice([DOM_A, DOM_B])
            demo_domain = domain
            query_domain = domain

        xs = random.sample(range(DOMAIN_SIZE), min(num_demos + 1, DOMAIN_SIZE))
        seq = [SOS]

        for i in range(num_demos):
            x = xs[i]
            y = rel_fn(x)
            seq.append(demo_domain)
            seq.append(domain_encode(x, demo_domain))
            seq.append(ARROW)
            seq.append(domain_encode(y, demo_domain))
            seq.append(SEP)

        # Query
        qx = xs[num_demos]
        qy = rel_fn(qx)
        seq.append(QUERY)
        seq.append(query_domain)
        seq.append(domain_encode(qx, query_domain))
        seq.append(ARROW)
        seq.append(domain_encode(qy, query_domain))
        seq.append(EOS)

        # Pad
        if len(seq) > max_len:
            seq = seq[:max_len]
        seq_padded = seq + [PAD] * (max_len - len(seq))

        # Labels
        lab = [-100] * max_len
        for i in range(min(len(seq), max_len)):
            if i > 0 and seq[i - 1] == ARROW and seq[i] < NUM_RANGE:
                lab[i] = seq[i]

        final_pos = len(seq) - 3
        if final_pos >= max_len:
            final_pos = max_len - 2

        input_ids.append(seq_padded[:max_len])
        labels.append(lab[:max_len])
        answer_positions.append(final_pos)

    return {
        'input_ids': torch.tensor(input_ids, dtype=torch.long),
        'labels': torch.tensor(labels, dtype=torch.long),
        'answer_positions': answer_positions,
    }


# ============================================================
# 通用训练和评估
# ============================================================

def train_model(model, steps, bs, lr, device, label,
                gen_fn, log_every=200, eval_gen_fn=None):
    """通用训练循环"""
    model.to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    def lr_sched(step):
        warmup = min(steps // 10, 200)
        if step < warmup:
            return step / max(warmup, 1)
        progress = (step - warmup) / max(steps - warmup, 1)
        return 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2

    t0 = time.time()
    for step in range(1, steps + 1):
        model.train()
        s = lr_sched(step)
        for pg in opt.param_groups:
            pg['lr'] = lr * s

        batch = gen_fn(bs)
        ids = batch['input_ids'].to(device)
        lab = batch['labels'].to(device)

        opt.zero_grad()
        _, loss, aux = model(ids, labels=lab)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % log_every == 0 or step == 1:
            eval_fn = eval_gen_fn if eval_gen_fn else gen_fn
            acc = evaluate(model, eval_fn, device, n=200)
            elapsed = time.time() - t0
            ponder = aux.get('ponder_cost', 0)
            print(f"    [{label}] {step:>5d}/{steps} | loss={loss.item():.3f} | "
                  f"acc={acc:.1%} | ponder={ponder:.1f} | "
                  f"{step/elapsed:.1f}it/s", flush=True)

    return model


def evaluate(model, gen_fn, device, n=500, bs=32):
    """评估答案准确率"""
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for _ in range(n // bs):
            batch = gen_fn(bs)
            ids = batch['input_ids'].to(device)
            logits, _, _ = model(ids)

            for b in range(bs):
                pos = batch['answer_positions'][b]
                if pos < 0 or pos >= logits.shape[1]:
                    continue
                pred = logits[b, pos, :NUM_RANGE].argmax().item()
                target_pos = pos + 1
                if target_pos >= ids.shape[1]:
                    continue
                target = ids[b, target_pos].item()
                if target >= NUM_RANGE or target == PAD:
                    continue
                correct += int(pred == target)
                total += 1

    return correct / max(total, 1)


# ============================================================
# 测试执行
# ============================================================

def test_t1_compositional(models, device, steps=5000, bs=32, lr=1e-3):
    """T1: 组合泛化推理"""
    print(f"\n{'='*70}")
    print(f" T1: 组合泛化推理 (Compositional Generalization)")
    print(f" 训练: 单操作 + 2步组合 (30种) → 测试: 3步组合 (125种)")
    print(f"{'='*70}")

    train_ops = make_t1_train_ops()
    test_ops = make_t1_test_ops()
    results = {}

    for name, model in models.items():
        print(f"\n  [{name}] 训练 ({steps} steps)...")

        def train_gen(bs):
            return gen_t1_batch(train_ops, bs, num_demos=5)

        def test_gen(bs):
            return gen_t1_batch(test_ops, bs, num_demos=5)

        model = train_model(model, steps, bs, lr, device, name, train_gen)

        # 评估
        acc_train = evaluate(model, train_gen, device)
        acc_test = evaluate(model, test_gen, device)

        print(f"\n  [{name}] 训练域 (1-2步): {acc_train:.1%}")
        print(f"  [{name}] 测试域 (3步):   {acc_test:.1%}")

        results[name] = {
            'train_acc': acc_train,
            'test_3step': acc_test,
        }

    return results


def test_t2_rule_discovery(models, device, steps=5000, bs=32, lr=1e-3):
    """T2: 规则发现抽象"""
    print(f"\n{'='*70}")
    print(f" T2: 规则发现抽象 (Rule Discovery)")
    print(f" 训练: max/min/first/last/sum → 测试: second_max/median/range")
    print(f"{'='*70}")

    results = {}

    for name, model in models.items():
        print(f"\n  [{name}] 训练 ({steps} steps)...")

        def train_gen(bs):
            return gen_t2_batch(TRAIN_RULES, bs)

        def test_gen(bs):
            return gen_t2_batch(TEST_RULES, bs)

        model = train_model(model, steps, bs, lr, device, name, train_gen)

        # 评估
        acc_train = evaluate(model, train_gen, device)
        acc_test = evaluate(model, test_gen, device)

        # 每个训练规则的准确率
        per_rule_train = {}
        for rule_fn, rule_name in TRAIN_RULES:
            def single_gen(bs, r=[(rule_fn, rule_name)]):
                return gen_t2_batch(r, bs)
            per_rule_train[rule_name] = evaluate(model, single_gen, device, n=200)

        per_rule_test = {}
        for rule_fn, rule_name in TEST_RULES:
            def single_gen(bs, r=[(rule_fn, rule_name)]):
                return gen_t2_batch(r, bs)
            per_rule_test[rule_name] = evaluate(model, single_gen, device, n=200)

        print(f"\n  [{name}] 训练规则总准确率: {acc_train:.1%}")
        for rn, ra in per_rule_train.items():
            print(f"    {rn}: {ra:.1%}")
        print(f"  [{name}] 测试规则总准确率: {acc_test:.1%}")
        for rn, ra in per_rule_test.items():
            print(f"    {rn}: {ra:.1%}")

        results[name] = {
            'train_acc': acc_train,
            'test_acc': acc_test,
            'per_rule_train': per_rule_train,
            'per_rule_test': per_rule_test,
        }

    return results


def test_t3_analogical(models, device, steps=5000, bs=32, lr=1e-3):
    """T3: 跨域类比联想"""
    print(f"\n{'='*70}")
    print(f" T3: 跨域类比联想 (Cross-Domain Analogical Transfer)")
    print(f" 训练: 同域关系 → 测试: 跨域迁移 (A→B)")
    print(f"{'='*70}")

    results = {}

    for name, model in models.items():
        print(f"\n  [{name}] 训练 ({steps} steps)...")

        def train_gen(bs):
            return gen_t3_batch(RELATIONS, bs, cross_domain=False)

        def test_same(bs):
            return gen_t3_batch(RELATIONS, bs, cross_domain=False)

        def test_cross(bs):
            return gen_t3_batch(RELATIONS, bs, cross_domain=True)

        model = train_model(model, steps, bs, lr, device, name, train_gen)

        # 评估
        acc_same = evaluate(model, test_same, device)
        acc_cross = evaluate(model, test_cross, device)

        # 每个关系的跨域准确率
        per_rel = {}
        for rel_fn, rel_name in RELATIONS:
            def cross_gen(bs, r=[(rel_fn, rel_name)]):
                return gen_t3_batch(r, bs, cross_domain=True)
            per_rel[rel_name] = evaluate(model, cross_gen, device, n=200)

        print(f"\n  [{name}] 同域准确率:   {acc_same:.1%}")
        print(f"  [{name}] 跨域准确率:   {acc_cross:.1%}")
        print(f"  [{name}] 跨域迁移率:   {acc_cross / max(acc_same, 0.01):.1%}")
        for rn, ra in per_rel.items():
            print(f"    {rn}: {ra:.1%}")

        results[name] = {
            'same_domain': acc_same,
            'cross_domain': acc_cross,
            'transfer_ratio': acc_cross / max(acc_same, 0.01),
            'per_relation': per_rel,
        }

    return results


# ============================================================
# 主实验
# ============================================================

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def build_models(dim, device):
    """构建 RT 和 Vanilla 模型, 匹配参数量"""
    rt = RTCalm(
        vocab_size=VOCAB_SIZE, dim=dim,
        num_enc_layers=3, num_dec_layers=3,
        num_shared_layers=2, num_heads=8,
        max_iterations=10, num_memory_slots=16,
        comparator_window=6, num_invariant_queries=4,
        lambda_prior=0.5, dropout=0.1,
        mode='discrete',
    )
    rt_params = rt.count_params()

    # 调整 Vanilla 层数以匹配参数量
    best_n, best_diff = 8, float('inf')
    for n in range(6, 16):
        v = VanillaBaseline(VOCAB_SIZE, dim, n, 8)
        diff = abs(v.count_params() - rt_params)
        if diff < best_diff:
            best_diff = diff
            best_n = n

    vanilla = VanillaBaseline(VOCAB_SIZE, dim, best_n, 8)
    van_params = vanilla.count_params()

    print(f"\n  模型参数量:")
    print(f"    RT:      {rt_params:,}")
    print(f"    Vanilla: {van_params:,} ({best_n} layers)")
    print(f"    比率:    {van_params/rt_params:.2f}x")

    return rt, vanilla


def main(steps=5000, bs=32, lr=1e-3, dim=128,
         device='cuda', seed=42, tests='all'):
    print(f"\n{'#'*70}")
    print(f" 认知能力测试套件 (Cognitive Test Suite)")
    print(f" 目标: 测试真正的推理/抽象/联想能力")
    print(f" dim={dim}, steps={steps}, bs={bs}, lr={lr}, seed={seed}")
    print(f"{'#'*70}")

    run_tests = tests.split(',') if tests != 'all' else ['t1', 't2', 't3']
    all_results = {}

    for test_name in run_tests:
        set_seed(seed)
        rt, vanilla = build_models(dim, device)
        models = {'RT': rt, 'Vanilla': vanilla}

        if test_name == 't1':
            all_results['T1'] = test_t1_compositional(models, device, steps, bs, lr)
        elif test_name == 't2':
            all_results['T2'] = test_t2_rule_discovery(models, device, steps, bs, lr)
        elif test_name == 't3':
            all_results['T3'] = test_t3_analogical(models, device, steps, bs, lr)

    # === 汇总 ===
    print(f"\n{'#'*70}")
    print(f" 最终汇总")
    print(f"{'#'*70}")

    for test_key, results in all_results.items():
        print(f"\n  ── {test_key} ──")
        for name, r in results.items():
            print(f"    {name}: {r}")

    # === 质变判断 ===
    print(f"\n{'='*70}")
    print(f" 质变判断")
    print(f"{'='*70}")

    if 'T1' in all_results:
        rt_t1 = all_results['T1'].get('RT', {}).get('test_3step', 0)
        van_t1 = all_results['T1'].get('Vanilla', {}).get('test_3step', 0)
        gap = rt_t1 - van_t1
        verdict = "🏆 RT 质变" if gap > 0.05 else ("≈ 无差异" if abs(gap) < 0.05 else "📉 Vanilla 更好")
        print(f"\n  T1 组合泛化: RT={rt_t1:.1%} vs Van={van_t1:.1%} Δ={gap:+.1%} → {verdict}")

    if 'T2' in all_results:
        rt_t2 = all_results['T2'].get('RT', {}).get('test_acc', 0)
        van_t2 = all_results['T2'].get('Vanilla', {}).get('test_acc', 0)
        gap = rt_t2 - van_t2
        verdict = "🏆 RT 质变" if gap > 0.03 else ("≈ 无差异" if abs(gap) < 0.03 else "📉 Vanilla 更好")
        print(f"  T2 规则发现: RT={rt_t2:.1%} vs Van={van_t2:.1%} Δ={gap:+.1%} → {verdict}")

    if 'T3' in all_results:
        rt_t3 = all_results['T3'].get('RT', {}).get('cross_domain', 0)
        van_t3 = all_results['T3'].get('Vanilla', {}).get('cross_domain', 0)
        gap = rt_t3 - van_t3
        verdict = "🏆 RT 质变" if gap > 0.05 else ("≈ 无差异" if abs(gap) < 0.05 else "📉 Vanilla 更好")
        print(f"  T3 跨域类比: RT={rt_t3:.1%} vs Van={van_t3:.1%} Δ={gap:+.1%} → {verdict}")

    print(f"\n{'='*70}\n")
    return all_results


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, default=5000)
    p.add_argument('--bs', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--dim', type=int, default=128)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--tests', type=str, default='all',
                   help='逗号分隔的测试名: t1,t2,t3 或 all')
    p.add_argument('--device', type=str,
                   default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    main(steps=a.steps, bs=a.bs, lr=a.lr, dim=a.dim,
         device=a.device, seed=a.seed, tests=a.tests)
