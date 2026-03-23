"""Smoke test: 验证 rt_calm.py 和 cognitive_tests.py 能正常运行"""
import torch
from rt_calm import RTCalm, VanillaBaseline, MiniCALMAutoencoder, EnergyHead

VOCAB = 35
DIM = 64
BS = 4
SEQ = 32

print("=== 1. RT 模型构建 + Forward ===")
rt = RTCalm(
    VOCAB, dim=DIM, num_enc_layers=2, num_dec_layers=2,
    num_shared_layers=1, num_heads=4, max_iterations=5,
    num_memory_slots=8, comparator_window=4,
    num_invariant_queries=2, mode='discrete'
)
rt.to('cuda')

van = VanillaBaseline(VOCAB, dim=DIM, num_layers=6, num_heads=4)
van.to('cuda')

ids = torch.randint(0, VOCAB, (BS, SEQ)).cuda()
labels = torch.randint(0, VOCAB, (BS, SEQ)).cuda()

logits_rt, loss_rt, aux_rt = rt(ids, labels=labels)
logits_van, loss_van, aux_van = van(ids, labels=labels)

print(f"  RT:      params={rt.count_params():,}, loss={loss_rt.item():.3f}, ponder={aux_rt['ponder_cost']:.2f}")
print(f"  Vanilla: params={van.count_params():,}, loss={loss_van.item():.3f}")

loss_rt.backward()
loss_van.backward()
print("  Backward OK")

print("\n=== 2. CALM Autoencoder ===")
ae = MiniCALMAutoencoder(VOCAB, DIM, latent_dim=32, K=2).cuda()
chunk = torch.randint(0, VOCAB, (BS, 2)).cuda()
logits_ae, z = ae(chunk)
ae_loss = ae.reconstruction_loss(chunk)
ae_loss.backward()
print(f"  AE: z_shape={z.shape}, recon_logits={logits_ae.shape}, loss={ae_loss.item():.3f}")

print("\n=== 3. Cognitive Tests Data Gen ===")
from cognitive_tests import gen_t1_batch, gen_t2_batch, gen_t3_batch
from cognitive_tests import make_t1_train_ops, make_t1_test_ops
from cognitive_tests import TRAIN_RULES, TEST_RULES, RELATIONS

t1_train = make_t1_train_ops()
t1_test = make_t1_test_ops()
print(f"  T1: {len(t1_train)} train ops, {len(t1_test)} test ops")

b1 = gen_t1_batch(t1_train, 8)
print(f"  T1 batch: ids={b1['input_ids'].shape}, labels={b1['labels'].shape}")

b2 = gen_t2_batch(TRAIN_RULES, 8)
print(f"  T2 batch: ids={b2['input_ids'].shape}")

b3_same = gen_t3_batch(RELATIONS, 8, cross_domain=False)
b3_cross = gen_t3_batch(RELATIONS, 8, cross_domain=True)
print(f"  T3 same-domain batch: ids={b3_same['input_ids'].shape}")
print(f"  T3 cross-domain batch: ids={b3_cross['input_ids'].shape}")

print("\n=== 4. End-to-End: RT on T1 data ===")
rt2 = RTCalm(VOCAB, dim=DIM, num_enc_layers=2, num_dec_layers=2,
             num_shared_layers=1, num_heads=4, max_iterations=5,
             num_memory_slots=8, mode='discrete').cuda()
b = gen_t1_batch(t1_train, BS)
ids = b['input_ids'].cuda()
lab = b['labels'].cuda()
logits, loss, aux = rt2(ids, labels=lab)
loss.backward()
print(f"  Loss={loss.item():.3f}, ponder={aux['ponder_cost']:.2f}")

print("\n=== ALL SMOKE TESTS PASSED ===")
