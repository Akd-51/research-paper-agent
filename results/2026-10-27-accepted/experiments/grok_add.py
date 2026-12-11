import sys, json, math, time
import torch
import torch.nn as nn
import torch.nn.functional as F

seed = int(sys.argv[1])
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

P = 97
VOCAB = P + 2          # residues 0..P-1, plus OP and '='
OP_TOKEN = P
EQ_TOKEN = P + 1
SEQ_LEN = 4            # [a, op, b, =] ; predict c from the '=' position (causal mask => c never an input)

device = 'cuda' if torch.cuda.is_available() else 'cpu'

FRAC = 0.5
BATCH = 512
STEPS = 20000
LR = 1e-3
WD = 1.0
BETAS = (0.9, 0.98)
WARMUP = 10
EVAL_EVERY = 200
EVAL_BATCH = 4096

# ---------- data: all 97*97 equations, random 50/50 split ----------
a = torch.arange(P).repeat_interleave(P)
b = torch.arange(P).repeat(P)
c = (a + b) % P
Xs = torch.stack([a, torch.full_like(a, OP_TOKEN), b, torch.full_like(a, EQ_TOKEN)], dim=1)  # (P*P, 4)
Ys = c.clone()
N = Xs.shape[0]

g = torch.Generator().manual_seed(seed)
perm = torch.randperm(N, generator=g)
n_train = int(FRAC * N)
tr_idx, te_idx = perm[:n_train], perm[n_train:]
assert len(set(tr_idx.tolist()) & set(te_idx.tolist())) == 0, "LEAK: train/test overlap"
Xtr, Ytr = Xs[tr_idx].to(device), Ys[tr_idx].to(device)
Xte, Yte = Xs[te_idx].to(device), Ys[te_idx].to(device)

# ---------- model ----------
class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        L = x.shape[1]
        mask = torch.triu(torch.full((L, L), float('-inf'), device=x.device), diagonal=1)
        h = self.ln1(x)
        att, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + att
        x = x + self.mlp(self.ln2(x))
        return x

class GrokTransformer(nn.Module):
    def __init__(self, d=128, h=4, layers=2, L=SEQ_LEN):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(L, d)
        self.blocks = nn.ModuleList([Block(d, h) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, P, bias=False)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))[None]
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x[:, -1])          # '=' position only
        return self.head(x)

model = GrokTransformer().to(device)
n_params = sum(p.numel() for p in model.parameters())
n_nonemb = n_params - model.tok.weight.numel() - model.pos.weight.numel() - model.head.weight.numel()

decay, nodecay = [], []
for n, p in model.named_parameters():
    (nodecay if p.ndim < 2 else decay).append(p)
opt = torch.optim.AdamW([{'params': decay, 'weight_decay': WD},
                         {'params': nodecay, 'weight_decay': 0.0}],
                        lr=LR, betas=BETAS)

def lr_at(step):
    return LR * (step + 1) / WARMUP if step < WARMUP else LR

@torch.no_grad()
def evaluate(X, Y):
    model.eval()
    correct = 0
    for i in range(0, X.shape[0], EVAL_BATCH):
        correct += (model(X[i:i + EVAL_BATCH]).argmax(-1) == Y[i:i + EVAL_BATCH]).sum().item()
    model.train()
    return correct / X.shape[0]

curve = []
jump_step = None
memorize_step = None     # first step train acc >= 0.99
t0 = time.time()
step = 0
while step < STEPS:
    for pg in opt.param_groups:
        pg['lr'] = lr_at(step)
    bi = torch.randint(0, Xtr.shape[0], (BATCH,), device=device)
    logits = model(Xtr[bi])
    loss = F.cross_entropy(logits, Ytr[bi])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    step += 1
    if step % EVAL_EVERY == 0 or step == STEPS:
        tr_acc = evaluate(Xtr, Ytr)
        te_acc = evaluate(Xte, Yte)
        curve.append({'step': step, 'train_acc': round(tr_acc, 4), 'test_acc': round(te_acc, 4)})
        if memorize_step is None and tr_acc >= 0.99:
            memorize_step = step
        if jump_step is None and te_acc >= 0.99:
            jump_step = step

final_test = curve[-1]['test_acc']
final_train = curve[-1]['train_acc']
pre = [c['step'] for c in curve if c['test_acc'] < 0.2]
last_overfit = pre[-1] if pre else None

print("RESULT " + json.dumps({
    'final_test_accuracy': final_test,
    'final_train_accuracy': final_train,
    'jump_step': jump_step,
    'last_step_below_20pct_test': last_overfit,
    'memorize_step_train99': memorize_step,
    'non_embedding_params': n_nonemb,
    'settings': {'p': P, 'train_frac': FRAC, 'steps': STEPS, 'lr': LR, 'weight_decay': WD,
                 'betas': list(BETAS), 'batch': BATCH, 'warmup': WARMUP,
                 'layers': 2, 'width': 128, 'heads': 4, 'optimizer': 'AdamW',
                 'n_train': int(n_train), 'n_test': int(N - n_train),
                 'device': device, 'wall_sec': round(time.time() - t0, 1)},
    'curve': curve,
}))
