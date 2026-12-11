import sys, json, time
import torch
import torch.nn as nn
import torch.nn.functional as F

seed = int(sys.argv[1])
FRAC = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

P = 97
VOCAB = P + 2
OP_TOKEN = P
EQ_TOKEN = P + 1
SEQ_LEN = 4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
BATCH = 512
LR = 1e-3
WD = 1.0
BETAS = (0.9, 0.98)
WARMUP = 10
EVAL_EVERY = 200 if STEPS <= 25000 else 500

a = torch.arange(P).repeat_interleave(P)
b = torch.arange(P).repeat(P)
c = (a + b) % P
Xs = torch.stack([a, torch.full_like(a, OP_TOKEN), b, torch.full_like(a, EQ_TOKEN)], dim=1)
Ys = c.clone()
N = Xs.shape[0]
g = torch.Generator().manual_seed(seed)
perm = torch.randperm(N, generator=g)
n_train = int(FRAC * N)
tr_idx, te_idx = perm[:n_train], perm[n_train:]
assert len(set(tr_idx.tolist()) & set(te_idx.tolist())) == 0, "LEAK"
Xtr, Ytr = Xs[tr_idx].to(device), Ys[tr_idx].to(device)
Xte, Yte = Xs[te_idx].to(device), Ys[te_idx].to(device)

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
        return x + self.mlp(self.ln2(x))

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
        return self.head(self.ln_f(x[:, -1]))

model = GrokTransformer().to(device)
decay = [p for p in model.parameters() if p.ndim >= 2]
nodecay = [p for p in model.parameters() if p.ndim < 2]
opt = torch.optim.AdamW([{'params': decay, 'weight_decay': WD}, {'params': nodecay, 'weight_decay': 0.0}],
                        lr=LR, betas=BETAS)

@torch.no_grad()
def evaluate(X, Y):
    model.eval(); corr = 0
    for i in range(0, X.shape[0], 4096):
        corr += (model(X[i:i+4096]).argmax(-1) == Y[i:i+4096]).sum().item()
    model.train(); return corr / X.shape[0]

curve = []; jump_step = None; memorize_step = None
t0 = time.time()
for step in range(STEPS):
    for pg in opt.param_groups:
        pg['lr'] = LR * (step + 1) / WARMUP if step < WARMUP else LR
    bi = torch.randint(0, Xtr.shape[0], (min(BATCH, Xtr.shape[0]),), device=device)
    loss = F.cross_entropy(model(Xtr[bi]), Ytr[bi])
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    s = step + 1
    if s % EVAL_EVERY == 0 or s == STEPS:
        tr, te = evaluate(Xtr, Ytr), evaluate(Xte, Yte)
        curve.append({'step': s, 'train_acc': round(tr, 4), 'test_acc': round(te, 4)})
        if memorize_step is None and tr >= 0.99: memorize_step = s
        if jump_step is None and te >= 0.99: jump_step = s

print("RESULT " + json.dumps({
    'final_test_accuracy': curve[-1]['test_acc'],
    'final_train_accuracy': curve[-1]['train_acc'],
    'jump_step': jump_step,
    'memorize_step_train99': memorize_step,
    'settings': {'p': P, 'train_frac': FRAC, 'steps': STEPS, 'lr': LR, 'weight_decay': WD,
                 'betas': list(BETAS), 'batch': BATCH, 'warmup': WARMUP,
                 'layers': 2, 'width': 128, 'heads': 4, 'optimizer': 'AdamW',
                 'n_train': int(n_train), 'n_test': int(N - n_train), 'seed': seed,
                 'device': device, 'wall_sec': round(time.time() - t0, 1)},
    'curve': curve,
}))
