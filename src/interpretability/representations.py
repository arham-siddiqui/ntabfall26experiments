"""Phase 3: representation analysis (sparsity, selectivity, dimensionality, linear probes).

Feature extraction points (prefix-aligned memory scenarios, Task D original prefixes):
  value_pos  the value token of every write          -> probes: bound key, stored value
  query_tok  the QUERY token (last prefix position)  -> probe: value stored in slot 0 / last slot
  query_pos  the queried key position (answer site)  -> probes: answer value, queried key
Sites: residual stream after each layer (all architectures) and the neuron layer
(BDH ``xy_sparse`` and ``x_sparse``; Transformer ReLU MLP hidden units).

Probes are multinomial logistic regressions fitted only on training scenarios, with
hyper-parameters fixed a priori; evaluation uses held-out test scenarios (and transfer sets).
Decodability does not establish causal relevance (Phase 4 tests that).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..data.generator import collate, scenario_queries


def sites_for(model) -> dict[str, list[str]]:
    L = model.n_layer
    s = {"resid": ["embed"] + [f"L{l}.resid_post" for l in range(L)]}
    if model.arch == "bdh":
        s["neuron"] = [f"L{l}.xy_sparse" for l in range(L)]
        s["neuron_x"] = [f"L{l}.x_sparse" for l in range(L)]
    else:
        s["neuron"] = [f"L{l}.mlp_hidden" for l in range(L)]
    return s


def _flat_at(x: torch.Tensor, b: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    if x.dim() == 4:  # (B, H, T, F) or (B, 1, T, D)
        return x[b, :, p, :].reshape(len(b), -1)
    return x[b, p, :]


@torch.no_grad()
def extract(model, scenarios, gen_cfg, device, batch_size=64, dtype=np.float16):
    """Returns features[site][point] = array (n, F) and labels dict per point."""
    names = [n for v in sites_for(model).values() for n in v]
    feats: dict = {n: {"value_pos": [], "query_tok": [], "query_pos": []} for n in names}
    labels = {"value_pos": {"key": [], "value": [], "slot": [], "pos": []},
              "query_tok": {"slot0_value": [], "last_value": []},
              "query_pos": {"answer": [], "qkey": [], "slot": []}}
    V = gen_cfg.vocab()
    for i in range(0, len(scenarios), batch_size):
        scs = scenarios[i : i + batch_size]
        rows = []
        for sc in scs:
            rows += scenario_queries(sc, gen_cfg, "orig")
        b = collate(rows)
        idx, qpos = b["idx"].to(device), b["qpos"].to(device)
        with model.capture(names) as cache:
            model(idx, qpos=qpos)
        # one row per scenario for prefix points (first query of each scenario)
        first = []
        j = 0
        for sc in scs:
            first.append(j)
            j += sc["n_pairs"]
        first = torch.tensor(first, device=device)
        vb, vp = [], []
        for k, sc in enumerate(scs):
            for s, (key, val, pos) in enumerate(zip(sc["keys"], sc["values_orig"], sc["value_pos"])):
                vb.append(int(first[k]))
                vp.append(pos)
                labels["value_pos"]["key"].append(key)
                labels["value_pos"]["value"].append(val)
                labels["value_pos"]["slot"].append(s)
                labels["value_pos"]["pos"].append(pos)
            labels["query_tok"]["slot0_value"].append(sc["values_orig"][0])
            labels["query_tok"]["last_value"].append(sc["values_orig"][-1])
        vb, vp = torch.tensor(vb, device=device), torch.tensor(vp, device=device)
        for r in rows:
            labels["query_pos"]["answer"].append(V.value_index(r["target"]))
            labels["query_pos"]["qkey"].append(r["key"])
            labels["query_pos"]["slot"].append(r["key_slot"])
        allb = torch.arange(len(rows), device=device)
        for n in names:
            x = cache[n]
            feats[n]["value_pos"].append(_flat_at(x, vb, vp).float().cpu().numpy().astype(dtype))
            feats[n]["query_tok"].append(_flat_at(x, first, qpos[first] - 1).float().cpu().numpy().astype(dtype))
            feats[n]["query_pos"].append(_flat_at(x, allb, qpos).float().cpu().numpy().astype(dtype))
    feats = {n: {p: np.concatenate(v) for p, v in d.items()} for n, d in feats.items()}
    labels = {p: {k: np.array(v) for k, v in d.items()} for p, d in labels.items()}
    return feats, labels


# ------------------------------------------------------------------ descriptive statistics
def sparsity_stats(x: np.ndarray, eps: float = 1e-6) -> dict:
    x = x.astype(np.float32)
    zero = np.abs(x) <= eps
    n = x.shape[1]
    l1 = np.abs(x).sum(1)
    l2 = np.sqrt((x**2).sum(1)) + 1e-12
    hoyer = (np.sqrt(n) - l1 / l2) / (np.sqrt(n) - 1)
    return dict(
        frac_zero=float(zero.mean()),
        mean_active=float((~zero).sum(1).mean()),
        frac_active=float((~zero).mean()),
        hoyer=float(hoyer.mean()),
        dead_frac=float((zero.all(0)).mean()),
        dim=int(n),
    )


def participation_ratio(x: np.ndarray, max_n: int = 4000) -> float:
    x = x[:max_n].astype(np.float64)
    x = x - x.mean(0, keepdims=True)
    # eigenvalues of covariance via the (smaller) Gram matrix
    # np.errstate: Apple Accelerate BLAS emits spurious matmul warnings (values verified vs torch)
    with np.errstate(all="ignore"):
        g = x @ x.T if x.shape[0] < x.shape[1] else x.T @ x
    ev = np.clip(np.linalg.eigvalsh(g), 0, None)
    return float(ev.sum() ** 2 / (np.square(ev).sum() + 1e-12))


def selectivity(x: np.ndarray, y: np.ndarray, n_classes: int, min_active: float = 1e-6) -> dict:
    """Per-feature class selectivity (max class mean vs mean of the others), over active features."""
    x = np.abs(x.astype(np.float32))
    means = np.stack([x[y == c].mean(0) if (y == c).any() else np.zeros(x.shape[1]) for c in range(n_classes)])
    active = means.max(0) > min_active
    if not active.any():
        return dict(mean_selectivity=float("nan"), frac_highly_selective=float("nan"), n_active=0)
    m = means[:, active]
    mx = m.max(0)
    rest = (m.sum(0) - mx) / (n_classes - 1)
    si = (mx - rest) / (mx + rest + 1e-12)
    return dict(mean_selectivity=float(si.mean()), median_selectivity=float(np.median(si)),
                frac_highly_selective=float((si > 0.8).mean()), n_active=int(active.sum()))


# ------------------------------------------------------------------ probes
def fit_probe(xtr, ytr, n_classes, device, steps=300, wd=1e-3, lr=0.05):
    xtr = torch.tensor(xtr, dtype=torch.float32, device=device)
    ytr = torch.tensor(ytr, dtype=torch.long, device=device)
    mu, sd = xtr.mean(0, keepdim=True), xtr.std(0, keepdim=True) + 1e-4
    xtr = (xtr - mu) / sd
    W = torch.zeros(xtr.shape[1], n_classes, device=device, requires_grad=True)
    b = torch.zeros(n_classes, device=device, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(xtr @ W + b, ytr) + wd * (W**2).sum()
        loss.backward()
        opt.step()
    return dict(W=W.detach(), b=b.detach(), mu=mu, sd=sd)


def probe_acc(p, x, y, device) -> float:
    x = (torch.tensor(x, dtype=torch.float32, device=device) - p["mu"]) / p["sd"]
    pred = (x @ p["W"] + p["b"]).argmax(-1).cpu().numpy()
    return float((pred == y).mean())


def anova_rank(x: np.ndarray, y: np.ndarray, n_classes: int) -> np.ndarray:
    """Univariate F-statistic ranking of features (training data only)."""
    x = x.astype(np.float32)
    gm = x.mean(0)
    ss_b = np.zeros(x.shape[1])
    ss_w = np.zeros(x.shape[1])
    for c in range(n_classes):
        xc = x[y == c]
        if len(xc) == 0:
            continue
        mc = xc.mean(0)
        ss_b += len(xc) * (mc - gm) ** 2
        ss_w += ((xc - mc) ** 2).sum(0)
    f = ss_b / (ss_w + 1e-8)
    return np.argsort(-f)
