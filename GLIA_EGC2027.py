import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import KFold, train_test_split
import argparse, json, time, os, sys

GRAINE = 72
TAG = ""
torch.manual_seed(GRAINE)
np.random.seed(GRAINE)

def get_device():
    if torch.cuda.is_available():
        d = torch.device("cuda")
        print(f"[GPU] {torch.cuda.get_device_name(0)}")
        print(f"[GPU] VRAM {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} Go")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        d = torch.device("mps")
        print("[GPU] Apple Silicon MPS")
    else:
        d = torch.device("cpu")
        print("[GPU] CPU uniquement")
    return d

DEVICE = get_device()

CONFIGS = {
    "pedagogique": dict(d=16,  K=2, heads=1, attn_dropout=0.0, dropout=0.0,
                        epochs=300, lr=1e-3, splits=2,  sym=True),
    "cs_aarhus":   dict(d=128, K=2, heads=1, attn_dropout=0.3, dropout=0.5,
                        epochs=100, lr=1e-3, splits=10, sym=True),
    "ckm":         dict(d=64,  K=2, heads=1, attn_dropout=0.3, dropout=0.5,
                        epochs=100, lr=1e-3, splits=10, sym=False),
    "lazega":      dict(d=64,  K=2, heads=1, attn_dropout=0.7, dropout=0.5,
                        epochs=100, lr=1e-3, splits=10, sym=False),
}


def charger_mllink(nom, dossier):
    chemin = os.path.join(dossier, nom)
    if not os.path.isdir(chemin):
        raise FileNotFoundError(
            f"Dossier introuvable : {chemin}\n"
            f"Verifiez --data_dir et le nom du jeu.")

    with open(os.path.join(chemin, "meta_info.txt")) as f:
        lignes = [l.strip() for l in f if l.strip()]
    en_tetes = lignes[0].split()
    valeurs  = lignes[1].split()
    meta     = dict(zip(en_tetes, valeurs))
    n        = int(meta["N"])
    L        = int(meta["L"])
    oriente  = meta.get("E","UNDIRECTED").upper() == "DIRECTED"
    print(f"  [{nom}] n={n}  L={L}  {'oriente' if oriente else 'non oriente'}")

    edges = [[] for _ in range(L)]
    with open(os.path.join(chemin, "net.edges")) as f:
        for ligne in f:
            p = ligne.strip().split()
            if len(p) < 3 or p[0].startswith('#'):
                continue
            l = int(p[0]) - 1
            u = int(p[1])
            v = int(p[2])
            if 0 <= l < L and 0 <= u < n and 0 <= v < n:
                edges[l].append((u, v))
                if not oriente:
                    edges[l].append((v, u))

    for l in range(L):
        uniq = len({(min(u,v),max(u,v)) for u,v in edges[l]})
        print(f"  [{nom}] couche {l} : {uniq} aretes uniques")

    X = None

    noms_noeuds  = [str(i) for i in range(n)]
    noms_couches = [f"couche_{l}" for l in range(L)]
    noms_concepts= []
    return n, L, edges, X, noms_noeuds, noms_couches, noms_concepts, oriente


_GFCA_OK = False
try:
    _ici = os.path.dirname(os.path.abspath(__file__))
    if os.path.join(_ici, "src") not in sys.path:
        sys.path.insert(0, os.path.join(_ici, "src"))
    from pipeline_experimental.f_trans     import f_trans_dossier
    from pipeline_experimental.f_gfca      import f_gfca as _f_gfca
    from pipeline_experimental.f_interface import f_interface as _f_interface
    _GFCA_OK = True
except ImportError:
    pass

GFCA_PARAMS = {
    "cs_aarhus": dict(sigma_min=18,  s_max=3),
    "ckm":       dict(sigma_min=100, s_max=3),
    "lazega":    dict(sigma_min=12,  s_max=3),
}


def contexte_depuis_aretes(edges_par_couche, meta_path, verbeux=False):
    import tempfile, shutil
    lignes = []
    for l, l_edges in enumerate(edges_par_couche):
        for u, v in l_edges:
            lignes.append((l + 1, u, v))
    if not lignes:
        raise ValueError("aucune arete d'entrainement")

    tmp = tempfile.mkdtemp(prefix="glia_pli_")
    try:
        shutil.copy(meta_path, os.path.join(tmp, "meta_info.txt"))
        np.savetxt(os.path.join(tmp, "net.edges"),
                   np.array(lignes, dtype=np.int64), fmt="%d")
        return f_trans_dossier(tmp, verbeux=verbeux)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def X_du_pli(jeu, edges_tr, meta_path, n, variante,
             verbeux=False, sigma_min=None):
    if variante == "identite":
        return np.eye(n, dtype=np.float32), n

    if not _GFCA_OK:
        raise ImportError(
            "moteur Graph-FCA introuvable : le dossier src/ doit etre "
            "a cote de GLIA_EGC2027.py (src/pipeline_experimental, "
            "src/graphfca_kconcepts). Sinon utilisez --x_global.")

    par = dict(GFCA_PARAMS.get(jeu, dict(sigma_min=1, s_max=3)))
    if sigma_min is not None:
        par["sigma_min"] = sigma_min
    K   = contexte_depuis_aretes(edges_tr, meta_path, verbeux=False)
    rap = _f_gfca(K, Z=2, s_max=par["s_max"],
                  sigma_min=par["sigma_min"], verbeux=False)
    Xo  = _f_interface(rap.concepts, K, verbeux=False)

    noeuds = Xo.noeuds
    idx    = {nd: i for i, nd in enumerate(noeuds)}

    def _mat(attr):
        M = np.array(getattr(Xo, attr), dtype=np.float32)
        plein = np.zeros((n, M.shape[1]), dtype=np.float32)
        for nd, i in idx.items():
            try:
                j = int(nd)
            except ValueError:
                continue
            if 0 <= j < n:
                plein[j] = M[i]
        return plein

    if variante in ("phi1", "phi2", "phi3"):
        X = _mat(variante)
    elif variante == "phistar":
        X = (_mat("phi1") + _mat("phi2") + _mat("phi3")) / 3.0
    else:
        raise ValueError(f"variante inconnue : {variante}")

    if verbeux:
        print(f"      f_gfca : m={X.shape[1]}  densite={X.mean():.3f}")
    return X.astype(np.float32), X.shape[1]


class MLGAT(nn.Module):
    def __init__(self, m, d, L, K=2, heads=1,
                 attn_dropout=0.3, dropout=0.5):
        super().__init__()
        self.L = L; self.d = d; self.K = K

        self.W_init  = nn.ModuleList([nn.Linear(m,d,bias=False) for _ in range(L)])

        self.W       = nn.ModuleList([nn.Linear(d,d,bias=False) for _ in range(L)])

        self.att_src = nn.ModuleList([nn.Linear(d,heads,bias=False) for _ in range(L)])
        self.att_dst = nn.ModuleList([nn.Linear(d,heads,bias=False) for _ in range(L)])

        self.beta_raw = nn.Parameter(torch.ones(L,L))

        self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(L)])

        self.decoder = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d, d//2), nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(d//2, 1)
            ) for _ in range(L)
        ])
        self.drop = nn.Dropout(attn_dropout)

        gain = nn.init.calculate_gain('relu')
        for _m in [*self.W_init, *self.W, *self.att_src, *self.att_dst]:
            nn.init.xavier_normal_(_m.weight, gain=gain)
        for _dec in self.decoder:
            for _c in _dec:
                if isinstance(_c, nn.Linear):
                    nn.init.xavier_normal_(_c.weight, gain=gain)

    def encode(self, X_t, adjs):
        n = X_t.shape[0]

        Z = [F.elu(self.W_init[l](X_t)) for l in range(self.L)]

        beta = F.softmax(self.beta_raw, dim=1)

        for _ in range(self.K):
            Z_new = []
            for l in range(self.L):
                agg = torch.zeros(n, self.d, device=X_t.device)
                for lp in range(self.L):
                    e = (self.att_dst[lp](Z[l]).unsqueeze(1)
                       + self.att_src[lp](Z[lp]).unsqueeze(0))
                    e = F.leaky_relu(e, 0.2).mean(-1)
                    e = e.masked_fill(adjs[lp] == 0, float('-inf'))
                    e = torch.clamp(e, min=-1e9)
                    has_neigh = (adjs[lp] > 0).any(dim=1, keepdim=True)
                    e = torch.where(has_neigh.expand_as(e),
                                    e, torch.zeros_like(e))
                    alpha = self.drop(F.softmax(e, dim=1))
                    alpha = alpha * (adjs[lp] > 0).float()
                    alpha = torch.nan_to_num(alpha, nan=0.0)
                    alpha = alpha * (adjs[lp] > 0).float()
                    agg += beta[l,lp] * (alpha @ self.W[lp](Z[lp]))
                Z_new.append(self.norm[l](F.elu(agg)))
            Z = Z_new

        return Z

    def decode(self, Z, u_idx, v_idx, l):
        h = Z[l][u_idx] * Z[l][v_idx]
        return self.decoder[l](h).squeeze(-1)


def adj_normalisee(n, edges, sym=True, device=None):
    A = torch.zeros(n, n)
    for u,v in edges:
        if 0<=u<n and 0<=v<n:
            A[u,v] = 1.0
            if sym: A[v,u] = 1.0
    D = A.sum(1, keepdim=True).clamp(min=1.0)
    A = A / D
    return A.to(device) if device else A

def _paires_uniques(edges, n, oriente):
    if oriente:
        return {(u, v) for u, v in edges if 0 <= u < n and 0 <= v < n and u != v}
    return {(min(u, v), max(u, v))
            for u, v in edges if 0 <= u < n and 0 <= v < n and u != v}


def splitter_mllink(n, edges_par_couche, oriente, n_splits=10,
                    graine=GRAINE, ratio_neg=1, verbeux=False):
    L = len(edges_par_couche)

    mono = set()
    par_couche = []
    for l_edges in edges_par_couche:
        s = _paires_uniques(l_edges, n, oriente)
        par_couche.append(s)
        mono |= s
    mono = sorted(mono)
    mono_arr = np.array(mono, dtype=np.int64)

    if verbeux:
        print(f"    graphe aplati : {len(mono)} aretes uniques "
              f"({'oriente' if oriente else 'non oriente'})")

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=graine)
    plis = []

    for tr_idx, te_idx in kf.split(mono_arr):
        tr_mono = mono_arr[tr_idx]
        te_mono = mono_arr[te_idx]

        if len(te_mono) >= 2:
            te_mono, _val_mono = train_test_split(
                te_mono, train_size=0.5, shuffle=True, random_state=graine)

        set_tr = {tuple(e) for e in tr_mono}
        set_te = {tuple(e) for e in te_mono}

        us_tr, vs_tr, ls_tr, ys_tr = [], [], [], []
        us_te, vs_te, ls_te, ys_te = [], [], [], []
        edges_tr = [[] for _ in range(L)]

        rng = np.random.default_rng(graine)

        for l in range(L):
            pos_l = par_couche[l]

            tr_l = sorted(pos_l & set_tr)
            te_l = sorted(pos_l & set_te)

            edges_tr[l] = list(tr_l)

            noeuds_tr = set()
            for u, v in tr_l:
                noeuds_tr.add(u); noeuds_tr.add(v)
            te_l = [(u, v) for u, v in te_l
                    if u in noeuds_tr and v in noeuds_tr]

            deja = set()

            def tirer_negs(k):
                if k <= 0:
                    return []
                out, essais = [], 0
                while len(out) < k and essais < k * 500:
                    essais += 1
                    u = int(rng.integers(0, n)); v = int(rng.integers(0, n))
                    if u == v:
                        continue
                    e = (u, v) if oriente else (min(u, v), max(u, v))
                    if e in pos_l or e in deja:
                        continue
                    deja.add(e); out.append(e)
                return out

            neg_te = tirer_negs(len(te_l) * ratio_neg)
            neg_tr = tirer_negs(len(tr_l) * ratio_neg)

            for u, v in tr_l:  us_tr.append(u); vs_tr.append(v); ls_tr.append(l); ys_tr.append(1)
            for u, v in neg_tr: us_tr.append(u); vs_tr.append(v); ls_tr.append(l); ys_tr.append(0)
            for u, v in te_l:  us_te.append(u); vs_te.append(v); ls_te.append(l); ys_te.append(1)
            for u, v in neg_te: us_te.append(u); vs_te.append(v); ls_te.append(l); ys_te.append(0)

        plis.append({
            "train": (np.array(us_tr), np.array(vs_tr),
                      np.array(ls_tr), np.array(ys_tr)),
            "test":  (np.array(us_te), np.array(vs_te),
                      np.array(ls_te), np.array(ys_te)),
            "edges_tr": edges_tr,
        })

    return plis


def entrainer_evaluer(nom, n, L, edges, X, cfg, output_dir="resultats"):
    m   = X.shape[1] if X is not None else n
    sym = cfg.get('sym', True)

    print(f"\n{'='*60}")
    print(f"  {nom.upper()}  n={n}  L={L}"
          f"  m={m if X is not None else 'par pli'}"
          f"  epochs={cfg['epochs']}  splits={cfg['splits']}")
    print(f"{'='*60}")
    t0 = time.time()
    x_par_pli = cfg.get("x_par_pli", True)
    variante  = cfg.get("variante", "phi1")
    meta_path = cfg.get("meta_path")
    if not x_par_pli:
        X_t = torch.tensor(X, device=DEVICE)

    oriente = not sym
    plis = splitter_mllink(n, edges, oriente,
                           n_splits=cfg['splits'], graine=GRAINE,
                           verbeux=True)

    aucs_pur, aps_pur = [], []
    aucs_b,   aps_b   = [], []
    bce_log = []
    m_par_pli = []
    profils_distincts = []

    for fold, pli in enumerate(plis):
        torch.manual_seed(GRAINE + fold)
        np.random.seed(GRAINE + fold)

        tr_u, tr_v, tr_l, tr_y = pli["train"]
        te_u, te_v, te_l, te_y = pli["test"]
        edges_tr               = pli["edges_tr"]

        if len(te_y) == 0 or te_y.sum() == 0 or te_y.sum() == len(te_y):
            print(f"\n  Fold {fold+1}/{cfg['splits']} ignore "
                  f"(test vide ou monoclasse)")
            continue

        if x_par_pli:
            try:
                X_k, m = X_du_pli(nom, edges_tr, meta_path, n, variante,
                                  sigma_min=cfg.get("sigma_min"))
            except Exception as e:
                print(f"\n  Fold {fold+1} : echec f_gfca ({e}) — pli ignore")
                continue
            X_t = torch.tensor(X_k, device=DEVICE)
            m_par_pli.append(m)
            profils_distincts.append(int(len(np.unique(X_k, axis=0))))
        else:
            X_k = X

        sc_pur = (X_k[te_u] * X_k[te_v]).sum(1)
        aucs_pur.append(roc_auc_score(te_y, sc_pur))
        aps_pur.append(average_precision_score(te_y, sc_pur))

        adjs = [adj_normalisee(n,edges_tr[l],sym,DEVICE) for l in range(L)]

        model = MLGAT(m, cfg['d'], L, cfg['K'],
                      cfg['heads'],
                      cfg.get('attn_dropout', cfg['dropout']),
                      cfg['dropout']).to(DEVICE)
        opt   = torch.optim.Adam(model.parameters(),
                                  lr=cfg['lr'], weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=cfg['epochs'])

        b_u = torch.tensor(tr_u, dtype=torch.long,  device=DEVICE)
        b_v = torch.tensor(tr_v, dtype=torch.long,  device=DEVICE)
        b_l = torch.tensor(tr_l, dtype=torch.long,  device=DEVICE)
        b_y = torch.tensor(tr_y, dtype=torch.float, device=DEVICE)

        model.train()
        bce_init = bce_fin = 0.0
        log_step = max(1, cfg['epochs']//4)

        for ep in range(cfg['epochs']):
            opt.zero_grad()
            Z = model.encode(X_t, adjs)
            loss = torch.zeros(1, device=DEVICE)
            for l_idx in range(L):
                mask = b_l == l_idx
                if mask.sum() == 0: continue
                sc = model.decode(Z, b_u[mask], b_v[mask], l_idx)
                loss = loss + F.binary_cross_entropy_with_logits(
                    sc, b_y[mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step(); sched.step()
            bce_fin = loss.item()
            if ep == 0: bce_init = bce_fin

            if (ep+1) % log_step == 0 or ep == cfg['epochs']-1:
                sys.stdout.write(
                    f"\r  Fold {fold+1}/{cfg['splits']}"
                    f"  ep {ep+1}/{cfg['epochs']}"
                    f"  BCE={bce_fin:.4f}  ")
                sys.stdout.flush()

        bce_log.append({"init": round(bce_init,4), "fin": round(bce_fin,4),
                         "converge": bce_fin < bce_init})

        model.eval()
        te_ut = torch.tensor(te_u, dtype=torch.long, device=DEVICE)
        te_vt = torch.tensor(te_v, dtype=torch.long, device=DEVICE)
        te_lt = te_l
        sc_te = np.zeros(len(te_u))

        with torch.no_grad():
            Z_e = model.encode(X_t, adjs)
            for l_idx in range(L):
                mask = te_lt == l_idx
                if mask.sum() == 0: continue
                idx_t = torch.from_numpy(
                    np.where(mask)[0]).long().to(DEVICE)
                sc = torch.sigmoid(
                    model.decode(Z_e, te_ut[idx_t], te_vt[idx_t], l_idx)
                ).cpu().numpy()
                sc_te[mask] = sc

        sc_te = np.nan_to_num(sc_te, nan=0.0)
        if 0 < te_y.sum() < len(te_y):
            aucs_b.append(roc_auc_score(te_y, sc_te))
            aps_b.append(average_precision_score(te_y, sc_te))

        conv = "OK" if bce_fin < bce_init else "!!"
        print(f"\n  Fold {fold+1}/{cfg['splits']}"
              f"  BCE {bce_init:.3f}->{bce_fin:.3f} {conv}"
              f"  GLIA_pur={aucs_pur[-1]*100:.2f}%"
              f"  HybrideB={aucs_b[-1]*100:.2f}%")

    elapsed = time.time() - t0
    auc_pur = np.mean(aucs_pur)*100;  ap_pur = np.mean(aps_pur)*100
    auc_b   = np.mean(aucs_b)*100;    ap_b   = np.mean(aps_b)*100
    std_b   = np.std(aucs_b)*100;     std_ap = np.std(aps_b)*100

    print(f"\n{'='*60}")
    print(f"  RESULTATS QE1 — {nom.upper()}")
    print(f"  GLIA pur   : AUC={auc_pur:.2f}%  AP={ap_pur:.2f}%")
    print(f"  Hybride-B* : AUC={auc_b:.2f}% +/-{std_b:.2f}"
          f"  AP={ap_b:.2f}% +/-{std_ap:.2f}")
    print(f"  Gain       : {auc_b-auc_pur:+.2f}pp")
    print(f"  Temps      : {elapsed/60:.1f} min")
    if profils_distincts:
        pd_ = np.mean(profils_distincts)
        print(f"  Profils X distincts : {pd_:.1f}/{n}"
              f"  ({100*pd_/n:.1f} %)   [I_n : 100 %]")
    if m_par_pli:
        print(f"  m par pli  : moyenne={np.mean(m_par_pli):.1f}"
              f"  sigma_m={np.std(m_par_pli):.2f}"
              f"  min={min(m_par_pli)}  max={max(m_par_pli)}")

    if len(aucs_b) >= 5:
        try:
            from scipy.stats import wilcoxon
            stat, p = wilcoxon(aucs_b, aucs_pur)
            sig = "significatif" if p < 0.05 else "non significatif"
            print(f"  Wilcoxon   : stat={stat:.3f}  p={p:.4f}  {sig}")
        except Exception:
            pass

    res = {
        "jeu": nom, "n": n, "L": L, "m": int(m),
        "device": str(DEVICE),
        "protocole": "inductif_strict_MLLink",
        "X_recalculee_par_pli": bool(x_par_pli),
        "m_par_pli": m_par_pli,
        "profils_distincts_par_pli": profils_distincts,
        "profils_distincts_moyen": (round(float(np.mean(profils_distincts)), 1)
                                    if profils_distincts else None),
        "taux_profils_distincts": (round(float(np.mean(profils_distincts))/n, 3)
                                   if profils_distincts else None),
        "m_moyen": round(float(np.mean(m_par_pli)), 2) if m_par_pli else None,
        "sigma_m": round(float(np.std(m_par_pli)), 2) if m_par_pli else None,
        "config_hp": {k: v for k, v in cfg.items() if k != "sym"},
        "GLIA_pur": {
            "AUC": round(auc_pur,2), "AP": round(ap_pur,2),
            "per_fold": [round(x*100,2) for x in aucs_pur],
        },
        "HybrideB": {
            "AUC": round(auc_b,2),   "AP": round(ap_b,2),
            "std_AUC": round(std_b,2), "std_AP": round(std_ap,2),
            "per_fold": [round(x*100,2) for x in aucs_b],
        },
        "BCE": bce_log,
        "elapsed_min": round(elapsed/60,1),
    }

    os.makedirs(output_dir, exist_ok=True)
    fn = os.path.join(output_dir, f"{nom}{TAG}_QE1.json")
    json.dump(res, open(fn,"w"), indent=2, ensure_ascii=False)
    print(f"  Sauvegarde -> {fn}")
    return res
