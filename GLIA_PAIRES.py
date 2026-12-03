import sys, os, json, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

_ref = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "GLIA_EGC2027.py")
_ns = {"__file__": _ref, "__name__": "glia_ref"}
exec(compile(open(_ref, encoding="utf-8").read(), _ref, "exec"), _ns)

charger_mllink  = _ns["charger_mllink"]
splitter_mllink = _ns["splitter_mllink"]
adj_normalisee  = _ns["adj_normalisee"]
MLGAT           = _ns["MLGAT"]
CONFIGS         = _ns["CONFIGS"]
GFCA_PARAMS     = _ns["GFCA_PARAMS"]
DEVICE          = _ns["DEVICE"]
GRAINE          = _ns["GRAINE"]
contexte_depuis_aretes = _ns["contexte_depuis_aretes"]
_f_gfca         = _ns["_f_gfca"]
_f_interface    = _ns["_f_interface"]


def psi_du_pli(jeu, edges_tr, meta_path, n, verbeux=False):
    par = GFCA_PARAMS.get(jeu, dict(sigma_min=1, s_max=3))
    K   = contexte_depuis_aretes(edges_tr, meta_path, verbeux=False)
    rap = _f_gfca(K, Z=2, s_max=par["s_max"],
                  sigma_min=par["sigma_min"], verbeux=False)
    Xo  = _f_interface(rap.concepts, K, verbeux=False)

    noeuds = Xo.noeuds
    idx    = {nd: i for i, nd in enumerate(noeuds)}

    M  = np.array(Xo.phi1, dtype=np.float32)
    X  = np.zeros((n, M.shape[1]), dtype=np.float32)
    for nd, i in idx.items():
        try: j = int(nd)
        except ValueError: continue
        if 0 <= j < n: X[j] = M[i]

    mats, desc = [], []
    for c in rap.concepts:
        if c.arite != 2:
            continue
        G = [set() for _ in range(n)]
        for t in c.extension:
            if len(t) != 2: continue
            a, b = t
            if a in idx and b in idx:
                try: ja, jb = int(a), int(b)
                except ValueError: continue
                if 0 <= ja < n and 0 <= jb < n:
                    G[ja].add(jb); G[jb].add(ja)
        deg = np.array([len(g) for g in G], dtype=np.float32)
        A   = np.zeros((n, n), dtype=np.float32)
        actifs = [u for u in range(n) if G[u]]
        for ai, u in enumerate(actifs):
            for v in actifs[ai+1:]:
                inter = len(G[u] & G[v])
                if inter:
                    A[u, v] = A[v, u] = inter / np.sqrt(deg[u] * deg[v])
        mats.append(A)
        desc.append(str(c.pgp))

    if not mats:
        raise ValueError("aucun concept d'arite 2 dans ce pli")

    PSI = np.stack(mats, axis=-1).astype(np.float32)
    if verbeux:
        print(f"      psi : {PSI.shape}  densite={(PSI>0).mean():.3f}"
              f"   X : {X.shape}")
    return PSI, X, desc


class GLIAPaires(nn.Module):
    def __init__(self, m_psi, m_x, d, L, K=2, heads=1,
                 attn_dropout=0.3, dropout=0.5, mode="combine_In"):
        super().__init__()
        self.L, self.mode = L, mode

        if mode in ("concept_seul", "combine_In"):
            self.mlp_psi = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(m_psi, d), nn.ReLU(), nn.Dropout(dropout),
                    nn.Linear(d, d // 2), nn.ReLU(),
                    nn.Linear(d // 2, 1))
                for _ in range(L)])

        if mode in ("gnn_In", "combine_In"):
            self.gnn = MLGAT(m_x, d, L, K, heads, attn_dropout, dropout)

        if mode == "combine_In":
            self.alpha = nn.Parameter(torch.zeros(L, 2))

        gain = nn.init.calculate_gain('relu')
        if hasattr(self, "mlp_psi"):
            for bloc in self.mlp_psi:
                for c in bloc:
                    if isinstance(c, nn.Linear):
                        nn.init.xavier_normal_(c.weight, gain=gain)

    def forward(self, psi_uv, X_t, adjs, u, v, l):
        if self.mode == "concept_seul":
            return self.mlp_psi[l](psi_uv).squeeze(-1)

        if self.mode == "gnn_In":
            Z = self.gnn.encode(X_t, adjs)
            return self.gnn.decode(Z, u, v, l)

        s_c = self.mlp_psi[l](psi_uv).squeeze(-1)
        Z   = self.gnn.encode(X_t, adjs)
        s_g = self.gnn.decode(Z, u, v, l)
        a   = torch.softmax(self.alpha[l], dim=-1)
        s   = a[0] * s_c + a[1] * s_g
        self._dernier_s_c, self._dernier_s_g = s_c, s_g
        return s

    def encode_gnn(self, X_t, adjs):
        return self.gnn.encode(X_t, adjs) if hasattr(self, "gnn") else None


def evaluer(jeu, n, L, edges, cfg, mode, meta_path, verbeux=True,
            pertes_separees=False):
    print(f"\n{'='*66}")
    print(f"  {jeu.upper()}  mode={mode}  n={n}  L={L}")
    print(f"{'='*66}")
    t0  = time.time()
    sym = cfg.get('sym', True)
    plis = splitter_mllink(n, edges, not sym,
                           n_splits=cfg['splits'], graine=GRAINE)

    aucs, aps, bce_log, m_psi_log, alphas = [], [], [], [], []

    for fold, pli in enumerate(plis):
        torch.manual_seed(GRAINE + fold); np.random.seed(GRAINE + fold)
        tr_u, tr_v, tr_l, tr_y = pli["train"]
        te_u, te_v, te_l, te_y = pli["test"]
        edges_tr = pli["edges_tr"]

        if len(te_y) == 0 or te_y.sum() in (0, len(te_y)):
            print(f"  Fold {fold+1} ignore (test vide ou monoclasse)")
            continue

        try:
            PSI, X, _ = psi_du_pli(jeu, edges_tr, meta_path, n)
        except Exception as e:
            print(f"  Fold {fold+1} : echec treillis ({e})")
            continue
        m_psi_log.append(PSI.shape[2])

        if mode in ("gnn_In", "combine_In"):
            X_gnn = np.eye(n, dtype=np.float32)
        else:
            X_gnn = X
        X_t  = torch.tensor(X_gnn, device=DEVICE)
        adjs = [adj_normalisee(n, edges_tr[l], sym, DEVICE) for l in range(L)]

        mod = GLIAPaires(PSI.shape[2], X_gnn.shape[1], cfg['d'], L,
                         cfg['K'], cfg['heads'], cfg['attn_dropout'],
                         cfg['dropout'], mode).to(DEVICE)
        opt = torch.optim.Adam(mod.parameters(), lr=cfg['lr'],
                               weight_decay=1e-5)

        b_u = torch.tensor(tr_u, dtype=torch.long,  device=DEVICE)
        b_v = torch.tensor(tr_v, dtype=torch.long,  device=DEVICE)
        b_y = torch.tensor(tr_y, dtype=torch.float, device=DEVICE)
        b_psi = torch.tensor(PSI[tr_u, tr_v, :], device=DEVICE)
        t_psi = torch.tensor(PSI[te_u, te_v, :], device=DEVICE)
        t_u = torch.tensor(te_u, dtype=torch.long, device=DEVICE)
        t_v = torch.tensor(te_v, dtype=torch.long, device=DEVICE)

        mod.train(); b0 = None
        for ep in range(cfg['epochs']):
            opt.zero_grad()
            loss = torch.zeros(1, device=DEVICE)
            for l in range(L):
                mk = tr_l == l
                if mk.sum() == 0: continue
                mkt = torch.from_numpy(np.where(mk)[0]).long().to(DEVICE)
                sc = mod(b_psi[mkt], X_t, adjs, b_u[mkt], b_v[mkt], l)
                loss = loss + F.binary_cross_entropy_with_logits(
                    sc, b_y[mkt])
                if pertes_separees:
                    if not hasattr(mod, "_dernier_s_c"):
                        raise RuntimeError(
                            "--pertes_separees demande mais le modele n'expose "
                            "pas les scores des deux bras : GLIA_PAIRES.py est "
                            "une version anterieure. Resynchroniser le fichier.")
                    loss = loss + F.binary_cross_entropy_with_logits(
                        mod._dernier_s_c, b_y[mkt])
                    loss = loss + F.binary_cross_entropy_with_logits(
                        mod._dernier_s_g, b_y[mkt])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()
            if b0 is None: b0 = loss.item()
        bce_log.append({"init": round(b0, 4), "fin": round(loss.item(), 4),
                        "converge": loss.item() < b0})

        mod.eval()
        sc_te = np.zeros(len(te_u))
        with torch.no_grad():
            for l in range(L):
                mk = te_l == l
                if mk.sum() == 0: continue
                mkt = torch.from_numpy(np.where(mk)[0]).long().to(DEVICE)
                s = torch.sigmoid(
                    mod(t_psi[mkt], X_t, adjs, t_u[mkt], t_v[mkt], l))
                sc_te[mk] = s.cpu().numpy()
        sc_te = np.nan_to_num(sc_te, nan=0.0)

        auc = roc_auc_score(te_y, sc_te)
        ap  = average_precision_score(te_y, sc_te)
        aucs.append(auc); aps.append(ap)
        if hasattr(mod, "alpha"):
            a = torch.softmax(mod.alpha, dim=-1).detach().cpu().numpy()
            alphas.append(a[:, 0].mean())
        if verbeux:
            print(f"  Fold {fold+1}/{cfg['splits']}  m_psi={PSI.shape[2]:3d}"
                  f"  BCE {b0:.3f}->{loss.item():.3f}"
                  f"  AUC={auc*100:.2f}%")

    dt = time.time() - t0
    res = {
        "jeu": jeu, "mode": mode, "n": n, "L": L,
        "pertes_separees": bool(pertes_separees),
        "AUC": round(float(np.mean(aucs))*100, 2),
        "AP":  round(float(np.mean(aps))*100, 2),
        "std_AUC": round(float(np.std(aucs))*100, 2),
        "per_fold": [round(a*100, 2) for a in aucs],
        "m_psi": m_psi_log, "BCE": bce_log,
        "alpha_concept": (round(float(np.mean(alphas)), 3)
                          if alphas else None),
        "elapsed_min": round(dt/60, 1),
    }
    print(f"\n  AUC={res['AUC']:.2f}% +/-{res['std_AUC']:.2f}"
          f"  AP={res['AP']:.2f}%   ({res['elapsed_min']:.1f} min)")
    if alphas:
        a = np.mean(alphas)
        print(f"  alpha appris : {a:.3f} sur le bras conceptuel,"
              f" {1-a:.3f} sur le GNN")
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jeu", nargs="+", default=["cs_aarhus", "ckm", "lazega"])
    p.add_argument("--data_dir", default="data/raw")
    p.add_argument("--mode", default="combine_In",
                   choices=["concept_seul", "gnn_In", "combine_In"])
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--output_dir", default="resultats_PAIRES")
    p.add_argument("--tag", default="")
    p.add_argument("--pertes_separees", action="store_true")
    args = p.parse_args()

    tag = args.tag or (f"_{args.mode}"
                       + ("_sep" if args.pertes_separees else ""))
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\n{'='*66}")
    print(f"  GLIA-PAIRES — features conceptuelles de paires")
    print(f"  Mode : {args.mode}   Device : {DEVICE}   Graine : {GRAINE}")
    print(f"  Pertes separees par bras : {args.pertes_separees}")
    print(f"{'='*66}")

    tous = {}
    for jeu in args.jeu:
        cfg = dict(CONFIGS.get(jeu, CONFIGS["cs_aarhus"]))
        if args.epochs: cfg["epochs"] = args.epochs
        try:
            n, L, edges, X, _, _, _, ori = charger_mllink(jeu, args.data_dir)
        except FileNotFoundError as e:
            print(f"  {e}"); continue
        cfg['sym'] = not ori
        meta = os.path.join(args.data_dir, jeu, "meta_info.txt")
        tous[jeu] = evaluer(jeu, n, L, edges, cfg, args.mode, meta,
                            pertes_separees=args.pertes_separees)

    if tous:
        fn = os.path.join(args.output_dir, f"TOUS{tag}.json")
        json.dump(tous, open(fn, "w"), indent=2, ensure_ascii=False)
        print(f"\n{'='*66}")
        print("  RECAPITULATIF")
        print(f"{'='*66}")
        REF = {"cs_aarhus": (89.43, 95.93, 97.21),
               "ckm":       (88.52, 98.56, 99.27),
               "lazega":    (72.60, 99.02, 99.56)}
        NOTRE = {"cs_aarhus": (83.98, 90.24), "ckm": (86.40, 94.75),
                 "lazega": (56.48, 83.86)}
        HEUR  = {"cs_aarhus": 90.49, "ckm": 90.22, "lazega": 83.38}
        for jeu, r in tous.items():
            g, npn, ml = REF.get(jeu, (0, 0, 0))
            n_in, n_psi = NOTRE.get(jeu, (0, 0))
            print(f"\n  {jeu.upper()}  mode={r['mode']}")
            print(f"    ce run            : {r['AUC']:6.2f}%"
                  f" +/-{r['std_AUC']:.2f}")
            if r.get("alpha_concept") is not None:
                print(f"    alpha conceptuel  : {r['alpha_concept']:.3f}")
            print(f"    -- composants mesures --")
            print(f"    psi seul          : {n_psi:6.2f}%")
            print(f"    ML-GAT(I_n) seul  : {n_in:6.2f}%")
            print(f"    heuristiques      : {HEUR.get(jeu,0):6.2f}%")
            print(f"    -- references publiees --")
            print(f"    GNN-NE            : {g:6.2f}%")
            print(f"    NN-NPN            : {npn:6.2f}%")
            print(f"    ML-Link complet   : {ml:6.2f}%")
        print(f"\n  -> {fn}")
