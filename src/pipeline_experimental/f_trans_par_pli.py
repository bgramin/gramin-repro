import numpy as np
import os
import tempfile
import shutil
from sklearn.model_selection import KFold, train_test_split
from typing import List, Tuple, Dict, Optional

SEED_MLLINK = 72
K_FOLDS     = 10


def generer_splits_mllink(
    net_edges: np.ndarray,
    k: int = K_FOLDS,
    seed: int = SEED_MLLINK,
) -> List[Dict]:
    all_uv = net_edges[:, 1:3]
    all_uv_canon = np.array([[min(r[0], r[1]), max(r[0], r[1])]
                              for r in all_uv])
    unique_uv = np.unique(all_uv_canon, axis=0)

    kf    = KFold(n_splits=k, shuffle=True, random_state=seed)
    folds = []

    for train_idx, test_idx in kf.split(unique_uv):
        train_uv   = unique_uv[train_idx]
        test_uv_all = unique_uv[test_idx]
        test_uv, val_uv = train_test_split(
            test_uv_all, train_size=0.5, shuffle=True, random_state=seed
        )
        folds.append({
            'train': train_uv,
            'test':  test_uv,
            'valid': val_uv,
        })

    return folds


def f_trans_pli(
    net_edges: np.ndarray,
    meta_info_path: str,
    pli: int,
    splits: Optional[List[Dict]] = None,
    seed: int = SEED_MLLINK,
    verbeux: bool = False,
) -> Tuple:
    from pipeline_experimental.f_trans import f_trans_dossier

    if splits is None:
        splits = generer_splits_mllink(net_edges, seed=seed)

    train_set = set(map(tuple, splits[pli]['train']))

    lignes_train = np.array([
        r for r in net_edges
        if (min(r[1], r[2]), max(r[1], r[2])) in train_set
    ])

    if len(lignes_train) == 0:
        raise ValueError(f"Pli {pli} : aucune arête de train !")

    tmpdir = tempfile.mkdtemp(prefix=f"glia_pli{pli}_")
    try:
        shutil.copy(meta_info_path, os.path.join(tmpdir, 'meta_info.txt'))
        np.savetxt(os.path.join(tmpdir, 'net.edges'), lignes_train, fmt='%d')
        K_train = f_trans_dossier(tmpdir, verbeux=verbeux)
    finally:
        shutil.rmtree(tmpdir)

    n_train = len(K_train.O)
    n_test  = len(splits[pli]['test'])
    n_val   = len(splits[pli]['valid'])

    if verbeux:
        print(f"[f_trans_pli] Pli {pli} : "
              f"|E_train|={len(lignes_train)}, "
              f"|E_test|={n_test}, |E_val|={n_val}, "
              f"|O|={n_train}")

    return K_train, splits


def pipeline_par_pli(
    mllink_net_dir: str,
    pipeline_data_dir: str,
    dataset_mllink: str,
    dataset_pipeline: str,
    sigma_min: int,
    s_max: int = 3,
    k: int = K_FOLDS,
    seed: int = SEED_MLLINK,
    verbeux: bool = True,
) -> Dict:
    from pipeline_experimental.f_gfca import f_gfca
    from pipeline_experimental.f_interface import f_interface
    import time, numpy as np

    net_path  = os.path.join(mllink_net_dir, dataset_mllink, 'net.edges')
    meta_path = os.path.join(mllink_net_dir, dataset_mllink, 'meta_info.txt')

    net_edges = np.loadtxt(net_path, dtype=int)
    splits    = generer_splits_mllink(net_edges, k=k, seed=seed)

    m_plis, m1_plis, m2_plis, T_plis = [], [], [], []
    X_plis  = []

    for pli in range(k):
        if verbeux:
            print(f"\n[pipeline_par_pli] Pli {pli}/{k-1}...")
        t0 = time.time()

        K_train, _ = f_trans_pli(
            net_edges, meta_path, pli, splits=splits, verbeux=verbeux
        )
        rapport = f_gfca(K_train, Z=2, s_max=s_max,
                         sigma_min=sigma_min, verbeux=False)
        concepts = rapport.concepts
        X = f_interface(concepts, K_train, verbeux=False)

        T     = time.time() - t0
        m     = len(concepts)
        m1    = sum(1 for c in concepts if c.arite == 1)
        m2    = sum(1 for c in concepts if c.arite == 2)

        m_plis.append(m); m1_plis.append(m1)
        m2_plis.append(m2); T_plis.append(T)
        X_plis.append(X)

        if verbeux:
            print(f"  m={m}(m1={m1},m2={m2}), T={T:.1f}s")

    return {
        'm_par_pli':  m_plis,
        'm1_par_pli': m1_plis,
        'm2_par_pli': m2_plis,
        'T_par_pli':  T_plis,
        'X_par_pli':  X_plis,
        'splits':     splits,
    }
