"""Fixed schedule multiplier. Input labels are development cases only."""
import numpy as np

def select_scale(loss_library, neighbor_indices, k=16, margin=0., minimax=False):
    """Return an integer index in [0,4] for each query.

    library dimensions: development case x scale x metric
    scales: 0, 1/4, 1/2, 3/4, 1 times prior schedule
    metrics: HLL field, HLL peak, LLF field, LLF peak
    neighbor_indices: query x ranked development case ids
    """
    bank = np.asarray(loss_library, dtype=np.float64)
    ids = np.asarray(neighbor_indices)
    if bank.ndim != 3 or bank.shape[1:] != (5,4) or ids.ndim != 2:
        raise ValueError('Unexpected dimensions')
    if not 2 <= k <= min(len(bank), ids.shape[1]) or margin < 0:
        raise ValueError('Invalid k or margin')
    if not np.issubdtype(ids.dtype, np.integer) or ids.min() < 0 or ids.max() >= len(bank):
        raise ValueError('Invalid neighbor IDs')
    if not np.isfinite(bank).all() or (bank < 0).any():
        raise ValueError('Invalid loss')
    out = []
    for row in ids:
        obs = bank[row[:k]]
        delta = obs - obs[:, :1]
        ratio = (np.mean(delta, axis=0) + margin * np.std(delta, axis=0, ddof=1)/np.sqrt(k))
        ratio /= np.maximum(np.mean(obs[:,0], axis=0), 1.e-10)
        valid = np.max(ratio, axis=1) <= 0
        score = ratio.max(axis=1) if minimax else ratio.mean(axis=1)
        out.append(np.argmin(np.where(valid, score, np.inf)))
    return np.asarray(out)

if __name__ == '__main__':
    import os,json,zipfile
    assert os.environ.get('COLAB_RELEASE_TAG')
    stats={}
    for root,stem in [('scores','raw'),('scores5','long')]:
        for s in range(4):
            path=f'/content/{root}/{stem}{s}.npz'
            with np.load(path) as source:
                # No fine-grid test losses are loaded.
                lib=source['dev']
                ids=source['ids']
                for name,k,margin in [('guard',16,0.),('margin',16,1.),('near8',8,0.),('near32',32,0.),('global2',96,0.)]:
                    selected=np.array([select_scale(a,b,k,margin) for a,b in zip(lib,ids)])
                    stored=source[name]
                    stats[f'{stem}_{s}_{name}']=[int(stored.size),int((selected!=stored).sum())]
    for case in ['ties','harm','gain']:
        bank=np.ones((16,5,4))
        if case=='harm':bank[:,1:,3]=2.
        if case=='gain':bank[:,3,:]=.5
        assert select_scale(bank,np.arange(16)[None])[0]==(3 if case=='gain' else 0)
    stats['total']=[sum(v[i] for v in stats.values()) for i in range(2)]
    json.dump(stats,open('/content/audit_actions.json','w'),indent=2)
    print('number of decisions, mismatches',stats['total'])

