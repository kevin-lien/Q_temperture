import numpy as np
from experiments.exp_x1_weights import weights


def test_recovery():
    v = weights(np.array([[0.,.8,.2,.6,.9,.9]]), 1., 1)
    np.testing.assert_allclose(v["L"], [[.8,0,.4,.3,0]])
    np.testing.assert_allclose(v["H"], [[.8,0,0,.1,0]])
    np.testing.assert_allclose(v["R"], [[.8,0,.1,.15,0]])


def test_boundary():
    p = np.zeros((2,51))
    p[0,-1] = 1
    for v in weights(p,.29).values():
        assert v.shape==(2,46) and v.sum()==v[0,45]==1


def test_online_weights_match_offline_and_shuffle():
    import torch
    from experiments.self_bc import select_rows
    p = np.random.default_rng(5).random((16, 51))
    expected = weights(p, .294637)
    for mode, key in [('peak','H'), ('recovery','R'), ('random_recovery','R')]:
        w, picked, count = select_rows(mode, torch.tensor(p.T).float(), torch.zeros(50,16),
                                      torch.zeros(16), 5, .294637)
        assert int(picked.sum()) == count and not picked[46:].any()
        actual, ref = w[:46].T.numpy(), expected[key]
        if mode == 'random_recovery':
            actual, ref = np.sort(actual.ravel()), np.sort(ref.ravel())
        np.testing.assert_allclose(actual, ref, atol=1e-6)
