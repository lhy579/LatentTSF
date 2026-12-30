import unittest
from types import SimpleNamespace
import torch
from my_AE import AutoEncoder
from my_train import compute_latent_loss
from models.DLinear import Model
from .repair import candidates, forecasts, response
from .train import L, H, TRAIN, VALID, TEST, windows
from .evaluate import inject


class RepairTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        cfg = SimpleNamespace(enc_in=3, seq_len=36, pred_len=6, d_model=5, d_ff=11,
                              moving_avg=5, task_name="long_term_forecast")
        self.ae = AutoEncoder(cfg).eval()
        cfg.enc_in = 5
        self.net = Model(cfg).eval()
        # Distinct weights exercise the moving-average and replicated boundaries.
        with torch.no_grad():
            self.net.Linear_Trend.weight.normal_()
            self.net.Linear_Seasonal.weight.normal_()
        self.w = response(self.net)
        self.x = torch.zeros(3,36,3)
        self.x[0,2,1] = 7
        self.x[0,9,2] = -8
        self.x[0,16,1] = 4
        self.x[1,4,1] = 4

    def test_affine_response_all_hours(self):
        z = torch.randn(4,36,5)
        delta = torch.randn_like(z)
        f = self.net.forecast
        torch.testing.assert_close(f(z+delta)-f(z), self.w@delta, atol=1e-5,rtol=1e-5)

    def test_rank_one_vs_full_rerun(self):
        pred, (b,t,c,v), scores, selected = forecasts(self.x, self.ae, self.net, self.w, budget=2)
        def full(x):
            return self.ae.decode(self.net.forecast(self.ae.encode(x)))
        for i in range(len(t)):
            changed = self.x.clone()
            changed[b[i],t[i],c[i]] = v[i]
            expected = (full(changed)[b[i]] - pred["untouched"][b[i]]).square().mean()
            torch.testing.assert_close(scores["impact"][i],expected,rtol=1e-4,atol=1e-7)
        for method, ids in selected.items():
            changed = self.x.clone()
            changed[b[ids],t[ids],c[ids]] = v[ids]
            torch.testing.assert_close(pred[method],full(changed),atol=1e-5,rtol=1e-5)
        self.assertEqual(torch.bincount(b[selected["impact"]],minlength=3).tolist(),[2,1,0])

    def test_no_budget_or_candidate(self):
        for x in [self.x, self.x*0]:
            pred, *rest = forecasts(x, self.ae, self.net, self.w, budget=0)
            torch.testing.assert_close(pred["impact"],pred["untouched"])

    def test_same_hour_and_endpoints(self):
        x = torch.zeros(1,36,3)
        x[:,0,:] = x[:,-1,:] = 22
        x[:,7,0], x[:,7,1] = 4, 9
        b,t,c,v = candidates(x,3.)
        self.assertEqual((t.tolist(), c.tolist()),([7],[1]))

    def test_split_targets_disjoint(self):
        series = torch.arange(TEST)[:,None]
        for left,right in ((L,TRAIN),(TRAIN,VALID),(VALID,TEST)):
            frames = windows(series,left,right)
            self.assertEqual(frames.shape,(right-left-H+1,L+H,1))
            self.assertEqual(frames[0,L,0],left)
            self.assertEqual(frames[-1,-1,0],right-1)

    def test_injection_history_only(self):
        original = torch.randn(5,L,7)
        old = original.clone()
        a, m = inject(original,12,4.,torch.Generator().manual_seed(2026))
        b, n = inject(original,12,8.,torch.Generator().manual_seed(2026))
        self.assertTrue(torch.equal(m,n) and torch.equal(original,old))
        self.assertEqual(m.sum((1,2)).tolist(),[12]*5)
        torch.testing.assert_close(b-original,2*(a-original))
        torch.testing.assert_close(a[~m],original[~m])

    def test_mixed_strengths(self):
        x = torch.zeros(3, L, 7)
        a, mask = inject(x, 12, "4/8/12", torch.Generator().manual_seed(2026))
        for strength in (4.,8.,12.):
            self.assertEqual((a.abs() == strength).sum((1,2)).tolist(),[4,4,4])
        self.assertEqual(mask.sum().item(),36)

    def test_upstream_cosine_reduction(self):
        z = torch.tensor([[[1.,0.],[0.,2.]]])
        y = torch.tensor([[[1.,0.],[2.,0.]]])
        total, mse, align = compute_latent_loss(z,y,10.,15.)
        self.assertEqual((total.item(),mse.item(),align.item()),(27.5,2.,.5))


if __name__ == "__main__":
    unittest.main()
