"""Checks lambda selection by base-val and mean/std formatting on a synthetic fixture
(the numbers below are dummy test inputs, not experimental results)."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import aggregate as A  # noqa: E402


def test_select_lambda_by_val():
    with tempfile.TemporaryDirectory() as d:
        for seed in (1, 2):
            recs = [dict(method="zeroshot_clip", lam=None, base_acc=1, new_acc=1, hm=1, val_acc=1, train_time_s=0),
                    dict(method="coop", lam=0.0, base_acc=3, new_acc=1, hm=1.5, val_acc=3, train_time_s=1),
                    dict(method="ours", lam=1.0, base_acc=2, new_acc=2, hm=2, val_acc=2, train_time_s=1),
                    dict(method="ours", lam=8.0, base_acc=9, new_acc=0, hm=0, val_acc=5, train_time_s=1)]
            json.dump({"dataset": "x", "shots": 4, "seed": seed, "records": recs},
                      open(os.path.join(d, f"x_{seed}.json"), "w"))
        main, abl = A.aggregate(A.load(d))
        ours = [r for r in main if r["method"].startswith("Ours")][0]
        assert ours["lam"] == 8.0  # chosen by val, even though its HM is worse
        assert len(abl) == 3 and ours["n_seeds"] == 2


if __name__ == "__main__":
    test_select_lambda_by_val()
    print("ok")
