"""Exercise the model on tiny synthetic CPU inputs, without datasets or BasicTS.

Run from any directory: python /path/to/PeriContext/scripts/smoke_test.py
This checks tensor flow and gradients; it does not reproduce benchmark scores.
"""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

# Set this before importing torch so the check cannot allocate a CUDA device.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
script_path = globals().get("__file__", "<stdin>")
ROOT = Path.cwd() if script_path == "<stdin>" else Path(script_path).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from baselines.HyperD.arch import HyperD
from baselines.HyperD.arch.instance_modulator import InstancePeriodicModulator


def require_finite(value, label):
    if not torch.isfinite(value).all().item():
        raise AssertionError(f"Non-finite values in {label}")


def main():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    batch, length, horizon, nodes = 2, 12, 12, 4
    # Small synthetic calendar tables keep this check fast and independent of data.
    daily_len, days = 24, 7
    history = torch.randn(batch, length, nodes, 3)
    history[..., 1] = (
        torch.arange(length, dtype=torch.float32).view(1, length, 1) / daily_len
    )
    history[..., 2] = 2.0 / days
    future = torch.randn(batch, horizon, nodes, 3)
    changed_future = future.clone()
    changed_future[..., 0] = 1000.0 * torch.randn_like(future[..., 0])

    iam = InstancePeriodicModulator(length, nodes, hidden=8, pred_len=horizon)
    reference = torch.randn(batch, horizon, nodes)
    assert torch.equal(iam(history[..., 0], reference), reference), "IAM must start as identity"
    print("PASS IAM zero-initialized identity")

    with TemporaryDirectory(prefix="pericontext-smoke-") as temporary:
        daily = Path(temporary) / "daily_init.npy"
        weekly = Path(temporary) / "weekly_init.npy"
        np.save(daily, rng.normal(size=(daily_len, nodes)).astype(np.float32))
        np.save(weekly, rng.normal(size=(daily_len * days, nodes)).astype(np.float32))
        common = dict(
            seq_len=length, pred_len=horizon, num_nodes=nodes,
            init_path_daily=str(daily), init_path_weekly=str(weekly),
            adj=torch.eye(nodes), alpha=1.0, F_low=1,
            embed_size=8, hidden_size=16, fc_hidden_size=16,
            time_of_day_size=daily_len, day_of_week_size=days,
            iam_hidden=8, iam_per_horizon=False,
            use_pkp=False, use_pckp=False, use_kdl=False,
            use_pr_gate=False, use_main_kalman=False,
        )
        for label, mixer, modulator in (
            ("P00", False, False), ("P10", True, False),
            ("P01", False, True), ("P11", True, True),
        ):
            model = HyperD(**common, use_bie=mixer, use_iam=modulator).cpu()
            model.eval()
            with torch.no_grad():
                output = model(history, future, batch_seen=0, epoch=0, train=False)
                prediction = output["prediction"]
                assert prediction.shape == (batch, horizon, nodes, 1), prediction.shape
                require_finite(prediction, f"{label} eval prediction")
                alternate = model(history, changed_future, batch_seen=0, epoch=0, train=False)
                assert torch.equal(prediction, alternate["prediction"]), (
                    f"{label} eval prediction depends on future targets"
                )
            model.train()
            model.zero_grad(set_to_none=True)
            output = model(history, future, batch_seen=0, epoch=0, train=True)
            require_finite(output["prediction"], f"{label} train prediction")
            require_finite(output["dual_view_loss"], f"{label} auxiliary loss")
            objective = (output["prediction"][..., 0] - future[..., 0]).abs().mean()
            objective = objective + output["dual_view_loss"]
            require_finite(objective, f"{label} objective")
            objective.backward()
            gradients = [p.grad for p in model.parameters() if p.grad is not None]
            assert gradients, f"{label} produced no gradients"
            for gradient in gradients:
                require_finite(gradient, f"{label} gradient")
            print(f"PASS {label}: shape/finite, future-target independence, forward/backward")
    print(f"All synthetic CPU smoke checks passed (torch {torch.__version__}).")


if __name__ == "__main__":
    main()
