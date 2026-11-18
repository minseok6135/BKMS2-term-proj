"""Validate the scaled Adam kernel against PyTorch's dense, zero-gradient Adam."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
FLAGS = ["g++", "-std=c++17", "-O3", "-march=native", "-fno-math-errno"]


def check_gaps(tmp):
    steps = 28000
    events = {1, 4, 55, 254, 256, 257, 350, 500, 510, 800, 1249, 5200, 24200, 24601, 27877}
    p = torch.nn.Parameter(torch.arange(1, 9, dtype=torch.float32) * 0.01)
    opt = torch.optim.Adam([p], lr=0.01)
    reference = []
    for t in range(1, steps + 1):
        p.grad = torch.zeros_like(p)
        if t in events:
            p.grad[:] = torch.tensor(
                [(t % 7 - 3.5) * (1 if k % 2 else -1) * 10 ** (-2 * k) for k in range(8)]
            )
        opt.step()
        if t in events or t == steps:
            reference.append(p.detach().clone().numpy())
    subprocess.run([*FLAGS, str(HERE / "check_update.cpp"), "-o", str(tmp / "check")], check=True)
    actual = np.frombuffer(subprocess.check_output([str(tmp / "check")]), dtype=np.float32).reshape(
        -1, 8
    )
    ref = np.stack(reference)
    np.testing.assert_allclose(actual, ref, rtol=3e-5, atol=3e-5)
    return float(np.max(np.abs(actual - ref)))


def check_training(tmp, trainer):
    rng = np.random.default_rng(101)
    n_users, n_items, pairs_per_user, epochs = 305, 99, 18, 50
    users = np.repeat(np.arange(n_users, dtype=np.int32), pairs_per_user)
    items = np.concatenate(
        [np.sort(rng.choice(n_items, pairs_per_user, replace=False)) for _ in range(n_users)]
    ).astype(np.int32)
    offline = set(zip(users.tolist(), items.tolist()))
    users.tofile(tmp / "users.i32")
    items.tofile(tmp / "items.i32")
    (np.arange(n_users + 1, dtype=np.int32) * pairs_per_user).tofile(tmp / "offsets.i32")

    def read(path, width):
        return np.fromfile(path, dtype=np.float32).reshape(-1, width)

    errors = {}
    for mode in ["adam", "batch_sgd"]:
        d = tmp / mode
        subprocess.run([str(trainer), str(tmp), str(d), "42", mode, str(epochs), "trace"], check=True)

        p = torch.nn.Parameter(torch.tensor(read(d / "init_users.f32", 64)))
        raw = read(d / "init_items.f32", 65)
        q = torch.nn.Parameter(torch.tensor(raw[:, :64].copy()))
        b = torch.nn.Parameter(torch.tensor(raw[:, 64].copy()))
        opt = (torch.optim.Adam if mode == "adam" else torch.optim.SGD)([p, q, b], lr=0.01)
        triples = np.fromfile(d / "triples.i32", dtype=np.int32).reshape(epochs, -1, 3)
        if mode == "adam":
            adam_schedule = triples
        else:
            np.testing.assert_array_equal(triples, adam_schedule)
        for epoch in triples:
            assert set(map(tuple, epoch[:, :2].tolist())) == offline and all(
                (int(u), int(j)) not in offline for u, _, j in epoch
            )
            for start in range(0, len(epoch), 1024):
                u, i, j = torch.from_numpy(epoch[start : start + 1024].T.astype(np.int64))
                xu = (p[u] * q[i]).sum(-1) + b[i]
                xj = (p[u] * q[j]).sum(-1) + b[j]
                l2 = sum(x.square().sum() for x in (p[u], q[i], q[j], b[i], b[j]))
                loss = -F.logsigmoid(xu - xj).mean() + 0.05 * l2 / len(u)
                opt.zero_grad()
                loss.backward()
                opt.step()
        refs = [p.detach().numpy(), np.column_stack((q.detach().numpy(), b.detach().numpy()))]
        results = [read(d / "users.f32", 64), read(d / "items.f32", 65)]
        for x, y in zip(results, refs):
            np.testing.assert_allclose(x, y, atol=2e-5, rtol=2e-5)
        errors[mode] = max(float(np.max(np.abs(x - y))) for x, y in zip(results, refs))
    return errors


def check_original_sampling(tmp, trainer):
    """Replay the new trainer's initial weights and triples against the original SGD binary."""
    d = tmp / "online_fixture"
    d.mkdir()
    n_users, n_items = 28, 43
    rng = np.random.default_rng(4)
    items = np.concatenate(
        [np.sort(rng.choice(n_items, 7, replace=False)) for _ in range(n_users)]
    ).astype(np.int32)
    items.tofile(d / "items.i32")
    np.repeat(np.arange(n_users, dtype=np.int32), 7).tofile(d / "users.i32")
    (7 * np.arange(n_users + 1, dtype=np.int32)).tofile(d / "offsets.i32")
    subprocess.run([*FLAGS, str(HERE.parent / "bpr.cpp"), "-o", str(d / "original")], check=True)
    subprocess.run([str(d / "original"), str(d), str(d / "reference"), "42"], check=True)
    out = d / "trace"
    subprocess.run([str(trainer), str(d), str(out), "42", "batch_sgd", "50", "trace"], check=True)
    p = np.fromfile(out / "init_users.f32", dtype=np.float32).reshape(-1, 64)
    v = np.fromfile(out / "init_items.f32", dtype=np.float32).reshape(-1, 65)
    for u, i, j in np.fromfile(out / "triples.i32", dtype=np.int32).reshape(-1, 3):
        x = p[u].copy()
        y = v[i, :64].copy()
        z = v[j, :64].copy()
        margin = v[i, 64] - v[j, 64] + x @ (y - z)
        g = 1 / (1 + np.exp(margin))
        p[u] += 0.05 * (g * (y - z) - 0.1 * x)
        v[i, :64] += 0.05 * (g * x - 0.1 * y)
        v[j, :64] += 0.05 * (-g * x - 0.1 * z)
        v[i, 64] += 0.05 * (g - 0.1 * v[i, 64])
        v[j, 64] += 0.05 * (-g - 0.1 * v[j, 64])
    max_error = 0.0
    for weights, name in [(p, "users.f32"), (v, "items.f32")]:
        ref = np.fromfile(d / "reference" / name, dtype=np.float32).reshape(weights.shape)
        max_error = max(max_error, float(np.max(np.abs(weights - ref))))
        np.testing.assert_allclose(weights, ref, rtol=1e-5, atol=1e-5)
    return max_error


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trainer", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with TemporaryDirectory() as temp:
        tmp = Path(temp)
        evidence = {
            "torch": torch.__version__,
            "long_gap_test_steps": 28000,
            "training_oracle_epochs": 50,
            "training_oracle_batch_steps": 300,
            "long_gap_max_abs_weight_error": check_gaps(tmp),
            "training_oracle_max_abs_weight_error": check_training(tmp, args.trainer.resolve()),
            "original_sgd_replay_max_abs_weight_error": check_original_sampling(
                tmp, args.trainer.resolve()
            ),
            "result": "passed",
        }
        print(json.dumps(evidence, indent=2))
        args.evidence.parent.mkdir(exist_ok=True, parents=True)
        args.evidence.write_text(json.dumps(evidence, indent=2) + "\n")
