"""Fit and evaluate instrument assignments using past and future note embeddings."""

from __future__ import annotations

import argparse

import numpy as np
import torch
from torch import nn

from rescore.transcriber import score_context as context, score_parts as parts
from benchmarks.written_attacks import publish
from benchmarks.written_auxiliary import available
from benchmarks.written_eval import CACHE, WORK, records, save
from benchmarks.written_instruments import data, metric
from benchmarks.written_timbre import model_path


def prepare(rows):
    examples = []
    for row in rows:
        item = data(row)
        item["graph"] = context.relations(item["seconds"], item["successor"])
        examples.append(item)
    return examples


def training_tensors(rows, mean, std):
    offset = 0
    blocks = []
    for row in rows:
        x, y = row["x"], row["y"]
        ids, weights, hints = row["graph"]
        blocks.append((((x-mean)/std).clip(-6, 6), y.astype(np.float32),
                       ids + offset, weights, hints))
        offset += len(x)
    return tuple(torch.from_numpy(np.vstack(items)) for items in zip(*blocks, strict=True))


class Graph(nn.Module):
    """Compare the local sound to nearby entries after a common nonlinear encoding."""

    def __init__(self, inputs, hints, labels):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(inputs, 128), nn.SiLU(), nn.Dropout(.2),
                                    nn.Linear(128, 64), nn.SiLU())
        self.decode = nn.Sequential(nn.Dropout(.15), nn.Linear(256 + hints, 96), nn.SiLU(),
                                    nn.Dropout(.2), nn.Linear(96, labels))
        self.local = nn.Linear(64, labels)

    def forward(self, x, ids, weights, hints):
        hidden = self.encode(x)
        messages = hidden[ids] * weights[:, :, None]
        block = torch.cat((hidden, messages[:, :2].mean(1), messages[:, 2:6].mean(1),
                           messages[:, 6:].mean(1), hints), dim=1)
        return self.decode(block), self.local(hidden)

    def portable(self, mean, std):
        params = dict(mean=mean, std=std, context=2)
        for i, module in enumerate((self.encode[0], self.encode[3], self.decode[1], self.decode[4])):
            params[f"g_w{i}"] = module.weight.detach().numpy().T.copy()
            params[f"g_b{i}"] = module.bias.detach().numpy().copy()
        return params


def train(rows, seed, epochs):
    torch.manual_seed(seed)
    rows = [row for row in rows if len(row["x"])]
    x = np.vstack([row["x"][row["y"].any(1)] for row in rows])
    mean, std = x.mean(0), x.std(0).clip(.025)
    xx, yy, ids, weights, hints = training_tensors(rows, mean, std)
    valid = torch.where(yy.any(1))[0]
    print("fitting", xx.shape, len(valid), seed, flush=True)
    net = Graph(xx.shape[1], hints.shape[1], yy.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.045)
    criterion = nn.BCEWithLogitsLoss()
    for epoch in range(1, max(epochs)+1):
        net.train()
        for batch in valid[torch.randperm(len(valid))].split(512):
            # Gather only the rows needed for this batch. Keeping unmatched
            # neighbours in the encoder avoids any dependence on reference notes.
            neighbours = ids[batch]
            subset = torch.cat((batch, neighbours.flatten()))
            h = net.encode(xx[subset])
            local = h[:len(batch)]
            messages = h[len(batch):].view(len(batch), 8, -1) * weights[batch, :, None]
            inputs = torch.cat((local, messages[:, :2].mean(1), messages[:, 2:6].mean(1),
                                messages[:, 6:].mean(1), hints[batch]), dim=1)
            loss = criterion(net.decode(inputs), yy[batch]) + .25*criterion(net.local(local), yy[batch])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch in epochs:
            net.eval()
            params = net.portable(mean, std)
            n = len(rows[0]["x"])
            with torch.no_grad():
                test = net(xx[:n], ids[:n], weights[:n], hints[:n])[0].sigmoid().numpy()
            np.testing.assert_allclose(test, context.predict(rows[0]["x"], params, rows[0]["graph"]),
                                       atol=3e-6)
            yield epoch, params


def run(refit, seed, epochs):
    rows = records("train", "dev") if refit else records("train")
    extra = list(available(True))
    if len(extra) != 112:
        raise ValueError("Expected all 112 disjoint auxiliary windows")
    fit = prepare(rows + extra)
    stage = "refit" if refit else "dev"
    tag = f"context-{stage}-{seed}"
    results = {}
    if not refit:
        dev = prepare(records("dev"))
        with np.load(model_path("spatial", "concert-dev"), allow_pickle=False) as f:
            trees = dict(f)
        with np.load(CACHE/"models"/"instrument-concert-concert-dev-local-8.npz", allow_pickle=False) as f:
            local = dict(f)
        tree = [parts.probabilities(r["x"],trees,int(trees["features"])) for r in dev]
        dense = [parts.neural(r["x"],local) for r in dev]
        baseline = [.35*t+.65*d for t,d in zip(tree,dense,strict=True)]
        results["baseline"] = metric(dev, baseline)
        print("baseline", results["baseline"], flush=True)
    for epoch, params in train(fit, seed, epochs):
        publish(CACHE/"models"/f"instrument-{tag}-{epoch}.npz", **params)
        if refit:
            continue
        graph = [context.predict(r["x"],params,r["graph"]) for r in dev]
        scores = {}
        for key,other in (("graph",graph),("trees",tree),("local",dense),("baseline",baseline)):
            pred = [.5*g+.5*p for g,p in zip(graph,other,strict=True)]
            scores[key] = metric(dev, pred)
        results[str(epoch)] = scores
        print(epoch, scores, flush=True)
        save(WORK/f"{tag}.json",results)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit",action="store_true")
    parser.add_argument("--seed",type=int,default=19)
    parser.add_argument("--epochs",type=int,nargs="+",default=[4,8,12,20,32])
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
