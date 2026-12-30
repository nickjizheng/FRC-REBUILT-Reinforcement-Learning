"""Initialize a trainable soft departure logit from successful training trips only."""
import argparse
import json
from pathlib import Path

import torch


def examples(folder):
    for path in sorted(folder.glob("????_train.json")):
        if int(path.name[:4]) > 39:
            continue
        batch = json.loads(path.read_text(encoding="utf8"))
        if batch["summary"]["kind"] != "train":
            raise ValueError(path)
        for rows in batch["paths"]:
            for i in range(1, len(rows)):
                if rows[i-1][1] != "collect" or rows[i][1] != "return":
                    continue
                end = i
                while end < len(rows) and rows[end][1] in ("return", "shoot"):
                    end += 1
                if rows[end-1][6] <= rows[i][6]:
                    continue
                j = i
                while j and (j == i or rows[j][1] == "collect"):
                    old = max(0, j-5)
                    while old < j and rows[old][1] != "collect":
                        old += 1
                    yield rows[j][4]/64, (rows[j][4]-rows[old][4])/16, int(j==i)
                    j -= 5


def fit(folder):
    batch = torch.tensor(list(examples(folder)), dtype=torch.float64)
    x, y = batch[:, :2], batch[:, 2:3]
    model = torch.nn.Linear(2, 1, dtype=torch.float64)
    torch.nn.init.zeros_(model.weight)
    torch.nn.init.zeros_(model.bias)
    opt = torch.optim.LBFGS(model.parameters(), max_iter=100, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
        loss += 1.e-5 * model.weight.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    print("rows", len(y), "departures", int(y.sum()), "fitted logit", model.state_dict())
    return model.float().state_dict()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    state = fit(args.folder)
    with args.output.open("xb") as f:
        torch.save(state, f)
