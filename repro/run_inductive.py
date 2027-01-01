"""Matched inductive evaluation for SPHN, CARE-SM and compiled CARE-SM.
Run on credentialed compute only; outputs contain aggregate fold metrics.
"""
import argparse
import copy
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from inductive import make_fold
from splits import paper_splits


def terms(path):
    lines = [line.rstrip('\n').split('\t', 1) for line in Path(path).open()]
    result = [None] * len(lines)
    for i, term in lines:
        result[int(i)] = term
    if any(x is None for x in result) or len(set(result)) != len(result):
        raise ValueError('invalid entity or relation index')
    return result


def main():
    import torch
    import torch.nn.functional as F
    from torch_geometric.nn import RGCNConv
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prefix', required=True)
    ap.add_argument('--outcomes', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--results_dir', required=True)
    ap.add_argument('--layers', type=int, required=True)
    ap.add_argument('--epochs', type=int, default=2000)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--run_folds', type=int, default=10)
    a = ap.parse_args()
    if a.epochs < 1 or not 1 <= a.run_folds <= 10 or a.layers < 1:
        ap.error('invalid epoch, fold or layer count')
    names, relations = (terms(a.prefix + suffix) for suffix in ('_entities.tsv', '_relations.tsv'))
    triples = np.loadtxt(a.prefix + '_triples.tsv', delimiter='\t', dtype=np.int64, ndmin=2)
    y = np.asarray(joblib.load(a.outcomes), dtype=np.int64)
    index = {n:i for i,n in enumerate(names)}
    patients = [index[f'<http://nvasc.org/synth_patient_{i}>'] for i in range(len(y))]
    out = Path(a.results_dir) / a.run
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)

    class Net(torch.nn.Module):
        def __init__(self, num_rel):
            super().__init__()
            self.num_lin = torch.nn.Linear(1,32)
            self.act_lin = torch.nn.PReLU(32)
            dims = [32] * a.layers + [3]
            self.convs = torch.nn.ModuleList(RGCNConv(dims[i],dims[i+1],num_rel,num_bases=8)
                                             for i in range(a.layers))
            self.acts = torch.nn.ModuleList(torch.nn.PReLU(32) for _ in range(a.layers-1))
        def forward(self, graph):
            edge, rel, x, num, p = graph
            x = self.act_lin(self.num_lin(num)) + x
            for conv, act in zip(self.convs[:-1], self.acts):
                x = F.dropout(act(conv(x,edge,rel)),p=0.2,training=self.training)
            return F.log_softmax(self.convs[-1](x,edge,rel)[p],dim=1)

    def tensors(g):
        return tuple(torch.as_tensor(x,device=device) for x in
                     (g.edge_index,g.edge_type,g.x,g.numeric,g.patients))
    for k,(tr,va,te) in enumerate(paper_splits(y)[:a.run_folds]):
        path = out / f'fold{k}.json'
        # refuse mixing configs; use new run name for changed settings
        config = dict(seed=a.seed,layers=a.layers,epochs=a.epochs,protocol='inductive-v1')
        if path.exists():
            if json.loads(path.read_text()).get('config') != config:
                raise ValueError('existing fold uses a different configuration')
            continue
        torch.manual_seed(a.seed+k)
        t,v,e,nr = make_fold(names,relations,triples,patients,tr,va,te,seed=a.seed+k)
        t,v,e = map(tensors,(t,v,e))
        yt,yv = (torch.as_tensor(y[i],device=device) for i in (tr,va))
        model = Net(nr).to(device)
        opt = torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=5e-4)
        best,best_state,best_epoch = -1,None,0
        for epoch in range(1,a.epochs+1):
            model.train()
            opt.zero_grad()
            loss = F.nll_loss(model(t),yt)
            loss.backward()
            opt.step()
            model.eval()
            with torch.no_grad():
                acc = float((model(v).argmax(-1)==yv).float().mean())
            if acc > best:
                best,best_state,best_epoch = acc,copy.deepcopy(model.state_dict()),epoch
            if epoch % 200 == 0:
                print(f'fold {k} epoch {epoch} loss {float(loss):.4f} val {acc:.3f} best {best:.3f}@{best_epoch}',flush=True)
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            prob = model(e).exp().cpu().numpy()
        pred = prob.argmax(1)
        rec = dict(run=a.run,fold=k,best_epoch=best_epoch,config=config,
                   acc=accuracy_score(y[te],pred),
                   auc_weighted=roc_auc_score(y[te],prob,average='weighted',multi_class='ovr'),
                   f1_macro=f1_score(y[te],pred,average='macro',zero_division=0))
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(rec,default=float))
        tmp.replace(path)
        print('RESULT',json.dumps(rec,default=float),flush=True)


if __name__ == '__main__':
    main()
