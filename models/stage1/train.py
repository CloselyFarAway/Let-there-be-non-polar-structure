"""Fit the existing Stage1 network to aligned endpoints, starting with clean inputs."""
import argparse
import csv
import json
import math
from pathlib import Path
import random

import torch
from .model import Stage1, endpoint_loss
from .lattice import deform, target_strain
from .augmentation import augment


def split_pairs(pairs, seed, overfit=0):
    if overfit:
        return sorted(pairs,key=lambda p:(p['rms_displacement']<=1e-5,len(p['z']),p['mpid']))[:overfit],[],[]
    # Formula grouping prevents identical compositions crossing splits, but
    # does not guarantee prototype-level separation.
    groups={}
    for p in pairs:
        groups.setdefault(p['formula'],[]).append(p)
    keys=sorted(groups)
    random.Random(seed).shuffle(keys)
    if len(keys)<3:
        raise ValueError('Need >=3 composition groups; use --overfit for a smoke test')
    n=max(1,round(len(keys)*0.1))
    return tuple([p for k in ks for p in groups[k]] for ks in (keys[2*n:],keys[:n],keys[n:2*n]))


def tensors(p, device):
    return [torch.tensor(p[k],device=device,dtype=torch.long if k=='z' else torch.float32)
            for k in ('z','polar','parent','polar_lattice','parent_lattice')]


def fit_step(model, p, device, rng=None, augmented=False, lattice_weight=1.0):
    z,f,g,l,m=tensors(p,device)
    if augmented:
        t=rng.random()
        frame=(1-t)*f+t*g
        frame_lattice=deform(l,t*target_strain(l,m))
        a=augment(z,f,g,l,frame,frame_lattice,t)
        f,l=a['frac'],a['lattice']
    pred=model(z,f,l)
    loss, parts=endpoint_loss(pred,g-f,l,m,lattice_weight)
    return loss,parts,pred


@torch.no_grad()
def evaluate(model, pairs, device, lattice_weight):
    model.eval()
    totals=[0.0]*4
    for p in pairs:
        loss, parts, _=fit_step(model,p,device,lattice_weight=lattice_weight)
        _,f,g,_,m=tensors(p,device)
        delta=g-f
        baseline=((delta-delta.mean(dim=0))@m).square().sum(-1).mean()
        for i,x in enumerate((loss,parts['coordinate'],parts['strain'],baseline)):
            totals[i]+=float(x)
    if not pairs:
        return {}
    loss,coord,strain,baseline=[x/len(pairs) for x in totals]
    return {'loss':loss,'rmsd_angstrom':math.sqrt(coord),'strain_mse':strain,
            'identity_rmsd_angstrom':math.sqrt(baseline)}


@torch.no_grad()
def export_predictions(model, pairs, device, out, symprec):
    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    model.eval()
    out.mkdir(parents=True,exist_ok=True)
    records=[]
    polar_pg={'1','2','m','mm2','4','4mm','3','3m','6','6mm'}
    for p in pairs:
        z,f,g,l,m=tensors(p,device)
        pred=model(z,f,l)
        _, parts=endpoint_loss(pred,g-f,l,m)
        s=Structure(pred['lattice'].cpu().numpy(),z.cpu().tolist(),pred['frac'].cpu().numpy())
        s.to(filename=str(out/(p['mpid']+'.cif')),fmt='cif')
        r={'mpid':p['mpid'],'target_sg':p['parent_sg'],'rmsd_angstrom':math.sqrt(float(parts['coordinate']))}
        try:
            a=SpacegroupAnalyzer(s,symprec=symprec)
            r.update(predicted_sg=a.get_space_group_number(),predicted_pg=a.get_point_group_symbol())
            r['nonpolar']=r['predicted_pg'] not in polar_pg
        except Exception as exc:
            r['symmetry_error']=str(exc)
        records.append(r)
    (out/'metrics.json').write_text(json.dumps(records,indent=2),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pairs',type=Path,default=Path('data/generated/stage1/smidt/pairs.json'))
    p.add_argument('--out',type=Path,default=Path('outputs/stage1/smidt_clean'))
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--overfit',type=int,default=0)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='cpu')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--lr',type=float,default=1e-3)
    p.add_argument('--lattice-weight',type=float,default=1.0)
    p.add_argument('--augment',action='store_true',help='Optional geometric interpolation and weighted noise; not ISODISTORT/MEP')
    a=p.parse_args()
    if a.epochs<1 or a.overfit<0 or a.threads<1:
        p.error('epochs and threads must be positive, overfit nonnegative')
    if (a.out/'history.csv').exists():
        p.error('Output already exists; choose a new --out')
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng=random.Random(a.seed)
    data=json.loads(a.pairs.read_text(encoding='utf-8'))
    pairs=data['pairs']
    if not pairs:
        raise ValueError('No aligned pairs')
    train,val,test=split_pairs(pairs,a.seed,a.overfit)
    config={'strain_limit':data['strain_limit']}
    model=Stage1(**config).to(a.device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'split.json').write_text(json.dumps({k:[x['mpid'] for x in v] for k,v in [('train',train),('validation',val),('test',test)]},indent=2))
    best=float('inf')
    with (a.out/'history.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=['epoch','objective','train_rmsd','val_rmsd','train_identity_rmsd','val_identity_rmsd','train_strain_mse','val_strain_mse'])
        writer.writeheader()
        for epoch in range(1,a.epochs+1):
            model.train()
            order=train.copy()
            rng.shuffle(order)
            total=0
            for item in order:
                opt.zero_grad(set_to_none=True)
                loss,_,_=fit_step(model,item,a.device,rng,False,a.lattice_weight)
                if a.augment:
                    extra,_,_=fit_step(model,item,a.device,rng,True,a.lattice_weight)
                    loss=(loss+extra)/2
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite loss on '+item['mpid'])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                opt.step()
                total+=float(loss.detach())
            tr=evaluate(model,train,a.device,a.lattice_weight)
            va=evaluate(model,val,a.device,a.lattice_weight)
            row=dict(epoch=epoch,objective=total/len(train),train_rmsd=tr['rmsd_angstrom'],
                     val_rmsd=va.get('rmsd_angstrom'),train_identity_rmsd=tr['identity_rmsd_angstrom'],
                     val_identity_rmsd=va.get('identity_rmsd_angstrom'),train_strain_mse=tr['strain_mse'],
                     val_strain_mse=va.get('strain_mse'))
            writer.writerow(row);handle.flush()
            print(row,flush=True)
            score=(va or tr)['loss']
            if score<best:
                best=score
                torch.save({'model':model.state_dict(),'config':config,'epoch':epoch},a.out/'best.pt')
    saved=torch.load(a.out/'best.pt',map_location=a.device,weights_only=True)
    model.load_state_dict(saved['model'])
    result={'best_epoch':saved['epoch'],'train':evaluate(model,train,a.device,a.lattice_weight),
            'validation':evaluate(model,val,a.device,a.lattice_weight),
            'test':evaluate(model,test,a.device,a.lattice_weight)}
    (a.out/'metrics.json').write_text(json.dumps(result,indent=2))
    export_predictions(model,train if a.overfit else test,a.device,a.out/'predictions',data['symprec'])
    print(result)


if __name__=='__main__':
    main()
