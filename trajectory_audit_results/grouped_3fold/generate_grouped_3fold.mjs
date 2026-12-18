// Reproduce the historical 3-fold exploratory assignment using only Node.js built-ins.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
const provenance = {
  "source_commit": "ef628bf457bea355ceb0ec18786a0b7a0d274bb2",
  "source_path": "trajectory_audit_results/path_table.csv",
  "source_git_blob_sha": "da3b9bf2f15918644401ec656e6bc4f4e0fb5ff7",
  "source_summary_git_blob_sha": "b0c78d6f82838a432e7f16d9e1a3e2f0c458c18a",
  "paths_sha256": "e8bb8e5dbe67bf2539828fe426242aefd3b508ce009c2935d2bfaee3858654e1",
  "original_split_sha256": "3e00ea5bfa951b6a375e1ab048a182dd52d80c28ca6f19018c76443db1e1168d",
  "manifest_sha256": "1eb79f4c01877da1b0d78e20274bcf369fa86b50786708249669dde28d4a1e02",
  "seed": 42,
  "trials": 400,
  "algorithm": "LCG32 greedy 3-fold assignment, normalized squared deviation of low/medium/high/path/group counts; first minimum on ties",
  "band_definition": "centered internal endpoint dmax (polar-cell Cartesian Angstrom): low < 0.1, medium >= 0.1 and < 0.3, high >= 0.3"
};
function build(csv, provenance) {
  function check(ok, message) { if(!ok) throw Error(message); }
  const bands=["low","medium","high"];
  const lines=csv.trim().split(/\r?\n/);
  check(lines[0]==="path_id,partition,model_b_train,band,endpoint_dmax,endpoint_rms,mpid,formula,composition,group,group_min_band","unexpected CSV schema");
  const rows=lines.slice(1).map(l=>{
    const x=l.split(",");
    check(x.length===11&&!l.includes('"'),"unexpected CSV quoting or column count");
    const d=Number(x[4]);check(Number.isFinite(d)&&d>=0&&x[3]===(d<.1?"low":d<.3?"medium":"high"),"invalid dmax band "+x[0]);
    check(/^\d+$/.test(x[9]),"invalid group");
    check(["train","validation","test"].includes(x[1]),"invalid partition");
    return {path_id:x[0],partition:x[1],band:x[3],endpoint_dmax:d,endpoint_rms:Number(x[5]),mpid:x[6],formula:x[7],composition:x[8],group:x[9]};
  });
  check(rows.length===200&&new Set(rows.map(r=>r.path_id)).size===200,"expected 200 unique paths");
  const dev=rows.filter(r=>r.partition!=="test"), hist=rows.filter(r=>r.partition==="test");
  check(dev.length===178&&hist.length===22,"partition counts");
  const g={};for(const r of dev){const v=g[r.group]??={id:r.group,counts:[0,0,0],n:0};v.counts[bands.indexOf(r.band)]++;v.n++;}
  const groups=Object.values(g);
  check(groups.length===125,"expected 125 development groups");
  const targets=bands.map((_,i)=>groups.reduce((s,x)=>s+x.counts[i],0)/3);
  const totals=[...targets,dev.length/3,groups.length/3];
  let best=null,state=provenance.seed;
  function random(){state=(Math.imul(1664525,state)+1013904223)>>>0;return state/4294967296;}
  function cost(f){return f.reduce((s,x)=>s+x.v.reduce((a,v,i)=>a+((v-totals[i])/totals[i])**2,0),0);}
  for(let k=0;k<provenance.trials;k++){
    const order=groups.map(x=>({...x,r:random()})).sort((a,b)=>Math.max(...b.counts.map((x,i)=>x/targets[i]))-Math.max(...a.counts.map((x,i)=>x/targets[i]))||a.r-b.r);
    const folds=Array.from({length:3},()=>({v:[0,0,0,0,0],ids:[]}));
    for(const x of order){
      const v=[...x.counts,x.n,1];
      const scores=folds.map(f=>v.reduce((s,n,i)=>s+(((f.v[i]+n-totals[i])/totals[i])**2-((f.v[i]-totals[i])/totals[i])**2),0));
      const i=scores.indexOf(Math.min(...scores));
      folds[i].v=folds[i].v.map((n,j)=>n+v[j]);folds[i].ids.push(x.id);
    }
    const score=cost(folds);if(!best||score<best.score)best={score,folds,trial:k};
  }
  check(JSON.stringify(best.folds.map(f=>f.v))===JSON.stringify([[6,18,36,60,42],[5,17,37,59,41],[6,17,36,59,42]]),"does not reproduce previously reported fold counts");
  const foldFor=new Map();for(let i=0;i<3;i++)for(const id of best.folds[i].ids){check(!foldFor.has(id),"group overlap");foldFor.set(id,`fold_${i+1}`);}
  check(foldFor.size===125,"missing development group");
  const membership=rows.map(r=>({...r,fold:r.partition==="test"?"historical_test":foldFor.get(r.group)}));
  check(membership.every(r=>r.fold),"missing membership");
  for(const key of ["group","composition","mpid"]){
    const owners=new Map();
    for(const r of membership){if(owners.has(r[key]))check(owners.get(r[key])===r.fold,`${key} crosses partitions: ${r[key]}`);else owners.set(r[key],r.fold);}
  }
  const ids=x=>x.map(r=>r.path_id).sort();
  const unique=(x,key)=>[...new Set(x.map(r=>r[key]))].sort();
  const histIds=ids(hist);
  const bounds={A:{min_dmax_angstrom:null,max_dmax_exclusive_angstrom:.1},B:{min_dmax_angstrom:.1,max_dmax_exclusive_angstrom:.3},C:{min_dmax_angstrom:.3,max_dmax_exclusive_angstrom:null},D:{min_dmax_angstrom:null,max_dmax_exclusive_angstrom:null}};
  const folds={};
  for(let i=1;i<=3;i++){
    const id=`fold_${i}`;
    const ev=membership.filter(r=>r.fold===id);
    const tr=membership.filter(r=>r.fold!=="historical_test"&&r.fold!==id);
    const cohorts={};
    for(const [j,m] of ["A","B","C","D"].entries()){
      const x=m==="D"?tr:tr.filter(r=>r.band===bands[j]);
      cohorts[m]={...bounds[m],train:ids(x),train_groups:unique(x,"group"),train_count:x.length,optimizer_updates_at_100_epochs:x.length*100};
    }
    const union=["A","B","C"].flatMap(m=>cohorts[m].train).sort();
    check(JSON.stringify(union)===JSON.stringify(cohorts.D.train),"A/B/C partition != D");
    check(tr.length+ev.length===178,"fold coverage");
    check(tr.every(r=>!histIds.includes(r.path_id))&&ev.every(r=>!histIds.includes(r.path_id)),"historical test overlap");
    folds[id]={outer_evaluation:ids(ev),outer_groups:unique(ev,"group"),outer_counts:{low:ev.filter(r=>r.band==="low").length,medium:ev.filter(r=>r.band==="medium").length,high:ev.filter(r=>r.band==="high").length,paths:ev.length,groups:unique(ev,"group").length,polar_ids:unique(ev,"mpid").length},cohorts};
  }
  check(new Set(Object.values(folds).flatMap(f=>f.outer_evaluation)).size===178,"outer fold overlap");
  check(Object.values(folds).reduce((n,f)=>n+f.outer_evaluation.length,0)===178,"outer coverage");
  const manifest={schema_version:1,provenance,protocol:{fixed_budget_only:true,epochs:100,checkpoint:"last.pt",outer_evaluation_during_training:false,historical_test_evaluation:false,legacy_train_flow_compatible:false,note:"Canonical membership manifest, not a legacy --split file. Convert only in the fixed-budget trainer with explicit lower/upper bounds. Do not regenerate or select folds using model results."},balance:{target_per_fold:totals,component_order:["low","medium","high","paths","groups"],objective:best.score,winning_trial_zero_based:best.trial},checks:{unique_paths:200,development_paths:178,historical_test_paths:22,development_groups:125,group_overlap:0,composition_overlap:0,polar_id_overlap:0,outer_coverage:178,cohorts_partition_verified:true,reproduces_reported_counts:true},historical_test:histIds,folds};
  const membershipCsv=["path_id,original_partition,fold,band,endpoint_dmax,endpoint_rms,mpid,formula,composition,group",...membership.map(r=>[r.path_id,r.partition,r.fold,r.band,r.endpoint_dmax,r.endpoint_rms,r.mpid,r.formula,r.composition,r.group].join(","))].join("\n")+"\n";
  return {manifest,membershipCsv};
}
const here=dirname(fileURLToPath(import.meta.url));
const input=process.argv[2]??join(here,'..','path_table.csv');
const output=process.argv[3]??here;
const raw=readFileSync(input);
const sha=createHash('sha1').update(Buffer.from('blob '+raw.length+'\0')).update(raw).digest('hex');
if(sha!==provenance.source_git_blob_sha)throw Error('Input Git blob SHA mismatch: '+sha+'; use the original LF CSV from the pinned commit.');
const result=build(raw.toString('utf8'),provenance);
mkdirSync(output,{recursive:true});
writeFileSync(join(output,'grouped_3fold_splits.json'),JSON.stringify(result.manifest,null,2)+'\n');
writeFileSync(join(output,'fold_membership.csv'),result.membershipCsv);
console.log(JSON.stringify(result.manifest.checks,null,2));
