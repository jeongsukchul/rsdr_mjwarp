"""Phase 3 SafePick: every policy's drop cost / return / success under each RSDR run's final sampler q
(self-normalized weights over the 1024 shared eval points). .venv/bin/python scripts/safe_pick_qeval.py"""
import glob, re, numpy as np
R='runs/safe_pick_main'
def load(c):
  out=[]
  for f in sorted(glob.glob(f'{R}/{c}/*/*_s*/eval/eval_2000.npz')):
    z=np.load(f); d={k:z[k] for k in z.files}; d['seed']=re.search(r'_s(\d+)$',f.split('/')[-3]).group(1); d['grid0']=d['grid']; out.append(d)
  return out
RS=['lag_rsdr_costscore','lag_rsdr_dualcost','lag_rsdr_dualcost_norm','lag_rsdr_dualcost_rate',
    'lag_rsdr_dualcost_rate_late','lag_rsdr_dualcost_rate_g','lag_rsdr_dualcost_rate_xi','lag_rsdr_dualcost_rate_g_late',
    'lag_rsdr_dualcost_rate_g_late_cap1','lag_rsdr_dualcost_rate_g_late_cap2','lag_rsdr_dualcost_rate_g_late_cap4',
    'lag_rsdr_dualcost_rate_late_s1','lag_rsdr_dualcost_rate_late_s2',
    'lag_rsdr_dualcost_rate_late_s6','lag_rsdr_dualcost_rate_late_s12',
    'lag_rsdr_rewardscore','lag_rsdr_rewardscore_iw']
cfgs=['lag_udr','lag_udr_b3.5','lag_udr_b2.5','lag_udr_g','lag_udr_xi',*RS]
D={c:load(c) for c in cfgs}
RS=[c for c in RS if D[c]]; cfgs=[c for c in cfgs if D[c]]
g=D['lag_udr'][0]['grid']
assert all(np.allclose(r['grid'],g) for c in cfgs for r in D[c])
qs=[]
for c in RS:
  for r in D[c]:
    lq=r['sampler_log_density'].astype(np.float64); w=np.exp(lq-lq.max()); w/=w.sum()
    qs.append((f'{c[9:]}_s{r["seed"]}', w, 1/(w**2).sum()))
print('q ESS (of 1024):', {n: round(e,1) for n,_,e in qs})
def drop(r): return r['costs'][:,:,0].mean(0)   # per-xi seed mean, cost 0 = drop
def ret(r): return r['returns'].mean(0)
def succ(r): return r['success'].mean(0)
names=[n for n,_,_ in qs]
qavg=np.mean([w for _,w,_ in qs],0)
print('\nE_q[drop] per policy (rows) under each RSDR run\'s final q (cols); last col = average q; then uniform')
W=max(map(len,names))+2; P=max(len(f'{c}_s0') for c in cfgs)+2
print('policy'.ljust(P)+''.join(n.rjust(W) for n in names)+'avg_q'.rjust(10)+'uniform'.rjust(10)+'  ret_q  succ_q')
for c in cfgs:
  for r in D[c]:
    row=[float(w@drop(r)) for _,w,_ in qs]
    print(f'{c}_s{r["seed"]}'.ljust(P)+''.join(f'{v:{W}.2f}' for v in row)+f'{qavg@drop(r):10.2f}{drop(r).mean():10.2f}  {qavg@ret(r):5.1f}  {qavg@succ(r):.2f}')
print('\ngrid points', len(g), 'dims', g.shape[1], 'grid min', g.min(0).round(2), 'max', g.max(0).round(2))
for n,w,e in qs:
  m=w@g; sd=np.sqrt(w@(g-m)**2)
  print(n.ljust(W), 'ESS', round(e,1), 'q-mean xi', m.round(2), 'q-sd', sd.round(2))
# per-region UDR drop: mass bins x friction bins
u=np.mean([drop(r) for r in D['lag_udr']],0)
print('\nUnder each RSDR run\'s own final q: UDR-sweep line (9 runs) for return/success vs E_q[drop]; residual of that RSDR policy')
U=[r for c in ('lag_udr','lag_udr_b3.5','lag_udr_b2.5') for r in D[c]]
own={f'{c[9:]}_s{r["seed"]}':r for c in RS for r in D[c]}
for n,w,e in qs:
  r=own[n]
  for f,lab in ((ret,'return'),(succ,'success')):
    x=np.array([w@drop(u) for u in U]); y=np.array([w@f(u) for u in U]); a,b=np.polyfit(x,y,1)
    sd=(y-(a*x+b)).std(ddof=2); res=w@f(r)-(a*(w@drop(r))+b)
    print(f'  {n:{W}s} {lab:8s} RSDR E_q[drop] {w@drop(r):.2f} (UDR range {x.min():.2f}-{x.max():.2f}) residual {res:+.2f} (UDR sd {sd:.2f})')
