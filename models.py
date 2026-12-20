"""One-second forecast grid, 30 one-second flow lags. Run from this directory.
Set OPENBLAS_NUM_THREADS=1 for fast small matrices. No random training steps."""
import itertools as it
import numpy as np
import pandas as pd
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
stocks=['AAPL','AMZN','GOOG','INTC','MSFT']
symbols=stocks+['SPY']
T=[0,1,3,10]  # 0 means no discount, others specify half-life in seconds
N=[0,2,10,50] # transaction half-lives
grid=list(it.product(T,N,N))
family={
 'constant':lambda a,b,c:a==b==c==0,
 'seconds':lambda a,b,c:a>0 and b==c==0,
 'source':lambda a,b,c:b>0 and a==c==0,
 'target':lambda a,b,c:c>0 and a==b==0,
 'pooled':lambda a,b,c:a==0 and b==c and b>0,
 'time_pooled':lambda a,b,c:b==c,
 'joint':lambda a,b,c:True,
 'all_positive':lambda a,b,c:min(a,b,c)>0}
def read(p):
 d=pd.read_csv(p)
 assert not d[['sec','sym']].duplicated().any()
 def m(k):return d.pivot(index='sec',columns='sym',values=k)[symbols].values
 assert (d.groupby('sym').size()==len(d)//6).all()
 bid,ask=m('bid'),m('ask')
 assert ((m('trading')[1:]==1)&(ask[1:]>bid[1:])&(bid[1:]>0)&(m('quoteage')[1:]>=0)).all(),p
 depth=.5*(m('bsize')+m('asize'))
 # Denominator at the beginning of each one-second interval. No full-day normalization.
 lagdep=pd.DataFrame(depth).rolling(30,min_periods=1).mean().shift(1).to_numpy()
 flow=m('ofi')/np.maximum(lagdep,1)
 counts=m('trades'); counts[0]=0
 logmid=1e4*np.log((bid+ask)/2)
 spread=2e4*(ask-bid)/(ask+bid)
 return logmid,counts,depth,flow,spread,m('quoteage'),m('hidden')[1:].sum()
def kernels(q,ci,cj,t):
 # ci, cj are cumulative executions. Age u uses q[t-u], counts (t-u,t].
 u=np.arange(1,31)
 s=t[:,None]-u
 a,b=ci[t,None]-ci[s],cj[t,None]-cj[s]
 def w(arr,halves):
  return {h:np.exp2(-arr/h) if h else 1. for h in halves}
 wt,wi,wj=w(u,T),w(a,N),w(b,N)
 # Matrix per event; resulting column k is one scalar covariate for a single model.
 z=np.empty((len(t),len(grid)))
 j=0
 for h in T:
  src=q[s]*wt[h]
  for l in N:
   flow=src*wi[l]
   for m in N:
    z[:,j]=(flow*wj[m]).sum(axis=1)
    j+=1
 return z
def build(day,i,j,qmean,qstd):
 lp,n,dep,flow,spread,age,_=day
 q=(flow-qmean)/qstd
 t=np.arange(61,len(n)-1)
 cs=n.cumsum(axis=0)
 x=[np.log(t),spread[t,j],np.log(dep[t,j]),age[t,j]]
 for w in [1,5,30]:
  for s in [i,j,5]:x.append(lp[t,s]-lp[t-w,s])
  for s in [i,j]:x.append(np.log1p(cs[t,s]-cs[t-w,s]))
  x.append(q[t[:,None]-np.arange(w),j].sum(axis=1))
 X=np.stack(x,axis=1)
 z=kernels(q[:,i],cs[:,i],cs[:,j],t)
 # Store only labels ending before the fixed sample cutoff.
 Y=np.column_stack([lp[np.minimum(t+h,len(n)-1),j]-lp[t,j] for h in [1,5,30]])
 return X,z,Y,t,age[t,i],age[t,j]
def standardized(v,train):
 return (v-v[train].mean(axis=0))/np.maximum(v[train].std(axis=0),1e-10)
def predict(X,z,y,tr):
 # Fit one ridge model for each single extra column (block elimination)
 X,z=standardized(X,tr),standardized(z,tr)
 X=np.column_stack((np.ones(len(X)),X))
 xt,zt=X[tr],z[tr]
 lam=20.
 R=np.eye(xt.shape[1])*lam;R[0,0]=0
 g=xt.T@xt+R
 base=X@np.linalg.solve(g,xt.T@y[tr])
 r=z-X@np.linalg.solve(g,xt.T@zt)
 slope=(zt.T@(y[tr]-base[tr]))/((r[tr]*zt).sum(axis=0)+lam)
 return base,base[:,None]+r*slope
def main():
 files=sorted((ROOT/'data').glob('*.csv*'))
 assert len(files)==10
 dates=[f.name[:10] for f in files]
 days=[read(f) for f in files]
 end=len(days[0][0])-1
 assert all(len(d[0])==end+1 for d in days)
 # Common splits for all ordered pairs; test days never tune a model.
 train=np.vstack([d[3][31:] for d in days[:4]])
 mu,sigma=train.mean(axis=0),train.std(axis=0)
 audit=[]
 for date,d in zip(dates,days):
  audit.append([date,end,d[1].sum(),d[-1],d[5][1:].max(),np.median(d[4][1:])])
 pd.DataFrame(audit,columns=['date','seconds','trades_with_SPY','hidden','max_BBO_age_s','median_spread_bp']).to_csv(OUT/'audit.csv',index=False)
 rows=[]; tuning=[]
 for i,j in it.permutations(range(5),2):
  packed=[build(d,i,j,mu,sigma) for d in days]
  X,Z,Y,t,ai,aj=[np.concatenate(c) for c in zip(*packed)]
  dn=np.repeat(np.arange(len(days)),len(packed[0][0]))
  for k,h in enumerate([1,5,30]):
   y=Y[:,k]
   eligible=t+h<=end
   tr=(dn<4)&eligible
   val=(dn>=4)&(dn<6)&eligible
   base,p=predict(X,Z,y,tr)
   vloss=((p[val]-y[val,None])**2).mean(axis=0)
   models={'controls':base,'zero':np.zeros_like(base)}
   for family_name,f in family.items():
    choose=min([k for k,g in enumerate(grid) if f(*g)],key=lambda k:vloss[k])
    models[family_name]=p[:,choose]
    tuning.append([stocks[i],stocks[j],h,family_name,*grid[choose],vloss[choose]])
   for day in range(6,len(days)):
    test=(dn==day)&eligible
    for sample,mask in [('all',test),('nonoverlap',test&((t-61)%h==0)),('fresh',test&(ai<=1)&(aj<=1))]:
     for name,pred in models.items():
      err=y[mask]-pred[mask]
      rows.append([stocks[i],stocks[j],dates[day],h,sample,name,len(err),np.mean(err**2),np.mean(abs(err))])
 df=pd.DataFrame(rows,columns=['source','target','date','h','sample','model','n','mse','mae'])
 df.to_csv(OUT/'test_losses.csv',index=False)
 tune=pd.DataFrame(tuning,columns=['source','target','h','model','seconds_half','source_half','target_half','val_mse'])
 tune.to_csv(OUT/'validation.csv',index=False)
 # Pair-specific ratio of pooled test MSEs, averaged over 20 pairs.
 scores=[];day_scores=[];pair_scores=[]
 for (h,sample),d in df.groupby(['h','sample']):
  for metric in ['mse','mae']:
   a=d.pivot(index=['source','target','date'],columns='model',values=metric)
   n=d.pivot(index=['source','target','date'],columns='model',values='n')
   loss=(a*n).groupby(level=[0,1]).sum()/n.groupby(level=[0,1]).sum()
   gain=100*(1-loss.div(loss.controls,axis=0))
   dy=(100*(1-a.div(a.controls,axis=0))).groupby(level='date').mean()
   for model in gain:
    scores.append([h,sample,metric,model,gain[model].mean(),(gain[model]>0).sum(),(dy[model]>0).sum(),loss[model].mean()])
   day_scores.append(dy.reset_index().assign(h=h,sample=sample,metric=metric))
   pair_scores.append(gain.rename_axis(['source_symbol','target_symbol']).reset_index().assign(h=h,sample=sample,metric=metric))
 pd.concat(day_scores).to_csv(OUT/'day_gains.csv',index=False)
 pd.concat(pair_scores).to_csv(OUT/'pair_gains.csv',index=False)
 scores=pd.DataFrame(scores,columns=['h','sample','metric','model','pct_error_reduction','pairs_better','days_better','mean_loss'])
 scores.to_csv(OUT/'scores.csv',index=False)
 print(scores.query("sample=='all' and metric=='mse'").round(6).to_string(index=False))
if __name__=='__main__':main()
