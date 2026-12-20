"""Secondary forecast check using all four peers simultaneously.
One shared kernel choice per target, separate ridge slopes for the four sources.
Uses same data, split, time grid and penalty as models.py."""
from models import *
def main():
 files=sorted((ROOT/'data').glob('*.csv*'))
 assert len(files)==10
 dates=[f.name[:10] for f in files]
 days=[read(f) for f in files]
 end=len(days[0][0])-1
 train=np.vstack([d[3][31:] for d in days[:4]])
 mu,sigma=train.mean(axis=0),train.std(axis=0)
 rows=[]
 for j in range(5):
  controls=[]; additions=[]
  for i in range(5):
   if j==i:continue
   packed=[build(d,i,j,mu,sigma) for d in days]
   X,Z,Y,t,ai,aj=[np.concatenate(c) for c in zip(*packed)]
   # all target and SPY covariates once, plus every peer's returns and counts
   controls.append(X if not controls else X[:,[4,7,10,13,16,19]])
   additions.append(Z)
  X=np.column_stack(controls)
  dn=np.repeat(np.arange(len(days)),len(packed[0][0]))
  h=5;y=Y[:,1];eligible=t+h<=end
  tr=(dn<4)&eligible;val=(dn>=4)&(dn<6)&eligible
  X=standardized(X,tr)
  Z=np.stack([standardized(c,tr) for c in additions],axis=1)
  def fit(x):
   x=np.column_stack([np.ones(len(t)),x])
   pen=np.eye(x.shape[1])*20;pen[0,0]=0
   return x@np.linalg.solve(x[tr].T@x[tr]+pen,x[tr].T@y[tr])
  predictions=np.column_stack([fit(np.column_stack([X,Z[:,:,k]])) for k in range(len(grid))])
  losses=((predictions[val]-y[val,None])**2).mean(axis=0)
  preds={'controls':(fit(X),(-1,-1,-1))}
  for name,f in family.items():
   k=min([k for k,g in enumerate(grid) if f(*g)],key=lambda k:losses[k])
   preds[name]=(predictions[:,k],grid[k])
  for day in range(6,len(days)):
   mask=(dn==day)&eligible
   for name,(p,g) in preds.items():
    rows.append([stocks[j],dates[day],name,*g,mask.sum(),np.mean((y[mask]-p[mask])**2)])
 df=pd.DataFrame(rows,columns=['target','date','model','seconds_half','source_half','target_half','n','mse'])
 df.to_csv(OUT/'all_peers.csv',index=False)
 L=df.groupby(['target','model']).mse.mean().unstack()
 gain=100*(1-L.div(L.controls,axis=0))
 gain.loc['Mean']=gain.mean()
 gain.rename_axis('target_symbol').to_csv(OUT/'all_peer_gains.csv')
 print(gain.round(5).to_string())
if __name__=='__main__':main()
