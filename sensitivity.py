"""Exploratory checks specified after viewing the primary results."""
from models import *
def main():
 files=sorted((ROOT/'data').glob('*.csv*'))
 dates=[f.name[:10] for f in files]
 days=[read(f) for f in files]
 train=np.vstack([d[3][31:] for d in days[:4]])
 mu,sigma=train.mean(axis=0),train.std(axis=0)
 lo,hi=np.quantile(train,[.005,.995],axis=0)
 clipped=[(*d[:3],np.clip(d[3],lo,hi),*d[4:]) for d in days]
 ctr=np.clip(train,lo,hi)
 rows=[]
 for cut,days1,mean,std in [(False,days,mu,sigma),(True,clipped,ctr.mean(0),ctr.std(0))]:
  for i,j in it.permutations(range(5),2):
   packed=[build(d,i,j,mean,std) for d in days1]
   X,Z,Y,t,ai,aj=[np.concatenate(c) for c in zip(*packed)]
   # Include the latest fully observed second by adding its flow at weight 1 (31 bins).
   q0=np.concatenate([(d[3][p[3],i]-mean[i])/std[i] for d,p in zip(days1,packed)])
   dn=np.repeat(np.arange(len(days1)),len(packed[0][0]))
   y=Y[:,1];eligible=t+5<len(days1[0][0])
   tr=(dn<4)&eligible;val=(dn>=4)&(dn<6)&eligible
   for check,x,z in ([('winsor',X,Z)] if cut else [('latest',X,Z+q0[:,None]),('intercept',X[:,:0],Z)]):
    base,p=predict(x,z,y,tr)
    vloss=((p[val]-y[val,None])**2).mean(axis=0)
    preds={'controls':base,'zero':0*y}
    for model,f in family.items():
     best=min([k for k,g in enumerate(grid) if f(*g)],key=lambda k:vloss[k])
     preds[model]=p[:,best]
    for day in range(6,len(days)):
     test=(dn==day)&eligible
     for name,pred in preds.items():
      rows.append([check,stocks[i],stocks[j],dates[day],name,((pred[test]-y[test])**2).mean()])
 a=pd.DataFrame(rows,columns=['check','src','dst','date','model','mse'])
 a.to_csv(OUT/'sensitivity.csv',index=False)
 L=a.groupby(['check','src','dst','model']).mse.mean().unstack()
 gain=100*(1-L.div(L.controls,axis=0))
 table=gain.groupby(level=0).mean()
 table.to_csv(OUT/'sensitivity_gains.csv')
 print(table.round(5).to_string())
if __name__=='__main__':main()
