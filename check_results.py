from models import *
s=pd.read_csv(OUT/'test_losses.csv').query("h==5 and sample=='all'")
assert len(s)==20*4*10 and (s.n==1135).all()
L=s.pivot(index=['source','target','date'],columns='model',values='mse')
r=[]
for omit in ['none', *sorted(s.date.unique())]:
 a=L[L.index.get_level_values(2)!=omit].groupby(level=[0,1]).mean()
 gain=100*(1-a.div(a.controls,axis=0))
 r.append(dict(omit=omit,**gain.mean().to_dict()))
 if omit=='none':
  print('vs no-change',100*(1-a.div(a.zero,axis=0)).mean())
  assert (a.zero<a.controls).all()
  ref=pd.read_csv(OUT/'scores.csv').query('h==5 and sample=="all" and metric=="mse"').set_index('model')
  np.testing.assert_allclose(ref.pct_error_reduction,gain.mean()[ref.index],atol=1e-10)
r=pd.DataFrame(r)
print(r.round(5).to_string(index=False))
r.to_csv(OUT/'omit_day.csv',index=False)
