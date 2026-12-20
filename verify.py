"""Small deterministic tests against direct calculations."""
import numpy as np
from models import predict,kernels,grid,standardized
def check():
 rng=np.random.default_rng(42)
 ci,cj=rng.poisson(1.7,(2,220)).cumsum(axis=1)
 q=rng.normal(size=220)
 t=np.arange(61,205)
 z=kernels(q,ci,cj,t)
 for k,(a,b,c) in enumerate(grid):
  for row in [0,11,-1]:
   i=t[row]
   s=np.arange(i-30,i)
   ages=np.stack([i-s,ci[i]-ci[s],cj[i]-cj[s]])
   val=q[s]@np.exp2(-np.array([1/h if h else 0 for h in (a,b,c)])@ages)
   np.testing.assert_allclose(z[row,k],val,atol=1e-10)
 X=rng.normal(size=(len(t),10));y=rng.normal(size=len(t))
 tr=t<155
 base,P=predict(X,z,y,tr)
 for k in range(len(grid)):
  W=np.column_stack([np.ones(len(t)),standardized(X,tr),standardized(z,tr)[:,k]])
  M=W[tr].T@W[tr]+np.diag([0]+[20]*(W.shape[1]-1))
  ref=W@np.linalg.solve(M,W[tr].T@y[tr])
  np.testing.assert_allclose(P[:,k],ref,atol=1e-10)
 q[170:]+=200
 np.testing.assert_allclose(kernels(q,ci,cj,t)[t<=170],z[t<=170])
 print('All 64 grid kernels, direct ridge fits and future-data perturbation passed.')
if __name__=='__main__':check()
