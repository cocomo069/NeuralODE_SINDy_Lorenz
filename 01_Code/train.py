"""train.py — Neural ODE: learn the continuous-time dynamics dx/dt = f_theta(x) of a
nonlinear oscillator (Van der Pol) directly from trajectory data, then integrate the
learned vector field to forecast unseen trajectories. A neural net models the RHS;
RK4 integration rolls it out. Shows learned-vs-true vector field, trajectory forecast,
and phase portrait. Reproducible (seed=0)."""
import os,sys,numpy as np
sys.path.insert(0,os.path.abspath("../../_shared")); import mlkit as mk
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from sklearn.neural_network import MLPRegressor
mk.use_style(); RES="../results";FIG="../figures";ANI="../animations";[os.makedirs(d,exist_ok=True) for d in (RES,FIG,ANI)]
mu=1.5
def vdp(t,s): x,y=s; return [y, mu*(1-x*x)*y-x]
rng=np.random.RandomState(0); T=20; t=np.linspace(0,T,2000)
S=[];D=[]
for _ in range(12):
    s0=rng.uniform(-3,3,2); sol=solve_ivp(vdp,[0,T],s0,t_eval=t,rtol=1e-8,atol=1e-8)
    xy=sol.y.T; d=np.array([vdp(0,p) for p in xy]); S.append(xy);D.append(d)
S=np.vstack(S);D=np.vstack(D)
net=MLPRegressor(hidden_layer_sizes=(64,64),max_iter=1500,random_state=0,alpha=1e-5,tol=1e-7).fit(S,D)
dr2=mk.r2(D.ravel(),net.predict(S).ravel())
def frhs(t,s): return net.predict(np.array(s)[None,:])[0]
s0=[2.0,0.0]; true=solve_ivp(vdp,[0,T],s0,t_eval=t,rtol=1e-8,atol=1e-8).y.T
learned=solve_ivp(frhs,[0,T],s0,t_eval=t,rtol=1e-6,atol=1e-6).y.T
traj_rl2=mk.rel_l2(true,learned)
# vector fields
gx=np.linspace(-3.5,3.5,20); GX,GY=np.meshgrid(gx,gx); pts=np.column_stack([GX.ravel(),GY.ravel()])
Dt=np.array([vdp(0,p) for p in pts]); Dl=net.predict(pts)
f,ax=plt.subplots(1,2,figsize=(11,5))
ax[0].quiver(GX,GY,Dt[:,0].reshape(GX.shape),Dt[:,1].reshape(GX.shape),color=mk.GOOD)
ax[0].plot(true[:,0],true[:,1],color=mk.ACCENT2);ax[0].set_title("True vector field + orbit");ax[0].set_xlabel("x");ax[0].set_ylabel("y")
ax[1].quiver(GX,GY,Dl[:,0].reshape(GX.shape),Dl[:,1].reshape(GX.shape),color=mk.ACCENT)
ax[1].plot(learned[:,0],learned[:,1],'--',color=mk.ACCENT2);ax[1].set_title(f"Learned field + orbit (dR²={dr2:.3f})");ax[1].set_xlabel("x")
mk.savefig(f,f"{FIG}/fig01_vector_field.png")
f,ax=plt.subplots(2,1,figsize=(9,5),sharex=True)
for k,(a,lab) in enumerate(zip(ax,["x","y"])):
    a.plot(t,true[:,k],color=mk.GOOD,label="true");a.plot(t,learned[:,k],'--',color=mk.ACCENT2,label="neural ODE");a.set_ylabel(lab)
ax[0].legend();ax[-1].set_xlabel("t");ax[0].set_title(f"Trajectory forecast (rel L2={traj_rl2:.2e})"); mk.savefig(f,f"{FIG}/fig02_trajectory.png")
f,a=plt.subplots(figsize=(5.5,5)); a.plot(true[:,0],true[:,1],color=mk.GOOD,label="true");a.plot(learned[:,0],learned[:,1],'--',color=mk.ACCENT2,label="neural ODE")
a.set_xlabel("x");a.set_ylabel("y");a.legend();a.set_title("Phase portrait (limit cycle)"); mk.savefig(f,f"{FIG}/fig03_phase.png")
tmp=mk.gif_frames_dir("p10")
for i in range(0,len(t),40):
    f,a=plt.subplots(figsize=(5,4)); a.plot(true[:,0],true[:,1],color=mk.GOOD,alpha=.3)
    a.plot(learned[:i+1,0],learned[:i+1,1],color=mk.ACCENT2);a.scatter([learned[i,0]],[learned[i,1]],color=mk.BAD,zorder=5)
    a.set_xlim(-3.5,3.5);a.set_ylim(-4,4);a.set_title(f"Neural ODE rollout t={t[i]:.1f}");mk.savefig(f,f"{tmp}/frame_{i:04d}.png")
mk.make_gif(tmp,f"{ANI}/neural_ode.gif",fps=10)
mk.save_metrics(f"{RES}/metrics.json",{"project":"10_NeuralODE_VanDerPol","mu":mu,"trajectories":12,
 "deriv_R2":round(float(dr2),4),"forecast_rel_l2":round(float(traj_rl2),4),"seed":0})
print("DONE 10 | deriv_R2=%.4f traj_rl2=%.2e"%(dr2,traj_rl2))
