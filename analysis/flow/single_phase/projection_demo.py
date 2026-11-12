import numpy as np

import matplotlib.pyplot as plt

def poisson(rhs,it=140):
    p=np.zeros_like(rhs)
    for _ in range(it):
        p=.25*(np.roll(p,1,0)+np.roll(p,-1,0)+np.roll(p,1,1)+np.roll(p,-1,1)-h*h*rhs)
        p-=p.mean()
    return p

def project(u,v,s):
    p=poisson(div(u,v)/s)
    return u-s*dx(p),v-s*dy(p),p

def show(fig, ax, data, title, symmetric=False):
    if symmetric:
        m=max(np.max(np.abs(data)),1e-12)
        im=ax.imshow(data,cmap='coolwarm',origin='upper',vmin=-m,vmax=m)
    else:
        im=ax.imshow(data,cmap='coolwarm',origin='upper')
    ax.set_title(title)
    ax.axis('off')
    fig.colorbar(im,ax=ax,fraction=0.046,pad=0.04)

def advance(u,v):
    ux,uy,vx,vy=dx(u),dy(u),dx(v),dy(v)
    adv_x,adv_y=u*ux+v*uy,u*vx+v*vy
    u,v,_=project(u+dt*(-adv_x+nu*lap(u)),v+dt*(-adv_y+nu*lap(v)),dt)
    return u,v


def main():
    global T_labels, _, adv_x, adv_y, chi, conv_mag, div, dt, du_dt_x, dx, dy, eps, f, fig, h, i, lap, lap_u, lap_v, n, nu, p, r, s, snapshots_u, snapshots_v, steps_per_snapshot, t, u, u_m, u_p, ux, uy, v, v_m, v_p, visc_mag, visc_x, vx, vy
    n=128; nu=8e-4; eps=1e-8; dt=0.006; steps_per_snapshot=16; h=2*np.pi/n
    n=128; nu=8e-4; eps=1e-8; dt=0.006; steps_per_snapshot=16; h=2*np.pi/n
    n=128; nu=8e-4; eps=1e-8; dt=0.006; steps_per_snapshot=16; h=2*np.pi/n
    n=128; nu=8e-4; eps=1e-8; dt=0.006; steps_per_snapshot=16; h=2*np.pi/n
    n=128; nu=8e-4; eps=1e-8; dt=0.006; steps_per_snapshot=16; h=2*np.pi/n
    n=128; nu=8e-4; eps=1e-8; dt=0.006; steps_per_snapshot=16; h=2*np.pi/n
    T_labels=[f't={i*dt*steps_per_snapshot:.2f}' for i in range(5)]
    dx=lambda f:(np.roll(f,-1,1)-np.roll(f,1,1))/(2*h)
    dy=lambda f:(np.roll(f,-1,0)-np.roll(f,1,0))/(2*h)
    lap=lambda f:(np.roll(f,-1,0)+np.roll(f,1,0)+np.roll(f,-1,1)+np.roll(f,1,1)-4*f)/h**2
    div=lambda u,v:dx(u)+dy(v)
    np.random.seed(42)
    u,v=np.random.randn(n,n),np.random.randn(n,n)
    for _ in range(8):
        u=(u+np.roll(u,1,0)+np.roll(u,-1,0)+np.roll(u,1,1)+np.roll(u,-1,1))/5
        v=(v+np.roll(v,1,0)+np.roll(v,-1,0)+np.roll(v,1,1)+np.roll(v,-1,1))/5
    r=np.sqrt(np.mean(u*u+v*v)); u,v=1.2*u/r,1.2*v/r
    r=np.sqrt(np.mean(u*u+v*v)); u,v=1.2*u/r,1.2*v/r
    u,v,_=project(u,v,1.0)
    snapshots_u=[u.copy()]; snapshots_v=[v.copy()]
    snapshots_u=[u.copy()]; snapshots_v=[v.copy()]
    for _ in range(4):
        for _ in range(steps_per_snapshot): u,v=advance(u,v)
        snapshots_u.append(u.copy()); snapshots_v.append(v.copy())
    u_m,v_m=snapshots_u[1],snapshots_v[1]; u,v=snapshots_u[2],snapshots_v[2]; u_p,v_p=snapshots_u[3],snapshots_v[3]
    u_m,v_m=snapshots_u[1],snapshots_v[1]; u,v=snapshots_u[2],snapshots_v[2]; u_p,v_p=snapshots_u[3],snapshots_v[3]
    u_m,v_m=snapshots_u[1],snapshots_v[1]; u,v=snapshots_u[2],snapshots_v[2]; u_p,v_p=snapshots_u[3],snapshots_v[3]
    ux,uy,vx,vy=dx(u),dy(u),dx(v),dy(v); adv_x,adv_y=u*ux+v*uy,u*vx+v*vy; lap_u,lap_v=lap(u),lap(v)
    ux,uy,vx,vy=dx(u),dy(u),dx(v),dy(v); adv_x,adv_y=u*ux+v*uy,u*vx+v*vy; lap_u,lap_v=lap(u),lap(v)
    ux,uy,vx,vy=dx(u),dy(u),dx(v),dy(v); adv_x,adv_y=u*ux+v*uy,u*vx+v*vy; lap_u,lap_v=lap(u),lap(v)
    _,_,p=project(u+dt*(-adv_x+nu*lap_u),v+dt*(-adv_y+nu*lap_v),dt)
    du_dt_x=(u_p-u_m)/(2*dt*steps_per_snapshot)
    conv_mag=np.hypot(adv_x,adv_y); visc_x=nu*lap_u; visc_mag=np.hypot(visc_x,nu*lap_v)
    conv_mag=np.hypot(adv_x,adv_y); visc_x=nu*lap_u; visc_mag=np.hypot(visc_x,nu*lap_v)
    conv_mag=np.hypot(adv_x,adv_y); visc_x=nu*lap_u; visc_mag=np.hypot(visc_x,nu*lap_v)
    chi=visc_mag/(eps+conv_mag)
    fig=plt.figure(figsize=(22,4))
    for i in range(5):
        show(fig, plt.subplot(1,5,i+1), snapshots_u[i], T_labels[i], symmetric=True)
    plt.tight_layout(); plt.savefig('dns_snapshots.png',dpi=250); plt.close()
    plt.tight_layout(); plt.savefig('dns_snapshots.png',dpi=250); plt.close()
    plt.tight_layout(); plt.savefig('dns_snapshots.png',dpi=250); plt.close()
    fig=plt.figure(figsize=(28,6))
    for i,(f,t,s) in enumerate(zip([u,p,du_dt_x,adv_x,visc_x,chi],['u_x (central)','p','∂u_x/∂t','((u·∇)u)_x','ν∇²u_x','χ=|ν∇²u|/(ε+|(u·∇)u|)'],[True,True,True,True,True,True]),1):
        show(fig, plt.subplot(1,6,i), f, t, symmetric=s)
    plt.tight_layout(); plt.savefig('dns_momentum_terms.png',dpi=250); plt.close()
    plt.tight_layout(); plt.savefig('dns_momentum_terms.png',dpi=250); plt.close()
    plt.tight_layout(); plt.savefig('dns_momentum_terms.png',dpi=250); plt.close()
    print('Saved: dns_snapshots.png and dns_momentum_terms.png')


if __name__ == "__main__":
    main()
