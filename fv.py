import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
"""Independent full shallow-water solver (first-order finite volume, HLL fluxes, hydrostatic reconstruction of
Audusse et al. 2004, semi-implicit Manning friction).  Written separately from the cellular-automaton engine; it
shares only the inputs (bed, roughness, rain weights, perimeter crests and the sea level) and the weir formula at the
campus boundary.  Inside the campus it solves the full momentum equation, including advection, which the
local-inertial CA leaves out."""
import numpy as np
G=9.81; EPS=1e-6
def _hll(hL,uL,vL,hR,uR,vR):
    cL=np.sqrt(G*hL); cR=np.sqrt(G*hR)
    sL=np.minimum(uL-cL,uR-cR); sR=np.maximum(uL+cL,uR+cR)
    FL=(hL*uL, hL*uL*uL+0.5*G*hL*hL, hL*uL*vL); FR=(hR*uR, hR*uR*uR+0.5*G*hR*hR, hR*uR*vR)
    UL=(hL,hL*uL,hL*vL); UR=(hR,hR*uR,hR*vR)
    den=np.where(sR-sL>EPS,sR-sL,EPS)
    out=[]
    for fl,fr,ul,ur in zip(FL,FR,UL,UR):
        fh=(sR*fl-sL*fr+sL*sR*(ur-ul))/den
        fh=np.where(sL>=0,fl,np.where(sR<=0,fr,fh)); out.append(fh)
    dry=(hL<EPS)&(hR<EPS)
    return [np.where(dry,0.0,f) for f in out]
def _vel(h,q): return np.where(h>EPS,q/np.maximum(h,EPS),0.0)
def run(z,n_map,active,crest,dx,t_end,rain_fn=None,rain_w=None,sea_fn=None,sea_cells=None,cw=1.7,z_tail=None,
        cfl=0.45,dt_max=1.0,h0=None,record_dt=10.0,h_vel_min=0.02,drain_k=None,arrival=None):
    ny,nx=z.shape; A=dx*dx
    h=np.zeros((ny,nx)) if h0 is None else h0.copy(); hu=np.zeros((ny,nx)); hv=np.zeros((ny,nx))
    rain_w=np.ones((ny,nx)) if rain_w is None else rain_w
    sea=np.zeros((ny,nx),bool) if sea_cells is None else sea_cells
    hmax=np.zeros((ny,nx)); vmax=np.zeros((ny,nx)); hzmax=np.zeros((ny,nx)); frmax=np.zeros((ny,nx))
    V_sea=0.0; V_out=0.0; V_rain=0.0; t=0.0; steps=0
    V0=float((h*active).sum()*A)
    # padded masks for face classification
    act=np.pad(active,1,constant_values=False)
    zp=np.pad(z,1,mode='edge')
    weirf={d:np.isfinite(crest[d])&active for d in 'NSEW'}
    crf={d:np.where(weirf[d],crest[d],0.0) for d in 'NSEW'}
    def boundary_weir(h,eta,zs):
        """volume rate (m3/s per cell) through perimeter weir faces: out of the cell (>0) and in from the sea (sea_in)"""
        q_out=np.zeros((ny,nx)); q_in=np.zeros((ny,nx))
        for d in 'NSEW':
            m=weirf[d]
            if not m.any(): continue
            c=crf[d]; up=np.maximum(eta-c,0.0)
            if zs is not None:
                tail=np.where(sea&m,zs,-1e9)
            else: tail=np.full((ny,nx),-1e9 if z_tail is None else z_tail)
            dn=np.maximum(tail-c,0.0)
            # outflow where the cell is higher than the tail
            r=np.minimum(dn/np.where(up>0,up,1.0),1.0); qo=cw*dx*up**1.5*(1-r**1.5)**0.385
            qo=np.where(m&(eta>tail),np.minimum(qo,np.sqrt(G*up)*up*dx),0.0)
            q_out+=qo
            if zs is not None:
                r2=np.minimum(up/np.where(dn>0,dn,1.0),1.0); qi=cw*dx*dn**1.5*(1-r2**1.5)**0.385
                qi=np.where(m&sea&(tail>eta),np.minimum(qi,np.sqrt(G*dn)*dn*dx),0.0)
                q_in+=qi
        return q_out,q_in
    next_rec=0.0
    arr={k:np.full((ny,nx),-1.0) for k in (arrival or {})}; t_sea=None
    while t<t_end-1e-9:
        u=_vel(h,hu); v=_vel(h,hv); c=np.sqrt(G*h)
        smax=max(float(np.max((np.abs(u)+c)[active])),float(np.max((np.abs(v)+c)[active])),1e-3)
        dt=min(cfl*dx/smax,dt_max,t_end-t)
        zs=None if sea_fn is None else float(sea_fn(t+0.5*dt))
        # ---------- x faces
        H=np.pad(h,1); U=np.pad(u,1); Vv=np.pad(v,1)
        L=(slice(1,-1),slice(0,-1)); R=(slice(1,-1),slice(1,None))
        aL=act[L]; aR=act[R]
        hL=H[L]; hR=H[R]; zL=zp[L]; zR=zp[R]; uL=U[L]; uR=U[R]; vL=Vv[L]; vR=Vv[R]
        # walls: mirror the active side
        wl=aL&~aR; wr=aR&~aL
        hR=np.where(wl,hL,hR); zR=np.where(wl,zL,zR); uR=np.where(wl,-uL,uR); vR=np.where(wl,vL,vR)
        hL=np.where(wr,hR,hL); zL=np.where(wr,zR,zL); uL=np.where(wr,-uR,uL); vL=np.where(wr,vR,vL)
        zf=np.maximum(zL,zR); hLs=np.maximum(0,hL+zL-zf); hRs=np.maximum(0,hR+zR-zf)
        fh,fu,fv=_hll(hLs,uL,vL,hRs,uR,vR)
        none=~(aL|aR); fh=np.where(none,0,fh); fu=np.where(none,0,fu); fv=np.where(none,0,fv)
        fuL=fu+0.5*G*(hL**2-hLs**2); fuR=fu+0.5*G*(hR**2-hRs**2)
        dh=-(fh[:,1:]-fh[:,:-1])/dx; dhu=-(fuL[:,1:]-fuR[:,:-1])/dx; dhv=-(fv[:,1:]-fv[:,:-1])/dx
        # ---------- y faces (row index grows south; normal velocity = v)
        L=(slice(0,-1),slice(1,-1)); R=(slice(1,None),slice(1,-1))
        aL=act[L]; aR=act[R]
        hL=H[L]; hR=H[R]; zL=zp[L]; zR=zp[R]; nL=Vv[L]; nR=Vv[R]; tL=U[L]; tR=U[R]
        wl=aL&~aR; wr=aR&~aL
        hR=np.where(wl,hL,hR); zR=np.where(wl,zL,zR); nR=np.where(wl,-nL,nR); tR=np.where(wl,tL,tR)
        hL=np.where(wr,hR,hL); zL=np.where(wr,zR,zL); nL=np.where(wr,-nR,nL); tL=np.where(wr,tR,tL)
        zf=np.maximum(zL,zR); hLs=np.maximum(0,hL+zL-zf); hRs=np.maximum(0,hR+zR-zf)
        gh,gv,gu=_hll(hLs,nL,tL,hRs,nR,tR)
        none=~(aL|aR); gh=np.where(none,0,gh); gv=np.where(none,0,gv); gu=np.where(none,0,gu)
        gvL=gv+0.5*G*(hL**2-hLs**2); gvR=gv+0.5*G*(hR**2-hRs**2)
        dh+=-(gh[1:,:]-gh[:-1,:])/dx; dhv+=-(gvL[1:,:]-gvR[:-1,:])/dx; dhu+=-(gu[1:,:]-gu[:-1,:])/dx
        # ---------- update
        h_new=h+dt*dh*active; hu=hu+dt*dhu*active; hv=hv+dt*dhv*active
        # rain
        if rain_fn is not None:
            rr=rain_fn(t)*rain_w*active; h_new+=rr*dt; V_rain+=float(rr.sum()*A*dt)
        # perimeter weirs and sea overtopping (volume fluxes)
        eta=h_new+z
        qo,qi=boundary_weir(h_new,eta,zs)
        qo=np.minimum(qo,h_new*A/dt)
        h_new=h_new+(qi-qo)*dt/A; V_sea+=float(qi.sum()*dt); V_out+=float(qo.sum()*dt)
        h=np.maximum(h_new,0.0)
        if drain_k is not None:
            dv=h*(1-np.exp(-drain_k*dt)); h-=dv; V_out+=float(dv.sum()*A)
        dry=h<1e-5; hu=np.where(dry,0,hu); hv=np.where(dry,0,hv)
        # friction (semi-implicit Manning)
        sp=np.sqrt(_vel(h,hu)**2+_vel(h,hv)**2)
        den=1.0+dt*G*n_map**2*sp/np.maximum(h,1e-4)**(4/3)
        hu/=den; hv/=den
        t+=dt; steps+=1
        u=_vel(h,hu); v=_vel(h,hv); sp=np.sqrt(u*u+v*v)
        hmax=np.maximum(hmax,h)
        if arrival:
            if t_sea is None and float(qi.sum())>0: t_sea=t
            for k,thr in arrival.items(): arr[k]=np.where((arr[k]<0)&(h>thr),t,arr[k])
        ok=h>h_vel_min
        vmax=np.where(ok,np.maximum(vmax,sp),vmax); hzmax=np.where(ok,np.maximum(hzmax,h*sp),hzmax)
        frmax=np.where(ok,np.maximum(frmax,sp/np.sqrt(G*np.maximum(h,1e-6))),frmax)
    Vend=float((h*active).sum()*A)
    err=100*(V0+V_rain+V_sea-V_out-Vend)/max(V0+V_rain+V_sea,1e-9)
    return dict(h_max=hmax,v_max=vmax,hazard_max=hzmax,fr_max=frmax,h_final=h,V_sea=V_sea,V_out=V_out,V_rain=V_rain,V_end=Vend,mass_err_pct=err,steps=steps,arr=arr,t_sea=t_sea)
