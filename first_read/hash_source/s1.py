from ssim import *
R=[]; import functools; go=functools.partial(go,R=R)
d=data(); go("good",d)
def scatter(sig,seed=0):
    rng=np.random.default_rng(seed); return lambda x,p: x*10**rng.normal(0,sig)
def fas(x,p,f=None): return x
go("site/radiation scatter 0.2 log10",d,wf=apply(d.waveforms,scatter(.2)))
for m in(.9,1.1):
    mo=d.model.copy(); mo["vs"]*=m; mo["vp"]*=m; go(f"model velocities x{m}",d,model=mo)
for q in(.01,.03,.1): go(f"noise {q}",data(noise=q))
for f in(10,20,30,40): go(f"fc {f} Hz (sr 200)",data(fc=f,sr=200.,mw=(1,2),noise=.01))
go("fc 20, freqmax 80",data(fc=20,sr=200.,mw=(1,2),noise=.01),sk=dict(freqmax=80))
go("fc 0.3 Hz, 5 s window",data(fc=.3,mw=(4.5,5.5)))
for t in(.05,.1): go(f"t* {t}",data(t_star=t))
go("t* .05 noise .03",data(t_star=.05,noise=.03))
for t in(.005,.04): go(f"t* fixed {t}, true .02",d,fk=dict(t_star_min=t,t_star_max=t))
def lp(f,o=4):
    return lambda x,p: sg.sosfiltfilt(sg.butter(o,f,fs=100,output="sos"),x,axis=-1)
def prefilt(f):
    def g(x,p):
        ax=-1; n=x.shape[ax]; X=np.fft.rfft(x,axis=ax); fr=np.fft.rfftfreq(n,.01)
        from obspy.signal.invsim import cosine_sac_taper
        return np.fft.irfft(X*cosine_sac_taper(fr,f),n,axis=ax)
    return g
print(d.waveforms[0].dims,d.waveforms[0].data.shape)
go("pre_filt of page (.15,.3,16,19)",d,wf=apply(d.waveforms,prefilt((.15,.3,16,19))))
go("same, freqmax=16",d,wf=apply(d.waveforms,prefilt((.15,.3,16,19))),sk=dict(freqmax=16))
go("bandpass high corner 1 Hz (pre_filt .5,1..)",d,wf=apply(d.waveforms,prefilt((1,2,40,45))))
go("acceleration given as velocity",d,wf=apply(d.waveforms,lambda x,p:np.gradient(x,.01,axis=-1)))
go("displacement given as velocity",d,wf=apply(d.waveforms,lambda x,p:np.cumsum(x,axis=-1)*.01))
go("nm/s",d,wf=apply(d.waveforms,lambda x,p:x*1e9))
show(R)
