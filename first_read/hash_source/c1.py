from ssim import *
warnings.simplefilter("ignore")
d=data(n=5,ns=8,mw=(3,3.6),noise=.003)
tr=d.truth
def mags(wf,cs=None):
    k={} if cs is None else {"clip_samples":cs}
    p=source.source_parameters(source.fit_spectra(d.catalog,d.inventory,d.model,source.spectra(d.catalog,wf,**k))).merge(tr,on="event_id",suffixes=("","_t"))
    m=source.local_magnitudes(d.catalog,d.inventory,source.wood_anderson(wf,**k)).magnitudes
    return "Mw err %+.2f ML %.2f sd ratio %.2f n %d"%((p.mw-p.mw_t).median(),m.mag.median(),(p.stress_drop/(p.m0_t*(p.fc_t)**3)).median()/base if base else 0,p.mw_count.sum()), (p.stress_drop/(p.m0_t*(p.fc_t)**3)).median()
base=0; r,base=mags(d.waveforms); print("none",mags(d.waveforms)[0])
for lev in(.9,.7,.5,.3,.1):
    w=apply(d.waveforms,lambda x,p:np.clip(x,-lev*abs(x).max(),lev*abs(x).max()))
    t=source.clipped_traces(w); s=apply(d.waveforms,lambda x,p:lev*abs(x).max()*np.tanh(x/(lev*abs(x).max())))
    ts=source.clipped_traces(s); hor=t.channel.isin(["HHN","HHE"])
    print(f"clip at {lev} of the patch's peak: horizontals found {t.clipped[hor].sum()}/{hor.sum()}",mags(w)[0],"| check off:",mags(w,0)[0],f"| soft (tanh): found {ts.clipped[hor].sum()}/{hor.sum()}",mags(s)[0])
