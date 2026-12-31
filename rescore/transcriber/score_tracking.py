"""Offline tempo and phase recovery when a tracker skips or doubles pulses."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from . import score_clock as clock


def periodic_tempo(onset, weight, nominal, log_periods, stamps):
    """Trace local tempo from recurring attacks, including half-beat figures."""
    width = np.clip(13*nominal,2.5,6)
    centers = np.arange(stamps[0],stamps[-1]+.6,.6)
    freq = 1 / (nominal*np.exp(log_periods))
    energy = np.empty((len(centers),len(freq)))
    for j,t in enumerate(centers):
        i,k = np.searchsorted(onset,[t-width,t+width])
        delta = onset[i:k]-t
        mass = np.sqrt(weight[i:k].clip(.15,4)) * (.65+.35*np.cos(np.pi*delta/width))
        mass /= max(mass.sum(),3.)
        phase = np.exp(2j*np.pi * np.outer(freq,delta))
        double = phase**2
        power = abs(phase@mass)**2 + .8*abs(double@mass)**2
        power += .24*abs((phase*double)@mass)**2 + .28*abs((double**2)@mass)**2
        energy[j] = power - .09*(log_periods/.32)**2
    transition = .14*np.minimum(((log_periods[:,None]-log_periods)/.08)**2,6.)
    prev = np.zeros(energy.shape, int)
    for j in range(1,len(centers)):
        option = energy[j-1,None,:] - transition
        prev[j] = option.argmax(axis=1)
        energy[j] += option.max(axis=1)
    path = np.empty(len(centers),int)
    path[-1] = energy[-1].argmax()
    for j in range(len(path)-2,-1,-1):
        path[j]=prev[j+1,path[j+1]]
    return np.interp(stamps,centers,log_periods[path])


def track(onset, weight, guide, *, resolution=40, adhesion=.55, smooth=.065, anchor=.42, periodic=0.):
    """A beat is a state comprising time and the preceding inter-beat interval.

    Optimize the whole sequence before placing any notes. The entry likelihood
    combines evidence at the beat and its subdivisions. The original tracker
    supplies a soft phase cue, so unsupported inserted beats can disappear.
    """
    guide = np.asarray(guide, float)
    onset = np.asarray(onset, float)
    nominal = np.median(np.diff(guide))
    if len(guide) < 6 or len(onset)<5 or nominal<=0:
        return guide.copy()
    step = nominal/resolution
    origin = min(guide[0],onset.min())-nominal
    stop = max(guide[-1],onset.max())+nominal
    n = int(np.ceil((stop-origin)/step))+1
    sigma = np.clip(.065*nominal,.019,.044)/step

    def evidence(at, mass):
        bins = np.rint((at-origin)/step).astype(int).clip(0,n-1)
        y = np.bincount(bins,weights=mass,minlength=n).astype(float)
        return gaussian_filter1d(y,sigma) * np.sqrt(2*np.pi)*sigma

    energy = evidence(onset,np.sqrt(np.minimum(weight,4.)))
    energy = np.minimum(energy,2)
    phase = evidence(guide,None)
    periods = np.arange(round(.59*resolution),round(1.62*resolution)+1)
    lower, upper = periods[0],periods[-1]
    logarithm = np.log(periods/resolution)
    prior = np.interp(origin+np.arange(n)*step,guide[:-1],
                      np.log(median_filter(np.diff(guide),7,mode="nearest")/nominal))
    if periodic:
        local_tempo = periodic_tempo(onset,weight,nominal,logarithm,origin+np.arange(n)*step)
        phase *= np.exp(-.5*((prior-local_tempo)/.18)**2)
    base = .5*anchor*(logarithm/.25)**2
    # Local transitions put a price on accelerando and ritardando. Wider
    # changes remain possible in several successive steps. The path is
    # continuous through rests, including long gaps in the guide.
    width = int(np.ceil(.18*resolution))
    index = np.arange(len(periods))
    prev = (index[:,None]+np.arange(-width,width+1)).clip(0,len(periods)-1)
    change = .5*((logarithm[:,None]-logarithm[prev])/smooth)**2
    offset = np.rint(.5*periods).astype(int)
    left = np.rint(.25*periods).astype(int)
    right = periods-left
    cost = np.zeros((n,len(index)),np.float32)
    history = np.zeros_like(cost,dtype=np.int16)
    # The shortest permitted lag bounds the block that can be evaluated
    # together. Every predecessor is in a previously completed block.
    for start in range(lower,n,lower):
        i = np.arange(start,min(n,start+lower))[:,None]
        earlier = i-periods
        choices = cost[earlier.clip(0)[:,:,None],prev] - change
        best = np.argmax(choices,axis=2)
        history[i[:,0]] = prev[index,best]
        reward = energy[i]+adhesion*phase[i]-.55
        reward = reward + .48*energy[(i-offset).clip(0)] + .17*(
            energy[(i-left).clip(0)]+energy[(i-right).clip(0)])
        drift = np.minimum(np.abs(logarithm-prior[i]),.37)
        local = base + .12*(drift/.18)**2
        if periodic:
            deviation=np.minimum(abs(logarithm-local_tempo[i]),.32)
            local=local*.2+periodic*(deviation/.12)**2
        score = np.take_along_axis(choices,best[:,:,None],axis=2)[:,:,0]+reward-local
        cost[i[:,0]]=np.where(earlier<0,-1e5,score)
    last = cost[-resolution:]
    position,key = np.unravel_index(last.argmax(),last.shape)
    i = position+n-resolution
    path=[]
    while i>=lower:
        path.append(origin+i*step)
        i,key = i-periods[key],history[i,key]
    if len(path)<2:
        return guide.copy()
    beats = np.array(path[::-1])
    first = round(float(clock.beat_position(guide[0],beats)))
    final = int(np.ceil(clock.beat_position(guide[-1],beats)))
    if final-first<2:
        return guide.copy()
    return clock.beat_seconds(np.arange(first,final+1),beats)


def align(notes, guide, **kwargs):
    _, onset, weight = clock.clusters(notes)
    return track(onset,weight,guide,**kwargs)
