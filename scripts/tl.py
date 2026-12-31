import numpy as np
from scipy.interpolate import PchipInterpolator
FPS=24; IMPACT=8.4; N=461; DARK=278; SEVEN=346
Q=PchipInterpolator([278,346,370,460],[219,222,227.5,240])
P=PchipInterpolator([1.6,3.6,4.0,5.2,6.0,8.4,8.8],[0,2.40,2.60,3.30,4.30,5.37,5.5])
def src(i):
    """fractional 1-based source frame for output frame i"""
    t=i/FPS
    if t<1.6:
        u=t/1.6; e=u*u*(3-2*u); return 240-239*e
    if t<8.8: return 1+float(P(t))*24
    if i<255: return min(177,133+round((t-8.8)*24))
    if i<278: return 177+(i-255)*14/22
    return float(Q(min(i,460)))
