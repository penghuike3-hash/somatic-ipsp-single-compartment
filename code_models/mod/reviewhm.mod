TITLE Passive, HCN and M currents for the check of the tree solver in NEURON
NEURON {
    SUFFIX reviewhm
    NONSPECIFIC_CURRENT i
    RANGE gh, gm, gl, i
    THREADSAFE
}
UNITS {
    (mA)=(milliamp)
    (mV)=(millivolt)
    (S)=(siemens)
}
PARAMETER {
    gh=0 (S/cm2)
    gm=0 (S/cm2)
    gl=0 (S/cm2)
}
ASSIGNED {
    v (mV)
    i (mA/cm2)
    hr
    mr
    hi
    mi
    ht (ms)
    mt (ms)
}
STATE { hh mm }
INITIAL {
    kinetics(-70)
    hr=hi
    mr=mi
    hh=hr
    mm=mr
}
BREAKPOINT {
    SOLVE update METHOD cnexp
    i=gl*(v+70)+gh*(hh*(v+45)+25*hr)+gm*(mm*(v+85)-15*mr)
}
DERIVATIVE update {
    kinetics(v)
    hh'=(hi-hh)/ht
    mm'=(mi-mm)/mt
}
PROCEDURE kinetics(x (mV)) {
    LOCAL u, r, a, b, p
    UNITSOFF
    u=(x+154.9)/11.9
    if (fabs(u)<1e-6) {
        a=0.00643*11.9*(1-u/2+u*u/12)
    } else {
        a=0.00643*11.9*u/(exp(u)-1)
    }
    b=0.193*exp(x/33.1)
    ht=1/(a+b)
    hi=a*ht
    p=exp((x+35)/10)
    r=p+1/p
    mi=p/r
    mt=1/(0.0033*(2.3^1.3)*r)
    UNITSON
}
