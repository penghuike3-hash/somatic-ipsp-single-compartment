TITLE Conductance synapse whose conductance (nS) is played from a vector
NEURON { POINT_PROCESS GPlay  RANGE g, e, i  NONSPECIFIC_CURRENT i  THREADSAFE }
UNITS { (nA)=(nanoamp) (mV)=(millivolt) }
PARAMETER { g=0  e=-75 (mV) }
ASSIGNED { v (mV) i (nA) }
BREAKPOINT { i=0.001*g*(v-e) }
