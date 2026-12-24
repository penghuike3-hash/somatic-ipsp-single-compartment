/* Current step in the tree with HCN and M current. Implicit midpoint scheme, gates updated exactly. Hold each compartment at the recorded baseline before the current step.
   Relative voltage x = V - Vb. v-grid in mV, [-180,60]. */
#include <math.h>
#include <stdlib.h>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
typedef struct { double h,dh,m,dm; } state;
static state rates(double v, double dt){
    double x=(v+154.9)/11.9;
    double a=.00643*11.9*(fabs(x)<1.e-9?1.:x/expm1(x)), b=.193*exp(v/33.1);
    double p=.0033*exp(.1*(v+35)),q=.0033*exp(-.1*(v+35));
    return (state){a/(a+b),-expm1(-dt*(a+b)),p/(p+q),-expm1(-dt*(p+q)*pow(2.3,1.3))};
}
EXPORT void fill(state *s,double dt){
    for(int j=0;j<=24000;j++)s[j]=rates(.01*j-180.,dt);
}
static state at(const state *s,double v){
    double f=(v+180.)*100;
    if(!(f>=0. && f<24000.))return (state){NAN,NAN,NAN,NAN};
    int j=(int)f; f-=j;
    state a=s[j],b=s[j+1];
    return (state){a.h+(b.h-a.h)*f,a.dh+(b.dh-a.dh)*f,a.m+(b.m-a.m)*f,a.dm+(b.dm-a.dm)*f};
}
EXPORT int inject(int n,int nt,const int *p,const double *edge,const double *cap,const double *base,
  const double *hv,const double *mv,const state *s,double dt,double vb,double amp,double *trace){
    state hold=at(s,vb);
    double *x=calloc(5*(size_t)n,sizeof(double));
    if(!x)return 1;
    double *h=x+n,*m=h+n,*d=m+n,*y=d+n;
    for(int t=0;t<nt;t++){
        for(int i=0;i<n;i++){
            state a=at(s,vb+x[i]);
            if(!isfinite(a.h)){free(x);return 2;}
            h[i]+=a.dh*(a.h-hold.h-h[i]); m[i]+=a.dm*(a.m-hold.m-m[i]);
            double b=2.*cap[i]/dt;
            d[i]=base[i]+b+cap[i]*(hv[i]*(hold.h+h[i])+mv[i]*(hold.m+m[i]));
            y[i]=b*x[i]+cap[i]*((-45.-vb)*hv[i]*h[i]+(-85.-vb)*mv[i]*m[i]);
        }
        y[0]-=amp;
        for(int j=n-1;j>0;j--){double f=edge[j]/d[j];d[p[j]]-=edge[j]*f;y[p[j]]+=y[j]*f;}
        y[0]/=d[0];for(int j=1;j<n;j++)y[j]=(y[j]+edge[j]*y[p[j]])/d[j];
        for(int j=0;j<n;j++)x[j]=2.*y[j]-x[j];
        trace[t]=-y[0];
    }
    free(x);return 0;
}