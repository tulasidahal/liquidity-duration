// Scaled two-state filter. Each packed path begins at a known age-one anchor.
#include <cmath>
#include <algorithm>
#include <vector>
extern "C" double scaled_loss(const signed char* data, const int* offset, int paths,
                              const double* h, int D, const double* emission) {
    std::vector<double> v(2*D), w(2*D);
    double loss=0;
    for (int i=0;i<paths;++i) {
        std::fill(v.begin(),v.end(),0.0);
        v[D*data[offset[i]]]=1.0;
        for(int t=offset[i]+1;t<offset[i+1];++t){
            std::fill(w.begin(),w.end(),0.0);
            for(int s=0;s<2;++s){
                for(int d=0;d<D;++d){
                    int a=s*D+d;
                    if(v[a]==0)continue;
                    w[(1-s)*D]+=v[a]*h[a];
                    w[a+(d<D-1)]+=v[a]*(1-h[a]);
                }
            }
            double scale=0;
            for(int s=0;s<2;++s){
                double e=emission[2*data[t]+s];
                for(int d=0;d<D;++d)scale+=(w[s*D+d]*=e);
            }
            if(!(scale>0))return INFINITY;
            loss-=std::log(scale);
            for(int j=0;j<2*D;++j)v[j]=w[j]/scale;
        }
    }
    return loss;
}
