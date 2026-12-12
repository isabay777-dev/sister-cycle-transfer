// Input rows are pair multiplicities. All ranks are re-estimated in each resample.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>
extern "C" void scores(int n,int draws,int B,const double *Y,const double *W,double *out){
 std::vector<int> ix(2*n),ends(2*n);
 std::vector<double> rank(2*n);
 for(int j=0;j<draws;++j){
   auto y=Y+j*2*n;
   std::iota(ix.begin(),ix.end(),0);
   std::sort(ix.begin(),ix.end(),[&](int a,int b){return y[a]<y[b];});
   for(int i=0;i<2*n;){
     int t=i+1;while(t<2*n&&y[ix[t]]==y[ix[i]])++t;
     ends[i]=t;i=t;
   }
   for(int b=0;b<B;++b){
     auto w=W+b*n;
     double s=std::accumulate(w,w+n,0.);
     double r=-s;
     for(int i=0;i<2*n;){
       int t=ends[i];
       if(t==i+1){double a=w[ix[i]/2];rank[ix[i]]=r+.5*a;r+=a;}
       else{double a=0.;for(int k=i;k<t;++k)a+=w[ix[k]/2];
            for(int k=i;k<t;++k)rank[ix[k]]=r+.5*a;
            r+=a;}
       i=t;
     }
     double num=0.,den=0.;
     for(int i=0;i<n;++i){
       double x=rank[2*i],z=rank[2*i+1];
       num+=w[i]*x*z;den+=w[i]*(x*x+z*z);
     }
     out[j*B+b]=(den>0&&s>=5)?2*num/den:NAN;
   }
 }
}
