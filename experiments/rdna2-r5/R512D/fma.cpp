#include <immintrin.h>
extern "C" __declspec(dllexport) void madd(const float *a,const float *b,const float *c,float *o,int n){
 for(int i=0;i<n;i+=8)_mm256_storeu_ps(o+i,_mm256_fmadd_ps(_mm256_loadu_ps(a+i),_mm256_loadu_ps(b+i),_mm256_loadu_ps(c+i)));
}
