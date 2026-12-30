#pragma once
#include <Eigen/Dense>
#ifdef FQ_USE_OPENBLAS
#include <cblas.h>
extern "C" void openblas_set_num_threads(int);
#endif
// This operation is used only by the optional NN-descent GEMM path.
// The insertion graph construction used in the revision does not call it.
inline void fq_set_blas_threads(int n) {
#ifdef FQ_USE_OPENBLAS
    openblas_set_num_threads(n);
#else
    (void)n;
#endif
}
inline void fq_rowmajor_abt(int m,int n,int k,const float* a,const float* b,float* c) {
#ifdef FQ_USE_OPENBLAS
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,m,n,k,1.0f,a,k,b,k,0.0f,c,n);
#else
    using RowMatrix=Eigen::Matrix<float,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>;
    Eigen::Map<const RowMatrix> left(a,m,k),right(b,n,k);
    Eigen::Map<RowMatrix> out(c,m,n);
    out.noalias()=left*right.transpose();
#endif
}
