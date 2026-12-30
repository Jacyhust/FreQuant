#include <Eigen/Dense>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

using Matrix = Eigen::Matrix<float,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>;

extern "C" void fq_dense(const float* x, const float* matrix, float* out,
                         int rows, int d, int threads) {
    // Parallel row blocks; keep Eigen within each block serial to avoid nested teams.
    Eigen::setNbThreads(1);
    const int workers=std::min(rows,threads);
    Eigen::Map<const Matrix> a(matrix,d,d);
#pragma omp parallel for schedule(static) num_threads(workers)
    for(int worker=0;worker<workers;++worker) {
        const int begin=rows*worker/workers, count=rows*(worker+1)/workers-begin;
        if(count<=0)continue;
        Eigen::Map<const Matrix> input(x+size_t(begin)*d,count,d);
        Eigen::Map<Matrix> output(out+size_t(begin)*d,count,d);
        output.noalias()=input*a.transpose();
    }
}

extern "C" void fq_hadamard(const float* x, const int8_t* signs, float* out,
                            int rows, int d, int m, int threads) {
    const float scale=1.0f/std::sqrt(float(m));
#pragma omp parallel for schedule(static) num_threads(std::min(rows,threads))
    for(int row=0;row<rows;++row) {
        float* z=out+size_t(row)*m;
        const float* input=x+size_t(row)*d;
        for(int j=0;j<d;++j)z[j]=input[j]*signs[j];
        std::fill(z+d,z+m,0.0f);
        for(int step=1;step<m;step*=2) {
            for(int begin=0;begin<m;begin+=2*step) {
#pragma omp simd
                for(int j=0;j<step;++j) {
                    const float a=z[begin+j],b=z[begin+step+j];
                    z[begin+j]=a+b;z[begin+step+j]=a-b;
                }
            }
        }
        for(int j=0;j<m;++j)z[j]*=scale;
    }
}
