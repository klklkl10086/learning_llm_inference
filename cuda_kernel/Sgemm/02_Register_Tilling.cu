//改用register tilling
//让一个thread负责同一行相邻的2个元素，达到复用shared memroy访问数据的目的

#include <cmath>
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <stdio.h>
#include <cuda_runtime.h>
#include <iostream>
#define A(i,j) a[(i)*n+(j)]

void random_matrix(int m,int n,float*a)
{
    for(int i=0;i<m;i++)
        for(int j=0;j<n;j++)
#if 1
            A(i,j) = 2.0*(float)drand48()-1.0;//drand48() 产生 [0.0, 1.0) 的随机数
#else
            A(i,j)=(j-i)%3;
#endif
}

float check(int m,int n,float *a,float *b)
{
    float max_diff = 0.0,diff=0.0;
    for(int i=0;i<m;i++)
    {
        for(int j=0;j<n;j++)
        {
            diff = abs(a[i*n+j]-b[i*n+j]);
            max_diff = max(max_diff,diff);
            if(max_diff>0.05f)
            {
                printf("\n error\n");
                return max_diff;
            }
        }
    }
    return max_diff;
}
void cpu_sgemm(float *A_ptr,float *B_ptr, float *C_ptr,const int M, const int N ,const int K) // M*K  K*N  M*N
{
    //遍历结果矩阵的每一个元素
    for(int i=0;i<M;i++)
    {
        for(int j=0;j<N;j++)
        {
            for(int idx=0;idx<K;idx++)
            {
                C_ptr[i*N+j]+=A_ptr[i*K+idx]*B_ptr[idx*N+j];
            }
        }
    }
    return ;
}
//baselin 一个thread 负责TILE块的两个元素
template<int TILE>
__global__  void  sgemm_register(
    float *A,float *B,float *C,
    const int m,const int n,const int k)
{
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    float sum1 = 0.f;
    float sum2 = 0.f;
    int tx = threadIdx.x,ty = threadIdx.y;
    //C矩阵元素所在的位置
    int row = ty + blockIdx.y*blockDim.y;
    int col1 = tx + blockIdx.x*blockDim.x;
    int col2 = col1+1;
    //每次只考虑一个TILE块
    for(int blk=0;blk < (k+TILE-1)/TILE;blk++)//遍历每一块
    {
    
        //TILE块内部坐标
        int A_row = row;
        int A_col = blk*TILE + tx;
        int B_row = blk*TILE + ty;
        int B_col = col1;

        //每个线程负责一个元素的搬运
        if(A_row < m && A_col < k)As[ty][tx] = A[A_row*k+A_col];
        else As[ty][tx] = 0.f;
        
        if(B_row < k && B_col < n)Bs[ty][tx] = B[B_row*n+B_col];
        else Bs[ty][tx] =0.f;
        __syncthreads();
        
        //tx为偶数的thread负责计算
        if(tx%2==0)
        {
            for(int i=0;i<TILE;i++)
            {
                float a = As[ty][i];
                float b1 = Bs[i][tx];
                float b2 = Bs[i][tx+1];
                sum1 += a*b1;
                sum2 += a*b2;
            }
        }
        
        __syncthreads();
    }
    if(tx%2==0)
    {
        //存储
        if(row<m&&col1<n) C[row*n+col1]=sum1;
        if(row<m&&col2<n) C[row*n+col2]=sum2;
    }
    
}



int main()
{
    const int m = 1000;
    const int n = 1300;
    const int k = 700;
    const size_t mem_size_A  = m * k * sizeof(float);
    const size_t mem_size_B  = k * n * sizeof(float);
    const size_t mem_size_C  = m * n * sizeof(float);

    float *matrix_A_host = (float*)malloc(mem_size_A); 
    float *matrix_B_host = (float*)malloc(mem_size_B);
    
    float *matrix_C_host_gpu_calc = (float*)malloc(mem_size_C); 
    float *matrix_C_host_cpu_calc = (float*)malloc(mem_size_C); 

    //随机初始化矩阵
    random_matrix(m,k,matrix_A_host);
    random_matrix(k,n,matrix_B_host);
    memset(matrix_C_host_cpu_calc,0,mem_size_C);
    memset(matrix_C_host_gpu_calc,0,mem_size_C);

    float *matrix_A_device,*matrix_B_device,*matrix_C_device;
    cudaMalloc((void**)&matrix_A_device,mem_size_A);
    cudaMalloc((void**)&matrix_B_device,mem_size_B);
    cudaMalloc((void**)&matrix_C_device,mem_size_C);

    cudaMemcpy(matrix_A_device,matrix_A_host,mem_size_A,cudaMemcpyHostToDevice);
    cudaMemcpy(matrix_B_device,matrix_B_host,mem_size_B,cudaMemcpyHostToDevice);

    cpu_sgemm(matrix_A_host,matrix_B_host,matrix_C_host_cpu_calc,m,n,k);

    constexpr int BLOCK = 16;
    dim3 block(BLOCK,BLOCK);
    dim3 grid((n+BLOCK-1)/BLOCK,(m+BLOCK-1)/BLOCK);
    sgemm_register<BLOCK><<<grid,block>>>(matrix_A_device,matrix_B_device,matrix_C_device,m,n,k);

    cudaMemcpy(matrix_C_host_gpu_calc,matrix_C_device,mem_size_C,cudaMemcpyDeviceToHost);

    float diff = check(m,n,matrix_C_host_cpu_calc,matrix_C_host_gpu_calc);

    std::cout<<diff<<std::endl;
    free(matrix_A_host);
    free(matrix_B_host);
    free(matrix_C_host_cpu_calc);
    free(matrix_C_host_gpu_calc);

    cudaFree(matrix_A_device);
    cudaFree(matrix_B_device);
    cudaFree(matrix_C_device);

    return 0;
}