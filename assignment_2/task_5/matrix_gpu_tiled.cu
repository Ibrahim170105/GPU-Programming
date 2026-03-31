#include <iostream>
#include <fstream>
#include <cuda_runtime.h>

#define TILE_SIZE 16

using namespace std;

__global__ void matrixMulTiled(float *A, float *B, float *C, int r1, int c1, int c2)
                               
{
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    float sum = 0.0f;

    int numTiles = (c1 + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < numTiles; t++)
    {
        int tiledCol = t * TILE_SIZE + threadIdx.x;
        if (row < r1 && tiledCol < c1)
            As[threadIdx.y][threadIdx.x] = A[row * c1 + tiledCol];
                
        else
            As[threadIdx.y][threadIdx.x] = 0.0f;

        int tiledRow = t * TILE_SIZE + threadIdx.y;
        if (tiledRow < c1 && col < c2)
            Bs[threadIdx.y][threadIdx.x] = B[tiledRow * c2 + col];
                
        else
            Bs[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        for (int k = 0; k < TILE_SIZE; k++)
            sum += As[threadIdx.y][k] *
                   Bs[k][threadIdx.x];

        __syncthreads();
    }

    if (row < r1 && col < c2)
        C[row * c2 + col] = sum;
}

int main()
{
    string name1, name2;
    cout << "Enter file name: ";
    cin >> name1;
    cout << "Enter another file name: ";
    cin >> name2;

    ifstream file1(name1);
    ifstream file2(name2);

    if (!file1 || !file2)
    {
        cerr << "Failed to open input files\n";
        return 1;
    }

    int r1, c1, r2, c2;
    file1 >> r1 >> c1;
    file2 >> r2 >> c2;

    if (c1 != r2)
    {
        cerr << "Incompatible dimensions\n";
        return 1;
    }

    int size1 = r1 * c1 * sizeof(float);
    int size2 = r2 * c2 * sizeof(float);
    int size3 = r1 * c2 * sizeof(float);

    float* h_A = new float[r1 * c1];
    float* h_B = new float[r2 * c2];
    float* h_C = new float[r1 * c2];

    for(int i = 0; i < r1; i++)
        for(int j = 0; j < c1; j++)
            file1 >> h_A[i*c1 + j];

    for(int i = 0; i < r2; i++)
        for(int j = 0; j < c2; j++)
            file2 >> h_B[i*c2 + j];

    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, size1);
    cudaMalloc(&d_B, size2);
    cudaMalloc(&d_C, size3);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    cudaMemcpy(d_A, h_A, size1, cudaMemcpyHostToDevice);    
    cudaMemcpy(d_B, h_B, size2, cudaMemcpyHostToDevice);
               
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((c2 + TILE_SIZE - 1)/TILE_SIZE, (r1 + TILE_SIZE - 1)/TILE_SIZE);
              
    matrixMulTiled <<< grid, block >>> (d_A, d_B, d_C, r1, c1, c2);
  
    cudaDeviceSynchronize();

    cudaMemcpy(h_C, d_C, size3, cudaMemcpyDeviceToHost);

               
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float gpu_time;
    cudaEventElapsedTime(&gpu_time, start, stop);
                         
    cout << "\nMatrix Size: " << r1 << " x " << c2 << endl;  
    cout << "GPU Time (tiled, incl. transfer) (ms): " << gpu_time << endl;
     
    ofstream fout("output.txt");
    fout << r1 << "\n" << c2 << endl;
    for (int i = 0; i < r1; i++) {
        for (int j = 0; j < c2; j++)
            fout << h_C[i * c2 + j] << " ";
        fout << endl;
    }

    // ==============================
    // Compute Intensity (Tiled)
    // ==============================

    long long flops = 2LL * r1 * c1 * c2;
   
    // Approximate global memory traffic
    long long read_elements = ((long long)r1 * c1 + (long long)c1 * c2) / TILE_SIZE;
        
    long long write_elements = (long long)r1 * c2;
        
    long long total_bytes = (read_elements + write_elements) * sizeof(float);
        
    double compute_intensity = (double)flops / total_bytes;
        

    cout << "\n===== Compute Intensity (Tiled) =====\n";
    cout << "Total FLOPs: " << flops << endl;    
    cout << "Total Global Memory Bytes (approx): " << total_bytes << endl;    
    cout << "Compute Intensity (FLOPs/Byte): " << compute_intensity << endl;
         
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}