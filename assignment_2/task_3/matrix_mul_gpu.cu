#include <iostream>
#include <fstream>
#include <cuda_runtime.h>

using namespace std;

__global__ void matrixMul(float *A, float *B, float *C, int m, int j, int n)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n)
    {
        float sum = 0.0f;
        for(int k = 0; k < j; k++)
        {
            sum += A[row*j + k] * B[k*n + col];
        }
        C[row*n + col] = sum;
    }
}

int main()
{
    string name1 , name2;
    cout<<"Enter file name:";
    cin>>name1;
    cout<<"Enter another file name:";
    cin>>name2;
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
        cerr << "Incompatible dimensions for matrix multiplication\n";
        return 1;
    }

    int size1 = r1 * c1 * sizeof(float);
    int size2 = r2 * c2 * sizeof(float);
    int size3 = r1 * c2 * sizeof(float);

    float* h_A = new float[r1 * c1];
    float* h_B = new float[r2 * c2];
    float* h_C = new float[r1 * c2];

    // Read matrices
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

    dim3 block(16,16);
    dim3 grid((c2 + 15)/16, (r1 + 15)/16);

    matrixMul<<<grid, block>>>(d_A, d_B, d_C, r1, c1, c2);
    cudaDeviceSynchronize();

    cudaMemcpy(h_C, d_C, size3, cudaMemcpyDeviceToHost);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float gpu_time;
    cudaEventElapsedTime(&gpu_time, start, stop);

    cout << "Matrix Size: " << r1 << " x " << c2 << endl;
    cout << "GPU Time incl. transfer (ms): " << gpu_time << endl;

    // -----------------------------
    // Compute Intensity Calculation
    // -----------------------------

    long long flops = 2LL * r1 * c1 * c2;  // 2 operations (mul+add)

    long long total_elements =
        (long long)r1 * c1 +   // Read A
        (long long)c1 * c2 +   // Read B
        (long long)r1 * c2;    // Write C

    long long total_bytes = total_elements * sizeof(float);

    double compute_intensity = (double)flops / total_bytes;

    cout << "Total FLOPs: " << flops << endl;
    cout << "Total Global Memory Bytes: " << total_bytes << endl;
    cout << "Compute Intensity (FLOPs/Byte): "
         << compute_intensity << endl;

    ofstream fout("output.txt");
    fout << r1 << "\n" << c2 << endl;
    for (int i = 0; i < r1; i++) {
        for (int j = 0; j < c2; j++)
            fout << h_C[i * c2 + j] << " ";
        fout << endl;
    }

    delete[] h_A;
    delete[] h_B;
    delete[] h_C;

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}