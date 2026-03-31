/*
  gpu_info.cu
  Prints total global memory, peak (theoretical) memory bandwidth and FP32 peak compute.
  Compile: nvcc -O2 -o gpu_info gpu_info.cu
  Run:     ./gpu_info
*/

#include <cstdio>
#include <cuda_runtime.h>

int ConvertSMVer2Cores(int major, int minor)
{
    typedef struct { int SM; int Cores; } sSMtoCores;
    sSMtoCores nGpuArchCoresPerSM[] = {
        {0x10, 8}, {0x11, 8}, {0x12, 8}, {0x13, 8},
        {0x20, 32}, {0x21, 48},
        {0x30, 192}, {0x32, 192}, {0x35, 192}, {0x37, 192},
        {0x50, 128}, {0x52, 128}, {0x53, 128},
        {0x60, 64}, {0x61, 128}, {0x62, 128},
        {0x70, 64}, {0x72, 64}, {0x75, 64},
        {0x80, 64}, {0x86, 128},
        {-1, -1}
    };

    int sm = (major << 4) + minor;
    for (int i = 0; nGpuArchCoresPerSM[i].SM != -1; ++i) {
        if (nGpuArchCoresPerSM[i].SM == sm) return nGpuArchCoresPerSM[i].Cores;
    }
    // Unknown SM version
    return 0;
}

int main()
{
    int deviceCount = 0;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);
    if (err != cudaSuccess) {
        printf("cudaGetDeviceCount failed: %s\n", cudaGetErrorString(err));
        return 1;
    }
    if (deviceCount == 0) {
        printf("No CUDA-capable device detected.\n");
        return 1;
    }

    for (int dev = 0; dev < deviceCount; ++dev) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, dev);
        printf("Device %d: %s\n", dev, prop.name);

        double totalGB = (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0);
        printf("  Total global memory: %.2f GB (%llu bytes)\n", totalGB, (unsigned long long)prop.totalGlobalMem);

        printf("  Memory clock rate: %.2f MHz\n", prop.memoryClockRate / 1000.0);
        printf("  Memory bus width: %d bits\n", prop.memoryBusWidth);

        /*
          Memory bandwidth calculation:
          memoryClockRate is returned in kHz by the runtime.
          For DDR memory, effective data rate is 2 transfers per cycle.
          bandwidth (GB/s) = 2 * memoryClockRate(kHz) * (busWidth bits / 8 bytes) / 1e6
        */
        double bandwidthGBs = 2.0 * (double)prop.memoryClockRate * (double)prop.memoryBusWidth / (8.0 * 1e6);
        printf("  Peak memory bandwidth (theoretical): %.2f GB/s\n", bandwidthGBs);

        printf("  GPU clock rate: %.2f MHz\n", prop.clockRate / 1000.0);

        int coresPerSM = ConvertSMVer2Cores(prop.major, prop.minor);
        int totalCores = (coresPerSM > 0) ? coresPerSM * prop.multiProcessorCount : 0;
        printf("  SMs: %d, CUDA cores/SM (estimate): %d, Total CUDA cores (estimate): %d\n",
               prop.multiProcessorCount, coresPerSM, totalCores);

        if (totalCores > 0) {
            /*
              Peak FP32 FLOPS (GFLOPS): total_cores * 2 FLOPs/cycle * clockRate(Hz) / 1e9
              Since prop.clockRate is in kHz, GFLOPS = total_cores * 2 * clockRate(kHz) / 1e6
            */
            double peakGFLOPS = (double)totalCores * 2.0 * (double)prop.clockRate / 1e6;
            printf("  Theoretical peak (FP32): %.2f GFLOPS (%.3f TFLOPS)\n", peakGFLOPS, peakGFLOPS / 1000.0);
        } else {
            printf("  Unable to estimate CUDA cores/SM for compute capability %d.%d\n", prop.major, prop.minor);
        }

        printf("\n");
    }

    return 0;
}
