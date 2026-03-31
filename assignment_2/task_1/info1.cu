#include <iostream>
#include <cuda_runtime.h>

using namespace std;

int main()
{
    int devCount;
    cudaGetDeviceCount(&devCount);
    cout<<"Device count: "<<devCount<<endl;

    cudaDeviceProp devProp;
    
    for(unsigned int i = 0; i < devCount; i++) 
    {
        cudaGetDeviceProperties(&devProp, i);
        
        cout<<"\nMax threads per block: "<<devProp.maxThreadsPerBlock<<endl;
        cout<<"Number of SMs: "<<devProp.multiProcessorCount<<endl;
        cout<<"Clock rate: "<<devProp.clockRate<<endl;
        cout<<"Number of registers in an SM: "<<devProp.regsPerBlock<<endl;
        cout<<"Warp size: "<<devProp.warpSize<<endl;
        cout<<"Number of threads allowed in x direction: "<<devProp.maxThreadsDim[0]<<endl;
        cout<<"Number of threads allowed in y direction: "<<devProp.maxThreadsDim[1]<<endl;
        cout<<"Number of threads allowed in z direction: "<<devProp.maxThreadsDim[2]<<endl;
        cout<<"Number of blocks allowed in x direction: "<<devProp.maxGridSize[0]<<endl;
        cout<<"Number of blocks allowed in x direction: "<<devProp.maxGridSize[1]<<endl;
        cout<<"Number of blocks allowed in x direction: "<<devProp.maxGridSize[2]<<endl;
        cout<<"Number of blocks allowed on an SM: "<<devProp.maxBlocksPerMultiProcessor<<endl;
    }

    
    
}
