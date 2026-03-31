

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <cuda_runtime.h>
#include "hpc.h"
#include <string.h>

typedef struct {
    int width;   
    int height;  
    int maxgrey; 
    unsigned char *bmap; 
} PGM_image;

const unsigned char WHITE = 255;
const unsigned char BLACK = 0;


void init_pgm( PGM_image *img, int width, int height, unsigned char col )
{
    int i, j;

    assert(img != NULL);

    img->width = width;
    img->height = height;
    img->maxgrey = 255;
    img->bmap = (unsigned char*)malloc(width*height);
    assert(img->bmap != NULL);
    for (i=0; i<height; i++) {
        for (j=0; j<width; j++) {
            img->bmap[i*width + j] = col;
        }
    }
}


void read_pgm( FILE *f, PGM_image* img )
{
    char buf[1024];
    const size_t BUFSIZE = sizeof(buf);
    char *s;
    int nread;

    assert(f != NULL);
    assert(img != NULL);

    s = fgets(buf, BUFSIZE, f);
    if (0 != strcmp(s, "P5\n")) {
        fprintf(stderr, "Wrong file type %s\n", buf);
        exit(EXIT_FAILURE);
    }
   
    do {
        s = fgets(buf, BUFSIZE, f);
    } while (s[0] == '#');
    
    sscanf(s, "%d %d", &(img->width), &(img->height));
    
    s = fgets(buf, BUFSIZE, f);
    sscanf(s, "%d", &(img->maxgrey));
    if ( img->maxgrey > 255 ) {
        fprintf(stderr, "FATAL: maxgray=%d > 255\n", img->maxgrey);
        exit(EXIT_FAILURE);
    }
#if _XOPEN_SOURCE < 600
    img->bmap = (unsigned char*)malloc((img->width)*(img->height)*sizeof(unsigned char));
#else
   
    int ret = posix_memalign((void**)&(img->bmap), __BIGGEST_ALIGNMENT__, (img->width)*(img->height));
    assert( 0 == ret );
#endif
    assert(img->bmap != NULL);
    
    nread = fread(img->bmap, 1, (img->width)*(img->height), f);
    if ( (img->width)*(img->height) != nread ) {
        fprintf(stderr, "FATAL: error reading input: expecting %d bytes, got %d\n", (img->width)*(img->height), nread);
        exit(EXIT_FAILURE);
    }
}


void write_pgm( FILE *f, const PGM_image* img, const char *comment )
{
    assert(f != NULL);
    assert(img != NULL);

    fprintf(f, "P5\n");
    fprintf(f, "# %s\n", comment != NULL ? comment : "");
    fprintf(f, "%d %d\n", img->width, img->height);
    fprintf(f, "%d\n", img->maxgrey);
    fwrite(img->bmap, 1, (img->width)*(img->height), f);
}


void free_pgm( PGM_image *img )
{
    assert(img != NULL);
    free(img->bmap);
    img->bmap = NULL; 
    img->width = img->height = img->maxgrey = -1;
}

int IDX(int i, int j, int width)
{
    return (i*width + j);
}



// CUDA tiled kernel
__global__ void sobel_tiled(const unsigned char* in, unsigned char* out,int width, int height,int threshold)                         
{
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int j = blockIdx.x * blockDim.x + tx;
    int i = blockIdx.y * blockDim.y + ty;

    // Shared memory tile (16x16 + halo)
    __shared__ unsigned char tile[18][18];

    int local_i = ty + 1;
    int local_j = tx + 1;

    #define IDX(i,j) ((i)*width + (j))

    // Load center
    if (i < height && j < width)
        tile[local_i][local_j] = in[IDX(i,j)];
    else
        tile[local_i][local_j] = 0;

    // Halo loading
    if (tx == 0 && j > 0)
        tile[local_i][0] = in[IDX(i, j-1)];

    if (tx == blockDim.x-1 && j < width-1)
        tile[local_i][local_j+1] = in[IDX(i, j+1)];

    if (ty == 0 && i > 0)
        tile[0][local_j] = in[IDX(i-1, j)];

    if (ty == blockDim.y-1 && i < height-1)
        tile[local_i+1][local_j] = in[IDX(i+1, j)];

    // Corners
    if (tx==0 && ty==0 && i>0 && j>0)
        tile[0][0] = in[IDX(i-1,j-1)];

    if (tx==blockDim.x-1 && ty==0 && i>0 && j<width-1)
        tile[0][local_j+1] = in[IDX(i-1,j+1)];

    if (tx==0 && ty==blockDim.y-1 && i<height-1 && j>0)
        tile[local_i+1][0] = in[IDX(i+1,j-1)];

    if (tx==blockDim.x-1 && ty==blockDim.y-1 && i<height-1 && j<width-1)
        tile[local_i+1][local_j+1] = in[IDX(i+1,j+1)];

    __syncthreads();

    // Sobel computation
    if (i >= 1 && i < height-1 && j >= 1 && j < width-1)
    {
        int Gx =
            tile[local_i-1][local_j-1] - tile[local_i-1][local_j+1] +
            2*tile[local_i][local_j-1] - 2*tile[local_i][local_j+1] +
            tile[local_i+1][local_j-1] - tile[local_i+1][local_j+1];

        int Gy =
            tile[local_i-1][local_j-1] + 2*tile[local_i-1][local_j] + tile[local_i-1][local_j+1] -
            tile[local_i+1][local_j-1] - 2*tile[local_i+1][local_j] - tile[local_i+1][local_j+1];

        int magnitude = Gx*Gx + Gy*Gy;

        if (magnitude > threshold*threshold)
            out[IDX(i,j)] = 255;
        else
            out[IDX(i,j)] = 0;
    }
}


// GPU version of edge_detect (DROP-IN REPLACEMENT)
void edge_detect(const PGM_image* in, PGM_image* edges, int threshold)
{
    int width = in->width;
    int height = in->height;
    size_t size = width * height * sizeof(unsigned char);

    unsigned char *d_in, *d_out;

    // Allocate device memory
    cudaMalloc(&d_in, size);
    cudaMalloc(&d_out, size);
    //Recording the time including meemory transfers
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    // Copy input to device
    cudaMemcpy(d_in, in->bmap, size, cudaMemcpyHostToDevice);

    // Kernel launch config
    dim3 blockSize(16, 16);
    dim3 gridSize((width + 15)/16, (height + 15)/16);

    // Launch kernel
    sobel_tiled<<<gridSize, blockSize>>>(d_in, d_out, width, height, threshold);

    //Get error message in case of failure
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        printf("CUDA error: %s\n", cudaGetErrorString(err));

    // Wait for GPU to finish
    cudaDeviceSynchronize();

    // Copy result back
    cudaMemcpy(edges->bmap, d_out, size, cudaMemcpyDeviceToHost);

     cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float gpu_time;
    cudaEventElapsedTime(&gpu_time, start, stop);
    fprintf(stderr, "Execution time on GPU: %.3f ms\n", gpu_time);

    // Free memory
    cudaFree(d_in);
    cudaFree(d_out);
}

int main( int argc, char* argv[] )
{
    PGM_image bmap, out;
    int threshold = 70;

    if ( argc > 2 ) {
        fprintf(stderr, "Usage: %s [threshold] < in.pgm > out.pgm\n", argv[0]);
        return EXIT_FAILURE;
    }
    if ( argc > 1 ) {
        threshold = atoi(argv[1]);
    }
    read_pgm(stdin, &bmap);
    init_pgm(&out, bmap.width, bmap.height, WHITE);
    const double tstart = hpc_gettime();

    edge_detect(&bmap, &out, threshold);
    
    write_pgm(stdout, &out, "produced by opencl-edge-detect.c");
    free_pgm(&bmap);
    free_pgm(&out);
    return EXIT_SUCCESS;
}