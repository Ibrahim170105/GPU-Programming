
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <cuda_runtime.h>

#include "hpc.h"



typedef struct 
{
    int width;   
    int height; 
    int maxcol;  
    unsigned char *r, *g, *b; 
} PPM_image;

void read_ppm( FILE *f, PPM_image* img )
{
    char buf[1024];
    const size_t BUFSIZE = sizeof(buf);
    char *s;
    int nread;

    assert(f != NULL);
    assert(img != NULL);

    s = fgets(buf, BUFSIZE, f);
    if (0 != strcmp(s, "P6\n")) 
    {
        fprintf(stderr, "FATAL: wrong file type %s\n", buf);
        exit(EXIT_FAILURE);
    }
  
    do 
    {
        s = fgets(buf, BUFSIZE, f);
    } 
    while (s[0] == '#');

    sscanf(s, "%d %d", &(img->width), &(img->height));
    s = fgets(buf, BUFSIZE, f);
    sscanf(s, "%d", &(img->maxcol));

    if ( img->maxcol > 255 ) 
    {
        fprintf(stderr, "FATAL: maxcol=%d > 255\n", img->maxcol);
        exit(EXIT_FAILURE);
    }

    img->r = (unsigned char*)malloc((img->width)*(img->height));
    assert(img->r != NULL);
    img->g = (unsigned char*)malloc((img->width)*(img->height));
    assert(img->g != NULL);
    img->b = (unsigned char*)malloc((img->width)*(img->height));
    assert(img->b != NULL);

    for (int k=0; k<(img->width)*(img->height); k++) 
    {
        nread = fscanf(f, "%c%c%c", img->r + k, img->g + k, img->b + k);

        if (nread != 3) 
        {
            fprintf(stderr, "FATAL: error reading pixel data\n");
            exit(EXIT_FAILURE);
        }
    }
}


void write_ppm( FILE *f, const PPM_image* img, const char *comment )
{
    assert(f != NULL);
    assert(img != NULL);

    fprintf(f, "P6\n");
    fprintf(f, "# %s\n", comment != NULL ? comment : "");
    fprintf(f, "%d %d\n", img->width, img->height);
    fprintf(f, "%d\n", img->maxcol);

    for (int k=0; k<(img->width)*(img->height); k++) 
    {
        fprintf(f, "%c%c%c", img->r[k], img->g[k], img->b[k]);
    }
}


void free_ppm( PPM_image* img )
{
    assert(img != NULL);
    free(img->r);
    free(img->g);
    free(img->b);
    img->r = img->g = img->b = NULL; 
    img->width = img->height = img->maxcol = -1;
}

__device__ void compare_and_swap( unsigned char *a, unsigned char *b )
{
    if (*a > *b ) 
    {
        unsigned char tmp = *a;
        *a = *b;
        *b = tmp;
    }
}

unsigned char *PTR(unsigned char *bmap, int width, int i, int j)
{
    return (bmap + i*width + j);
}

__device__ unsigned char median_of_five( unsigned char v[5] )
{
    
    compare_and_swap( v+3, v+4 );
    compare_and_swap( v+2, v+3 );
    compare_and_swap( v+1, v+2 );
    compare_and_swap( v  , v+1 );
    compare_and_swap( v+3, v+4 );
    compare_and_swap( v+2, v+3 );
    compare_and_swap( v+1, v+2 );
    compare_and_swap( v+3, v+4 );
    compare_and_swap( v+2, v+3 );
    return v[2];
}


#define BLKDIM 32

__global__ void denoise_kernel(unsigned char *in,unsigned char *out,int width, int height)
                                                                           
{
    __shared__ unsigned char tile[BLKDIM+2][BLKDIM+2];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int j = blockIdx.x * BLKDIM + tx;
    int i = blockIdx.y * BLKDIM + ty;

    int local_x = tx + 1;
    int local_y = ty + 1;

    if(i < height && j < width)
        tile[local_y][local_x] = in[i*width + j];

    if(tx==0 && j>0)
        tile[local_y][0] = in[i*width + j-1];

    if(tx==BLKDIM-1 && j<width-1)
        tile[local_y][BLKDIM+1] = in[i*width + j+1];

    if(ty==0 && i>0)
        tile[0][local_x] = in[(i-1)*width + j];

    if(ty==BLKDIM-1 && i<height-1)
        tile[BLKDIM+1][local_x] = in[(i+1)*width + j];

    __syncthreads();

    if (i >= 1 && i < height-1 && j >= 1 && j < width-1)
    {
        unsigned char v[5];

        v[0] = tile[local_y][local_x];
        v[1] = tile[local_y][local_x-1];
        v[2] = tile[local_y][local_x+1];
        v[3] = tile[local_y-1][local_x];
        v[4] = tile[local_y+1][local_x];

        out[i*width + j] = median_of_five(v);
    }
}


int main( void )
{
    PPM_image img;
    read_ppm(stdin, &img);

    int size = img.width * img.height * sizeof(unsigned char);

    unsigned char *d_r, *d_g, *d_b;
    unsigned char *d_r_out, *d_g_out, *d_b_out;

    cudaMalloc(&d_r, size);
    cudaMalloc(&d_g, size);
    cudaMalloc(&d_b, size);

    cudaMalloc(&d_r_out, size);
    cudaMalloc(&d_g_out, size);
    cudaMalloc(&d_b_out, size);


    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    cudaMemcpy(d_r, img.r, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, img.g, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, img.b, size, cudaMemcpyHostToDevice);

    cudaMemcpy(d_r_out, d_r, size, cudaMemcpyDeviceToDevice);
    cudaMemcpy(d_g_out, d_g, size, cudaMemcpyDeviceToDevice);
    cudaMemcpy(d_b_out, d_b, size, cudaMemcpyDeviceToDevice);

    dim3 block(BLKDIM, BLKDIM);
    dim3 grid((img.width + BLKDIM - 1)/BLKDIM,  (img.height + BLKDIM - 1)/BLKDIM);
         

    denoise_kernel<<<grid,block>>>(d_r, d_r_out, img.width, img.height);
    denoise_kernel<<<grid,block>>>(d_g, d_g_out, img.width, img.height);
    denoise_kernel<<<grid,block>>>(d_b, d_b_out, img.width, img.height);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        printf("CUDA error: %s\n", cudaGetErrorString(err));

    cudaDeviceSynchronize();

    cudaMemcpy(img.r, d_r_out, size, cudaMemcpyDeviceToHost);
    cudaMemcpy(img.g, d_g_out, size, cudaMemcpyDeviceToHost);
    cudaMemcpy(img.b, d_b_out, size, cudaMemcpyDeviceToHost);
    
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float gpu_time;
    cudaEventElapsedTime(&gpu_time, start, stop);
    fprintf(stderr, "Execution time on GPU: %.3f ms\n", gpu_time);

    cudaFree(d_r);
    cudaFree(d_g);
    cudaFree(d_b);

    cudaFree(d_r_out);
    cudaFree(d_g_out);
    cudaFree(d_b_out);

    write_ppm(stdout, &img, "produced by cuda-denoise.cu");
    free_ppm(&img);
    return EXIT_SUCCESS;
}
