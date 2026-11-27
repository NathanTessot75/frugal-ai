
#include <stdlib.h>
#include <stdio.h>
#include <cblas.h>
#include <tgmath.h>

#include <sys/time.h>

struct timeval timer;

void init_timing(struct timeval* tstart)
{
	gettimeofday(tstart, NULL);
}

float elapsed_time(struct timeval tstart)
{
	struct timeval tmp;
	long long diff;
	gettimeofday(&tmp, NULL);
	diff = tmp.tv_usec - tstart.tv_usec;
	diff += (tmp.tv_sec - tstart.tv_sec) * 1000000;
	return ((float)diff*1.0e-6);
}


void create_matrices(float** A, float** B, float** C, float** C_blas, int M, int N, int K)
{
    size_t i;

    *A = (float*) calloc(M*K,sizeof(float));
    *B = (float*) calloc(K*N,sizeof(float));
    *C = (float*) calloc(M*N,sizeof(float));
    *C_blas = (float*) calloc(M*N,sizeof(float));

    for(i = 0; i < M*K; i++)
        (*A)[i] = ((float)rand()/RAND_MAX-0.5)*0.1;

    for(i = 0; i < K*N; i++)
        (*B)[i] = ((float)rand()/RAND_MAX-0.5)*0.1;
}



void matmul_blas(const float* A, const float* B, float* C, int M, int N, int K)
{
	float alpha = 1.0f, beta = 0.0f;

	cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
		M, N, K, alpha, A, M, B, K, beta, C, M);
}


//v3 + manual vectorization through memory aligned SIMD operations
//Note, require C11 ISO, not compatible with C99 while auto vectorization is compatible

// Define a memory aligned vector type of 32 Bytes -> 8 float of 4 bytes (32 bits) each
typedef float vec __attribute__ (( vector_size(32) ));

void matmul_v4(const float *A, const float *B, float *C, int M, int N, int K)
{
	int i, j, k, l;
	int nK = K / 8;
	vec *a, *b, acc;
	float sum;

	if(K % 8 != 0)
	{
		printf("Error, mismatch between matrix size and kernel size");
		exit(EXIT_FAILURE);
	}

	//1° Create the vectorized versions of A (transposed) and B
	a = (vec*) aligned_alloc(sizeof(vec), (size_t)M*nK*sizeof(vec));
	b = (vec*) aligned_alloc(sizeof(vec), (size_t)N*nK*sizeof(vec));

	//2° Fill them: row i of A -> nK vectors, column j of B -> nK vectors
	for (k = 0; k < K; k++)
		for (i = 0; i < M; i++)
			a[i*nK + k/8][k%8] = A[k*M + i];      // A(i,k), transposed while filling

	for (j = 0; j < N; j++)
		for (k = 0; k < K; k++)
			b[j*nK + k/8][k%8] = B[j*K + k];      // B(k,j)

	//3° i,j loops with a vectorized accumulation over k
	// OpenMP (compile with -fopenmp): the i loop (rows of C) is shared between the threads
	for (j = 0; j < N; j++)
	{
	#pragma omp parallel for schedule(static) private(k, l, acc, sum)
		for (i = 0; i < M; i++)
		{
			acc = (vec){0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
			for (k = 0; k < nK; k++)
				acc += a[i*nK + k] * b[j*nK + k];    // 8 multiply-adds at once (FMA)

			sum = 0.0f;                              // sum the 8 partial results
			for (l = 0; l < 8; l++)
				sum += acc[l];
			C[j*M + i] = sum;
		}
	}

	free(a);
	free(b);
}



//Matmul using FMA operation on a sub-part of C and optimizing the cache usage
//No need for transposition in this version as most of the work is done in cache anyway

#define ker_w 6
#define ker_h 16

void kernel(const float *_a, const float *_b, float *_c, 
	int M, int N, int K, int i, int j, int k_start, int k_stop) 
{
	int k, b_m, b_n, l;
	float val;
	//declared in cache
	vec t[ker_h/8][ker_w] = {};

	//1° Loop over k that do the vectorized accumulate inside the kernel region using an implicit fma instruction
		// 1.1 Loop over ker_w
			
			// Broadcast the b[k] value into a beta vector
			
			// 1.2 Loop over the vectors in A (ker_h/8)
				// Fill an alpha vector with the content of the current vector of A
				// Accumulate alpha * beta into the current vector cell of t[][]. Doing so with vectors will implicitely call an FMA operation.


	//2° accumulate the result in the corresponding region of C
}


void matmul_v5(const float *A, const float *B, float *C, int M, int N, int K) 
{
	int i,j,k;
	
	if(M % ker_h != 0 || N % ker_w != 0)
	{
		printf("Error, mismatch between matrix size and kernel size");
		exit(EXIT_FAILURE);
	}

	//Simple loop over M and N kernel regions that call the kernel over the whole K dimension (k_start = 0, k_stop = K)

}



//V4 but with blocking decomposition to successively load sub parts of A and B
//into L2 and L1 cache for maximum reuse. Maximizing the achievable memory bandwith

void matmul_v6(const float *A, const float *B, float *C, int M, int N, int K) 
{
	int i,j,k;
	
	// Set the size of the blocks and order them by importance into the different cache levels
	// Keep in mind that we want l3 < l2 < l1 and ensure that each dimension is a multiple of the corresponding kernel size
	const int l3 = 64; //Number of rows from A
	const int l2 = 120; //Number of columns from B
	const int l1 = 240; //Number of columns from A
	
	if(M % ker_h != 0 || N % ker_w != 0 || l2 % ker_w != 0 || l3 % ker_h != 0)
	{
		printf("Error, mismatch between matrix size and kernel size");
		exit(EXIT_FAILURE);
	}

	//5-nested loop version that goes through the blocks in cache and then call the kernel on the sub regions in the current block
}




int main(int argc, char *argv[])
{
	size_t i;

	int l_size, M, N, K, version = 4;
	float *A, *B, *C, *C_blas;

	// Usage: ./matmul_vect [size] [version]   e.g. ./matmul_vect 1920 4
	if (argc >= 2)
		l_size = atoi(argv[1]);
	else
		l_size = 1920;
	if (argc >= 3)
		version = atoi(argv[2]);

	M = l_size; N = l_size; K = l_size;

	create_matrices(&A, &B, &C, &C_blas, M, N, K);

	init_timing(&timer);

	matmul_blas(A,B,C_blas,M,N,K);

	printf("Regular sgemm time: %f s\n", elapsed_time(timer));

	init_timing(&timer);

	if (version == 4)
		matmul_v4(A,B,C,M,N,K); //your custom matmul implementation
	else
	{
		printf("ERROR ! Unknown version %d\n", version);
		exit(EXIT_FAILURE);
	}

	printf("Custom sgemm time: %f s\n", elapsed_time(timer));

	//Verify the content of C against the OpenBLAS matmul
	for (i = 0; i < M*N; i++)
		if((C[i] - C_blas[i])*(C[i] - C_blas[i]) > 0.00001)
		{
			printf("ERROR ! MATRIX DIFF !\n");
			printf("i:%ld C:%f C_blas:%f\n", i, C[i], C_blas[i]);
			exit(EXIT_FAILURE);
		}
	exit(EXIT_SUCCESS);
}
