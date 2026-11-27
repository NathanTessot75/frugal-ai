
#include <stdlib.h>
#include <stdio.h>
#include <cblas.h>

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



// v1: naive triple loop, accumulate directly in C
void matmul_v1(const float *A, const float *B, float *C, int M, int N, int K)
{
	int i, j, k;

	for (j = 0; j < N; j++)          
		for (i = 0; i < M; i++)      
		{
			C[j*M + i] = 0.0f;
			for (k = 0; k < K; k++)
				C[j*M + i] += A[k*M + i] * B[j*K + k];
		}
}


// v2: same loops, but accumulate in a local variable
void matmul_v2(const float *A, const float *B, float *C, int M, int N, int K)
{
	int i, j, k;
	float acc;

	for (j = 0; j < N; j++)
		for (i = 0; i < M; i++)
		{
			acc = 0.0f;
			for (k = 0; k < K; k++)
				acc += A[k*M + i] * B[j*K + k];
			C[j*M + i] = acc;
		}
}


// v3: transpose A first 
void matmul_v3(const float *A, const float *B, float *C, int M, int N, int K)
{
	int i, j, k;
	float acc;
	float *At = (float*) malloc((size_t)M*K*sizeof(float));

	for (k = 0; k < K; k++)
		for (i = 0; i < M; i++)
			At[i*K + k] = A[k*M + i];

	for (j = 0; j < N; j++)
		for (i = 0; i < M; i++)
		{
			acc = 0.0f;
			for (k = 0; k < K; k++)
				acc += At[i*K + k] * B[j*K + k];
			C[j*M + i] = acc;
		}

	free(At);
}


int main(int argc, char *argv[])
{
	size_t i;

	int l_size, M, N, K, version = 1;
	float *A, *B, *C, *C_blas;

	// Usage: ./matmul [size] [version]   e.g. ./matmul 1920 3
	if (argc >= 2)
		l_size = atoi(argv[1]);
	else
		l_size = 512;
	if (argc >= 3)
		version = atoi(argv[2]);

	M = l_size; N = l_size; K = l_size;

	create_matrices(&A, &B, &C, &C_blas, M, N, K);

	init_timing(&timer);

	matmul_blas(A,B,C_blas,M,N,K);

	printf("Regular sgemm time: %f s\n", elapsed_time(timer));

	init_timing(&timer);

	switch (version)
	{
		case 1: matmul_v1(A,B,C,M,N,K); break;
		case 2: matmul_v2(A,B,C,M,N,K); break;
		case 3: matmul_v3(A,B,C,M,N,K); break;
		default:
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
