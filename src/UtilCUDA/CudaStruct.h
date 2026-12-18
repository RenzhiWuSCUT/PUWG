#pragma once
#include <vector>
//#include "..\PUWGManager.h"
#include <vector>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <set>
#include <tuple>
#include <algorithm>
#include "UtilData/DataGlobalConstants.hh"
constexpr double E_PI = 3.14159265358979323846;
#include "device_launch_parameters.h"
#include <iostream>
#include <string>
#include <sstream>
#include <vector>
#include <ctime>
#include <fstream>
#include <sstream>
#include <iostream>
#include <cstdlib>
#include <cassert>
#include <errno.h>
using namespace std;
using namespace PUWGManager;

typedef unsigned long long ull;
typedef unsigned int ui;

// CUDA 错误检查宏
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = call;                                               \
        if (err != cudaSuccess) {                                             \
            std::cerr << "CUDA error in " << __FILE__ << ":" << __LINE__      \
                      << " -> " << cudaGetErrorString(err) << std::endl;     \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)


// Helper function to allocate device memory and copy data from host to device for floating-point types
template <typename T>
void allocateAndCopy(T*& device_ptr, const vector<T>& host_vec, size_t size) {
	CUDA_CHECK(cudaMalloc((void**)&device_ptr, size * sizeof(T)));
	CUDA_CHECK(cudaMemcpy(device_ptr, host_vec.data(), size * sizeof(T), cudaMemcpyHostToDevice));
}

// Overload for single scalar values
template <typename T>
void copyScalarToDevice(T& device_var, const T& host_var) {
	device_var = host_var;
}

// Specialized function for copying the entire struct to the device
template <typename T>
void copyStructToDevice(T*& device_struct_ptr, const T& host_struct, size_t size) {
	CUDA_CHECK(cudaMalloc((void**)&device_struct_ptr, size));
	CUDA_CHECK(cudaMemcpy(device_struct_ptr, &host_struct, size, cudaMemcpyHostToDevice));
}

// Helper function to free device memory for floating-point and integer types
template <typename T>
void freeDeviceMemory(T*& device_ptr) {
	if (device_ptr != nullptr) {
		CUDA_CHECK(cudaFree(device_ptr));
		device_ptr = nullptr;
	}
}
