// printT.h

#include "curand.h"
#include "curand_kernel.h"
#include "device_launch_parameters.h"
#include "UtilCUDA/geom_cuda.h"
#include "UtilData/DataGlobalConstants.hh"
#include "UtilSimple/simple.h"
#include "UtilData/DataGlobalConstants.hh"
using namespace DataGlobalConstants;
// printT.h
#ifndef PRINT_H
#define PRINT_H


// 定义一个设备函数用于打印指定名称的气候变量数组
__device__ void print_L(
	int iPixel,
	prec* array,
	int numHourSimNow,
	int totalPixels,
	const char* token  // 添加的数组名称标记
) {
	printf("%s: [", token);  // 显示数组名称
	for (int h = 0; h < numHourSimNow; h++) {
		int idx = h * totalPixels + iPixel;
		printf("%f", array[idx]);
		if (h < numHourSimNow - 1) {
			printf(", ");
		}
	}
	printf("]\n");
}

// 其他函数 diffusion_equation, dissipation_bougeault, length_bougeault 需要类似实现



#endif // PRINT_H
