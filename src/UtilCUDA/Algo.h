// Algo.h

#include "curand.h"
#include "curand_kernel.h"
#include "device_launch_parameters.h"
#include "UtilCUDA/geom_cuda.h"
#include "UtilData/DataGlobalConstants.hh"
#include "UtilSimple/simple.h"
#include "UtilData/DataGlobalConstants.hh"
using namespace DataGlobalConstants;
// Algo.h
#ifndef ALGO_H
#define ALGO_H


__device__ bool is_near_zero(prec value, prec epsilon = 1e-4) {
	return abs(value) < epsilon;
}

__device__ int decide_dayType(int julian) {
	// (1 = 工作日, 2 = 周六, 3 = 周日/其他)
	int julian_day_of_week = julian % 7;
	int dayType = 1;  // 默认为工作日
	if (julian_day_of_week == 0) {
		dayType = 3;  // 周日
	}
	else if (julian_day_of_week == 6) {
		dayType = 2;  // 周六
	}
	return dayType;
}


// 饱和压力函数
__device__ prec saturation_pressure(prec Tdb_) {
	// 转换为开尔文
	prec T = Tdb_ + 273.15;

	// 常数定义
	prec C8 = -5.8002206e3;
	prec C9 = 1.3914993;
	prec C10 = -4.8640239e-2;
	prec C11 = 4.1764768e-5;
	prec C12 = -1.4452093e-8;
	prec C13 = 6.5459673;

	// 计算饱和压力（Pa）
	prec Pws = exp((C8 / T) + C9 + (C10 * T) + (C11 * T * T) + (C12 * T * T * T) + (C13 * log(T)));
	return Pws / 1000.0; // 转换为 kPa
}

// 根据相对湿度、温度和压力计算比湿
__device__ prec hum_from_rhum_temp(prec RH, prec T, prec P) {
	// 转换为开尔文
	prec T_kelvin = T + 273.15;

	// 饱和蒸气压计算
	prec C8 = -5.8002206e3;
	prec C9 = 1.3914993;
	prec C10 = -4.8640239e-2;
	prec C11 = 4.1764768e-5;
	prec C12 = -1.4452093e-8;
	prec C13 = 6.5459673;

	prec PWS = exp((C8 / T_kelvin) + C9 + (C10 * T_kelvin) + (C11 * T_kelvin * T_kelvin) +
		(C12 * T_kelvin * T_kelvin * T_kelvin) + (C13 * log(T_kelvin)));
	prec PW = (RH * PWS) / 100.0; // 蒸气压

	return 0.62198 * PW / (P - PW);
}

// 定义一个结构体来存储 psychrometrics 函数的返回值
struct PsychrometricsResult {
	prec Tdb;   // Dry bulb temperature (°C)
	prec w;     // Humidity Ratio (kg H2O / kg dry air)
	prec phi;   // Relative Humidity (%)
	prec h;     // Enthalpy (J/kg dry air)
	prec Tdp;   // Dew Point Temperature (°C)
	prec v;     // Specific Volume (m³/kg dry air)
};


// 计算湿空气密度
__device__ prec moist_air_density(prec P, prec Tdb, prec H) {
	return P / (1000.0 * 0.287042 * (Tdb ) * (1.0 + 1.607858 * H));
}

// 焓湿学函数
__device__ PsychrometricsResult psychrometrics(prec Tdb_in, prec w_in, prec P) {
	// 常数定义
	const prec c_air = 1006.0;       // 空气定容比热容 [J/kg]
	const prec hlg = 2501000.0;      // 潜热 [J/kg]
	const prec cw = 1860.0;          // 水的定容比热容 [J/kg]
	prec P_kpa = P / 1000.0;         // 转换为 kPa

	prec Tdb = Tdb_in - 273.15;       // 转换为摄氏度
	prec w = w_in;

	// 相对湿度 phi 计算
	prec Pw = (w * P_kpa) / (0.621945 + w); // 水蒸气分压力
	prec Pws = saturation_pressure(Tdb);    // 饱和蒸气压
	prec phi = (Pw / Pws) * 100.0;          // 相对湿度 (%)

	// 焓 h 计算
	prec h = c_air * Tdb + w * (hlg + cw * Tdb); // [J/kg dry air]

	// 比容 v 计算
	prec v = 0.287042 * (Tdb + 273.15) * (1.0 + 1.607858 * w) / P_kpa; // [m³/kg dry air]

	// 露点温度 Tdp 计算
	prec alpha = log(Pw);
	prec Tdp = 6.54 + 14.526 * alpha + 0.7389 * alpha * alpha +
		0.09486 * alpha * alpha * alpha +
		pow(Pw, 0.1984) * 0.4569; // 有效范围 0°C 到 93°C

	PsychrometricsResult result;
	result.Tdb = Tdb;
	result.w = w;
	result.phi = phi;
	result.h = h;
	result.Tdp = Tdp;
	result.v = v;

	return result;
}

// 计算饱和湿度
__device__ prec qsat(prec temp, prec pres) {
	prec cWaterLiquid = 4.218e3;                // Specific heat of liquid water [J/kg·K]
	prec cWaterVapor = 1846.1;                  // Specific heat of water vapor [J/kg·K]
	prec constGasVapor = 461.5;                 // Gas constant for water vapor [J/(kg·K)]
	prec triplePointLatentHeat = 2.5008e6;      // Latent heat at triple point [J/kg]
	prec triplePointTemperature = 273.16;       // Triple point temperature [K]
	prec triplePointSaturatedVaporPress = 611.14; // Saturated vapor pressure at triple point [Pa]
	prec constGasDryAir = 287.0;                // Gas constant for dry air [J/(kg·K)]

	prec gamw = (cWaterLiquid - cWaterVapor) / constGasVapor;
	prec betaw = (triplePointLatentHeat / constGasVapor) + (gamw * triplePointTemperature);
	prec alpw = log(triplePointSaturatedVaporPress) + (betaw / triplePointTemperature) +
		(gamw * log(triplePointTemperature));

	// 饱和蒸气压
	prec foes = exp(alpw - (betaw / temp) - (gamw * log(temp)));

	prec work1 = foes / pres;
	prec work2 = constGasDryAir / constGasVapor;

	// 饱和湿度
	prec qsat_value = work2 * work1 / (1.0 + ((work2 - 1.0) * work1));

	return qsat_value;
}

// 示例 CUDA 内核，展示如何使用上述函数
__global__ void computePsychrometrics(prec* Tdb_in, prec* w_in, prec* P,
	PsychrometricsResult* results, int N) {
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < N) {
		results[idx] = psychrometrics(Tdb_in[idx], w_in[idx], P[idx]);
	}
}

// 示例 CUDA 内核，展示如何使用 qsat 函数
__global__ void computeQsat(prec* temp, prec* pres, prec* qsat_out, int N) {
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < N) {
		qsat_out[idx] = qsat(temp[idx], pres[idx]);
	}
}

__device__ void nightforc(
	prec* ublTempdx,      // 输入和输出
	prec h_UBL,
	prec paralLength,
	prec charLength,
	prec Csurf,
	int indexHeightLayerUnstable_RS,
	const prec* windProfileL_RS,
	const prec* tempProfileL_RS,
	const prec* dHeightLayerL_RS,
	prec* ublTemp        // 输出
) {
	prec dt = numSecondOneStep;
	// Night forcing (RSM.nzfor = number of layers of forcing)
	// Average potential temperature & wind speed of the profile
	prec intAdv1 = 0.0;
	for (int iz = 0; iz < indexHeightLayerUnstable_RS; iz++) {
		intAdv1 += windProfileL_RS[iz] * tempProfileL_RS[iz] * dHeightLayerL_RS[iz];
	}

	prec advCoef1 = 1.4 * dt / paralLength / h_UBL * intAdv1;

	prec intAdv2 = 0.0;
	for (int iz = 0; iz < indexHeightLayerUnstable_RS; iz++) {
		intAdv2 += windProfileL_RS[iz] * dHeightLayerL_RS[iz];
	}

	prec advCoef2 = 1.4 * dt / paralLength / h_UBL * intAdv2;

	ublTempdx[0] = (Csurf + advCoef1 + ublTempdx[0]) / (1.0 + advCoef2);
	prec ublTempSum = ublTempdx[0];

	int loop_count = static_cast<int>(charLength / paralLength);
	for (int r = 0; r < loop_count - 1; r++) {
		int i = 1 + r;
		prec eqTemp = ublTempdx[i - 1];
		ublTempdx[i] = (Csurf + advCoef2 * eqTemp + ublTempdx[i]) / (1.0 + advCoef2);
		ublTempSum += ublTempdx[i];
	}

	*ublTemp = ublTempSum / (charLength / paralLength);


}



__device__ void thomas(
	int nz,
	prec A[][3],
	prec C[],
	prec* X
) {
	// 临时数组，用于存储修改后的主对角线和右侧向量
	prec* c_prime = new prec[nz];
	prec* d_prime = new prec[nz];

	// 检查内存分配是否成功
	if (c_prime == nullptr || d_prime == nullptr) {
		// 处理内存分配失败的情况
		// 可以选择返回错误代码或设置X为0
		for (int i = 0; i < nz; i++) {
			X[i] = 0.0;
		}
		return;
	}

	// 第一个元素的修改
	if (A[0][1] == 0.0) {
		// 避免除以零
		c_prime[0] = 0.0;
	}
	else {
		c_prime[0] = A[0][2] / A[0][1];
	}
	if (A[0][1] == 0.0) {
		d_prime[0] = 0.0; // 或者根据需求处理
	}
	else {
		d_prime[0] = C[0] / A[0][1];
	}

	// 前向消去
	for (int i = 1; i < nz; i++) {
		prec denom = A[i][1] - A[i][0] * c_prime[i - 1];
		if (denom == 0.0) {
			// 处理除以零的情况
			c_prime[i] = 0.0;
			d_prime[i] = 0.0;
		}
		else {
			c_prime[i] = A[i][2] / denom;
			d_prime[i] = (C[i] - A[i][0] * d_prime[i - 1]) / denom;
		}
	}

	// 后向替代
	X[nz - 1] = d_prime[nz - 1];
	for (int i = nz - 2; i >= 0; i--) {
		X[i] = d_prime[i] - c_prime[i] * X[i + 1];
	}

	// 释放临时数组
	delete[] c_prime;
	delete[] d_prime;
}


// Conduction 设备函数（如上所述）
__device__ void Conduction(int num_nonzero,prec q_ext, int boundCond_1q2T,
	prec T_inner, prec q_inner, prec layerTempL[MAX_LAYER_MAT],
	prec layerVolHeatL[MAX_LAYER_MAT], prec layerThermalCondL[MAX_LAYER_MAT],
	prec layer_thicknessL[MAX_LAYER_MAT], prec zx[MAX_LAYER_MAT]) {
	prec fimp = 0.5;
	prec fexp = 0.5;
	int num = min(num_nonzero, MAX_LAYER_MAT);

	prec pairwiseThermalConductivityL[MAX_LAYER_MAT] = { 0.0 };
	prec layerHeatCapacityPerAreaL[MAX_LAYER_MAT] = { 0.0 };
	prec za[MAX_LAYER_MAT][3] = { 0.0 };
	prec zy[MAX_LAYER_MAT] = { 0.0 };

	if (num > 0) {
		layerHeatCapacityPerAreaL[0] = layerVolHeatL[0] * layer_thicknessL[0];
	}
	for (int j = 1; j < num; j++) {
		pairwiseThermalConductivityL[j] = 2.0 / (layer_thicknessL[j - 1] / layerThermalCondL[j - 1] +
			layer_thicknessL[j] / layerThermalCondL[j]);
		layerHeatCapacityPerAreaL[j] = layerVolHeatL[j] * layer_thicknessL[j];
	}

	za[0][0] = 0.0;
	if (num > 1) {
		za[0][1] = layerHeatCapacityPerAreaL[0] / numSecondOneStep + fimp * pairwiseThermalConductivityL[1];
		za[0][2] = -fimp * pairwiseThermalConductivityL[1];
		zy[0] = (layerHeatCapacityPerAreaL[0] / numSecondOneStep * layerTempL[0] -
			fexp * pairwiseThermalConductivityL[1] * (layerTempL[0] - layerTempL[1]) + q_ext);
	}
	else {
		za[0][1] = layerHeatCapacityPerAreaL[0] / numSecondOneStep;
		za[0][2] = 0.0;
		zy[0] = layerHeatCapacityPerAreaL[0] / numSecondOneStep * layerTempL[0] + q_ext;
	}

	for (int j = 1; j < num - 1; j++) {
		za[j][0] = fimp * (-pairwiseThermalConductivityL[j]);
		za[j][1] = (layerHeatCapacityPerAreaL[j] / numSecondOneStep +
			fimp * (pairwiseThermalConductivityL[j] + pairwiseThermalConductivityL[j + 1]));
		za[j][2] = fimp * (-pairwiseThermalConductivityL[j + 1]);
		zy[j] = (layerHeatCapacityPerAreaL[j] / numSecondOneStep * layerTempL[j] +
			fexp * (pairwiseThermalConductivityL[j] * layerTempL[j - 1] -
				pairwiseThermalConductivityL[j] * layerTempL[j] -
				pairwiseThermalConductivityL[j + 1] * layerTempL[j] +
				pairwiseThermalConductivityL[j + 1] * layerTempL[j + 1]));
	}

	if (abs(boundCond_1q2T - 1.0) < 1e-6 && num > 0) {
		za[num - 1][0] = fimp * (-pairwiseThermalConductivityL[num - 1]);
		za[num - 1][1] = layerHeatCapacityPerAreaL[num - 1] / numSecondOneStep +
			fimp * pairwiseThermalConductivityL[num - 1];
		za[num - 1][2] = 0.0;
		if (num > 1) {
			zy[num - 1] = (layerHeatCapacityPerAreaL[num - 1] / numSecondOneStep * layerTempL[num - 1] +
				fexp * pairwiseThermalConductivityL[num - 1] *
				(layerTempL[num - 2] - layerTempL[num - 1]) + q_inner);
		}
		else {
			zy[num - 1] = layerHeatCapacityPerAreaL[num - 1] / numSecondOneStep * layerTempL[num - 1] + q_inner;
		}
	}
	else if (abs(boundCond_1q2T - 2.0) < 1e-6 && num > 0) {
		za[num - 1][0] = 0.0;
		za[num - 1][1] = 1.0;
		za[num - 1][2] = 0.0;
		zy[num - 1] = T_inner;
	}
	else {
		for (int j = 0; j < num; j++) {
			zx[j] = layerTempL[j];
		}
		return;
	}

	for (int i = 1; i < num; i++) {
		prec m = za[i][0] / za[i - 1][1];
		za[i][1] = za[i][1] - m * za[i - 1][2];
		zy[i] = zy[i] - m * zy[i - 1];
	}

	zx[num - 1] = zy[num - 1] / za[num - 1][1];
	for (int k = 0; k < num - 1; k++) {
		int i = num - 2 - k;
		zx[i] = (zy[i] - za[i][2] * zx[i + 1]) / za[i][1];
	}

	for (int j = num; j < MAX_LAYER_MAT; j++) {
		zx[j] = 0.0;
	}
}

// 示例：简化的 diffusion_equation 实现
__device__ void diffusion_equation(
	int nz,
	prec* tempProfileL,
	const prec* densityProfileCenterL,
	const prec* densityProfileSideL,
	const prec* coefDiffusionL,
	const prec* dz
) {
	// 初始化系数矩阵和常数向量
	prec A[NUM_MESO_PROFILE][3] = { 0 };
	prec C[NUM_MESO_PROFILE] = { 0 };
	prec X[NUM_MESO_PROFILE] = { 0 };

	// 计算 coefD_z
	prec coefD_z[NUM_MESO_PROFILE + 1] = { 0 };
	coefD_z[0] = densityProfileSideL[0] * coefDiffusionL[0] / dz[0];
	for (int iz = 1; iz < nz; iz++) {
		coefD_z[iz] = 2.0 * densityProfileSideL[iz] * coefDiffusionL[iz] / (dz[iz] + dz[iz - 1]);
	}
	coefD_z[nz] = densityProfileSideL[nz] * coefDiffusionL[nz] / dz[nz];

	// 设置边界条件
	A[0][0] = 0.0;
	A[0][1] = 1.0;
	A[0][2] = 0.0;
	C[0] = tempProfileL[0];

	// 填充系数矩阵和常数向量
	for (int iz = 1; iz < nz - 1; iz++) {
		prec dzv = dz[iz];
		A[iz][0] = -coefD_z[iz] * numSecondOneStep / dzv / densityProfileCenterL[iz];
		A[iz][1] = 1.0 + numSecondOneStep * (coefD_z[iz] + coefD_z[iz + 1]) / dzv / densityProfileCenterL[iz];
		A[iz][2] = -coefD_z[iz + 1] * numSecondOneStep / dzv / densityProfileCenterL[iz];
		C[iz] = tempProfileL[iz];
	}

	// 设置下边界条件
	A[nz - 1][0] = -1.0;
	A[nz - 1][1] = 1.0;
	A[nz - 1][2] = 0.0;
	C[nz - 1] = 0.0;

	// 求解线性方程组
	thomas(nz, A, C, X);

	// 更新温度剖面
	for (int iz = 0; iz < nz; iz++) {
		tempProfileL[iz] = X[iz];
	}
}

// 设备函数：计算压力分布
__device__ void dissipation_bougeault(
	int indexHeightLayerRef,
	const prec* heightLayerL,
	const prec* dHeightLayerL,
	const prec* ETurbKinetic,
	const prec* tempProfileL,
	prec* lengthScaleUpward,
	prec* lengthScaleDownward
) {
	prec epsilon = 1e-6;
	prec g = _gravity;

	for (int iz = 0; iz < indexHeightLayerRef; iz++) {
		prec workBuoyancy = 0.0;
		// 确保访问 heightLayerL[indexHeightLayerRef] 不会越界，假设 heightLayerL 的长度至少为 indexHeightLayerRef + 1
		lengthScaleUpward[iz] = heightLayerL[indexHeightLayerRef] - heightLayerL[iz] - (dHeightLayerL[iz] / 2.0);
		prec heightCumulative = 0.0;
		prec workBuoyancyPrev = 0.0;
		prec beta = g / tempProfileL[iz];

		// 上边界计算
		for (int izz = iz; izz < indexHeightLayerRef - 1; izz++) {
			prec dzt = (dHeightLayerL[izz + 1] + dHeightLayerL[izz]) / 2.0;
			workBuoyancy -= beta * tempProfileL[iz] * dzt;
			workBuoyancy += beta * (tempProfileL[izz + 1] + tempProfileL[izz]) / 2.0 * dzt;
			heightCumulative += dzt;

			bool chkzero = is_near_zero(ETurbKinetic[iz] - workBuoyancyPrev, epsilon);
			if ((ETurbKinetic[iz] < workBuoyancy) && ((ETurbKinetic[iz] > workBuoyancyPrev) || chkzero)) {
				prec layerTempGradient = (tempProfileL[izz + 1] - tempProfileL[izz]) / dzt;
				prec deltaHeightForKE = 0.0;
				if (!is_near_zero(layerTempGradient, epsilon)) {
					prec discriminant = pow(beta * (tempProfileL[izz] - tempProfileL[iz]), 2.0) +
						2.0 * layerTempGradient * beta * (ETurbKinetic[iz] - workBuoyancyPrev);
					discriminant = max(0.0, discriminant); // 确保非负
					prec t1 = sqrt(discriminant);
					deltaHeightForKE = (-beta * (tempProfileL[izz] - tempProfileL[iz]) + t1) / (layerTempGradient * beta);
				}
				else {
					deltaHeightForKE = (ETurbKinetic[iz] - workBuoyancyPrev) / (beta * (tempProfileL[izz] - tempProfileL[iz]));
				}
				lengthScaleUpward[iz] = max(1.0, heightCumulative - dzt + deltaHeightForKE);
			}
			workBuoyancyPrev = workBuoyancy;
		}

		// 下边界计算
		prec workBuoyancyDownward = 0.0;
		prec workBuoyancyDownwardPrev = 0.0;
		lengthScaleDownward[iz] = heightLayerL[iz] + dHeightLayerL[iz] / 2.0;
		heightCumulative = 0.0;

		// 修正后的下边界循环：从 iz 递减到 1，确保 izz - 1 >= 0
		for (int izz = iz; izz > 0; izz--) {
			prec dzt = (dHeightLayerL[izz - 1] + dHeightLayerL[izz]) / 2.0;
			workBuoyancyDownward += beta * tempProfileL[iz] * dzt;
			workBuoyancyDownward -= beta * (tempProfileL[izz - 1] + tempProfileL[izz]) / 2.0 * dzt;
			heightCumulative += dzt;

			bool chkzero = is_near_zero(ETurbKinetic[iz] - workBuoyancyDownwardPrev, epsilon);
			if ((ETurbKinetic[iz] < workBuoyancyDownward) && ((ETurbKinetic[iz] > workBuoyancyDownwardPrev) || chkzero)) {
				prec layerTempGradient = (tempProfileL[izz] - tempProfileL[izz - 1]) / dzt;
				prec deltaHeightForKE = 0.0;
				if (!is_near_zero(layerTempGradient, epsilon)) {
					prec discriminant = pow(beta * (tempProfileL[izz] - tempProfileL[iz]), 2.0) +
						2.0 * layerTempGradient * beta * (ETurbKinetic[iz] - workBuoyancyDownwardPrev);
					discriminant = max(0.0, discriminant); // 确保非负
					prec t1 = sqrt(discriminant);
					deltaHeightForKE = (beta * (tempProfileL[izz] - tempProfileL[iz]) + t1) / (layerTempGradient * beta);
				}
				else {
					deltaHeightForKE = (ETurbKinetic[iz] - workBuoyancyDownwardPrev) / (beta * (tempProfileL[izz] - tempProfileL[iz]));
				}
				lengthScaleDownward[iz] = max(1.0, heightCumulative - dzt + deltaHeightForKE);
			}
			workBuoyancyDownwardPrev = workBuoyancyDownward;
		}
	}
}

__device__ void length_bougeault(
	int nz,
	prec* lengthScaleDownward,
	prec* lengthScaleUp,
	const prec* z,
	prec* lengthScaleSquare_out,
	prec* lengthScaleMin_out
) {
	prec dlg[NUM_MESO_PROFILE] = { 0.0 };
	prec lengthScaleSquare[NUM_MESO_PROFILE] = { 0.0 };
	prec lengthScaleMin[NUM_MESO_PROFILE] = { 0.0 };

	for (int iz = 0; iz < nz; iz++) {
		dlg[iz] = (z[iz] + z[iz + 1]) / 2.0;
	}

	for (int iz = 0; iz < nz; iz++) {
		lengthScaleDownward[iz] = min(lengthScaleDownward[iz], dlg[iz]);
		lengthScaleSquare_out[iz] = sqrt(lengthScaleUp[iz] * lengthScaleDownward[iz]);
		lengthScaleMin_out[iz] = min(lengthScaleUp[iz], lengthScaleDownward[iz]);
	}
}

__device__ void diffusion_coefficient(
	prec rho,
	const prec* heightLayerL,
	const prec* dHeightLayerL,
	prec lengthRoughness,
	prec lengthDisplacement,
	prec tempRur,
	prec heatRur,
	int indexHeightLayerRef,
	prec uref,
	prec d_Forced_u_friction,
	prec windStationHeight,
	const prec* tempProfileL, // 修改为接受数组
	prec urbanBoundaryHeightStable,
	prec* coefThermalDiffusion,
	prec* vAirFriction
) {
	// 初始化固定长度的数组
	prec coefThermalDiffusion_local[NUM_MESO_PROFILE] = { 0.0 };
	prec vAir[NUM_MESO_PROFILE] = { 0.0 };
	prec ETurbKinetic[NUM_MESO_PROFILE] = { 0.0 };
	//uref = 4.0;
	// 计算摩擦速度（Friction velocity），使用 Louis 1979 方法
	//*vAirFriction = _constVonKarman * uref / log((10.0 - lengthDisplacement) / lengthRoughness) ;
	*vAirFriction = _constVonKarman * uref / log((windStationHeight - lengthDisplacement) / lengthRoughness) ;
	*vAirFriction = d_Forced_u_friction;
	//printf("d_Forced_u_friction = %f\n", d_Forced_u_friction); // d整形，f浮点
	// 莫宁-奥布霍夫长度
	prec lengthMoninObukhov = max(
		-rho * _cAir * pow(*vAirFriction, 3) * tempRur / (_constVonKarman * _gravity * heatRur),
		-50.0
	);

	if (heatRur > 1e-2) {
		// 不稳定条件下
		// 对流速度尺度
		prec wstar = pow(
			(_gravity * heatRur * urbanBoundaryHeightStable) / (rho * _cAir * tempRur),
			1.0 / 3.0
		);
		// 风速剖面函数
		prec phi_m = pow(
			(1.0 - 8.0 * 0.1 * urbanBoundaryHeightStable / lengthMoninObukhov),
			-1.0 / 3.0
		);

		for (int iz = 0; iz < indexHeightLayerRef; iz++) {
			// 混合层速度尺度
			vAir[iz] = pow(
				pow(*vAirFriction, 3) + phi_m * _constVonKarman * pow(wstar, 3) * heightLayerL[iz] / urbanBoundaryHeightStable,
				1.0 / 3.0
			);

			// 湍流动能近似
			ETurbKinetic[iz] = max(pow(vAir[iz], 2.0), 0.01);
		}
	}
	else {
		// 稳定和中性条件下
		for (int iz = 0; iz < indexHeightLayerRef; iz++) {
			// 湍流动能近似
			ETurbKinetic[iz] = max(pow(*vAirFriction, 2.0), 0.01);
		}
	}

	// 尺度长度（l_up, l_down, l_k, l_eps）
	prec lengthScaleUpward[NUM_MESO_PROFILE] = { 0.0 };
	prec lengthScaleDownward[NUM_MESO_PROFILE] = { 0.0 };
	dissipation_bougeault(indexHeightLayerRef, heightLayerL,  dHeightLayerL, ETurbKinetic,  tempProfileL, lengthScaleUpward, lengthScaleDownward); // 传递 tempProfileL 作为数组

	// 计算长度尺度
	prec lengthScaleSquare[NUM_MESO_PROFILE] = { 0.0 };
	prec lengthScaleMin[NUM_MESO_PROFILE] = { 0.0 };
	length_bougeault(indexHeightLayerRef, lengthScaleDownward, lengthScaleUpward, heightLayerL,lengthScaleSquare, lengthScaleMin);

	// 计算边界层扩散系数
	for (int iz = 0; iz < indexHeightLayerRef; iz++) {
		coefThermalDiffusion_local[iz] = 0.4 * lengthScaleMin[iz] * sqrt(ETurbKinetic[iz]);
	}

	// 将最后一个元素设为前一个元素的值
	if (indexHeightLayerRef < NUM_MESO_PROFILE) {
		coefThermalDiffusion_local[indexHeightLayerRef] = coefThermalDiffusion_local[indexHeightLayerRef - 1];
	}

	// 将结果复制到输出数组
	for (int iz = 0; iz < NUM_MESO_PROFILE; iz++) {
		coefThermalDiffusion[iz] = coefThermalDiffusion_local[iz];
	}
}


// 其他函数 diffusion_equation, dissipation_bougeault, length_bougeault 需要类似实现



#endif // ALGO_H
