// BEMFetch.h

#include "curand.h"
#include "curand_kernel.h"
#include "device_launch_parameters.h"
#include "UtilCUDA/geom_cuda.h"
#include "UtilData/DataGlobalConstants.hh"
#include "UtilSimple/simple.h"
//namespace BEMFetch {
//
//	// 定义设备函数
//	__forceinline__ __device__ prec fetchBF(const BEMData* d_bemData, int xBEM, int yBEM, int zBEM, int iBFxx);
//	__forceinline__ __device__ prec fetchBI(const BEMData* d_bemData, int xBEM, int yBEM, int zBEM, int iBIxx);
//	__forceinline__ __device__ prec fetchEF(const BEMData* d_bemData, int xBEM, int yBEM, int zBEM, int iElemType, int iEFxx);
//	__forceinline__ __device__ int fetchEI(const BEMData* d_bemData, int xBEM, int yBEM, int zBEM, int iElemType, int iEIxx);
//	__forceinline__ __device__ float10 fetchELF10(const BEMData* d_bemData, int xBEM, int yBEM, int zBEM, int iElemType, int iELF10);
//	__forceinline__ __device__ int10 fetchELI10(const BEMData* d_bemData, int xBEM, int yBEM, int zBEM, int iElemType, int iELI10);
//	__forceinline__ __device__ prec fetchBEMF(const BEMData* d_bemData, int xBEM, int yBEM, int zBEM, int iBFxx);
//	__forceinline__ __device__ int fetchBEMI(const BEMData* d_bemData, int xBEM, int yBEM, int zBEM, int iBEMIxx);
//	__forceinline__ __device__ float_24_3 fetchSCFL24_3(const ScheduleData* d_schData, int xSCH, int ySCH, int zSCH, int iSxx);
//	__forceinline__ __device__  prec fetchSCFF(const ScheduleData* d_schData, int xSCH, int ySCH, int zSCH, int iSxx);
//	__forceinline__ __device__  int fetchSCFI(const ScheduleData* d_schData, int xSCH, int ySCH, int zSCH, int iSxx);
//
//} // namespace BEMFetch
//
//#endif // BEMFETCH_H

// BEMFetch.h
#ifndef BEMFETCH_H
#define BEMFETCH_H

namespace BEMFetch {


	// 设备函数定义为 inline
	__forceinline__ __device__ prec fetchBF(const BEMData* d_bemData, int xBEM, int yBEM, int zBEM, int iBFxx) {
		int dim1 = d_bemData->PrefBEM_L_dim1;
		int dim2 = d_bemData->PrefBEM_L_dim2;
		int dim3 = d_bemData->PrefBEM_L_dim3;
		int index = zBEM + yBEM * dim3 + xBEM * dim3 * dim2;
		int iBEMref = d_bemData->D_PrefBEM_indices[index];
		int iB = d_bemData->D_BEM_I[iBEMref * ii::BEM::I::numI + ii::BEM::I::BLD_building_idx];
		prec xx = d_bemData->D_B_F[iB * ii::B::F::numF + iBFxx];
		return xx;
	}

	__forceinline__ __device__ prec fetchBI(const BEMData* d_bemData, int xBEM, int yBEM, int zBEM, int iBIxx) {
		int dim1 = d_bemData->PrefBEM_L_dim1;
		int dim2 = d_bemData->PrefBEM_L_dim2;
		int dim3 = d_bemData->PrefBEM_L_dim3;
		int index = zBEM + yBEM * dim3 + xBEM * dim3 * dim2;
		int iBEMref = d_bemData->D_PrefBEM_indices[index];
		int iB = d_bemData->D_BEM_I[iBEMref * ii::BEM::I::numI + ii::BEM::I::BLD_building_idx];
		prec xx = d_bemData->D_B_I[iB * ii::B::I::numI + iBIxx];
		return xx;
	}

	__forceinline__ __device__ prec fetchEF(const BEMData* d_bemData, int xBEM, int yBEM, int zBEM, int iElemType, int iEFxx) {
		int dim1 = d_bemData->PrefBEM_L_dim1;
		int dim2 = d_bemData->PrefBEM_L_dim2;
		int dim3 = d_bemData->PrefBEM_L_dim3;
		int index = zBEM + yBEM * dim3 + xBEM * dim3 * dim2;
		int iBEMref = d_bemData->D_PrefBEM_indices[index];
		int iE = d_bemData->D_BEM_I[iBEMref * ii::BEM::I::numI + (iElemType + ii::BEM::I::Element_mass_idx)];
		prec xx = d_bemData->D_E_F[iE * ii::E::F::numF + iEFxx];
		return xx;
	}

	__forceinline__ __device__ int fetchEI(const BEMData* d_bemData, int xBEM, int yBEM, int zBEM, int iElemType, int iEIxx) {
		int dim1 = d_bemData->PrefBEM_L_dim1;
		int dim2 = d_bemData->PrefBEM_L_dim2;
		int dim3 = d_bemData->PrefBEM_L_dim3;
		int index = zBEM + yBEM * dim3 + xBEM * dim3 * dim2;
		int iBEMref = d_bemData->D_PrefBEM_indices[index];
		int iE = d_bemData->D_BEM_I[iBEMref * ii::BEM::I::numI + (iElemType + ii::BEM::I::Element_mass_idx)];
		int xx = d_bemData->D_E_I[iE * ii::E::I::numI + iEIxx];
		return xx;
	}

	__forceinline__ __device__ float10 fetchELF10(const BEMData* d_bemData, int xBEM, int yBEM, int zBEM, int iElemType, int iELF10) {
		int dim1 = d_bemData->PrefBEM_L_dim1;
		int dim2 = d_bemData->PrefBEM_L_dim2;
		int dim3 = d_bemData->PrefBEM_L_dim3;
		int index = zBEM + yBEM * dim3 + xBEM * dim3 * dim2;
		int iBEMref = d_bemData->D_PrefBEM_indices[index];
		int iE = d_bemData->D_BEM_I[iBEMref * ii::BEM::I::numI + (iElemType + ii::BEM::I::Element_mass_idx)];
		float10 result;
		for (int iLayer = 0; iLayer < DataGlobalConstants::MAX_LAYERS; ++iLayer) {
			if (iLayer < 10) { // MAX_LAYERS = 10
				result.data[iLayer] = d_bemData->D_E_LF10[iE * ii::E::LF10::numLF10 * DataGlobalConstants::MAX_LAYERS
					+ iLayer * ii::E::LF10::numLF10 + iELF10];
			}
			else {
				result.data[iLayer] = 0.0;
			}
		}
		return result;
	}

	__forceinline__ __device__ int10 fetchELI10(const BEMData* d_bemData, int xBEM, int yBEM, int zBEM, int iElemType, int iELI10) {
		int dim1 = d_bemData->PrefBEM_L_dim1;
		int dim2 = d_bemData->PrefBEM_L_dim2;
		int dim3 = d_bemData->PrefBEM_L_dim3;
		int index = zBEM + yBEM * dim3 + xBEM * dim3 * dim2;
		int iBEMref = d_bemData->D_PrefBEM_indices[index];
		int iE = d_bemData->D_BEM_I[iBEMref * ii::BEM::I::numI + (iElemType + ii::BEM::I::Element_mass_idx)];
		int10 result;
		for (int i = 0; i < 10; ++i) { // MAX_LAYERS = 10
			result.data[i] = d_bemData->D_E_LI10[iE * ii::E::LI10::numLI10 * 10
				+ iELI10 * 10 + i];
		}
		return result;
	}

	__forceinline__ __device__ prec fetchBEMF(const BEMData* d_bemData, int xBEM, int yBEM, int zBEM, int iBFxx) {
		int dim1 = d_bemData->PrefBEM_L_dim1;
		int dim2 = d_bemData->PrefBEM_L_dim2;
		int dim3 = d_bemData->PrefBEM_L_dim3;
		int index = zBEM + yBEM * dim3 + xBEM * dim3 * dim2;
		int iBEMref = d_bemData->D_PrefBEM_indices[index];
		prec xx = d_bemData->D_BEM_F[iBEMref * ii::BEM::F::numF + iBFxx];
		return xx;
	}

	__forceinline__ __device__ int fetchBEMI(const BEMData* d_bemData, int xBEM, int yBEM, int zBEM, int iBEMIxx) {
		int dim1 = d_bemData->PrefBEM_L_dim1;
		int dim2 = d_bemData->PrefBEM_L_dim2;
		int dim3 = d_bemData->PrefBEM_L_dim3;
		int index = zBEM + yBEM * dim3 + xBEM * dim3 * dim2;
		int iBEMref = d_bemData->D_PrefBEM_indices[index];
		int xx = d_bemData->D_BEM_I[iBEMref * ii::BEM::I::numI + iBEMIxx];
		return xx;
	}

	// 修改后的 fetchSCFL24_3 设备函数
	__forceinline__ __device__ float_24_3 fetchSCFL24_3(const ScheduleData* d_schData, int xSCH, int ySCH, int zSCH, int iSxx) {
		int index = xSCH * d_schData->PrefSCH_L_dim2 * d_schData->PrefSCH_L_dim3 + ySCH * d_schData->PrefSCH_L_dim3 + zSCH;
		int iSCH = d_schData->PrefSCH_L[index];

		float_24_3 result;
		for (int iSchType = 0; iSchType < 3; ++iSchType) {
			for (int iHour = 0; iHour < 24; ++iHour) {
				result.data[iSchType][iHour] = d_schData->D_SCH_L24_3[iSCH * ii::S::L24_3::numL24_3 * 3 * 24 + iSxx * 3 * 24 + iSchType * 24 + iHour];
			}
		}
		return result;
	}

	// 定义设备函数 fetchSCFF
	__forceinline__ __device__ prec fetchSCFF(const ScheduleData* d_schData, int xSCH, int ySCH, int zSCH, int iSxx) {
		int index = xSCH * d_schData->PrefSCH_L_dim2 * d_schData->PrefSCH_L_dim3 + ySCH * d_schData->PrefSCH_L_dim3 + zSCH;
		int iSCH = d_schData->PrefSCH_L[index];
		return d_schData->D_SCH_F[iSCH * ii::S::F::numF + iSxx];
	}

	// 定义设备函数 fetchSCFI
	__forceinline__ __device__ int fetchSCFI(const ScheduleData* d_schData, int xSCH, int ySCH, int zSCH, int iSxx) {
		int index = xSCH * d_schData->PrefSCH_L_dim2 * d_schData->PrefSCH_L_dim3 + ySCH * d_schData->PrefSCH_L_dim3 + zSCH;
		int iSCH = d_schData->PrefSCH_L[index];
		return d_schData->D_SCH_I[iSCH * ii::S::I::numI + iSxx];
	}





} // namespace BEMFetch

#endif // BEMFETCH_H
