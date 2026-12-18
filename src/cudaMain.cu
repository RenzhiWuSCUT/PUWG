#include "curand.h"
#include "curand_kernel.h"
#include "device_launch_parameters.h"
//#include "CommonUsing.h"
//#include "UtilCUDA/ray_method_cuda.h"
#include "UtilCUDA/CudaStruct.h"
#include "UtilCUDA/geom_cuda.h"
#include "UtilCUDA/BEMFetch.h"
#include "UtilCUDA/Algo.h"
#include "UtilCUDA/printT.h"
#include "UtilAlgo/psychrometric.h"
#include "UtilData/DataGlobalConstants.hh"
#include "UtilSimple/simple.h"

#include "PUWGManager.h"
#include <vector>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <set>
#include <tuple>
#include <algorithm>
using namespace PUWGManager;
using namespace DataGlobalConstants;
//using namespace BEMFetch;

#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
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

__constant__ prec Z_MESO[DataGlobalConstants::NUM_MESO_MAX] = {
0, 4, 8.4, 13.24, 18.564, 24.4204, 30.86244, 37.948684,
45.7435524, 54.31790764, 63.7496984, 74.12466824, 85.53713507, 98.09084858,
111.8999334, 127.0899268, 143.7989195, 162.1788114, 182.3966925, 204.6363618,
229.099998, 256.0099978, 285.6109975, 318.1720973, 353.989307, 393.3882377,
436.7270615, 484.3997677, 536.8397444, 594.5237189, 657.9760908, 727.7736998,
804.5510698, 889.0061768, 981.9067945, 1084.097474, 1196.507221, 1320.157943,
1456.173738, 1605.791112, 1770.370223, 1951.407245, 2150.547969, 2369.602766,
2610.563043, 2860.563043, 3110.563043, 3360.563043, 3610.563043, 3860.563043,
4110.563043, 4360.563043, 4610.563043, 4860.563043, 5110.563043, 5360.563043
};

__device__ void copyFloat10ToArray(const float10& src, prec* dest, int size) {
	for (int i = 0; i < size; ++i) {
		dest[i] = src.data[i];
	}
}

__device__ void copyInt10ToArray(const int10& src, int* dest, int size) {
	for (int i = 0; i < size; ++i) {
		dest[i] = src.data[i];
	}
}

__device__ int findFirstZeroIndexPlusOne(const prec* arr, int len) {
	for (int i = 0; i < len; ++i) {
		// 注意浮点比较
		if (fabs(arr[i]) < 1e-8) {
			return i ;  // 索引+1，变成1基索引
		}
	}
	// 没找到0
	return len ;
}

void process_refSCH(PUWGManager::PUWGState& stateP) {
	// Unpack Schedule data
	std::vector<SchDef*> refSCH_flat;
	ScheduleData& schData = stateP.ManagerStimulation->schData;

	// Flatten Schedule
	for (auto& vec1 : stateP.ManagerStimulation->Schedule) {
		for (auto& vec2 : vec1) {
			for (auto& sch : vec2) {
				refSCH_flat.push_back(&sch);
			}
		}
	}

	// Initialize counts and mappings
	int sch_count = 0;
	std::unordered_map<std::string, int> str_to_int;
	int str_idx = 0;

	std::set<std::string> unique_bldtypeStr;
	std::set<std::string> unique_builteraStr;
	std::set<std::string> unique_zonetypeStr;
	std::set<int> unique_zonetype;

	for (auto& sch_ptr : refSCH_flat) {
		SchDef& sch = *sch_ptr;
		unique_bldtypeStr.insert(sch.bldtypeStr);
		unique_builteraStr.insert(sch.builteraStr);
		if (!sch.zonetypeStr.empty()) {
			unique_zonetypeStr.insert(sch.zonetypeStr);
		}
		unique_zonetype.insert(sch.zonetype);
	}

	// Map unique strings to integers
	for (const auto& s : unique_bldtypeStr) {
		if (str_to_int.find(s) == str_to_int.end()) {
			str_to_int[s] = str_idx++;
		}
	}
	for (const auto& s : unique_builteraStr) {
		if (str_to_int.find(s) == str_to_int.end()) {
			str_to_int[s] = str_idx++;
		}
	}
	for (const auto& s : unique_zonetypeStr) {
		if (str_to_int.find(s) == str_to_int.end()) {
			str_to_int[s] = str_idx++;
		}
	}
	std::unordered_map<int, int> int_to_int;
	for (const auto& i : unique_zonetype) {
		if (int_to_int.find(i) == int_to_int.end()) {
			int_to_int[i] = str_idx++;
		}
	}

	// Assign to StimulationManager's maps
	for (const auto& s : unique_bldtypeStr) {
		stateP.ManagerStimulation->i2s_bldtypeStr_L[s] = str_to_int[s];
	}
	for (const auto& s : unique_builteraStr) {
		stateP.ManagerStimulation->i2s_builteraStr_L[s] = str_to_int[s];
	}
	//for (const auto& s : unique_zonetypeStr) {
	//	stateP.ManagerStimulation->i2s_zonetypeStr_L[s] = str_to_int[s];
	//}
	//for (const auto& i : unique_zonetype) {
	//	stateP.ManagerStimulation->i2s_zonetype_L[i] = int_to_int[i];
	//}
	// Extract mapped indices
	std::unordered_map<std::string, int>& i2s_bldtypeStr_L = stateP.ManagerStimulation->i2s_bldtypeStr_L;
	std::unordered_map<std::string, int>& i2s_builteraStr_L = stateP.ManagerStimulation->i2s_builteraStr_L;
	std::unordered_map<std::string, int>& i2s_zonetypeStr_L = stateP.ManagerStimulation->i2s_zonetypeStr_L;
	std::unordered_map<int, int>& i2s_zonetype_L = stateP.ManagerStimulation->i2s_zonetype_L;

	std::vector<int> PrefSCH_indices;

	// Helper function to compute hash of schedule arrays
	auto hash_vector = [](const std::vector<prec>& vec) {
		std::hash<prec> hasher;
		size_t seed = vec.size();
		for (const auto& val : vec) {
			seed ^= hasher(val) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
		}
		return seed;
		};

	// Build sch_key_to_idx mapping and collect data
	int sch_idx = 0;
	std::unordered_map<std::tuple<int, int, int, int, prec, prec, prec, prec, prec, prec, size_t, size_t, size_t, size_t, size_t, size_t, size_t>, int> sch_key_to_idx;
	std::unordered_map<int, ScheduleContent> sch_idx_to_content;

	for (auto& sch_ptr : refSCH_flat) {
		SchDef& sch = *sch_ptr;
		// Get indices for strings
		int bldtypeStr_idx = i2s_bldtypeStr_L[sch.bldtypeStr];
		int builteraStr_idx = i2s_builteraStr_L[sch.builteraStr];
		int zonetypeStr_idx = -1;
		if (!sch.zonetypeStr.empty()) {
			zonetypeStr_idx = i2s_zonetypeStr_L[sch.zonetypeStr];
		}
		int zonetype_idx = i2s_zonetype_L[sch.zonetype];

		// Create sch_key
		auto sch_key = std::make_tuple(
			bldtypeStr_idx,
			builteraStr_idx,
			zonetypeStr_idx,
			zonetype_idx,
			sch.q_elecPlugin_max,
			sch.q_gas_max,
			sch.q_light_max,
			sch.numPeoplePerSqMeter,
			sch.Ventilation,
			sch.usageHotWaterMax
		);

		// Compute hashes of schedule arrays
		size_t hash_fElecPlugingSchL = hash_vector(sch.fElecPlugingSchL);
		size_t hash_fGasSchL = hash_vector(sch.fGasSchL);
		size_t hash_fLightSchL = hash_vector(sch.fLightSchL);
		size_t hash_numPeopleSchL = hash_vector(sch.fNumPeopleSchL);
		size_t hash_TcoolSchL = hash_vector(sch.TCoolSchL);
		size_t hash_TheatingSchL = hash_vector(sch.THeatingSchL);
		size_t hash_usageHotWaterSchL = hash_vector(sch.usageHotWaterSchL);

		auto sch_key_full = std::tuple_cat(sch_key, std::make_tuple(
			hash_fElecPlugingSchL,
			hash_fGasSchL,
			hash_fLightSchL,
			hash_numPeopleSchL,
			hash_TcoolSchL,
			hash_TheatingSchL,
			hash_usageHotWaterSchL
		));

		auto it = sch_key_to_idx.find(sch_key_full);
		if (it != sch_key_to_idx.end()) {
			sch_idx = it->second;
		}
		else {
			sch_idx = sch_count++;
			sch_key_to_idx[sch_key_full] = sch_idx;
			// Collect schedule data
			ScheduleContent sch_content;
			sch_content.I[ii::S::I::bldtypeStr] = bldtypeStr_idx;
			sch_content.I[ii::S::I::builteraStr] = builteraStr_idx;
			sch_content.I[ii::S::I::zonetypeStr] = zonetypeStr_idx;
			sch_content.I[ii::S::I::zonetype] = zonetype_idx;
			sch_content.F[ii::S::F::q_elecPlugin_max] = sch.q_elecPlugin_max;
			sch_content.F[ii::S::F::q_gas_max] = sch.q_gas_max;
			sch_content.F[ii::S::F::q_light_max] = sch.q_light_max;
			sch_content.F[ii::S::F::numPeoplePerSqMeter] = sch.numPeoplePerSqMeter;
			sch_content.F[ii::S::F::Ventilation] = sch.Ventilation;
			sch_content.F[ii::S::F::usageHotWaterMax] = sch.usageHotWaterMax;
			sch_content.L24_3[ii::S::L24_3::fElecPlugingSchL] = sch.fElecPlugingSchL; // #todo fElecPlugingSchL好像数值和python对不上
			//cout << "sch_idx的值为" << sch_idx << endl;
			//simple::printVectorAsPythonList(sch.fElecPlugingSchL);

			sch_content.L24_3[ii::S::L24_3::fGasSchL] = sch.fGasSchL;
			sch_content.L24_3[ii::S::L24_3::fLightSchL] = sch.fLightSchL;
			sch_content.L24_3[ii::S::L24_3::fNumPeopleSchL] = sch.fNumPeopleSchL;
			sch_content.L24_3[ii::S::L24_3::TCoolSchL] = sch.TCoolSchL;
			sch_content.L24_3[ii::S::L24_3::THeatingSchL] = sch.THeatingSchL;
			sch_content.L24_3[ii::S::L24_3::usageHotWaterSchL] = sch.usageHotWaterSchL;
			sch_idx_to_content[sch_idx] = sch_content;
		}
		PrefSCH_indices.push_back(sch_idx);
	}

	// Initialize data arrays
	schData.sch_count = sch_count;

	std::vector<int> D_SCH_I(sch_count * ii::S::I::numI, 0);
	std::vector<prec> D_SCH_F(sch_count * ii::S::F::numF, 0.0);
	// Assuming each schedule array is of size 3 x 24
	const int num_sch_arrays = ii::S::L24_3::numL24_3;
	const int sch_array_rows = 3;
	const int sch_array_cols = 24;
	std::vector<prec> D_SCH_L24_3(sch_count * num_sch_arrays * sch_array_rows * sch_array_cols, 0.0);

	// Fill in the data arrays
	for (int idx = 0; idx < sch_count; ++idx) {
		ScheduleContent& content = sch_idx_to_content[idx];
		for (const auto& pair : content.I) {
			int key = pair.first;
			int value = pair.second;
			D_SCH_I[idx * ii::S::I::numI + key] = value;
		}
		for (const auto& pair : content.F) {
			int key = pair.first;
			prec value = pair.second;
			D_SCH_F[idx * ii::S::F::numF + key] = value;
		}
		for (const auto& pair : content.L24_3) {
			int key = pair.first;
			const std::vector<prec>& vec = pair.second;
			int vec_size = vec.size();
			for (int i = 0; i < vec_size; ++i) {
				int flat_idx = idx * num_sch_arrays * sch_array_rows * sch_array_cols
					+ key * sch_array_rows * sch_array_cols
					+ i;
				D_SCH_L24_3[flat_idx] = vec[i];
			}
		}
	}

	// Get dimensions of PrefSCH_L
	schData.PrefSCH_L_dim1 = stateP.ManagerStimulation->Schedule.size();
	schData.PrefSCH_L_dim2 = schData.PrefSCH_L_dim1 > 0 ? stateP.ManagerStimulation->Schedule[0].size() : 0;
	schData.PrefSCH_L_dim3 = (schData.PrefSCH_L_dim1 > 0 && schData.PrefSCH_L_dim2 > 0) ? stateP.ManagerStimulation->Schedule[0][0].size() : 0;

	int totalPrefSCH = schData.PrefSCH_L_dim1 * schData.PrefSCH_L_dim2 * schData.PrefSCH_L_dim3;

	// Ensure PrefSCH_indices size matches
	if (PrefSCH_indices.size() != totalPrefSCH) {
		std::cerr << "Error: PrefSCH_indices size does not match totalPrefSCH." << std::endl;
		// Handle error accordingly
	}

	// Allocate device memory and transfer data to CUDA
	cudaError_t err;

	// Allocate and copy D_SCH_I
	err = cudaMalloc((void**)&schData.D_SCH_I, D_SCH_I.size() * sizeof(int));
	if (err != cudaSuccess) { std::cerr << "CUDA malloc failed for D_SCH_I" << std::endl; }
	err = cudaMemcpy(schData.D_SCH_I, D_SCH_I.data(), D_SCH_I.size() * sizeof(int), cudaMemcpyHostToDevice);
	if (err != cudaSuccess) { std::cerr << "CUDA memcpy failed for D_SCH_I" << std::endl; }

	// Allocate and copy D_SCH_F
	err = cudaMalloc((void**)&schData.D_SCH_F, D_SCH_F.size() * sizeof(prec));
	if (err != cudaSuccess) { std::cerr << "CUDA malloc failed for D_SCH_F" << std::endl; }
	err = cudaMemcpy(schData.D_SCH_F, D_SCH_F.data(), D_SCH_F.size() * sizeof(prec), cudaMemcpyHostToDevice);
	if (err != cudaSuccess) { std::cerr << "CUDA memcpy failed for D_SCH_F" << std::endl; }

	// Allocate and copy D_SCH_L24_3
	err = cudaMalloc((void**)&schData.D_SCH_L24_3, D_SCH_L24_3.size() * sizeof(prec));
	if (err != cudaSuccess) { std::cerr << "CUDA malloc failed for D_SCH_L24_3" << std::endl; }
	err = cudaMemcpy(schData.D_SCH_L24_3, D_SCH_L24_3.data(), D_SCH_L24_3.size() * sizeof(prec), cudaMemcpyHostToDevice);
	if (err != cudaSuccess) { std::cerr << "CUDA memcpy failed for D_SCH_L24_3" << std::endl; }

	// Allocate and copy PrefSCH_L
	err = cudaMalloc((void**)&schData.PrefSCH_L, PrefSCH_indices.size() * sizeof(int));
	if (err != cudaSuccess) { std::cerr << "CUDA malloc failed for PrefSCH_L" << std::endl; }
	err = cudaMemcpy(schData.PrefSCH_L, PrefSCH_indices.data(), PrefSCH_indices.size() * sizeof(int), cudaMemcpyHostToDevice);
	if (err != cudaSuccess) { std::cerr << "CUDA memcpy failed for PrefSCH_L" << std::endl; }

	// 分配设备端的 BEMData 结构体
	err = cudaMalloc((void**)&stateP.ManagerStimulationP->d_schData, sizeof(schData));
	if (err != cudaSuccess) { std::cerr << "CUDA malloc failed for d_schData" << std::endl; }

	// 复制主机端的 BEMData 到设备端
	err = cudaMemcpy(stateP.ManagerStimulationP->d_schData, &schData, sizeof(schData), cudaMemcpyHostToDevice);
	if (err != cudaSuccess) { std::cerr << "CUDA memcpy failed for d_schData" << std::endl; }

}

void process_refBEM(PUWGState& stateP) {

	std::vector<BEMDef*> refBEM_flat;
	//
	BEMData& bemData = stateP.ManagerStimulation->bemData;
	// Flatten refBEM
	for (auto& vec1 : stateP.ManagerStimulation->refBEM) {
		for (auto& vec2 : vec1) {
			for (auto& bem : vec2) {
				refBEM_flat.push_back(&bem);
			}
		}
	}
	// Access refBEM and bemData from stateP

	std::set<std::string> unique_condtypes;
	std::set<std::string> unique_element_names;
	std::set<std::string> unique_material_names;
	std::set<std::string> unique_typeBlds;
	std::set<std::string> unique_eraBuilt;

	int material_count = 0;
	int element_count = 0;
	int building_count = 0;
	int refBEM_count = 0;
	std::unordered_map<std::string, int> str_to_int;
	int str_idx = 0;

	for (auto& bem_ptr : refBEM_flat) {
		BEMDef& bem = *bem_ptr;
		unique_condtypes.insert(bem.BLD_building.condtype);
		unique_typeBlds.insert(bem.typeBld);
		unique_eraBuilt.insert(bem.eraBuilt);
		std::vector<Element*> elements = { &bem.Element_mass, &bem.Element_wall, &bem.Element_roof };
		for (auto& element_ptr : elements) {
			Element& element = *element_ptr;
			unique_element_names.insert(element.name);
			for (auto& material : element.materialL) {
				unique_material_names.insert(material.name);
			}
		}
	}

	// 获取 PrefBEM 的维度
	bemData.PrefBEM_L_dim1 = stateP.ManagerStimulation->refBEM.size();
	bemData.PrefBEM_L_dim2 = bemData.PrefBEM_L_dim1 > 0 ? stateP.ManagerStimulation->refBEM[0].size() : 0;
	bemData.PrefBEM_L_dim3 = (bemData.PrefBEM_L_dim1 > 0 && bemData.PrefBEM_L_dim2 > 0) ? stateP.ManagerStimulation->refBEM[0][0].size() : 0;

	unique_material_names.insert("asphalt");
	unique_material_names.insert("water");
	unique_material_names.insert("watersoil");
	unique_material_names.insert("soil");

	// Initialize string to int mapping
	for (const auto& s : unique_condtypes) {
		if (str_to_int.find(s) == str_to_int.end()) {
			str_to_int[s] = str_idx++;
		}
	}
	// Similarly for other unique strings
	for (const auto& s : unique_element_names) {
		if (str_to_int.find(s) == str_to_int.end()) {
			str_to_int[s] = str_idx++;
		}
	}
	for (const auto& s : unique_material_names) {
		if (str_to_int.find(s) == str_to_int.end()) {
			str_to_int[s] = str_idx++;
		}
	}
	for (const auto& s : unique_typeBlds) {
		if (str_to_int.find(s) == str_to_int.end()) {
			str_to_int[s] = str_idx++;
		}
	}
	for (const auto& s : unique_eraBuilt) {
		if (str_to_int.find(s) == str_to_int.end()) {
			str_to_int[s] = str_idx++;
		}
	}

	// Assign to StimulationManager's maps
	for (const auto& s : unique_condtypes) {
		stateP.ManagerStimulation->i2s_condtype_L[s] = str_to_int[s];
	}
	for (const auto& s : unique_element_names) {
		stateP.ManagerStimulation->i2s_element_name_L[s] = str_to_int[s];
	}
	for (const auto& s : unique_material_names) {
		stateP.ManagerStimulation->i2s_material_name_L[s] = str_to_int[s];
	}
	for (const auto& s : unique_typeBlds) {
		stateP.ManagerStimulation->i2s_typeBld_L[s] = str_to_int[s];
	}
	for (const auto& s : unique_eraBuilt) {
		stateP.ManagerStimulation->i2s_eraBuilt_L[s] = str_to_int[s];
	}

	// Extract mapped string indices
	std::unordered_map<std::string, int>& i2s_condtype_L = stateP.ManagerStimulation->i2s_condtype_L;
	std::unordered_map<std::string, int>& i2s_element_name_L = stateP.ManagerStimulation->i2s_element_name_L;
	std::unordered_map<std::string, int>& i2s_material_name_L = stateP.ManagerStimulation->i2s_material_name_L;
	std::unordered_map<std::string, int>& i2s_typeBld_L = stateP.ManagerStimulation->i2s_typeBld_L;
	std::unordered_map<std::string, int>& i2s_eraBuilt_L = stateP.ManagerStimulation->i2s_eraBuilt_L;

	std::vector<int> PrefBEM_indices;

	// First pass: Collect unique Buildings, Elements, Materials, and refBEM
   // Mappings for materials, elements, buildings, and refBEM
	std::unordered_map<std::tuple<int, prec, prec>, int> materialKeyMap;
	std::unordered_map<std::tuple<int, prec, prec>, int> materialKeyHash; // For materials
	std::unordered_map<std::tuple<int, int, int, int, int, int>, int> refBEMKeyMap; // , prec, prec, prec, int, prec, prec

	// Additional mappings for elements and buildings
	std::unordered_map<std::tuple<int, prec, prec, prec, prec, prec>, int> elementKeyMap;
	std::unordered_map<std::tuple<int, prec, prec, prec, prec, prec, prec, prec, prec, prec, prec>, int> buildingKeyMap;
	// Content storage
	std::unordered_map<int, MaterialContent> materialidx_to_content;
	std::unordered_map<int, ElementContent> element_idx_to_content;
	std::unordered_map<int, BuildingContent> building_idx_to_content;
	std::unordered_map<int, RefBEMContent> refBEM_idx_to_content;
	//cout << "refBEM_flat的值为" << refBEM_flat.size() << endl;
	for (auto& bem_ptr : refBEM_flat) {
		BEMDef& bem = *bem_ptr;
		Building& building = bem.BLD_building;
		int condtype_idx = i2s_condtype_L[building.condtype];
		// Create building_key
		std::tuple<int, prec, prec, prec, prec, prec, prec, prec, prec, prec, prec> building_key = std::make_tuple(condtype_idx,
			building.Infiltration, building.ratioGlaze, building.Ventilation, building.SHGC, building.U_value, building.Ventilation,
			building.T_cool_set_day, building.T_heat_set_day, building.q_heating_inner_night_perfloor, building.q_heating_inner_day_perfloor
			);

		// Map building_key to index
		int building_idx;
		auto it_building = buildingKeyMap.find(building_key);
		if (it_building != buildingKeyMap.end()) {
			building_idx = it_building->second;
		}
		else {
			building_idx = building_count++;
			buildingKeyMap[building_key] = building_idx;
			// Collect building data
			BuildingContent building_content;
			building_content.condtype_idx = condtype_idx;
			building_content.nFloor = building.nFloor;
			building_content.heightFloor = building.heightFloor;
			// Collect other building data
			building_content.q_heating_inner = building.q_heating_inner;
			building_content.q_heating_inner_night_perfloor = building.q_heating_inner_night_perfloor;
			building_content.q_heating_inner_day_perfloor = building.q_heating_inner_day_perfloor;
			building_content.ratio_Q_rad2inner = building.ratio_Q_rad2inner;
			building_content.ratio_Q_lat2inner = building.ratio_Q_lat2inner;
			building_content.Infiltration = building.Infiltration;
			building_content.Ventilation = building.Ventilation;
			building_content.ratioGlaze = building.ratioGlaze;
			building_content.U_value = building.U_value;
			building_content.SHGC = building.SHGC;
			building_content.coefPerformanceCooling = building.coefPerformanceCooling;
			building_content.Q_cooling_capacity_rated = building.Q_cooling_capacity_rated;
			building_content.efftiveHeat = building.efftiveHeat;
			building_content.T_inner_init = building.T_inner_init;
			building_content.indoor_temp = building.indoor_temp;
			building_content.cop_adj = building.cop_adj;
			building_content.indoor_hum = building.indoor_hum;
			building_content.heat_cap = building.heat_cap;
			building_content.canyon_fraction = building.canyon_fraction;
			building_content.T_cool_set_day = building.T_cool_set_day;
			building_content.T_cool_set_night = building.T_cool_set_night;
			building_content.T_heat_set_day = building.T_heat_set_day;
			building_content.T_heat_set_night = building.T_heat_set_night;
			building_content.msys = building.msys;
			building_content.q_cool_consump_perfloor = building.q_cool_consump_perfloor;
			building_content.q_lat_waste = building.q_lat_waste;
			building_content.fluxMass = building.fluxMass;
			building_content.fluxRoof = building.fluxRoof;
			building_content.fluxWall = building.fluxWall;
			building_content.q_cool_consump = building.q_cool_consump;
			building_content.q_sen_waste = building.q_sen_waste;
			building_content.q_gas_perfloor = building.q_gas_perfloor;
			building_content.indoorRhum = building.indoorRhum;

			building_idx_to_content[building_idx] = building_content;
		}

		// Process elements and materials
		std::vector<Element*> elements = { &bem.Element_mass, &bem.Element_wall, &bem.Element_roof };
		std::vector<int> element_indices;
		for (auto& element_ptr : elements) {
			Element& element = *element_ptr;
			int element_name_idx = i2s_element_name_L[element.name];
			// Process materials
			std::vector<int> material_indices;
			for (Material& material : element.materialL) {
				int material_name_idx = i2s_material_name_L[material.name];
				// Create material_key
				std::tuple<int, prec, prec> material_key = std::make_tuple(material_name_idx, material.condThermal, material.cVolume);
				int material_idx;
				auto it_material = materialKeyMap.find(material_key);
				if (it_material != materialKeyMap.end()) {
					material_idx = it_material->second;
				}
				else {
					material_idx = material_count++;
					materialKeyMap[material_key] = material_idx;
					// Collect material data
					MaterialContent material_content;
					material_content.name_idx = material_name_idx;
					material_content.condThermal = material.condThermal;
					material_content.cVolumn = material.cVolume;
					materialidx_to_content[material_idx] = material_content;
				}
				material_indices.push_back(material_idx);
			}

			std::vector<int> material_indices_padded = material_indices;
			if (material_indices_padded.size() < DataGlobalConstants::MAX_MATERIALS_PER_ELEMENT) {
				material_indices_padded.resize(DataGlobalConstants::MAX_MATERIALS_PER_ELEMENT, 0);
			}

			// Create element_key
			std::tuple<int, prec, prec, prec, prec, prec> element_key = std::make_tuple(element_name_idx,
				element.emissivity, element.albedo, element.flag_horizontal, element.layer_thicknessL[0], static_cast<int>(material_indices.size()));
			int element_idx;
			auto it_element = elementKeyMap.find(element_key);
			if (it_element != elementKeyMap.end()) {
				element_idx = it_element->second;
			}
			else {
				element_idx = element_count++;
				elementKeyMap[element_key] = element_idx;
				// Collect element data
				ElementContent element_content;
				element_content.name_idx = element_name_idx;
				element_content.flag_horizontal = element.flag_horizontal;
				element_content.n_materials = static_cast<int>(material_indices.size());
				element_content.albedo = element.albedo;
				element_content.emissivity = element.emissivity;
				element_content.veg_frac = element.veg_frac;
				element_content.T_init = element.T_init;
				element_content.waterThickness = element.waterThickness;
				element_content.Lhorizon = element.Lhorizon;
				element_content.q_sen_srf = element.q_sen_srf;
				element_content.K_receive = element.K_receive;
				element_content.q_lat_srf = element.q_lat_srf;
				element_content.K_abs = element.K_abs;
				element_content.H_conv = element.H_conv;
				element_content.T_gnd_C = element.T_gnd_C;
				element_content.T_int = element.T_int;
				element_content.q_ext_srf = element.q_ext_srf;
				// Assign material indices, ensuring it is padded to MAX_MATERIALS_PER_ELEMENT
				element_content.material_indices = material_indices_padded;
				// Assign layer-related properties
				element_content.layer_thicknessL = element.layer_thicknessL;
				element_content.layerThermalCondL = element.layerThermalCondL;
				element_content.layerVolHeatL = element.layerVolHeatL;
				element_content.layerTempL = element.layerTempL;
				// Add the fully populated ElementContent to the mapping
				element_idx_to_content[element_idx] = element_content;
			}
			element_indices.push_back(element_idx);
		}

		// Process refBEM attributes
		int typeBld_idx = i2s_typeBld_L[bem.typeBld];
		int eraBuilt_idx = i2s_eraBuilt_L[bem.eraBuilt];
		//printf("typeBld_idx = %d,eraBuilt_idx = %d\n", typeBld_idx, eraBuilt_idx); // d整形，f浮点

		// Create refBEM_key , prec, prec, prec, int, prec, prec
		std::tuple<int, int, int, int, int, int> refBEM_key =
			std::make_tuple(typeBld_idx, eraBuilt_idx, building_idx, element_indices[0], element_indices[1], element_indices[2]);
		//stateP.ManagerResult->element_idx_to_content = element_idx_to_content;
		//stateP.ManagerResult->elementKeyMap = elementKeyMap;
		//,
		//	bem.q_light_perfloor, bem.q_elecPluging_perfloor, bem.q_gas_perfloor, bem.numPeoplePerSqMeter, bem.q_sen_people_perfloor, bem.fluxHotWater_perfloor

		// Map refBEM_key to index
		int refBEM_idx;
		auto it_refBEM = refBEMKeyMap.find(refBEM_key);
		if (it_refBEM != refBEMKeyMap.end()) {
			refBEM_idx = it_refBEM->second;
		}
		else {
			refBEM_idx = refBEM_count++;
			refBEMKeyMap[refBEM_key] = refBEM_idx;
			// Collect refBEM data
			RefBEMContent refBEM_content;
			refBEM_content.numPeoplePerSqMeter = bem.numPeoplePerSqMeter;
			refBEM_content.typeBld_idx = typeBld_idx;
			refBEM_content.eraBuilt_idx = eraBuilt_idx;
			refBEM_content.BLD_building_idx = building_idx;
			refBEM_content.Element_mass_idx = element_indices[0];
			refBEM_content.Element_wall_idx = element_indices[1];
			refBEM_content.Element_roof_idx = element_indices[2];
			refBEM_content.q_light_perfloor = bem.q_light_perfloor;
			refBEM_content.q_elecPluging_perfloor = bem.q_elecPluging_perfloor;
			refBEM_content.q_gas_perfloor = bem.q_gas_perfloor;
			refBEM_content.q_sen_people_perfloor = bem.q_sen_people_perfloor;
			refBEM_content.fluxHotWater_perfloor = bem.fluxHotWater_perfloor;
			refBEM_idx_to_content[refBEM_idx] = refBEM_content;
		}

		PrefBEM_indices.push_back(refBEM_idx);
	}

	// Allocate device memory for D_PrefBEM_indices
	cudaError_t err;
	err = cudaMalloc((void**)&bemData.D_PrefBEM_indices, PrefBEM_indices.size() * sizeof(int));
	if (err != cudaSuccess) { std::cerr << "CUDA malloc failed for D_PrefBEM_indices" << std::endl; }
	// Copy data from host to device
	err = cudaMemcpy(bemData.D_PrefBEM_indices, PrefBEM_indices.data(), PrefBEM_indices.size() * sizeof(int), cudaMemcpyHostToDevice);
	if (err != cudaSuccess) { std::cerr << "CUDA memcpy failed for D_PrefBEM_indices" << std::endl; }

	// Initialize data arrays
	bemData.refBEM_count = refBEM_count;
	bemData.building_count = building_count;
	bemData.element_count = element_count;
	bemData.material_count = material_count + 4;  // Adding 4 for the appendix materials

	//std::unordered_map<int, ElementContent> element_idx_to_content;
	//stateP.ManagerResult->refBEMKeyMap = refBEMKeyMap;
	//cout << "bemData.material_count的值为" << bemData.material_count << endl;
	//cout << "bemData.element_count的值为" << bemData.element_count << endl;
	//cout << "bemData.building_count的值为" << bemData.building_count << endl;
	//cout << "bemData.refBEM_count的值为" << bemData.refBEM_count << endl;

	// Initialize counts and add appendix materials
	const int num_material_appendix = 4;
	bemData.material_count = material_count + num_material_appendix;
	// Prepare data arrays on host
	std::vector<prec> D_BEM_F_flat(refBEM_count * ii::BEM::F::numF, 0.0);
	std::vector<int> D_BEM_I_flat(refBEM_count * ii::BEM::I::numI, 0);
	std::vector<prec> D_B_F_flat(building_count * ii::B::F::numF, 0.0);
	std::vector<int> D_B_I_flat(building_count * ii::B::I::numI, 0);
	std::vector<prec> D_E_F_flat(element_count * ii::E::F::numF, 0.0);
	std::vector<int> D_E_I_flat(element_count * ii::E::I::numI, 0);
	std::vector<prec> D_E_LF10_flat(element_count * ii::E::LF10::numLF10 * MAX_LAYERS, 0.0);
	std::vector<int> D_E_LI10_flat(element_count * ii::E::LI10::numLI10 * MAX_LAYERS, 0);
	std::vector<prec> D_M_F_flat(bemData.material_count * ii::M::F::numF, 0.0);
	std::vector<int> D_M_I_flat(bemData.material_count * ii::M::I::numI, 0);

	// Fill material data
	for (int i = 0; i < material_count; ++i) {
		const MaterialContent& mat_content = materialidx_to_content[i];
		D_M_I_flat[i * ii::M::I::numI + ii::M::I::name_idx] = mat_content.name_idx;
		D_M_F_flat[i * ii::M::F::numF + ii::M::F::condThermal] = mat_content.condThermal;
		D_M_F_flat[i * ii::M::F::numF + ii::M::F::cVolumn] = mat_content.cVolumn;
	}

	// Add appendix materials
	// Define appendix material properties
	prec condThermalL[] = { 1.0, 0.598, 1.0, 1.0 };
	prec cVolumnRoadL[] = { 1600000.0, 4180000.0, 3030000.0, 2000000.0 };
	stateP.ManagerStimulationP->d_iMatAsphat = material_count;
	stateP.ManagerStimulationP->d_iMatWater = material_count + 1;
	stateP.ManagerStimulationP->d_iMatWatersoil = material_count + 2;
	stateP.ManagerStimulationP->d_iMatSoil = material_count + 3;
	std::string appendix_names[] = { "asphalt", "water", "watersoil", "soil" };
	for (int i = 0; i < num_material_appendix; ++i) {
		int idx = material_count + i;
		D_M_I_flat[idx * ii::M::I::numI + ii::M::I::name_idx] = i2s_material_name_L[appendix_names[i]];
		D_M_F_flat[idx * ii::M::F::numF + ii::M::F::condThermal] = condThermalL[i];
		D_M_F_flat[idx * ii::M::F::numF + ii::M::F::cVolumn] = cVolumnRoadL[i];
	}
	// Fill element data
	for (int i = 0; i < element_count; ++i) {
		//ElementContent& elem_content = element_idx_to_content[i];
		// Fill I fields
		D_E_I_flat[i * ii::E::I::numI + ii::E::I::name_idx] = element_idx_to_content[i].name_idx;
		D_E_I_flat[i * ii::E::I::numI + ii::E::I::flag_horizontal] = element_idx_to_content[i].flag_horizontal;
		D_E_I_flat[i * ii::E::I::numI + ii::E::I::n_materials] = element_idx_to_content[i].n_materials;
		// Fill F fields
		D_E_F_flat[i * ii::E::F::numF + ii::E::F::albedo] = element_idx_to_content[i].albedo;
		D_E_F_flat[i * ii::E::F::numF + ii::E::F::emissivity] = element_idx_to_content[i].emissivity;
		D_E_F_flat[i * ii::E::F::numF + ii::E::F::veg_frac] = element_idx_to_content[i].veg_frac;
		D_E_F_flat[i * ii::E::F::numF + ii::E::F::T_init] = element_idx_to_content[i].T_init;
		D_E_F_flat[i * ii::E::F::numF + ii::E::F::waterThickness] = element_idx_to_content[i].waterThickness;
		D_E_F_flat[i * ii::E::F::numF + ii::E::F::Lhorizon] = element_idx_to_content[i].Lhorizon;
		D_E_F_flat[i * ii::E::F::numF + ii::E::F::q_sen_srf] = element_idx_to_content[i].q_sen_srf;
		D_E_F_flat[i * ii::E::F::numF + ii::E::F::K_receive] = element_idx_to_content[i].K_receive;
		D_E_F_flat[i * ii::E::F::numF + ii::E::F::q_lat_srf] = element_idx_to_content[i].q_lat_srf;
		D_E_F_flat[i * ii::E::F::numF + ii::E::F::K_abs] = element_idx_to_content[i].K_abs;
		D_E_F_flat[i * ii::E::F::numF + ii::E::F::H_conv] = element_idx_to_content[i].H_conv;
		D_E_F_flat[i * ii::E::F::numF + ii::E::F::T_gnd_C] = element_idx_to_content[i].T_gnd_C;
		D_E_F_flat[i * ii::E::F::numF + ii::E::F::T_int] = element_idx_to_content[i].T_int;
		D_E_F_flat[i * ii::E::F::numF + ii::E::F::q_ext_srf] = element_idx_to_content[i].q_ext_srf;

		// Fill LI10 and LF10 fields
		for (int j = 0; j < MAX_LAYERS; ++j) {
			int base = i * ii::E::LI10::numLI10 * MAX_LAYERS + j * ii::E::LI10::numLI10;
			if (j < element_idx_to_content[i].material_indices.size()) {
				D_E_LI10_flat[base + ii::E::LI10::material_indices] = element_idx_to_content[i].material_indices[j];
			}
			else {
				D_E_LI10_flat[base + ii::E::LI10::material_indices] = 0;
			}
		}

		// Fill LF10 fields
		for (int j = 0; j < MAX_LAYERS; ++j) {
			int base = i * ii::E::LF10::numLF10 * MAX_LAYERS + j * ii::E::LF10::numLF10;
			if (j < element_idx_to_content[i].layer_thicknessL.size()) {
				D_E_LF10_flat[base + ii::E::LF10::layer_thicknessL] = element_idx_to_content[i].layer_thicknessL[j];
				D_E_LF10_flat[base + ii::E::LF10::layerThermalCondL] = element_idx_to_content[i].layerThermalCondL[j];
				D_E_LF10_flat[base + ii::E::LF10::layerVolHeatL] = element_idx_to_content[i].layerVolHeatL[j];
				D_E_LF10_flat[base + ii::E::LF10::layerTempL] = element_idx_to_content[i].layerTempL[j];
			}
			else {
				D_E_LF10_flat[base + ii::E::LF10::layer_thicknessL] = 0.0;
				D_E_LF10_flat[base + ii::E::LF10::layerThermalCondL] = 0.0;
				D_E_LF10_flat[base + ii::E::LF10::layerVolHeatL] = 0.0;
				D_E_LF10_flat[base + ii::E::LF10::layerTempL] = 0.0;
			}
		}
		/*
		*/
	}

	// Fill building data
	for (int i = 0; i < building_count; ++i) {
		const BuildingContent& building_content = building_idx_to_content[i];
		// Fill I fields
		D_B_I_flat[i * ii::B::I::numI + ii::B::I::condtype_idx] = building_content.condtype_idx;
		D_B_I_flat[i * ii::B::I::numI + ii::B::I::nFloor] = building_content.nFloor;
		// Fill F fields
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::heightFloor] = building_content.heightFloor;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::q_heating_inner] = building_content.q_heating_inner;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::q_heating_inner_night_perfloor] = building_content.q_heating_inner_night_perfloor;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::q_heating_inner_day_perfloor] = building_content.q_heating_inner_day_perfloor;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::ratio_Q_rad2inner] = building_content.ratio_Q_rad2inner;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::ratio_Q_lat2inner] = building_content.ratio_Q_lat2inner;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::Infiltration] = building_content.Infiltration;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::Ventilation] = building_content.Ventilation;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::ratioGlaze] = building_content.ratioGlaze;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::U_value] = building_content.U_value;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::SHGC] = building_content.SHGC;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::coefPerformanceCooling] = building_content.coefPerformanceCooling;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::Q_cooling_capacity_rated] = building_content.Q_cooling_capacity_rated;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::efftiveHeat] = building_content.efftiveHeat;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::T_inner_init] = building_content.T_inner_init;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::indoor_temp] = building_content.indoor_temp;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::cop_adj] = building_content.cop_adj;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::indoor_hum] = building_content.indoor_hum;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::heat_cap] = building_content.heat_cap;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::canyon_fraction] = building_content.canyon_fraction;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::T_cool_set_day] = building_content.T_cool_set_day;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::T_cool_set_night] = building_content.T_cool_set_night;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::T_heat_set_day] = building_content.T_heat_set_day;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::T_heat_set_night] = building_content.T_heat_set_night;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::msys] = building_content.msys;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::q_cool_consump_perfloor] = building_content.q_cool_consump_perfloor;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::q_lat_waste] = building_content.q_lat_waste;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::fluxMass] = building_content.fluxMass;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::fluxRoof] = building_content.fluxRoof;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::fluxWall] = building_content.fluxWall;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::q_cool_consump] = building_content.q_cool_consump;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::q_sen_waste] = building_content.q_sen_waste;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::q_gas_perfloor] = building_content.q_gas_perfloor;
		D_B_F_flat[i * ii::B::F::numF + ii::B::F::indoorRhum] = building_content.indoorRhum;
	}

	// Fill refBEM data
	for (int i = 0; i < refBEM_count; ++i) {
		const RefBEMContent& refBEM_content = refBEM_idx_to_content[i];
		//cout << " refBEM_content.BLD_building_idx的值为" << refBEM_content.BLD_building_idx << endl;
		//cout << "i * ii::BEM::I::numI + ii::BEM::I::BLD_building_idx的值为" << i * ii::BEM::I::numI + ii::BEM::I::BLD_building_idx << endl;
		// Fill I fields
		D_BEM_I_flat[i * ii::BEM::I::numI + ii::BEM::I::typeBld_idx] = refBEM_content.typeBld_idx;
		D_BEM_I_flat[i * ii::BEM::I::numI + ii::BEM::I::eraBuilt_idx] = refBEM_content.eraBuilt_idx;
		D_BEM_I_flat[i * ii::BEM::I::numI + ii::BEM::I::BLD_building_idx] = refBEM_content.BLD_building_idx;
		D_BEM_I_flat[i * ii::BEM::I::numI + ii::BEM::I::Element_mass_idx] = refBEM_content.Element_mass_idx;
		D_BEM_I_flat[i * ii::BEM::I::numI + ii::BEM::I::Element_wall_idx] = refBEM_content.Element_wall_idx;
		D_BEM_I_flat[i * ii::BEM::I::numI + ii::BEM::I::Element_roof_idx] = refBEM_content.Element_roof_idx;
		// Fill F fields
		D_BEM_F_flat[i * ii::BEM::F::numF + ii::BEM::F::numPeoplePerSqMeter] = refBEM_content.numPeoplePerSqMeter;
		D_BEM_F_flat[i * ii::BEM::F::numF + ii::BEM::F::q_light_perfloor] = refBEM_content.q_light_perfloor;
		D_BEM_F_flat[i * ii::BEM::F::numF + ii::BEM::F::q_elecPluging_perfloor] = refBEM_content.q_elecPluging_perfloor;
		D_BEM_F_flat[i * ii::BEM::F::numF + ii::BEM::F::q_gas_perfloor] = refBEM_content.q_gas_perfloor;
		D_BEM_F_flat[i * ii::BEM::F::numF + ii::BEM::F::q_sen_people_perfloor] = refBEM_content.q_sen_people_perfloor;
		D_BEM_F_flat[i * ii::BEM::F::numF + ii::BEM::F::fluxHotWater_perfloor] = refBEM_content.fluxHotWater_perfloor;
	}
	//printf("D_BEM_F_flat.size() = %d\n", D_BEM_F_flat.size()); // d整形，f浮点
	//printf("D_BEM_F_flat = %f\n", D_BEM_F_flat[0]); // d整形，f浮点

	// Allocate device memory
	//cudaError_t err;
	err = cudaMalloc((void**)&bemData.D_BEM_F, D_BEM_F_flat.size() * sizeof(prec));
	if (err != cudaSuccess) { std::cerr << "CUDA malloc failed for D_BEM_F" << std::endl; }
	err = cudaMalloc((void**)&bemData.D_BEM_I, D_BEM_I_flat.size() * sizeof(int));
	if (err != cudaSuccess) { std::cerr << "CUDA malloc failed for D_BEM_I" << std::endl; }
	err = cudaMalloc((void**)&bemData.D_B_F, D_B_F_flat.size() * sizeof(prec));
	if (err != cudaSuccess) { std::cerr << "CUDA malloc failed for D_B_F" << std::endl; }
	err = cudaMalloc((void**)&bemData.D_B_I, D_B_I_flat.size() * sizeof(int));
	if (err != cudaSuccess) { std::cerr << "CUDA malloc failed for D_B_I" << std::endl; }
	err = cudaMalloc((void**)&bemData.D_E_F, D_E_F_flat.size() * sizeof(prec));
	if (err != cudaSuccess) { std::cerr << "CUDA malloc failed for D_E_F" << std::endl; }
	err = cudaMalloc((void**)&bemData.D_E_I, D_E_I_flat.size() * sizeof(int));
	if (err != cudaSuccess) { std::cerr << "CUDA malloc failed for D_E_I" << std::endl; }
	err = cudaMalloc((void**)&bemData.D_E_LF10, D_E_LF10_flat.size() * sizeof(prec));
	if (err != cudaSuccess) { std::cerr << "CUDA malloc failed for D_E_LF10" << std::endl; }
	err = cudaMalloc((void**)&bemData.D_E_LI10, D_E_LI10_flat.size() * sizeof(int));
	if (err != cudaSuccess) { std::cerr << "CUDA malloc failed for D_E_LI10" << std::endl; }
	err = cudaMalloc((void**)&bemData.D_M_F, D_M_F_flat.size() * sizeof(prec));
	if (err != cudaSuccess) { std::cerr << "CUDA malloc failed for D_M_F" << std::endl; }
	err = cudaMalloc((void**)&bemData.D_M_I, D_M_I_flat.size() * sizeof(int));
	if (err != cudaSuccess) { std::cerr << "CUDA malloc failed for D_M_I" << std::endl; }

	// Copy data from host to device
	//cout << " D_BEM_F_flat.size()的值为" << D_BEM_F_flat.size() << endl;
	//cout << " D_BEM_I_flat的值为" << D_BEM_I_flat.size() << endl;
	//cout << "D_B_F_flat.size()的值为" << D_B_F_flat.size() << endl;

	err = cudaMemcpy(bemData.D_BEM_F, D_BEM_F_flat.data(), D_BEM_F_flat.size() * sizeof(prec), cudaMemcpyHostToDevice);
	if (err != cudaSuccess) { std::cerr << "CUDA memcpy failed for D_BEM_F" << std::endl; }
	err = cudaMemcpy(bemData.D_BEM_I, D_BEM_I_flat.data(), D_BEM_I_flat.size() * sizeof(int), cudaMemcpyHostToDevice);
	if (err != cudaSuccess) { std::cerr << "CUDA memcpy failed for D_BEM_I" << std::endl; }
	err = cudaMemcpy(bemData.D_B_F, D_B_F_flat.data(), D_B_F_flat.size() * sizeof(prec), cudaMemcpyHostToDevice);
	if (err != cudaSuccess) { std::cerr << "CUDA memcpy failed for D_B_F" << std::endl; }
	err = cudaMemcpy(bemData.D_B_I, D_B_I_flat.data(), D_B_I_flat.size() * sizeof(int), cudaMemcpyHostToDevice);
	if (err != cudaSuccess) { std::cerr << "CUDA memcpy failed for D_B_I" << std::endl; }
	err = cudaMemcpy(bemData.D_E_F, D_E_F_flat.data(), D_E_F_flat.size() * sizeof(prec), cudaMemcpyHostToDevice);
	if (err != cudaSuccess) { std::cerr << "CUDA memcpy failed for D_E_F" << std::endl; }
	err = cudaMemcpy(bemData.D_E_I, D_E_I_flat.data(), D_E_I_flat.size() * sizeof(int), cudaMemcpyHostToDevice);
	if (err != cudaSuccess) { std::cerr << "CUDA memcpy failed for D_E_I" << std::endl; }
	err = cudaMemcpy(bemData.D_E_LF10, D_E_LF10_flat.data(), D_E_LF10_flat.size() * sizeof(prec), cudaMemcpyHostToDevice);
	if (err != cudaSuccess) { std::cerr << "CUDA memcpy failed for D_E_LF10" << std::endl; }
	err = cudaMemcpy(bemData.D_E_LI10, D_E_LI10_flat.data(), D_E_LI10_flat.size() * sizeof(int), cudaMemcpyHostToDevice);
	if (err != cudaSuccess) { std::cerr << "CUDA memcpy failed for D_E_LI10" << std::endl; }
	err = cudaMemcpy(bemData.D_M_F, D_M_F_flat.data(), D_M_F_flat.size() * sizeof(prec), cudaMemcpyHostToDevice);
	if (err != cudaSuccess) { std::cerr << "CUDA memcpy failed for D_M_F" << std::endl; }
	err = cudaMemcpy(bemData.D_M_I, D_M_I_flat.data(), D_M_I_flat.size() * sizeof(int), cudaMemcpyHostToDevice);
	if (err != cudaSuccess) { std::cerr << "CUDA memcpy failed for D_M_I" << std::endl; }
	/**/
	   // 分配设备端的 BEMData 结构体
	err = cudaMalloc((void**)&stateP.ManagerStimulationP->d_bemData, sizeof(BEMData));
	if (err != cudaSuccess) { std::cerr << "CUDA malloc failed for d_bemData" << std::endl; }

	// 复制主机端的 BEMData 到设备端
	err = cudaMemcpy(stateP.ManagerStimulationP->d_bemData, &bemData, sizeof(BEMData), cudaMemcpyHostToDevice);
	if (err != cudaSuccess) { std::cerr << "CUDA memcpy failed for d_bemData" << std::endl; }

}

// CUDA 核心函数
void freeBEMData(PUWGState& stateP) {
	BEMData& bemData = stateP.ManagerStimulation->bemData;

	if (bemData.D_BEM_F) cudaFree(bemData.D_BEM_F);
	if (bemData.D_BEM_I) cudaFree(bemData.D_BEM_I);
	if (bemData.D_B_F) cudaFree(bemData.D_B_F);
	if (bemData.D_B_I) cudaFree(bemData.D_B_I);
	if (bemData.D_E_F) cudaFree(bemData.D_E_F);
	if (bemData.D_E_I) cudaFree(bemData.D_E_I);
	if (bemData.D_E_LF10) cudaFree(bemData.D_E_LF10);
	if (bemData.D_E_LI10) cudaFree(bemData.D_E_LI10);
	if (bemData.D_M_F) cudaFree(bemData.D_M_F);
	if (bemData.D_M_I) cudaFree(bemData.D_M_I);
	if (bemData.D_PrefBEM_indices) cudaFree(bemData.D_PrefBEM_indices); // Add this line

	// Reset pointers to nullptr
	bemData.D_BEM_F = nullptr;
	bemData.D_BEM_I = nullptr;
	bemData.D_B_F = nullptr;
	bemData.D_B_I = nullptr;
	bemData.D_E_F = nullptr;
	bemData.D_E_I = nullptr;
	bemData.D_E_LF10 = nullptr;
	bemData.D_E_LI10 = nullptr;
	bemData.D_M_F = nullptr;
	bemData.D_M_I = nullptr;
	bemData.D_PrefBEM_indices = nullptr; // Add this line
	stateP.ManagerStimulationP->d_bemData = nullptr; // 重置设备端的 BEMData 指针

}

// Function to free GPU memory for WeatherManagerPManager
void freeWeatherP(PUWGState& stateP) {
	if (!stateP.WeatherManager_P) {
		std::cerr << "WeatherManager_P is not initialized." << std::endl;
		return;
	}

	WeatherPManager& weatherMgr_P = *(stateP.WeatherManager_P);

	// Free GPU memory (Weather Data)
	if (weatherMgr_P.d_TairKEPW) {
		CUDA_CHECK(cudaFree(weatherMgr_P.d_TairKEPW));
		weatherMgr_P.d_TairKEPW = nullptr;
	}
	if (weatherMgr_P.d_TdewEPW) {
		CUDA_CHECK(cudaFree(weatherMgr_P.d_TdewEPW));
		weatherMgr_P.d_TdewEPW = nullptr;
	}
	if (weatherMgr_P.d_RH_EPW) {
		CUDA_CHECK(cudaFree(weatherMgr_P.d_RH_EPW));
		weatherMgr_P.d_RH_EPW = nullptr;
	}
	if (weatherMgr_P.d_PbEPW) {
		CUDA_CHECK(cudaFree(weatherMgr_P.d_PbEPW));
		weatherMgr_P.d_PbEPW = nullptr;
	}
	if (weatherMgr_P.d_LHorizonEPW) {
		CUDA_CHECK(cudaFree(weatherMgr_P.d_LHorizonEPW));
		weatherMgr_P.d_LHorizonEPW = nullptr;
	}
	if (weatherMgr_P.d_GHI_EPW) {
		CUDA_CHECK(cudaFree(weatherMgr_P.d_GHI_EPW));
		weatherMgr_P.d_GHI_EPW = nullptr;
	}
	if (weatherMgr_P.d_DirEPW) {
		CUDA_CHECK(cudaFree(weatherMgr_P.d_DirEPW));
		weatherMgr_P.d_DirEPW = nullptr;
	}
	if (weatherMgr_P.d_DifEPW) {
		CUDA_CHECK(cudaFree(weatherMgr_P.d_DifEPW));
		weatherMgr_P.d_DifEPW = nullptr;
	}
	if (weatherMgr_P.d_WindDirEPW) {
		CUDA_CHECK(cudaFree(weatherMgr_P.d_WindDirEPW));
		weatherMgr_P.d_WindDirEPW = nullptr;
	}
	if (weatherMgr_P.d_WindSpeedEPW) {
		CUDA_CHECK(cudaFree(weatherMgr_P.d_WindSpeedEPW));
		weatherMgr_P.d_WindSpeedEPW = nullptr;
	}
	if (weatherMgr_P.d_humidiyEPW) {
		CUDA_CHECK(cudaFree(weatherMgr_P.d_humidiyEPW));
		weatherMgr_P.d_humidiyEPW = nullptr;
	}
	if (weatherMgr_P.d_precipitationEPW) {
		CUDA_CHECK(cudaFree(weatherMgr_P.d_precipitationEPW));
		weatherMgr_P.d_precipitationEPW = nullptr;
	}

	// Free GPU memory (Soil Data)
	if (weatherMgr_P.d_T_soil_EPW) {
		CUDA_CHECK(cudaFree(weatherMgr_P.d_T_soil_EPW));
		weatherMgr_P.d_T_soil_EPW = nullptr;
	}
	if (weatherMgr_P.d_Depth_soil_EPW) {
		CUDA_CHECK(cudaFree(weatherMgr_P.d_Depth_soil_EPW));
		weatherMgr_P.d_Depth_soil_EPW = nullptr;
	}

	// 释放设备端的 WeatherManager_P 结构体
	if (stateP.d_WeatherManager_P) {
		CUDA_CHECK(cudaFree(stateP.d_WeatherManager_P));
		stateP.d_WeatherManager_P = nullptr;
	}

	// Undefine the CUDA_CHECK macro to avoid potential conflicts

}

void freeSch(PUWGManager::PUWGState& stateP) {
	ScheduleData& schData = stateP.ManagerStimulation->schData;

	// Free device memory
	if (schData.D_SCH_I != nullptr) {
		cudaFree(schData.D_SCH_I);
		schData.D_SCH_I = nullptr;
	}
	if (schData.D_SCH_F != nullptr) {
		cudaFree(schData.D_SCH_F);
		schData.D_SCH_F = nullptr;
	}
	if (schData.D_SCH_L24_3 != nullptr) {
		cudaFree(schData.D_SCH_L24_3);
		schData.D_SCH_L24_3 = nullptr;
	}
	if (schData.PrefSCH_L != nullptr) {
		cudaFree(schData.PrefSCH_L);
		schData.PrefSCH_L = nullptr;
	}

	cudaFree(stateP.ManagerStimulationP->d_schData);
	stateP.ManagerStimulationP->d_schData = nullptr;
}

// The import_epw function
void import_epw(PUWGState& stateP) {
	// 清理现有的 WeatherManager_Host 和 WeatherManager_P
	//if (stateP.WeatherManager_) {
	//	stateP.WeatherManager_->clear_state();
	//}
	//else {
	//	stateP.WeatherManager_ = new WeatherManager();
	//}

	//if (stateP.WeatherManager_P) {
	//	stateP.WeatherManager_P->free_device_memory();
	//}
	//else {
	//	stateP.WeatherManager_P = new WeatherPManager();
	//}

	// Retrieve EPW file path and simulation time range
	std::string path_epw = stateP.ManagerStimulation->path_epw;
	int hoyInitial = stateP.ManagerStimulation->hoyInitial;
	int hoyFinal = stateP.ManagerStimulation->hoyFinal;

	// Open EPW file
	std::ifstream epwFile(path_epw);
	if (!epwFile.is_open()) {
		std::cerr << "Error opening EPW file: " << path_epw << std::endl;
		throw std::runtime_error("EPW import failed");
	}

	// Read all lines from EPW file
	std::vector<std::string> epwLines;
	std::string line;
	while (std::getline(epwFile, line)) {
		epwLines.push_back(line);
	}
	epwFile.close();

	// Ensure the EPW file has at least 8 header lines
	if (epwLines.size() < 8) {
		std::cerr << "Invalid EPW file: Not enough lines" << std::endl;
		throw std::runtime_error("EPW import failed");
	}

	// Parse header lines (lines 0 to 7)
	std::vector<std::vector<std::string>> epwHeaderLL(8);
	for (int i = 0; i < 8; ++i) {
		epwHeaderLL[i] = parse_csv_line(epwLines[i]);
	}

	// Parse weather data lines (from line 8 onwards)
	std::vector<std::vector<std::string>> epwWeatherLL;
	for (size_t i = 8; i < epwLines.size(); ++i) {
		epwWeatherLL.push_back(parse_csv_line(epwLines[i]));
	}

	// Read latitude, longitude, and GMT hour correction from header
	prec latEPW = 0.0, lonEPW = 0.0, gmtHourCorrEPW = 0.0;
	try {
		if (epwHeaderLL[0].size() < 10) throw std::runtime_error("Incomplete EPW location");
		latEPW = std::stof(epwHeaderLL[0][6]);
		lonEPW = std::stof(epwHeaderLL[0][7]);
		gmtHourCorrEPW = std::stof(epwHeaderLL[0][8]);
	}
	catch (const std::exception& e) {
		std::cerr << "Error parsing latitude, longitude, or GMT hour correction: " << e.what() << std::endl;
		throw std::runtime_error("EPW import failed");
	}

	// Read soil data from header line 3
	std::vector<std::string>& soilData = epwHeaderLL[3];
	int N_soil_EPW = 0;
	try {
		N_soil_EPW = std::stoi(soilData.at(1));
        if (N_soil_EPW < 1 || size_t(N_soil_EPW) > (soilData.size() - 2) / 16) throw std::runtime_error("Invalid EPW soil records");
	}
	catch (const std::exception& e) {
		std::cerr << "Error parsing N_soil_EPW: " << e.what() << std::endl;
		throw std::runtime_error("EPW import failed");
	}

	// Initialize WeatherManager_Host instance
	WeatherManager& weatherMgr_Host = *stateP.WeatherManager_;

	// Determine the number of time steps
	int n_time_steps = hoyFinal - hoyInitial + 1;
	if (hoyInitial < 0 || hoyFinal >= static_cast<int>(epwWeatherLL.size())) {
		std::cerr << "Invalid hoyInitial or hoyFinal values" << std::endl;
		throw std::runtime_error("EPW import failed");
	}
    // Preserve PUWG3's previous-hour forcing. At the start of an EPW,
    // reuse the first observation instead of reading before begin().
    std::vector<std::vector<std::string>> cd;
    cd.reserve(n_time_steps);
    for (int h = hoyInitial; h <= hoyFinal; ++h)
        cd.push_back(epwWeatherLL[h > 0 ? h - 1 : 0]);

	// Set the number of time steps and pixels
	weatherMgr_Host.n_time_steps = n_time_steps;
	weatherMgr_Host.n_pixels = stateP.ManagerStimulation->n_pixel;

	// Allocate CPU memory for weather data arrays
	try {
		weatherMgr_Host.TairKEPW = new prec[n_time_steps];
		weatherMgr_Host.TdewEPW = new prec[n_time_steps];
		weatherMgr_Host.RH_EPW = new prec[n_time_steps];
		weatherMgr_Host.PbEPW = new prec[n_time_steps];
		weatherMgr_Host.LHorizonEPW = new prec[n_time_steps];
		weatherMgr_Host.GHI_EPW = new prec[n_time_steps];
		weatherMgr_Host.DirEPW = new prec[n_time_steps];
		weatherMgr_Host.DifEPW = new prec[n_time_steps];
		weatherMgr_Host.WindDirEPW = new prec[n_time_steps];
		weatherMgr_Host.WindSpeedEPW = new prec[n_time_steps];
		weatherMgr_Host.humidiyEPW = new prec[n_time_steps];
		weatherMgr_Host.precipitationEPW = new prec[n_time_steps];
	}
	catch (const std::bad_alloc& e) {
		std::cerr << "Error allocating memory for weather data arrays: " << e.what() << std::endl;
		throw std::runtime_error("EPW import failed");
	}

	// Allocate CPU memory for soil data arrays
	weatherMgr_Host.N_soil_EPW = N_soil_EPW;
	weatherMgr_Host.latEPW = latEPW;
	weatherMgr_Host.lonEPW = lonEPW;
	weatherMgr_Host.gmtHourCorrEPW = gmtHourCorrEPW;
	try {
		weatherMgr_Host.T_soil_EPW = new prec[N_soil_EPW * 12]; // nSoil x 12
		weatherMgr_Host.Depth_soil_EPW = new prec[N_soil_EPW];  // nSoil x 1
	}
	catch (const std::bad_alloc& e) {
		std::cerr << "Error allocating memory for soil data arrays: " << e.what() << std::endl;
		throw std::runtime_error("EPW import failed");
	}

	// Extract and populate weather data
	for (int i = 0; i < n_time_steps; ++i) {
		std::vector<std::string>& row = cd[i];
        if (row.size() < 22) throw std::runtime_error("Incomplete EPW weather row");
		try {
			weatherMgr_Host.TairKEPW[i] = std::stof(row[6]) + KelvinConv; // Convert to Kelvin
			weatherMgr_Host.TdewEPW[i] = std::stof(row[7]);
			weatherMgr_Host.RH_EPW[i] = std::stof(row[8]);
			weatherMgr_Host.PbEPW[i] = std::stof(row[9]);
			weatherMgr_Host.LHorizonEPW[i] = std::stof(row[12]);
			weatherMgr_Host.GHI_EPW[i] = std::stof(row[13]);
			weatherMgr_Host.DirEPW[i] = std::stof(row[14]);
			weatherMgr_Host.DifEPW[i] = std::stof(row[15]);
			weatherMgr_Host.WindDirEPW[i] = std::stof(row[20]);
			weatherMgr_Host.WindSpeedEPW[i] = std::stof(row[21]);
		}
		catch (const std::exception& e) {
			std::cerr << "Error parsing weather data at time step " << i << ": " << e.what() << std::endl;
			// Optionally, handle partial data or clean up
			throw std::runtime_error("EPW import failed");
		}
	}

	// Compute humidity using the psychrometric function
	for (int i = 0; i < n_time_steps; ++i) {
		weatherMgr_Host.humidiyEPW[i] = psychrometric::hum_from_rhum_temp(
			weatherMgr_Host.RH_EPW[i],
			weatherMgr_Host.TairKEPW[i] - KelvinConv,
			weatherMgr_Host.PbEPW[i]
		);
	}

	// Set precipitation to zero
	std::fill(weatherMgr_Host.precipitationEPW, weatherMgr_Host.precipitationEPW + n_time_steps, 0.0);

	// Parse and populate soil data from soilData vector
	for (int i = 0; i < N_soil_EPW; ++i) {
		try {
			// Soil depth
			weatherMgr_Host.Depth_soil_EPW[i] = std::stof(soilData[2 + (i * 16)]); // Assuming each soil layer has 16 entries

			// Soil temperatures for 12 months
			for (int j = 0; j < 12; ++j) {
				weatherMgr_Host.T_soil_EPW[i * 12 + j] = std::stof(soilData[6 + (i * 16) + j]) + KelvinConv; // Convert to Kelvin
			}
		}
		catch (const std::exception& e) {
			std::cerr << "Error parsing soil data at layer " << i << ": " << e.what() << std::endl;
			// Optionally, handle partial data or clean up
			throw std::runtime_error("EPW import failed");
		}
	}

	// Compute average Tair and assign to deepSoilTemp and waterTemp
	prec sum_Tair = 0.0;
	for (int i = 0; i < n_time_steps; ++i) {
		sum_Tair += weatherMgr_Host.TairKEPW[i];
	}
	prec avg_Tair = sum_Tair / static_cast<prec>(n_time_steps);
	weatherMgr_Host.deepSoilTemp = avg_Tair;
	weatherMgr_Host.waterTemp = avg_Tair;

	// Assign location from header
	if (epwHeaderLL[0].size() > 1) {
		weatherMgr_Host.location = epwHeaderLL[0][1];
	}
	else {
		weatherMgr_Host.location = "Unknown";
	}

	// Allocate and copy data to CUDA device memory
	// Allocate and copy weather data arrays to GPU
	WeatherPManager& weatherMgr_P = *stateP.WeatherManager_P;

	// Allocate device memory and copy for Weather Data
	try {

		weatherMgr_P.d_N_soil_EPW = weatherMgr_Host.N_soil_EPW;
		weatherMgr_P.d_latEPW = weatherMgr_Host.latEPW;
		weatherMgr_P.d_lonEPW = weatherMgr_Host.lonEPW;
		weatherMgr_P.d_gmtHourCorrEPW = weatherMgr_Host.gmtHourCorrEPW;

		// Weather Data
		CUDA_CHECK(cudaMalloc((void**)&weatherMgr_P.d_TairKEPW, n_time_steps * sizeof(prec)));
		CUDA_CHECK(cudaMemcpy(weatherMgr_P.d_TairKEPW, weatherMgr_Host.TairKEPW, n_time_steps * sizeof(prec), cudaMemcpyHostToDevice));

		CUDA_CHECK(cudaMalloc((void**)&weatherMgr_P.d_TdewEPW, n_time_steps * sizeof(prec)));
		CUDA_CHECK(cudaMemcpy(weatherMgr_P.d_TdewEPW, weatherMgr_Host.TdewEPW, n_time_steps * sizeof(prec), cudaMemcpyHostToDevice));

		CUDA_CHECK(cudaMalloc((void**)&weatherMgr_P.d_RH_EPW, n_time_steps * sizeof(prec)));
		CUDA_CHECK(cudaMemcpy(weatherMgr_P.d_RH_EPW, weatherMgr_Host.RH_EPW, n_time_steps * sizeof(prec), cudaMemcpyHostToDevice));

		CUDA_CHECK(cudaMalloc((void**)&weatherMgr_P.d_PbEPW, n_time_steps * sizeof(prec)));
		CUDA_CHECK(cudaMemcpy(weatherMgr_P.d_PbEPW, weatherMgr_Host.PbEPW, n_time_steps * sizeof(prec), cudaMemcpyHostToDevice));

		CUDA_CHECK(cudaMalloc((void**)&weatherMgr_P.d_LHorizonEPW, n_time_steps * sizeof(prec)));
		CUDA_CHECK(cudaMemcpy(weatherMgr_P.d_LHorizonEPW, weatherMgr_Host.LHorizonEPW, n_time_steps * sizeof(prec), cudaMemcpyHostToDevice));

		CUDA_CHECK(cudaMalloc((void**)&weatherMgr_P.d_GHI_EPW, n_time_steps * sizeof(prec)));
		CUDA_CHECK(cudaMemcpy(weatherMgr_P.d_GHI_EPW, weatherMgr_Host.GHI_EPW, n_time_steps * sizeof(prec), cudaMemcpyHostToDevice));

		CUDA_CHECK(cudaMalloc((void**)&weatherMgr_P.d_DirEPW, n_time_steps * sizeof(prec)));
		CUDA_CHECK(cudaMemcpy(weatherMgr_P.d_DirEPW, weatherMgr_Host.DirEPW, n_time_steps * sizeof(prec), cudaMemcpyHostToDevice));

		CUDA_CHECK(cudaMalloc((void**)&weatherMgr_P.d_DifEPW, n_time_steps * sizeof(prec)));
		CUDA_CHECK(cudaMemcpy(weatherMgr_P.d_DifEPW, weatherMgr_Host.DifEPW, n_time_steps * sizeof(prec), cudaMemcpyHostToDevice));

		CUDA_CHECK(cudaMalloc((void**)&weatherMgr_P.d_WindDirEPW, n_time_steps * sizeof(prec)));
		CUDA_CHECK(cudaMemcpy(weatherMgr_P.d_WindDirEPW, weatherMgr_Host.WindDirEPW, n_time_steps * sizeof(prec), cudaMemcpyHostToDevice));

		CUDA_CHECK(cudaMalloc((void**)&weatherMgr_P.d_WindSpeedEPW, n_time_steps * sizeof(prec)));
		CUDA_CHECK(cudaMemcpy(weatherMgr_P.d_WindSpeedEPW, weatherMgr_Host.WindSpeedEPW, n_time_steps * sizeof(prec), cudaMemcpyHostToDevice));

		CUDA_CHECK(cudaMalloc((void**)&weatherMgr_P.d_humidiyEPW, n_time_steps * sizeof(prec)));
		CUDA_CHECK(cudaMemcpy(weatherMgr_P.d_humidiyEPW, weatherMgr_Host.humidiyEPW, n_time_steps * sizeof(prec), cudaMemcpyHostToDevice));

		CUDA_CHECK(cudaMalloc((void**)&weatherMgr_P.d_precipitationEPW, n_time_steps * sizeof(prec)));
		CUDA_CHECK(cudaMemcpy(weatherMgr_P.d_precipitationEPW, weatherMgr_Host.precipitationEPW, n_time_steps * sizeof(prec), cudaMemcpyHostToDevice));

		// Soil Data
		CUDA_CHECK(cudaMalloc((void**)&weatherMgr_P.d_Depth_soil_EPW, N_soil_EPW * sizeof(prec)));
		CUDA_CHECK(cudaMemcpy(weatherMgr_P.d_Depth_soil_EPW, weatherMgr_Host.Depth_soil_EPW, N_soil_EPW * sizeof(prec), cudaMemcpyHostToDevice));

		CUDA_CHECK(cudaMalloc((void**)&weatherMgr_P.d_T_soil_EPW, N_soil_EPW * 12 * sizeof(prec))); // nSoil x 12
		CUDA_CHECK(cudaMemcpy(weatherMgr_P.d_T_soil_EPW, weatherMgr_Host.T_soil_EPW, N_soil_EPW * 12 * sizeof(prec), cudaMemcpyHostToDevice));
		// 分配设备内存并复制 WeatherManager_P

		// 复制 WeatherManager_P 到设备端
		WeatherPManager& weatherMgr_Host = *(stateP.WeatherManager_P);
		WeatherPManager weatherMgr_Device = weatherMgr_Host; // 假设 WeatherPManager 的成员已经是设备指针
		CUDA_CHECK(cudaMalloc((void**)&stateP.d_WeatherManager_P, sizeof(WeatherPManager)));
		CUDA_CHECK(cudaMemcpy(stateP.d_WeatherManager_P, &weatherMgr_Device, sizeof(WeatherPManager), cudaMemcpyHostToDevice));

	}
	catch (...) {
		std::cerr << "Error during CUDA memory allocation or memcpy." << std::endl;
		return;
	}

	// Optionally, perform additional CUDA operations or initializations here

	// Optionally, print success message
	std::cout << "EPW data imported successfully. Location: " << weatherMgr_Host.location << std::endl;
}

// copyParamsToCUDA 函数
void copyParamsToCUDA(PUWGState& stateP) {

	// Initialize ManagerStimulationP
	StimulationManager& stim_manager = *(stateP.ManagerStimulation);
	StimulationManagerP& stim_managerP = *(stateP.ManagerStimulationP);

	int n_pixel = stim_manager.n_pixel;
	int n_time_steps = stim_manager.n_time_steps;

	int numHourSim = stim_manager.n_time_steps; // 假设 numHourSim 对应于 n_time_steps
	// 计算数组大小
	size_t arraySize = numHourSim * n_pixel * sizeof(prec);
	// 分配设备内存并初始化为 0.0
	CUDA_CHECK(cudaMalloc((void**)&stim_managerP.d_canTempL, arraySize));
	CUDA_CHECK(cudaMemset(stim_managerP.d_canTempL, 0, arraySize));
	CUDA_CHECK(cudaMalloc((void**)&stim_managerP.d_canLSTL, arraySize));
	CUDA_CHECK(cudaMemset(stim_managerP.d_canLSTL, 0, arraySize));
	CUDA_CHECK(cudaMalloc((void**)&stim_managerP.d_EnergyTotalL, arraySize));
	CUDA_CHECK(cudaMemset(stim_managerP.d_EnergyTotalL, 0, arraySize));
	CUDA_CHECK(cudaMalloc((void**)&stim_managerP.d_ElecTotalL, arraySize));
	CUDA_CHECK(cudaMemset(stim_managerP.d_ElecTotalL, 0, arraySize));
	CUDA_CHECK(cudaMalloc((void**)&stim_managerP.d_Q_elecHeatingL, arraySize));
	CUDA_CHECK(cudaMemset(stim_managerP.d_Q_elecHeatingL, 0, arraySize));
	CUDA_CHECK(cudaMalloc((void**)&stim_managerP.d_Q_elecCoolingL, arraySize));
	CUDA_CHECK(cudaMemset(stim_managerP.d_Q_elecCoolingL, 0, arraySize));
	CUDA_CHECK(cudaMalloc((void**)&stim_managerP.d_COMFAL, arraySize));
	CUDA_CHECK(cudaMemset(stim_managerP.d_COMFAL, 0, arraySize));
	CUDA_CHECK(cudaMalloc((void**)&stim_managerP.d_canRHumL, arraySize));
	CUDA_CHECK(cudaMemset(stim_managerP.d_canRHumL, 0, arraySize));
	CUDA_CHECK(cudaMalloc((void**)&stim_managerP.d_canWindL, arraySize));
	CUDA_CHECK(cudaMemset(stim_managerP.d_canWindL, 0, arraySize));

	// Copy scalar variables directly
	copyScalarToDevice(stim_managerP.d_month, stim_manager.month);
	copyScalarToDevice(stim_managerP.d_day, stim_manager.day);
	copyScalarToDevice(stim_managerP.d_nday, stim_manager.nday);
	copyScalarToDevice(stim_managerP.d_julian, stim_manager.julian);
	copyScalarToDevice(stim_managerP.d_hoyInitial, stim_manager.hoyInitial);
	copyScalarToDevice(stim_managerP.d_hoyFinal, stim_manager.hoyFinal);
	copyScalarToDevice(stim_managerP.d_n_pixel, stim_manager.n_pixel);
	copyScalarToDevice(stim_managerP.d_n_time_steps, stim_manager.n_time_steps);
	copyScalarToDevice(stim_managerP.d_Forced_u_friction, stim_manager.Forced_u_friction);
	copyScalarToDevice(stim_managerP.d_ratioEffEnergy, stim_manager.Default_ratioEffEnergy);

	// Allocate and copy array variables to device
	allocateAndCopy(stim_managerP.d_heightBld, stim_manager.heightBld, n_pixel);
	allocateAndCopy(stim_managerP.d_coverBld, stim_manager.coverBld, n_pixel);
	allocateAndCopy(stim_managerP.d_ratioHW, stim_manager.ratioHW, n_pixel);
	allocateAndCopy(stim_managerP.d_coverGrass, stim_manager.coverGrass, n_pixel);
	allocateAndCopy(stim_managerP.d_coverTree, stim_manager.coverTree, n_pixel);
	//allocateAndCopy(stim_managerP.d_numSecondOneStep, stim_manager.numSecondOneStep, n_pixel);
	//allocateAndCopy(stim_managerP.d_autosize, stim_manager.autosize, n_pixel);
	allocateAndCopy(stim_managerP.d_waterFrac, stim_manager.waterFrac, n_pixel);
	allocateAndCopy(stim_managerP.d_heightTree, stim_manager.heightTree, n_pixel);
	allocateAndCopy(stim_managerP.d_waterdeep, stim_manager.waterdeep, n_pixel);
	allocateAndCopy(stim_managerP.d_LAI, stim_manager.LAI, n_pixel);

	// Buildings parameters
	allocateAndCopy(stim_managerP.d_buildings_101, stim_manager.buildings_101, n_pixel * DataGlobalConstants::MAX_BUILD_COFIG_TUPLES);
	allocateAndCopy(stim_managerP.d_buildings_102, stim_manager.buildings_102, n_pixel * DataGlobalConstants::MAX_BUILD_COFIG_TUPLES);
	allocateAndCopy(stim_managerP.d_buildings_103, stim_manager.buildings_103, n_pixel * DataGlobalConstants::MAX_BUILD_COFIG_TUPLES);
	allocateAndCopy(stim_managerP.d_buildings_energy_elecMult, stim_manager.buildings_energy_elecMult, n_pixel * DataGlobalConstants::MAX_BUILD_COFIG_TUPLES);
	allocateAndCopy(stim_managerP.d_buildings_energy_otherMult, stim_manager.buildings_energy_otherMult, n_pixel * DataGlobalConstants::MAX_BUILD_COFIG_TUPLES);
	allocateAndCopy(stim_managerP.d_buildings_popPerSqM, stim_manager.buildings_popPerSqM, n_pixel * DataGlobalConstants::MAX_BUILD_COFIG_TUPLES);
	allocateAndCopy(stim_managerP.d_zone, stim_manager.zone, n_pixel);

	// Allocate and copy new default parameters (floats)
	allocateAndCopy(stim_managerP.d_f_mix_hvac2street, stim_manager.f_mix_hvac2street, n_pixel);
	allocateAndCopy(stim_managerP.d_Q_total_occ, stim_manager.Q_total_occ, n_pixel);
	allocateAndCopy(stim_managerP.d_fQ_lat_occ, stim_manager.fQ_lat_occ, n_pixel);
	allocateAndCopy(stim_managerP.d_fQrad_occ, stim_manager.fQrad_occ, n_pixel);
	allocateAndCopy(stim_managerP.d_fQrad_equip, stim_manager.fQrad_equip, n_pixel);
	allocateAndCopy(stim_managerP.d_fQrad_light, stim_manager.fQrad_light, n_pixel);
	allocateAndCopy(stim_managerP.d_charlength, stim_manager.charlength, n_pixel);
	allocateAndCopy(stim_managerP.d_albedoRoad, stim_manager.albedoRoad, n_pixel);
	allocateAndCopy(stim_managerP.d_thicknessRoad, stim_manager.thicknessRoad, n_pixel);
	allocateAndCopy(stim_managerP.d_condThermalRoad, stim_manager.condThermalRoad, n_pixel);
	allocateAndCopy(stim_managerP.d_cVolumnRoad, stim_manager.cVolumnRoad, n_pixel);
	allocateAndCopy(stim_managerP.d_coverVegRural, stim_manager.coverVegRural, n_pixel);
	allocateAndCopy(stim_managerP.d_albedoVeg, stim_manager.albedoVeg, n_pixel);
	allocateAndCopy(stim_managerP.d_Q_sen_anth, stim_manager.Q_sen_anth, n_pixel);
	allocateAndCopy(stim_managerP.d_urbanBoundaryHeightStable, stim_manager.urbanBoundaryHeightStable, n_pixel);
	allocateAndCopy(stim_managerP.d_urbanBoundaryHeightUnstable, stim_manager.urbanBoundaryHeightUnstable, n_pixel);
	allocateAndCopy(stim_managerP.d_refHeight, stim_manager.refHeight, n_pixel);
	allocateAndCopy(stim_managerP.d_tempStationHeight, stim_manager.tempStationHeight, n_pixel);
	allocateAndCopy(stim_managerP.d_windStationHeight, stim_manager.windStationHeight, n_pixel);
	allocateAndCopy(stim_managerP.d_circCoeff, stim_manager.circCoeff, n_pixel);
	allocateAndCopy(stim_managerP.d_exCoeff, stim_manager.exCoeff, n_pixel);
	allocateAndCopy(stim_managerP.d_windMin, stim_manager.windMin, n_pixel);
	allocateAndCopy(stim_managerP.d_heightAvgObstacle_RS, stim_manager.heightAvgObstacle_RS, n_pixel);
	//allocateAndCopy(stim_managerP.d_aspectRatioBld, stim_manager.aspectRatioBld, n_pixel);
	allocateAndCopy(stim_managerP.d_streetOrientation, stim_manager.streetOrientation, n_pixel);
	//allocateAndCopy(stim_managerP.d_default_LAI, stim_manager.default_LAI, n_pixel);

	// Allocate and copy new default parameters (ints)
	allocateAndCopy(stim_managerP.d_numLayerUBL, stim_manager.numLayerUBL, n_pixel);
	allocateAndCopy(stim_managerP.d_dayThreshold, stim_manager.dayThreshold, n_pixel);
	allocateAndCopy(stim_managerP.d_nightThreshold, stim_manager.nightThreshold, n_pixel);
	allocateAndCopy(stim_managerP.d_keyNum, stim_manager.keyNum, n_pixel);

	// Handle road_beam_L and wall_beam_L
	int total_traffic = n_pixel * 3 * 24;

	// Allocate device memory
	CUDA_CHECK(cudaMalloc((void**)&stim_managerP.d_traffic_L, total_traffic * sizeof(prec)));

	// Create host-side flattened arrays
	std::vector<prec> h_traffic_flat(total_traffic);

	// Flatten the 2D arrays into 1D
	for (int t = 0; t < 24*3; ++t) {
		for (int p = 0; p < n_pixel; ++p) {
			h_traffic_flat[t * n_pixel + p] = stim_manager.traffic_L[t][p];
		}
	}
	// Copy flattened arrays to device
	CUDA_CHECK(cudaMemcpy(stim_managerP.d_traffic_L, h_traffic_flat.data(), total_traffic * sizeof(prec), cudaMemcpyHostToDevice));

	// Copy the StimulationManagerP struct to the device
	copyStructToDevice(stateP.d_ManagerStimulationP, stim_managerP, sizeof(StimulationManagerP));

	// If you have other structures like BEMData and ScheduleData, handle them similarly
	// Example:
	// copyStructToDevice(stateP.d_bemData, stim_manager.bemData, sizeof(BEMData));
	// copyStructToDevice(stateP.d_schData, stim_manager.schData, sizeof(ScheduleData));

}

// freeParams 函数
// freeParams 函数
void freeParams(PUWGState& stateP) {
	// 获取 stim_manager
	StimulationManagerP& stim_manager = *(stateP.ManagerStimulationP);

	// Free existing array parameters
	freeDeviceMemory(stim_manager.d_heightBld);
	freeDeviceMemory(stim_manager.d_coverBld);
	freeDeviceMemory(stim_manager.d_ratioHW);
	freeDeviceMemory(stim_manager.d_coverGrass);
	freeDeviceMemory(stim_manager.d_coverTree);
	//freeDeviceMemory(stim_manager.d_numSecondOneStep);
	//freeDeviceMemory(stim_manager.d_autosize);
	freeDeviceMemory(stim_manager.d_waterFrac);
	freeDeviceMemory(stim_manager.d_heightTree);
	freeDeviceMemory(stim_manager.d_waterdeep);
	freeDeviceMemory(stim_manager.d_LAI);
	freeDeviceMemory(stim_manager.d_traffic_L);

	// Buildings parameters
	freeDeviceMemory(stim_manager.d_buildings_101);
	freeDeviceMemory(stim_manager.d_buildings_102);
	freeDeviceMemory(stim_manager.d_buildings_103);
	freeDeviceMemory(stim_manager.d_buildings_energy_elecMult);
	freeDeviceMemory(stim_manager.d_buildings_energy_otherMult);
	freeDeviceMemory(stim_manager.d_buildings_popPerSqM);
	freeDeviceMemory(stim_manager.d_zone);

	// Free new default parameters (floats)
	freeDeviceMemory(stim_manager.d_f_mix_hvac2street);
	freeDeviceMemory(stim_manager.d_Q_total_occ);
	freeDeviceMemory(stim_manager.d_fQ_lat_occ);
	freeDeviceMemory(stim_manager.d_fQrad_occ);
	freeDeviceMemory(stim_manager.d_fQrad_equip);
	freeDeviceMemory(stim_manager.d_fQrad_light);
	freeDeviceMemory(stim_manager.d_charlength);
	freeDeviceMemory(stim_manager.d_albedoRoad);
	freeDeviceMemory(stim_manager.d_thicknessRoad);
	freeDeviceMemory(stim_manager.d_condThermalRoad);
	freeDeviceMemory(stim_manager.d_cVolumnRoad);
	freeDeviceMemory(stim_manager.d_coverVegRural);
	freeDeviceMemory(stim_manager.d_albedoVeg);
	freeDeviceMemory(stim_manager.d_Q_sen_anth);
	freeDeviceMemory(stim_manager.d_urbanBoundaryHeightStable);
	freeDeviceMemory(stim_manager.d_urbanBoundaryHeightUnstable);
	freeDeviceMemory(stim_manager.d_refHeight);
	freeDeviceMemory(stim_manager.d_tempStationHeight);
	freeDeviceMemory(stim_manager.d_windStationHeight);
	freeDeviceMemory(stim_manager.d_circCoeff);
	freeDeviceMemory(stim_manager.d_exCoeff);
	freeDeviceMemory(stim_manager.d_windMin);
	freeDeviceMemory(stim_manager.d_heightAvgObstacle_RS);
	//freeDeviceMemory(stim_manager.d_aspectRatioBld);
	freeDeviceMemory(stim_manager.d_streetOrientation);
	//freeDeviceMemory(stim_manager.d_default_LAI);

	// Free new default parameters (ints)
	freeDeviceMemory(stim_manager.d_numLayerUBL);
	freeDeviceMemory(stim_manager.d_dayThreshold);
	freeDeviceMemory(stim_manager.d_nightThreshold);
	freeDeviceMemory(stim_manager.d_keyNum);
	// 释放新添加的保存数组
	freeDeviceMemory(stim_manager.d_canTempL);
	freeDeviceMemory(stim_manager.d_EnergyTotalL);
	freeDeviceMemory(stim_manager.d_ElecTotalL);
	freeDeviceMemory(stim_manager.d_canLSTL);
	freeDeviceMemory(stim_manager.d_COMFAL);
	freeDeviceMemory(stim_manager.d_Q_elecHeatingL);
	freeDeviceMemory(stim_manager.d_Q_elecCoolingL);
	freeDeviceMemory(stim_manager.d_canRHumL);
	freeDeviceMemory(stim_manager.d_canWindL);
	// Free the StimulationManagerP struct itself
	freeDeviceMemory(stateP.d_ManagerStimulationP);

	// If you have other structures like BEMData and ScheduleData, free them similarly
	// Example:
	// freeDeviceMemory(stim_manager.d_bemData);
	// freeDeviceMemory(stim_manager.d_schData);
}

// Function to Create and Assign ElementP Instances
__device__ void create_element(
	const BEMData* d_bemData,
	int iBEM,
	int jBEM,
	int zone,
	int element_idx,
	ElementP& element
) {
	// Assign scalar fields
	element.name_idx = BEMFetch::fetchEI(d_bemData, iBEM, jBEM, zone, element_idx, ii::E::I::name_idx);
	element.albedo = BEMFetch::fetchEF(d_bemData, iBEM, jBEM, zone, element_idx, ii::E::F::albedo);
	element.emissivity = BEMFetch::fetchEF(d_bemData, iBEM, jBEM, zone, element_idx, ii::E::F::emissivity);
	element.veg_frac = BEMFetch::fetchEF(d_bemData, iBEM, jBEM, zone, element_idx, ii::E::F::veg_frac);
	element.T_init = BEMFetch::fetchEF(d_bemData, iBEM, jBEM, zone, element_idx, ii::E::F::T_init);
	element.flag_horizontal = BEMFetch::fetchEI(d_bemData, iBEM, jBEM, zone, element_idx, ii::E::I::flag_horizontal);
	element.n_materials = BEMFetch::fetchEI(d_bemData, iBEM, jBEM, zone, element_idx, ii::E::I::n_materials);

	// Fetch and copy material_indices
	int10 material_indices_temp = BEMFetch::fetchELI10(d_bemData, iBEM, jBEM, zone, element_idx, ii::E::LI10::material_indices);
	copyInt10ToArray(material_indices_temp, element.material_indices, MAX_LAYERS);

	// Fetch and copy layer_thicknessL
	float10 layer_thicknessL_temp = BEMFetch::fetchELF10(d_bemData, iBEM, jBEM, zone, element_idx, ii::E::LF10::layer_thicknessL);
	copyFloat10ToArray(layer_thicknessL_temp, element.layer_thicknessL, MAX_LAYERS);

	// Fetch and copy layerThermalCondL
	float10 layerThermalCondL_temp = BEMFetch::fetchELF10(d_bemData, iBEM, jBEM, zone, element_idx, ii::E::LF10::layerThermalCondL);
	copyFloat10ToArray(layerThermalCondL_temp, element.layerThermalCondL, MAX_LAYERS);

	// Fetch and copy layerVolHeatL
	float10 layerVolHeatL_temp = BEMFetch::fetchELF10(d_bemData, iBEM, jBEM, zone, element_idx, ii::E::LF10::layerVolHeatL);
	copyFloat10ToArray(layerVolHeatL_temp, element.layerVolHeatL, MAX_LAYERS);

	// Fetch and copy layerTempL
	float10 layerTempL_temp = BEMFetch::fetchELF10(d_bemData, iBEM, jBEM, zone, element_idx, ii::E::LF10::layerTempL);
	copyFloat10ToArray(layerTempL_temp, element.layerTempL, MAX_LAYERS);
}

// 插值计算强制参数的设备函数
__device__ void interpole_force_param(
	P_UCMDef& UCM,                    // 传入引用以便修改UCM的属性
	int iPixel,
	int iStepSimTime,
	prec numHourOneStep,
	prec numHourSimTime,
	prec windMin,
	StimulationManagerP* stimP,
	const WeatherPManager* weatherMgr_P,
	P_Weather& weather  // 修改为传入 P_Weather 的引用
) {
	prec numHourAfterStart = iStepSimTime * numHourOneStep;
	int numPixels = stimP->d_n_pixel;
	int numHourAfterStartCeilLow = static_cast<int>(ceilf(numHourAfterStart)) - 1;

	if (numHourAfterStart > (numHourSimTime - 1)) {
		weather.Lhorizon = weatherMgr_P->d_LHorizonEPW[numHourAfterStartCeilLow];
		weather.T_air = weatherMgr_P->d_TairKEPW[numHourAfterStartCeilLow];
		weather.K_dif = weatherMgr_P->d_DifEPW[numHourAfterStartCeilLow];
		weather.K_dir = weatherMgr_P->d_DirEPW[numHourAfterStartCeilLow];
		weather.windSpeed = max(weatherMgr_P->d_WindSpeedEPW[numHourAfterStartCeilLow], windMin);
		weather.Pb = weatherMgr_P->d_PbEPW[numHourAfterStartCeilLow];
	}
	else {
		int numHourAfterStartCeil = static_cast<int>(ceilf(numHourAfterStart));
		prec infra_lower = weatherMgr_P->d_LHorizonEPW[numHourAfterStartCeilLow];
		prec infra_upper = weatherMgr_P->d_LHorizonEPW[numHourAfterStartCeil];
		prec temp_lower = weatherMgr_P->d_TairKEPW[numHourAfterStartCeilLow];
		prec temp_upper = weatherMgr_P->d_TairKEPW[numHourAfterStartCeil];
		prec dif_lower = weatherMgr_P->d_DifEPW[numHourAfterStartCeilLow];
		prec dif_upper = weatherMgr_P->d_DifEPW[numHourAfterStartCeil];
		prec dir_lower = weatherMgr_P->d_DirEPW[numHourAfterStartCeilLow];
		prec dir_upper = weatherMgr_P->d_DirEPW[numHourAfterStartCeil];
		prec wind_lower = max(weatherMgr_P->d_WindSpeedEPW[numHourAfterStartCeilLow], windMin);
		prec wind_upper = max(weatherMgr_P->d_WindSpeedEPW[numHourAfterStartCeil], windMin);
		prec pres_lower = weatherMgr_P->d_PbEPW[numHourAfterStartCeilLow];
		prec pres_upper = weatherMgr_P->d_PbEPW[numHourAfterStartCeil];

		prec delta_hour = static_cast<prec>(numHourAfterStartCeil - numHourAfterStartCeilLow);
		prec fraction = numHourAfterStart - static_cast<prec>(numHourAfterStartCeilLow);

		weather.Lhorizon = ((infra_upper - infra_lower) / delta_hour) * fraction + infra_lower;
		weather.T_air = ((temp_upper - temp_lower) / delta_hour) * fraction + temp_lower;
		weather.K_dif = ((dif_upper - dif_lower) / delta_hour) * fraction + dif_lower;
		weather.K_dir = ((dir_upper - dir_lower) / delta_hour) * fraction + dir_lower;
		/*weather.K_dif		=0.0;
		weather.K_dir	=0.0;*/
		weather.windSpeed = ((wind_upper - wind_lower) / delta_hour) * fraction + wind_lower;
		//weather.windSpeed = 4.0;
		weather.Pb = ((pres_upper - pres_lower) / delta_hour) * fraction + pres_lower;
	}

	// 统一更新剩余的参数
	weather.windDir = weatherMgr_P->d_WindDirEPW[numHourAfterStartCeilLow];
	weather.hum = weatherMgr_P->d_humidiyEPW[numHourAfterStartCeilLow];
	weather.RH = weatherMgr_P->d_RH_EPW[numHourAfterStartCeilLow];
	weather.precipitation = weatherMgr_P->d_precipitationEPW[numHourAfterStartCeilLow];
}

// 更新日期和时间的设备函数
__device__ void update_date(
	prec& secDay,
	prec numSecondOneStep,
	int& day,
	int& julian,
	int& month,
	int& hourDay
) {
	// 增加秒数
	secDay += numSecondOneStep;

	// 检查是否跨天
	if (secDay >= 3600.0 * 24.0) {
		day += 1;
		julian += 1;
		secDay -= 3600.0 * 24.0;  // 减去一天的秒数，避免累积误差
		const int dateOfEachMonthL[12] = { 0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334 };

		// 遍历每个月，检查是否需要增加月份
		for (int j = 0; j < 12; j++) {
			if (julian == dateOfEachMonthL[j]) {
				month += 1;
				day = 1;
				break;  // 假设每个 julian 只匹配一个月份
			}
		}
	}

	// 处理时间步长错误
	if (secDay > 3600.0 * 24.0) {
		hourDay = -1;  // 表示错误
	}
	else {
		hourDay = static_cast<int>(floorf(secDay / 3600.0));  // 0 - 23 时
	}
}

class fluxT {
public:

	// Add exe_L_calc as a public static device method
	__device__ static void exe_L_calc(
		prec vf_floor2sky, prec vf_wall2sky, prec roadShad,
		prec Lhorizon, prec epsilon_road, prec epsilon_wall,
		prec T_road, prec T_wall,
		prec& L_rec_road, prec& L_rec_wall)
	{
		// Calculate view factors
		prec vf_floor2wall = 1.0 - vf_floor2sky;
		prec vf_wall2loor = vf_wall2sky;

		// Calculate radiation from sky to road, considering wall-to-road radiation exchange
		prec L_sky2road = epsilon_road * vf_floor2sky * (1.0 - roadShad) * (
			Lhorizon - _sigma * pow(T_road, 4.0)
			);

		prec L_wall2road = (1.0 - roadShad) * epsilon_wall * epsilon_road * _sigma * vf_floor2wall * (
			pow(T_wall, 4.0) - pow(T_road, 4.0)
			);

		L_rec_road = L_sky2road + L_wall2road; // Total radiation received by the road

		// Calculate radiation from sky to wall, considering road-to-wall radiation exchange
		prec L_sky2wall = epsilon_wall * vf_wall2sky * (
			Lhorizon - _sigma * pow(T_wall, 4.0)
			);

		prec L_road2wall = (1.0 - roadShad) * epsilon_wall * epsilon_road * _sigma * vf_wall2loor * (
			pow(T_road, 4.0) - pow(T_wall, 4.0)
			);

		L_rec_wall = L_sky2wall + L_road2wall; // Total radiation received by the wall
	}

	__device__ static void singleBEcalc(
		P_refBEM* refBEML,          // Array of reference BEM data
		BuildingP* BuildingL,        // Array of BuildingP structures
		ElementP* ElementMassL,      // Array of ElementMassP structures
		ElementP* ElementWallL,      // Array of ElementWallP structures
		ElementP* ElementRoofL,      // Array of ElementRoofP structures
		int j,                        // Building index
		//int iPixel,                   // Pixel index
		//int num_nonzero,              // Number of non-zero elements
		prec waterTemp,              // Water temperature
		prec Pb,                     // Atmospheric pressure
		prec secDay,                 // Seconds elapsed in the day
		prec canTemp,                // Canopy temperature
		prec heightBld,              // Building height
		prec ratioHW,                // Height-to-width ratio
		prec coverBld,               // Building coverage
		prec canopyHum               // Canopy humidity
	) {
		const prec epsilon = 1e-6;
		// Constants (define appropriately)
		//const prec cstT_nightStart = 22.0;          // Example value in hours
		//const prec cstT_nightEnd = 6.0;             // Example value in hours
		//const prec cstT__latentHeatEvap = 2501000.0; // J/kg
		//const prec cstT__cAir = 1005.0;             // J/(kg·K)

		// Retrieve BEM data
		P_refBEM BEM = refBEML[j];
		int BLD_building_idx = BEM.BLD_building_idx;
		int Element_mass_idx = BEM.Element_mass_idx;
		int Element_wall_idx = BEM.Element_wall_idx;
		int Element_roof_idx = BEM.Element_roof_idx;

		// Retrieve Building data
		BuildingP bld = BuildingL[BLD_building_idx];

		// Initialize variables
		bld.q_cool_consump_perfloor = 0.0;
		bld.q_heat_consump_perfloor = 0.0;
		bld.nFloor = max(heightBld / bld.heightFloor, 1.0); // Compute number of floors
		prec q_sen = 0.0;
		bld.q_cool_consump = 0.0;
		bld.q_heat_consump = 0.0;
		bld.q_sen_waste = 0.0;
		prec q_dehum = 0.0;

		// Air density
		prec airDensity = moist_air_density(Pb, bld.indoor_temp, bld.indoor_hum); // kg/m3
		prec evapEff = 1.0;

		// Total ventilation volumetric flow rate [m3 s-1]
		prec fluxAirVent = bld.Ventilation * bld.nFloor;
		prec fluxAirInfil = bld.Infiltration * heightBld / 3600.0; // AC/H -> [m3 s-1]

		// Retrieve Element temperatures
		int numFirstZero = findFirstZeroIndexPlusOne(ElementWallL[Element_wall_idx].layerTempL, MAX_LAYER_MAT);
		prec T_wall = ElementWallL[Element_wall_idx].layerTempL[numFirstZero - 1];
		prec fluxHotWater = BEM.fluxHotWater_perfloor * bld.nFloor / 3600.0; // L/(hr·m²) -> [L/(s·m²)]
		numFirstZero = findFirstZeroIndexPlusOne(ElementRoofL[Element_roof_idx].layerTempL, MAX_LAYER_MAT);
		prec T_ceil = ElementRoofL[Element_roof_idx].layerTempL[numFirstZero - 1];
		prec T_mass = ElementMassL[Element_mass_idx].layerTempL[0];
		prec T_indoor = bld.indoor_temp;
		prec T_can = canTemp;

		// 计算归一化外立面面积 fFacadeArea [m²/m²(bld)] = ratioHW [无量纲] / coverBld [无量纲]
		prec fFacadeArea = ratioHW / coverBld;
		// 计算归一化墙面面积 fWallArea [m²墙面/m²(bld)] = fFacadeArea [m²/m²(bld)] * (1.0 - bld.ratioGlaze [无量纲])
		prec fWallArea = fFacadeArea * (1.0 - bld.ratioGlaze);
		// 计算归一化窗户面积 fWinArea [m²窗户/m²(bld)] = fFacadeArea [m²/m²(bld)] * bld.ratioGlaze [无量纲]
		prec fWinArea = fFacadeArea * bld.ratioGlaze;
		// 计算归一化质量面积 fMassArea [无量纲] = 2.0 * bld.nFloor [无量纲] - 1.0 [无量纲]
		prec fMassArea = 2.0 * bld.nFloor - 1.0;

		// Determine night/day set points
		int isEqualNightStart = (abs((secDay / 3600.0) - _nightStart) < epsilon) ? 1 : 0;
		prec T_cool_set = 0.0;
		prec T_heat_set = 0.0;

		if ((secDay / 3600.0 < _nightEnd) || ((secDay / 3600.0 >_nightStart) || isEqualNightStart)) {
			T_cool_set = bld.T_cool_set_night;
			T_heat_set = bld.T_heat_set_night;
			bld.q_heating_inner = bld.q_heating_inner_night_perfloor * bld.nFloor;
		}
		else {
			T_cool_set = bld.T_cool_set_day;
			T_heat_set = bld.T_heat_set_day;
			bld.q_heating_inner = bld.q_heating_inner_day_perfloor * bld.nFloor;
		}

		// Indoor convection heat transfer coefficients
		prec h_conv_wall = 3.076;
		prec h_conv_mass = 3.076;

		// Check temperature limits
		const prec T_limit_upper = 373.15; // 100°C in Kelvin
		const prec T_limit_lower = 223.15; // -50°C in Kelvin

		// Assign coefficients based on temperatures
		prec h_conv_ceil = 0.0;
		if (T_ceil > T_indoor) {
			h_conv_ceil = 0.948;
		}
		else {
			h_conv_ceil = 4.040;
		}

		// q_winTrans：窗户的太阳辐射透射热量，单位为 W/m²
		// 计算方式：墙体接收的短波辐射能力（W/m²） × 太阳热透射系数（无单位，代表通过窗户传入的太阳能比例） × 归一化窗户面积（）
		prec q_winTrans = ElementWallL[Element_wall_idx].K_receive * bld.SHGC * fWinArea;

		// q_lat_infil：渗透热量，单位为 W/m²
		// 计算方式：渗透体积流量（m/s） × 空气密度（kg/m³） × 蒸发潜热（J/kg） × (冠层湿度 - 室内湿度)（无单位）
		prec q_lat_infil = fluxAirInfil * airDensity * LATENT_HEAT_EVAP * (canopyHum - bld.indoor_hum);

		// q_lat_vent：通风潜热，单位为 W/m²
		// 计算方式：通风体积流量（m/s） × 空气密度（kg/m³） × 蒸发潜热（J/kg） × (冠层湿度 - 室内湿度)（无单位）
		prec q_lat_vent = fluxAirVent * airDensity * LATENT_HEAT_EVAP * (canopyHum - bld.indoor_hum);

		// q_lat_innerLoad：内部潜热负荷，单位为 W/m²
		// 计算方式：建筑内部供暖的总热量（W/m²） × 潜热与总内部热量的比例（无单位）
		prec q_lat_innerLoad = bld.q_heating_inner * bld.ratio_Q_lat2inner;

		// Cooling and heating demands
		prec q_sen_cool_demand = max(
			fWallArea * h_conv_wall * (T_wall - T_cool_set) +
			fMassArea * h_conv_mass * (T_mass - T_cool_set) +
			fWinArea * bld.U_value * (T_can - T_cool_set) +
			h_conv_ceil * (T_ceil - T_cool_set) +
			bld.q_heating_inner +
			fluxAirInfil * airDensity * _cAir * (T_can - T_cool_set) +
			fluxAirVent * airDensity * _cAir * (T_can - T_cool_set) +
			q_winTrans,
			0.0
		);

		prec q_sen_heat_demand = max(
			-(
				fWallArea * h_conv_wall * (T_wall - T_heat_set) +
				fMassArea * h_conv_mass * (T_mass - T_heat_set) +
				fWinArea * bld.U_value * (T_can - T_heat_set) +
				h_conv_ceil * (T_ceil - T_heat_set) +
				bld.q_heating_inner +
				fluxAirInfil * airDensity * _cAir * (T_can - T_heat_set) +
				fluxAirVent * airDensity * _cAir * (T_can - T_heat_set) +
				q_winTrans
				),
			0.0
		);

		// HVAC 系统
		// 如果感热冷却需求大于 0 且冠层温度高于 288.0 K (15℃)，则进行制冷处理
		if ((q_sen_cool_demand > 0.0) && (canTemp > 288.0)) {
			// fluxAirCoolDemand：制冷所需的空气体积流量，单位为 m³/s
			// 计算公式：感热冷却需求（W/m²） / (空气密度（kg/m³） × 空气比热容（J/(kg·K)） × (室内温度（K） - 283.15 K))
			prec fluxAirCoolDemand = q_sen_cool_demand / (airDensity * _cAir * (T_indoor - 283.15));

			// q_dehum_demand：除湿需求热量，单位为 W/m²
			// 计算公式：最大制冷空气体积流量（m³/s） × 空气密度（kg/m³） × 蒸发潜热（J/(kg·K)） × (室内湿度 - 目标湿度)
			prec q_dehum_demand = max(fluxAirCoolDemand * airDensity * (bld.indoor_hum - 0.9 * 0.0078) * LATENT_HEAT_EVAP, 0.0);

			// total_cool_demand：总制冷需求，单位为 W/m²
			// 计算公式：感热冷却需求（W/m²） + 除湿需求热量（W/m²）
			prec total_cool_demand = q_sen_cool_demand + q_dehum_demand;

			// 如果总制冷需求超过了制冷系统的额定容量，则进行缩放
			if (total_cool_demand > (bld.Q_cooling_capacity_rated * bld.nFloor)) {
				// scale：缩放比例，无单位
				// 计算公式：制冷系统额定容量（W/m²） / 总制冷需求（W/m²）
				prec scale = (bld.Q_cooling_capacity_rated * bld.nFloor) / total_cool_demand;

				// 缩放制冷空气体积流量
				fluxAirCoolDemand *= scale;

				// 缩放感热冷却需求
				q_sen_cool_demand *= scale;

				// 缩放除湿需求热量
				q_dehum_demand *= scale;
			}

			// q_dehum：实际除湿热量，单位为 W/m²
			// 计算公式：实际制冷空气体积流量（m³/s） × 空气密度（kg/m³） × 蒸发潜热（J/kg） × (室内湿度 - 目标湿度)
			prec q_dehum = fluxAirCoolDemand * airDensity * LATENT_HEAT_EVAP * (bld.indoor_hum - 0.9 * 0.0078);

			// bld.q_cool_consump：制冷能耗，单位为 W/m²
			// 计算公式：max(感热冷却需求（W/m²） + 除湿需求热量（W/m²）， 0.0) / 调整后的性能系数（COP）
			bld.q_cool_consump = max(q_sen_cool_demand + q_dehum_demand, 0.0) / bld.cop_adj;

			// 根据冷却系统类型处理废热
			// 如果冷却系统类型为 'AIR'（空气冷却）
			if (bld.condtype_idx == 0) { // 'AIR'
				// bld.q_sen_waste：感热废热，单位为 W/m²
				// 计算公式：max(感热冷却需求（W/m²） + 除湿需求热量（W/m²）， 0.0) + 制冷能耗（W/m²）
				bld.q_sen_waste = max(q_sen_cool_demand + q_dehum_demand, 0.0) + bld.q_cool_consump;

				// bld.latWaste：潜热废热，单位为 W（空气冷却系统不产生潜热废热）
				bld.q_lat_waste = 0.0;
			}
			// 如果冷却系统类型为 'WATER'（水冷却）
			else if (bld.condtype_idx == 1) { // 'WATER'
				// bld.q_sen_waste：感热废热，单位为 W/m²
				// 计算公式：max(感热冷却需求（W/m²） + 除湿需求热量（W/m²）， 0.0) + 制冷能耗（W/m²） × (1.0 - 蒸发效率)
				bld.q_sen_waste = max(q_sen_cool_demand + q_dehum_demand, 0.0) + bld.q_cool_consump * (1.0 - evapEff);

				// bld.latWaste：潜热废热，单位为 W/m²
				// 计算公式：max(感热冷却需求（W/m²） + 除湿需求热量（W/m²）， 0.0) + 制冷能耗（W/m²） × 蒸发效率
				bld.q_lat_waste = max(q_sen_cool_demand + q_dehum_demand, 0.0) + bld.q_cool_consump * evapEff;
			}
		}
		// 如果感热供暖需求大于 0 且冠层温度低于 288.0 K，则进行制热处理
		else if ((q_sen_heat_demand > 0.0) && (canTemp < 288.0)) {
			// q_sen：实际感热供暖需求，单位为 W/m²
			// 计算公式：min(感热供暖需求（W/m²）, 建筑供暖能力（W/m²） × 楼层数)
			prec q_sen = min(q_sen_heat_demand, bld.heat_cap * bld.nFloor);

			// q_heat_consump：制热能耗，单位为 W/m²
			// 计算公式：实际感热供暖需求（W/m²） / 有效供暖效率（efftiveHeat）
			bld.q_heat_consump = q_sen / bld.efftiveHeat;

			// bld.q_sen_waste：感热废热，单位为 W/m²
			// 计算公式：制热能耗（W/m²） - 实际感热供暖需求（W/m²）
			bld.q_sen_waste = bld.q_heat_consump - q_sen;

			// 平均每层的制热能耗，单位为 W/m²
			// 计算公式：制热能耗（W/m²） / 楼层数
			bld.q_heat_consump_perfloor = bld.q_heat_consump / bld.nFloor;

			// 设置除湿热量为 0，因为制热模式下不需要除湿
			q_dehum = 0.0;
			bld.q_lat_waste = 0.0;
			// 设置感热冷却需求为 0，因为当前为制热模式
			q_sen_cool_demand = 0.0;
		}

		// Indoor temperature and humidity evolution
		prec q_inner_total = bld.q_heating_inner + q_winTrans + q_sen - q_sen_cool_demand;
		prec q_ext_total = (
			T_wall * fWallArea * h_conv_wall +
			T_mass * fMassArea * h_conv_mass +
			T_ceil * h_conv_ceil +
			T_can * fWinArea * bld.U_value +
			T_can * fluxAirInfil * airDensity * _cAir +
			T_can * fluxAirVent * airDensity * _cAir
			);
		prec H_total = (
			fWallArea * h_conv_wall +
			fMassArea * h_conv_mass +
			h_conv_ceil +
			fWinArea * bld.U_value +
			fluxAirInfil * airDensity * _cAir +
			fluxAirVent * airDensity * _cAir
			);
		bld.indoor_temp = (q_ext_total + q_inner_total) / H_total;
		bld.indoor_hum = (
			bld.indoor_hum + (numSecondOneStep / (airDensity * LATENT_HEAT_EVAP * heightBld)) *
			(q_lat_innerLoad + q_lat_infil + q_lat_vent - q_dehum)
			);

		// Update indoor relative humidity using psychrometrics
		PsychrometricsResult psychResult = psychrometrics(bld.indoor_temp, bld.indoor_hum, Pb);
		bld.indoorRhum = psychResult.phi;

		// Compute fluxes per unit element area
		// h_conv_wall（对流热传递系数）单位为 W/m²K，T_indoor（室内温度）和 T_wall（墙面温度）单位为 °C
		bld.fluxWall = h_conv_wall * (T_indoor - T_wall);  // 墙面的热通量，单位 W/m²
		// h_conv_ceil（顶部对流热传递系数）单位为 W/m²K，T_indoor（室内温度）和 T_ceil（天花板温度）单位为 °C
		bld.fluxRoof = h_conv_ceil * (T_indoor - T_ceil);  // 天花板的热通量，单位 W/m²
		// h_conv_mass（质量对流热传递系数）单位为 W/m²K，T_indoor（室内温度）和 T_mass（质量表面温度）单位为 °C
		// bld.q_heating_inner（内部加热量）单位为 W/m²，bld.f_Q_inner_rad（内部辐射分数）无单位，massArea（质量区域面积）单位为 -
		bld.fluxMass = (
			h_conv_mass * (T_indoor - T_mass) + bld.q_heating_inner * bld.ratio_Q_rad2inner / fMassArea
			);  // 质量的热通量，单位 W/m²

		//bld.q_cool_consump_perfloor = bld.q_cool_consump / bld.nFloor;
		bld.q_cool_consump_perfloor = bld.q_cool_consump / bld.nFloor;

		// 每个建筑及其水域面积的废热排放到峡谷
		const prec CpH20 = 4200.0; // CpH20：水的比热容，单位为 J/(kg·K)
		const prec T_hot = 322.15; // T_hot：热水温度，单位为 K（49°C）
		// 计算建筑的感热废热，单位为 W
		bld.q_sen_waste = (
			// 原有的感热废热
			bld.q_sen_waste +
			// (1 / 有效供暖效率 - 1) * (热水体积流量 * 水的比热容 * (热水温度 - 水温))
			(1.0 / bld.efftiveHeat - 1.0) *
			(fluxHotWater * CpH20 * (T_hot - waterTemp)) +
			// 燃气热量 * (1 - 有效供暖效率) * 楼层数
			BEM.q_gas_perfloor *
			(1.0 - bld.efftiveHeat) * bld.nFloor
			);
		//bld.q_sen_waste = 0.0;
		// 计算建筑的燃气总量，单位为 W
		bld.q_gas_perfloor = (
			// 燃气热量
			BEM.q_gas_perfloor +
			// (热水体积流量 * 水的比热容 * (热水温度 - 水温)) / 楼层数 / 有效供暖效率
			fluxHotWater * CpH20 * (T_hot - waterTemp) / bld.nFloor / bld.efftiveHeat +
			// 制热能耗
			bld.q_heat_consump_perfloor
			);

		// Write back the updated Building data
		BuildingL[BLD_building_idx] = bld;
	}

	// Add calc_windSpeed_UC as a public static method
	__device__ static void calc_windSpeed_UC(
		prec heightBld, prec canWidth, prec domainWidth,
		prec lengthRoughnessUrban, prec heighDisplacementUrban,
		prec windSpeed, prec zRef, prec windStationHeight,
		prec lengthRoughnessRural, prec Pb, prec T_can,
		prec canHum, prec q_sen, prec exCoeff,
		prec& windSpeed_Hbuilding, prec& windSpeed_Hroof,
		prec& windSpeed_Hground, prec& windSpeedExchange)
	{
		prec Cp = _cAir;
		// Calculate urban reference height
		prec zUrbRef = 2.0 * heightBld;

		// Calculate reference wind speed & canyon air density
		prec windUrbRef = windSpeed * log(zRef / lengthRoughnessRural) / log(windStationHeight / lengthRoughnessRural)
			* log(zUrbRef / lengthRoughnessUrban) / log(zRef / lengthRoughnessUrban);

		prec rhoAir = Pb / (1000.0 * 0.287042 * T_can * (1.0 + 1.607858 * canHum));

		// Friction velocity
		prec windSpeedFriction = _constVonKarman * windUrbRef / log((zUrbRef - heighDisplacementUrban) / lengthRoughnessUrban);

		// Convective scaling velocity
		prec windSpeedConvStd = pow(_gravity * max(q_sen, 0.0) * zRef / rhoAir / Cp / T_can, 1.0 / 3.0);

		prec windSpeedFrictionModified = max(windSpeedFriction, windSpeedConvStd);

		// Exchange speed
		windSpeedExchange = exCoeff * windSpeedFrictionModified;

		// Initialize wind speed variables
		windSpeed_Hbuilding = 0.0;
		windSpeed_Hroof = 0.0;
		windSpeed_Hground = 0.0;

		// Compute wind speeds at building height, roof height, and ground
		if ((heightBld / canWidth) > 0.7 || (domainWidth / canWidth) > 20.0) {
			windSpeed_Hbuilding = 0.35 * pow(heightBld / 2.0, 0.25) * windSpeed;
			windSpeed_Hroof = 0.35 * pow(heightBld, 0.25) * windSpeed;
			windSpeed_Hground = 0.35 * pow(2.0, 0.25) * windSpeed;
		}
		else if (windUrbRef < 4.0) {
			if ((heightBld / 2.0 / canWidth) < 1.5) {
				windSpeed_Hbuilding = 0.5;
			}
			else if ((heightBld / 2.0 / canWidth) > 1.5 && windUrbRef < 2.0) {
				windSpeed_Hbuilding = 1.0;
			}
			else if ((heightBld / 2.0 / canWidth) > 1.5 && windUrbRef > 2.0) {
				windSpeed_Hbuilding = 0.75 * 0.35 * pow(heightBld / 2.0, 0.25) * windUrbRef;
			}

			if ((heightBld / canWidth) < 1.5) {
				windSpeed_Hroof = 0.5;
			}
			else if ((heightBld / canWidth) > 1.5 && windUrbRef < 2.0) {
				windSpeed_Hroof = 1.0;
			}
			else if ((heightBld / canWidth) > 1.5 && windUrbRef > 2.0) {
				windSpeed_Hroof = 0.75 * 0.35 * pow(heightBld / 2.0, 0.25) * windUrbRef;
			}

			if (windUrbRef < 2.0) {
				windSpeed_Hground = 1.0;
			}
			else {
				windSpeed_Hground = 0.75 * 0.35 * pow(2.0, 0.25) * windUrbRef;
			}
		}
		else {
			prec z2 = 0.1 * pow(heightBld, 2.0) / lengthRoughnessUrban;
			windSpeed_Hroof = (windSpeedFrictionModified / _constVonKarman) * log((heightBld - heighDisplacementUrban) / lengthRoughnessUrban);
			windSpeed_Hbuilding = windSpeedFrictionModified * exp(heightBld / 2.0 / z2);
			windSpeed_Hground = windSpeedFrictionModified * exp(2.0 / z2);
		}
	}

	// 计算水温的设备函数
	__device__ static void exe_Twater_calc(
		const StimulationManagerP* stimP,
		const WeatherPManager* weatherMgr_P,
		prec& deepSoilTemp,
		prec& waterTemp,
		int month,
		int index_road2soil_UC
	) {
		// 调整月份索引
		int adjusted_month = month - 1;

		deepSoilTemp = 0.0;
		waterTemp = 0.0;
		if (weatherMgr_P->d_N_soil_EPW < 3) {  // 需要从其他结构获取 N_soil_EPW
			// 仅用于 BUBBLE/CAPITOUL/Singapore
			for (int i = 0; i < stimP->d_n_time_steps; i++) {
				deepSoilTemp += weatherMgr_P->d_TairKEPW[i];
			}
			deepSoilTemp /= static_cast<prec>(stimP->d_n_time_steps);  // 计算平均温度
			waterTemp = deepSoilTemp - 10.0;  // 计算水体的估算温度
		}
		else {
			// 根据土壤深度和月份来设定土壤温度
			deepSoilTemp = weatherMgr_P->d_T_soil_EPW[index_road2soil_UC * 12 + adjusted_month];
			waterTemp = weatherMgr_P->d_T_soil_EPW[2 * 12 + adjusted_month];
		}
	}

	__device__ static void solarangles(
		int  month,
		int  day,
		prec secDay,          // seconds elapsed since 0:00
		prec canAspect_UC,    // 街谷高宽比
		prec lonEPW,          // 经度 (°E >0)
		prec latEPW,          // 纬度 (°N >0)
		prec gmtHourCorrEPW,  // 时区 (北京=+8)
		int& date,           // [out] 年积日 (0‑364/365)
		prec& zenith,         // [out] 天顶角 (rad)
		prec& azimuth,        // [out] 方位角   (rad, 0=N, 顺时针)
		prec& heightAngle,     // [out] 高度角   (rad)
		prec& tanzen,
		prec& critOrient
	)
	{
		//--------------------------------------------------
		// 1. UT（小时 0‑24）
		//--------------------------------------------------
		prec ut = fmodf(secDay / 3600.0f, 24.0f);
		if (ut < 0) ut += 24.0f;  // 保证非负

		//--------------------------------------------------
		// 2. 年积日
		//--------------------------------------------------
		static const int doyOffset[12] = { 0,31,59,90,120,151,181,212,243,273,304,334 };
		date = day + doyOffset[month - 1] - 1;           // 0‑364/365

		//--------------------------------------------------
		// 3. 分数年份 γ (rad)
		//    γ = 2π/365 · (day‑1 + (hour‑12)/24)
		//--------------------------------------------------
		prec gamma = 2.0f * E_PI / 365.0f *
			(static_cast<prec>(date) + (ut - 12.0f) / 24.0f);

		//--------------------------------------------------
		// 4. 方程时 EqTime (min)
		//--------------------------------------------------
		prec eqtime = 229.18f * (
			0.000075f
			+ 0.001868f * cosf(gamma)
			- 0.032077f * sinf(gamma)
			- 0.014615f * cosf(2.0f * gamma)
			- 0.040849f * sinf(2.0f * gamma));

		//--------------------------------------------------
		// 5. 太阳赤纬 δ (rad)
		//--------------------------------------------------
		prec decl = 0.006918f
			- 0.399912f * cosf(gamma)
			+ 0.070257f * sinf(gamma)
			- 0.006758f * cosf(2.0f * gamma)
			+ 0.000907f * sinf(2.0f * gamma)
			- 0.002697f * cosf(3.0f * gamma)
			+ 0.001480f * sinf(3.0f * gamma);

		//--------------------------------------------------
		// 6. 真太阳时 TST (min)  &  时角 HA (rad)
		//--------------------------------------------------
		prec timeOffset = eqtime - 4.0f * lonEPW + 60.0f * gmtHourCorrEPW;  // min
		prec tstMin = secDay / 60.0f + timeOffset;                      // min
		prec ha = (tstMin / 4.0f - 180.0f) * (E_PI / 180.0f);       // rad

		//--------------------------------------------------
		// 7. 天顶角 / 高度角
		//--------------------------------------------------
		prec latRad = latEPW * (E_PI / 180.0f);
		prec cosZen = sinf(latRad) * sinf(decl) + cosf(latRad) * cosf(decl) * cosf(ha);
		zenith = acosf(cosZen);
		heightAngle = asinf(cosZen);   // 或  = π/2 - zenith

		//--------------------------------------------------
		// 8. 方位角 (0°=北, 顺时针)
		//--------------------------------------------------
		prec cosAz = (sinf(heightAngle) * sinf(latRad) - sinf(decl)) /
			(cosf(heightAngle) * cosf(latRad));
		cosAz = min(max(cosAz, -1.0f), 1.0f);       // 数值安全

		prec azDeg = acosf(cosAz) * 180.0f / E_PI;     // 0‑180
		if (ha < 0.0f)
			azimuth = (180.0f - azDeg) * (E_PI / 180.0f);
		else
			azimuth = (180.0f + azDeg) * (E_PI / 180.0f);

		//--------------------------------------------------
		// 9. 临界街区角 (若仍需)
		//--------------------------------------------------
		if (fabsf(0.5f * E_PI - zenith) < 1e-6f)
			tanzen = tanf(0.5f * E_PI - copysignf(1e-6f, 0.5f * E_PI - zenith));
		else if (fabsf(zenith) < 1e-6f)
			tanzen = 1e-6f;
		else
			tanzen = tanf(zenith);

		critOrient =
			asinf(min(fabsf(1.0f / tanzen) / canAspect_UC, 1.0f));
	}

	// ───────── 1. 城市/建筑（墙、屋顶等）────────────────
	__device__ static ElementP exe_Tsrf_calc_urban(
		ElementP element,                       // 要更新的单元
		int       numFirstZero,                  // 导热层数
		prec      T_air,                        // 参考气温
		prec      windSpeed,                    // 参考风速
		int       boundCond_1q2T,               // 边界条件
		prec      q_inner,                      // 内向热流 (若有)
		prec      deepSoilTemp)                 // 深层土温 / 室温
	{
		/* ---------- 复制必要字段 ---------- */
		prec albedo = element.albedo;
		prec K_receive = element.K_receive;
		prec Lhorizon = element.Lhorizon;

		prec layerTempL[MAX_LAYER_MAT];
		for (int i = 0; i < MAX_LAYER_MAT; ++i) layerTempL[i] = element.layerTempL[i];

		// 计算对流换热系数
		prec H_conv = 5.8 + 3.7 * windSpeed;

		/* ---------- 表面能量收支 ---------- */
		prec K_abs = (1.0 - albedo) * K_receive;
		prec q_lat_srf = 0.0;
		prec q_sen_srf = H_conv * (layerTempL[0] - T_air);
		prec q_ext_srf = K_abs + Lhorizon - q_lat_srf - q_sen_srf;

		/* ---------- 一维导热 ---------- */
		prec new_layerTempL[MAX_LAYER_MAT];
		Conduction(numFirstZero, q_ext_srf, boundCond_1q2T, deepSoilTemp, q_inner,
			layerTempL, element.layerVolHeatL, element.layerThermalCondL,
			element.layer_thicknessL, new_layerTempL);

		/* ---------- 写回 ---------- */
		element.H_conv = H_conv;
		element.K_abs = K_abs;
		element.q_lat_srf = q_lat_srf;
		element.q_sen_srf = q_sen_srf;
		element.q_ext_srf = q_ext_srf;
		element.T_gnd_C = new_layerTempL[0];
		element.T_int = new_layerTempL[numFirstZero - 1];
		for (int i = 0; i < numFirstZero; ++i) element.layerTempL[i] = new_layerTempL[i];

		return element;
	}

	// ───────── 2. 水体（河道 / 湖面等）────────────────
	__device__ static ElementP exe_Tsrf_calc_water(
		ElementP element,
		int       numFirstZero,
		prec      hum, prec T_air, prec windSpeed,
		int       boundCond_1q2T,
		prec      q_inner,
		prec      waterdeep,
		prec      deepSoilTemp,
		prec      Pb)           // 大气压 (kPa)
	{
		prec albedo = element.albedo;
		prec K_receive = element.K_receive;
		prec Lhorizon = element.Lhorizon;

		prec layerTempL[MAX_LAYER_MAT];
		for (int i = 0; i < MAX_LAYER_MAT; ++i) layerTempL[i] = element.layerTempL[i];

		/* ---------- 对流 ---------- */
		prec H_conv = 5.8 + 3.7 * windSpeed;

		/* ---------- 潜热 & 显热 ---------- */
		// 饱和蒸汽压、比湿等与 Python 版一致
		prec es = 0.611 * exp(17.27 * (layerTempL[0] - 273.15) / (237.3 + (layerTempL[0] - 273.15)));   // kPa
		prec Pw = (hum * Pb / 1000.0) / (0.621945 + hum);                                           // kPa
		prec Pws = saturation_pressure(T_air - 273.15);                                              // kPa
		prec phi = Pw / Pws * 100.0;                                                                 // %
		prec ea = 0.611 * exp(17.27 * (T_air - 273.15) / (237.3 + (T_air - 273.15))) / 100.0 * phi;     // kPa
		prec qs = 0.622 * es / 101.3;
		prec rhoAir = 101325.0 / (287.04 * (layerTempL[0] + 0.61 * qs));
		prec qa = 0.622 * ea / 101.3;

		prec q_lat_srf = rhoAir * 2.43e6 * 1.4e-3 * windSpeed * (qs - qa);
		prec q_sen_srf = 1.2 * 1013.0 * 1.4e-3 * windSpeed * (layerTempL[0] - T_air);

		/* ---------- 透光吸收 ---------- */
		prec n = 1.1925 * powf(waterdeep, -0.424f);
		prec K_abs = (1.0 - albedo) * K_receive * (0.45 + (1.0 - 0.45) * (1.0 - exp(-n)));

		/* ---------- 净热流 ---------- */
		prec q_ext_srf = -q_sen_srf + K_abs + Lhorizon - q_lat_srf;

		/* ---------- 传热求温度 ---------- */
		prec new_layerTempL[MAX_LAYER_MAT];
		Conduction(numFirstZero, q_ext_srf, boundCond_1q2T, deepSoilTemp, q_inner,
			layerTempL, element.layerVolHeatL, element.layerThermalCondL,
			element.layer_thicknessL, new_layerTempL);

		element.H_conv = H_conv;
		element.K_abs = K_abs;
		element.q_lat_srf = q_lat_srf;
		element.q_sen_srf = q_sen_srf;
		element.q_ext_srf = q_ext_srf;
		element.T_gnd_C = new_layerTempL[0];
		element.T_int = new_layerTempL[numFirstZero - 1];
		for (int i = 0; i < numFirstZero; ++i) element.layerTempL[i] = new_layerTempL[i];

		return element;
	}

	// ───────── 3. 农田 / 土壤 / 绿地 ────────────────────
	__device__ static ElementP exe_Tsrf_calc_road(
		ElementP element,
		int       numFirstZero,
		prec      hum, prec T_air, prec windSpeed,
		int       boundCond_1q2T,
		prec      q_inner,
		prec      albedoVeg,
		prec      f_lat_grass,
		prec      f_lat_tree,
		prec      deepSoilTemp,
		prec      Pb,
		prec      precipitation,
		prec      road_tree_coverage,
		prec      road_grass_coverage)
	{
		/* ---------- 拷贝数据 ---------- */
		prec albedo = element.albedo;
		prec veg_frac = element.veg_frac;
		prec waterThk = element.waterThickness;

		prec K_receive = element.K_receive;
		prec Lhorizon = element.Lhorizon;

		prec layerTempL[MAX_LAYER_MAT];
		for (int i = 0; i < MAX_LAYER_MAT; ++i) layerTempL[i] = element.layerTempL[i];

		/* ---------- 空气密度 & 对流 ---------- */
		prec rhoAir = Pb / (1000.0 * 0.287042 * T_air * (1.0 + 1.607858 * hum));
		prec H_conv = 5.8 + 3.7 * windSpeed;

		/* ---------- 土壤水膜蒸发 ---------- */
		prec eEvap = 0.0;
		if (waterThk > 0.0) {
			prec qtsat = qsat(layerTempL[0], Pb);
			const prec CONST_COLBURN = powf((0.713f / 0.621f), (2.0f / 3.0f));
			eEvap = H_conv * CONST_COLBURN * rhoAir * (qtsat - hum) /
				DENSITY_WATER / C_AIR;

			waterThk = fminf(waterThk + numSecondOneStep *
				(precipitation - eEvap), MAX_FILM_WATER_DEPTH);
			waterThk = fmaxf(waterThk, 0.0);
		}

		prec q_lat_soil = eEvap * DENSITY_WATER * LATENT_HEAT_EVAP;

		/* ---------- 植被辐射收支 ---------- */
		prec K_abs = ((1.0 - veg_frac) * (1.0 - albedo) +
			veg_frac * (1.0 - albedoVeg)) * K_receive;

		prec q_lat_veg2air = 0.0, q_sen_veg2air = 0.0;
		if (road_tree_coverage >= 0.0 && road_grass_coverage >= 0.0) {
			q_lat_veg2air = road_grass_coverage * (1.0 - albedoVeg) * f_lat_grass * K_receive
				+ road_tree_coverage * (1.0 - albedoVeg) * f_lat_tree * K_receive;

			q_sen_veg2air = road_grass_coverage * (1.0 - albedoVeg) * (1.0 - f_lat_grass) * K_receive
				+ road_tree_coverage * (1.0 - albedoVeg) * (1.0 - f_lat_tree) * K_receive;
		}
		else {
			q_lat_veg2air = veg_frac * (1.0 - albedoVeg) * f_lat_grass * K_receive;
			q_sen_veg2air = veg_frac * (1.0 - albedoVeg) * (1.0 - f_lat_grass) * K_receive;
		}

		/* ---------- 总潜热/显热/净热 ---------- */
		prec q_lat_srf = q_lat_soil + q_lat_veg2air;
		prec q_sen_srf = q_sen_veg2air + H_conv * (layerTempL[0] - T_air);

		prec q_ext_srf = K_abs + Lhorizon - q_lat_srf - q_sen_srf;

		/* ---------- 传热 ---------- */
		prec new_layerTempL[MAX_LAYER_MAT];
		Conduction(numFirstZero, q_ext_srf, boundCond_1q2T, deepSoilTemp, q_inner,
			layerTempL, element.layerVolHeatL, element.layerThermalCondL,
			element.layer_thicknessL, new_layerTempL);

		/* ---------- 写回 ---------- */
		element.H_conv = H_conv;
		element.waterThickness = waterThk;
		element.K_abs = K_abs;
		element.q_lat_srf = q_lat_srf;
		element.q_sen_srf = q_sen_srf;
		element.q_ext_srf = q_ext_srf;
		element.T_gnd_C = new_layerTempL[0];
		element.T_int = new_layerTempL[numFirstZero - 1];
		for (int i = 0; i < numFirstZero; ++i) element.layerTempL[i] = new_layerTempL[i];

		return element;
	}

};

class LVHSDefT {
public:

	__device__ static inline void roughness(
		prec lamda,            // LAI
		prec beta,             // SAI
		prec z_top_canopy_m,   // 植被冠层高度
		prec z_horizon_m,      // 地平面高度 (通常 0)
		prec& Zd,              // [out] 零位移高度
		prec& Zo               // [out] 动力粗糙度
	) {
		const prec usuh_max = 0.3;
		const prec cr = 0.3;
		const prec cs = 0.003;
		const prec cw = 2.0;
		const prec cd1 = 7.5;

		prec psih = log(cw) - 1.0 + 1.0 / cw; // Raupach 1994 eq5
		prec temp1 = sqrt(cs + cr * (lamda + beta) * 0.5);
		prec usuh = temp1 < usuh_max ? temp1 : usuh_max;
		prec temp2 = sqrt(cd1 * (lamda + beta)); // eq8
		prec h2 = z_top_canopy_m - z_horizon_m;

		if (temp2 > 50.0)
			Zd = h2;
		else
			Zd = h2 * (1.0 - (1.0 - exp(-temp2)) / temp2); // eq8

		prec exp_arg = -constVonKarmen / usuh - psih;
		if (fabs(exp_arg) > 50.0)
			Zo = h2;
		else
			Zo = h2 * (1.0 - Zd / h2) * exp(exp_arg); // eq4
	}

	// ========== 1. OutDryBulbTempAt ==========
	__device__ static inline prec OutDryBulbTempAt(prec OutDryBulbTemp, prec Z)
	{
		const prec SiteTempGradient = 0.0065;     // [K/m]
		const prec EarthRadius = 6356000.0;       // [m]
		const prec WeatherFileTempModCoeff = 0.0097499976990250859;
		const prec BaseTemp = OutDryBulbTemp + WeatherFileTempModCoeff;
		prec LocalOutDryBulbTemp = 0.0;

		if (SiteTempGradient == 0.0)
			LocalOutDryBulbTemp = OutDryBulbTemp;
		else if (Z <= 0.0)
			LocalOutDryBulbTemp = BaseTemp;
		else
			LocalOutDryBulbTemp = BaseTemp - SiteTempGradient * EarthRadius * Z / (EarthRadius + Z);

		return LocalOutDryBulbTemp;
	}

	// ========== 2. SetWindSpeedAt ==========
	__device__ static inline prec SetWindSpeedAt(prec SiteWindBLHeight, prec WindSpeed, prec Heights)
	{
		const prec WeatherFileWindModCoeff = 1.5836;
		const prec SiteWindExp = 0.33;

		prec LocalWindSpeed = 0.0;

		if (SiteWindExp == 0.0)
		{
			LocalWindSpeed = WindSpeed;
		}
		else
		{
			prec fac = WindSpeed * WeatherFileWindModCoeff * pow(SiteWindBLHeight, -SiteWindExp);
			prec Z = Heights;
			if (Z <= 0.0)
				LocalWindSpeed = 0.0;
			else
				LocalWindSpeed = fac * pow(Z, SiteWindExp);
		}
		return LocalWindSpeed;
	}

	__device__
		static void CalSiteWindBLHeight(int BuildingNumbers,
			prec& SiteWindBLHeight,
			prec& SiteWindExp)
	{
		switch (BuildingNumbers) {
		case 1:  // COUNTRY
			SiteWindExp = 0.14;
			SiteWindBLHeight = 270.0;
			break;
		case 2:  // SUBURBS
			SiteWindExp = 0.22;
			SiteWindBLHeight = 370.0;
			break;
		case 3:  // CITY
			SiteWindExp = 0.33;
			SiteWindBLHeight = 460.0;
			break;
		case 4:  // OCEAN
			SiteWindExp = 0.10;
			SiteWindBLHeight = 210.0;
			break;
		case 5:  // URBAN
			SiteWindExp = 0.22;
			SiteWindBLHeight = 370.0;
			break;
		default: // fallback
			SiteWindExp = 0.22;
			SiteWindBLHeight = 370.0;
			break;
		}
	}

	//---------------------------------------------------------------------
	//  make(): build a new P_LVHSDef instance with defaults identical to
	//  the Python constructor. Only `flag_HVeg` is required; everything
	//  else is internally assigned.
	//---------------------------------------------------------------------
	__device__ static P_LVHSDef make(int flag_HVeg)
	{
		P_LVHSDef out{}; // zero initialise entire struct

		//------------------- 1. Fixed numeric constants ---------------//
		const prec Z_TOP = 5.0;
		const prec RADIUS_CANOPY = 0.6;
		const prec SOIL_MOISTURE = 0.2;
		const prec EPSILON_LW_GND = 0.97;
		const prec EPSILON_SW_SOIL = 0.8;

		//------------------- 2. Flags & state -------------------------//
		out.flag_HVeg = flag_HVeg;
		out.BeginEnvrnFlag = true;

		//------------------- 3. Meteorology (defaults) ---------------//
		out.windSpeed = 1.0;     // m s‑1
		out.OutDryBulbTemp = 20.0;    // °C

		//------------------- 4. Geometry & canopy --------------------//
		out.RoughSurf = 4;          // MediumSmooth
		out.Z_top = Z_TOP;
		out.canopy_height_ratio = 0.9;
		out.canopy_radius_ratio = RADIUS_CANOPY;
		out.Height_canopy = out.Z_top * out.canopy_height_ratio;
		out.radius_canopy = out.Z_top * out.canopy_radius_ratio;

		//------------------- 5. Optical / vegetation -----------------//
		out.LAI = 5.0;
		out.SAI = 0.2;
		out.EpsilonSW_LW = EPSILON_SW_SOIL;
		out.EpsilonLW_LW = EPSILON_LW_GND;
		out.AlphaSoil = 1.0 - out.EpsilonSW_LW;
		out.AlphaLeaf = 0.2;
		out.EpsilonSW_Leaf = out.EpsilonSW_LW;
		out.EpsilonSW_Soil = out.EpsilonSW_LW;
		out.EpsilonLW_Leaf = 0.95;
		out.EpsilonLW_Soil = 0.95;

		//------------------- 6. Moisture -----------------------------//
		out.OutRelHum = 60.0;   // %
		out.StomatalResistanceMin = 180.0;  // s m‑1
		out.MoistureMaxSoil = 0.4;
		out.MoistureResidualSoil = 0.01;
		out.MoistureSoil = SOIL_MOISTURE;
		out.MoistureMeanRoot = 0.2;

		//------------------- 7. Soil physical ------------------------//
		out.SoilThickness = 0.2;
		out.Conductivity = 1.0;
		out.Density = 1252.0;
		out.SpecHeat = 1250.0;
		out.thicknessLayers = out.SoilThickness;
		out.condThermalLayers = out.Conductivity;
		out.densityLayers = out.Density;
		out.specificHeat = out.SpecHeat;

		//------------------- 8. Time step ----------------------------//
		out.NumCTFTerms = 6;
		out.TimeStepZone = 1.0 / static_cast<prec>(out.NumCTFTerms);
		out.MinutesPerTimeStep = out.TimeStepZone * 60.0;

		//------------------- 9. Temperatures -------------------------//
		out.T_surf_last = 20.0;
		out.T_surf = 20.0;
		out.T_veg_C = 20.0;
		out.T_gnd_C = 20.0;

		//------------------- 10. Environment -------------------------//
		out.Elevation = 96.0; // m
		out.StdBaroPress = 101.325 * pow(1.0 - 2.25577e-05 * out.Elevation, 5.2559) * 1000.0;

		//------------------- 11. Misc zeros --------------------------//
		out.z = out.Qsoilpart = out.Qsoilpart0 = 0.0;
		out.Chng = out.Ceng = out.RootDepth = out.TopDepth = out.depth_limit = out.Chnf = 0.0;
		out.q_sen_veg2air = out.q_lat_veg2air = out.q_sen_veg2gnd = out.q_lat_veg2gnd = 0.0;

		//------------------- 12. Building numbers & wind layer -------//
		out.BuildingNumbers = 2; // 默认“SUBURBS”
		CalSiteWindBLHeight(out.BuildingNumbers, out.SiteWindBLHeight, out.SiteWindExp);

		return out;
	}

	// 假定 roughness() 在 .cu/.hxx 里有 device 实现
	__device__ static void initCCM(
		int roughTypeSurf,      // 表面粗糙度类别
		bool flag_HVeg,         // 是否高植被
		prec SoilThickness,
		prec LAI,
		prec SAI,
		prec Z_top,
		prec& Chng,
		prec& Ceng,
		prec& RootDepth,
		prec& TopDepth,
		prec& depth_limit,
		prec& Chnf
	) {
		// 1. 土壤表面粗糙度
		prec Zo_soil = 0.0050;
		if (roughTypeSurf == VerySmooth)      Zo_soil = 0.0008;
		else if (roughTypeSurf == Smooth)          Zo_soil = 0.0010;
		else if (roughTypeSurf == MediumSmooth)    Zo_soil = 0.0015;
		else if (roughTypeSurf == MediumRough)     Zo_soil = 0.0020;
		else if (roughTypeSurf == Rough)           Zo_soil = 0.0030;

		// 2. 无量纲交换系数
		Chng = pow(constVonKarmen / log(Z_MStation / Zo_soil), 2) / numSchimdt;
		Ceng = pow(constVonKarmen / log(Z_MStation / Zo_soil), 2) / numPrandtl;

		// 3. 上下层土厚度与深度
		prec depth_fac = (161240.0 * pow(2.0, -2.3)) / 60.0;
		if (SoilThickness > 0.12)
			TopDepth = 0.06;
		else
			TopDepth = 0.5 * SoilThickness;
		RootDepth = SoilThickness - TopDepth;
		depth_limit = depth_fac * pow(TopDepth + RootDepth, 2.07);

		// 4. 植被粗糙度参数
		prec Zd = 0.0, Zo = 0.0;
		if (flag_HVeg) {
			roughness(LAI, SAI, Z_top, 0.0, Zd, Zo);  // 假设 roughness() 输出 Zd, Zo
		}
		else {
			Zd = 0.701 * pow(Z_top, 0.979);
			Zo = 0.131 * pow(Z_top, 0.997);
			if (Zo < 0.02) Zo = 0.02;
		}

		if (Z_MStation - Zd <= 0.0)
			Chnf = 0.0;
		else
			Chnf = pow(constVonKarmen / log((Z_MStation - Zd) / Zo), 2);

		// 返回：所有输出参数已赋值
	}

	__device__ static void UpdateSoilProps(
		prec Vfluxg,                   // 土壤蒸发通量 [m/s]
		prec Vfluxf,                   // 植物蒸腾通量 [m/s]
		prec MinutesPerTimeStep,       // Δt [min]
		prec& MoistureSoil,            // [in/out]
		prec& MoistureMeanRoot,        // [in/out]
		prec TopDepth,                 // [in] 表层厚度
		prec RootDepth,                // [in] 根层厚度
		prec SoilThickness,            // [in] 整体厚度
		prec MoistureMaxSoil,          // [in]
		prec MoistureResidualSoil,     // [in]
		prec& Conductivity,            // [in/out]
		prec& Density,                 // [in/out]
		prec& SpecHeat,                // [in/out]
		prec& AlphaSoil,               // [in/out]
		prec EpsilonSW_LW              // [in]
	) {
		// ① 固定常量
		const prec alpha = 23.0;
		const prec n = 1.27;
		const prec lambdda = 0.5;
		const prec SoilConductivitySaturation = 5.157e-7;
		const prec SecondsPerTimeStep = MinutesPerTimeStep * 60.0;
		const prec RatioMax = 1.0 + 0.20 * MinutesPerTimeStep / 15.0;
		const prec RatioMin = 1.0 - 0.20 * MinutesPerTimeStep / 15.0;

		const prec DryCond = Conductivity;
		const prec DryDens = Density;
		const prec DryAbsorp = EpsilonSW_LW;
		const prec DrySpecHeat = SpecHeat;

		// ② 水量收支
		MoistureSoil -= Vfluxg * SecondsPerTimeStep / TopDepth;
		MoistureMeanRoot -= Vfluxf * SecondsPerTimeStep / RootDepth;

		prec CurrentPrecipitation = 0.0;
		prec CurrentIrrigation = 0.0;
		prec CurrentRunoff = 0.0;

		// 灌溉进入表层
		MoistureSoil += CurrentIrrigation / TopDepth;

		// 简单径流判定
		if ((CurrentIrrigation + CurrentPrecipitation) > 0.5 * 0.0254 * MinutesPerTimeStep / 60.0) {
			CurrentRunoff += (CurrentIrrigation + CurrentPrecipitation - 0.5 * 0.0254 * MinutesPerTimeStep / 60.0);
			MoistureSoil -= CurrentRunoff / TopDepth;
		}

		// 超饱和→径流
		if (MoistureSoil > MoistureMaxSoil) {
			CurrentRunoff += (MoistureSoil - MoistureMaxSoil) * TopDepth;
			MoistureSoil = MoistureMaxSoil;
		}

		// ③ 顶层/根层水力导度与毛管势
		auto _rel_sat = [&](prec theta) {
			return (theta - MoistureResidualSoil) / (MoistureMaxSoil - MoistureResidualSoil);
			};

		// 顶层
		prec RelSatTop = _rel_sat(MoistureSoil);
		prec K_top = SoilConductivitySaturation * pow(RelSatTop, lambdda) *
			pow(1.0 - pow(1.0 - pow(RelSatTop, n / (n - 1.0)), (n - 1.0) / n), 2.0);
		prec psi_top = (-1.0 / alpha) * pow(pow(1.0 / RelSatTop, n / (n - 1.0)) - 1.0, 1.0 / n);

		// 根层
		prec RelSatRoot = _rel_sat(MoistureMeanRoot);
		prec K_root = SoilConductivitySaturation * pow(RelSatRoot, lambdda) *
			pow(1.0 - pow(1.0 - pow(RelSatRoot, n / (n - 1.0)), (n - 1.0) / n), 2.0);
		prec psi_root = (-1.0 / alpha) * pow(pow(1.0 / RelSatRoot, n / (n - 1.0)) - 1.0, 1.0 / n);

		// ④ 潜在垂向水流 (Darcy-Buckingham)
		prec K_avg_top = 0.5 * (K_top + K_root);

		MoistureSoil += (SecondsPerTimeStep / TopDepth) *
			((K_avg_top * (psi_top - psi_root) / TopDepth) - K_avg_top);

		// 限幅
		if (MoistureSoil >= MoistureMaxSoil) {
			MoistureSoil = 0.9999 * MoistureMaxSoil;
			CurrentRunoff += (MoistureSoil - 0.9999 * MoistureMaxSoil) * TopDepth;
		}
		if (MoistureSoil <= 1.01 * MoistureResidualSoil) {
			MoistureSoil = 1.01 * MoistureResidualSoil;
		}

		// 根层更新
		prec K_avg_root = K_root;
		if ((K_avg_root * 3600.0) <= 2.33e-7)
			K_avg_root = 0.0;

		MoistureMeanRoot += (SecondsPerTimeStep / RootDepth) *
			((K_avg_top * (psi_top - psi_root) / RootDepth) + K_avg_top - K_avg_root);

		if (MoistureMeanRoot >= MoistureMaxSoil) {
			MoistureMeanRoot = 0.9999 * MoistureMaxSoil;
			CurrentRunoff += (MoistureMeanRoot - 0.9999 * MoistureMaxSoil) * RootDepth;
		}
		if (MoistureMeanRoot <= 1.01 * MoistureResidualSoil) {
			MoistureMeanRoot = 1.01 * MoistureResidualSoil;
		}

		CurrentRunoff += K_avg_root * SecondsPerTimeStep;

		// 根层过干，用根层补表层
		if (MoistureMeanRoot <= 1.00001 * MoistureResidualSoil) {
			prec deficit = 1.00001 * MoistureResidualSoil - MoistureMeanRoot;
			MoistureSoil -= deficit * RootDepth / TopDepth;
			MoistureSoil = fmax(MoistureSoil, 1.00001 * MoistureResidualSoil);
			MoistureMeanRoot = 1.00001 * MoistureResidualSoil;
		}

		// ⑤ 更新光学参数与热物性
		prec SoilAbsorpSolar = DryAbsorp + (0.92 - DryAbsorp) * (MoistureSoil - MoistureResidualSoil) / (MoistureMaxSoil - MoistureResidualSoil);
		SoilAbsorpSolar = fmin(fmax(SoilAbsorpSolar, 0.20), 0.95);

		prec TestRatio = (1.0 - SoilAbsorpSolar) / AlphaSoil;
		TestRatio = fmin(fmax(TestRatio, RatioMin), RatioMax);
		AlphaSoil *= TestRatio;

		prec AvgMoisture = (RootDepth * MoistureMeanRoot + TopDepth * MoistureSoil) / SoilThickness;
		prec SoilDensity = DryDens + (AvgMoisture - MoistureResidualSoil) * 990.0;
		prec SoilSpecHeat = DrySpecHeat + 1900.0 * AvgMoisture;

		prec SatRatio = (AvgMoisture - MoistureResidualSoil) / (MoistureMaxSoil - MoistureResidualSoil);
		prec SoilConductivity = (DryCond / 1.15) * (1.45 * exp(4.411 * SatRatio)) / (1.0 + 0.45 * exp(4.411 * SatRatio));

		// λ
		TestRatio = SoilConductivity / Conductivity;
		TestRatio = fmin(fmax(TestRatio, RatioMin), RatioMax);
		Conductivity *= TestRatio;

		// ρ
		TestRatio = SoilDensity / Density;
		TestRatio = fmin(fmax(TestRatio, RatioMin), RatioMax);
		Density *= TestRatio;

		// c
		TestRatio = SoilSpecHeat / SpecHeat;
		TestRatio = fmin(fmax(TestRatio, RatioMin), RatioMax);
		SpecHeat *= TestRatio;

		// 所有状态量已通过引用参数完成写回，无需返回值
	}

	//---------------------------------------------------------------------
	//  set_inputs(): update selected fields. Pass NAN for parameters you
	//  wish to leave unchanged. The original struct is copied *by value*
	//  on entry; the updated copy is returned for convenient chaining.
	//---------------------------------------------------------------------
	__device__ static P_LVHSDef set_inputs(
		P_LVHSDef lvhs,
		prec OutDryBulbTemp,
		prec T_surf_last,
		prec T_surf,
		prec windSpeed,
		prec LAI,
		prec Z_top,
		prec OutRelHum,
		prec Esw_abs_veg,
		prec Esw_abs_gnd,
		prec Elw_abs_veg,
		prec Elw_abs_gnd)
	{
		lvhs.OutDryBulbTemp = OutDryBulbTemp;
		lvhs.T_surf_last = T_surf_last;
		lvhs.T_surf = T_surf;
		lvhs.windSpeed = windSpeed;
		lvhs.LAI = LAI;

		lvhs.Z_top = Z_top;
		lvhs.Height_canopy = Z_top * lvhs.canopy_height_ratio;
		lvhs.radius_canopy = Z_top * lvhs.canopy_radius_ratio;

		lvhs.OutRelHum = OutRelHum;
		lvhs.Esw_abs_tree = Esw_abs_veg;
		lvhs.Esw_abs_gnd = Esw_abs_gnd;
		lvhs.Elw_abs_tree = Elw_abs_veg;
		lvhs.Elw_abs_gnd = Elw_abs_gnd;

		return lvhs;
	}

	__device__ static void CalcCCM(P_LVHSDef& veg)
	{
		// ────────────────────────────────────────────────────────────────────────
		// 1️⃣  UNPACK – copy fields that will be *read or written* into locals.
		//     The order mirrors the Python implementation for easier diffing.
		// ────────────────────────────────────────────────────────────────────────
		// ‑‑ Frequently‑used geometry & canopy / soil properties
		const int   roughTypeSurf = veg.RoughSurf;
		const prec  height_canopy = veg.Height_canopy;
		const prec  z = veg.z;
		const prec  LAI = veg.LAI;
		const prec  SAI = veg.SAI;
		const prec  Z_top = veg.Z_top;
		const prec  SoilThickness = veg.SoilThickness;

		// ‑‑ Radiation / thermo‑physical constants & site forcing
		prec  SiteWindBLHeight = veg.SiteWindBLHeight;
		const prec  windSpeed_forcing = veg.windSpeed;
		const prec  OutDryBulbTemp = veg.OutDryBulbTemp;
		const prec  OutRelHum = veg.OutRelHum;
		const prec  StdBaroPress = veg.StdBaroPress;
		const prec  Esw_abs_tree = veg.Esw_abs_tree;
		const prec  Esw_abs_gnd = veg.Esw_abs_gnd;
		const prec  Elw_abs_tree = veg.Elw_abs_tree;
		const prec  Elw_abs_gnd = veg.Elw_abs_gnd;

		// ‑‑ Soil / hydrology state
		prec MoistureSoil = veg.MoistureSoil;
		prec MoistureMeanRoot = veg.MoistureMeanRoot;
		const prec MoistureMaxSoil = veg.MoistureMaxSoil;
		const prec MoistureResidualSoil = veg.MoistureResidualSoil;
		prec AlphaSoil = veg.AlphaSoil;
		prec Conductivity = veg.Conductivity;
		prec Density = veg.Density;
		prec SpecHeat = veg.SpecHeat;
		const prec T_surf_last = veg.T_surf_last;
		const prec T_surf = veg.T_surf;
		const prec condThermalLayer = veg.condThermalLayers;
		const prec thicknessLayer = veg.thicknessLayers;

		// ‑‑ Vegetation / optical
		const prec epsilonFol = veg.EpsilonLW_Leaf;
		const prec epsilonGnd = veg.EpsilonLW_Soil;
		const prec StomatalResistanceMin = veg.StomatalResistanceMin;

		// ‑‑ Exchange coefficients & flags
		bool BeginEnvrnFlag = veg.BeginEnvrnFlag;
		prec Chng = veg.Chng;
		prec Ceng = veg.Ceng;
		prec RootDepth = veg.RootDepth;
		prec TopDepth = veg.TopDepth;
		prec depth_limit = veg.depth_limit;
		prec Chnf = veg.Chnf;
		const bool flag_HVeg = veg.flag_HVeg;

		// ‑‑ Time‑step / constants objects
		const prec MinutesPerTimeStep = veg.MinutesPerTimeStep;
		const prec EpsilonSW_LW = veg.EpsilonSW_LW;

		// ────────────────────────────────────────────────────────────────────────
		// 2️⃣  CORE ALGORITHM – mathematical logic preserved verbatim.
		// ────────────────────────────────────────────────────────────────────────

		// (a) Derived geometric quantities
		const prec z_mpt2top_canopy = height_canopy * 0.5;      // canopy mid‑point

		// (b) Initialise canopy & soil meta‑data on first call
		if (BeginEnvrnFlag)
		{
			initCCM(
				roughTypeSurf,
				flag_HVeg,
				SoilThickness,
				LAI,
				SAI,
				Z_top,
				Chng,
				Ceng,
				RootDepth,
				TopDepth,
				depth_limit,
				Chnf);
		}

		// (c) Update soil hydraulic / thermal properties
		prec VfluxLeaf = 0.0;  // transpiration flux [m s‑1]
		prec VfluxSoil = 0.0;

		LVHSDefT::UpdateSoilProps(
			VfluxSoil,
			VfluxLeaf,
			MinutesPerTimeStep,
			MoistureSoil,
			MoistureMeanRoot,
			TopDepth,
			RootDepth,
			SoilThickness,
			MoistureMaxSoil,
			MoistureResidualSoil,
			Conductivity,
			Density,
			SpecHeat,
			AlphaSoil,
			EpsilonSW_LW);

		// (d) Meteorological forcing & canopy air temps (°C ↔ K)
		const prec E_SW_tree = Esw_abs_tree;
		const prec E_SW_gnd = Esw_abs_gnd;
		const prec E_LW_tree = Elw_abs_tree;
		const prec E_LW_gnd = Elw_abs_gnd;

		// background air temperature profile (°C)
		prec Tg_old_C = OutDryBulbTempAt(OutDryBulbTemp, z);
		prec Tf_old_C = Tg_old_C;               // initial leaf temp = ground‑air temp
		prec Ta_C = Tg_old_C;               // air temp at canopy ref.

		// convert to Kelvin
		prec Tg_K = Tg_old_C + KelvinConv;
		prec Tf_K = Tf_old_C + KelvinConv;
		prec Ta_K = Ta_C + KelvinConv;

		// (1) 基本气象量 -------------------------------------------------------
		prec RH = OutRelHum;
		if (flag_HVeg)
			RH = 100.0 + (RH - 100.0) * exp(-5.5 * z_mpt2top_canopy / Z_top);

		// canopy‑internal wind & bulk transfer coefficient
		prec windSpeed = SetWindSpeedAt(SiteWindBLHeight, windSpeed_forcing, z);
		if (windSpeed < 2.0) windSpeed = 2.0;

		prec windSpeedFol = flag_HVeg ? windSpeed * exp(-1.1 * (z_mpt2top_canopy / Z_top))
			: windSpeed;

		const prec coefTranBulk = 0.01 * (1.0 + 0.3 / windSpeedFol);

		if (flag_HVeg)
			Ta_C = Ta_C * exp(0.05 * z_mpt2top_canopy / Z_top);

		// (2) 冠层几何参数 -----------------------------------------------------
		const prec sigmaf = 0.9 - 0.7 * exp(-0.75 * LAI);
		const prec epsilonEff = flag_HVeg ? 1.0
			: epsilonFol + epsilonGnd - epsilonGnd * epsilonFol;

		// (3) 空气密度 ---------------------------------------------------------
		const prec Taf_K = (1.0 - sigmaf) * Ta_K + sigmaf * (0.3 * Ta_K + 0.6 * Tf_K + 0.1 * Tg_K);
		const prec Taf_C = Taf_K - KelvinConv;
		const prec rho_air = StdBaroPress / (constGas_of_Air * Ta_K);
		const prec rho_air_fol = StdBaroPress / (constGas_of_Air * Taf_K);
		const prec rho_air_gnd = StdBaroPress / (constGas_of_Air * Tg_K);

		const prec rho_air_can = 0.5 * (rho_air + rho_air_fol);
		const prec rho_air_soil = 0.5 * (rho_air + rho_air_gnd);

		// saturation vapour pressures (Pa)
		const prec rho_air_fol_sat = 611.2 * exp(17.67 * Tf_old_C / (Tf_old_C + KelvinConv - 29.65));
		const prec rho_air_gnd_sat = 611.2 * exp(17.67 * Tg_old_C / (Tg_old_C + KelvinConv - 29.65));

		// (4) 湿度相关变量 -----------------------------------------------------
		const prec P_air_sat = (RH * 0.01) * 611.2 * exp(17.67 * Ta_C / (Ta_K - 29.65));

		const prec theta_air_sat = (0.622 * P_air_sat) / (StdBaroPress - P_air_sat);
		const prec theta_air_fol_sat = 0.622 * rho_air_fol_sat / (StdBaroPress - rho_air_fol_sat);
		const prec theta_air_gnd_sat = 0.622 * rho_air_gnd_sat / (StdBaroPress - rho_air_gnd_sat);

		// latent heats (J kg⁻¹)
		prec q_air_fol_lat = 1.91846e6 * (Tf_K / (Tf_K - 33.91)) * (Tf_K / (Tf_K - 33.91));
		if (Tf_old_C < 0.0) q_air_fol_lat = 2.838e6;

		prec q_air_gnd_lat = 1.91846e6 * (Tg_K / (Tg_K - 33.91)) * (Tg_K / (Tg_K - 33.91));
		if (Tg_old_C < 0.0) q_air_gnd_lat = 2.838e6;

		// derivatives wrt temperature (Pa K⁻¹)
		const prec d_P_air_fol_lat = 611.2 * exp(17.67 * (Tf_old_C / (Tf_old_C + KelvinConv - 29.65))) *
			(17.67 * Tf_old_C * (-1.0) / pow(Tf_old_C + KelvinConv - 29.65, 2.0) +
				17.67 / (KelvinConv - 29.65 + Tf_old_C));

		const prec d_P_air_gnd_lat = 611.2 * exp(17.67 * (Tg_old_C / (Tg_old_C + KelvinConv - 29.65))) *
			(17.67 * Tg_old_C * (-1.0) / pow(Tg_old_C + KelvinConv - 29.65, 2.0) +
				17.67 / (KelvinConv - 29.65 + Tg_old_C));

		const prec d_theta_air_fol_lat = (0.622 * StdBaroPress) / pow(StdBaroPress - rho_air_fol_sat, 2.0) * d_P_air_fol_lat;
		const prec d_theta_air_gnd_lat = (0.622 * StdBaroPress) / pow(StdBaroPress - rho_air_gnd_sat, 2.0) * d_P_air_gnd_lat;

		// soil moisture factor
		const prec Mg = MoistureSoil / MoistureMaxSoil;

		// (5) 热阻 -------------------------------------------------------------
		const prec RAerodynamic = 1.0 / (coefTranBulk * windSpeedFol);

		const prec f1inv = fminf(1.0, (0.004 * E_SW_tree + 0.005) / (0.81 * (0.004 * E_SW_tree + 1.0)));
		const prec f1 = 1.0 / f1inv;

		const prec f2inv = (MoistureMaxSoil == MoistureResidualSoil) ? 1.0e10
			: (MoistureMeanRoot - MoistureResidualSoil) / (MoistureMaxSoil - MoistureResidualSoil);
		const prec f2 = 1.0 / f2inv;

		const prec gd = flag_HVeg ? 0.0003 : 0.0;
		const prec f3 = 1.0 / exp(-gd * (rho_air_fol_sat - P_air_sat));

		const prec RStomatal = StomatalResistanceMin * f1 * f2 * f3 / LAI;
		const prec RCombine = RAerodynamic / (RAerodynamic + RStomatal);

		// (6) 各种系数 ---------------------------------------------------------
		prec numRichardson = 2.0 * _gravity * Z_MStation * (Taf_C - Tg_old_C) /
			((Taf_K + Tg_K) * windSpeedFol * windSpeedFol);

		prec Gammah = 1.0;
		if (numRichardson < 0.0)
			Gammah = powf((1.0f - 16.0f * numRichardson), -0.5f);
		else
		{
			if (numRichardson >= 0.19) numRichardson = 0.19;
			Gammah = powf((1.0f - 5.0f * numRichardson), -0.5f);
		}

		prec Chg, Ceg;
		if (Chnf <= 0.0 || flag_HVeg)
		{
			Chg = Gammah * Chng;
			Ceg = Gammah * Ceng;
		}
		else
		{
			Chg = Gammah * ((1.0 - sigmaf) * Chng + sigmaf * Chnf);
			Ceg = Gammah * ((1.0 - sigmaf) * Ceng + sigmaf * Chnf);
		}

		const prec temp1 = 1.0 - sigmaf * (0.6 * (1.0 - RCombine) + 0.1 * (1.0 - Mg));
		const prec coef_Lf = LAI * rho_air_can * coefTranBulk * q_air_fol_lat * windSpeedFol * RCombine;
		const prec coef_Lg = rho_air_soil * Ceg * q_air_gnd_lat * windSpeedFol * Mg;
		const prec coef_Hg = limitLower_coefExchange_Windless + rho_air_soil * spHeat_of_WVapor * Chg * windSpeedFol;
		const prec coef_Hf = limitLower_coefExchange_Windless + 1.1 * LAI * rho_air_can * spHeat_of_WVapor * coefTranBulk * windSpeedFol;

		// Soil conduction term
		const prec U_soil = condThermalLayer / thicknessLayer;
		const prec Qsoilpart0 = U_soil;
		prec       Qsoilpart = U_soil * (T_surf_last - T_surf);

		// Newton–Raphson loop (3 iterations)
		for (int iter = 0; iter < 3; ++iter)
		{
			const prec C1f = sigmaf * (E_SW_tree + E_LW_tree)
				+ 3.0 * sigmaf * epsilonFol * StefanBoltzmann / epsilonEff * Tf_K * Tf_K * Tf_K * Tf_K
				+ coef_Hf * (1.0 - sigmaf + 0.35 * sigmaf) * (Ta_C + KelvinConv)
				+ coef_Lf * (1.0 - sigmaf + 0.35 * sigmaf) / temp1 * theta_air_sat
				+ coef_Lf * ((0.65 * sigmaf * RCombine) / temp1 - 1.0) * (theta_air_fol_sat - Tf_K * d_theta_air_fol_lat);

			const prec C2f = 0.0; // placeholder (matches Python‑side value)

			const prec C3f = -4.0 * sigmaf * epsilonFol * StefanBoltzmann / epsilonEff * Tf_K * Tf_K * Tf_K
				+ coef_Hf * (0.65 * sigmaf - 1.0)
				+ coef_Lf * ((0.65 * sigmaf * RCombine) / temp1 - 1.0) * d_theta_air_fol_lat;

			const prec C1g = (E_SW_gnd + E_LW_gnd)
				+ 3.0 * epsilonGnd * StefanBoltzmann * Tg_K * Tg_K * Tg_K * Tg_K
				+ coef_Hg * (1.0 - sigmaf + 0.35 * sigmaf) * (Ta_C + KelvinConv)
				+ coef_Lg * (1.0 - sigmaf + 0.35 * sigmaf) / temp1 * theta_air_sat
				- coef_Lg * (theta_air_gnd_sat - Tg_K * d_theta_air_gnd_lat)
				+ coef_Lg * (0.65 * sigmaf * RCombine / temp1) * (theta_air_fol_sat - Tf_K * d_theta_air_fol_lat)
				+ Qsoilpart
				+ Qsoilpart0 * KelvinConv;

			const prec C2g = -4.0 * epsilonGnd * StefanBoltzmann * Tg_K * Tg_K * Tg_K
				- coef_Hg - coef_Lg * d_theta_air_gnd_lat - Qsoilpart0;

			const prec C3g = coef_Lg * (0.65 * sigmaf * RCombine / temp1) * d_theta_air_fol_lat
				+ 0.65 * sigmaf * coef_Hg;

			// update
			Tf_K = 0.5 * (Tf_K + (C1f * C2g - C2f * C1g) / (-C3f * C2g + C3g * C2f));
			Tg_K = 0.5 * (Tg_K + (C1f * C3g - C3f * C1g) / (-C2f * C3g + C3f * C2g));
		}

		Tf_old_C = Tf_K - KelvinConv;
		Tg_old_C = Tg_K - KelvinConv;

		// Fluxes (toward air and ground)
		const prec q_sen_veg2air = rho_air_can * spHeat_of_WVapor * coefTranBulk * LAI * windSpeedFol * RCombine * (Tf_K - Ta_K);
		const prec q_lat_veg2air = rho_air_can * q_air_fol_lat * coefTranBulk * LAI * windSpeedFol * RCombine * (theta_air_fol_sat - theta_air_sat);
		const prec q_sen_tree2gnd = rho_air_can * spHeat_of_WVapor * coefTranBulk * LAI * windSpeedFol * RCombine * (Tf_K - Tg_K);
		const prec q_lat_tree2gnd = rho_air_can * q_air_fol_lat * coefTranBulk * LAI * windSpeedFol * RCombine * (theta_air_fol_sat - theta_air_gnd_sat);

		// ────────────────────────────────────────────────────────────────────────
		// 3️⃣  WRITE‑BACK – propagate modified state back onto the struct.
		// ────────────────────────────────────────────────────────────────────────
		veg.Chng = Chng;
		veg.Ceng = Ceng;
		veg.Chnf = Chnf;
		veg.RootDepth = RootDepth;
		veg.TopDepth = TopDepth;
		veg.depth_limit = depth_limit;

		veg.MoistureSoil = MoistureSoil;
		veg.MoistureMeanRoot = MoistureMeanRoot;
		veg.AlphaSoil = AlphaSoil;
		veg.Conductivity = Conductivity;
		veg.Density = Density;
		veg.SpecHeat = SpecHeat;

		veg.q_sen_veg2air = q_sen_veg2air;
		veg.q_lat_veg2air = q_lat_veg2air;
		veg.q_sen_veg2gnd = q_sen_tree2gnd;
		veg.q_lat_veg2gnd = q_lat_tree2gnd;

		veg.T_veg_C = Tf_old_C;
		veg.T_gnd_C = Tg_old_C;

		// After first call the flag is cleared to avoid re‑initialisation next step
		veg.BeginEnvrnFlag = false;
	}

};

// UCMDefT 类定义
class UCMDefT {
public:
	// 自定义反正切函数，相当于 Taichi 中的 UCMDefT::atan
	__device__ static prec atan_custom(prec x) {
		return asin(x / sqrt(1.0 + x * x));
	}

	__device__ static UCMDisplacementRoughness displacement_n_roughness_calc_o(
			const prec heightBld,
			const prec ratioHW)
	{
		UCMDisplacementRoughness out;

		/* ---------- ① 迎风立面密度 frontDensity ---------- */
		const prec frontDensity = ratioHW / 4.0;

		/* ---------- ② 粗糙度长度 z0u， capped at 0.15 *h ---------- */
		if (frontDensity < static_cast<prec>(0.15))
			out.lengthRoughnessUrban = frontDensity * heightBld;
		else
			out.lengthRoughnessUrban = static_cast<prec>(0.15) * heightBld;

		/* ---------- ③ 位移高度 d 的分段经验式 ---------- */
		if (frontDensity < static_cast<prec>(0.05))
		{
			out.heighDisplacementUrban = static_cast<prec>(3.0) * frontDensity * heightBld;
		}
		else if (frontDensity < static_cast<prec>(0.15))
		{
			out.heighDisplacementUrban =
				(static_cast<prec>(0.15) +
					static_cast<prec>(5.5) * (frontDensity - static_cast<prec>(0.05))) * heightBld;
		}
		else if (frontDensity < static_cast<prec>(1.0))
		{
			out.heighDisplacementUrban =
				(static_cast<prec>(0.70) +
					static_cast<prec>(0.35) * (frontDensity - static_cast<prec>(0.15))) * heightBld;
		}
		else
		{
			out.heighDisplacementUrban = static_cast<prec>(0.50) * heightBld;
		}

		return out;
	}

	// displacement_n_roughness_calc 函数实现
	__device__ static UCMDisplacementRoughness displacement_n_roughness_calc(
		prec Htree, prec roofArea, prec domainWidth,
		prec treeCoverage, prec initialuDir, prec bldlength,
		prec bldWidth, prec streetOrientation, prec bldHeight
	) {
		// 根据 Kent 等人 2017 年的研究，计算位移高度和粗糙度长度
		// 常量定义
		const prec a = 3.59;  // 交错数组的最佳拟合值，正方形数组为3.59
		const prec vonKarman = 0.4;  // 冯·卡门常数
		const prec b = 0.55;  // b=1时，不考虑拖拽校正因子。对于交错数组拟合良好
		const prec CDb = 1.2;  // 立方体障碍物的标称拖拽

		// 建筑物和植被的平面面积分数
		prec buildArea = roofArea;
		prec treeArea = domainWidth * domainWidth * treeCoverage;
		prec domainArea = domainWidth * domainWidth;

		// 建筑和植被的迎风面积计算
		prec x = 90.0 - streetOrientation;
		if (x < 0.0) {
			x += 360.0;
		}
		prec y = initialuDir + x;
		while (y > 90.0) {
			y -= 90.0;
		}
		y = abs(y);

		// 将角度转换为弧度
		prec y_rad = y * E_PI / 180.0;

		prec Af_build_s = (bldlength + bldWidth) * sin(y_rad) * bldHeight;  // 建筑的迎风面积
		prec Af_veg_s = (domainWidth * treeCoverage + domainWidth) * sin(y_rad) * Htree;  // 植被的迎风面积

		// 树冠透光率（光学=二维平面透光率）
		prec P2D = 0.6;
		prec P3D = pow(P2D, 0.40);  // Guan 等人 2003，将二维平面透光率转换为三维体积透光率
		prec Pv = (-1.251 * pow(P3D, 2.0) + 0.489 * P3D + 0.803) / (CDb * b);  // Guan 等人 2000

		// 计算建筑物的平面面积比例及城市结构参数和风廓线
		prec L_roughness = (buildArea + (1.0 - P3D) * treeArea) / domainArea;  // 城市粗糙度元素的平面面积指数
		prec Z_roughness = (bldHeight * buildArea + Htree * (1.0 - P3D) * treeArea) /
			(buildArea + (1.0 - P3D) * treeArea);  // 城市粗糙度元素的平均高度

		//prec L_roughness = buildArea / domainArea;  // 城市粗糙度元素的平面面积指数
		//prec Z_roughness = (bldHeight * buildArea ) / domainArea;  // 城市粗糙度元素的平均高度

		// 包含树木的城市位移高度和粗糙度长度（Kent 2017），（MacDonald 1998）
		prec heighDisplacementUrban = Z_roughness * (1.0 + pow(a, -L_roughness) * (L_roughness - 1.0));  // 峡谷的位移高度[m]，方程23

		prec Af_build = 0.0;
		prec Af_veg = 0.0;
		if ((Z_roughness - heighDisplacementUrban) > 0.0) {
			Af_build = Z_roughness / (Z_roughness - heighDisplacementUrban) * Af_build_s;  // 考虑位移高度后的建筑迎风面积
			Af_veg = Z_roughness / (Z_roughness - heighDisplacementUrban) * Af_veg_s;  // 考虑位移高度后的植被迎风面积
		}
		else {
			Af_build = Af_build_s;
			Af_veg = Af_veg_s;
		}

		// 计算城市粗糙度长度
		prec exponent_term = -sqrt(
			(1.0 / vonKarman * vonKarman * 0.5 * b * CDb * (1.0 - heighDisplacementUrban / Z_roughness) *
				(Af_build + Pv * Af_veg) / domainArea)
		);
		prec lengthRoughnessUrban = Z_roughness * (1.0 - heighDisplacementUrban / Z_roughness) * exp(exponent_term);  // 城市粗糙度长度

		UCMDisplacementRoughness result;
		result.heighDisplacementUrban = heighDisplacementUrban;
		result.lengthRoughnessUrban = lengthRoughnessUrban;

		return result;
	}

	// ===== 辅助：计算地面→天空视域角系数 =====
	__device__ static prec calc_vf_floor2sky(prec h, prec w, prec l)
	{
		// 与 UWG 原公式一致
		prec p = (w * w) / ((w + l) * (w + l));
		prec f = (w * h) / ((w + l) * (w + l));
		prec temp1 = 2.0 * h / l;
		prec temp2 = atan_custom(temp1);
		prec temp3 = cos(temp2);
		prec temp4 = 2.0 - 4.0 / E_PI * atan_custom(temp3);
		prec vloc = temp3 * temp4;
		prec vmod = 0.1120 * p * vloc - 0.4817 * p + 0.0246 * vloc + 0.9570;
		return vloc * vmod;               // floor → sky
	}

	// make 函数实现，构建 P_UCMDef 结构体
  // ==========  2. make 构造器  ==========
	__device__ static P_UCMDef make(
		prec heightBld, prec coverBld, prec ratioHW,
		prec treeCoverage,prec grassCoverage, prec Q_sen_anth,
		prec T_init, prec Hum_init, prec windDir_init,
		prec waterFrac, prec streetOrientation,
		prec f_mix_hvac2street,
		prec heightTree)
	{
		/* ────────── ① 初始覆盖率 ────────── */
		prec coverVeg_UC = treeCoverage + grassCoverage;
		prec coverTree = treeCoverage;
		prec coverGrass = grassCoverage;

		prec q_traffic_UC = Q_sen_anth;

		prec road_grass_coverage = grassCoverage / (1.0 - coverBld);
		prec road_tree_coverage = treeCoverage / (1.0 - coverBld);
		prec roadShad_UC = min(road_tree_coverage + road_grass_coverage, 1.0);

		prec denominator = 1.0 - coverBld - coverTree - coverGrass;
		prec coverWater = waterFrac;

		prec streetOrientation_UC = streetOrientation * E_PI / 180.0;

		/* ────────── ② 建筑/街谷几何 ────────── */
		prec bldWidth = 4.0 * heightBld * coverBld / ratioHW;
		prec domainWidth_UC = bldWidth / sqrt(coverBld);
		prec canWidth_UC = domainWidth_UC - bldWidth;
		prec canAspect_UC = heightBld / canWidth_UC;

		prec facArea_UC = 4.0 * bldWidth * heightBld;
		prec roadArea_UC = domainWidth_UC * domainWidth_UC - bldWidth * bldWidth;
		prec roofArea_UC = bldWidth * bldWidth;

		/* ────────── ③ 视域角系数 ────────── */
		prec vf_floor2sky_UC = calc_vf_floor2sky(heightBld, bldWidth, canWidth_UC);

		prec vf_sky2wall = (1.0 - vf_floor2sky_UC) / 4.0;
		prec f_tmp = bldWidth * heightBld /
			((bldWidth + canWidth_UC) * (bldWidth + canWidth_UC));
		prec vf_wall2floor = (1.0 - (bldWidth * bldWidth) /
			((bldWidth + canWidth_UC) *
				(bldWidth + canWidth_UC)))
			/ f_tmp * vf_sky2wall;
		prec vf_wall2sky_UC = vf_wall2floor;

		/* 树冠顶部 → 天空 */
		prec vf_treeTop2sky;
		if (heightTree >= heightBld)
			vf_treeTop2sky = 1.0;
		else
			vf_treeTop2sky = calc_vf_floor2sky(heightBld - heightTree,
				bldWidth, canWidth_UC);

		/* ────────── ④ 初始热/湿度量 ────────── */
		prec T_air_UC = T_init;
		prec T_road_UC = T_init;
		prec T_water_UC = T_init;
		prec Hum_UC = Hum_init;

		/* ────────── ⑤ 位移高度 & 粗糙度 ────────── */
		//UCMDisplacementRoughness dispRough = displacement_n_roughness_calc(
		//	heightTree, roofArea_UC, domainWidth_UC, treeCoverage,
		//	windDir_init,
		//	bldWidth, bldWidth,
		//	streetOrientation, heightBld);

		UCMDisplacementRoughness dispRough = displacement_n_roughness_calc_o(
			heightBld,     // bldHeight
			ratioHW     // ratioHW
		);

		prec heighDisplacementUrban = dispRough.heighDisplacementUrban;
		prec lengthRoughnessUrban = dispRough.lengthRoughnessUrban;

		/* ────────── ⑥ 填充结构体 ────────── */
		P_UCMDef ucDef;

		ucDef.heightBld = heightBld;
		ucDef.ratioHW = ratioHW;
		ucDef.coverBld = coverBld;
		ucDef.f_mix_hvac2street = f_mix_hvac2street;

		ucDef.coverVeg_UC = coverVeg_UC;
		ucDef.coverTree = coverTree;
		ucDef.coverGrass = coverGrass;
		ucDef.coverRoad = 1 - coverBld;

		ucDef.q_traffic_UC = q_traffic_UC;
		ucDef.roadShad_UC = roadShad_UC;
		ucDef.coverWater = coverWater;

		ucDef.streetOrientation_UC = streetOrientation_UC;

		ucDef.K_dir_horizon_UC = 0.0;
		ucDef.K_dif_UC = 0.0;
		ucDef.beam_road_UC = 0.0;
		ucDef.beam_wall_UC = 0.0;
		ucDef.alb_road_UC = 0.0;

		ucDef.windSpeedExchange_UC = 0.0;
		ucDef.WindSpeed_UC = 0.0;

		ucDef.domainWidth_UC = domainWidth_UC;
		ucDef.canWidth_UC = canWidth_UC;
		ucDef.canAspect_UC = canAspect_UC;
		ucDef.facArea_UC = facArea_UC;
		ucDef.roadArea_UC = roadArea_UC;
		ucDef.roofArea_UC = roofArea_UC;

		ucDef.vf_floor2sky_UC = vf_floor2sky_UC;
		ucDef.vf_wall2sky_UC = vf_wall2sky_UC;
		ucDef.vf_treeTop2sky = vf_treeTop2sky;  // ★ 新增

		ucDef.T_air_UC = T_air_UC;
		ucDef.T_road_UC = T_road_UC;
		ucDef.T_water_UC = T_water_UC;
		ucDef.Hum_UC = Hum_UC;

		ucDef.heighDisplacementUrban = heighDisplacementUrban;
		ucDef.lengthRoughnessUrban = lengthRoughnessUrban;

		ucDef.q_sen_UC = 0.0;
		ucDef.q_lat_UC = 0.0;
		ucDef.q_ubl = 0.0;

		ucDef.wallTemp = 0.0;
		ucDef.roofTemp = 0.0;
		ucDef.q_sen_tree = 0.0;
		ucDef.canRHum = 0.0;
		ucDef.Tdp = 0.0;

		ucDef.heightTree = heightTree;

		return ucDef;
	}
};

// divide_road_layers 设备函数实现
__device__ void divide_road_layers(
	BEMData* d_bemData,
	ElementP* roadElement,
	int* newmatL,
	prec* newthicknessL
) {
	prec max_thickness_layer = MAX_THICKNESS_LAYER;
	prec min_thickness_layer = MIN_THICKNESS_LAYER;
	int new_n_layers = 0;
	int n_layers = roadElement->n_materials;
	const prec* layer_thicknessL = roadElement->layer_thicknessL;
	const int* material_indices = roadElement->material_indices;

	if (n_layers > 1) {
		for (int j = 0; j < n_layers; j++) {
			prec thickness = layer_thicknessL[j];
			if (thickness > max_thickness_layer) {
				prec nlayers_f = ceilf(thickness / max_thickness_layer);
				int nlayers = (int)nlayers_f;
				for (int i = 0; i < nlayers; i++) {
					if (new_n_layers < MAX_LAYER_MAT) {
						newmatL[new_n_layers] = material_indices[j];
						newthicknessL[new_n_layers] = thickness / nlayers_f;
						(new_n_layers)++;
					}
				}
			}
			else if (thickness < min_thickness_layer) {
				// 无法在 ti.func 中打印警告，CUDA 设备函数中也无法打印
				// 可选择记录或处理此情况
			}
			else {
				if (new_n_layers < MAX_LAYER_MAT) {
					newmatL[new_n_layers] = material_indices[j];
					newthicknessL[new_n_layers] = thickness;
					(new_n_layers)++;
				}
			}
		}
	}
	else {
		prec thickness = layer_thicknessL[0];
		if (thickness > max_thickness_layer) {
			prec nlayers_f = ceilf(thickness / max_thickness_layer);
			int nlayers = (int)nlayers_f;
			for (int i = 0; i < nlayers; i++) {
				if (new_n_layers < MAX_LAYER_MAT) {
					newmatL[new_n_layers] = material_indices[0];
					newthicknessL[new_n_layers] = thickness / nlayers_f;
					(new_n_layers)++;
				}
			}
		}
		else if (thickness < min_thickness_layer * 2.0) {
			for (int i = 0; i < 2; i++) {
				if (new_n_layers < MAX_LAYER_MAT) {
					newmatL[new_n_layers] = material_indices[0];
					newthicknessL[new_n_layers] = min_thickness_layer / 2.0;
					(new_n_layers)++;
				}
			}
			// 无法在 ti.func 中打印警告，CUDA 设备函数中也无法打印
		}
		else {
			for (int i = 0; i < 2; i++) {
				if (new_n_layers < MAX_LAYER_MAT) {
					newmatL[new_n_layers] = material_indices[0];
					newthicknessL[new_n_layers] = thickness / 2.0;
					(new_n_layers)++;
				}
			}
		}
	}

	// 复制 newmatL 和 newthicknessL 到 d_roadMatL 和 d_roadLayerThicknessL
	for (int i = 0; i < (new_n_layers); i++) {
		roadElement->material_indices[i] = newmatL[i];
		roadElement->layer_thicknessL[i] = newthicknessL[i];
		//d_roadMatL[iPixel * MAX_LAYER_MAT + i] = newmatL[i];
	/*	d_roadLayerThicknessL[iPixel * MAX_LAYER_MAT + i] = newthicknessL[i];*/
	}

	// 清除未使用的层
	for (int i = (new_n_layers); i < MAX_LAYER_MAT; i++) {
		roadElement->material_indices[i] = EMPTY_I;
		roadElement->layer_thicknessL[i] = EMPTY_F;
	}

}

// ElementT 结构体定义
struct ElementT {
	// 静态设备函数用于构建 P_Element 实例
	__device__ static ElementP make(
		BEMData* d_bemData,
		prec albedo,
		prec emissivity,
		const prec* layer_thicknessL, // 假设是设备内存中的数组
		const int* MaterialL,          // 假设是设备内存中的数组
		prec vegcoverage,
		prec t_init,
		int flag_horizontal,
		int name_idx
	) {
		ElementP element;

		// 初始化基本属性
		element.name_idx = name_idx;
		element.albedo = albedo;
		element.emissivity = emissivity;
		element.veg_frac = vegcoverage;
		element.T_init = t_init;
		element.flag_horizontal = flag_horizontal;

		// 计算材料数量（假设 MaterialL 已经按顺序排列，且无重复材料）
		int n_materials = 0;
		for (; n_materials < MAX_LAYER_MAT; ++n_materials) {
			if (MaterialL[n_materials] == EMPTY_I) {
				break;
			}
		}
		element.n_materials = n_materials;

		// 初始化 material_indices
		for (int i = 0; i < MAX_LAYER_MAT; ++i) {
			if (i < n_materials) {
				element.material_indices[i] = MaterialL[i];
			}
			else {
				element.material_indices[i] = EMPTY_I;
			}
		}

		// 初始化 layer_thicknessL
		for (int i = 0; i < MAX_LAYER_MAT; ++i) {
			if (i < n_materials) {
				element.layer_thicknessL[i] = layer_thicknessL[i];
			}
			else {
				element.layer_thicknessL[i] = EMPTY_F;
			}
		}

		// 初始化 layerThermalCondL
		for (int i = 0; i < MAX_LAYER_MAT; ++i) {
			if (i < n_materials) {
				int iMaterial = MaterialL[i];
				// 假设属性 0 是 thermal conductivity
				element.layerThermalCondL[i] = d_bemData->D_M_F[iMaterial * ii::M::F::numF + ii::M::F::condThermal];
			}
			else {
				element.layerThermalCondL[i] = EMPTY_F;
			}
		}

		// 初始化 layerVolHeatL
		for (int i = 0; i < MAX_LAYER_MAT; ++i) {
			if (i < n_materials) {
				int iMaterial = MaterialL[i];
				// 假设属性 1 是体积热容
				element.layerVolHeatL[i] = d_bemData->D_M_F[iMaterial * ii::M::F::numF + ii::M::F::cVolumn];
			}
			else {
				element.layerVolHeatL[i] = EMPTY_F;
			}
		}

		// 初始化 layerTempL
		for (int i = 0; i < MAX_LAYER_MAT; ++i) {
			if (i < n_materials) {
				element.layerTempL[i] = t_init;
			}
			else {
				element.layerTempL[i] = EMPTY_F;
			}
		}

		return element;
	}
};

struct RSMDefT {
	__device__ static P_RSMDef make(
		StimulationManagerP* stimP,
		prec heightAvgObstacle_RS,
		prec T_init,
		prec P_init,
		prec refHeight,
		prec urbanBoundaryHeightUnstable
	) {
		P_RSMDef rsmdef;

		// 初始化参数
		rsmdef.heightAvgObstacle_RS = heightAvgObstacle_RS;
		rsmdef.lengthRoughness_RS = 0.1 * heightAvgObstacle_RS;
		rsmdef.lengthDisplacement_RS = 0.5 * heightAvgObstacle_RS;

		// 计算层数
		int num_layers = DataGlobalConstants::NUM_MESO_MAX - 1;
		// 逐元素复制 Z_MESO 到 heightLayerMesoL_RS
		for (int i = 0; i < PUWGManager::DataGlobalConstants::NUM_MESO_MAX; ++i) {
			rsmdef.heightLayerMesoL_RS[i] = Z_MESO[i];
		}

		// 初始化 heightLayerL_RS 和 dHeightLayerL_RS
		for (int zi = 0; zi < num_layers; ++zi) {
			rsmdef.heightLayerL_RS[zi] = 0.5 * (rsmdef.heightLayerMesoL_RS[zi] + rsmdef.heightLayerMesoL_RS[zi + 1]);
			rsmdef.dHeightLayerL_RS[zi] = rsmdef.heightLayerMesoL_RS[zi + 1] - rsmdef.heightLayerMesoL_RS[zi];
		}

		// 初始化 heightLayerMesoL_RS
		for (int i = 0; i < DataGlobalConstants::NUM_MESO_MAX; ++i) {
			rsmdef.heightLayerMesoL_RS[i] = rsmdef.heightLayerMesoL_RS[i];
		}

		// 确定 indexHeightLayerRef_RS 和 indexHeightLayerUnstable_RS
		rsmdef.indexHeightLayerRef_RS = -1;
		rsmdef.indexHeightLayerUnstable_RS = -1;

		for (int iz = 0; iz < num_layers; ++iz) {
			if (rsmdef.indexHeightLayerRef_RS == -1) {
				if (rsmdef.heightLayerL_RS[iz] >= refHeight) {
					rsmdef.indexHeightLayerRef_RS = iz + 1;
				}
			}
			if (rsmdef.indexHeightLayerUnstable_RS == -1) {
				if (rsmdef.heightLayerL_RS[iz] >= urbanBoundaryHeightUnstable) {
					rsmdef.indexHeightLayerUnstable_RS = iz + 1;
				}
			}
			if (rsmdef.indexHeightLayerRef_RS != -1 && rsmdef.indexHeightLayerUnstable_RS != -1) {
				break;
			}
		}

		// 定义温度和压力剖面
		for (int i = 0; i < DataGlobalConstants::NUM_MESO_PROFILE; ++i) {
			rsmdef.tempProfileL_RS[i] = T_init;
			rsmdef.presProfileL_RS[i] = P_init;
		}

		// 计算压力剖面
		for (int iz = 1; iz < rsmdef.indexHeightLayerRef_RS; ++iz) {
			prec previous_pres = rsmdef.presProfileL_RS[iz - 1];
			prec previous_temp = rsmdef.tempProfileL_RS[iz - 1];
			prec dHeight = rsmdef.dHeightLayerL_RS[iz];
			// 假设常量定义如下（根据实际情况调整）

			prec term1 = pow(previous_pres, (_constGasDryAir / _cAir));
			prec term2 = (_gravity / _cAir) * pow(P_init, (_constGasDryAir / _cAir)) *
				(1.0 / rsmdef.tempProfileL_RS[iz] + 1.0 / previous_temp) *
				0.5 * dHeight;
			rsmdef.presProfileL_RS[iz] = pow(term1 - term2, 1.0 / (_constGasDryAir / _cAir));
		}

		// 计算实际温度剖面
		for (int iz = 0; iz < rsmdef.indexHeightLayerRef_RS; ++iz) {
			rsmdef.tempRealProfileL_RS[iz] = rsmdef.tempProfileL_RS[iz] * pow(rsmdef.presProfileL_RS[iz] / P_init,
				(_constGasDryAir / _cAir));
		}

		// 计算中心层密度剖面
		for (int iz = 0; iz < rsmdef.indexHeightLayerRef_RS; ++iz) {
			rsmdef.densityProfileCenterL_RS[iz] = rsmdef.presProfileL_RS[iz] / (_constGasDryAir * rsmdef.tempRealProfileL_RS[iz]);
		}

		// 初始化并计算侧面密度剖面
		for (int i = 0; i < DataGlobalConstants::NUM_MESO_PROFILE; ++i) {
			if (i < 20) { // 假设20是特定条件
				rsmdef.densityProfileSideL_RS[i] = rsmdef.densityProfileCenterL_RS[0];
			}
			else {
				rsmdef.densityProfileSideL_RS[i] = 0.0; // 根据需要调整
			}
		}

		for (int iz = 1; iz < rsmdef.indexHeightLayerRef_RS; ++iz) {
			prec dHeight_prev = rsmdef.dHeightLayerL_RS[iz - 1];
			prec dHeight_current = rsmdef.dHeightLayerL_RS[iz];
			rsmdef.densityProfileSideL_RS[iz] =
				(rsmdef.densityProfileCenterL_RS[iz] * dHeight_prev +
					rsmdef.densityProfileCenterL_RS[iz - 1] * dHeight_current) /
				(dHeight_prev + dHeight_current);
		}

		// 将最高层的侧面密度设置为中心层密度
		if (rsmdef.indexHeightLayerRef_RS < DataGlobalConstants::NUM_MESO_PROFILE) {
			rsmdef.densityProfileSideL_RS[rsmdef.indexHeightLayerRef_RS] = rsmdef.densityProfileCenterL_RS[rsmdef.indexHeightLayerRef_RS - 1];
		}

		// 初始化风速剖面
		for (int i = 0; i < DataGlobalConstants::NUM_MESO_PROFILE; ++i) {
			if (i < 20) {
				rsmdef.windProfileL_RS[i] = 1.0;
			}
			else {
				rsmdef.windProfileL_RS[i] = 0.0; // 根据需要调整
			}
		}

		// 初始化 presUrban_RS
		rsmdef.presUrban_RS = 0.0;

		return rsmdef;
	}
};

// 定义设备函数 fetchSCFI
__forceinline__ __device__ prec fetchTraffic(const StimulationManagerP* stimP, int hourDay, int julian, int pixel) {
	int dayType = decide_dayType(julian);  // 需要在设备端实现或预计算
	int iTraffic = (dayType - 1) * 24 + hourDay;
	return stimP->d_traffic_L[iTraffic * stimP->d_n_pixel + pixel];
}

__device__ SchDefT fetch_refSCH(const ScheduleData* d_schData, int iBEM, int jBEM, int zone) {
	SchDefT refSCH;

	// 填充矩阵字段
	refSCH.fElecPlugingSchL = BEMFetch::fetchSCFL24_3(d_schData, iBEM, jBEM, zone, ii::S::L24_3::fElecPlugingSchL);
	refSCH.fGasSchL = BEMFetch::fetchSCFL24_3(d_schData, iBEM, jBEM, zone, ii::S::L24_3::fGasSchL);
	refSCH.fLightSchL = BEMFetch::fetchSCFL24_3(d_schData, iBEM, jBEM, zone, ii::S::L24_3::fLightSchL);
	refSCH.fNumPeopleSchL = BEMFetch::fetchSCFL24_3(d_schData, iBEM, jBEM, zone, ii::S::L24_3::fNumPeopleSchL);
	refSCH.TCoolSchL = BEMFetch::fetchSCFL24_3(d_schData, iBEM, jBEM, zone, ii::S::L24_3::TCoolSchL);
	refSCH.THeatingSchL = BEMFetch::fetchSCFL24_3(d_schData, iBEM, jBEM, zone, ii::S::L24_3::THeatingSchL);
	refSCH.usageHotWaterSchL = BEMFetch::fetchSCFL24_3(d_schData, iBEM, jBEM, zone, ii::S::L24_3::usageHotWaterSchL);

	// 填充标量字段
	refSCH.q_elecPlugin_max = BEMFetch::fetchSCFF(d_schData, iBEM, jBEM, zone, ii::S::F::q_elecPlugin_max);
	refSCH.q_gas_max = BEMFetch::fetchSCFF(d_schData, iBEM, jBEM, zone, ii::S::F::q_gas_max);
	refSCH.q_light_max = BEMFetch::fetchSCFF(d_schData, iBEM, jBEM, zone, ii::S::F::q_light_max);
	refSCH.numPeoplePerSqMeter = BEMFetch::fetchSCFF(d_schData, iBEM, jBEM, zone, ii::S::F::numPeoplePerSqMeter);
	refSCH.Ventilation = BEMFetch::fetchSCFF(d_schData, iBEM, jBEM, zone, ii::S::F::Ventilation);
	refSCH.usageHotWaterMax = BEMFetch::fetchSCFF(d_schData, iBEM, jBEM, zone, ii::S::F::usageHotWaterMax);

	// 填充字符串字段（以整数编码）
	refSCH.bldtypeStr = BEMFetch::fetchSCFI(d_schData, iBEM, jBEM, zone, ii::S::I::bldtypeStr);
	refSCH.builteraStr = BEMFetch::fetchSCFI(d_schData, iBEM, jBEM, zone, ii::S::I::builteraStr);
	refSCH.zonetypeStr = BEMFetch::fetchSCFI(d_schData, iBEM, jBEM, zone, ii::S::I::zonetypeStr);

	return refSCH;
}

__device__ void fetch_refBEM(
	const BEMData* d_bemData,
	int iBEM,
	int jBEM,
	int zone,
	int iBuildConig,
	P_refBEM& refBEM,
	BuildingP& building,
	ElementP& element_mass,
	ElementP& element_wall,
	ElementP& element_roof
) {
	// Fetch typeBld_idx and eraBuilt_idx
	int typeBld_idx = BEMFetch::fetchBEMI(d_bemData, iBEM, jBEM, zone, ii::BEM::I::typeBld_idx);
	int eraBuilt_idx = BEMFetch::fetchBEMI(d_bemData, iBEM, jBEM, zone, ii::BEM::I::eraBuilt_idx);

	int BLD_building_idx = iBuildConig;
	int Element_mass_idx = iBuildConig;
	int Element_wall_idx = iBuildConig;
	int Element_roof_idx = iBuildConig;

	// Fetch building parameters
	building.heightFloor = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::heightFloor);
	building.q_heating_inner = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::q_heating_inner);
	building.q_heating_inner_night_perfloor = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::q_heating_inner_night_perfloor);
	building.q_heating_inner_day_perfloor = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::q_heating_inner_day_perfloor);
	building.ratio_Q_rad2inner = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::ratio_Q_rad2inner);
	building.ratio_Q_lat2inner = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::ratio_Q_lat2inner);
	building.Infiltration = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::Infiltration);
	building.Ventilation = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::Ventilation);
	building.ratioGlaze = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::ratioGlaze);
	building.U_value = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::U_value);
	building.SHGC = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::SHGC);
	building.coefPerformanceCooling = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::coefPerformanceCooling);
	building.Q_cooling_capacity_rated = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::Q_cooling_capacity_rated);
	building.efftiveHeat = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::efftiveHeat);
	building.q_gas_perfloor = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::q_gas_perfloor);
	building.T_inner_init = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::T_inner_init);
	building.indoor_temp = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::indoor_temp);
	building.condtype_idx = BEMFetch::fetchBI(d_bemData, iBEM, jBEM, zone, ii::B::I::condtype_idx);
	building.nFloor = BEMFetch::fetchBI(d_bemData, iBEM, jBEM, zone, ii::B::I::nFloor);
	// 补全的字段获取
	building.cop_adj = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::cop_adj);
	building.indoor_hum = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::indoor_hum);
	building.heat_cap = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::heat_cap);
	building.canyon_fraction = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::canyon_fraction);
	building.T_cool_set_day = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::T_cool_set_day);
	building.T_cool_set_night = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::T_cool_set_night);
	building.T_heat_set_day = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::T_heat_set_day);
	building.T_heat_set_night = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::T_heat_set_night);
	building.msys = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::msys);
	building.q_cool_consump_perfloor = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::q_cool_consump_perfloor);
	building.q_lat_waste = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::q_lat_waste);
	building.fluxMass = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::fluxMass);
	building.fluxRoof = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::fluxRoof);
	building.fluxWall = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::fluxWall);
	building.q_cool_consump = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::q_cool_consump);
	building.q_sen_waste = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::q_sen_waste);
	building.indoorRhum = BEMFetch::fetchBF(d_bemData, iBEM, jBEM, zone, ii::B::F::indoorRhum);
	// Create and assign elements
	create_element(d_bemData, iBEM, jBEM, zone, 0, element_mass);
	create_element(d_bemData, iBEM, jBEM, zone, 1, element_wall);
	create_element(d_bemData, iBEM, jBEM, zone, 2, element_roof);

	// Create refBEM instance
	refBEM.typeBld_idx = typeBld_idx;
	refBEM.frac = 0.0;
	refBEM.buildings_energy_elecMult = 0.0;
	refBEM.bldPopPerSqM = 0;
	refBEM.fl_area = 0.0;
	refBEM.Q_ElecCool = 0.0;
	refBEM.eraBuilt_idx = eraBuilt_idx;
	refBEM.BLD_building_idx = BLD_building_idx;
	refBEM.Element_mass_idx = Element_mass_idx;
	refBEM.Element_wall_idx = Element_wall_idx;
	refBEM.Element_roof_idx = Element_roof_idx;
	refBEM.q_light_perfloor = BEMFetch::fetchBEMF(d_bemData, iBEM, jBEM, zone, ii::BEM::F::q_light_perfloor);
	refBEM.q_elecPluging_perfloor = BEMFetch::fetchBEMF(d_bemData, iBEM, jBEM, zone, ii::BEM::F::q_elecPluging_perfloor);
	refBEM.q_gas_perfloor = BEMFetch::fetchBEMF(d_bemData, iBEM, jBEM, zone, ii::BEM::F::q_gas_perfloor);
	refBEM.numPeoplePerSqMeter = BEMFetch::fetchBEMF(d_bemData, iBEM, jBEM, zone, ii::BEM::F::numPeoplePerSqMeter);
	refBEM.q_sen_people_perfloor = BEMFetch::fetchBEMF(d_bemData, iBEM, jBEM, zone, ii::BEM::F::q_sen_people_perfloor);
	refBEM.fluxHotWater_perfloor = BEMFetch::fetchBEMF(d_bemData, iBEM, jBEM, zone, ii::BEM::F::fluxHotWater_perfloor);
}

void _save_data(PUWGState& stateP) {
	int totalPixels = stateP.ManagerStimulation->n_pixel;
	int numHourSim = stateP.ManagerStimulation->n_time_steps;

	// 从设备复制到主机
	prec* h_canTempL = new prec[totalPixels * numHourSim];
	prec* h_EnergyTotalL = new prec[totalPixels * numHourSim];
	prec* h_Q_elecCoolingL = new prec[totalPixels * numHourSim];
	prec* h_COMFAL = new prec[totalPixels * numHourSim];
	prec* h_canRHumL = new prec[totalPixels * numHourSim];
	prec* h_canWindL = new prec[totalPixels * numHourSim];
	prec* h_canLSTL = new prec[totalPixels * numHourSim];
	prec* h_Q_elecHeatingL = new prec[totalPixels * numHourSim];
	prec* h_ElecTotalL = new prec[totalPixels * numHourSim];

	size_t arraySize = static_cast<size_t>(totalPixels) * numHourSim * sizeof(prec);
	CUDA_CHECK(cudaMemcpy(h_canTempL, stateP.ManagerStimulationP->d_canTempL, arraySize, cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(h_EnergyTotalL, stateP.ManagerStimulationP->d_EnergyTotalL, arraySize, cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(h_ElecTotalL, stateP.ManagerStimulationP->d_ElecTotalL, arraySize, cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(h_Q_elecCoolingL, stateP.ManagerStimulationP->d_Q_elecCoolingL, arraySize, cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(h_COMFAL, stateP.ManagerStimulationP->d_COMFAL, arraySize, cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(h_canRHumL, stateP.ManagerStimulationP->d_canRHumL, arraySize, cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(h_canWindL, stateP.ManagerStimulationP->d_canWindL, arraySize, cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(h_canLSTL, stateP.ManagerStimulationP->d_canLSTL, arraySize, cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(h_Q_elecHeatingL, stateP.ManagerStimulationP->d_Q_elecHeatingL, arraySize, cudaMemcpyDeviceToHost));

	// 创建 JSON 对象并填充数据（小时为key，每小时是一个数组）
	Json::Value root;

	auto fill_hourly = [&](const char* name, prec* data) {
		Json::Value varObj;
		for (int hour = 0; hour < numHourSim; ++hour) {
			Json::Value pixelArray(Json::arrayValue);
			for (int pix = 0; pix < totalPixels; ++pix) {
				int idx = hour * totalPixels + pix; // 行主序
				pixelArray.append(data[idx]);
			}
			varObj[std::to_string(hour + 1)] = pixelArray; // 小时编号从1开始
		}
		root[name] = varObj;
		};

	fill_hourly("canTempL", h_canTempL);
	fill_hourly("EnergyTotalL", h_EnergyTotalL);
	fill_hourly("ElecTotalL", h_ElecTotalL);
	fill_hourly("Q_elecCoolingL", h_Q_elecCoolingL);
	fill_hourly("COMFAL", h_COMFAL);
	fill_hourly("canRHumL", h_canRHumL);
	fill_hourly("canWindL", h_canWindL);
	fill_hourly("canLSTL", h_canLSTL);
	fill_hourly("Q_elecHeatingL", h_Q_elecHeatingL);

	// ——— 文件名后缀部分同原来 ———
	int year = stateP.ManagerStimulation->year;   // e.g. 2025
	int month = stateP.ManagerStimulation->month;  // 1-12
	int day = stateP.ManagerStimulation->day;    // 1-31
	int nday = stateP.ManagerStimulation->nday;   // 自定义天数

	std::ostringstream oss;
	oss << std::setw(4) << std::setfill('0') << (year)
		<< std::setw(2) << std::setfill('0') << month
		<< std::setw(2) << std::setfill('0') << day
		<< "-"
		<< nday;

	std::string suffix = oss.str();

	std::string outputPath = stateP.ManagerStimulation->path_outputDir
		+ "/"
		+ OUTPUT_FILE
		+ "_"
		+ suffix
		+ ".json";

	std::ofstream file_id(outputPath, std::ofstream::out);
	if (!file_id.is_open()) {
		throw std::runtime_error("Cannot open output file: " + outputPath);
	}
	else {
		Json::StreamWriterBuilder writer;
		std::string json_file = Json::writeString(writer, root);
		file_id << json_file;
		file_id.close();
        if (!file_id) throw std::runtime_error("Failed to write " + outputPath);
		std::cout << "Saved output: " << outputPath << std::endl;
	}

	// 释放主机内存
	delete[] h_canTempL;
	delete[] h_EnergyTotalL;
	delete[] h_COMFAL;
	delete[] h_Q_elecCoolingL;
	delete[] h_canRHumL;
	delete[] h_canWindL;
	delete[] h_canLSTL;
	delete[] h_Q_elecHeatingL;
	delete[] h_ElecTotalL;
}

__device__ void _compute_BEM(int numBuildConig, StimulationManagerP* stimP,
	int iPixel, BEMData* d_bemData,
	int zone, ScheduleData* d_schData,
	prec total_urban_bld_area, prec& ratio_glaze_whole, prec& SHGC_whole, prec& alb_wall_whole,
	ElementP* ElementMassL, ElementP* ElementWallL, ElementP* ElementRoofL,
	BuildingP* BuildingL, P_refBEM* refBEML_Array, SchDefT* SchDefL)
{
	// 阈值：小于等于这个值都认为是“零”
	const prec ZERO_THRESHOLD = (prec)1e-5;
	prec ratioEffEnergy = stimP->d_ratioEffEnergy;
	for (int iBuildConig = 0; iBuildConig < numBuildConig; ++iBuildConig) {
		int typeBld = stimP->d_buildings_101[iPixel * MAX_BUILD_COFIG_TUPLES + iBuildConig];
		int eraBuilt = stimP->d_buildings_102[iPixel * MAX_BUILD_COFIG_TUPLES + iBuildConig];
		prec bldFrac = stimP->d_buildings_103[iPixel * MAX_BUILD_COFIG_TUPLES + iBuildConig];
		prec buildings_energy_elecMult = stimP->d_buildings_energy_elecMult[iPixel * MAX_BUILD_COFIG_TUPLES + iBuildConig];
		prec buildings_energy_otherMult = stimP->d_buildings_energy_otherMult[iPixel * MAX_BUILD_COFIG_TUPLES + iBuildConig];
		int bldPopPerSqM = stimP->d_buildings_popPerSqM[iPixel * MAX_BUILD_COFIG_TUPLES + iBuildConig];

		// Iterate over BEM 索引
		for (int iBEM = 0; iBEM < d_bemData->PrefBEM_L_dim1; ++iBEM) {
			for (int jBEM = 0; jBEM < d_bemData->PrefBEM_L_dim2; ++jBEM) {
				int typeBld_idx = BEMFetch::fetchBEMI(d_bemData, iBEM, jBEM, zone, ii::BEM::I::typeBld_idx);
				int eraBuilt_idx = BEMFetch::fetchBEMI(d_bemData, iBEM, jBEM, zone, ii::BEM::I::eraBuilt_idx);

				if ((typeBld_idx == typeBld) && (eraBuilt_idx == eraBuilt)) {

					// 抓取基准数据
					P_refBEM refBEM;
					BuildingP building;
					ElementP element_mass, element_wall, element_roof;
					fetch_refBEM(d_bemData, iBEM, jBEM, zone, iBuildConig,
						refBEM, building, element_mass, element_wall, element_roof);
					SchDefT refSCH = fetch_refSCH(d_schData, iBEM, jBEM, zone);
					// 打印 fNumPeopleSchL，3×24 格式，类似 numpy 的 print 效果
					//printf("refSCH.fNumPeopleSchL:\n[");
					//for (int i = 0; i < 3; ++i) {
					//	printf("[");
					//	for (int j = 0; j < 24; ++j) {
					//		printf("%g", refSCH.fNumPeopleSchL.data[i][j]);
					//		if (j != 23) printf(", ");
					//	}
					//	printf("]");
					//	if (i != 2) printf(",\n ");
					//}
					//printf("]\n");
					// —— 修改点：基于阈值做条件判断 —— //

					// 1) 如果有人口密度数据就覆盖 schedule 里的人数密度
					if (bldPopPerSqM > ZERO_THRESHOLD) {
						refSCH.numPeoplePerSqMeter = (prec)bldPopPerSqM;
					}
					// 2) 电力倍率
					if (buildings_energy_elecMult > ZERO_THRESHOLD) {
						refSCH.q_elecPlugin_max *= buildings_energy_elecMult ;
					}

					// 3) 其他能耗倍率
					if (buildings_energy_otherMult > ZERO_THRESHOLD) {
						refSCH.q_gas_max *= buildings_energy_otherMult;
						refSCH.q_light_max *= buildings_energy_otherMult;
						refSCH.usageHotWaterMax *= buildings_energy_otherMult;
					}

					// —— 原有累加和存储 —— //
					refBEM.frac = bldFrac;
					refBEM.buildings_energy_elecMult = buildings_energy_elecMult;
					refBEM.buildings_energy_otherMult = buildings_energy_otherMult;
					refBEM.bldPopPerSqM = bldPopPerSqM;
					refBEM.fl_area = bldFrac * total_urban_bld_area;

					ratio_glaze_whole += building.ratioGlaze * bldFrac;
					SHGC_whole += building.SHGC * bldFrac;
					alb_wall_whole += element_wall.albedo * bldFrac;

					ElementMassL[iBuildConig] = element_mass;
					ElementWallL[iBuildConig] = element_wall;
					ElementRoofL[iBuildConig] = element_roof;
					BuildingL[iBuildConig] = building;
					refBEML_Array[iBuildConig] = refBEM;
					SchDefL[iBuildConig] = refSCH;
				}
			}
		}
	}
}

__device__ void _0102_compute_input(
	int iPixel,
	prec T_ubl,
	StimulationManagerP* stimP,
	WeatherPManager* weatherP,
	BEMData* d_bemData,
	P_UCMDef& UCM,
	P_LVHSDef& LVHSH,
	P_LVHSDef& LVHSL,
	ElementP& roadElement,
	ElementP& ruralElement,
	ElementP& waterElement,
	P_RSMDef& RSMDef,
	prec T_ubl_layerUBL[MAX_LAYER_UBL]
) {

	// 获取输入变量
	prec heightAvgObstacle_RS = stimP->d_heightAvgObstacle_RS[iPixel];
	prec refHeight = stimP->d_refHeight[iPixel];
	prec urbanBoundaryHeightUnstable = stimP->d_urbanBoundaryHeightUnstable[iPixel];
	prec condThermalRoad = stimP->d_condThermalRoad[iPixel];
	prec cVolumnRoad = stimP->d_cVolumnRoad[iPixel];
	prec coverTree = stimP->d_coverTree[iPixel];
	prec coverGrass = stimP->d_coverGrass[iPixel];
	prec thicknessRoad = stimP->d_thicknessRoad[iPixel];
	prec albedoRoad = stimP->d_albedoRoad[iPixel];
	prec coverVegRural = stimP->d_coverVegRural[iPixel];
	prec waterdeep = stimP->d_waterdeep[iPixel];
	int numLayerUBL = (int)stimP->d_numLayerUBL[iPixel];
	prec ratioHW = stimP->d_ratioHW[iPixel];
	prec Q_sen_anth = stimP->d_Q_sen_anth[iPixel];
	prec waterFrac = stimP->d_waterFrac[iPixel];
	prec streetOrientation = stimP->d_streetOrientation[iPixel];
	prec f_mix_hvac2street = stimP->d_f_mix_hvac2street[iPixel];
	prec heightTree = stimP->d_heightTree[iPixel];
	int N_soil_EPW = weatherP->d_N_soil_EPW;
	prec albedoVeg = stimP->d_albedoVeg[iPixel];
	prec LAI = stimP->d_LAI[iPixel];

	// 获取初始温度和压力
	prec T_init = weatherP->d_TairKEPW[0];
	prec P_init = weatherP->d_PbEPW[0];

	// 构造 P_RSMDef 实例
	RSMDef = RSMDefT::make(stimP, heightAvgObstacle_RS, T_init, P_init, refHeight, urbanBoundaryHeightUnstable);
	LVHSH = LVHSDefT::make(1); // flag_HVeg = 1
	LVHSL = LVHSDefT::make(0); // flag_HVeg = 0

	// 初始化 T_ubl 和 T_ubl_layerUBL

	for (int i = 0; i < numLayerUBL; ++i) {
		T_ubl_layerUBL[i] = T_ubl;
	}

	// 初始化其他参数
	prec emis = 0.93;
	int asphaltMaterial = stimP->d_iMatAsphat;
	prec road_T_init = 293.0;
	int road_horizontal = 1;

	// 计算未建成表面的植被覆盖率
	prec vegcover = coverTree + coverGrass;
	prec road_veg_coverage = vegcover / (1.0 - stimP->d_coverBld[iPixel]);
	//prec road_grass_coverage = coverGrass / (1.0 - stimP->d_coverBld[iPixel]);
	//prec road_tree_coverage = coverTree / (1.0 - stimP->d_coverBld[iPixel]);

	// 定义道路层
	int road_layer_num = ceilf(thicknessRoad / 0.05);
	prec thickness_vector[MAX_LAYER_MAT];
	for (int i = 0; i < MAX_LAYER_MAT; ++i) {
		if (i < road_layer_num) {
			thickness_vector[i] = 0.05;
		}
		else {
			thickness_vector[i] = EMPTY_F;
		}
	}

	int material_vector[MAX_LAYER_MAT];
	for (int i = 0; i < MAX_LAYER_MAT; ++i) {
		if (i < road_layer_num) {
			material_vector[i] = asphaltMaterial;
		}
		else {
			material_vector[i] = EMPTY_I;
		}
	}

	// 创建 roadElement 和 ruralElement
	roadElement = ElementT::make(d_bemData, albedoRoad, emis, thickness_vector, material_vector, road_veg_coverage, road_T_init, road_horizontal, ELEMENT_URBAN_ROAD);
	ruralElement = ElementT::make(d_bemData, albedoRoad, emis, thickness_vector, material_vector, coverVegRural, road_T_init, road_horizontal, ELEMENT_RURAL_ROAD);

	// 定义水元素
	int waterMaterial = stimP->d_iMatWater;
	int watersoilMaterial = stimP->d_iMatWatersoil;
	prec water_T_init = 298.0;
	int water_horizontal = 2;
	prec water_layer_thickness = waterdeep / 6.0;
	prec water_thickness_vector[MAX_LAYER_MAT];
	for (int i = 0; i < MAX_LAYER_MAT; ++i) {
		if (i < 6) {
			water_thickness_vector[i] = water_layer_thickness;
		}
		else {
			water_thickness_vector[i] = 0.5;
		}
	}

	int water_material_vector[MAX_LAYER_MAT];
	for (int i = 0; i < MAX_LAYER_MAT; ++i) {
		if (i < 6) {
			water_material_vector[i] = waterMaterial;
		}
		else {
			water_material_vector[i] = watersoilMaterial;
		}
	}

	waterElement = ElementT::make(d_bemData, 0.08, 0.96, water_thickness_vector, water_material_vector, 0.0, water_T_init, water_horizontal, ELEMENT_URBAN_WATER);

	// 初始化 UCM
	prec Hum_init = weatherP->d_humidiyEPW[0];
	prec WindSpeed_init = weatherP->d_WindSpeedEPW[0];
	prec windDir_init = weatherP->d_WindDirEPW[0];

	UCM = UCMDefT::make(
		stimP->d_heightBld[iPixel],
		stimP->d_coverBld[iPixel],
		ratioHW,
		coverTree,
		coverGrass,
		Q_sen_anth,
		T_init,
		Hum_init,
		windDir_init,
		waterFrac,
		streetOrientation,
		f_mix_hvac2street,
		heightTree
	);

	// 分割道路层
	int roadMatL[MAX_LAYER_MAT];
	prec roadLayerThicknessL[MAX_LAYER_MAT];

	divide_road_layers(d_bemData, &roadElement, roadMatL, roadLayerThicknessL); // 实现 divide_road_layers 函数

	// 扩展 roadElement 层以匹配 Depth_soil_EPW
	prec total_thickness = 0.0;
	for (int k = 0; k < roadElement.n_materials; ++k) {
		total_thickness += roadElement.layer_thicknessL[k];
	}

	int iMatSoil = stimP->d_iMatSoil;
	int index_road2soil_UC = -1;
	for (int i = 0; i < N_soil_EPW; ++i) {
		prec depth_soil = weatherP->d_Depth_soil_EPW[i];
		prec diff = depth_soil - total_thickness;
		bool is_soildepth_equal = abs(diff) < 1e-3;
		if (is_soildepth_equal || diff > 0.0) {
			for (int j = 0; j < MAX_LAYER_MAT; ++j) {
				if (depth_soil > total_thickness) {
					roadElement.layer_thicknessL[roadElement.n_materials] = MAX_THICKNESS_LAYER;
					roadElement.material_indices[roadElement.n_materials] = iMatSoil;
					roadElement.n_materials += 1;
					total_thickness += MAX_THICKNESS_LAYER;
				}
				else {
					break;
				}
			}
			index_road2soil_UC = i;
			break;
		}
	}
	UCM.index_road2soil_UC = index_road2soil_UC;

	// 扩展 ruralElement 层以匹配 Depth_soil_EPW
	total_thickness = 0.0;
	for (int k = 0; k < ruralElement.n_materials; ++k) {
		total_thickness += ruralElement.layer_thicknessL[k];
	}

	int index_road2soil_RS = -1;
	for (int i = 0; i < N_soil_EPW; ++i) {
		prec depth_soil = weatherP->d_Depth_soil_EPW[i];
		prec diff = depth_soil - total_thickness;
		bool is_soildepth_equal = abs(diff) < 1e-3;
		if (is_soildepth_equal || diff > 0.0) {
			for (int j = 0; j < MAX_LAYER_MAT; ++j) {
				if (depth_soil > total_thickness) {
					ruralElement.layer_thicknessL[ruralElement.n_materials] = MAX_THICKNESS_LAYER;
					ruralElement.material_indices[ruralElement.n_materials] = iMatSoil;
					ruralElement.n_materials += 1;
					total_thickness += MAX_THICKNESS_LAYER;
				}
				else {
					break;
				}
			}
			index_road2soil_RS = i;
			break;
		}
	}
}

__device__ void _0203_radiation(
	P_UCMDef& UCM,
	StimulationManagerP& stimP,
	WeatherPManager& weatherP,
	P_Weather& weatherParamP,
	ElementP& roadElement,
	ElementP& ruralElement,
	ElementP& waterElement,
	P_refBEM* refBEML_Array,
	ElementP* ElementMassL,
	ElementP* ElementWallL,
	prec secDay,
	prec alb_wall_whole,
	int numBuildConig,
	int iPixel)
{
	/* ---------- ① 预设/初始化 ---------- */
	prec UCM_weather = 0.0;
	prec f_lat_tree = 0.0;
	prec f_lat_grass = 0.0;

	prec UCM_q_sen_tree = 0.0;
	prec UCM_q_lat_tree = 0.0;
	prec UCM_q_sen_grass = 0.0;
	prec UCM_q_lat_grass = 0.0;

	prec roadElement_K_receive = 0.0;
	prec ruralElement_K_receive = 0.0;
	prec waterElement_K_receive = 0.0;

	// [Python扩展] 变量声明
	prec K_rec_road = 0.0;             // [Python扩展] 道路接收的总太阳辐射
	prec K_rec_wall = 0.0;             // [Python扩展] 墙体接收的总太阳辐射
	prec K_rec_road_under_tree = 0.0;  // [Python扩展] 树下道路接收的辐射
	prec K_rec_road_under_grass = 0.0; // [Python扩展] 草下道路接收的辐射

	// [Python扩展] UCM.K_dir_horizon_UC, UCM.K_dif_UC, UCM.epsilon_road_UC, UCM.epsilon_wall_UC 需要提前声明
	prec K_dir_horizon_UC = 0.0;
	prec K_dif_UC = 0.0;
	prec epsilon_road_UC = 0.0;
	prec epsilon_wall_UC = 0.0;

	const prec albedoVeg = stimP.d_albedoVeg[iPixel];
	const prec LAI = stimP.d_LAI[iPixel];

	const prec K_dir = weatherParamP.K_dir;
	const prec K_dif = weatherParamP.K_dif;

	/* ---------- ② 计算覆盖率 ---------- */
	const prec coverTree = UCM.coverTree;
	const prec coverGrass = UCM.coverGrass;

	/* ---------- ③ 有太阳辐射时 ---------- */
	if (K_dir + K_dif > 0.0)
	{
		/* ---- ③‑1 太阳角 ---- */
		int   date;
		prec  zenith, azimuth, HeightAngle;
		prec  tanzen, critOrient;
		fluxT::solarangles(stimP.d_month,
			stimP.d_day,
			secDay,
			UCM.canAspect_UC,
			weatherP.d_lonEPW,
			weatherP.d_latEPW,
			weatherP.d_gmtHourCorrEPW,
			date, zenith, azimuth, HeightAngle, tanzen, critOrient);

		/* ---- ③‑2 计算 beam_wall / beam_road ---- */
		prec beam_wall = min(fabs(1.0 / UCM.canAspect_UC *
			(0.5 - critOrient / E_PI) +
			1.0 / E_PI * tanzen * (1.0 - cos(critOrient))),
			1.0);

		prec beam_road = min(fabs(2.0 * critOrient / E_PI -
			(2.0 / E_PI * UCM.canAspect_UC * tanzen) *
			(1.0 - cos(critOrient))),
			1.0 - 2.0 * UCM.canAspect_UC * beam_wall);

		/* ---- 把结果写回 UCM，用于后续能量平衡 ---- */
		UCM.beam_wall_UC = beam_wall;
		UCM.beam_road_UC = beam_road;

		/* ---- ③‑3 直射水平辐射 ---- */
		const prec dir_horizon = max(cos(zenith) * K_dir, 0.0);

		// [Python扩展] 保存水平直射和散射辐射到UCM
		K_dir_horizon_UC = dir_horizon;
		K_dif_UC = K_dif;
		epsilon_road_UC = beam_road;
		epsilon_wall_UC = beam_wall;

		//  ---- ③‑4 植被反射 / 吸收（Xu 详细版） ----
		const prec K_dir_ref_tree = albedoVeg * dir_horizon * (1.0 - exp(-0.6 * LAI));
		const prec K_dif_ref_tree = albedoVeg * K_dif * (1.0 - exp(-0.6 * LAI));
		const prec K_dir_ref_grass = albedoVeg * dir_horizon * (1.0 - exp(-0.4 * LAI));
		const prec K_dif_ref_grass = albedoVeg * K_dif * (1.0 - exp(-0.4 * LAI));

		const prec K_dir_inv_tree = (1.0 - albedoVeg) * dir_horizon * (1.0 - exp(-0.6 * LAI));
		const prec K_dif_inv_tree = (1.0 - albedoVeg) * K_dif * (1.0 - exp(-0.6 * LAI));
		const prec K_dir_inv_grass = (1.0 - albedoVeg) * dir_horizon * (1.0 - exp(-0.4 * LAI));
		const prec K_dif_inv_grass = (1.0 - albedoVeg) * K_dif * (1.0 - exp(-0.4 * LAI));

		//  ---- ③‑5 道路 / 建筑接收的直‑散辐射 ----
		const prec K_dir_road = dir_horizon
			- coverTree * (K_dir_ref_tree + K_dir_inv_tree)
			- coverGrass * (K_dir_ref_grass + K_dir_inv_grass);
		const prec K_dif_road = K_dif
			- coverTree * (K_dif_ref_tree + K_dif_inv_tree)
			- coverGrass * (K_dif_ref_grass + K_dif_inv_grass);
		const prec K_inv_road = K_dir_road * beam_road
			+ UCM.vf_floor2sky_UC * K_dif_road;
		const prec K_inv_bld = dir_horizon * beam_wall
			+ UCM.vf_wall2sky_UC * K_dif;

		// [Python扩展] 单独保存
		K_rec_road = K_inv_road;
		K_rec_wall = K_inv_bld;

		// ---- ③‑6 “混合植被覆盖”后的道路有效反照率 ----

		/* ---- ③‑7 第一次反射 ---- */
		prec K_ref_road_firstTime = roadElement.albedo * K_inv_road; // Xu版
		prec K_ref_bld_firstTime = alb_wall_whole * K_inv_bld;

		/* ---- ③‑8 多次反射修正系数 ---- */
		prec coefRef = 1.0 - (1.0 - 2.0 * UCM.vf_wall2sky_UC) * alb_wall_whole
			+ (1.0 - UCM.vf_floor2sky_UC) * UCM.vf_wall2sky_UC
			* roadElement.albedo * alb_wall_whole; // Xu版

		/* ---- ③‑9 道路 / 建筑最终反射 ---- */
		prec K_ref_road = (K_ref_road_firstTime +
			(1.0 - UCM.vf_floor2sky_UC) * roadElement.albedo *
			(K_ref_bld_firstTime + UCM.vf_wall2sky_UC *
				alb_wall_whole * K_ref_road_firstTime)) / coefRef;  // Xu版

		prec K_ref_bld = (K_ref_bld_firstTime +
			UCM.vf_wall2sky_UC * alb_wall_whole * K_ref_road_firstTime)
			/ coefRef;

		/* ---- ③‑10 各元素最终接收量 ---- */
		roadElement_K_receive = K_inv_road
			+ (1.0 - UCM.vf_floor2sky_UC) * K_ref_bld;

		ruralElement_K_receive = dir_horizon + K_dif;

		/* BEM 元素 */
		for (int j = 0; j < numBuildConig; ++j)
		{
			const int idx_mass = refBEML_Array[j].Element_mass_idx;
			const int idx_wall = refBEML_Array[j].Element_wall_idx;
			ElementMassL[idx_mass].K_receive = dir_horizon + K_dif;
			ElementWallL[idx_wall].K_receive =
				K_inv_bld + (1.0 - 2.0 * UCM.vf_wall2sky_UC) * K_ref_bld
				+ UCM.vf_wall2sky_UC * K_ref_road;
		}

		// [Python扩展] 树下道路，草下道路接收的太阳辐射
		K_rec_road_under_tree = (K_dir_road * beam_road + UCM.vf_floor2sky_UC * K_dif_road + (1.0 - UCM.vf_floor2sky_UC) * K_ref_bld) * (1.0 - exp(-0.6 * LAI));
		K_rec_road_under_grass = (K_dir_road * beam_road + UCM.vf_floor2sky_UC * K_dif_road + (1.0 - UCM.vf_floor2sky_UC) * K_ref_bld) * (1.0 - exp(-0.4 * LAI));

		// ---- ③‑11 植被的太阳辐射接收 ----
		UCM.K_rec_tree = (K_dir_inv_tree * beam_road + K_dif_inv_tree * UCM.vf_floor2sky_UC) * coverTree;
		UCM.K_rec_grass = (K_dir_inv_grass * beam_road + K_dif_inv_grass * UCM.vf_floor2sky_UC) * coverGrass;
		waterElement_K_receive = roadElement_K_receive;

		// ---- ③‑12 天气分类（雨 / 晴 / 云）----
		const prec rr0 = 1.0 - 0.1672 * cos(0.9856 * (date - 4) * E_PI / 180.0);
		const prec ktoa = 1361.0 * pow(1.0 / rr0, 2.0) * sin(HeightAngle);
		const prec t_val = (dir_horizon + K_dif) / ktoa;

		if (weatherP.d_precipitationEPW[iPixel] > 0.0) {
			UCM_weather = EnumWeather::RAIN;
			f_lat_tree = f_lat_tree_rain;
			f_lat_grass = f_lat_grass_rain;
		}
		else if (t_val > 0.5) {
			UCM_weather = EnumWeather::SUNNY;
			f_lat_tree = f_lat_tree_sunny;
			f_lat_grass = f_lat_grass_sunny;
		}
		else {
			UCM_weather = EnumWeather::CLOUDY;
			f_lat_tree = f_lat_tree_cloudy;
			f_lat_grass = f_lat_grass_cloudy;
		}
		// ---- ③‑12 显 / 潜热 ----
		UCM_q_sen_tree = (1.0 - albedoVeg) * (1.0 - f_lat_tree) * UCM.K_rec_tree;
		UCM_q_lat_tree = (1.0 - albedoVeg) * f_lat_tree * UCM.K_rec_tree;
		UCM_q_sen_grass = (1.0 - albedoVeg) * (1.0 - f_lat_grass) * UCM.K_rec_grass;
		UCM_q_lat_grass = (1.0 - albedoVeg) * f_lat_grass * UCM.K_rec_grass;

	}
	/* ---------- ④ 夜间 / 无太阳 ---------- */
	else
	{
		for (int j = 0; j < numBuildConig; ++j) {
			ElementMassL[j].K_receive = 0.0;
			ElementWallL[j].K_receive = 0.0;
		}
		UCM_weather = EnumWeather::NIGHT;
		f_lat_tree = 0.0;
		f_lat_grass = 0.0;

		UCM.beam_wall_UC = 0.0;
		UCM.beam_road_UC = 0.0;

		roadElement_K_receive = 0.0;
		ruralElement_K_receive = 0.0;
		waterElement_K_receive = 0.0;

		// [Python扩展] 夜间补零
		K_rec_road = 0.0;
		K_rec_wall = 0.0;
		K_rec_road_under_tree = 0.0;
		K_rec_road_under_grass = 0.0;
		K_dir_horizon_UC = 0.0;
		K_dif_UC = 0.0;
		epsilon_road_UC = 0.0;
		epsilon_wall_UC = 0.0;
	}

	/* ---------- ⑤ 写回 UCM / 元素 ---------- */
	UCM.weather = UCM_weather;

	UCM.f_lat_tree = f_lat_tree;
	UCM.f_lat_grass = f_lat_grass;

	roadElement.K_receive = roadElement_K_receive;
	ruralElement.K_receive = ruralElement_K_receive;
	waterElement.K_receive = waterElement_K_receive;

	// [Python扩展] 赋值到UCM结构体
	UCM.K_rec_road = K_rec_road;                     // [Python扩展]
	UCM.K_rec_wall = K_rec_wall;                     // [Python扩展]
	UCM.K_rec_road_under_tree = K_rec_road_under_tree;     // [Python扩展]
	UCM.K_rec_road_under_grass = K_rec_road_under_grass;   // [Python扩展]
	UCM.K_dir_horizon_UC = K_dir_horizon_UC;               // [Python扩展]
	UCM.K_dif_UC = K_dif_UC;                               // [Python扩展]

	/* 额外：水平直射 & 散射，供后续模块使用 */
	// (已由 if‑branch 直接写入；夜间维持 0)
	// UCM.K_dir_horizon_UC / UCM.K_dif_UC
}

__device__
void _0204_exeLVHSmodel(
	P_LVHSDef& LVHSH,          // ↔ tall vegetation (tree)
	P_LVHSDef& LVHSL,          // ↔ low  vegetation (grass)
	P_UCMDef& UCM,            // ↔ 城市冠层结构体
	ElementP& roadElement,    // ↔ 路面单元
	const prec LAI,      // (12)-element array，允许为空
	int            month,          // 1-12
	prec           T_air_K,        // 当前空气温度 [K]
	prec           windSpeed,      // 当前风速       [m s⁻¹]
	prec           OutRelHum,        // 比湿
	prec           heightTree)     // 树高 Z_top     [m]
{
	// ---- ① 共用输入的即时计算 -------------------------------------------
	prec OutDryBulbC = T_air_K - KelvinConv;  // ℃
	prec T_surf_C = roadElement.layerTempL[0] - KelvinConv;
	prec T_surf_last_C = roadElement.layerTempL[1] - KelvinConv;

	// ---- ② Tall vegetation (tree) ---------------------------------------
	LVHSDefT::set_inputs(
		LVHSH,
		/* OutDryBulbTemp */ OutDryBulbC,
		/* T_surf        */ T_surf_C,
		/* T_surf_last   */ T_surf_last_C,
		/* windSpeed     */ windSpeed,
		/* LAI           */ LAI,
		/* Z_top         */ heightTree,
		/* OutRelHum     */ OutRelHum,
		/* Esw_abs_veg   */ UCM.K_rec_tree,
		/* Esw_abs_gnd   */ UCM.K_rec_road_under_tree,
		/* Elw_abs_veg   */ prec(0.0),
		/* Elw_abs_gnd   */ prec(0.0));

	LVHSDefT::CalcCCM(LVHSH);
	LVHSH.BeginEnvrnFlag = false;

	// ---- ③ Low vegetation (grass) ---------------------------------------
	LVHSDefT::set_inputs(
		LVHSL,
		OutDryBulbC,
		T_surf_C,
		T_surf_last_C,
		windSpeed,
		LAI,
		/* Z_top (无用但保留参数位) */ heightTree,
		OutRelHum,
		UCM.K_rec_grass,
		UCM.K_rec_road_under_grass,
		prec(0.0),
		prec(0.0));

	LVHSDefT::CalcCCM(LVHSL);
	LVHSL.BeginEnvrnFlag = false;
	// ---- ④ 汇总通量 & 写回 ------------------------------------------------
	// → 路面 sensible / latent 热通量（植被 → 地面）
	roadElement.q_sen_veg2air =
		LVHSH.q_sen_veg2gnd * UCM.coverTree
		+ LVHSL.q_sen_veg2gnd * UCM.coverGrass;
	roadElement.q_lat_veg2air =
		LVHSH.q_lat_veg2gnd * UCM.coverTree
		+ LVHSL.q_lat_veg2gnd * UCM.coverGrass;

	// → 冠层温度
	UCM.T_tree_C = LVHSH.T_veg_C;   // ℃
	UCM.T_gnd_under_tree_C = LVHSH.T_gnd_C;   // ℃
	UCM.T_grass_C = LVHSL.T_veg_C;   // ℃
	UCM.T_gnd_under_grass_C = LVHSL.T_gnd_C;   // ℃
	// → 植被-空气通量（树 & 草分别存储，避免覆盖）
	UCM.q_sen_tree = LVHSH.q_sen_veg2air;
	UCM.q_lat_tree = LVHSH.q_lat_veg2air;
	UCM.q_sen_grass = LVHSL.q_sen_veg2air;
	UCM.q_lat_grass = LVHSL.q_lat_veg2air;
	//UCM.q_sen_tree = UCM_q_sen_tree;
	//UCM.q_lat_tree = UCM_q_lat_tree;
	//UCM.q_sen_grass = UCM_q_sen_grass;
	//UCM.q_lat_grass = UCM_q_lat_grass;
}

__device__ void _0205_exeVDModel(
	StimulationManagerP* stimP,
	WeatherPManager* weatherP,
	P_RSMDef* RSMDef,
	P_UCMDef* UCMDef,
	ElementP& ruralElement,
	int iPixel, prec T_air, prec windSpeed, prec Pb
) { // #todo RSM的tempProfile有问题
	// 获取相关数据
	prec urbanBoundaryHeightStable = stimP->d_urbanBoundaryHeightStable[iPixel];
	prec ruralElement_Q_sen_srf = ruralElement.q_sen_srf;
	// 更新温度剖面下边界条件
	RSMDef->tempProfileL_RS[0] = T_air;

	// 计算压力分布
	for (int i = 0; i < RSMDef->indexHeightLayerRef_RS - 1; i++) {
		int iz = RSMDef->indexHeightLayerRef_RS - 1 - i;
		prec exponent = _constGasDryAir / _cAir;
		prec temp1 = pow(RSMDef->presProfileL_RS[iz], exponent);
		prec temp2 = pow(Pb, exponent);
		prec temp3 = (1.0 / RSMDef->tempProfileL_RS[iz] + 1.0 / RSMDef->tempProfileL_RS[iz - 1]) * 0.5 * RSMDef->dHeightLayerL_RS[iz];
		prec bb = pow(temp1 + (_gravity / _cAir) * temp2 * temp3, 1.0 / exponent);
		RSMDef->presProfileL_RS[iz - 1] = pow(
			temp1 + (_gravity / _cAir) * temp2 * temp3,
			1.0 / exponent
		);
	}

	// 计算实际温度分布
	for (int iz = 0; iz < RSMDef->indexHeightLayerRef_RS; iz++) {
		RSMDef->tempRealProfileL_RS[iz] = RSMDef->tempProfileL_RS[iz] * pow(
			RSMDef->presProfileL_RS[iz] / Pb,
			_constGasDryAir / _cAir
		);
	}

	// 计算密度分布
	for (int iz = 0; iz < RSMDef->indexHeightLayerRef_RS; iz++) {
		RSMDef->densityProfileCenterL_RS[iz] = RSMDef->presProfileL_RS[iz] / (_constGasDryAir * RSMDef->tempRealProfileL_RS[iz]);
	}

	RSMDef->densityProfileSideL_RS[0] = RSMDef->densityProfileCenterL_RS[0];
	for (int iz = 1; iz < RSMDef->indexHeightLayerRef_RS; iz++) {
		RSMDef->densityProfileSideL_RS[iz] = (
			RSMDef->densityProfileCenterL_RS[iz] * RSMDef->dHeightLayerL_RS[iz - 1] +
			RSMDef->densityProfileCenterL_RS[iz - 1] * RSMDef->dHeightLayerL_RS[iz]
			) / (RSMDef->dHeightLayerL_RS[iz - 1] + RSMDef->dHeightLayerL_RS[iz]);
	}

	// 设置最后一个侧面密度
	RSMDef->densityProfileSideL_RS[RSMDef->indexHeightLayerRef_RS] = RSMDef->densityProfileCenterL_RS[RSMDef->indexHeightLayerRef_RS - 1];

	// 计算扩散系数
	prec coefDiffusion[NUM_MESO_PROFILE] = { 0.0 };
	prec ustarRur;

	diffusion_coefficient(
		RSMDef->densityProfileCenterL_RS[0],
		RSMDef->heightLayerL_RS,
		RSMDef->dHeightLayerL_RS,
		RSMDef->lengthRoughness_RS,
		RSMDef->lengthDisplacement_RS,
		RSMDef->tempProfileL_RS[0],
		ruralElement_Q_sen_srf,
		RSMDef->indexHeightLayerRef_RS,
		windSpeed,
		stimP->d_Forced_u_friction,
		stimP->d_windStationHeight[iPixel],
		RSMDef->tempProfileL_RS, // 传递 th 作为数组
		urbanBoundaryHeightStable,
		coefDiffusion,
		&ustarRur
	);

	// 求解扩散方程
	diffusion_equation(
		RSMDef->indexHeightLayerRef_RS,
		RSMDef->tempProfileL_RS,
		RSMDef->densityProfileCenterL_RS,
		RSMDef->densityProfileSideL_RS,
		coefDiffusion,
		RSMDef->dHeightLayerL_RS
	);

	// 计算风速剖面
	for (int iz = 0; iz < RSMDef->indexHeightLayerRef_RS; iz++) {
		prec temp = (RSMDef->heightLayerL_RS[iz] - RSMDef->lengthDisplacement_RS) / RSMDef->lengthRoughness_RS;
		if (temp < 1.0) {
			// 如果 temp 小于 1，则风速廓线为 0
			RSMDef->windProfileL_RS[iz] = 0.0;
		}
		else {
			// 否则正常计算对数廓线
			RSMDef->windProfileL_RS[iz] =
				(ustarRur / _constVonKarman) * log(temp);
		}
	}

	// 计算平均压力
	RSMDef->presUrban_RS = 0.0;
	prec total_height = RSMDef->heightLayerL_RS[RSMDef->indexHeightLayerRef_RS - 1] + RSMDef->dHeightLayerL_RS[RSMDef->indexHeightLayerRef_RS - 1] / 2.0;
	for (int iz = 0; iz < RSMDef->indexHeightLayerUnstable_RS; iz++) {
		RSMDef->presUrban_RS += (RSMDef->presProfileL_RS[iz] * RSMDef->dHeightLayerL_RS[iz] / total_height);
	}
}

__device__ void _0206_updateBEMDefL(
	P_UCMDef& UCM,                    // 传入引用以便修改UCM的属性
	StimulationManagerP& stimP,       // 设备端的 StimulationManagerP 结构体
	SchDefT* SchDefL,                  // 调度定义数组
	BuildingP* BuildingL,              // 建筑数组
	ElementP* ElementWallL,
	ElementP* ElementRoofL,
	P_refBEM* refBEML_Array,        // BEM数据数组
	int numBuildConig,                   // 非零建筑数量
	int iPixel,                        // 当前像素索引
	int hourDay                        // 当前时间步的小时数
) {
	// 获取当前像素的参数
	prec Q_total_occ = stimP.d_Q_total_occ[iPixel];
	prec fQ_lat_occ = stimP.d_fQ_lat_occ[iPixel];
	prec fQrad_light = stimP.d_fQrad_light[iPixel];
	prec fQrad_equip = stimP.d_fQrad_equip[iPixel];

	// 计算日类型，假设 decide_dayType 函数已在设备端实现
	int julian = stimP.d_julian;
	int dayType = decide_dayType(julian);  // 需要在设备端实现或预计算

	// 循环更新每个非零建筑的BEM定义
	for (int iBLD = 0; iBLD < numBuildConig; ++iBLD) {
		int di = dayType - 1;
		int hi = hourDay;
		// 获取建筑索引
		int BLD_building_idx = iBLD;

		// 更新制冷设定温度
		BuildingL[BLD_building_idx].T_cool_set_day = SchDefL[iBLD].TCoolSchL.data[di][hi] + 273.15;
		BuildingL[BLD_building_idx].T_cool_set_night = BuildingL[BLD_building_idx].T_cool_set_day;

		// 更新制热设定温度
		BuildingL[BLD_building_idx].T_heat_set_day = SchDefL[iBLD].THeatingSchL.data[di][hi] + 273.15;
		BuildingL[BLD_building_idx].T_heat_set_night = BuildingL[BLD_building_idx].T_heat_set_day;

		// 计算内部热增益
		// 计算电气插入功率 q_elecPluging_perfloor (W/m²) = q_elecPlugin_max (W/m²) * fElecPlugingSchL.data[di][hi] ()
		refBEML_Array[iBLD].q_elecPluging_perfloor = SchDefL[iBLD].q_elecPlugin_max * SchDefL[iBLD].fElecPlugingSchL.data[di][hi];

		// 计算照明功率 q_light_perfloor (W/m²) = q_light_max (W/m²) * fLightSchL.data[di][hi] ()
		refBEML_Array[iBLD].q_light_perfloor = SchDefL[iBLD].q_light_max * SchDefL[iBLD].fLightSchL.data[di][hi];

		// 计算每平方米人数 numPeoplePerSqMeter (人/m²) = numPeoplePerSqMeter (人/m²) * fNumPeopleSchL.data[di][hi] ()
		refBEML_Array[iBLD].numPeoplePerSqMeter = SchDefL[iBLD].numPeoplePerSqMeter * SchDefL[iBLD].fNumPeopleSchL.data[di][hi];
		//printf("refSCH.numPeoplePerSqMeter = %f\n", SchDefL[iBLD].numPeoplePerSqMeter); // d整形，f浮点

		// 计算人员感应热量 q_sen_people_perfloor (W/m²) = Q_total_occ (W) * (1.0 - fQ_lat_occ) * numPeoplePerSqMeter (人/m²)
		refBEML_Array[iBLD].q_sen_people_perfloor = Q_total_occ * (1.0 - fQ_lat_occ) * refBEML_Array[iBLD].numPeoplePerSqMeter;

		// 更新热水使用和通风
		refBEML_Array[iBLD].fluxHotWater_perfloor = SchDefL[iBLD].usageHotWaterMax * SchDefL[iBLD].usageHotWaterSchL.data[di][hi];
		BuildingL[BLD_building_idx].Ventilation = SchDefL[iBLD].Ventilation;

		// 更新燃气使用，q_Gas 通常代表来自燃气设备的热量，例如用于供暖、热水等。这部分热量属于外部供暖系统提供的能量，而不是内部活动本身产生的热增益。因此，q_Gas 不包含在 q_inner_perfloor 中。
		refBEML_Array[iBLD].q_gas_perfloor = SchDefL[iBLD].q_gas_max * SchDefL[iBLD].fGasSchL.data[di][hi];
		//refBEML_Array[iBLD].q_elecPluging_perfloor = 0.0;
		// 计算总内部热量

		prec q_inner_perfloor = refBEML_Array[iBLD].q_light_perfloor + refBEML_Array[iBLD].q_elecPluging_perfloor + refBEML_Array[iBLD].q_sen_people_perfloor;

		BuildingL[BLD_building_idx].q_heating_inner_day_perfloor = q_inner_perfloor;
		BuildingL[BLD_building_idx].q_heating_inner_night_perfloor = q_inner_perfloor;

		// 更新辐射和潜热分数
		// fQrad_light（照明设备的辐射分数）无单位，refBEML_Array[iBLD].q_Light（照明设备的热输出）单位为 W/m²
		// fQrad_equip（电器设备的辐射分数）无单位，refBEML_Array[iBLD].q_ElecPluging（电器设备的热输出）单位为 W/m²
		// q_inner（内部总热输出）单位为 W/m²
		//BuildingL[BLD_building_idx].ratio_Q_rad2inner =
		//	(fQrad_light * refBEML_Array[iBLD].q_light_perfloor + fQrad_equip * refBEML_Array[iBLD].q_elecPluging_perfloor) / q_inner_perfloor;
		//BuildingL[BLD_building_idx].ratio_Q_lat2inner =
		//	(fQ_lat_occ * Q_total_occ * refBEML_Array[iBLD].numPeoplePerSqMeter) / q_inner_perfloor;
		if (fabs(q_inner_perfloor) < 1e-8) {
			BuildingL[BLD_building_idx].ratio_Q_lat2inner = 0.0;
		}
		else {
			BuildingL[BLD_building_idx].ratio_Q_lat2inner =
				(fQ_lat_occ * Q_total_occ * refBEML_Array[iBLD].numPeoplePerSqMeter) / q_inner_perfloor;
		}
		if (fabs(q_inner_perfloor) < 1e-8) {
			BuildingL[BLD_building_idx].ratio_Q_lat2inner = 0.0;
		}
		else {
			BuildingL[BLD_building_idx].ratio_Q_lat2inner =
				(fQ_lat_occ * Q_total_occ * refBEML_Array[iBLD].numPeoplePerSqMeter) / q_inner_perfloor;
		}
		//if (iBLD == 3)
		//{
		//	printf("BuildingL[BLD_building_idx].ratio_Q_rad2inner = %f\n", BuildingL[BLD_building_idx].ratio_Q_rad2inner); // d整形，f浮点
		//}
		P_refBEM BEM = refBEML_Array[BLD_building_idx];
		int Element_wall_idx = BEM.Element_wall_idx;
		int Element_roof_idx = BEM.Element_roof_idx;
		int numFirstZero = findFirstZeroIndexPlusOne(ElementWallL[Element_wall_idx].layerTempL, MAX_LAYER_MAT);
		refBEML_Array[BLD_building_idx].T_wallex = ElementWallL[Element_wall_idx].layerTempL[0];
		refBEML_Array[BLD_building_idx].T_wallin = ElementWallL[Element_wall_idx].layerTempL[numFirstZero -1]	;
		numFirstZero = findFirstZeroIndexPlusOne(ElementRoofL[Element_roof_idx].layerTempL, MAX_LAYER_MAT);
		refBEML_Array[BLD_building_idx].T_roofex =ElementRoofL[Element_roof_idx].layerTempL[0]  ;
		refBEML_Array[BLD_building_idx].T_roofin = ElementRoofL[Element_roof_idx].layerTempL[numFirstZero -1];

	}

	// 如果有其他UCM属性被更新，请继续在此处赋值
	// 例如：
	// UCM.someOtherProperty = computed_value;
}

// 定义CUDA device函数
__device__ void _0207_exeUCModel_Macro(
	P_UCMDef& UCM, // 传入引用以便修改UCM的属性
	P_RSMDef& RSMDef,
	StimulationManagerP& stimP,
	P_refBEM* refBEML_Array, // 假设P_refBEM*应该是P_refBEMDef*
	BuildingP* BuildingL,
	ElementP* ElementMassL,
	ElementP* ElementWallL,
	ElementP* ElementRoofL,
	ElementP& roadElement,
	ElementP& waterElement,
	int numBuildConig,
	prec windSpeed,
	prec Pb,
	prec Lhorizon,
	prec waterTemp,
	prec secDay,
	int iPixel,
	//prec numSecondOneStep,
	prec f_lat_grass,
	prec f_lat_tree,
	prec deepSoilTemp,
	prec precipitation
) {
	// 直接使用结构体成员变量，无需中间变量
	prec waterdeep = stimP.d_waterdeep[iPixel];
	prec albedoVeg = stimP.d_albedoVeg[iPixel];
	prec zRef = RSMDef.heightLayerL_RS[RSMDef.indexHeightLayerRef_RS - 1];

	// 计算风速
	prec windSpeed_Hbuilding, windSpeed_Hroof, windSpeed_Hground, windSpeedExchange;
	fluxT::calc_windSpeed_UC(
		UCM.heightBld, UCM.canWidth_UC, UCM.domainWidth_UC,
		UCM.lengthRoughnessUrban, UCM.heighDisplacementUrban,
		windSpeed, zRef, stimP.d_windStationHeight[iPixel], RSMDef.lengthRoughness_RS,
		Pb, UCM.T_air_UC, UCM.Hum_UC, UCM.q_sen_UC, stimP.d_exCoeff[iPixel],
		windSpeed_Hbuilding, windSpeed_Hroof, windSpeed_Hground, windSpeedExchange
	);

	// 更新UCM风速
	UCM.WindSpeed_UC = windSpeed_Hbuilding;
	UCM.windSpeedExchange_UC = windSpeedExchange;
	/*
	windSpeed_Hbuilding, windSpeed_Hroof, windSpeed_Hground = windSpeed, windSpeed, windSpeed;
	UCM.WindSpeed_UC = windSpeed;
	UCM.windSpeedExchange_UC = windSpeedExchange;
	*/
	int numFirstZero = 0.0;
	// 遍历建筑物
	for (int j = 0; j < numBuildConig; ++j) {
		// 对每个建筑物进行能量计算
		fluxT::singleBEcalc(
			refBEML_Array, BuildingL, ElementMassL, ElementWallL, ElementRoofL,
			j, waterTemp, Pb, secDay,
			UCM.T_air_UC, UCM.heightBld, UCM.ratioHW, UCM.coverBld, UCM.Hum_UC
		);

		int BLD_building_idx = refBEML_Array[j].BLD_building_idx;
		// 更新电力消耗
		//refBEML_Array[j].Q_ElecCool = BuildingL[BLD_building_idx].q_cool_consump_perfloor * refBEML_Array[j].fl_area;

		// 更新屋顶红外辐射
		int Element_roof_idx = refBEML_Array[j].Element_roof_idx;
		ElementRoofL[Element_roof_idx].Lhorizon = ElementRoofL[Element_roof_idx].emissivity *
			(Lhorizon - _sigma * pow(ElementRoofL[Element_roof_idx].layerTempL[0], 4));

		// 更新墙体红外辐射
		int Element_wall_idx = refBEML_Array[j].Element_wall_idx;
		prec unused_var; // 根据原C++代码的声明
		fluxT::exe_L_calc(
			UCM.vf_floor2sky_UC, UCM.vf_wall2sky_UC, UCM.roadShad_UC,
			Lhorizon, roadElement.emissivity, ElementWallL[Element_wall_idx].emissivity,
			UCM.T_road_UC, ElementWallL[Element_wall_idx].layerTempL[0],
			unused_var, ElementWallL[Element_wall_idx].Lhorizon
		);

		// 更新元素温度 (Update element temperature)
		int Element_mass_idx = refBEML_Array[j].Element_mass_idx; // 假设我们有这个索引
		prec zx[MAX_LAYER_MAT] = { 0.0 }; // 初始化 zx 数组，可以根据需要赋予其他值
		// 调用 Conduction 函数更新层温度
		numFirstZero = findFirstZeroIndexPlusOne(ElementMassL[Element_mass_idx].layerTempL, MAX_LAYER_MAT);
		Conduction(
			numFirstZero,                             // num_nonzero
			BuildingL[BLD_building_idx].fluxMass,    // q_ext
			1,                                       // boundCond_1q2T
			0.0,                                     // T_inner
			BuildingL[BLD_building_idx].fluxMass,    // q_inner_perfloor
			ElementMassL[Element_mass_idx].layerTempL,       // layerTempL
			ElementMassL[Element_mass_idx].layerVolHeatL,    // layerVolHeatL
			ElementMassL[Element_mass_idx].layerThermalCondL, // layerThermalCondL
			ElementMassL[Element_mass_idx].layer_thicknessL, // layer_thicknessL
			zx                                       // zx
		);
		for (int j = 0; j < MAX_LAYER_MAT; ++j) {
			ElementMassL[Element_mass_idx].layerTempL[j] = zx[j];
		}  	/*new*/

		// 更新屋顶表面温度
		int boundCond_1q2T = 1;
		numFirstZero = findFirstZeroIndexPlusOne(ElementRoofL[Element_roof_idx].layerTempL, MAX_LAYER_MAT);
		ElementRoofL[Element_roof_idx] =
			fluxT::exe_Tsrf_calc_urban(
				ElementRoofL[Element_roof_idx], numFirstZero,
				UCM.T_air_UC,                    // T_air
				windSpeed_Hroof,                 // wind
				boundCond_1q2T,
				BuildingL[BLD_building_idx].fluxRoof,
				deepSoilTemp);

		// 更新墙体表面温度
		numFirstZero = findFirstZeroIndexPlusOne(ElementWallL[Element_wall_idx].layerTempL, MAX_LAYER_MAT);
		ElementWallL[Element_wall_idx] =
			fluxT::exe_Tsrf_calc_urban(
				ElementWallL[Element_wall_idx], numFirstZero,
				UCM.T_air_UC,
				windSpeed_Hbuilding,
				boundCond_1q2T,
				BuildingL[BLD_building_idx].fluxWall,
				deepSoilTemp);
	}

	// 计算UCM_roofTemp和UCM_wallTemp
	UCM.roofTemp = 0.0;
	UCM.wallTemp = 0.0;
	for (int j = 0; j < numBuildConig; ++j) {
		UCM.wallTemp += refBEML_Array[j].frac * ElementWallL[refBEML_Array[j].Element_wall_idx].layerTempL[0];
		UCM.roofTemp += refBEML_Array[j].frac * ElementRoofL[refBEML_Array[j].Element_roof_idx].layerTempL[0];
	}

	// 更新道路红外计算
	prec roadElement_LHorizonEPW, roadElement_unused;
	fluxT::exe_L_calc(
		UCM.vf_floor2sky_UC, UCM.vf_wall2sky_UC, UCM.roadShad_UC,
		Lhorizon, roadElement.emissivity, roadElement.emissivity,
		UCM.T_road_UC, UCM.wallTemp,
		roadElement_LHorizonEPW, roadElement_unused
	);

	// 更新道路表面温度
	int boundCond_road = 2;
	numFirstZero = findFirstZeroIndexPlusOne(roadElement.layerTempL, MAX_LAYER_MAT);
	prec road_grass_coverage = UCM.coverGrass / (1.0 - UCM.coverBld);
	prec road_tree_coverage = UCM.coverTree / (1.0 - UCM.coverBld);
	roadElement =
		fluxT::exe_Tsrf_calc_road(
			roadElement, numFirstZero,
			UCM.Hum_UC,
			UCM.T_air_UC,
			windSpeed_Hground,
			boundCond_road,
			0.0,                // q_inner
			albedoVeg,
			f_lat_grass,
			f_lat_tree,
			deepSoilTemp,
			Pb,
			precipitation,
			road_tree_coverage,
			road_grass_coverage);
	UCM.T_road_UC = roadElement.layerTempL[0];

	// 更新水体红外计算
	prec waterElement_LHorizonEPW, waterElement_unused;
	fluxT::exe_L_calc(
		UCM.vf_floor2sky_UC, UCM.vf_wall2sky_UC, UCM.roadShad_UC,
		Lhorizon, waterElement.emissivity, waterElement.emissivity,
		UCM.T_water_UC, UCM.wallTemp,
		waterElement_LHorizonEPW, waterElement_unused
	);

	// 更新水体表面温度
	numFirstZero = findFirstZeroIndexPlusOne(waterElement.layerTempL, MAX_LAYER_MAT);
	waterElement =
		fluxT::exe_Tsrf_calc_water(
			waterElement, numFirstZero,
			UCM.Hum_UC,        // hum
			UCM.T_air_UC,      // T_air
			windSpeed_Hground, // wind
			boundCond_road,
			0.0,               // q_inner
			waterdeep,
			deepSoilTemp,
			Pb);
	UCM.T_water_UC = waterElement.layerTempL[0];
	// #todo UCM.T_road_UC,UCM.T_water_UC roadElement_LHorizonEPW waterElement_LHorizonEPW 这些都可以导出

}

// 定义CUDA device函数
__device__ void _0208_exeUCModel_Micro(
	P_UCMDef& UCM,
	ElementP& roadElement,
	ElementP& waterElement,
	P_refBEM* refBEML_Array, // 假设P_refBEM*应该是P_refBEMDef*
	BuildingP* BuildingL,
	ElementP* ElementWallL,
	ElementP* ElementRoofL,
	int numBuildConig,
	prec Pb,
	prec hum,
	prec T_ubl
) {
	// 初始化变量
	UCM.roofTemp = 0.0;
	UCM.wallTemp = 0.0;
	UCM.q_roof = 0.0;
	UCM.q_ubl = 0.0;
	UCM.Q_light = 0.0;
	UCM.Q_elecPlug = 0.0;
	UCM.Q_energyTotal = 0.0;
	UCM.T_mrt_UC = 0.0; // 此函数中未使用，但已初始化

	const prec Cp_air = DataGlobalConstants::C_AIR;

	/* ---------- 1.  空气密度 ---------- */
	prec airDensityUC = Pb / (1000.0 * 0.287042 * UCM.T_air_UC * (1.0 + 1.607858 * UCM.Hum_UC));
	prec airDensityUBL = Pb / (1000.0 * 0.287042 * T_ubl * (1.0 + 1.607858 * hum));

	/* ---------- 2.  辅助热通量变量 ---------- */
	prec q_window = 0.0;
	prec q_hvac = 0.0;
	prec q_vent = 0.0;
	prec Q_gas = 0.0;
	prec Q_elecCooling = 0.0;
	prec AreaElecCooling = 0.0;

	prec Q_elecHeating = 0.0;
	prec AreaElecHeating = 0.0;

	/* ===========================================================
	   【核心差异 1】道路温度 roadTemp 的加权算法
	   Python 端按树/草/路/水四类加权；CPP 之前仅考虑 waterFrac。
	   =========================================================== */
	   // [新增] 计算各类路面分区面积
	prec pixelArea = UCM.roofArea_UC + UCM.roadArea_UC;
	prec A_tree = UCM.coverTree * pixelArea;
	prec A_grass = UCM.coverGrass * pixelArea;
	prec A_water = UCM.coverWater * pixelArea;
	prec road_grass_coverage = UCM.coverRoad * UCM.coverGrass;
	prec road_tree_coverage = UCM.coverRoad * UCM.coverTree;
	prec road_water_coverage = UCM.coverRoad * UCM.coverWater;
	// [新增] 非植被且不含水的裸路面面积
	prec A_hard = (1.0 - road_grass_coverage - road_tree_coverage - road_water_coverage) * UCM.roadArea_UC;

	// [新增] 使用四类表面加权平均得到 roadTemp
	prec roadTemp =
		((UCM.T_tree_C + KelvinConv) * A_tree +
			(UCM.T_grass_C + KelvinConv) * A_grass +
			roadElement.layerTempL[0] * A_hard +
			waterElement.layerTempL[0] * A_water) /
		(A_tree + A_grass + A_hard + A_water);
	prec roadTempVegPart =
		((UCM.T_tree_C + KelvinConv) * A_tree +
			(UCM.T_grass_C + KelvinConv) * A_grass ) /
		(A_tree + A_grass + A_hard + A_water);
	/* ---------- 3.  基础热平衡量 ---------- */
	prec h_conv = roadElement.H_conv;

	// 道路感热 + 边界层交换
	prec Q_can = roadTemp * h_conv * UCM.roadArea_UC;
	prec UA = h_conv * UCM.roadArea_UC;

	Q_can += T_ubl * UCM.roadArea_UC * UCM.windSpeedExchange_UC * Cp_air * airDensityUBL;
	UA += UCM.roadArea_UC * UCM.windSpeedExchange_UC * Cp_air * airDensityUBL;

	/* ---------- 4.  植被显热 ---------- */
	//prec  k_treeArea = 1 + 2 * UCM.heightTree / C_RADIUS_CANOPY;
	prec q_grass = (UCM.q_sen_grass + UCM.q_lat_grass) * UCM.coverGrass;   // 与原先一致
	prec q_tree = (UCM.q_sen_tree + UCM.q_lat_tree) * UCM.coverTree;
	prec q_veg = q_grass + q_tree;
	/* ===========================================================
	   为保持一致，改用 Python 的公式，命名保持不变
	   =========================================================== */
	   // [修改] Q_gain 采用屋顶面积而非 pixelArea 来加权交通显热
	Q_can += UCM.q_traffic_UC * pixelArea + pixelArea * q_veg;

	UCM.Q_gndConv = roadTemp * h_conv * UCM.roadArea_UC;
	UCM.Q_vegConv = roadTempVegPart * h_conv * UCM.roadArea_UC;
	UCM.Q_Tubl = T_ubl * UCM.roadArea_UC * UCM.windSpeedExchange_UC * Cp_air * airDensityUBL;
	UCM.Q_traffic = UCM.q_traffic_UC * pixelArea;
	UCM.Q_leafConv = pixelArea * q_veg;

	UCM.Q_bldVent = 0.0;
	UCM.Q_bldOther = 0.0;

	// 建筑对峡谷的贡献
	for (int iBuild = 0; iBuild < numBuildConig; iBuild++) {
		// 获取 refBEM 数据
		int BLD_building_idx = iBuild;
		int Element_mass_idx = iBuild;
		int Element_wall_idx = iBuild;
		int Element_roof_idx = iBuild;

		// 获取建筑相关数据
		BuildingP& building = BuildingL[BLD_building_idx];
		ElementP& element_wall = ElementWallL[Element_wall_idx];
		ElementP& element_roof = ElementRoofL[Element_roof_idx];

		// Define variables for clarity
		prec T_indoor = building.indoor_temp;
		prec T_wall = element_wall.layerTempL[0];
		prec R_glazing = building.ratioGlaze;
		prec A_window = R_glazing * UCM.facArea_UC;
		prec A_wall = (1.0 - R_glazing) * UCM.facArea_UC;
		prec U_window = building.U_value;

		prec Q_onebldIndoor = refBEML_Array[iBuild].frac * (
			T_indoor * A_window * U_window +    // 窗户热传递：室内温度 (°C) * 窗户面积 (m²) * 窗户热传导系数 (W/m²K)
			T_wall * A_wall * h_conv +          // 墙体对流热传递：墙体温度 (°C) * 墙体面积 (m²) * 对流换热系数 (W/m²K)
			(T_indoor * UCM.roofArea_UC * building.Ventilation * building.nFloor * Cp_air * airDensityUC) + // 通风热传递：室内温度 (°C) * 屋顶面积 (m²) * 通风量 (m³/s) * 楼层数 * 空气比热容 (J/kgK) * 空气密度 (kg/m³)
			(T_indoor * UCM.roofArea_UC * building.Infiltration * UCM.heightBld / 3600.0 * Cp_air * airDensityUC) // 渗透热传递：室内温度 (°C) * 屋顶面积 (m²) * 渗透量 (m³/h) * 建筑高度 (m) / 3600 (s/h) * 空气比热容 (J/kgK) * 空气密度 (kg/m³)
			);
		// 更新 Q_ref，参考热流量
		Q_can += Q_onebldIndoor;
		UCM.Q_bldVent += Q_onebldIndoor;

		// 更新 U，传热系数
		UA += refBEML_Array[iBuild].frac * (
			A_window * U_window +               // 窗户热传递系数：窗户面积 (m²) * 窗户热传导系数 (W/m²K)
			A_wall * h_conv +                   // 墙体对流换热系数：墙体面积 (m²) * 对流换热系数 (W/m²K)
			(UCM.roofArea_UC * building.Ventilation * building.nFloor * Cp_air * airDensityUC) + // 通风热传递系数：屋顶面积 (m²) * 通风量 (m³/s) * 楼层数 * 空气比热容 (J/kgK) * 空气密度 (kg/m³)
			(UCM.roofArea_UC * building.Infiltration * UCM.heightBld / 3600.0 * Cp_air * airDensityUC) // 渗透热传递系数：屋顶面积 (m²) * 渗透量 (m³/h) * 建筑高度 (m) / 3600 (s/h) * 空气比热容 (J/kgK) * 空气密度 (kg/m³)
			);

		prec Q_onebldInput = refBEML_Array[iBuild].frac * (
			UCM.roofArea_UC * building.q_sen_waste * UCM.f_mix_hvac2street + // 感热废热：屋顶面积 (m²) * 废热功率 (W/m²) *  Fraction of HVAC waste heat released to street canyon [-]
			(building.ratioGlaze * UCM.facArea_UC * element_wall.K_receive * (1.0 - building.SHGC)) // 太阳辐射接收：玻璃比率 * 外立面面积 (m²) * 墙体接收系数 (W/m²K) * （1 - 太阳热增益系数）
			);
		// 更新 Q_gain，热增益
		Q_can += Q_onebldInput;
		UCM.Q_bldOther += Q_onebldInput;

		// 更新 Q_ref 和 UA
		UCM.roofTemp += refBEML_Array[iBuild].frac * element_roof.layerTempL[0]; //  element_roof.layerTempL 有错
		UCM.wallTemp += refBEML_Array[iBuild].frac * T_wall;
		//Q_gain = 0.0;
		// 更新 Q_ubl
		UCM.q_ubl += refBEML_Array[iBuild].frac * UCM.coverBld * (
			element_roof.q_sen_srf +
			building.q_sen_waste * (1.0 - UCM.f_mix_hvac2street)
			);
	}

	// 求解峡谷空气温度
	prec Q6 = UCM.Q_traffic + UCM.Q_leafConv + UCM.Q_Tubl +
		UCM.Q_gndConv + UCM.Q_bldVent + UCM.Q_bldOther;
	//printf("Q6 - Q2 = %f\n", Q6 - Q2); // d整形，f浮点
	UCM.UA = UA;
	UCM.T_air_UC = Q_can / UA;

	// 计算热通量
	prec q_road = h_conv * (roadTemp - UCM.T_air_UC) * (1.0 - UCM.coverBld);
	UCM.q_ubl += UCM.windSpeedExchange_UC * Cp_air * airDensityUC * (UCM.T_air_UC - T_ubl) * (1.0 - UCM.coverBld);
	prec q_wall = h_conv * (UCM.wallTemp - UCM.T_air_UC) * UCM.ratioHW;
	prec q_traffic = UCM.q_traffic_UC;

	// 每城市面积的建筑能量输出
	prec T_can = UCM.T_air_UC;
	for (int iBuild = 0; iBuild < numBuildConig; iBuild++) {
		// 获取 refBEM 数据
		int BLD_building_idx = iBuild;
		int Element_mass_idx = iBuild;
		int Element_wall_idx = iBuild;
		int Element_roof_idx = iBuild;

		// 获取建筑相关数据
		BuildingP& building = BuildingL[BLD_building_idx];
		ElementP& element_wall = ElementWallL[Element_wall_idx];
		ElementP& element_roof = ElementRoofL[Element_roof_idx];

		// 更新 Q_window
		q_window += refBEML_Array[iBuild].frac * UCM.ratioHW * building.ratioGlaze * building.U_value * (building.indoor_temp - T_can);
		q_window += refBEML_Array[iBuild].frac * UCM.ratioHW * building.ratioGlaze * element_wall.K_receive * (1.0 - building.SHGC);

		// 更新 Q_vent
		q_vent += refBEML_Array[iBuild].frac * UCM.coverBld * Cp_air * airDensityUC * (
			building.Ventilation * building.nFloor + building.Infiltration * UCM.heightBld / 3600.0
			) * (building.indoor_temp - T_can);

		// 更新 Q_hvac
		q_hvac += refBEML_Array[iBuild].frac * UCM.coverBld * building.q_sen_waste * UCM.f_mix_hvac2street;

		// 更新 UCM.Q_roof
		UCM.q_roof += refBEML_Array[iBuild].frac * UCM.coverBld * element_roof.q_sen_srf;

		// 更新电能和气体总量
		//UCM.Q_elecTotal += refBEML_Array[iBuild].fl_area * building.q_ElecTotal
		Q_gas += refBEML_Array[iBuild].fl_area * building.q_gas_perfloor ;

		// 更新电冷却和区域电冷却面积
		Q_elecCooling += building.q_cool_consump_perfloor * refBEML_Array[iBuild].fl_area;
		AreaElecCooling += building.q_cool_consump;
		// 更新电冷却和区域电冷却面积  /*Q_elecHeating + 是新加的20260109，在论文投稿之后*/
		Q_elecHeating += building.q_heat_consump_perfloor * refBEML_Array[iBuild].fl_area;
		AreaElecHeating += building.q_heat_consump;
		// 更新照明和电插头能耗
		UCM.Q_light += refBEML_Array[iBuild].fl_area * refBEML_Array[iBuild].q_light_perfloor;
		UCM.Q_elecPlug += refBEML_Array[iBuild].fl_area * refBEML_Array[iBuild].q_elecPluging_perfloor;

	}

	// 降雨
	// 总显热
	/*
	由于
	q_inner_perfloor ← q_light_perfloor + q_elecPluging_perfloor + q_sen_people_perfloor
	q_sen_waste ← q_sen_heat_demand 和 q_sen_cool_demand ← q_inner_perfloor
	Q_hvac ← q_sen_waste
	所以
	这里不需要 + Q_gas + Q_elecCooling + UCM.Q_light + UCM.Q_elecPlug
	*/
	UCM.Q_elecCooling = Q_elecCooling;
	UCM.Q_elecHeating = Q_elecHeating;  /*Q_elecHeating + 是新加的20260109，在论文投稿之后*/
	UCM.q_sen_UC = q_wall + q_road + q_vent + q_window + q_hvac + q_traffic +
		UCM.q_roof + q_veg;
	UCM.Q_energyTotal = Q_elecCooling  + UCM.Q_light + UCM.Q_elecPlug + Q_gas;  /*Q_elecHeating + 是新加的20260109，在论文投稿之后*/

}

// 定义CUDA device函数
// 假设已包含需要的头文件与类型定义：prec, P_UCMDef, WeatherPManager, P_Weather, PsychrometricsResult, KelvinConv 等
// 注意：pow/exp/tan 等数学函数在 device 侧可用（<math.h>/<cmath> 或 CUDA math functions）

__device__ void _0210_exeCOMFAmodel(
	P_UCMDef& UCM,
	const WeatherPManager& weatherP,
	P_Weather& weatherParamP
) {
	// ===== cal_COMFA 中在此函数拿不到的输入：按默认值硬编码 =====
	const prec height_m_default = (prec)1.8;     // 身高 [m]
	const prec weight_kg_default = (prec)78.0;   // 体重 [kg]
	const prec rcl_clo_default = (prec)0.264;   // 服装 [clo]
	const prec Ma_default = (prec)116.0;   // 代谢基准 [W/m2]（用于活动系数缩放）
	const int  sex_default = 1;             // 1=male, 2=female
	const int  age_default = 38;            // 年龄 [yr]
	const prec alt_default = (prec)40.0;    // 太阳高度角 [deg]

	// ===== 从 UCM / weatherParamP 取得环境输入 =====
	const prec T_air_UC = UCM.T_air_UC; // [K]
	PsychrometricsResult result = psychrometrics(T_air_UC, weatherParamP.hum, weatherParamP.Pb);

	const prec tAirC = T_air_UC - KelvinConv;   // 空气温度 [°C]
	const prec vAir = UCM.WindSpeed_UC;        // 风速 [m/s]
	const prec SVF = UCM.vf_floor2sky_UC;     // 天空角系数 [-]
	const prec beam = UCM.beam_road_UC;        // 直射透过率 [-]
	const prec K_dif = weatherParamP.K_dif;     // 散射短波 [W/m2]
	const prec K_dir = weatherParamP.K_dir;     // 直射短波 [W/m2]
	const prec ksolar_eff = max((prec)0, SVF * K_dif + beam * K_dir); // 有效短波

	// 相对湿度：既兼容 [0–1] 也兼容 [%]
	const prec rh_in = result.phi;
	const prec rh_pct = (rh_in <= (prec)1.5) ? rh_in : (rh_in / (prec)100.0); // 转为 0–1

	// ===== 将默认值载入工作变量（可按需外部接入后替换）=====
	prec height_m = height_m_default;
	prec weight_kg = weight_kg_default;
	prec rcl_clo = rcl_clo_default;
	prec Ma = Ma_default;
	int  sex = sex_default;
	int  age = age_default;
	prec alt = alt_default;

	// ======== 开始 COMFA 计算（等价于 cal_COMFA）========
	const prec tAirK = tAirC + (prec)273.15;
	const prec kSolar = ksolar_eff;

	// --- 服装热阻转换（clo → s/m）---
	const prec rclKMn2Wn1 = (prec)0.155 * rcl_clo;
	const prec rCoStatic = (rclKMn2Wn1 / (prec)0.082) * (prec)100.0; // clo2sm
	const prec rCoVaporStatic = rCoStatic * (prec)2.74524064171123;
	const prec vActivity = (prec)0.0;
	const prec vRelative = (prec)1.92;
	const prec rCoVapor = rCoVaporStatic * ((prec)(-0.8) * ((prec)1 - exp(-(vRelative / (prec)1.095))) + (prec)1);
	const prec rClo = rCoStatic * ((prec)(-0.37) * ((prec)1 - exp(-(vActivity / (prec)0.72))) + (prec)1);

	// --- 辐射吸收（calRad）---
	const prec albedoCo = (prec)0.37;
	const prec difFrac = (prec)10.0;
	const prec albedoSky = (prec)0.0;
	const prec albedoGnd = (prec)25.0;
	const prec DHI = (difFrac * kSolar / (prec)100.0);
	const prec difFracPct = difFrac / (prec)100.0;
	const prec RadianConv = (prec)0.017453293;
	const prec altRad = alt * RadianConv;

	prec tanAlt = tan(altRad);
	if (tanAlt == (prec)0) tanAlt = (prec)1e-6; // 防止除零

	const prec pi = (prec)3.141592654;
	const prec K_Flt = (((prec)1 - difFracPct) * kSolar) / tanAlt;
	const prec K_Cyl = K_Flt / pi;
	const prec albedoGndPct = albedoGnd / (prec)100.0;
	const prec L_Ref = (((kSolar * beam * albedoGndPct) / (prec)2)
		+ ((kSolar * beam * (albedoSky / (prec)100.0)) / (prec)2 / pi));
	const prec K_Abs = (((K_Cyl * beam) + (SVF * DHI) + DHI * ((prec)1 - SVF) * (albedoSky / (prec)100.0)) + L_Ref)
		* ((prec)1 - albedoCo);
	const prec L_Sky = ((prec)1.2 * ((prec)5.67e-8 * pow(tAirK, (prec)4))) - (prec)171.0;
	const prec L_Wall = (prec)0.98 * ((prec)5.67e-8 * pow(tAirK, (prec)4)) * ((prec)1 - SVF);
	const prec L_Gnd = (prec)0.98 * ((prec)5.67e-8 * pow(tAirK, (prec)4));
	const prec L_Abs = (((L_Wall + (SVF * L_Sky)) * (prec)0.5) + (L_Gnd * (prec)0.5)) * (prec)0.98;
	const prec R_Abs = (K_Abs + L_Abs) * (prec)0.8;

	// --- 代谢 ---
	const int sexInt = (sex < 2) ? 1 : 2; // 1=male, 2=female
	prec rmr;
	if (sexInt == 1) {
		rmr = (prec)10.0 * weight_kg + (prec)6.25 * height_m * (prec)100.0 - (prec)5.0 * age + (prec)5.0;
	}
	else {
		rmr = (prec)9.99 * weight_kg + (prec)6.25 * height_m * (prec)100.0 - (prec)4.92 * age - (prec)161.0;
	}
	const prec Watt = rmr / (prec)24.0 * (prec)1.163;
	const prec facActivity = Ma / (prec)80.0;
	Ma = Watt * facActivity;

	// --- 潜热份额与核心体温 ---
	const prec evap = ((prec)0.6108 * exp(((prec)17.269 * tAirC) / (tAirC + (prec)237.3))) * rh_pct;
	const prec f_Latent = (prec)0.15 - ((prec)0.0173 * evap) - ((prec)0.0014 * tAirC);
	const prec Q_Meta = ((prec)1 - f_Latent) * Ma;

	const prec tCoreC = (prec)36.5 + ((prec)0.0043) * Q_Meta;

	// --- 边界层与皮肤温 ---
	const prec ReNumber = (prec)11333.0 * vAir;
	prec rAerodynamic;
	const prec Pr13 = pow((prec)0.71, (prec)0.33);
	if (ReNumber >= (prec)40000.0) {
		rAerodynamic = (prec)0.17 / (Pr13 * (prec)0.000022 * (prec)0.0266 * pow(ReNumber, (prec)0.805));
	}
	else if (ReNumber >= (prec)4000.0) {
		rAerodynamic = (prec)0.17 / (Pr13 * (prec)0.000022 * (prec)0.193 * pow(ReNumber, (prec)0.618));
	}
	else {
		rAerodynamic = (prec)0.17 / (Pr13 * (prec)0.000022 * (prec)0.683 * pow(ReNumber, (prec)0.466));
	}

	const prec eSweat0 = (prec)0.42 * (Q_Meta - (prec)58.0);
	const prec cAir = (prec)1212.0;
	const prec rTissue = cAir / ((prec)0.13 * eSweat0 + (prec)15.0);

	const prec tSkinC = (((tCoreC - tAirC) / (rTissue + rClo + rAerodynamic)) * (rAerodynamic + rClo)) + tAirC;

	// --- 对流、表面温、长波 ---
	const prec Q_Conv = cAir * ((tSkinC - tAirC) / (rClo + rAerodynamic));
	const prec tSrfC = ((tSkinC - tAirC) / (rClo + rAerodynamic)) * rAerodynamic + tAirC;
	const prec Q_L = (prec)0.75 * (((prec)0.95 * (prec)5.67e-8) * pow(tSrfC + (prec)273.0, (prec)4));

	// --- 皮肤/空气比湿（近似用饱和蒸汽压式）---
	const prec qSkin = (prec)0.6108 * exp(((prec)17.269 * tSkinC) / (tSkinC + (prec)237.3));
	const prec qAir = evap;

	// --- 蒸发 ---
	const prec pLv = (prec)1.16 * (prec)2442.0;
	const prec rAerodynamicVapor = (prec)0.92 * rAerodynamic;
	const prec rTissueVapor = (prec)7700.0;
	const prec eDiffusion = pLv * (qSkin - qAir) / (rCoVapor + rAerodynamicVapor + rTissueVapor);
	const prec eMax = pLv * ((qSkin - qAir) / (rCoVapor + rAerodynamicVapor));
	prec Q_Evap = (prec)0.42 * (Q_Meta - (prec)58.0) + eDiffusion;
	if (eMax <= Q_Evap) Q_Evap = eMax;

	// --- 短波+长波合计辐射吸收 ---
	const prec Q_Rad = R_Abs;

	// --- 能量收支（COMFA）---
	const prec Q_Balance = Q_Meta + Q_Rad - Q_Conv - Q_Evap - Q_L;

	// 写回
	UCM.COMFA = Q_Balance; // 题意：COMFA 即 Q_Balance
}

// 定义CUDA device函数
__device__ void _0209_exeUBLmodel(
	const P_RSMDef& RSMDef,
	const StimulationManagerP& stimP,
	const P_UCMDef& UCM,
	const WeatherPManager& weatherP,
	const ElementP& ruralElement,
	const prec K_dir,
	const prec K_dif,
	int iPixel,
	prec& windSpeed,
	prec& T_ubl,
	prec T_ubl_layerUBL[MAX_LAYER_UBL]
) {
	// 常量定义
	const prec epsilon = 1e-6;

	// 直接使用结构体成员，去除中间变量
	prec dayThreshold = stimP.d_dayThreshold[iPixel];
	prec windMin = stimP.d_windMin[iPixel];
	prec circCoeff = stimP.d_circCoeff[iPixel];
	prec dayBLHeight = stimP.d_urbanBoundaryHeightStable[iPixel];
	prec nightBLHeight = stimP.d_urbanBoundaryHeightUnstable[iPixel];
	prec perimeter = 4.0 * stimP.d_charlength[iPixel];
	prec urbArea = stimP.d_charlength[iPixel] * stimP.d_charlength[iPixel];
	prec q_diffusion = max(UCM.q_sen_UC - ruralElement.q_sen_srf, 0.0);
	prec k_w = circCoeff;
	windSpeed = max(windSpeed, windMin);

	// 空气密度计算
	prec airDensityRef = 0.0;
	int indexLastLayer = RSMDef.indexHeightLayerRef_RS - 1;
	for (int iz = 0; iz < RSMDef.indexHeightLayerRef_RS; iz++) {
		airDensityRef += (RSMDef.densityProfileCenterL_RS[iz] * RSMDef.dHeightLayerL_RS[iz]) /
			(RSMDef.heightLayerL_RS[indexLastLayer] + RSMDef.dHeightLayerL_RS[indexLastLayer] / 2.0);
	}

	prec hourOfDay = weatherP.d_gmtHourCorrEPW / 3600.0;
	const prec noon = 12.0;
	const prec daylimit = dayThreshold;
	const prec nightlimit = dayThreshold;
	prec K_dirdif = K_dir + K_dif;
	bool is_day = ((K_dirdif > daylimit && (hourOfDay < noon || abs(hourOfDay - noon) < epsilon)) ||
		(K_dirdif > nightlimit && hourOfDay > noon) ||
		(UCM.q_sen_UC > 150.0));

	prec h_UBL;
	prec eqTemp;
	prec eqWind;
	prec Csurf;
	prec u_circ;
	prec advCoef;

	if (is_day) {
		h_UBL = dayBLHeight;
		eqTemp = RSMDef.tempProfileL_RS[indexLastLayer];
		eqWind = RSMDef.windProfileL_RS[indexLastLayer];
		Csurf = UCM.q_ubl * numSecondOneStep / (h_UBL * airDensityRef * _cAir);
		u_circ = k_w * pow((_gravity * q_diffusion) / (_cAir * airDensityRef * eqTemp) * h_UBL, 1.0 / 3.0);

		if (windSpeed > u_circ) {
			advCoef = stimP.d_charlength[iPixel] * eqWind * numSecondOneStep / urbArea * 1.4;
			T_ubl = (Csurf + advCoef * eqTemp + T_ubl) / (1.0 + advCoef);
			for (int i = 0; i < stimP.d_numLayerUBL[iPixel]; i++) {
				T_ubl_layerUBL[i] = T_ubl;
			}
		}
		else {
			advCoef = perimeter * u_circ * numSecondOneStep / urbArea * 1.4;
			T_ubl = (Csurf + advCoef * eqTemp + T_ubl) / (1.0 + advCoef);
			for (int i = 0; i < stimP.d_numLayerUBL[iPixel]; i++) {
				T_ubl_layerUBL[i] = T_ubl;
			}
		}
	}
	else {
		h_UBL = nightBLHeight;
		Csurf = UCM.q_ubl * numSecondOneStep / (h_UBL * airDensityRef * _cAir);
		// 调用nightforc设备函数
		prec paralLength = stimP.d_charlength[iPixel] / stimP.d_numLayerUBL[iPixel];
		prec charLength = stimP.d_charlength[iPixel];
		nightforc(
			T_ubl_layerUBL,
			h_UBL,
			paralLength,
			charLength,
			Csurf,
			RSMDef.indexHeightLayerUnstable_RS,
			RSMDef.windProfileL_RS,
			RSMDef.tempProfileL_RS,
			RSMDef.dHeightLayerL_RS,
			&T_ubl
		);
	}
}

// 内核函数
__global__ void kernel_simulation(
	StimulationManagerP* stimP,
	WeatherPManager* weatherP,
	BEMData* d_bemData,  // Add BEMData pointer
	ScheduleData* d_schData  // Add ScheduleData pointer
) {
	int iPixel = blockIdx.x * blockDim.x + threadIdx.x;
	int totalPixels = stimP->d_n_pixel; // Total number of pixels
	if (iPixel < totalPixels) {
#pragma region _0101_compute_BEM

		{
			prec cover = stimP->d_coverBld[iPixel];
			prec height = stimP->d_heightBld[iPixel];
			prec ratio = stimP->d_ratioHW[iPixel];
			//prec coverTree = stimP->d_coverTree[iPixel];
			//prec waterFrac = stimP->d_waterFrac[iPixel];
			if (cover == 0.0f && height == 0.0f && ratio == 0.0f ) // && (coverTree != 0.0f || waterFrac != 0.0f)
			{
				cover = 0.01f;
				height = 1.00f;
				const prec grid_size = stimP->d_charlength[iPixel];  // 使用已有常量，不引入新全局变量
				const prec bldWidth = grid_size * sqrtf(cover);
				const prec eps = 1e-12f;
				ratio = (4.0f * height * cover) / fmaxf(bldWidth, eps);
				stimP->d_coverBld[iPixel] = cover;
				stimP->d_heightBld[iPixel] = height;
				stimP->d_ratioHW[iPixel] = ratio;
				//printf("ratio = %f,height = %f,cover = %f\n", ratio, height, cover); // d整形，f浮点
			}
		}

		// Extract pixel parameters
		prec  heightFloor = 3.05;
		if (heightFloor == 0.0) {
			heightFloor = 3.05;
		}
		// Initialize accumulators
		prec ratio_glaze_whole = 0.0;
		prec SHGC_whole = 0.0;
		prec alb_wall_whole = 0.0;
		// Compute total urban building area

		prec total_urban_bld_area = stimP->d_charlength[iPixel] * stimP->d_charlength[iPixel] *
			stimP->d_coverBld[iPixel] * stimP->d_heightBld[iPixel] / heightFloor;
		// Step 1: Find the number of non-zero elements in typeBld_idx_L
		int numBuildConig = 0;
		for (int iBuildConig = 0; iBuildConig < MAX_BUILD_COFIG_TUPLES; ++iBuildConig) {
			int typeBld_idx = stimP->d_buildings_101[iPixel * MAX_BUILD_COFIG_TUPLES + iBuildConig];
			if (typeBld_idx == -1) {
				break;
			}
			numBuildConig++;
		}
		// Step 2: Iterate over non-zero elements and find matching BEM combinations
		 // 声明临时数组，用于存储 Step 2 的数据
		SchDefT SchDefL[MAX_BUILD_COFIG_TUPLES];
		BuildingP BuildingL[MAX_BUILD_COFIG_TUPLES];
		ElementP ElementMassL[MAX_BUILD_COFIG_TUPLES];
		ElementP ElementWallL[MAX_BUILD_COFIG_TUPLES];
		ElementP ElementRoofL[MAX_BUILD_COFIG_TUPLES];
		P_refBEM refBEML_Array[MAX_BUILD_COFIG_TUPLES]; // 避免命名冲突，使用不同名称
		_compute_BEM(numBuildConig, stimP,
			iPixel, d_bemData, stimP->d_zone[iPixel], d_schData,
			total_urban_bld_area, ratio_glaze_whole,
			SHGC_whole, alb_wall_whole,
			ElementMassL, ElementWallL,
			ElementRoofL, BuildingL, refBEML_Array,
			SchDefL);
#pragma endregion _0101_compute_BEM

		//printf("refBEML_Array = %f\n", refBEML_Array[0].fl_area); // d整形，f浮点
		P_UCMDef UCM;
		ElementP roadElement;
		ElementP ruralElement;
		ElementP waterElement;
		P_RSMDef RSMDef;
		P_LVHSDef LVHSH;
		P_LVHSDef LVHSL;
		prec T_ubl = weatherP->d_TairKEPW[0];
		prec T_ubl_layerUBL[MAX_LAYER_UBL];
		_0102_compute_input(iPixel, T_ubl,stimP, weatherP, d_bemData,
			UCM, LVHSH, LVHSL,
			roadElement, ruralElement, waterElement, RSMDef, T_ubl_layerUBL);
#pragma region _02_simulate
#pragma region _0201_循环前
		prec windMin = stimP->d_windMin[iPixel];
		// 其他必要的参数（假设 stimP 包含 nday, day, month, julian 等）
		int nday = stimP->d_nday;
		int day = stimP->d_day;
		int month = stimP->d_month;
		int julian = stimP->d_julian;
		//int numFirstZero = MAX_LAYER_MAT;

		prec numHourOneStep = numSecondOneStep / 3600.0;  // numSecondOneStep (simulation time step) in hours
		int numStepSimTimeTotal = static_cast<int>(24.0 * 3600.0 * nday / numSecondOneStep + 1.5);
		prec secDay = 0.0;
		int hourDay = 0;

		// 计算水温
		prec deepSoilTemp, waterTemp;
		fluxT::exe_Twater_calc(
			stimP,
			weatherP,
			deepSoilTemp,
			waterTemp,
			month,
			UCM.index_road2soil_UC
		);

#pragma endregion _0201_循环前
		int numHourSim_Now = 0;

		for (int iStepSimTime = 1; iStepSimTime < numStepSimTimeTotal; iStepSimTime++) {

#pragma region _0202_ 辐射前

			// 更新日期和时间
			update_date(secDay, numSecondOneStep, day, julian, month, hourDay);
			// 插值计算强制参数
			P_Weather weatherParamP;
			interpole_force_param(
				UCM,
				iPixel,
				iStepSimTime,
				numHourOneStep,
				24.0 * nday,
				windMin,
				stimP,
				weatherP,
				weatherParamP  // 传递 P_Weather 对象
			);
			//weatherParamP.windSpeed = 4.0;

#pragma endregion _0202_ 辐射前
			_0203_radiation(
				UCM,
				*stimP,
				*weatherP,
				weatherParamP,
				roadElement,
				ruralElement,
				waterElement,
				refBEML_Array,
				ElementMassL,
				ElementWallL,
				secDay,
				alb_wall_whole,
				numBuildConig,
				iPixel
			);

			// _0204_Rural
			int numFirstZero = findFirstZeroIndexPlusOne(ruralElement.layerTempL, MAX_LAYER_MAT);
			prec road_grass_coverage = UCM.coverGrass / (1.0 - UCM.coverBld);
			prec road_tree_coverage = UCM.coverTree / (1.0 - UCM.coverBld);
			ruralElement =
				fluxT::exe_Tsrf_calc_road(
					ruralElement, numFirstZero,
					weatherParamP.hum,
					weatherParamP.T_air,
					weatherParamP.windSpeed,
					2,                     // boundCond_1q2T
					0.0,                   // q_inner
					stimP->d_albedoVeg[iPixel],
					UCM.f_lat_grass,
					UCM.f_lat_tree,
					deepSoilTemp,
					weatherParamP.Pb,
					weatherParamP.precipitation,
					road_tree_coverage,
					road_grass_coverage);

			_0204_exeLVHSmodel(LVHSH, LVHSL, UCM, roadElement,
				stimP->d_LAI[iPixel],
				month, weatherParamP.T_air, weatherParamP.windSpeed,
				weatherParamP.hum, stimP->d_heightTree[iPixel]);   // 树高 Z_top     [m]);

			_0205_exeVDModel(stimP, weatherP,&RSMDef, &UCM, ruralElement, iPixel, weatherParamP.T_air, weatherParamP.windSpeed, weatherParamP.Pb);

			_0206_updateBEMDefL(UCM, *stimP, SchDefL, BuildingL,ElementWallL,ElementRoofL,  refBEML_Array, numBuildConig, iPixel, hourDay);
			// Retrieve necessary variables from structures
			UCM.q_traffic_UC = stimP->d_Q_sen_anth[iPixel] * fetchTraffic(stimP, hourDay, julian, iPixel);

			_0207_exeUCModel_Macro(
				UCM,
				RSMDef,
				*stimP,
				refBEML_Array,
				BuildingL,
				ElementMassL,
				ElementWallL,
				ElementRoofL,
				roadElement,
				waterElement,
				numBuildConig,
				weatherParamP.windSpeed,
				weatherParamP.Pb,
				weatherParamP.Lhorizon,
				waterTemp,
				secDay,
				iPixel,
				UCM.f_lat_grass,
				UCM.f_lat_tree,
				deepSoilTemp,
				weatherParamP.precipitation
			);

			_0208_exeUCModel_Micro(
				UCM,
				roadElement,
				waterElement,
				refBEML_Array,
				BuildingL,
				ElementWallL,
				ElementRoofL,
				numBuildConig,
				weatherParamP.Pb,
				weatherParamP.hum,
				T_ubl
			);

			_0209_exeUBLmodel(
				RSMDef,
				*stimP,
				UCM,
				*weatherP,
				ruralElement,
				weatherParamP.K_dir,
				weatherParamP.K_dif,
				iPixel,
				weatherParamP.windSpeed,
				T_ubl,
				T_ubl_layerUBL
			);

			_0210_exeCOMFAmodel(
				UCM,
				*weatherP,
				weatherParamP
			);

#pragma region _0210 save
			prec numSecondForcing = 3600.0;
			bool istimestep = abs(fmodf(secDay, numSecondForcing)) < 1e-10;
			//if (istimestep) {
			if (istimestep) {
				// 获取当前的 hour 索引（线程安全）
				if (numHourSim_Now < stimP->d_n_time_steps) {
					//if (iPixel ==0)
					//{
					//	printf("numHourSim_Now = %d\n", numHourSim_Now); // d整形，f浮点
					//	printf("stimP->d_n_time_steps = %d\n", stimP->d_n_time_steps); // d整形，f浮点
					//}
					// 获取必要的输入参数
					prec T_air_UC = UCM.T_air_UC;
					// 计算心理物理量
					PsychrometricsResult result = psychrometrics(T_air_UC, weatherParamP.hum, weatherParamP.Pb);
					// 计算数组索引
					int idx = numHourSim_Now * totalPixels + iPixel;
					// 赋值到设备数组
					stimP->d_canTempL[idx] = T_air_UC - KelvinConv;
					stimP->d_EnergyTotalL[idx] = UCM.Q_energyTotal;
					stimP->d_ElecTotalL[idx] = UCM.Q_elecPlug;
					//stimP->d_Q_elecCoolingL[idx] = result.Tdp;
					stimP->d_Q_elecCoolingL[idx] = UCM.Q_elecCooling;
					//stimP->d_Q_elecHeatingL[idx] = T_ubl - KelvinConv;
					stimP->d_Q_elecHeatingL[idx] = UCM.Q_elecHeating;
					stimP->d_canRHumL[idx] = result.phi;
					stimP->d_canWindL[idx] = UCM.WindSpeed_UC;
					stimP->d_canLSTL[idx] = UCM.T_road_UC - KelvinConv;

					stimP->d_COMFAL[idx] = UCM.COMFA;

					//stimP->d_canTempL[idx] = UCM.Q_leafConv;
					//stimP->d_EnergyTotalL[idx] = UCM.Q_traffic;
					//stimP->d_ElecTotalL[idx] = UCM.Q_vegConv;
					//stimP->d_Q_elecCoolingL[idx] = UCM.Q_Tubl;
					//stimP->d_canRHumL[idx] = UCM.Q_gndConv;
					//stimP->d_canWindL[idx] = UCM.Q_bldVent;
					//stimP->d_canLSTL[idx] = UCM.Q_bldOther;
					//stimP->d_Q_elecHeatingL[idx] = UCM.UA;

					numHourSim_Now += 1;
				}
			} // if (istimestep)

#pragma endregion _0210 save
		} // iStepSimTime循环

		#pragma endregion _02_simulate
		// Continue with the rest of the simulation
	} // iPixel

};

// _simulation 函数
void _simulation(PUWGState& stateP) {
	// 获取像素数量
	const int n_pixel = stateP.ManagerStimulation->n_pixel;

	// 设备属性（可选，只为上限做保护）
	cudaDeviceProp prop{};
	int device = 0;
	CUDA_CHECK(cudaGetDevice(&device));
	CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

	// 用占用分析拿到建议 blockSize；minGridSize 只是参考，不要直接当 grid 用
	int minGridSize = 0;
	int blockSize = 0;
	CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(
		&minGridSize, &blockSize, kernel_simulation, /*dynamicSMemSize=*/0, /*blockSizeLimit=*/0));

	// 关键：根据工作量计算真正需要的 gridSize，保证覆盖所有像素
	int gridSize = (n_pixel + blockSize - 1) / blockSize;

	// （可选）安全保护：不超过设备在 x 维的最大网格数
	if (gridSize > prop.maxGridSize[0]) gridSize = prop.maxGridSize[0];

	// 取出设备侧数据指针
	BEMData* d_bemData = stateP.ManagerStimulationP->d_bemData;
	ScheduleData* d_schData = stateP.ManagerStimulationP->d_schData;

	// 发射 kernel
	kernel_simulation << <gridSize, blockSize >> > (
		stateP.d_ManagerStimulationP,
		stateP.d_WeatherManager_P,
		d_bemData,
		d_schData);

	// 同步与错误检查
	CUDA_CHECK(cudaPeekAtLastError());
	CUDA_CHECK(cudaDeviceSynchronize());
	CUDA_CHECK(cudaGetLastError());
}
