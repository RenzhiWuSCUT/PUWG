#pragma once

// Standard libs
#include <unordered_map>
#include <stdio.h>
#include <cstdlib>
// Cuda
#include "cuda_runtime.h"
#include "UtilData/DataGlobalConstants.hh"
// Function to check cuda requirements
using namespace PUWGManager;
//using namespace PUWGManager::DataGlobalConstants;
#ifndef CONSTANTS_H
#define CONSTANTS_H



namespace ii {
	namespace S {
		namespace L24_3 {
			const int fElecPlugingSchL = 0;
			const int fGasSchL = 1;
			const int fLightSchL = 2;
			const int fNumPeopleSchL = 3;
			const int TCoolSchL = 4;
			const int THeatingSchL = 5;
			const int usageHotWaterSchL = 6;
			const int numL24_3 = 7; // Total number of indices
		}
		namespace F {
			const int q_elecPlugin_max = 0;
			const int q_gas_max = 1;
			const int q_light_max = 2;
			const int numPeoplePerSqMeter = 3;
			const int Ventilation = 4;
			const int usageHotWaterMax = 5;
			const int numF = 6;
		}
		namespace I {
			const int bldtypeStr = 0;
			const int builteraStr = 1;
			const int zonetypeStr = 2;
			const int zonetype = 3;
			const int numI = 4;
		}
	}

	namespace M {
		namespace I {
			constexpr int name_idx = 0;
			// 类 I 中的常量数量
			constexpr int numI = 1;
		}

		namespace F {
			constexpr int condThermal = 0;
			constexpr int cVolumn = 1;
			// 类 F 中的常量数量
			constexpr int numF = 2;
		}
	}

	namespace E {
		namespace I {
			constexpr int name_idx = 0;
			constexpr int flag_horizontal = 1;
			constexpr int n_materials = 2;
			// 类 I 中的常量数量
			constexpr int numI = 3;
		}

		namespace F {
			constexpr int albedo = 0;
			constexpr int emissivity = 1;
			constexpr int veg_frac = 2;
			constexpr int T_init = 3;
			constexpr int waterThickness = 4;       // 水层厚度
			constexpr int Lhorizon = 5;             // 地平线相关参数
			constexpr int q_sen_srf = 6;            // 辐射表面敏感热
			constexpr int K_receive = 7;            // 接收系数
			constexpr int q_lat_srf = 8;            // 辐射表面潜热
			constexpr int K_abs = 9;                // 吸收系数
			constexpr int H_conv = 10;              // 对流热传递系数
			constexpr int T_gnd_C = 11;               // 外部温度
			constexpr int T_int = 12;               // 内部温度
			constexpr int q_ext_srf = 13;           // 外部表面热流
			// 类 F 中的常量数量
			constexpr int numF = 14;
		}

		namespace LI10 {
			constexpr int material_indices = 0;
			// 类 LI10 中的常量数量
			constexpr int numLI10 = 1;
		}

		namespace LF10 {
			constexpr int layer_thicknessL = 0;
			constexpr int layerThermalCondL = 1;
			constexpr int layerVolHeatL = 2;
			constexpr int layerTempL = 3;
			// 类 LF10 中的常量数量
			constexpr int numLF10 = 4;
		}
	}

	namespace B {
		namespace F {
			constexpr int heightFloor = 0;
			constexpr int q_heating_inner = 1;
			constexpr int q_heating_inner_night_perfloor = 2;
			constexpr int q_heating_inner_day_perfloor = 3;
			constexpr int ratio_Q_rad2inner = 4;
			constexpr int ratio_Q_lat2inner = 5;
			constexpr int Infiltration = 6;
			constexpr int Ventilation = 7;
			constexpr int ratioGlaze = 8;
			constexpr int U_value = 9;
			constexpr int SHGC = 10;
			constexpr int coefPerformanceCooling = 11;
			constexpr int Q_cooling_capacity_rated = 12;
			constexpr int efftiveHeat = 13;
			constexpr int T_inner_init = 14;
			constexpr int indoor_temp = 15;
			constexpr int cop_adj = 16;
			constexpr int indoor_hum = 17;
			constexpr int heat_cap = 18;
			constexpr int canyon_fraction = 19;
			constexpr int T_cool_set_day = 20;
			constexpr int T_cool_set_night = 21;
			constexpr int T_heat_set_day = 22;
			constexpr int T_heat_set_night = 23;
			constexpr int msys = 24;
			constexpr int q_cool_consump_perfloor = 25;
			constexpr int q_lat_waste = 26;
			constexpr int fluxMass = 27;
			constexpr int fluxRoof = 28;
			constexpr int fluxWall = 29;
			constexpr int q_cool_consump = 30;
			constexpr int q_sen_waste = 31;
			constexpr int indoorRhum = 32;
			constexpr int q_gas_perfloor = 33;
			// 类 F 中的常量数量
			constexpr int numF = 34;
		}

		namespace I {
			constexpr int condtype_idx = 0;
			constexpr int nFloor = 1;
			// 类 I 中的常量数量
			constexpr int numI = 2;
		}
	}

	namespace BEM {
		namespace F {
			constexpr int q_light_perfloor = 0;
			constexpr int q_elecPluging_perfloor = 1;
			constexpr int q_gas_perfloor = 2;
			constexpr int q_sen_people_perfloor = 3;
			constexpr int fluxHotWater_perfloor = 4;
			constexpr int numPeoplePerSqMeter = 5;
			// 类 F 中的常量数量
			constexpr int numF = 6;
		}

		namespace I {
			constexpr int typeBld_idx = 0;
			constexpr int eraBuilt_idx = 1;
			constexpr int BLD_building_idx = 2;
			constexpr int Element_mass_idx = 3;
			constexpr int Element_wall_idx = 4;
			constexpr int Element_roof_idx = 5;
			// 类 I 中的常量数量
			constexpr int numI = 6;
		}
	}

	namespace U {
		constexpr int heightBld = 0;
		constexpr int coverBld = 1;
		constexpr int ratioHW = 2;
		constexpr int coverGrass = 3;
		constexpr int coverTree = 4;
		constexpr int waterDensity = 5;
		constexpr int heightTree = 6;
		constexpr int waterdeep = 7;
		constexpr int LAI_1 = 8;                  // 第一个 LAI
		constexpr int numSecondOneStep = 9;
		constexpr int autosize = 10;

		constexpr int f_mix_hvac2street = 11;
		constexpr int Q_sen_occ = 12;
		constexpr int fQ_lat_occ = 13;
		constexpr int fQrad_occ = 14;
		constexpr int fQrad_equip = 15;
		constexpr int fQrad_light = 16;
		constexpr int charlength = 17;
		constexpr int albedoRoad = 18;
		constexpr int thicknessRoad = 19;
		constexpr int condThermalRoad = 20;
		constexpr int cVolumnRoad = 21;
		constexpr int coverVegRural = 22;
		constexpr int albedoVeg = 23;
		constexpr int Q_sen_anth = 24;
		constexpr int urbanBoundaryHeightStable = 25;
		constexpr int urbanBoundaryHeightUnstable = 26;
		constexpr int refHeight = 27;
		constexpr int tempStationHeight = 28;
		constexpr int windStationHeight = 29;
		constexpr int circCoeff = 30;
		constexpr int exCoeff = 31;
		constexpr int dayThreshold = 32;
		constexpr int nightThreshold = 33;
		constexpr int windMin = 34;
		constexpr int heightAvgObstacle = 35;
		constexpr int aspectRatioBld = 36;
		constexpr int streetOrientation = 37;
		constexpr int keyNum = 38;
		constexpr int LAI_2 = 39;                  // 第二个 LAI
		constexpr int buildingsConfigInput_typeBld_idx = 40;
		constexpr int buildingsConfigInput_eraBuilt_idx = 41;
		constexpr int buildingsConfigInput_bldFrac = 42;
		constexpr int zone = 43;
		constexpr int numLayerUBL = 44;
	}


}


struct float10 {
	prec data[PUWGManager::DataGlobalConstants::MAX_LAYERS];
};

struct int10 {
	int data[PUWGManager::DataGlobalConstants::MAX_LAYERS];
};

struct ScheduleData {
	// CUDA 设备内存指针
	int* D_SCH_I;           // (sch_count, ii::S::I::numI)
	prec* D_SCH_F;         // (sch_count, ii::S::F::numF)
	prec* D_SCH_L24_3;     // (sch_count, ii::S::L24_3::numL24_3, 3, 24)
	int* PrefSCH_L;         // (PrefSCH_L_dim1, PrefSCH_L_dim2, PrefSCH_L_dim3)

	// 维度信息
	int PrefSCH_L_dim1;
	int PrefSCH_L_dim2;
	int PrefSCH_L_dim3;

	// 调度数量
	int sch_count;

	// 构造函数初始化指针为 nullptr，维度为 0
	ScheduleData()
		: D_SCH_I(nullptr), D_SCH_F(nullptr), D_SCH_L24_3(nullptr),
		PrefSCH_L(nullptr),
		PrefSCH_L_dim1(0), PrefSCH_L_dim2(0), PrefSCH_L_dim3(0),
		sch_count(0) {}
};

struct BEMData {
	prec* D_BEM_F;
	int* D_BEM_I;
	prec* D_B_F;
	int* D_B_I;
	prec* D_E_F;
	int* D_E_I;
	prec* D_E_LF10;
	int* D_E_LI10;
	prec* D_M_F;
	int* D_M_I;
	int* D_PrefBEM_indices; // Add this line
	int PrefBEM_L_dim1;
	int PrefBEM_L_dim2;
	int PrefBEM_L_dim3;
	int refBEM_count;
	int building_count;
	int element_count;
	int material_count;

	// Constructor to initialize pointers to nullptr
	BEMData()
		: D_BEM_F(nullptr), D_BEM_I(nullptr), D_B_F(nullptr), D_B_I(nullptr),
		D_E_F(nullptr), D_E_I(nullptr), D_E_LF10(nullptr), D_E_LI10(nullptr),
		D_M_F(nullptr), D_M_I(nullptr),
		D_PrefBEM_indices(nullptr), // Initialize to nullptr
		PrefBEM_L_dim1(0), PrefBEM_L_dim2(0), PrefBEM_L_dim3(0),
		refBEM_count(0), building_count(0), element_count(0), material_count(0) {}
};


#endif // CONSTANTS_H
struct MaterialContent {
	int name_idx;
	prec condThermal;
	prec cVolumn;
};

struct ElementContent {
	int name_idx;
	int flag_horizontal;
	int n_materials;
	prec albedo;
	prec emissivity;
	prec veg_frac;
	prec T_init;
	prec waterThickness;
	prec Lhorizon;
	prec q_sen_srf;
	prec K_receive;
	prec q_lat_srf;
	prec K_abs;
	prec H_conv;
	prec T_gnd_C;
	prec T_int;
	prec q_ext_srf;
	std::vector<int> material_indices;
	std::vector<prec> layer_thicknessL;
	std::vector<prec> layerThermalCondL;
	std::vector<prec> layerVolHeatL;
	std::vector<prec> layerTempL;
	// 构造函数
	//ElementContent() {
	//	layer_thicknessL.resize(DataGlobalConstants::MAX_LAYERS, 0.0);
	//	layerThermalCondL.resize(DataGlobalConstants::MAX_LAYERS, 0.0);
	//	layerVolHeatL.resize(DataGlobalConstants::MAX_LAYERS, 0.0);
	//	layerTempL.resize(DataGlobalConstants::MAX_LAYERS, 0.0);
	//}
};

struct BuildingContent {
	int condtype_idx;
	int nFloor;
	prec heightFloor;
	// Add other building variables as needed
	prec q_heating_inner;
	prec q_heating_inner_night_perfloor;
	prec q_heating_inner_day_perfloor;
	prec ratio_Q_rad2inner;
	prec ratio_Q_lat2inner;
	prec Infiltration;
	prec Ventilation;
	prec ratioGlaze;
	prec U_value;
	prec SHGC;
	prec coefPerformanceCooling;
	prec Q_cooling_capacity_rated;
	prec efftiveHeat;
	prec T_inner_init;
	prec indoor_temp;
	prec cop_adj;
	prec indoor_hum;
	prec heat_cap;
	prec canyon_fraction;
	prec T_cool_set_day;
	prec T_cool_set_night;
	prec T_heat_set_day;
	prec T_heat_set_night;
	prec msys;
	prec q_cool_consump_perfloor;
	prec q_lat_waste;
	prec fluxMass;
	prec fluxRoof;
	prec fluxWall;
	prec q_cool_consump;
	prec q_sen_waste;
	prec q_gas_perfloor;
	prec indoorRhum;
};

struct ScheduleContent {
	std::unordered_map<int, int> I;
	std::unordered_map<int, prec> F;
	std::unordered_map<int, std::vector<prec>> L24_3;
};



struct RefBEMContent {
	// Integer indices
	int typeBld_idx;
	int eraBuilt_idx;
	int BLD_building_idx;
	int Element_mass_idx;
	int Element_wall_idx;
	int Element_roof_idx;
	// Float fields
	prec q_light_perfloor;
	prec q_elecPluging_perfloor;
	prec q_gas_perfloor;
	prec q_sen_people_perfloor;
	prec fluxHotWater_perfloor;
	prec numPeoplePerSqMeter;
};

//#define NUM_MESO_MAX 60
//#define NUM_MESO_PROFILE 20
//#define MAX_LAYER_UBL 10
//#define MAX_LAYER_MAT 10
//#define EMPTY_F 0.0
//#define EMPTY_I -1
//#define ELEMENT_URBAN_ROAD 1
//#define ELEMENT_RURAL_ROAD 2
//#define ELEMENT_URBAN_WATER 3
//#define MAX_THICKNESS_LAYER 0.05f
struct P_RSMDef {
	prec heightLayerMesoL_RS[DataGlobalConstants::NUM_MESO_MAX];
	prec heightAvgObstacle_RS;
	prec lengthRoughness_RS;
	prec lengthDisplacement_RS;
	prec heightLayerL_RS[DataGlobalConstants::NUM_MESO_MAX];
	prec dHeightLayerL_RS[DataGlobalConstants::NUM_MESO_MAX];
	int indexHeightLayerRef_RS;
	int indexHeightLayerUnstable_RS;
	prec tempProfileL_RS[DataGlobalConstants::NUM_MESO_PROFILE];
	prec presProfileL_RS[DataGlobalConstants::NUM_MESO_PROFILE];
	prec tempRealProfileL_RS[DataGlobalConstants::NUM_MESO_PROFILE];
	prec densityProfileCenterL_RS[DataGlobalConstants::NUM_MESO_PROFILE];
	prec densityProfileSideL_RS[DataGlobalConstants::NUM_MESO_PROFILE];
	prec windProfileL_RS[DataGlobalConstants::NUM_MESO_PROFILE];
	prec presUrban_RS;
};

// 辅助结构体用于存储 displacement_n_roughness_calc 的返回值
struct UCMDisplacementRoughness {
	prec heighDisplacementUrban;
	prec lengthRoughnessUrban;
};


// P_UCMDef 结构体定义
struct P_UCMDef {
	prec heightBld;
	prec heightTree;
	prec ratioHW;
	prec coverBld;
	prec treeCoverage;
	prec f_mix_hvac2street;
	//prec road_tree_coverage;
	//prec road_grass_coverage;
	prec Q_traffic;
	prec Q_leafConv;
	prec Q_Tubl;
	prec Q_gndConv;
	prec Q_vegConv;
	prec Q_bldVent;
	prec Q_bldOther;
	prec UA;

	prec coverVeg_UC;
	prec coverTree;
	prec coverGrass;
	prec coverRoad;
	prec q_traffic_UC;
	prec roadShad_UC;
	prec coverWater;
	prec streetOrientation_UC;
	prec K_dir_horizon_UC;
	prec K_dif_UC;
	prec beam_road_UC;
	prec beam_wall_UC;
	prec alb_road_UC;
	prec windSpeedExchange_UC;
	prec roofTemp;
	prec wallTemp;
	prec WindSpeed_UC;
	prec canRHum;
	prec Tdp;
	prec COMFA;
	prec domainWidth_UC;
	prec canWidth_UC;
	prec canAspect_UC;
	prec facArea_UC;
	prec q_sen_tree;
	prec q_lat_tree;
	prec q_sen_grass;
	prec q_lat_grass;
	prec roadArea_UC;
	prec roofArea_UC;
	prec vf_floor2sky_UC;
	prec vf_wall2sky_UC;
	prec vf_treeTop2sky;
	prec T_air_UC;
	prec T_road_UC;
	prec T_water_UC;
	prec Hum_UC;
	prec heighDisplacementUrban;
	prec lengthRoughnessUrban;
	prec q_sen_UC;
	prec q_lat_UC;
	prec q_ubl;
	int weather;
	int index_road2soil_UC;
	prec K_rec_road;
	prec K_rec_wall;
	prec K_rec_tree;
	prec K_rec_grass;

	prec f_lat_grass;
	prec f_lat_tree;
	prec q_roof;
	prec Q_energyTotal;
	prec Q_elecCooling;
	prec Q_elecHeating;
	prec Q_light;
	prec Q_elecPlug;
	prec T_mrt_UC;

	prec K_rec_road_under_grass;
	prec K_rec_road_under_tree;
	prec T_tree_C;
	prec T_gnd_under_tree_C;
	prec T_grass_C;   // ℃
	prec T_gnd_under_grass_C;
	//prec q_sen_veg_tree;
	//prec q_lat_veg_tree ;
	//prec q_sen_veg_grass;
	//prec q_lat_veg_grass;

};

struct P_LVHSDef {
	//--------------------------- Flags & state ------------------------//
	int   flag_HVeg;
	bool  BeginEnvrnFlag;

	//--------------------------- Radiation ---------------------------//
	prec  Elw_abs_tree;
	prec  Elw_abs_gnd;
	prec  Esw_abs_tree;
	prec  Esw_abs_gnd;

	//--------------------------- Soil fluxes -------------------------//
	prec  Qsoilpart;
	prec  Qsoilpart0;

	//--------------------------- Meteorology -------------------------//
	prec  windSpeed;
	prec  OutDryBulbTemp;

	//--------------------------- Site / building ---------------------//
	int   BuildingNumbers;      // 使用整数枚举而非字符串
	prec  SiteWindBLHeight;
	prec  SiteWindExp;

	//--------------------------- Time stepping -----------------------//
	int   NumCTFTerms;
	prec  TimeStepZone;
	prec  MinutesPerTimeStep;

	//--------------------------- Temperatures ------------------------//
	prec  T_surf_last;
	prec  T_surf;
	prec  T_veg_C;
	prec  T_gnd_C;

	//--------------------------- Geometry ---------------------------//
	prec  z;
	int   RoughSurf;
	prec  Z_top;
	prec  canopy_height_ratio;
	prec  canopy_radius_ratio;
	prec  Height_canopy;
	prec  radius_canopy;

	//--------------------------- Optical / veg ----------------------//
	prec  LAI;
	prec  SAI;
	prec  EpsilonSW_LW;
	prec  EpsilonLW_LW;
	prec  AlphaSoil;
	prec  AlphaLeaf;
	prec  EpsilonSW_Leaf;
	prec  EpsilonSW_Soil;
	prec  EpsilonLW_Leaf;
	prec  EpsilonLW_Soil;

	//--------------------------- Moisture ---------------------------//
	prec  OutRelHum;
	prec  StomatalResistanceMin;
	prec  MoistureMaxSoil;
	prec  MoistureResidualSoil;
	prec  MoistureSoil;
	prec  MoistureMeanRoot;

	//--------------------------- Soil physical ----------------------//
	prec  SoilThickness;
	prec  Conductivity;
	prec  Density;
	prec  SpecHeat;
	prec  thicknessLayers;
	prec  condThermalLayers;
	prec  densityLayers;
	prec  specificHeat;

	//--------------------------- Environment ------------------------//
	prec  Elevation;
	prec  StdBaroPress;
	prec  Chng;
	prec  Ceng;
	prec  RootDepth;
	prec  TopDepth;
	prec  depth_limit;
	prec  Chnf;

	//--------------------------- Flux results -----------------------//
	prec  q_sen_veg2air;
	prec  q_lat_veg2air;
	prec  q_sen_veg2gnd;
	prec  q_lat_veg2gnd;
};


struct P_Weather {
	prec Lhorizon;       // 地平线距离
	prec T_air;          // 空气温度
	prec K_dif;          // 散射系数
	prec K_dir;          // 直射系数
	prec windSpeed;      // 风速
	prec Pb;             // 大气压
	prec beam_road;      // 道路辐射
	prec beam_wall;      // 墙面辐射
	prec windDir;        // 风向
	prec hum;            // 湿度
	prec RH;             // 相对湿度
	prec precipitation;  // 降水量

};
