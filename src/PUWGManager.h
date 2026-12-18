#pragma once
#include <iostream>
#include <string>
#include <sstream>
#include <vector>
#include <ctime>
#include <fstream>
#include <sstream>
#include <cstdlib>
#include <cassert>
#include <errno.h>
#include "UtilGeom/geom.h"
#include <string>
#include <map>
#include <vector>
#include "json/json.h"
#include "json/reader.h"
#include "json/writer.h"
#include "json/value.h"
#include <fmt/format.h>
#include <filesystem>
#include <memory>
namespace fs = std::filesystem;
#include "UtilCUDA/geom_cuda.h"
#include "UtilSimple/simple.h"
#include "UtilData/DataGlobalConstants.hh"
#include <unordered_map>

using namespace std;
using namespace fmt;
using namespace DataGlobalConstants;
namespace PUWGManager
{
	struct TimerManager
	{
		clock_t start;
		clock_t last;
		clock_t last2;
		TimerManager();
		void clear_state();
		void print_step_begin(string token);
		void print_step_begin2(string token);
		prec print_step_end(string token);
		prec print_step_end2(string token);
		prec print_program_running_time();
	};


	struct ResultManager {
		std::unordered_map<std::tuple<int, prec, prec>, int> elementKeyMap;
		std::unordered_map<std::tuple<int, int, int, int, int, int>, int> refBEMKeyMap; // , prec, prec, prec, int, prec, prec
		std::unordered_map<int, ElementContent> element_idx_to_content;
		prec dt_model_import = 0.0;
		prec dt_beam_cal_CUDA = 0.0;
		prec dt_voxelized_CUDA = 0.0;
		prec dt_save_obj = 0.0;
		prec dt_LBM = 0.0;
		prec dt_kmeams_cal = 0.0;
		prec dt_hit_lw_im_cal_CUDA = 0.0;
		prec dt_hit_lw_pl_cal_CUDA = 0.0;
		prec dt_hb_cal = 0.0;
		prec dt_sef_cal_CUDA = 0.0;
		prec dt_BEAM_cal_CUDA = 0.0;
		prec dt_result_save = 0.0;
		prec dt_program = 0.0;
		ResultManager();
		void clear_state();
	};
	struct MonthDay
	{
		MonthDay(int m, int d)
		{
			this->month = m;
			this->day = d;
		};
		int month = 1;
		int day = 1;
		void clear_state()
		{
			this->month = 0;
			this->day = 0;
		}
	};

	// 在 StimulationManager 中添加设备指针
// 主机端的 StimulationManager 结构体
	struct StimulationManager {
		string path_json_cmd;
		// 全局参数变量
		string path_epw;
		string path_DOE_res;
		bool useSyntheticBuilding = false;
		string path_Config_Traffic;
		string path_outputDir;
		int year = 0;
		int month = 0;
		int day = 0;
		int nday = 0;
		int hoyInitial;
		int julian;
		int hoyFinal;
		prec Forced_u_friction = DataGlobalConstants::FORCED_U_FRICTION;
		prec Default_ex_coeff = DataGlobalConstants::DEFAULT_EX_COEFF;
		prec Default_ratioEffEnergy;
		std::vector<std::vector<std::vector<SchDef>>> Schedule;
		std::vector<std::vector<std::vector<BEMDef>>> refBEM;
		string road_beam_path, wall_beam_path, pixel_params_path, global_params_path;
		// 包含 BEMData 作为成员
		BEMData bemData; // 新添加的字段
		ScheduleData schData;
		vector<MonthDay> mdL;
		// 像素参数（数组）
		std::vector<prec> heightBld;
		std::vector<prec> coverBld;
		std::vector<prec> ratioHW;
		std::vector<prec> coverGrass;
		std::vector<prec> coverTree;
		//std::vector<prec> numSecondOneStep;
		//std::vector<prec> autosize;
		std::vector<prec> waterFrac;
		std::vector<prec> heightTree;
		std::vector<prec> waterdeep;
		std::vector<prec> LAI;
		// 道路和墙壁辐射数组
		//std::vector<std::vector<prec>> road_beam_L;
		//std::vector<std::vector<prec>> wall_beam_L;
		std::vector<std::vector<prec>> traffic_L;
		// 新添加的映射成员
		// process_refBEM 中的映射
		std::unordered_map<std::string, int> i2s_condtype_L;
		std::unordered_map<std::string, int> i2s_element_name_L;
		std::unordered_map<std::string, int> i2s_material_name_L;
		std::unordered_map<std::string, int> i2s_typeBld_L;
		std::unordered_map<std::string, int> i2s_eraBuilt_L;

		// process_refSCH 中的映射
		std::unordered_map<std::string, int> i2s_bldtypeStr_L;
		std::unordered_map<std::string, int> i2s_builteraStr_L;
		std::unordered_map<std::string, int> i2s_zonetypeStr_L;
		std::unordered_map<int, int> i2s_zonetype_L;

		// 新添加的像素参数
		std::vector<int> buildings_101; // 建筑类型序号
		std::vector<int> buildings_102; // 建造年代序号
		std::vector<prec> buildings_103; // 比例
		std::vector<prec> buildings_energy_elecMult;  // 能耗
		std::vector<prec> buildings_energy_otherMult;  // 能量增加倍数
		std::vector<int> buildings_popPerSqM; // 人口
		std::vector<int> zone; // 区域类型序号

		// 其他变量
		int n_pixel;
		prec used_mb;
		int n_time_steps;

		// 新添加的默认参数（数组）
		std::vector<prec> f_mix_hvac2street;
		std::vector<prec> Q_total_occ;
		std::vector<prec> fQ_lat_occ;
		std::vector<prec> fQrad_occ;
		std::vector<prec> fQrad_equip;
		std::vector<prec> fQrad_light;
		std::vector<prec> charlength;
		std::vector<int> numLayerUBL;
		std::vector<prec> albedoRoad;
		std::vector<prec> thicknessRoad;
		std::vector<prec> condThermalRoad;
		std::vector<prec> cVolumnRoad;
		std::vector<prec> coverVegRural;
		std::vector<prec> albedoVeg;
		std::vector<prec> Q_sen_anth;
		std::vector<prec> urbanBoundaryHeightStable;
		std::vector<prec> urbanBoundaryHeightUnstable;
		std::vector<prec> refHeight;
		std::vector<prec> tempStationHeight;
		std::vector<prec> windStationHeight;
		std::vector<prec> circCoeff;
		std::vector<prec> exCoeff;
		std::vector<int> dayThreshold;
		std::vector<int> nightThreshold;
		std::vector<prec> windMin;
		std::vector<prec> heightAvgObstacle_RS;
		std::vector<prec> aspectRatioBld;
		std::vector<prec> streetOrientation;
		std::vector<int> keyNum;
		//std::vector<prec> default_LAI; // Renamed to avoid conflict with existing LAI

		// 构造函数初始化变量
		StimulationManager()
			: month(0), day(0), nday(0), n_pixel(0), n_time_steps(0) {
			// 使用 REF_ZONETYPE 初始化 i2s_zonetypeStr_L
			for (size_t i = 0; i < DataGlobalConstants::REF_ZONETYPE.size(); ++i) {
				i2s_zonetypeStr_L[DataGlobalConstants::REF_ZONETYPE[i]] = static_cast<int>(i);
			}
		}

		void clear_state();
	};

	// 设备端的 StimulationManagerP 结构体
	struct StimulationManagerP {
		// 设备端指针（标量）
		int d_month;
		int d_day;
		int d_nday;
		int d_julian;
		int d_hoyInitial;
		int d_hoyFinal;
		int d_n_pixel;
		int d_n_time_steps;
		int d_iMatAsphat;
		int d_iMatWater;
		int d_iMatWatersoil;
		int d_iMatSoil;
		prec d_Forced_u_friction;
		prec d_ratioEffEnergy;

		// 设备端指针（数组）
		prec* d_heightBld;
		prec* d_coverBld;
		prec* d_ratioHW;
		prec* d_coverGrass;
		prec* d_coverTree;
		//prec* d_numSecondOneStep;
		//prec* d_autosize;
		prec* d_waterFrac;
		prec* d_heightTree;
		prec* d_waterdeep;
		prec* d_LAI;
		prec* d_road_beam_L;
		prec* d_wall_beam_L;
		prec* d_traffic_L;

		// 新添加的设备指针（默认参数）
		prec* d_f_mix_hvac2street;
		prec* d_Q_total_occ;
		prec* d_fQ_lat_occ;
		prec* d_fQrad_occ;
		prec* d_fQrad_equip;
		prec* d_fQrad_light;
		prec* d_charlength;
		int* d_numLayerUBL;
		prec* d_albedoRoad;
		prec* d_thicknessRoad;
		prec* d_condThermalRoad;
		prec* d_cVolumnRoad;
		prec* d_coverVegRural;
		prec* d_albedoVeg;
		prec* d_Q_sen_anth;
		prec* d_urbanBoundaryHeightStable;
		prec* d_urbanBoundaryHeightUnstable;
		prec* d_refHeight;
		prec* d_tempStationHeight;
		prec* d_windStationHeight;
		prec* d_circCoeff;
		prec* d_exCoeff;
		int* d_dayThreshold;
		int* d_nightThreshold;
		prec* d_windMin;
		prec* d_heightAvgObstacle_RS;
		prec* d_aspectRatioBld;
		prec* d_streetOrientation;
		int* d_keyNum;
		//prec* d_default_LAI; // Renamed to avoid conflict with existing LAI
		// 新添加的设备指针（保存数组）
		prec* d_canTempL;   // 城市温度数组
		prec* d_EnergyTotalL;   // 城市总能耗数组
		prec* d_ElecTotalL;   //  城市总耗电组
		prec* d_Q_elecCoolingL;       // 露点温度数组
		prec* d_COMFAL;       // 露点温度数组
		prec* d_canRHumL;   // 相对湿度数组
		prec* d_canWindL;   // 风速数组
		prec* d_canLSTL;   // 地表温度数组
		prec* d_Q_elecHeatingL;   //

		// 新添加的设备指针（像素参数）
		int* d_buildings_101;   // 建筑类型序号
		int* d_buildings_102;   // 建造年代序号
		prec* d_buildings_103; // 比例
		prec* d_buildings_energy_elecMult;  // 能耗
		prec* d_buildings_energy_otherMult;  // 能耗
		int* d_buildings_popPerSqM; // 人口
		int* d_zone;            // 区域类型序号
		// 添加设备端的 BEMData 指针
		BEMData* d_bemData; // 新添加的字段
		ScheduleData* d_schData;
		// 构造函数初始化设备指针为 nullptr
		StimulationManagerP()  // , d_numSecondOneStep(nullptr)  // d_autosize(nullptr),
			: d_month(0), d_day(0), d_nday(0), d_julian(0),
			d_hoyInitial(0), d_hoyFinal(0), d_n_pixel(0), d_n_time_steps(0),
			d_heightBld(nullptr), d_coverBld(nullptr), d_ratioHW(nullptr),
			d_coverGrass(nullptr), d_coverTree(nullptr),
			d_waterFrac(nullptr), d_heightTree(nullptr),
			d_waterdeep(nullptr), d_LAI(nullptr),
			d_road_beam_L(nullptr), d_wall_beam_L(nullptr), d_traffic_L(nullptr),
			d_buildings_101(nullptr), d_buildings_102(nullptr), d_buildings_103(nullptr),
			d_buildings_energy_elecMult(nullptr), d_buildings_energy_otherMult(nullptr),
			d_buildings_popPerSqM(nullptr), d_zone(nullptr),
			// Initialize new default parameter pointers
			d_f_mix_hvac2street(nullptr), d_Q_total_occ(nullptr), d_fQ_lat_occ(nullptr),
			d_fQrad_occ(nullptr), d_fQrad_equip(nullptr), d_fQrad_light(nullptr),
			d_charlength(nullptr), d_numLayerUBL(nullptr), d_albedoRoad(nullptr),
			d_thicknessRoad(nullptr), d_condThermalRoad(nullptr), d_cVolumnRoad(nullptr),
			d_coverVegRural(nullptr), d_albedoVeg(nullptr), d_Q_sen_anth(nullptr),
			d_urbanBoundaryHeightStable(nullptr), d_urbanBoundaryHeightUnstable(nullptr),
			d_refHeight(nullptr), d_tempStationHeight(nullptr), d_windStationHeight(nullptr),
			d_circCoeff(nullptr), d_exCoeff(nullptr), d_dayThreshold(nullptr),
			d_nightThreshold(nullptr), d_windMin(nullptr), d_heightAvgObstacle_RS(nullptr),
			d_aspectRatioBld(nullptr), d_streetOrientation(nullptr), d_keyNum(nullptr),
			//d_default_LAI(nullptr),
			d_bemData(nullptr), d_schData(nullptr), d_canTempL(nullptr), d_Q_elecCoolingL(nullptr), d_COMFAL(nullptr),
			d_canRHumL(nullptr), d_canWindL(nullptr) {}
	};


	struct ArgsManager {
		ArgsManager();
		void clear_state();
	};

	struct WeatherManagerData
	{

		prec const Sigma; // Stefan-Boltzmann constant

		int YearOfSim; // The Present year of Simulation.
		int const NumDaysInYear;
		int EnvironmentReportNbr;         // Report number for the environment stamp
		std::string EnvironmentReportChr; // Report number for the environment stamp (character -- for printing)
		bool WeatherFileExists;           // Set to true if a weather file exists
		std::string LocationTitle;        // Location Title from input File
		bool LocationGathered;            // flag to show if Location exists on Input File (we assume one is there and correct on weather file)

		prec WeatherFileLatitude;
		prec WeatherFileLongitude;
		prec WeatherFileTimeZone;
		prec WeatherFileElevation;

		prec SolarAltitudeAngle;
		prec SolarAzimuthAngle;
		prec SolarZenithAngle;


		std::string WeatherFileLocationTitle;

		// ProcessEPWHeader static vars
		std::string EPWHeaderTitle;

		void clear_state()
		{
			this->YearOfSim = 1;             // The Present year of Simulation.
			this->EnvironmentReportNbr = 0;  // Report number for the environment stamp
			this->EnvironmentReportChr = ""; // Report number for the environment stamp (character -- for printing)
			this->WeatherFileExists = false; // Set to true if a weather file exists
			this->LocationTitle = "";        // Location Title from input File
			this->LocationGathered = false;  // flag to show if Location exists on Input File (we assume one is

			this->WeatherFileLatitude = 0.0;
			this->WeatherFileLongitude = 0.0;
			this->WeatherFileTimeZone = 0.0;
			this->WeatherFileElevation = 0.0;

			this->SolarAltitudeAngle = 0.0;
			this->SolarAzimuthAngle = 0.0;
			this->SolarZenithAngle = 0.0;

			// ProcessEPWHeader static vars
			this->EPWHeaderTitle = "";
		}

		// Default Constructor
		WeatherManagerData()
			: Sigma(5.6697e-8), YearOfSim(1), NumDaysInYear(365), EnvironmentReportNbr(0), EnvironmentReportChr(""),
			WeatherFileExists(false), LocationGathered(false), WeatherFileLatitude(0.0), WeatherFileLongitude(0.0), WeatherFileTimeZone(0.0),
			WeatherFileElevation(0.0), SolarAltitudeAngle(0.0), SolarAzimuthAngle(0.0), SolarZenithAngle(0.0)
		{
		}

	};

	struct WeatherManager {
		// Arrays to be allocated on CPU (Weather Data)
		prec* TairKEPW;
		prec* TdewEPW;
		prec* RH_EPW;
		prec* PbEPW;
		prec* LHorizonEPW;
		prec* GHI_EPW;
		prec* DirEPW;
		prec* DifEPW;
		prec* WindDirEPW;
		prec* WindSpeedEPW;
		prec* humidiyEPW;
		prec* precipitationEPW;

		// Arrays to be allocated on CPU (Soil Data)
		prec* T_soil_EPW;      // nSoil x 12
		prec* Depth_soil_EPW;  // nSoil x 1
		int n_time_steps;
		int n_pixels;
		int N_soil_EPW;
		prec latEPW;
		prec lonEPW;
		prec gmtHourCorrEPW;

		// Other variables
		prec deepSoilTemp;
		prec waterTemp;
		std::string location;

		// Constructor
		WeatherManager()
			: TairKEPW(nullptr), TdewEPW(nullptr), RH_EPW(nullptr), PbEPW(nullptr),
			LHorizonEPW(nullptr), GHI_EPW(nullptr), DirEPW(nullptr), DifEPW(nullptr),
			WindDirEPW(nullptr), WindSpeedEPW(nullptr), humidiyEPW(nullptr), precipitationEPW(nullptr),
			T_soil_EPW(nullptr), Depth_soil_EPW(nullptr),
			n_time_steps(0), n_pixels(0),N_soil_EPW(0),
			latEPW(0.0), lonEPW(0.0), gmtHourCorrEPW(0.0),
			deepSoilTemp(0.0), waterTemp(0.0), location("") {}

		// Destructor
		~WeatherManager() {
			clear_state();
		}

		// Function to clear the state (only CPU memory)
		void clear_state() {
			// Free CPU memory (Weather Data)
			delete[] TairKEPW;
			delete[] TdewEPW;
			delete[] RH_EPW;
			delete[] PbEPW;
			delete[] LHorizonEPW;
			delete[] GHI_EPW;
			delete[] DirEPW;
			delete[] DifEPW;
			delete[] WindDirEPW;
			delete[] WindSpeedEPW;
			delete[] humidiyEPW;
			delete[] precipitationEPW;

			// Reset CPU pointers (Weather Data)
			TairKEPW = nullptr;
			TdewEPW = nullptr;
			RH_EPW = nullptr;
			PbEPW = nullptr;
			LHorizonEPW = nullptr;
			GHI_EPW = nullptr;
			DirEPW = nullptr;
			DifEPW = nullptr;
			WindDirEPW = nullptr;
			WindSpeedEPW = nullptr;
			humidiyEPW = nullptr;
			precipitationEPW = nullptr;

			// Free CPU memory (Soil Data)
			delete[] T_soil_EPW;
			delete[] Depth_soil_EPW;

			// Reset CPU pointers (Soil Data)
			T_soil_EPW = nullptr;
			Depth_soil_EPW = nullptr;

			// Reset other variables
			deepSoilTemp = 0.0;
			waterTemp = 0.0;
			location.clear();
		}
	};

	// Updated WeatherManagerPManager structure with soil data
// Existing WeatherManagerPManager structure
	struct WeatherPManager {
		// Device pointers for GPU (Weather Data)
		prec* d_TairKEPW;
		prec* d_TdewEPW;
		prec* d_RH_EPW;
		prec* d_PbEPW;
		prec* d_LHorizonEPW;
		prec* d_GHI_EPW;
		prec* d_DirEPW;
		prec* d_DifEPW;
		prec* d_WindDirEPW;
		prec* d_WindSpeedEPW;
		prec* d_humidiyEPW;
		prec* d_precipitationEPW;
		int d_N_soil_EPW;
		prec d_latEPW;
		prec d_lonEPW;
		prec d_gmtHourCorrEPW;

		// Device pointers for GPU (Soil Data)
		prec* d_T_soil_EPW;      // nSoil x 12
		prec* d_Depth_soil_EPW;  // nSoil x 1

		// Constructor
		WeatherPManager()
			: d_TairKEPW(nullptr), d_TdewEPW(nullptr), d_RH_EPW(nullptr), d_PbEPW(nullptr),
			d_LHorizonEPW(nullptr), d_GHI_EPW(nullptr), d_DirEPW(nullptr), d_DifEPW(nullptr),
			d_WindDirEPW(nullptr), d_WindSpeedEPW(nullptr), d_humidiyEPW(nullptr), d_precipitationEPW(nullptr),
			d_T_soil_EPW(nullptr), d_Depth_soil_EPW(nullptr), d_N_soil_EPW(0){}

	};



	struct PUWGState {

		std::unique_ptr<ArgsManager> ManagerArgs;
		std::unique_ptr<ResultManager> ManagerResult;
		std::unique_ptr<TimerManager> ManagerTimer;
		std::unique_ptr<StimulationManager> ManagerStimulation;

		//std::unique_ptr<WeatherManagerData> dataWeatherManager;
		//std::unique_ptr<WeatherData4CUDA> dataWeatherCUDA;
		std::unique_ptr<StimulationManagerP> ManagerStimulationP;
		std::unique_ptr<WeatherPManager> WeatherManager_P;
		std::unique_ptr<WeatherManager> WeatherManager_;

		StimulationManagerP* d_ManagerStimulationP; // Device pointer to StimulationManagerP
		WeatherPManager* d_WeatherManager_P;              // Device pointer to WeatherManager_P

		// 构造函数实现
		PUWGState::PUWGState()
			: ManagerArgs(std::make_unique<ArgsManager>()),
			ManagerResult(std::make_unique<ResultManager>()),
			ManagerTimer(std::make_unique<TimerManager>()),
			ManagerStimulation(std::make_unique<StimulationManager>()),
			//dataWeatherCUDA(std::make_unique<WeatherData4CUDA>()),
			ManagerStimulationP(std::make_unique<StimulationManagerP>()),
			WeatherManager_P(std::make_unique<WeatherPManager>()),
			WeatherManager_(std::make_unique<WeatherManager>()),
			d_ManagerStimulationP(nullptr),
			d_WeatherManager_P(nullptr)
		{
			// 其他初始化代码（如果需要）
		}


		//PUWGState();
		void clear_state();

	};



	class DOEImporter {
	public:
		static void import_DOE(PUWGState& stateP);

		// Function declarations
		static void create_wall_and_mass_elements(const std::string& wall_type, prec RvalWall,
			Element& wallElement, Element& massElement,
			const Material& ConcreteMaterial, const Material& InsulationMaterial,
			const Material& GypsumMaterial, const Material& WoodMaterial,
			const Material& StuccoMaterial, const Material& CementmortarMaterial,
			const Material& LimemortarMaterial, const Material& LightconcreteMaterial,
			const Material& Concrete2Material, const Material& ThermalinsulationMaterial);

		static Element create_mass_element(const Material& material, const std::string& name);

		static Element create_roof_element(const std::string& roof_type, prec RvalRoof,
			const Material& InsulationMaterial, const Material& ThermalinsulationMaterial,
			const Material& CementmortarMaterial, const Material& LimemortarMaterial,
			const Material& LightconcreteMaterial, const Material& Concrete2Material);

		static vector<vector<string>> read_csv(const string& filename);


	};


	class debugFunc {
	public:
		static void debug(PUWGState& stateP);;

		static void printCudaDeviceAndMemory(const char* msg, size_t* free_mem_out, size_t* total_mem_out);


	};
	class loadFunc
	{
	public:
		// 扁平化二维 std::vector<prec> 为一维 std::vector<prec>
		std::vector<prec> static flattenVector(const std::vector<std::vector<prec>>& vec2D);
		// construct the command line arguments
		static void parseArgs(PUWGState& stateP, int argc, char* argv[]);;
		// 静态函数声明

		static void read_global_parameters(const std::string& filename, StimulationManager& stim_manager);
		static void read_pixel_parameters(const std::string& filename, StimulationManager& stim_manager);

		static void collectZone(StimulationManager& stim_manager, std::vector<std::string> fields);
		static void collectBuildingsConfigInput(StimulationManager& stim_manager, std::vector<std::string>& fields);

		static void read_beam_data(const std::string& filename, std::vector<std::vector<prec>>& data, int n_pixel, int& n_time_steps);
		static void	 read_traffic_data(const std::string& filename, std::vector<std::vector<prec>>& data, int n_pixel, int n_time_steps);
		// 辅助函数：按 CSV 规则拆分一行
		static std::vector<std::string> splitCSV(const std::string& line);
		static Json::Value getRootByNameFile(string file);
		// 生成月份天数列表的函数
		static std::vector<MonthDay> generate_month_day_list(int start_month, int start_day, int nday);

	};
}
