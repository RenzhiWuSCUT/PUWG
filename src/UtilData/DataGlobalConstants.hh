#pragma once
// 定义宏开关，用于选择模式
//#define FLOAT_MODE // 如果要使用prec模式，可以注释掉这行
#define DOUBLE_MODE // 如果要使用prec模式，可以注释掉这行

// 根据模式选择prec类型
#ifdef FLOAT_MODE
#define prec float
#else
#define prec double
#endif

#define FLT_MAX         3.402823466e+38F

// C++ Headers
#include <map>
#include <string>
#include <limits>
#include <vector>
// EnergyPlus Headers
//#include <EnergyPlus/BaseData.hh>

namespace PUWGManager {

namespace DataGlobalConstants {


	constexpr const char* CMD_DESCRIPTION = "PUWG";
	constexpr char CMD_VERSION[] = "0.0";

	// TCLAP UnlabeledValueArg constants
	constexpr const char* PARAM_PATH_JSON_NAME = "json_input";
	constexpr const char* PARAM_PATH_JSON_DESCRIPTION = "json to describe the parameters that need to be passed in";
	constexpr const char* PARAM_PATH_JSON_TYPE = "string";

	// JSON Key constants
	constexpr const char* OUTPUT_FILE_PATH_KEY = "PUWG Output Dir";
	constexpr const char* OUTPUT_FILE = "PUWG Simulation Result";
	constexpr const char* ROAD_BEAM_PATH_KEY = "Road Beam Path";
	constexpr const char* WALL_BEAM_PATH_KEY = "Wall Beam Path";
	constexpr const char* PIXEL_PARAMS_PATH_KEY = "Pixel Parameters Path";
	constexpr const char* GLOBAL_PARAMS_PATH_KEY = "Global Parameters Path";
	constexpr const char* DOE_REFERENCE_PATH_KEY = "DOE Reference Path";
	constexpr const char* TRAFFIC_CONFIG_PATH_KEY = "Traffic Config Path";


	const int MAX_MATERIALS_PER_ELEMENT = 10;
	const int MAX_LAYERS = 10;
	constexpr prec numSecondOneStep = 300.0;
	const int MAX_BUILD_COFIG_TUPLES = 15;
	const bool FLAG_PRINT = false; // Draw Colorful Pixel Idx
	enum class Result{
		eOk, eErr
	};
	constexpr int NUM_MESO_MAX = 60;
	constexpr prec _nightStart = 18.;
	constexpr prec _nightEnd = 8.;
	constexpr int NUM_MESO_PROFILE = 20;
	constexpr int MAX_LAYER_UBL = 10;
	constexpr int MAX_LAYER_MAT = 10;
	constexpr prec EMPTY_F = 0.0;
	constexpr int EMPTY_I = -1;
	constexpr int ELEMENT_URBAN_ROAD = 1;
	constexpr int ELEMENT_RURAL_ROAD = 2;
	constexpr int ELEMENT_URBAN_WATER = 3;
	constexpr prec MAX_THICKNESS_LAYER = 0.05;
	constexpr prec MIN_THICKNESS_LAYER = 0.01;
	constexpr int numMesoMax = 60			 ;
	constexpr int numMesoProfile = 20;
	constexpr prec _constVonKarman = 0.40;
	constexpr prec  _gravity = 9.81;
	constexpr prec _constGasDryAir = 287.0;
	constexpr prec  _constGasVapor = 461.5;
	constexpr prec  _cAir = 1004.0;
	constexpr prec  _sigma = 5.67e-08;
	constexpr prec  StefanBoltzmann = 5.67e-08;
	constexpr prec   Z_MStation = 2.0;
	enum class FileFormat { obj, binvox };

    prec constexpr MaxEXPArg = 709.78;       // maximum exponent in EXP() function

	enum class EnvironmentType
	{
        COUNTRY,
        SUBURBS,
        CITY,
        OCEAN,
        URBAN,
	};
	const int NUM_ALT_STEP = 8;
	std::string const DEFAULT = "DEFAULT";
	const int DEFAULT_SAMPLES = -1;
	const bool DEFAULT_DOUBLE_THICK = false;
	const prec PI = 3.141592653589793238462643383279;
	const prec Pi = 3.141592653589793238462643383279;
	const prec REF_HEIGHT = 1.5;

	const int LBM_NUM_STEP_DEFAULT = 2000; // 20*
	const int LBM_POINT_SAVE = 2000;
	const int GRAVITY = 0.00098; // 0.0.00098
	const int NUM_NESTS = 2;
	const int NUM_NESTED_LAYER = 5;
	const int COEF_SPONGE_ZONE = 1.0;

	const prec RHO_DEFAULT_1 = 1.0;
	const prec RHO_DEFAULT_0 = 0.0;
	const prec VEL_DEFAULT_0 = 0.0;

	const int CUDA_TIMES = 8;
	//const int RERSERVED_SPACE = 6;
	//const int RERSERVED_SPACE2 = 4;
	//const int RERSERVED_X_0 = RERSERVED_SPACE * CUDA_TIMES;
	//const int RERSERVED_Y_0 = RERSERVED_SPACE * CUDA_TIMES;

	const prec COEF_DRAG_DEFAULT = 0.8;
	const prec LAD_DEFAULT = 1.17;
	const prec PRESICE_PLANE = 0.25;

	const prec ANGLE_X_WW = 180.; // 0.1
	const prec ANGLE_X_BW = 0.; // 0.1
	const prec ANGLE_NP_30 = 30.; // 0.1
	const prec ANGLE_NP_ALL = 180.; // 0.1

	const int TIME_PARTICLE_RUNTIME = 600; // 60
	const int STEP_DELTA_PARTICLE_OUTOUT = 1; // 1
	const int FloodFlillSmall = 5; // 1
	const int FloodFlillMedium = 9; // 1
	const int FloodFlillBig = 12; // 1
	const int FloodFlillBBig = 20; // 1
	const prec ASTAR_SPACIOUS_LIMIT_BIG = 0.9; // 1
	const prec ASTAR_SPACIOUS_LIMIT_MEDIUM = 0.8; // 1
	const prec ASTAR_SPACIOUS_LIMIT_SMALL = 0.7; // 1
	const int numOneTypeSqrt = 6;
	const prec TIME_DELTA_PARTICLE = 0.5; // 0.1
	const prec TIME_COUGH_DURING = 0.5; // 0.1
	const prec RHO_PARTICLE = 997.0;
	const prec RHO_GAS = 1.29;
	const prec GRAVITY_PARTICLE = 9.8; // 9.8
	const prec DIAMETER_PARTICLE = 0.0001;
	const prec VOLUMN_PARTICLE = 4 / 3 * PI * powf(DIAMETER_PARTICLE/2,3);
	const prec R = 8.314; // 理想气体常数=阿伏伽德罗常数*波尔兹曼常数
	const prec TEMPRATURE_PARTICLE = 37.5 + 273.15;
	const prec MASS_MOLE_GAS = 28.966; // 空气的分子量
	const prec NIU_GAS = 14.8e-6; // 空气的运动粘性系数
	const prec MIU_GAS = 17.9e-6; // 空气的动力黏度系数
	const prec NIU_WATER = 1.01e-6; // 水的动力黏度系数
	const prec MIU_WATER = 1.01e-3; // 水的运动粘性系数
	const prec BOLTZMANN = 1.380649e-23;
	const prec K_STAFFMANN = 2.594;
	constexpr prec constGas_of_Air = 0.286e3;

	const prec VEL_COUGH = 11.7;
	const prec VEL_SPEAK = 3.9;
	const int numSumParticleCough = 1516; // 1516 | 500
	const int numSumParticleSpeak = 3416;

	const prec DIST_LIMIE_MAX = FLT_MAX;
	const prec DIST_LIMIE_SMALL = 3.;
	const prec DIST_LIMIE_MEDIUM = 5.;
	const prec DIST_LIMIE_BIG = 9.;
	const prec DIST_LIMIT_LIST[] = { 3.0, 5.0, 9.0 };

	const int SMALL_PADDING = 2;
	const int EXPANDED_RADIUS = 1;

	enum METHOD {
		CTF_MODEL, PLANT_MODEL, WATER_MODEL
	};
	const int GEO_STYLE_GROUND = -1;
	const int GRO_STYLE_WALL = 0;
	const std::string TOKEN_SPACIOUSNESS = "Spaciousness";
	const std::string TOKEN_DW_GREEN_RATIO = "Horizontal weighted green rate";
	const std::string TOKEN_DW_BLUE_RATIO = "Horizontal weighted blue rate";
	const std::string TOKEN_MIN_WIND_SOURCE_DIST = "Min Wind Source Distant";
	const std::string TOKEN_RATIO_EXPANDED = "Expanded Ratio";
	const std::string TOKEN_FLATTEN_TYPEL_OF_REFPLANE = "Flatten type list of ref-Plane";
	const std::string TOKEN_TYPEL_OF_REFPLANE = "Type list of ref-Plane";
	const std::string TOKEN_BEAM_OF_REFPLANE = "BEAM of ref-Plane";
	const std::string TOKEN_VIEW_FACTOR = "View Factor";
	const std::string TOKEN_HW_F_CTF = "Horizontal weighted CTF";
	const std::string TOKEN_F_CTF = "CTF";
	const std::string TOKEN_HW_F_CTF2 = "Horizontal weighted CTF2";
	const std::string TOKEN_F_CTF2 = "CTF2";
	const std::string TOKEN_HW_ALBEDO = "Horizontal weighted albedo";
	const std::string TOKEN_ALBEDO = "albedo";
	const std::string TOKEN_GR = "GR";
	const std::string TOKEN_UP_WIND_PERMEAB = "Up wind permeability";
	const std::string TOKEN_DOWN_WIND_PERMEAB = "Downward wind permeability";

	//【Purpose】:CTF
	int constexpr MaxCTFTerms = 19; // Maximum number of CTF terms allowed to still allow stability //Note Duplicate of DataHeatBalance::MaxCTFTerms
	prec const CFC = 4.1868;
	prec const CFL = 0.3048;
	prec const CFM = 0.45359237;
	prec const CFP = 248.84;
	prec const DELTMP = -32.0;
	prec const CFA = CFL * CFL;
	prec const CFT = 5.0 / 9.0;
	prec const CFV = CFA * CFL;
	prec const CFE = CFC * CFM * CFT / 3.6;
	prec const CFD = CFM / CFV;
	prec const CFH = CFC * CFT;
	prec const CFK = CFE / (CFL * CFT);
	prec const CFMF = CFM / 3600.0;
	prec const CFQ = CFE;
	prec const CFU = CFK / CFL;
	prec const CFS = CFL / 60.0;
	prec const CFVF = CFV / 60.0;
	prec const CFHF = CFQ / CFA;
	prec const CFTMP = DELTMP;

	prec const PhysPropLimit = 1.0e-6;
	prec const RValueLowLimit = 1.0e-3;
	int const MinNodes = 6;
	prec const MaxAllowedCTFSumError = 0.01;
	prec const MaxAllowedTimeStep = 4.0;

	prec constexpr constVonKarmen = 0.4;
	constexpr prec  KelvinConv = 273.15; // Conversion factor for C to K and K to C
	constexpr prec f_lat_grass_sunny = 0.195;
	constexpr prec f_lat_tree_sunny = 0.395;
	constexpr prec f_lat_grass_cloudy = 0.392;
	constexpr prec f_lat_tree_cloudy = 0.592;
	constexpr prec spHeat_of_WVapor = 1005.6;
	constexpr prec limitLower_coefExchange_Windless = 2.0;
	constexpr prec f_lat_grass_rain = 1;
	constexpr prec f_lat_tree_rain = 1;
	constexpr prec C_RADIUS_CANOPY = 0.6;

	int const VeryRough = 1;
	int const Rough = 2;
	int const MediumRough = 3;
	int const MediumSmooth = 4;
	int const Smooth = 5;
	int const VerySmooth = 6;

	prec constexpr numSchimdt = 0.63;
	prec constexpr numPrandtl = 0.71;

	prec const TinyLimit = std::numeric_limits<prec>::epsilon();

	prec const SiteTempGradient = 0.0065;  // Standard atmospheric air temperature gradient(K / m)
	prec const SiteWindExp = 0.33; // Standard atmospheric air temperature gradient(K / m)
	prec const EarthRadius = 6356000.0;  // Radius of the Earth(m)
	prec const WeatherFileWindModCoeff = 1.5836; // = (WindBLHeight / WindSensorHeight) * *WindExp for conditions at the weather station
	/*
	const std::vector<std::string> REF_BLDTYPE = {
    "fullservicerestaurant", "hospital", "largehotel", "largeoffice",
    "medoffice", "midriseapartment", "outpatient", "primaryschool",
    "quickservicerestaurant", "secondaryschool", "smallhotel",
    "smalloffice", "standaloneretail", "stripmall", "supermarket",
    "warehouse",
    "midriseapartment-cn",
    "largeoffice-cn",
    "supermarket-cn",
    "residentialbuilding-cn",
    "retailbuilding-cn",
    "officebuilding-cn",
    "transitstation-cn",
    "factory-cn",
    "equipmentmanufacturingplant-cn"
	*/
	const std::vector<std::string> REF_BLDTYPE = {
		"HighS",
	"HighT",
	"Low",
	"Th",
	"CoA",
	"CoB",
	"GoA",
	"GoB",
	"Mall",
	"Uni",
	"Sch",
	"Inp",
	"Outp",
	"LH",
	"SH"
};

const std::vector<std::string> REF_BUILTERA = {
    "pre80", "pst80", "new"
};

const std::vector<std::string> REF_ZONETYPE = {
    "1A", "2A", "2B", "3A", "3B-CA", "3B", "3C", "4A", "4B", "4C",
    "5A", "5B", "6A", "6B", "7", "8"
};

// 每个月的累计天数（非闰年）
const int dateOfEachMonthL[12] = { 0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334 };
// Update NUM_BUILDING_TYPES to match the number of building types
const int NUM_BUILDING_TYPES = REF_BLDTYPE.size();
//const int NUM_BUILDING_TYPES = 16;
const int NUM_ERAS = 3;
const int NUM_CLIMATE_ZONES = 16;

constexpr prec DENSITY_WATER = 1000.0;
constexpr prec C_AIR = 1004.0;
constexpr prec MAX_FILM_WATER_DEPTH = 0.005;  // Maximum film water depth on horizontal surfaces (meters)
constexpr prec LATENT_HEAT_EVAP = 2.26e6; //  latent heat of evaporation (J/kg)


	enum TYPE {
		BUILDING, TREE, WATER, ROCKERY, GRASSLAND, GROUND, SUNSHADEBOARD, NULLTYPE,
	};
namespace EnumWeather {
	constexpr int NIGHT = 0;
		constexpr int SUNNY = 1;
		constexpr int CLOUDY = 2;
		constexpr int RAIN = 3;
	};

	std::string const M_DEFALUT = "Brickwork (Standard)";

	std::string const T_TREE = "Tree";
	std::string const T_BUILDING = "Building";
	std::string const T_WATER = "Water";
	std::string const T_ROCKERY = "Rockery";
	std::string const T_GRASSLAND = "Grassland";
	std::string const T_GROUND = "Ground";
	std::string const T_CORRIDOR = "Corridor";
	std::string const T_SUNSHADEBOARD = "SunshadeBoard";

	std::string const M_V_GROUND = "Ground";
	std::string const M_V_TREE = "V-Tree";
	std::string const M_V_WATER = "V-Water";
	std::string const M_V_ROCKERY = "V-Rockery";
	std::string const M_V_GRASSLAND = "V-Grassland";
	std::string const M_V_SUNSHADE = "V-Sunshade";

	// 定义默认值（仅为未从 CSV 读取的变量）
	const prec DEFAULT_F_MIX_HVAC2STREET = 1.0;                   // HVAC废热释放到街道峡谷的比例（无单位）
	const prec DEFAULT_CHARLENGTH = 500.0;           // 城市特征长度 [米]
	const int DEFAULT_NUM_LAYER_UBL = 4;              // 城市边界层的层数（int(round(1000.0 / 250))）
	const prec DEFAULT_COVER_VEG_RURAL = 0.9;          // 农村地面植被覆盖率（无单位）
	const prec DEFAULT_URBAN_BOUNDARY_HEIGHT_STABLE = 1000.0;    // 白天城市边界层高度 [米]
	const prec DEFAULT_URBAN_BOUNDARY_HEIGHT_UNSTABLE = 80.0;     // 夜晚城市边界层高度 [米]
	const prec DEFAULT_REF_HEIGHT = 150.0;             // 反演高度 [米]
	const prec DEFAULT_TEMP_STATION_HEIGHT = 2.0;       // 温度站高度 [米]
	const prec DEFAULT_WIND_STATION_HEIGHT = 2.0;      // 风速站高度 [米] 原先是10
	const prec DEFAULT_CIRC_COEFF = 1.2;               // 风速缩放系数（无单位）
	const int DEFAULT_DAY_THRESHOLD = 150;             // 白天热通量阈值 [瓦特/米²]
	const int DEFAULT_NIGHT_THRESHOLD = 20;            // 夜晚热通量阈值 [瓦特/米²]
	const prec DEFAULT_WIND_MIN = 1.0;                 // 最小风速 [米/秒]
	const int DEFAULT_KEY_NUM = 1;                     // 关键数量（具体含义待定）
	// 重点超参数
	const prec DEFAULT_EX_COEFF = 0.3;                 // 交换速度系数（无单位）
	constexpr prec FORCED_U_FRICTION = 0.3;                 // 强迫的乡村摩擦风速 [米/秒]

	std::string const T_DEFAULT_EX_COEFF  = "DEFAULT_EX_COEFF";
	std::string const T_FORCED_U_FRICTION = "FORCED_U_FRICTION";
	std::string const RATIO_EFF_ENERGY = "RATIO_EFF_ENERGY";



	static bool isLeapYear(int year)
	{
		return (year % 4 == 0 && (year % 100 != 0 || year % 400 == 0));
	};
	//prec getDragCoef(int transNum)
	//{
	//	if (transNum <= 2) 	return 12.48;
	//	else if (transNum == 3) return 5.26;
	//	else if (transNum == 4)	return 2.73;
	//	else if (transNum == 5)	return 1.56;
	//	else if (transNum == 6)	return 0.92;
	//	else if (transNum == 7)	return 0.54;
	//	else if (transNum == 8)	return 0.29;
	//	else if (transNum == 9)	return 0.12;
	//	else 	return 0.0;

	//};


    //prec RoughnessMultiplier(int index);


} // namespace DataGlobalConstants


} // namespace EnergyPlus
