#include <stdexcept>

#include "PUWGManager.h"

namespace PUWGManager
{

	TimerManager::TimerManager() {
		this->start = clock();
		this->last = clock();
	};


	void TimerManager::print_step_begin(string token) {
		clock_t now = clock();
		prec dt_process = prec(now - (this->start)) / CLOCKS_PER_SEC;
		cout << "" << endl;
		cout << format("{:-^50}", "-") << endl;
		cout << format("\"{}\" start at {}(s).", token, dt_process) << endl;
		this->last = now;
	};

	prec TimerManager::print_step_end(string token) {

		clock_t now = clock();
		prec dt_process = prec(now - (this->start)) / CLOCKS_PER_SEC;
		prec dt_step = prec(now - (this->last)) / CLOCKS_PER_SEC;
		cout << format("\"{}\" end at {}(s), took {}(s).", token, dt_process, dt_step) << endl;
		cout << format("{:-^50}", "-") << endl;
		this->last = clock();
		return dt_step;
	}

	void TimerManager::print_step_begin2(string token) {
		clock_t now = clock();
		prec dt_process = prec(now - (this->start)) / CLOCKS_PER_SEC;
		cout << format("{:-^30}", "-") << endl;
		cout << format("\"{}\" start at {}(s).", token, dt_process) << endl;
		this->last2 = clock();
	};

	prec TimerManager::print_step_end2(string token) {

		clock_t now = clock();
		prec dt_process = prec(now - (this->start)) / CLOCKS_PER_SEC;
		prec dt_step = prec(now - (this->last)) / CLOCKS_PER_SEC;
		cout << format("\"{}\" end at {}(s), took {}(s).", token, dt_process, dt_step) << endl;
		cout << format("{:-^30}", "-") << endl;
		this->last = clock();
		return dt_step;
	}
	void TimerManager::clear_state() {
		this->start = clock();
		this->last = clock();
	};

	ArgsManager::ArgsManager() {
	};
	void ArgsManager::clear_state() {
	};

	ResultManager::ResultManager() {
	};
	void ResultManager::clear_state() {
	};

	// Implementation of clear_state method
	void StimulationManager::clear_state() {
		path_epw.clear();
		month = day = nday = 0;
		n_pixel = n_time_steps = 0;

		heightBld.clear();
		coverBld.clear();
		ratioHW.clear();
		coverGrass.clear();
		coverTree.clear();
		//numSecondOneStep.clear();
		//autosize.clear();
		waterFrac.clear();
		heightTree.clear();
		waterdeep.clear();
		LAI.clear();
		//road_beam_L.clear();
		//wall_beam_L.clear();
		traffic_L.clear();
		i2s_condtype_L.clear();
		i2s_element_name_L.clear();
		i2s_material_name_L.clear();
		i2s_typeBld_L.clear();
		i2s_eraBuilt_L.clear();

		i2s_bldtypeStr_L.clear();
		i2s_builteraStr_L.clear();
		i2s_zonetypeStr_L.clear();
		i2s_zonetype_L.clear();
	}

	//PUWGState::PUWGState()
	//{
	//	this->ManagerArgs = std::make_unique<ArgsManager>();
	//	this->ManagerStimulation = std::make_unique<StimulationManager>();
	//	this->ManagerStimulationP = std::make_unique<StimulationManagerP>();
	//	this->ManagerResult = std::make_unique<ResultManager>();
	//	this->ManagerTimer = std::make_unique<TimerManager>();
	//	//this->dataWeatherManager = std::make_unique<WeatherManagerData>();
	//	this->dataWeatherCUDA = std::make_unique<WeatherData4CUDA>();
	//	this->WeatherManager_P = std::make_unique<WeatherPManager>();
	//	this->WeatherManager_ = std::make_unique<WeatherManager>();
	//};

	void PUWGState::clear_state()
	{
		// 清理主机端管理器
		if (ManagerArgs) {
			ManagerArgs->clear_state();
		}
		if (ManagerTimer) {
			ManagerTimer->clear_state();
		}
		if (ManagerResult) {
			ManagerResult->clear_state();
		}
		if (ManagerStimulation) {
			ManagerStimulation->clear_state();
		}
		//if (dataWeatherCUDA) {
		//	dataWeatherCUDA->clear_state();
		//}
		if (WeatherManager_) {
			WeatherManager_->clear_state();
		}

		// 释放设备端的 StimulationManagerP 和 WeatherManager_P 内存
	/*	freeParams(*this);
		freeWeatherP(*this);*/

		// 重置设备指针
		d_ManagerStimulationP = nullptr;
		//d_WeatherManager_P = nullptr;
	}

	std::vector<prec> loadFunc::flattenVector(const std::vector<std::vector<prec>>& vec2D)
	{
		std::vector<prec> flatVec;
		flatVec.reserve(vec2D.size() * (vec2D.empty() ? 0 : vec2D[0].size()));
		for (const auto& vec : vec2D) {
			flatVec.insert(flatVec.end(), vec.begin(), vec.end());
		}
		return flatVec;
	}

	// 实现 parseArgs 函数
	void  loadFunc::parseArgs(PUWGState& stateP, int argc, char* argv[]) {
        if (argc != 2) throw std::invalid_argument("Expected a JSON configuration file");
        stateP.ManagerStimulation->path_json_cmd = argv[1];
        if (!fs::is_regular_file(argv[1])) throw std::runtime_error("Cannot open configuration file");
		Json::Value root(loadFunc::getRootByNameFile(stateP.ManagerStimulation->path_json_cmd));

		// 从 root 中获取路径
		//stateP.ManagerStimulation->road_beam_path = root[PUWGManager::DataGlobalConstants::ROAD_BEAM_PATH_KEY].asString();
		//stateP.ManagerStimulation->wall_beam_path = root[PUWGManager::DataGlobalConstants::WALL_BEAM_PATH_KEY].asString();
		stateP.ManagerStimulation->pixel_params_path = root[PUWGManager::DataGlobalConstants::PIXEL_PARAMS_PATH_KEY].asString();
		stateP.ManagerStimulation->global_params_path = root[PUWGManager::DataGlobalConstants::GLOBAL_PARAMS_PATH_KEY].asString();
		stateP.ManagerStimulation->useSyntheticBuilding = root.get("Use Synthetic Building", false).asBool();
		stateP.ManagerStimulation->path_DOE_res = root[PUWGManager::DataGlobalConstants::DOE_REFERENCE_PATH_KEY].asString();
		stateP.ManagerStimulation->path_Config_Traffic = root[PUWGManager::DataGlobalConstants::TRAFFIC_CONFIG_PATH_KEY].asString();
		for (auto& input : {stateP.ManagerStimulation->pixel_params_path, stateP.ManagerStimulation->global_params_path, stateP.ManagerStimulation->path_Config_Traffic}) {
            if (!fs::is_regular_file(input)) throw std::runtime_error("Missing input file: " + input);
        }
        if (!fs::is_directory(stateP.ManagerStimulation->path_DOE_res))
            throw std::runtime_error("Missing DOE reference directory");
		// 判断 JSON 是否有对应 key，若有则取值，否则用默认
		if (root.isMember(PUWGManager::DataGlobalConstants::T_FORCED_U_FRICTION) &&
			root[PUWGManager::DataGlobalConstants::T_FORCED_U_FRICTION].isNumeric()) {
			stateP.ManagerStimulation->Forced_u_friction = root[PUWGManager::DataGlobalConstants::T_FORCED_U_FRICTION].asFloat();
		}

		if (root.isMember(PUWGManager::DataGlobalConstants::T_DEFAULT_EX_COEFF) &&
			root[PUWGManager::DataGlobalConstants::T_DEFAULT_EX_COEFF].isNumeric()) {
			stateP.ManagerStimulation->Default_ex_coeff = root[PUWGManager::DataGlobalConstants::T_DEFAULT_EX_COEFF].asFloat();
		}

		stateP.ManagerStimulation->Default_ratioEffEnergy = 1.0;
		if (root.isMember(PUWGManager::DataGlobalConstants::RATIO_EFF_ENERGY) &&
			root[PUWGManager::DataGlobalConstants::RATIO_EFF_ENERGY].isNumeric()) {
			stateP.ManagerStimulation->Default_ratioEffEnergy = root[PUWGManager::DataGlobalConstants::RATIO_EFF_ENERGY].asFloat();
		}

		const fs::path globalPath(stateP.ManagerStimulation->global_params_path);
        const auto outputDir = globalPath.parent_path() / DataGlobalConstants::OUTPUT_FILE_PATH_KEY;
        fs::create_directories(outputDir);
        stateP.ManagerStimulation->path_outputDir = outputDir.string();
    }

    // 实现 read_global_parameters 函数
	void loadFunc::read_global_parameters(const std::string& filename, StimulationManager& stim_manager)
	{
		// 打开全局参数 CSV 文件
		ifstream infile(filename);
		if (!infile.is_open()) {
			cerr << "无法打开全局参数文件: " << filename << endl;
			exit(1);
		}

		// 跳过标题行
		string line;
		getline(infile, line);

		// 读取每一行，提取变量和值
		while (getline(infile, line)) {
			istringstream ss(line);
			string variable, value;
			if (getline(ss, variable, ',') && getline(ss, value)) {
				// 去除引号
				variable.erase(remove(variable.begin(), variable.end(), '\"'), variable.end());
				value.erase(remove(value.begin(), value.end(), '\"'), value.end());

				// 根据变量名设置 stim_manager 中的值
				if (variable == "path_epw") {
					stim_manager.path_epw = value;
				}
				else if (variable == "year") {
					stim_manager.year = stoi(value);
				}
				else if (variable == "month") {
					stim_manager.month = stoi(value);
				}
				else if (variable == "day") {
					stim_manager.day = stoi(value);
				}
				else if (variable == "nday") {
					stim_manager.nday = stoi(value);
				}
				// 如果有其他全局参数，需要在这里添加
			}
		}
		if (stim_manager.year < 1 || stim_manager.month < 1 || stim_manager.month > 12 || stim_manager.day < 1 ||
            stim_manager.day > 31 || stim_manager.nday < 1 || stim_manager.nday > 366)
            throw std::invalid_argument("Check month, day and nday in global parameters");
        if (!fs::is_regular_file(stim_manager.path_epw)) throw std::runtime_error("Missing EPW file: " + stim_manager.path_epw);
		int numHourOneDay = 24;
		int year = stim_manager.year;
		int month = stim_manager.month;   // 1-12
		int day = stim_manager.day;     // 1-31
		bool leap = DataGlobalConstants::isLeapYear(year);
		const int daysInMonth[] = {31, leap ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
        if (day > daysInMonth[month-1]) throw std::invalid_argument("Invalid calendar day");
        int baseDays = DataGlobalConstants::dateOfEachMonthL[month - 1] + day - 1;
		int julian = baseDays + (leap && month > 2 ? 1 : 0);
		// 计算 hoyStart
		int hoyStart = julian * numHourOneDay;
		// 设置 hoyInitial 和 hoyFinal
		stim_manager.hoyInitial = hoyStart;
		stim_manager.julian = julian;
		stim_manager.hoyFinal = hoyStart
			+ numHourOneDay * stim_manager.nday
			- 1;

		infile.close();
		stim_manager.n_time_steps = stim_manager.hoyFinal - stim_manager.hoyInitial + 1;

		// 根据 month、day 和 nday 生成 mdL
		stim_manager.mdL = loadFunc::generate_month_day_list(
			stim_manager.month,
			stim_manager.day,
			stim_manager.nday
		);
	}

	// 实现 read_pixel_parameters 函数
// 实现 read_pixel_parameters 函数
	void loadFunc::read_pixel_parameters(const std::string& filename, StimulationManager& stim_manager)
	{
		// 打开像素参数 CSV 文件
		std::ifstream infile(filename);
		if (!infile.is_open()) {
			std::cerr << "无法打开像素参数文件: " << filename << std::endl;
			exit(1);
		}

		std::string line;
		// 读取标题行
		if (!std::getline(infile, line)) {
			std::cerr << "无法读取标题行。" << std::endl;
			exit(1);
		}

		std::vector<std::string> headers = loadFunc::splitCSV(line);
		if (headers.size() < 2) {
			std::cerr << "标题行为空。" << std::endl;
			exit(1);
		}

		// 第一个字段是 Variable，剩下的是像素编号
		stim_manager.n_pixel = headers.size() - 1;

		// 定义变量名和对应的向量引用的映射，包括标记为√的变量
		std::map<std::string, std::vector<prec>*> float_vectors = {
			{"heightBld", &stim_manager.heightBld},
			{"coverBld", &stim_manager.coverBld},
			{"ratioHW", &stim_manager.ratioHW},
			{"coverGrass", &stim_manager.coverGrass},
			{"coverTree", &stim_manager.coverTree},
			{"waterFrac", &stim_manager.waterFrac},
			{"heightTree", &stim_manager.heightTree},
			{"waterdeep", &stim_manager.waterdeep},
			{"LAI", &stim_manager.LAI},
			// 添加标记为√的变量
			{"Q_total_occ", &stim_manager.Q_total_occ},
			{"fQ_lat_occ", &stim_manager.fQ_lat_occ},
			{"fQrad_occ", &stim_manager.fQrad_occ},
			{"fQrad_equip", &stim_manager.fQrad_equip},
			{"fQrad_light", &stim_manager.fQrad_light},
			{"albedo_road", &stim_manager.albedoRoad},
			{"thickness_road", &stim_manager.thicknessRoad},
			{"cond_thermal_road", &stim_manager.condThermalRoad},
			{"cVolumn_road", &stim_manager.cVolumnRoad},
			{"albedo_veg", &stim_manager.albedoVeg},
			{"Q_sen_anth", &stim_manager.Q_sen_anth},
			{"height_avg_obstacle_rural", &stim_manager.heightAvgObstacle_RS},
			{"street_orientation", &stim_manager.streetOrientation}
			//{"default_LAI", &stim_manager.default_LAI}
		};

		std::map<std::string, bool> present;
        // 初始化所有向量
		for (auto& pair : float_vectors) {
			pair.second->resize(stim_manager.n_pixel);
		}

		// 初始化新的像素参数向量
		stim_manager.zone.resize(stim_manager.n_pixel, -1); // 默认为 -1 表示未映射
		stim_manager.buildings_101.resize(stim_manager.n_pixel * DataGlobalConstants::MAX_BUILD_COFIG_TUPLES, -1);
		stim_manager.buildings_102.resize(stim_manager.n_pixel *  DataGlobalConstants::MAX_BUILD_COFIG_TUPLES, -1);
		stim_manager.buildings_103.resize(stim_manager.n_pixel *  DataGlobalConstants::MAX_BUILD_COFIG_TUPLES, 0.0); // 默认为 0.0
		stim_manager.buildings_energy_elecMult.resize(stim_manager.n_pixel *  DataGlobalConstants::MAX_BUILD_COFIG_TUPLES, 0.0); // 默认为 0.0
		stim_manager.buildings_energy_otherMult.resize(stim_manager.n_pixel *  DataGlobalConstants::MAX_BUILD_COFIG_TUPLES, 0.0); // 默认为 0.0
		stim_manager.buildings_popPerSqM.resize(stim_manager.n_pixel *  DataGlobalConstants::MAX_BUILD_COFIG_TUPLES, 0.0); // 默认为 0.0

		// 读取每一行，提取变量和对应的值
		while (std::getline(infile, line)) {
			std::vector<std::string> fields = loadFunc::splitCSV(line);
			if (fields.empty()) continue;

			std::string variable = fields[0];
			// 去除可能的引号
			variable.erase(std::remove(variable.begin(), variable.end(), '\"'), variable.end());

			// 检查是否有足够的字段
			if (fields.size() - 1 != stim_manager.n_pixel) {
				std::cerr << "变量 " << variable << " 的值数量不正确。" << std::endl;
				exit(1);
			}

			// 根据变量名，将值转换并存储到对应的向量中
			present[variable] = true;
            if (float_vectors.find(variable) != float_vectors.end()) {
				std::vector<prec>& vec = *(float_vectors[variable]);
				for (int i = 0; i < stim_manager.n_pixel; ++i) {
					try {
						vec[i] = std::stof(fields[i + 1]);
					}
					catch (const std::invalid_argument& e) {
						std::cerr << "转换错误：变量 " << variable << " 在像素 " << i << " 的值不是有效的浮点数。" << std::endl;
						exit(1);
					}
					catch (const std::out_of_range& e) {
						std::cerr << "转换错误：变量 " << variable << " 在像素 " << i << " 的值超出范围。" << std::endl;
						exit(1);
					}
				}
			}
			else if (variable == "zone") {
				collectZone(stim_manager, fields);

			}
			else if (variable == "buildingsConfigInput") {
				collectBuildingsConfigInput(stim_manager, fields);
			}
			else {
				// 如果有未知的变量，可以选择忽略或报错
				std::cerr << "未知的变量: " << variable << std::endl;
				// 可以选择继续而不是退出
			}
		}
		for (const auto& item : float_vectors) {
            if (!present[item.first]) throw std::invalid_argument("Missing pixel parameter: " + item.first);
        }
        if (!present["zone"] || !present["buildingsConfigInput"])
            throw std::invalid_argument("Missing zone or buildingsConfigInput row");

		// 仅为未从 CSV 读取的变量赋予默认值
		stim_manager.f_mix_hvac2street.resize(stim_manager.n_pixel, DEFAULT_F_MIX_HVAC2STREET);
		stim_manager.charlength.resize(stim_manager.n_pixel, DEFAULT_CHARLENGTH);
		stim_manager.numLayerUBL.resize(stim_manager.n_pixel, DEFAULT_NUM_LAYER_UBL);
		stim_manager.coverVegRural.resize(stim_manager.n_pixel, DEFAULT_COVER_VEG_RURAL);
		stim_manager.urbanBoundaryHeightStable.resize(stim_manager.n_pixel, DEFAULT_URBAN_BOUNDARY_HEIGHT_STABLE);
		stim_manager.urbanBoundaryHeightUnstable.resize(stim_manager.n_pixel, DEFAULT_URBAN_BOUNDARY_HEIGHT_UNSTABLE);
		stim_manager.refHeight.resize(stim_manager.n_pixel, DEFAULT_REF_HEIGHT);
		stim_manager.tempStationHeight.resize(stim_manager.n_pixel, DEFAULT_TEMP_STATION_HEIGHT);
		stim_manager.windStationHeight.resize(stim_manager.n_pixel, DEFAULT_WIND_STATION_HEIGHT);
		stim_manager.circCoeff.resize(stim_manager.n_pixel, DEFAULT_CIRC_COEFF);
		stim_manager.exCoeff.resize(stim_manager.n_pixel, stim_manager.Default_ex_coeff);
		stim_manager.dayThreshold.resize(stim_manager.n_pixel, DEFAULT_DAY_THRESHOLD);
		stim_manager.nightThreshold.resize(stim_manager.n_pixel, DEFAULT_NIGHT_THRESHOLD);
		stim_manager.windMin.resize(stim_manager.n_pixel, DEFAULT_WIND_MIN);
		stim_manager.keyNum.resize(stim_manager.n_pixel, DEFAULT_KEY_NUM);

	} // namespace loadFunc

	void loadFunc::collectZone(StimulationManager& stim_manager, std::vector<std::string> fields)
	{
		// 处理 zone 变量
		for (int i = 0; i < stim_manager.n_pixel; ++i) {
			std::string zone_str = fields[i + 1];
			// 去除 '(' ')' ',' 字符
			zone_str.erase(std::remove(zone_str.begin(), zone_str.end(), '('), zone_str.end());
			zone_str.erase(std::remove(zone_str.begin(), zone_str.end(), ')'), zone_str.end());
			zone_str.erase(std::remove(zone_str.begin(), zone_str.end(), ','), zone_str.end());
			zone_str.erase(std::remove(zone_str.begin(), zone_str.end(), '\''), zone_str.end());
			// 使用 StimulationManager 中的 i2s_zonetype_L 进行映射
			std::unordered_map<std::string, int>::iterator it = stim_manager.i2s_zonetypeStr_L.find(zone_str);
			if (it != stim_manager.i2s_zonetypeStr_L.end()) {
				stim_manager.zone[i] = it->second;
			}
			else {
				std::cerr << "未知的 zone 类型: " << zone_str << " 在像素 " << i << std::endl;
				throw std::invalid_argument("Unknown climate zone: " + zone_str);
			}
		}

	}

	void loadFunc::collectBuildingsConfigInput(StimulationManager& stim_manager, std::vector<std::string>& fields)
	{
		// 遍历每个像素
		for (int i = 0; i < stim_manager.n_pixel; ++i) {
			std::string buildings_str = fields[i + 1];
			// 六元组：(type, era, ratio, energy_extra, energy_multiplier, population)
			std::vector<std::tuple<std::string, std::string, prec, prec, prec, int>> buildings_tuples;

			// 移除外层的中括号
			if (!buildings_str.empty() && buildings_str.front() == '[' && buildings_str.back() == ']') {
				buildings_str = buildings_str.substr(1, buildings_str.size() - 2);
			}

			// 使用字符串流解析每个元组
			std::stringstream ss(buildings_str);
			std::string tuple_str;

			while (std::getline(ss, tuple_str, ')')) { // 以 ')' 分割
				size_t start = tuple_str.rfind('(');
				if (start != std::string::npos) {
					std::string inner = tuple_str.substr(start + 1);
					// 移除可能的逗号
					if (!inner.empty() && inner.back() == ',') {
						inner.pop_back();
					}

					// 分割元组内部的六个元素
					std::stringstream tuple_ss(inner);
					std::string type_str, era_str, ratio_str, energy_extra_str, energy_mult_str, pop_str;
					if (std::getline(tuple_ss, type_str, ',') &&
						std::getline(tuple_ss, era_str, ',') &&
						std::getline(tuple_ss, ratio_str, ',') &&
						std::getline(tuple_ss, energy_extra_str, ',') &&
						std::getline(tuple_ss, energy_mult_str, ',') &&
						std::getline(tuple_ss, pop_str, ','))
					{
						// 清理字符串
						type_str = removeQuotes(trim(type_str));
						era_str = toLower(removeQuotes(trim(era_str)));
						ratio_str = trim(ratio_str);
						energy_extra_str = trim(energy_extra_str);
						energy_mult_str = trim(energy_mult_str);
						pop_str = trim(pop_str);

						// 转换 ratio、energy_extra、energy_multiplier 为浮点
						prec ratio = 0.0, energy_extra = 0.0, energy_mult = 0.0;
						try {
							ratio = std::stof(ratio_str);
						}
						catch (...) {
							std::cerr << "转换错误：建筑比例在像素 " << i << " 无效，设为 0." << std::endl;
						}
						try {
							energy_extra = std::stof(energy_extra_str);
						}
						catch (...) {
							std::cerr << "转换错误：额外能量在像素 " << i << " 无效，设为 0." << std::endl;
						}
						try {
							energy_mult = std::stof(energy_mult_str);
						}
						catch (...) {
							std::cerr << "转换错误：能量倍数在像素 " << i << " 无效，设为 0." << std::endl;
						}

						// 转换人口为整数
						int population = 0;
						try {
							population = std::stoi(pop_str);
						}
						catch (...) {
							std::cerr << "转换错误：建筑人口在像素 " << i << " 无效，设为 0." << std::endl;
						}

						buildings_tuples.emplace_back(
							type_str, era_str, ratio,
							energy_extra, energy_mult,
							population
						);
					}
				}
			}

			// 处理解析后的元组
			if (buildings_tuples.size() > DataGlobalConstants::MAX_BUILD_COFIG_TUPLES) throw std::invalid_argument("Too many building types in a cell");
            if (!buildings_tuples.empty()) {
				for (size_t t = 0; t < buildings_tuples.size() && t < DataGlobalConstants::MAX_BUILD_COFIG_TUPLES; ++t) {
					const auto& tpl = buildings_tuples[t];
					const std::string& type_str = std::get<0>(tpl);
					const std::string& era_str = std::get<1>(tpl);
					prec ratio = std::get<2>(tpl);
					prec buildings_energy_elecMult = std::get<3>(tpl);
					prec buildings_energy_otherMult = std::get<4>(tpl);
					int buildings_popPerSqM = std::get<5>(tpl);

					// 类型映射
					auto it_type = stim_manager.i2s_typeBld_L.find(type_str);
					if (it_type != stim_manager.i2s_typeBld_L.end()) {
						stim_manager.buildings_101[i * DataGlobalConstants::MAX_BUILD_COFIG_TUPLES + t] = it_type->second;
					}
					else {
						std::cerr << "未知的建筑类型: '" << type_str << "' 在像素 " << i << ", Tuple " << t << std::endl;
						throw std::invalid_argument("Unknown building type or era: " + type_str);
					}

					// 年代映射
					auto it_era = stim_manager.i2s_eraBuilt_L.find(era_str);
					if (it_era != stim_manager.i2s_eraBuilt_L.end()) {
						stim_manager.buildings_102[i * DataGlobalConstants::MAX_BUILD_COFIG_TUPLES + t] = it_era->second;
					}
					else {
						std::cerr << "未知的建造年代: '" << era_str << "' 在像素 " << i << ", Tuple " << t << std::endl;
						throw std::invalid_argument("Unknown building type or era: " + era_str);
					}

					// 写入比例、能量和人口
					stim_manager.buildings_103[i * DataGlobalConstants::MAX_BUILD_COFIG_TUPLES + t] = ratio;
					stim_manager.buildings_energy_elecMult[i * DataGlobalConstants::MAX_BUILD_COFIG_TUPLES + t] = buildings_energy_elecMult;
					stim_manager.buildings_energy_otherMult[i * DataGlobalConstants::MAX_BUILD_COFIG_TUPLES + t] = buildings_energy_otherMult;
					stim_manager.buildings_popPerSqM[i * DataGlobalConstants::MAX_BUILD_COFIG_TUPLES + t] = buildings_popPerSqM;
				}
			}
			else {
				// 无配置时设默认（额外能量和倍数设为 0.0）
				for (int t = 0; t < DataGlobalConstants::MAX_BUILD_COFIG_TUPLES; ++t) {
					stim_manager.buildings_101[i * DataGlobalConstants::MAX_BUILD_COFIG_TUPLES + t] = -1;
					stim_manager.buildings_102[i * DataGlobalConstants::MAX_BUILD_COFIG_TUPLES + t] = -1;
					stim_manager.buildings_103[i * DataGlobalConstants::MAX_BUILD_COFIG_TUPLES + t] = 0.0;
					stim_manager.buildings_energy_elecMult[i * DataGlobalConstants::MAX_BUILD_COFIG_TUPLES + t] = 1.0;
					stim_manager.buildings_energy_otherMult[i * DataGlobalConstants::MAX_BUILD_COFIG_TUPLES + t] = 1.0;
					stim_manager.buildings_popPerSqM[i * DataGlobalConstants::MAX_BUILD_COFIG_TUPLES + t] = 0;
				}
			}
		}
	}

		// Implement read_traffic_data function
	// Implement read_traffic_data function
	void loadFunc::read_traffic_data(const std::string& filename, std::vector<std::vector<prec>>& data, int n_pixel, int n_time_steps)
	{
		// Open traffic data CSV file
		ifstream infile(filename);
		if (!infile.is_open()) {
			cerr << "无法打开交通数据文件: " << filename << endl;
			exit(1);
		}

		string line;
		// Read header line (assuming it can be ignored)
		getline(infile, line);

		data.clear();
		// Read each line and extract traffic values
		while (getline(infile, line)) {
			istringstream ss(line);
			vector<prec> row;
			string value_str;
			while (getline(ss, value_str, ',')) {
				value_str.erase(remove(value_str.begin(), value_str.end(), '\"'), value_str.end());
				if (!value_str.empty()) {
					row.push_back(stof(value_str));
				}
			}
			if (row.size() < n_pixel) {
				// 小于 n_pixel，用0补齐（或改为 row.back() 补齐）
				prec pad_value = 0;
				// 如果想用最后一个数据补齐： if (!row.empty()) pad_value = row.back();
				while (row.size() < n_pixel) {
					row.push_back(pad_value);
				}
				// 警告
				cerr << "警告：交通数据行的值数量少于 " << n_pixel << "，已补齐。原行为 " << row.size() << endl;
			} else if (row.size() > n_pixel) {
				row.resize(n_pixel); // 截断多余部分
				cerr << "警告：交通数据行的值数量多于 " << n_pixel << "，已截断。原行为 " << row.size() << endl;
			}
			data.push_back(row);
		}

		n_time_steps = data.size();

		// Ensure n_time_steps is 24*3
		if (n_time_steps != 24 * 3) {
			cerr << "交通数据的时间步数不正确，应为 " << 24 * 3 << "，但得到 " << n_time_steps << endl;
			exit(1);
		}

		infile.close();
	}

	// 实现 read_beam_data 函数
	void loadFunc::read_beam_data(const std::string& filename, std::vector<std::vector<prec>>& data, int n_pixel, int& n_time_steps)
	{
		// 打开辐射数据 CSV 文件
		ifstream infile(filename);
		if (!infile.is_open()) {
			cerr << "无法打开辐射数据文件: " << filename << endl;
			exit(1);
		}

		string line;
		// 读取标题行
		getline(infile, line);
		// 假设标题行可以忽略

		data.clear();
		// 读取每一行，提取辐射值
		while (getline(infile, line)) {
			istringstream ss(line);
			vector<prec> row;
			string value_str;
			while (getline(ss, value_str, ',')) {
				value_str.erase(remove(value_str.begin(), value_str.end(), '\"'), value_str.end());
				if (!value_str.empty()) {
					row.push_back(stof(value_str));
				}
			}
			if (row.size() != n_pixel) {
				cerr << "辐射数据行的值数量不正确，应为 " << n_pixel << "，但得到 " << row.size() << endl;
				exit(1);
			}
			data.push_back(row);
		}
		n_time_steps = data.size();

		infile.close();
	}

	std::vector<std::string> loadFunc::splitCSV(const std::string& line)
	{
		std::vector<std::string> result;
		std::istringstream stream(line);
		std::string field;
		bool inQuotes = false;
		std::string currentField;

		while (stream.good()) {
			char c = stream.get();
			if (!stream.good()) break;

			if (c == '\"') {
				inQuotes = !inQuotes;
			}
			else if (c == ',' && !inQuotes) {
				// 字段结束
				// 去除外部的引号
				if (!currentField.empty() && currentField.front() == '\"' && currentField.back() == '\"') {
					currentField = currentField.substr(1, currentField.size() - 2);
				}
				result.push_back(currentField);
				currentField.clear();
			}
			else {
				currentField += c;
			}
		}
		// 添加最后一个字段
		if (!currentField.empty()) {
			if (!currentField.empty() && currentField.front() == '\"' && currentField.back() == '\"') {
				currentField = currentField.substr(1, currentField.size() - 2);
			}
			result.push_back(currentField);
		}

		return result;
	}

	Json::Value loadFunc::getRootByNameFile(string file)
	{
		Json::Value root;
		ifstream ifs_json_cmd;
		ifs_json_cmd.open(file);
		stringstream in;
		in << ifs_json_cmd.rdbuf(); // fstream::rdbuf()
		in >> root;
		return root;
	}

	std::vector<PUWGManager::MonthDay> loadFunc::generate_month_day_list(int start_month, int start_day, int nday)
	{
		std::vector<MonthDay> md_list;

		// 定义每个月的天数（假设非闰年）
		int month_days[12] = { 31,28,31,30,31,30,31,31,30,31,30,31 };

		int current_month = start_month;
		int current_day = start_day;

		for (int i = 0; i < nday; ++i) {
			// 添加当前日期到列表
			md_list.emplace_back(current_month, current_day);

			// 增加一天
			current_day += 1;

			// 检查是否超过当前月的天数
			if (current_day > month_days[current_month - 1]) {
				current_day = 1;
				current_month += 1;
				if (current_month > 12) {
					current_month = 1; // 回到1月
				}
			}
		}

		return md_list;
	}

	void DOEImporter::import_DOE(PUWGState& stateP) {
		// Constants


		// Path to DOE configurations
		std::string dir_doe_config_path = stateP.ManagerStimulation->path_DOE_res;

		// Initialize matrices
		std::vector<std::vector<std::vector<Building>>> refDOE(NUM_BUILDING_TYPES,
			std::vector<std::vector<Building>>(NUM_ERAS,
				std::vector<Building>(NUM_CLIMATE_ZONES)));

		std::vector<std::vector<std::vector<BEMDef>>> refBEM(NUM_BUILDING_TYPES,
			std::vector<std::vector<BEMDef>>(NUM_ERAS,
				std::vector<BEMDef>(NUM_CLIMATE_ZONES)));

		std::vector<std::vector<std::vector<SchDef>>> Schedule(NUM_BUILDING_TYPES,
			std::vector<std::vector<SchDef>>(NUM_ERAS,
				std::vector<SchDef>(NUM_CLIMATE_ZONES)));

		// Define materials outside loops to avoid redundancy
		Material ConcreteMaterial(1.311, 836.8 * 2240.0, "Concrete");
		Material InsulationMaterial(0.049, 836.8 * 265.0, "Insulation");
		Material GypsumMaterial(0.16, 830.0 * 784.9, "Gypsum");
		Material WoodMaterial(0.11, 1210.0 * 544.62, "Wood");
		Material StuccoMaterial(0.6918, 837.0 * 1858.0, "Stucco");
		Material CementmortarMaterial(0.930, 1050 * 1800, "Cementmortar");
		Material LimemortarMaterial(0.810, 1050 * 1600, "Limemortar");
		Material LightconcreteMaterial(0.290, 1050 * 500, "Lightconcrete");
		Material Concrete2Material(0.290, 1050 * 500, "Concrete2");
		Material ThermalinsulationMaterial(0.036, 1380 * 35, "Thermalinsulation");

		// Loop over building types
		for (int iBLD = 0; iBLD < NUM_BUILDING_TYPES; ++iBLD) {
			// File paths
			std::string token = REF_BLDTYPE[iBLD];
			std::string prefix = "BLD" + std::to_string(iBLD + 1) + "-" + token;
			std::string base_path = dir_doe_config_path + "/" + prefix;
			// The demo uses one explicitly selected, artificial building for every type.
            if (stateP.ManagerStimulation->useSyntheticBuilding) {
                if (iBLD == 0) std::cout << "Using a synthetic building for all types (test only)." << std::endl;
                prefix = "Demo";
                base_path = dir_doe_config_path;
            }
            std::string file_doe_name_bld = base_path + "/" + prefix + "_BuildingSummary.csv";
			std::string file_doe_name_zone = base_path + "/" + prefix + "_ZoneSummary.csv";
			std::string file_doe_name_location = base_path + "/" + prefix + "_LocationSummary.csv";
			std::string file_doe_name_schedules = base_path + "/" + prefix + "_Schedules.csv";

			// Read CSV files
			auto list_doe1_bld = DOEImporter::read_csv(file_doe_name_bld);
			auto list_doe2_zone = DOEImporter::read_csv(file_doe_name_zone);
			auto list_doe3_location = DOEImporter::read_csv(file_doe_name_location);
			auto list_doe4_schedules = DOEImporter::read_csv(file_doe_name_schedules);

			auto checkRows = [](const auto& table, int first, int last, size_t width, const string& file) {
                for (int row = first; row <= last; ++row)
                    if (row >= table.size() || table[row].size() < width)
                        throw std::runtime_error("Missing or short row in " + file);
            };
            checkRows(list_doe1_bld, 4, 5, 6, file_doe_name_bld);
            checkRows(list_doe2_zone, 2, 4, 21, file_doe_name_zone);
            checkRows(list_doe3_location, 3, 35, 20, file_doe_name_location);
            checkRows(list_doe4_schedules, 1, 21, 30, file_doe_name_schedules);

			std::vector<prec> glazing_DOE = str2fl(slice(list_doe1_bld[4], 3, 6)); // glazing：窗户玻璃面积（m²）
			std::vector<prec> hCeiling_DOE = str2fl(slice(list_doe1_bld[5], 3, 6)); // hCeiling：层高（m）
			std::vector<prec> AreaFloor_DOE = str2fl({ list_doe2_zone[2][5], list_doe2_zone[3][5], list_doe2_zone[4][5] }); // AreaFloor：楼层面积（m²）
			std::vector<prec> OccupantFloor_DOE = str2fl({ list_doe2_zone[2][11], list_doe2_zone[3][11], list_doe2_zone[4][11] }); // Occupant：每层居住人数（人）
			std::vector<prec> Light_DOE = str2fl({ list_doe2_zone[2][12], list_doe2_zone[3][12], list_doe2_zone[4][12] }); // Light：照明功率密度（W/m²）
			std::vector<prec> Elec_DOE = str2fl({ list_doe2_zone[2][13], list_doe2_zone[3][13], list_doe2_zone[4][13] }); // Elec：电器及过程设备功率密度（W/m²）
			std::vector<prec> Gas_DOE = str2fl({ list_doe2_zone[2][14], list_doe2_zone[3][14], list_doe2_zone[4][14] }); // Gas：燃气及过程设备功率密度（W/m²）
			std::vector<prec> SHW_DOE = str2fl({ list_doe2_zone[2][15], list_doe2_zone[3][15], list_doe2_zone[4][15] }); // SHW：生活热水需求（L/h）
			std::vector<prec> Vent_DOE = str2fl({ list_doe2_zone[2][17], list_doe2_zone[3][17], list_doe2_zone[4][17] }); // Vent：通风量（L/s/m²）
			std::vector<prec> Infil_DOE = str2fl({ list_doe2_zone[2][20], list_doe2_zone[3][20], list_doe2_zone[4][20] }); // Infil：渗透率（ACH或 次/小时）


			// Extract nested data
			std::vector<std::vector<std::string>> TypeWall = {
				slice(list_doe3_location[3], 4, 20),
				slice(list_doe3_location[14], 4, 20),
				slice(list_doe3_location[25], 4, 20)
			}; // 构造类型（Construction Type）
			std::vector<std::vector<prec>> RvalWall = {
				str2fl(slice(list_doe3_location[4], 4, 20)),
				str2fl(slice(list_doe3_location[15], 4, 20)),
				str2fl(slice(list_doe3_location[26], 4, 20))
			};// R 值 (m²·K/W)
			std::vector<std::vector<std::string>> TypeRoof = {
				slice(list_doe3_location[5], 4, 20),
				slice(list_doe3_location[16], 4, 20),
				slice(list_doe3_location[27], 4, 20)
			};// 构造类型（Construction Type）
			std::vector<std::vector<prec>> RvalRoof = {
				str2fl(slice(list_doe3_location[6], 4, 20)),
				str2fl(slice(list_doe3_location[17], 4, 20)),
				str2fl(slice(list_doe3_location[28], 4, 20))
			};// R 值 (m²·K/W)
			std::vector<std::vector<prec>> Uwindow = {
				str2fl(slice(list_doe3_location[7], 4, 20)),
				str2fl(slice(list_doe3_location[18], 4, 20)),
				str2fl(slice(list_doe3_location[29], 4, 20))
			};// U 值 (W/m²·K)
			std::vector<std::vector<prec>> SHGC = {
				str2fl(slice(list_doe3_location[8], 4, 20)),
				str2fl(slice(list_doe3_location[19], 4, 20)),
				str2fl(slice(list_doe3_location[30], 4, 20))
			};// 太阳能热增益系数（SHGC，无量纲）
			std::vector<std::vector<prec>> HVAC = {
				str2fl(slice(list_doe3_location[9], 4, 20)),
				str2fl(slice(list_doe3_location[20], 4, 20)),
				str2fl(slice(list_doe3_location[31], 4, 20))
			}; // 空调系统型号（COOLSYS1 Chiller）
			std::vector<std::vector<prec>> HEAT = {
				str2fl(slice(list_doe3_location[10], 4, 20)),
				str2fl(slice(list_doe3_location[21], 4, 20)),
				str2fl(slice(list_doe3_location[32], 4, 20))
			};// 采暖系统型号（HEATSYS1 Boiler）
			std::vector<std::vector<prec>> COP = {
				str2fl(slice(list_doe3_location[11], 4, 20)),
				str2fl(slice(list_doe3_location[22], 4, 20)),
				str2fl(slice(list_doe3_location[33], 4, 20))
			};// 空调性能系数（COP，无量纲）
			std::vector<std::vector<prec>> EffHeat = {
				str2fl(slice(list_doe3_location[12], 4, 20)),
				str2fl(slice(list_doe3_location[23], 4, 20)),
				str2fl(slice(list_doe3_location[34], 4, 20))
			};// 采暖效率（%）
			std::vector<std::vector<prec>> FanFlow = {
				str2fl(slice(list_doe3_location[13], 4, 20)),
				str2fl(slice(list_doe3_location[24], 4, 20)),
				str2fl(slice(list_doe3_location[35], 4, 20))
			};// 风机最大风量 (m³/s)
			std::vector<std::vector<prec>> fElecPlugingSchL = {
				str2fl(slice(list_doe4_schedules[1], 6, 30)),
				str2fl(slice(list_doe4_schedules[2], 6, 30)),
				str2fl(slice(list_doe4_schedules[3], 6, 30))
			}; // “关键设备”（Critical Equipment）|  CRITICAL_EQUIP_SCH
			std::vector<std::vector<prec>> fLightSchL = {
				str2fl(slice(list_doe4_schedules[4], 6, 30)),
				str2fl(slice(list_doe4_schedules[5], 6, 30)),
				str2fl(slice(list_doe4_schedules[6], 6, 30))
			}; //  “关键照明”（Critical Lighting） |  CRITICAL_LIGHT_SCH
			std::vector<std::vector<prec>> fNumPeopleSchL = {
				str2fl(slice(list_doe4_schedules[7], 6, 30)),
				str2fl(slice(list_doe4_schedules[8], 6, 30)),
				str2fl(slice(list_doe4_schedules[9], 6, 30))
			}; //  “关键占用”（Critical Occupancy） |  CRITICAL_OCC_SCH
			std::vector<std::vector<prec>> TCoolSchL = {
				str2fl(slice(list_doe4_schedules[10], 6, 30)),
				str2fl(slice(list_doe4_schedules[11], 6, 30)),
				str2fl(slice(list_doe4_schedules[12], 6, 30))
			}; //  制冷设定温度（Cooling Setpoint）|  CRITICAL_CLGSETP_SCH
			std::vector<std::vector<prec>> THeatingSchL = {
				str2fl(slice(list_doe4_schedules[13], 6, 30)),
				str2fl(slice(list_doe4_schedules[14], 6, 30)),
				str2fl(slice(list_doe4_schedules[15], 6, 30))
			}; //  供暖设定温度（Heating Setpoint）|  CRITICAL_HTGSETP_SCH
			std::vector<std::vector<prec>> fGasSchL = {
				str2fl(slice(list_doe4_schedules[16], 6, 30)),
				str2fl(slice(list_doe4_schedules[17], 6, 30)),
				str2fl(slice(list_doe4_schedules[18], 6, 30))
			}; // 燃气设备（Gas Equipment）| Kitchen_Gas_Equip_SCH
			std::vector<std::vector<prec>> usageHotWaterSch = {
				str2fl(slice(list_doe4_schedules[19], 6, 30)),
				str2fl(slice(list_doe4_schedules[20], 6, 30)),
				str2fl(slice(list_doe4_schedules[21], 6, 30))
			}; // 建筑整体生活热水（热水供应）系统 | BLDG_SWH_SCH 即 “Building Service Water Heating Schedule”

			// Loop over eras and climate zones
			for (int iERA = 0; iERA < NUM_ERAS; ++iERA) {
				for (int iZONE = 0; iZONE < NUM_CLIMATE_ZONES; ++iZONE) {
					//cout << "j-------------------------------------" << endl;
					//cout << "i的值为" << i << endl;
					//cout << "j的值为" << j << endl;
					//cout << "k的值为" << k << endl;
					//cout << "glazing[j]的值为" << glazing[j] << endl;
					Building B(
						hCeiling_DOE[iERA],
						1,
						1,
						0.1,
						0.1,
						Infil_DOE[iERA],
						Vent_DOE[iERA] / 1000.0,
						glazing_DOE[iERA],
						Uwindow[iERA][iZONE],
						SHGC[iERA][iZONE],
						"AIR",
						COP[iERA][iZONE],
						(HVAC[iERA][iZONE] * 1000.0) / AreaFloor_DOE[iERA],
						EffHeat[iERA][iZONE],
						293.0
					);

					B.heat_cap = (HEAT[iERA][iZONE] * 1000.0) / AreaFloor_DOE[iERA];
					refDOE[iBLD][iERA][iZONE] = B;

					// Create wall and mass elements
					Element wallElement, massElement;
					DOEImporter::create_wall_and_mass_elements(
						TypeWall[iERA][iZONE],
						RvalWall[iERA][iZONE],
						wallElement,
						massElement,
						ConcreteMaterial,
						InsulationMaterial,
						GypsumMaterial,
						WoodMaterial,
						StuccoMaterial,
						CementmortarMaterial,
						LimemortarMaterial,
						LightconcreteMaterial,
						Concrete2Material,
						ThermalinsulationMaterial
					);

					// Create roof element
					Element roofElement = DOEImporter:: create_roof_element(
						TypeRoof[iERA][iZONE],
						RvalRoof[iERA][iZONE],
						InsulationMaterial,
						ThermalinsulationMaterial,
						CementmortarMaterial,
						LimemortarMaterial,
						LightconcreteMaterial,
						Concrete2Material
					);

					// Building energy model definition
					std::string bldtype = DataGlobalConstants::REF_BLDTYPE[iBLD];
					std::string builtera = DataGlobalConstants::REF_BUILTERA[iERA];
					std::string zonetype = DataGlobalConstants::REF_ZONETYPE[iZONE];

					BEMDef bemDef(B, massElement, wallElement, roofElement, bldtype, builtera);
					bemDef.zonetype = zonetype;
					refBEM[iBLD][iERA][iZONE] = bemDef;

					// Schedule definitions
					prec q_elecPlugin_max = Elec_DOE[iERA];
					prec q_light_max = Light_DOE[iERA];
					prec numPeoplePerSqMeter = OccupantFloor_DOE[iERA] / AreaFloor_DOE[iERA];
					//cout << "numPeoplePerSqMeter的值为" << numPeoplePerSqMeter << endl;
					prec q_gas_max = Gas_DOE[iERA];
					prec Ventilation = Vent_DOE[iERA] / 1000.0;
					prec usageHotWaterMax = SHW_DOE[iERA] / AreaFloor_DOE[iERA];

					SchDef schDef(
						loadFunc::flattenVector(fElecPlugingSchL),
						loadFunc::flattenVector(fGasSchL),
						loadFunc::flattenVector(fLightSchL),
						loadFunc::flattenVector(fNumPeopleSchL),
						loadFunc::flattenVector(TCoolSchL),
						loadFunc::flattenVector(THeatingSchL),
						q_elecPlugin_max,
						q_gas_max,
						q_light_max,
						numPeoplePerSqMeter,
						Ventilation,
						usageHotWaterMax,
						usageHotWaterSch[iERA],
						bldtype,
						builtera
					);
					schDef.zonetypeStr = zonetype;
					Schedule[iBLD][iERA][iZONE] = schDef;
				}
			}
		}

		// Store refBEM and Schedule in stateP.ManagerStimulation
		stateP.ManagerStimulation->refBEM = refBEM;
		stateP.ManagerStimulation->Schedule = Schedule;
	}


	void DOEImporter::create_wall_and_mass_elements(const std::string& wall_type, prec RvalWall,
		Element& wallElement, Element& massElement,
		const Material& ConcreteMaterial, const Material& InsulationMaterial,
		const Material& GypsumMaterial, const Material& WoodMaterial,
		const Material& StuccoMaterial, const Material& CementmortarMaterial,
		const Material& LimemortarMaterial, const Material& LightconcreteMaterial,
		const Material& Concrete2Material, const Material& ThermalinsulationMaterial)
	{
		if (wall_type == "MassWall") {
			prec Rbase = 0.271087;
			prec Rins = RvalWall - Rbase;
			prec D_ins = Rins * InsulationMaterial.condThermal;
			std::vector<prec> thickness;
			std::vector<Material> MaterialL;
			if (D_ins > 0.01) {
				thickness = { 0.0254, 0.0508, 0.0508, 0.0508, 0.0508, D_ins, 0.0127 };
				MaterialL = { StuccoMaterial, ConcreteMaterial, ConcreteMaterial, ConcreteMaterial,
							 ConcreteMaterial, InsulationMaterial, GypsumMaterial };
			}
			else {
				thickness = { 0.0254, 0.0508, 0.0508, 0.0508, 0.0508, 0.0127 };
				MaterialL = { StuccoMaterial, ConcreteMaterial, ConcreteMaterial, ConcreteMaterial,
							 ConcreteMaterial, GypsumMaterial };
			}
			wallElement = Element(0.08, 0.92, thickness, MaterialL, 0.0, 293.0, 0, "MassWall");
			massElement = create_mass_element(ConcreteMaterial, "MassFloor");
		}
		else if (wall_type == "MassWall-cn") {
			prec Rbase = 0.161139;
			prec Rins = RvalWall - Rbase;
			prec D_ins = Rins * ThermalinsulationMaterial.condThermal;
			std::vector<prec> thickness;
			std::vector<Material> MaterialL;
			if (D_ins > 0.01) {
				thickness = { 0.02, D_ins, 0.20, 0.02 };
				MaterialL = { CementmortarMaterial, ThermalinsulationMaterial, Concrete2Material, LimemortarMaterial };
			}
			else {
				thickness = { 0.02, 0.20, 0.02 };
				MaterialL = { CementmortarMaterial, Concrete2Material, LimemortarMaterial };
			}
			wallElement = Element(0.08, 0.92, thickness, MaterialL, 0.0, 293.0, 0, "MassWall-cn");
			massElement = create_mass_element(ConcreteMaterial, "MassFloor");
		}
		else if (wall_type == "WoodFrame") {
			prec Rbase = 0.170284091;
			prec Rins = RvalWall - Rbase;
			prec D_ins = Rins * InsulationMaterial.condThermal;
			std::vector<prec> thickness;
			std::vector<Material> MaterialL;
			if (D_ins > 0.01) {
				thickness = { 0.01, D_ins, 0.0127 };
				MaterialL = { WoodMaterial, InsulationMaterial, GypsumMaterial };
			}
			else {
				thickness = { 0.01, 0.0127 };
				MaterialL = { WoodMaterial, GypsumMaterial };
			}
			wallElement = Element(0.22, 0.92, thickness, MaterialL, 0.0, 293.0, 0, "WoodFrameWall");
			massElement = create_mass_element(WoodMaterial, "WoodFloor");
		}
		else if (wall_type == "SteelFrame") {
			prec Rbase = 0.271087;
			prec Rins = RvalWall - Rbase;
			prec D_ins = Rins * InsulationMaterial.condThermal;
			std::vector<prec> thickness;
			std::vector<Material> MaterialL;
			if (D_ins > 0.01) {
				thickness = { 0.0254, 0.0508, 0.0508, 0.0508, 0.0508, D_ins, 0.0127 };
				MaterialL = { StuccoMaterial, ConcreteMaterial, ConcreteMaterial, ConcreteMaterial,
							 ConcreteMaterial, InsulationMaterial, GypsumMaterial };
			}
			else {
				thickness = { 0.0254, 0.0508, 0.0508, 0.0508, 0.0508, 0.0127 };
				MaterialL = { StuccoMaterial, ConcreteMaterial, ConcreteMaterial, ConcreteMaterial,
							 ConcreteMaterial, GypsumMaterial };
			}
			wallElement = Element(0.15, 0.92, thickness, MaterialL, 0.0, 293.0, 0, "SteelFrame");
			massElement = create_mass_element(ConcreteMaterial, "MassFloor");
		}
		else if (wall_type == "MetalWall") {
			prec D_ins = max((RvalWall * InsulationMaterial.condThermal) / 2.0, 0.01);
			std::vector<prec> thickness = { D_ins, D_ins, 0.0127 };
			std::vector<Material> MaterialL = { InsulationMaterial, InsulationMaterial, GypsumMaterial };
			wallElement = Element(0.2, 0.9, thickness, MaterialL, 0.0, 293.0, 0, "MetalWall");
			massElement = create_mass_element(ConcreteMaterial, "MassFloor");
		}
		else {
			// Default case
			prec Rbase = 0.161139;
			prec Rins = RvalWall - Rbase;
			prec D_ins = Rins * ThermalinsulationMaterial.condThermal;
			std::vector<prec> thickness;
			std::vector<Material> MaterialL;
			if (D_ins > 0.01) {
				thickness = { 0.02, D_ins, 0.20, 0.02 };
				MaterialL = { CementmortarMaterial, ThermalinsulationMaterial, Concrete2Material, LimemortarMaterial };
			}
			else {
				thickness = { 0.02, 0.20, 0.02 };
				MaterialL = { CementmortarMaterial, Concrete2Material, LimemortarMaterial };
			}
			wallElement = Element(0.08, 0.92, thickness, MaterialL, 0.0, 293.0, 0, "MassWall-cn");
			massElement = create_mass_element(ConcreteMaterial, "MassFloor");
		}
	}

	Element DOEImporter::create_mass_element(const Material& material, const std::string& name)
	{
		prec alb = 0.2;
		prec emis = 0.9;
		std::vector<prec> thickness = { 0.05, 0.05 };
		std::vector<Material> materials = { material, material };
		Element massElement(alb, emis, thickness, materials, 0.0, 293.0, 1, name);
		return massElement;
	}

	Element DOEImporter::create_roof_element(const std::string& roof_type, prec RvalRoof,
		const Material& InsulationMaterial, const Material& ThermalinsulationMaterial,
		const Material& CementmortarMaterial, const Material& LimemortarMaterial,
		const Material& LightconcreteMaterial, const Material& Concrete2Material)
	{
		Element roofElement(0.0, 0.0, {}, {}, 0.0, 293.0, 1, "");
		if (roof_type == "IEAD") {
			prec D_ins = max(RvalRoof * InsulationMaterial.condThermal / 2.0, 0.01);
			std::vector<prec> thickness = { D_ins, D_ins };
			std::vector<Material> MaterialL = { InsulationMaterial, InsulationMaterial };
			roofElement = Element(0.2, 0.93, thickness, MaterialL, 0.0, 293.0, 1, "IEAD");
		}
		else if (roof_type == "Roof-cn") {
			prec Rbase = 0.278863;
			prec Rins = RvalRoof - Rbase;
			prec D_ins = max(Rins * ThermalinsulationMaterial.condThermal, 0.01);
			std::vector<prec> thickness;
			std::vector<Material> MaterialL;
			if (D_ins > 0.01) {
				thickness = { 0.04, D_ins, 0.02, 0.03, 0.15, 0.02 };
				MaterialL = { CementmortarMaterial, ThermalinsulationMaterial, CementmortarMaterial,
							 LightconcreteMaterial, Concrete2Material, LimemortarMaterial };
			}
			else {
				thickness = { 0.02, 0.02, 0.03, 0.15, 0.02 };
				MaterialL = { CementmortarMaterial, CementmortarMaterial, LightconcreteMaterial,
							 Concrete2Material, LimemortarMaterial };
			}
			roofElement = Element(0.2, 0.93, thickness, MaterialL, 0.0, 293.0, 1, "Roof-cn");
		}
		else if (roof_type == "Attic") {
			prec D_ins = max(RvalRoof * InsulationMaterial.condThermal / 2.0, 0.01);
			std::vector<prec> thickness = { D_ins, D_ins };
			std::vector<Material> MaterialL = { InsulationMaterial, InsulationMaterial };
			roofElement = Element(0.2, 0.9, thickness, MaterialL, 0.0, 293.0, 1, "Attic");
		}
		else if (roof_type == "MetalRoof") {
			prec D_ins = max(RvalRoof * InsulationMaterial.condThermal / 2.0, 0.01);
			std::vector<prec> thickness = { D_ins, D_ins };
			std::vector<Material> MaterialL = { InsulationMaterial, InsulationMaterial };
			roofElement = Element(0.2, 0.9, thickness, MaterialL, 0.0, 293.0, 1, "MetalRoof");
		}
		else {
			prec D_ins = max(RvalRoof * InsulationMaterial.condThermal / 2.0, 0.01);
			std::vector<prec> thickness = { D_ins, D_ins };
			std::vector<Material> MaterialL = { InsulationMaterial, InsulationMaterial };
			roofElement = Element(0.2, 0.9, thickness, MaterialL, 0.0, 293.0, 1, "MetalRoof");
		}
		return roofElement;
	}

	vector<vector<string>> DOEImporter::read_csv(const string& filename)
	{
		vector<vector<string>> data;
		ifstream file(filename);
		if (!file.is_open()) {
			// 处理错误
			cerr << "Error opening file: " << filename << endl;
			return data;
		}

		string line;
		while (getline(file, line)) {
			vector<string> row;
			size_t start = 0;
			size_t len = line.length();
			for (size_t i = 0; i < len; ++i) {
				if (line[i] == ',') {
					bool split = false;
					if (i > 0 && i < len - 1) {
						// 检查逗号前后是否都有非空格字符
						if (line[i - 1] != ' ' && line[i + 1] != ' ') {
							split = true;
						}
					}
					// 处理行首和行尾的逗号
					else if (i == 0 && len > 1 && line[i + 1] != ' ') {
						split = true;
					}
					else if (i == len - 1 && len > 1 && line[i - 1] != ' ') {
						split = true;
					}

					if (split) {
						// 提取当前单元格
						string cell = line.substr(start, i - start);
						row.push_back(cell);
						start = i + 1; // 更新起始位置
					}
				}
			}
			// 添加最后一个单元格
			if (start <= len) {
				string cell = line.substr(start, len - start);
				row.push_back(cell);
			}

			data.push_back(row);
		}
		file.close();
		return data;
	}

	void debugFunc::debug(PUWGState& stateP)
	{
		cout << "debug" << endl;
	}

	void debugFunc::printCudaDeviceAndMemory(const char* msg, size_t* free_mem_out, size_t* total_mem_out)
	{
		int device;
		cudaError_t err = cudaGetDevice(&device);
		if (err != cudaSuccess) {
			printf("cudaGetDevice failed: %s\n", cudaGetErrorString(err));
			if (free_mem_out) *free_mem_out = 0;
			if (total_mem_out) *total_mem_out = 0;
			return;
		}

		cudaDeviceProp prop;
		cudaGetDeviceProperties(&prop, device);
		if (msg) printf("%s\n", msg);
		printf("Current CUDA Device: %d, Name: %s\n", device, prop.name);

		size_t free_mem = 0, total_mem = 0;
		cudaError_t memerr = cudaMemGetInfo(&free_mem, &total_mem);
		if (memerr != cudaSuccess) {
			printf("cudaMemGetInfo failed: %s\n", cudaGetErrorString(memerr));
		}
		else {
			printf("GPU%d [%s]: Free %.2f MB / Total %.2f MB\n",
				device, prop.name, free_mem / 1024.0 / 1024.0, total_mem / 1024.0 / 1024.0);
		}
		if (free_mem_out) *free_mem_out = free_mem;
		if (total_mem_out) *total_mem_out = total_mem;
	}

}
