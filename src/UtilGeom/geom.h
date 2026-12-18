
#pragma once
#include "UtilData/DataGlobalConstants.hh"
#include <vector>
#include <string>
#include <iostream>
#include <fstream>
#include "UtilSimple/simple.h"
using namespace std;
using namespace PUWGManager;
// Structure definitions
struct Material {
	prec condThermal;
	prec cVolume;
	std::string name;

	Material(prec condThermal, prec cVolume, const std::string& name)
		: condThermal(condThermal), cVolume(cVolume), name(name) {}
};

struct SchDefT {
	float_24_3 fElecPlugingSchL;
	float_24_3 fGasSchL;
	float_24_3 fLightSchL;
	float_24_3 fNumPeopleSchL;
	float_24_3 TCoolSchL;
	float_24_3 THeatingSchL;
	float_24_3 usageHotWaterSchL;

	prec q_elecPlugin_max;
	prec q_gas_max;
	prec q_light_max;
	prec numPeoplePerSqMeter;
	prec Ventilation;
	prec usageHotWaterMax;

	int bldtypeStr;
	int builteraStr;
	int zonetypeStr;
};

struct P_refBEM {
	int typeBld_idx;
	prec frac;
	prec buildings_energy_elecMult;
	prec buildings_energy_otherMult;
	int bldPopPerSqM;
	prec fl_area;
	prec Q_ElecCool;
	int eraBuilt_idx;
	int BLD_building_idx;
	int Element_mass_idx;
	int Element_wall_idx;
	int Element_roof_idx;
	prec q_light_perfloor;
	prec q_elecPluging_perfloor;
	prec q_gas_perfloor;
	prec numPeoplePerSqMeter;
	prec q_sen_people_perfloor;
	prec fluxHotWater_perfloor;
	prec T_wallex;
	prec T_wallin;
	prec T_roofex;
	prec T_roofin;
	// P_refBEM() = default;
};

struct Building {
	prec heightFloor;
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
	std::string condtype;

	prec coefPerformanceCooling;
	prec Q_cooling_capacity_rated;
	prec efftiveHeat;
	prec T_inner_init;
	prec indoor_temp;
	prec cop_adj;

	// Additional properties
	prec indoor_hum;
	prec heat_cap;
	prec canyon_fraction;
	prec T_cool_set_day;
	prec T_cool_set_night;
	prec T_heat_set_day;
	prec T_heat_set_night;
	prec msys;
	prec q_cool_consump_perfloor;
	int nFloor;
	int condtype_idx;
	prec q_lat_waste;
	prec fluxMass;
	prec fluxRoof;
	prec fluxWall;
	prec q_cool_consump;
	prec q_sen_waste;
	prec indoorRhum;
	prec q_gas_perfloor;
	Building() = default;
	Building(prec floor_height, prec int_heat_night, prec int_heat_day, prec int_heat_frad,
		prec int_heat_flat, prec infil, prec vent, prec glazing_ratio, prec u_value, prec shgc,
		const std::string& condtype, prec cop, prec coolcap, prec heateff, prec initial_temp);
};

struct MaterialP {
	prec condThermal;
	prec cVolume;
	// Remove std::string for device code
	// Material() = default;
};

struct ElementP {
	prec albedo;
	prec emissivity;
	prec layer_thicknessL[DataGlobalConstants::MAX_LAYERS];
	int material_indices[DataGlobalConstants::MAX_LAYERS];
	prec veg_frac;
	prec T_init;
	int flag_horizontal;
	int n_materials;
	int name_idx;
	prec layerThermalCondL[DataGlobalConstants::MAX_LAYERS];
	prec layerVolHeatL[DataGlobalConstants::MAX_LAYERS];
	prec layerTempL[DataGlobalConstants::MAX_LAYERS];
	// Additional variables initialized to zero
	prec waterThickness = 0.0;
	prec Lhorizon = 0.0;
	prec q_sen_srf = 0.0;
	prec K_receive = 0.0;
	prec q_lat_srf = 0.0;
	prec K_abs = 0.0;
	prec H_conv = 0.0;
	prec T_gnd_C = 0.0;
	prec T_int = 0.0;
	prec q_ext_srf = 0.0;
	prec q_sen_veg2air = 0.0;
	prec q_lat_veg2air = 0.0;
	// Element() = default;
};

struct BuildingP {
	prec heightFloor;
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
	int condtype_idx;
	prec coefPerformanceCooling;
	prec Q_cooling_capacity_rated;
	prec efftiveHeat;
	prec T_inner_init;
	prec nFloor;
	prec q_gas_perfloor;
	// Additional properties initialized to zero
	prec indoor_temp = 0.0;
	prec cop_adj = 0.0;
	prec indoor_hum = 0.0;
	prec heat_cap = 0.0;
	prec canyon_fraction = 0.0;
	prec T_cool_set_day = 0.0;
	prec T_cool_set_night = 0.0;
	prec T_heat_set_day = 0.0;
	prec T_heat_set_night = 0.0;
	prec msys = 0.0;
	prec q_cool_consump_perfloor = 0.0;
	prec q_heat_consump_perfloor = 0.0;
	prec q_lat_waste = 0.0;
	prec fluxMass = 0.0;
	prec fluxRoof = 0.0;
	prec fluxWall = 0.0;
	prec q_cool_consump = 0.0;
	prec q_heat_consump = 0.0;
	//prec q_cool_consump_perfloor = 0.0;
	prec q_sen_waste = 0.0;
	prec indoorRhum = 0.0;
	// Building() = default;
};

struct Element {
	prec albedo;
	prec emissivity;
	std::vector<prec> layer_thicknessL;
	std::vector<int> material_indices;
	std::vector<Material> materialL;
	prec veg_frac;
	prec T_init;
	int flag_horizontal;
	int n_materials;
	int name_idx;
	std::string name;
	std::vector<prec> layerThermalCondL;
	std::vector<prec> layerVolHeatL;
	std::vector<prec> layerTempL;

	// Additional variables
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

	// 构造函数声明
	Element(prec albedo, prec emissivity, const std::vector<prec>& layer_thicknessL,
		const std::vector<Material>& materialL, prec vegcoverage, prec t_init,
		int flag_horizontal, const std::string& name);

	// **Implement the default constructor**
	Element() = default;

};

struct SchDef {
	std::vector<prec> fElecPlugingSchL;
	std::vector<prec> fGasSchL;
	std::vector<prec> fLightSchL;
	std::vector<prec> fNumPeopleSchL;
	std::vector<prec> TCoolSchL;
	std::vector<prec> THeatingSchL;
	prec q_elecPlugin_max;
	prec q_gas_max;
	prec q_light_max;
	prec numPeoplePerSqMeter;
	prec Ventilation;
	prec usageHotWaterMax;
	std::vector<prec> usageHotWaterSchL;
	std::string bldtypeStr;
	std::string builteraStr;
	std::string zonetypeStr;
	int zonetype; // 新增成员

	SchDef() = default;

	SchDef(const std::vector<prec>& fElecPlugingSch,
		const std::vector<prec>& fGasSch,
		const std::vector<prec>& fLightSch,
		const std::vector<prec>& numPeopleSch,
		const std::vector<prec>& TCoolSch,
		const std::vector<prec>& THeatingSch,
		prec q_elec_max,
		prec q_gas_max,
		prec q_light_max,
		prec numPeoplePerSqMeter,
		prec Ventilation,
		prec usageHotWaterMax,
		const std::vector<prec>& usageHotWaterSch,
		const std::string& bldtype,
		const std::string& builtera)
		: fElecPlugingSchL(fElecPlugingSch),
		fGasSchL(fGasSch),
		fLightSchL(fLightSch),
		fNumPeopleSchL(numPeopleSch),
		TCoolSchL(TCoolSch),
		THeatingSchL(THeatingSch),
		q_elecPlugin_max(q_elec_max),
		q_gas_max(q_gas_max),
		q_light_max(q_light_max),
		numPeoplePerSqMeter(numPeoplePerSqMeter),
		Ventilation(Ventilation),
		usageHotWaterMax(usageHotWaterMax),
		usageHotWaterSchL(usageHotWaterSch),
		bldtypeStr(bldtype),
		builteraStr(builtera),
		zonetypeStr(""), // 根据需要初始化
		zonetype(-1)      // 根据需要初始化
	{}
};


struct BEMDef {
	Building BLD_building;
	Element Element_mass;
	Element Element_wall;
	Element Element_roof;
	std::string typeBld;
	std::string eraBuilt;
	std::string zonetype;

	// Additional properties
	prec q_light_perfloor;
	prec q_elecPluging_perfloor;
	prec q_gas_perfloor;
	prec numPeoplePerSqMeter;
	prec eraBuilt_idx;
	prec typeBld_idx;
	prec q_sen_people_perfloor;
	prec fluxHotWater_perfloor;

	BEMDef() = default;

	BEMDef(const Building& BLD_building, const Element& Element_mass,
		const Element& Element_wall, const Element& Element_roof,
		const std::string& typeBld, const std::string& eraBuilt);
};
