
#pragma once
#include "geom.h"


// 构造函数定义（修改为 prec）
Building::Building(prec floor_height, prec int_heat_night, prec int_heat_day, prec int_heat_frad,
	prec int_heat_flat, prec infil, prec vent, prec glazing_ratio, prec u_value, prec shgc,
	const std::string& condtype, prec cop, prec coolcap, prec heateff, prec initial_temp)
	: heightFloor(floor_height),
	q_heating_inner(int_heat_night),
	q_heating_inner_night_perfloor(int_heat_night),
	q_heating_inner_day_perfloor(int_heat_day),
	ratio_Q_rad2inner(int_heat_frad),
	ratio_Q_lat2inner(int_heat_flat),
	Infiltration(infil),
	Ventilation(vent),
	ratioGlaze(glazing_ratio),
	U_value(u_value),
	SHGC(shgc),
	condtype(condtype),
	coefPerformanceCooling(cop),
	Q_cooling_capacity_rated(coolcap), // W/m2
	efftiveHeat(heateff),
	T_inner_init(initial_temp),
	indoor_temp(initial_temp),
	cop_adj(cop),
	indoor_hum(0.012f), // 使用 f 后缀保持一致性
	heat_cap(999.0f),
	canyon_fraction(1.0f),
	T_cool_set_day(297.0f),
	T_cool_set_night(297.0f),
	T_heat_set_day(293.0f),
	T_heat_set_night(293.0f),
	msys(coolcap / 1004.0f / (std::min(T_cool_set_day, T_cool_set_night) - 14.0f - 273.15f)),
	q_cool_consump_perfloor(0.0f),
	nFloor(0),
	q_lat_waste(0.0f),
	fluxMass(0.0f),
	fluxRoof(0.0f),
	fluxWall(0.0f),
	q_cool_consump(0.0f),
	q_sen_waste(0.0f),
	indoorRhum(0.0f),
	q_gas_perfloor(0.0f)
{
};

// 构造函数实现
// 构造函数实现
Element::Element(prec albedo, prec emissivity, const std::vector<prec>& layer_thicknessL,
    const std::vector<Material>& materialL, prec vegcoverage, prec t_init,
    int flag_horizontal, const std::string& name)
    : albedo(albedo),
    emissivity(emissivity),
    layer_thicknessL(layer_thicknessL),
    materialL(materialL),
    veg_frac(vegcoverage),
    T_init(t_init),
    flag_horizontal(flag_horizontal),
    name(name),
    n_materials(static_cast<int>(materialL.size())),
    waterThickness(0.0f),
    Lhorizon(0.0f),
    q_sen_srf(0.0f),
    K_receive(0.0f),
    q_lat_srf(0.0f),
    K_abs(0.0f),
    H_conv(0.0f),
    T_gnd_C(293.0f),
    T_int(293.0f),
    q_ext_srf(0.0f)
{
    // 初始化 layerThermalCondL 和 layerVolHeatL
    layerThermalCondL.reserve(materialL.size());
    layerVolHeatL.reserve(materialL.size());
    layerTempL.reserve(layer_thicknessL.size());

    for (const auto& material : materialL) {
        layerThermalCondL.push_back(material.condThermal);
        layerVolHeatL.push_back(material.cVolume);
    }

    // 初始化 layerTempL 为 t_init
    layerTempL.assign(layer_thicknessL.size(), t_init);

    // 初始化 material_indices（如果需要）
    material_indices.resize(materialL.size(), 0); // 假设初始索引为0

}

BEMDef::BEMDef(const Building& BLD_building, const Element& Element_mass,
	const Element& Element_wall, const Element& Element_roof,
	const std::string& typeBld, const std::string& eraBuilt)
	: BLD_building(BLD_building),
	Element_mass(Element_mass),
	Element_wall(Element_wall),
	Element_roof(Element_roof),
	typeBld(typeBld),
	eraBuilt(eraBuilt),
	q_light_perfloor(0.0),
	q_elecPluging_perfloor(0.0),
	q_gas_perfloor(0.0),
	numPeoplePerSqMeter(0.0),
	q_sen_people_perfloor(0.0),
	fluxHotWater_perfloor(0.0)
{
}
