#pragma once

#include "UtilData/DataGlobalConstants.hh"
#include <math.h>

using namespace std;
using namespace PUWGManager::DataGlobalConstants;

#ifndef minT
#define minT(x, y)	((x) < (y) ? (x) : (y))
#endif
#ifndef maxT
#define	maxT(x, y)	((x) > (y) ? (x) : (y))
#endif

class psychrometric
{
public:

	static prec hum_from_rhum_temp(prec rh, prec T, prec P)
	{
		// ASHRAE饱和蒸汽压计算的常数
		const prec C8 = -5.8002206e3;
		const prec C9 = 1.3914993;
		const prec C10 = -4.8640239e-2;
		const prec C11 = 4.1764768e-5;
		const prec C12 = -1.4452093e-8;
		const prec C13 = 6.5459673;

		// 将温度从摄氏度转换为开尔文
		prec Tk = T + 273.15;

		// 计算饱和蒸汽压（Pa）使用ASHRAE公式
		prec PWS =exp(C8 / Tk + C9 + C10 * Tk + C11 *pow(Tk, 2) + C12 *pow(Tk, 3) + C13 *log(Tk));

		// 计算实际蒸汽压（Pa）
		prec PW = (rh / 100.0) * PWS;

		// 计算比湿度（kg/kg）
		prec q = 0.62198 * PW / (P - PW);

		return q;
	}

	//【Purpose】:用干球温度和比湿计算焓
	static prec  PsyHFnTdbW(prec TDB, prec dW)
	{
		return 1.00484e3 * TDB + maxT(dW, 1.0e-5) * (2.50094e6 + 1.85895e3 * TDB);
	}

	//【Purpose】:用表压，干球温度和比湿计算空气密度
	static prec PsyRhoAirFnPbTdbW(prec pb, prec tdb, prec dw) {
		return pb / (287.0 * (tdb + KelvinConv) * (1.0 + 1.6077687 * maxT(dw, 1.0e-5)));
	}

	//【Purpose】:用表压和空气温度计算空气热容
	static prec PsyCpAirFnWTdb(prec dw, prec T) {
		prec dwSave = -100.;
		prec Tsave = -100.;
		prec cpaSave = -100.;
		if (Tsave == T && dwSave == dw) return cpaSave;
		prec w = maxT(dw, 1.0e-5);
		prec cpa = (PsyHFnTdbW(T + 0.1, w) - PsyHFnTdbW(T, w)) * 10.0;
		return cpaSave;
	}


	static prec PsyHfgAirFnWTdb(prec w, prec T) {
		prec Temperature = maxT(T, 0.0);
		return (2500940.0 + 1858.95 * Temperature) - (4180.0 * Temperature);
	}

	//【Purpose】:用温度计算饱和气压
	static prec PsyPsatFnTemp_raw(prec T) {
		prec Tkel = T + KelvinConv;
		prec Pascal;
		prec C1,C2,C3,C4,C5,C6,C7;
		prec C8, C9, C10, C11, C12, C13;
		if (Tkel < 173.15) Pascal = 0.0017;
		else if (Tkel < KelvinConv)
		{
			C1 = -5674.5359;
			C2 = 6.3925247;
			C3 = -0.9677843e-2;
			C4 = 0.62215701e-6;
			C5 = 0.20747825e-8;
			C6 = -0.9484024e-12;
			C7 = 4.1635019;
			Pascal = exp(C1 / Tkel + C2 + Tkel * (C3 + Tkel * (C4 + Tkel * (C5 + C6 * Tkel))) + C7 * log(Tkel));
		}
		else if (Tkel < 473.15) {
			C8 = -5800.2206;
			C9 = 1.3914993;
			C10 = -0.048640239;
			C11 = 0.41764768e-4;
			C12 = -0.14452093e-7;
			C13 = 6.5459673;
			Pascal = exp(C8 / Tkel + C9 + Tkel * (C10 + Tkel * (C11 + Tkel * C12)) + C13 * log(Tkel));
		}
		else {
			Pascal = 1555000.0;
		}
		return Pascal;
	}

	//【Purpose】:用温度计算饱和气压
	static prec PsyPsatFnTemp(prec T) {
		prec Tdb_tag_r = T;
		return PsyPsatFnTemp_raw(Tdb_tag_r);
	}

	//【Purpose】:用干球温度和相对湿度计算饱和气压
	static prec EFnTdbRh(prec tdb, prec rh)
	{
		//【Purpose】:VapourPressure
		//formula by ITS-90 formulations for vapor pressure, frostpoint temperature, dewpoint temperature, and enhancement factors in the range 100 to +100 c, Thunder Scientific Corporation, Albuquerque, NM, Bob Hardy
		prec   TaK = tdb + KelvinConv;
		prec TS90coefficients[8] = {
			-2.8365744e3,
			-6.028076559e3,
			1.954263612 * 10,
			 -2.737830188e-2,
			1.6261698e-5,
			 7.0229056e-10,
			-1.8680009e-13,
			2.7150305
		};
		prec e_s = TS90coefficients[7] * log(TaK);
		for (int i = 0; i < 7; ++i)
		{
			e_s += TS90coefficients[i] * pow(TaK, (i - 2));
		}
		prec e = exp(e_s);  // in Pa
		e = (e * 0.01 * rh) / 100; // convert to hPa
		return e;
	}

	//【Purpose】:用干球温度和相对湿度计算饱和水蒸气密度
	static prec PsyRhovFnTdbRh(prec Tdb, prec RH) {
		return (PsyPsatFnTemp(Tdb) * RH) / (461.52 * (Tdb + KelvinConv));
	}

	static prec PsyRhovFnTdbWPb(prec Tdb, prec dW, prec PB) {
		prec W = maxT(dW, 1.0e-5);
		return W * PB / (461.52 * (Tdb + KelvinConv) * (W + 0.62198));
	}

	//【Purpose】:通过露点温度,和表压计算湿度比OutHumRat
	static prec PsyWFnTdpPb(prec TDP, prec PB) {
		prec PDEW = PsyPsatFnTemp(TDP);
		prec W = PDEW * 0.62198 / (PB - PDEW);
		if (W < 0.0) return 1.0e-5;
		else return W;
	}

	//【Purpose】:通过干球温度,相对湿度和表压计算湿度比OutHumRat！
	static prec PsyWFnTdbRhPb(prec TDB, prec RH, prec PB) {
		prec PDEW = RH * PsyPsatFnTemp(TDB);
		prec W = PDEW * 0.62198 / maxT(PB - PDEW, 1000.0);
		if (W < 0.0)  return 1.0e-5;
		else return W;
	}

	//【Purpose】:通过干球温度,湿球温度和表压计算湿度比OutHumRat
	static prec PsyWFnTdbTwbPb(prec TDB, prec TWBin, prec PB) {
		prec TWB = TWBin;
		if (TWB > TDB) TWB = TDB;
		prec PWET = PsyPsatFnTemp(TWB);
		prec WET = 0.62198 * PWET / (PB - PWET);
		prec W = ((2501.0 - 2.381 * TWB) * WET - (TDB - TWB)) / (2501.0 + 1.805 * TDB - 4.186 * TWB);
		if (W < 0.0) return PsyWFnTdbRhPb(TDB, 0.0001, PB);
		else return W;
	}

	//【Purpose】:用表压，干球温度和相对湿度计算湿球温度
	static prec TwbFnPbTdbRH( prec Tdb, prec rh_percent, prec pb_Pa)
	{
		prec a = 17.269;
		prec b = 35.86;
		prec temp1 = Tdb - KelvinConv;
		prec temp2 = Tdb - b;
		prec temp3, temp4, dew_pt, deltap, t_wet;
		prec vp, vp_sat;
		prec delta = 0., deltad=0.;
		prec eps = 0.;
		prec pb_hPa = pb_Pa / 100.;

		//【Purpose】】:vp_sat,vp
		if (abs(a * temp1 / temp2) > 5e1 || abs(temp2) <= eps)
		{
			vp = pb_Pa;
			if (rh_percent > eps)  vp_sat = vp / rh_percent;
			else vp_sat = vp;
		}
		else {
			vp_sat = minT(pb_Pa, 610.78 * exp(a * temp1 / temp2));
			vp = minT(vp_sat, rh_percent * vp_sat);
		}
		if (vp <= 1e-15) vp = 0.;

		//【Purpose】】:dew point
		if (abs(vp) > eps && rh_percent > eps) temp3 = log(vp / (rh_percent * 610.78));
		else temp3 = 0.;

		if (abs(temp3 - a) > eps) dew_pt = maxT(Tdb, (temp3 * b - KelvinConv * a) / (temp3 - a));
		else dew_pt = Tdb;

		//【Purpose】】:t_wet
		if (abs(temp2) > eps) delta = 4.099e6 * vp_sat / (temp2 * temp2);
		temp4 = dew_pt - b;
		if (abs(temp4) > eps) deltad = 4.099e6 * vp / (temp4 * temp4);
		else  deltad = 0.;
		deltap = (delta + deltad) * 5e-1;
		t_wet = Tdb - ((vp_sat - vp) / (deltap + 6.6 * pb_hPa));
		return t_wet;

	}


	//【Purpose】:用水平红外辐照度和湿球温度计算天空温度！
	static prec calTempSky(prec infH) {
		return   pow(((infH) / (0.95 * 5.667 * pow(10, (-8)))), (0.25)) - 273;
	}


	//【Purpose】:用干球温度和湿球温度计算天空温度
	static prec TskyFnTdbEsky(prec tdb, prec twb) {
		prec TDewK = minT(tdb, twb) + KelvinConv;
		prec esky = (0.787 + 0.764 * log((TDewK) / KelvinConv));
		return (tdb + KelvinConv) * sqrt(sqrt(esky)) - KelvinConv;
	}


	//【Purpose】:用干球温度和云量计算天空温度
	static prec Tsky4KFnTdbEsky(prec tdb, prec rh,prec N) {

		//【Purpose】:水蒸气压
		prec e = EFnTdbRh(tdb, rh);

		//【Purpose】:Tsky
		// formula by Man - ENvironment heat EXchange model(MENEX_2005)
		prec Tsky = pow((KelvinConv + tdb), 4) * (0.82 - 0.25 * pow(10 ,(-0.094 * 0.75 * e))) * (
			1 + 0.22 *pow ((N / 10) ,2.75));
		return Tsky;
	}


	static prec calTempGnd(prec ta, prec n)
	{
		// # formula from: Assessment of bioclimatic differentiation of Poland. Based on the human heat balance, Geographia Polonica, Matzarakis, Blazejczyk, 2007

		if (n <= 0.0) n = 0.0;
		prec n100 = n * 10;
		prec tground_new;

		if ((n100 <= 0.0) || (n100 >= 80.0))
		{
			tground_new = ta;
		}
		else if ((n100 < 80.0) && (ta >= 0.0))
		{
			tground_new = 1.25 * ta;
		}
		else //  (n100 < 80) && (tground < 0)
		{
			tground_new = 0.9 * ta;
		}

		return tground_new;

	};


	static void LAIFnTrans(prec trans,prec& LAI)
	{
		//return log(trans) / -0.75;
		if (trans > 0.1) LAI = log((-0.1 + trans) / 0.7) / (-0.75);

		//return log((-0.1 + trans) / 0.7) / (-0.75); // 	//sigmaf = 0.9 - 0.7 * exp(-0.75 * this->LAI);
	}

	static prec TinFnTout(prec ta_out)
	{
		//【Purpose】:Nguyen, J.L., J. Schwartz and D.W. Dockery,
		//【Purpose】:NThe relationship between indoor and outdoor temperature, apparent temperature, relative humidity, and absolute humidity. Indoor Air, 2014. 24(1): p. 103-112.
		prec ta_in;
		if (ta_out <= 12.7)  ta_in = 18.9 + 0.04 * ta_out;
		else  ta_in = 19.408 + (ta_out - 12.7) * 0.41;
		return ta_in;
	}


	static prec splineStand(prec alt)
	{
		int altInt = (int)alt;
		prec weightAreaProjection_meanAz[91] = { 0.388330928207152, 0.38975466248954016, 0.39096314447059094, 0.3919591114632818, 0.39274530078058884, 0.3933244497354897, 0.3936992956409622, 0.39387257580998253, 0.3938470275555285, 0.39362538819057746, 0.3932103950281061, 0.39260478538109217, 0.3918112965625125, 0.3908326658853442, 0.389671630662565, 0.388330928207152, 0.3868132958320819, 0.38512147085033216, 0.3832581905748805, 0.3812261923187035, 0.37902821339477843, 0.37666699111608265, 0.3741452627955936, 0.3714657657462881, 0.36863123728114333, 0.3656444147131372, 0.36250803535524573, 0.35922483652044723, 0.35579755552171827, 0.35222892967203623, 0.34852169628437873, 0.34468061188225096, 0.3407185098312744, 0.3366502427075985, 0.33249066308737335, 0.32825462354674817, 0.32395697666187323, 0.3196125750088979, 0.31523627116397185, 0.3108429177032447, 0.30644736720286625, 0.30206447223898664, 0.29770908538775503, 0.29339605922532147, 0.28914024632783564, 0.28495649927144673, 0.2808551890640116, 0.276828760440211, 0.2728651765664328, 0.2689524006090646, 0.26507839573449443, 0.2612311251091096, 0.2573985518992978, 0.25356863927144685, 0.24972935039194427, 0.24586864842717795, 0.24197449654353545, 0.2380348579074045, 0.23403769568517271, 0.2299709730432275, 0.22582265314795702, 0.2215845026618299, 0.21726350223163923, 0.2128704360002602, 0.20841608811056656, 0.20391124270543312, 0.1993666839277344, 0.19479319592034489, 0.1902015628261389, 0.18560256878799092, 0.18100699794877573, 0.17642563445136758, 0.17186926243864112, 0.16734866605347054, 0.1628746294387306, 0.15845793673729594, 0.15410937209204045, 0.1498397196458393, 0.1456597635415666, 0.14158028792209681, 0.1376120769303045, 0.1337659147090643, 0.13005258540125067, 0.12648287314973797, 0.12306756209740062, 0.11981743638711324, 0.11674328016175044, 0.11385587756418647, 0.11116601273729586, 0.10868446982395313, 0.10642203296703302 };
		return weightAreaProjection_meanAz[altInt];
	}


};
