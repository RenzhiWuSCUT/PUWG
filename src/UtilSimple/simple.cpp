#pragma once

#include "simple.h"


std::vector<std::string> slice(const std::vector<std::string>& v, int m, int n)
{
	if (m >= n || m < 0 || n > static_cast<int>(v.size())) {
		return {};
	}
	return std::vector<std::string>(v.begin() + m, v.begin() + n);
}

std::vector<prec> slice(const std::vector<prec>& v, int m, int n)
{
	if (m >= n || m < 0 || n > static_cast<int>(v.size())) {
		return {};
	}
	return std::vector<prec>(v.begin() + m, v.begin() + n);
}

std::vector<prec> str2fl(const vector<string>& x)
{
	vector<prec> fl_lst;
	for (const auto& s : x) {
		string s_copy = s;
		// Remove commas
		s_copy.erase(remove(s_copy.begin(), s_copy.end(), ','), s_copy.end());
		// Handle empty strings
		if (s_copy.empty()) {
			fl_lst.push_back(numeric_limits<prec>::quiet_NaN());
			continue;
		}
		try {
			prec val = stod(s_copy);
			fl_lst.push_back(val);
		}
		catch (const invalid_argument& e) {
			// Handle invalid input
			fl_lst.push_back(numeric_limits<prec>::quiet_NaN());
		}
	}
	return fl_lst;
}

std::vector<int> padTo10(const std::vector<int>& elements, int pad_size /*= 10*/)
{
	std::vector<int> padded = elements;
	if (padded.size() < pad_size) {
		padded.resize(pad_size, 0);
	}
	return padded;
}

std::vector<prec> padTo10(const std::vector<prec>& elements, int pad_size /*= 10*/)
{
	std::vector<prec> padded = elements;
	if (padded.size() < pad_size) {
		padded.resize(pad_size, 0.0f);
	}
	return padded;
}

std::vector<std::string> parse_csv_line(const std::string& line)
{
	std::vector<std::string> result;
	std::string cell;
	bool in_quotes = false;
	for (char c : line) {
		if (c == '"') {
			in_quotes = !in_quotes;
		}
		else if (c == ',' && !in_quotes) {
			result.push_back(cell);
			cell.clear();
		}
		else {
			cell += c;
		}
	}
	result.push_back(cell);
	return result;
}

std::string trim(const std::string& s)
{
	size_t start = s.find_first_not_of(" \t\r\n");
	size_t end = s.find_last_not_of(" \t\r\n");
	if (start == std::string::npos || end == std::string::npos)
		return "";
	return s.substr(start, end - start + 1);
}

std::string removeQuotes(const std::string& s)
{
	std::string result = s;
	result.erase(std::remove(result.begin(), result.end(), '\''), result.end());
	result.erase(std::remove(result.begin(), result.end(), '\"'), result.end());
	return result;
}

std::string toLower(const std::string& s)
{
	std::string result = s;
	std::transform(result.begin(), result.end(), result.begin(),
		[](unsigned char c) { return std::tolower(c); });
	return result;
}

std::string simple::int2string_setw(int i_input, int num_set_w)
{
	stringstream ss;
	ss << setw(num_set_w) << (i_input) << setfill('0');
	string str_input = ss.str();
	return str_input;
}

std::string simple::int2string(int i_input)
{
	stringstream ss;
	ss << i_input;
	string str_input = ss.str();
	return str_input;
}


std::string simple::double2string(prec i_input)
{
	stringstream ss;
	ss << i_input;
	string str_input = ss.str();
	return str_input;
}


bool simple::createDirectory(const std::string folder)
{
	std::string folder_builder;
	std::string sub;
	sub.reserve(folder.size());
	for (auto it = folder.begin(); it != folder.end(); ++it) {
		//cout << *(folder.end()-1) << endl;
		const char c = *it;
		sub.push_back(c);
		if (c == PATH_DELIMITER || it == folder.end() - 1) {
			folder_builder.append(sub);
			if (0 != ::_access(folder_builder.c_str(), 0)) {
				// this folder not exist
				if (0 != ::_mkdir(folder_builder.c_str())) {
					// create failed
					return false;
				}
			}
			sub.clear();
		}
	}
	return true;
}


// 2023-01-12 Added by Renzhi Wu in College Station.
std::string simple::charToUTF8(char* unicode)
{
	unsigned int x;
	std::stringstream ss;
	ss << std::hex << unicode;
	ss >> x;
	int  cp = static_cast<int>(x);

	std::string result;

	// based on description from http://en.wikipedia.org/wiki/UTF-8
	if (cp <= 0x7f) {
		result.resize(1);
		result[0] = static_cast<char>(cp);
	}

	// 2021-12-01 Added by M.C. Located in Wuhan. In order to Support GBK2312 Chinese.
	else if ((cp >= 0x2E80 && cp <= 0xA4CF) || (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0xFE30 && cp <= 0xFE4F) || (cp >= 0xFF00 && cp <= 0xFFEF) || (cp >= 0x2160 && cp <= 0x2169)) {
		wchar_t src[2] = L"";
		char dest[5] = "";
		src[0] = static_cast<wchar_t>(cp);
		std::string curLocale = setlocale(LC_ALL, NULL);
		setlocale(LC_ALL, "chs");
		wcstombs_s(NULL, dest, 5, src, 2);
		result = dest;
		setlocale(LC_ALL, curLocale.c_str());
	}
	else if (cp <= 0x7FF) {
		result.resize(2);
		result[1] = static_cast<char>(0x80 | (0x3f & cp));
		result[0] = static_cast<char>(0xC0 | (0x1f & (cp >> 6)));
	}

	else if (cp <= 0xFFFF) {
		result.resize(3);
		result[2] = static_cast<char>(0x80 | (0x3f & cp));
		result[1] = static_cast<char>(0x80 | (0x3f & (cp >> 6)));
		result[0] = static_cast<char>(0xE0 | (0xf & (cp >> 12)));
	}
	else if (cp <= 0x10FFFF) {
		result.resize(4);
		result[3] = static_cast<char>(0x80 | (0x3f & cp));
		result[2] = static_cast<char>(0x80 | (0x3f & (cp >> 6)));
		result[1] = static_cast<char>(0x80 | (0x3f & (cp >> 12)));
		result[0] = static_cast<char>(0xF0 | (0x7 & (cp >> 18)));
	}


	return result;
}

void simple::convertUnicode2UTF8_for_stringWrittenByJsoncpp(std::string& str)
{
	//【Purpose】:用于正确导入中文信息，所用版本的Jsoncpp导入中文字符变成是“\u605e”的unicode形式，需要进一步转化为中文字符；
	std::string temp;
	for (int i = 0; i < str.size(); i++) {
		if (str[i] == '\\' && str[i + 1] == 'u') {
			char unicode[4];
			unicode[0] = str[i + 2];
			unicode[1] = str[i + 3];
			unicode[2] = str[i + 4];
			unicode[3] = str[i + 5];
			i += 5;
			string  c = simple::charToUTF8(unicode);
			temp += c;
		}
		else {
			temp += str[i];
		}
	}
	str = temp;
}

std::string simple::currentDateTime()
{
	time_t     now = time(0);
	struct tm  tstruct;
	char       buf[80];
	tstruct = *localtime(&now);
	strftime(buf, sizeof(buf), "%Y%m%d-%H%M%S", &tstruct);
	return buf;
}

std::string simple::currentDate()
{
	time_t     now = time(0);
	struct tm  tstruct;
	char       buf[80];
	tstruct = *localtime(&now);
	strftime(buf, sizeof(buf), "%Y%m%d", &tstruct);
	return buf;
}

std::string& simple::replace_all(string& str, const string& old_value, const string& new_value)
{
	while (true) {
		string::size_type   pos(0);
		if ((pos = str.find(old_value)) != string::npos)
			str.replace(pos, old_value.length(), new_value);
		else   break;
	}
	return   str;
}

void simple::printVectorAsPythonList( std::vector<prec>& vec)
{
	std::cout << "[";
	for (size_t i = 0; i < vec.size(); ++i) {
		std::cout << vec[i];
		if (i != vec.size() - 1) {
			std::cout << ", ";
		}
	}
	std::cout << "]";
}
