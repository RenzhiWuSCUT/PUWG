#pragma once
#include "UtilData/DataGlobalConstants.hh"
#include <iostream> // cin, cout
#include <string>
#include <vector>
#include <sstream> // ostringstream,istringstream,stringstream
#include <io.h>
#include <direct.h>
#include <iomanip>
#include <assert.h>
#include <math.h>
#include <tuple>
#include <functional>
#define PATH_DELIMITER '\\'
#include <algorithm>
#include <cctype>
#include <string>
using namespace std;

// Implement the slice function for vector<string>
vector<string> slice(const vector<string>& v, int m, int n);

// Implement the slice function for vector<prec>
vector<prec> slice(const vector<prec>& v, int m, int n);


vector<prec> str2fl(const vector<string>& x);
// Function to pad a vector to a fixed size with zeros
std::vector<int> padTo10(const std::vector<int>& elements, int pad_size = 10);

std::vector<prec> padTo10(const std::vector<prec>& elements, int pad_size = 10);

// 定义 float_24_3 结构体
struct float_24_3 {
    prec data[3][24];
};

// Function to parse a CSV line
std::vector<std::string> parse_csv_line(const std::string& line);

// Generic hash function for std::tuple
namespace std {
	template <typename T>
	inline void hash_combine(std::size_t& seed, const T& v) {
		std::hash<T> hasher;
		seed ^= hasher(v) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
	}

	template <typename Tuple, size_t Index = std::tuple_size<Tuple>::value - 1>
	struct TupleHashHelper {
		static void apply(size_t& seed, const Tuple& tuple) {
			TupleHashHelper<Tuple, Index - 1>::apply(seed, tuple);
			hash_combine(seed, std::get<Index>(tuple));
		}
	};

	template <typename Tuple>
	struct TupleHashHelper<Tuple, 0> {
		static void apply(size_t& seed, const Tuple& tuple) {
			hash_combine(seed, std::get<0>(tuple));
		}
	};

	template <typename... T>
	struct hash<std::tuple<T...>> {
		size_t operator()(const std::tuple<T...>& tuple) const {
			size_t seed = 0;
			TupleHashHelper<std::tuple<T...>>::apply(seed, tuple);
			return seed;
		}
	};
}

// Custom hash function for std::tuple<int>
struct TupleHash_int {
	std::size_t operator()(const std::tuple<int>& key) const {
		return std::hash<int>()(std::get<0>(key));
	}
};

// Hash combine utility
inline void hash_combine(std::size_t& seed) {}

template <typename T, typename... Rest>
inline void hash_combine(std::size_t& seed, const T& v, Rest... rest) {
	std::hash<T> hasher;
	seed ^= hasher(v) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
	hash_combine(seed, rest...);
}

// Define MAX_MATERIALS_PER_ELEMENT as per your requirement
constexpr int MAX_MATERIALS_PER_ELEMENT = 10;

// Helper function to trim leading and trailing whitespace
std::string trim(const std::string& s);

// Helper function to remove quotes from a string
std::string removeQuotes(const std::string& s);

// Helper function to convert string to lowercase
std::string toLower(const std::string& s);


class simple
{
public:

	static string int2string_setw(int i_input,int num_set_w);

	static string int2string(int i_input);

	static string double2string(prec i_input);

	static bool createDirectory(const std::string folder);

	static string charToUTF8(char* unicode);
	static void convertUnicode2UTF8_for_stringWrittenByJsoncpp(std::string& path_obj);
	static string currentDateTime();
	static string currentDate();


	template<typename T>
	static void coutHead(T* arr,int size_arr,int print_count,std::string token ) {
		for (int num = 0; num < size_arr; num = num + 1)
		{
			if (num < print_count) {
				cout << token + "的序号为" << num << endl;
				auto element = arr[num];
				cout << token + "的元素值为" << &element << endl;
			}
			else
				break;
		}
	};

	template <typename T>
	static void multiple_Array2D(T** arr, prec factor, int nrows, int ncols) {
		for (int iRow = 0; iRow < nrows; ++iRow)
		{
			for (int iCol = 0; iCol < ncols; ++iCol)
			{
				arr[iRow][iCol] *= factor;
			}
		}
	};

	template <typename T>
	static void add_Array2D(T** arr_new, T** arr1, T** arr2, int nrows, int ncols) {

		for (int iRow = 0; iRow < nrows; ++iRow)
		{
			for (int iCol = 0; iCol < ncols; ++iCol)
			{
				arr_new[iRow][iCol] = arr1[iRow][iCol] + arr2[iRow][iCol];
			}
		}
	};

	template <typename T>
	static void minus_Array2D(T** arr_new, T** arr1, T** arr2, int nrows, int ncols) {

		for (int iRow = 0; iRow < nrows; ++iRow)
		{
			for (int iCol = 0; iCol < ncols; ++iCol)
			{
				arr_new[iRow][iCol] = arr1[iRow][iCol] - arr2[iRow][iCol];
			}
		}
	};

	template<class out_type, class in_value>
	static out_type convert(const in_value& t)
	{
		stringstream stream;
		out_type result;        //这里存储转换结果

		stream << t;            //向流中传值
		stream >> result;       //向result中写入值
		return result;
	}

	static string& replace_all(string& str, const   string& old_value, const   string& new_value);

	template <typename T>
	static T** malloc_Array2D(int nrows, int ncols)
	{
		T** arr = NULL;
		arr = (T**)malloc(nrows * sizeof(T*));
		arr[0] = (T*)malloc(nrows * ncols * sizeof(T));
		for (int i = 1;i < nrows;i++)   arr[i] = arr[i - 1] + ncols;
		return arr;
	}

	template <typename T>
	static T** malloc_Array2D_zeros(int nrows, int ncols) {
		T** arr = NULL;
		arr = (T**)malloc(nrows * sizeof(T*));
		arr[0] = (T*)malloc(nrows * ncols * sizeof(T));
		memset(arr[0], 0, nrows * ncols * sizeof(T));
		for (int i = 1;i < nrows;i++)   arr[i] = arr[i - 1] + ncols;
		return arr;
	};

	template <typename T>
	static T** malloc_Array2D_copy(int nrows, int ncols, T** arr_to_copy) {
		T** arr = NULL;
		arr = (T**)malloc(nrows * sizeof(T*));
		arr[0] = (T*)malloc(nrows * ncols * sizeof(T));
		memcpy(arr[0], arr_to_copy[0], nrows * ncols * sizeof(T));
		for (int i = 1;i < nrows;i++)   arr[i] = arr[i - 1] + ncols;
		return arr;
	};

	template <typename T>
	static bool includeQ(T* L,int num, T val) {
		for (int i = 0; i < num; ++i)
		{
			if (L[i] == val) return true;
		}
		return false;
	}

	template <typename T>
	static void copy_Array2D(T** arr_new, int nrows, int ncols, T** arr_to_copy) {
		memcpy(arr_new[0], arr_to_copy[0], nrows * ncols * sizeof(T));
	};

	template <typename T>
	static T*** malloc_Array3D_zeros(int x, int y, int z) {
		T*** the_array = new T * *[x];
		for (int i(0); i < x; i++)
		{
			the_array[i] = new T * [y];

			for (int j(0); j < y; j++)
			{
				the_array[i][j] = new T[z];

				for (int k(0); k < z; k++)
				{
					the_array[i][j][k] = 0.;
				}
			}
		}
		return the_array;
	};

	template <typename T>
	static void free_Array3D(T*** the_array, int x, int y, int z) {
		for (int i = 0; i < x; i++)
		{
			for (int j = 0; j < y; j++)
			{
				delete[] the_array[i][j];
			}
			delete[] the_array[i];
		}
		delete[] the_array;
	};




	template <typename T>
	static void zeros2D(T** arr,int nrows, int ncols) {
		memset(arr[0], 0, nrows * ncols * sizeof(T));
		//for (int iRow = 0; iRow < nrows; ++iRow)
		//	for (int iCol = 0; iCol < ncols; ++iCol)
		//		arr[iRow][iCol] = 0.0;
	};

	template <typename T>
	static T** malloc_Array2D_full(int nrows, int ncols,T val) {
		T** arr = NULL;
		arr = (T**)malloc(nrows * sizeof(T*));
		arr[0] = (T*)malloc(nrows * ncols * sizeof(T));
		for (int i = 1;i < nrows;i++)   arr[i] = arr[i - 1] + ncols;
		for (int iRow = 0; iRow < nrows; ++iRow)
		{
			for (int iCol = 0; iCol < ncols; ++iCol)
			{
				arr[iRow][iCol] = val;
			}
		}
		return arr;
	};

	template <typename T>
	static T** malloc_Array2D_identify(int nrows, int ncols) {
		//【Purpose】:malloc_Array2D_zeros
		T** arr = NULL;
		arr = (T**)malloc(nrows * sizeof(T*));
		arr[0] = (T*)malloc(nrows * ncols * sizeof(T));
		memset(arr[0], 0, nrows * ncols * sizeof(T));
		for (int i = 1;i < nrows;i++)   arr[i] = arr[i - 1] + ncols;
		//【Purpose】:identify
		for (int iRow = 0; iRow < nrows; ++iRow)
		{
			for (int iCol = 0; iCol < ncols; ++iCol) {
				if (iCol == iRow) arr[iRow][iCol] = 1.0;
			}
		}
		return arr;
	};

	template <typename T>
	static void free_Array2D(T*** arr)
	{
		if (arr != nullptr && *arr != nullptr){
			if ((*arr)[0] != nullptr) {
				free((*arr)[0]);
				(*arr)[0] = nullptr;
			}
			free(*arr);
			*arr = nullptr;
		}
	}
# define free_Array2D(arr) free_Array2D((void***)(&(arr)))

	template <typename T>
	static void Array2D_set_zero(T** arr, int nrows, int ncols) {
		memset(arr[0], 0, nrows * ncols * sizeof(T));
	};

	template <typename T>
	static T* malloc_Array1D(int nrows)
	{
		T* arr = NULL;
		arr = (T*)malloc(nrows * sizeof(T));
		return arr;
	}

	template <typename T>
	static T* malloc_Array1D_zeros(int nrows) {
		T* arr = NULL;
		arr = (T*)malloc(nrows * sizeof(T));
		memset(arr, 0, nrows * sizeof(T));
		return arr;
	};

	template <typename T>
	static T* malloc_Array1D_full(int nrows,T val ) {
		T* arr = NULL;
		arr = (T*)malloc(nrows * sizeof(T));
		for (int i = 0; i < nrows; ++i) arr[i] = val;
		return arr;
	};

	template <typename T>
	static void free_Array1D(T** arr)
	{
		if (arr != nullptr && *arr != nullptr){
			free(*arr);
			*arr = nullptr;
		}
	}
# define free_Array1D(arr) free_Array1D((void**)(&(arr)))

	template <typename T>
	static void delete_Array1D(T** arr)
	{
		if (arr != nullptr && *arr != nullptr) {
			delete[] (*arr);
			*arr = nullptr;
		}
	}
# define delete_Array1D(arr) delete_Array1D((void**)(&(arr)))

	template <typename T>
	static int count_element(T* arr,T num,int cntEle)
	{
		int cnt = 0;
		for (int i = 0; i < cntEle; ++i)
		{
			if (arr[i] - num < 0.001) cnt += 1;
		}
		return cnt;
	}

	template <typename T>
	static T comp(const void* a, const void* b)//用来做比较的函数。
	{
		return *(T*)a - *(T*)b;
	}

	template <typename T>
	static bool find_target_int_vector(T* ullvec,int n, int target)
	{
		for (int i = 0; i < n; ++i)
		{
			if (fabs(ullvec[i]- target)<0.001)
			{
				return true;
			}
		}
		return false;

	};

	template <typename T>
	static int find_target_in_vector(vector<T> vec,  T target)
	{
		int index = 0;
		for(auto &elem: vec) //对于s中的每个字符，&表引用，可被赋值
		{
		    if (target <= elem) return index;
			index++;
		}
		return -1;
	};


	std::string MakeUPPERCase(std::string const& InputString)
	{


		std::string ResultString(InputString);

		for (std::string::size_type i = 0, e = (InputString).length(); i < e; ++i) {
			int const curCharVal = int(InputString[i]);
			if ((97 <= curCharVal && curCharVal <= 122) || (224 <= curCharVal && curCharVal <= 255)) { // lowercase ASCII nd accented characters
				ResultString[i] = char(curCharVal - 32);
			}
		}

		return ResultString;
	}

	static int getJD(int month, int day)
	{

		int numOfDays[12] = { 0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334 };
		return numOfDays[month - 1] + day;
	};

	static int getHOY(int month, int day, int hour_f0)
	{
		int day_of_year = getJD(month, day);
		int hour_of_year = (day_of_year - 1) * 24 + hour_f0 + 1;
		return hour_of_year;
	}


	static int getDesignHour(int designDay, int designHour)
	{
		int hour_of_year = (designDay - 1) * 24 + designHour;
		return hour_of_year;
	}



	static string decodeUnicode(string theString);


	// 辅助函数：以 Python 列表格式打印 std::vector<prec>
	static void printVectorAsPythonList( std::vector<prec>& vec);
};
