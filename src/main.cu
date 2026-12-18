#include "PUWGManager.h"
#include <stdexcept>

using namespace PUWGManager;

extern void copyParamsToCUDA(PUWGState& stateP);
extern void process_refBEM(PUWGState& stateP);
extern void process_refSCH(PUWGState& stateP);

extern void freeBEMData(PUWGState& stateP);
extern void freeSch(PUWGState& stateP);
extern void freeWeatherP(PUWGState& stateP);
extern void freeParams(PUWGState& stateP);
extern void import_epw(PUWGState& stateP);
extern void _simulation(PUWGState& stateP);
extern void _save_data(PUWGState& stateP);

static int run(int argc, char* argv[])
{
    if (argc != 2 || std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h") {
        std::cout << "Parallel Urban Weather Generator (PUWG)\nUsage: puwg <paths.json>\n";
        return argc == 2 ? 0 : 2;
    }
    int devices = 0;
    cudaError_t status = cudaGetDeviceCount(&devices);
    if (status != cudaSuccess || devices == 0)
        throw std::runtime_error(std::string("CUDA device unavailable: ") + cudaGetErrorString(status));
    PUWGManager::PUWGState stateP;

    stateP.ManagerTimer->print_step_begin("Parse args and load model");
    loadFunc::parseArgs(stateP, argc, argv);

    stateP.ManagerResult->dt_model_import = stateP.ManagerTimer->print_step_end("Parse args and load model");

    stateP.ManagerTimer->print_step_begin("Import DOE");
    DOEImporter::import_DOE(stateP);
    stateP.ManagerResult->dt_model_import = stateP.ManagerTimer->print_step_end("Import DOE");

    stateP.ManagerTimer->print_step_begin("Process refBEM");
    process_refBEM(stateP);
    process_refSCH(stateP);
    stateP.ManagerResult->dt_model_import = stateP.ManagerTimer->print_step_end("Process refBEM");

    stateP.ManagerTimer->print_step_begin("Read Parameters");
    loadFunc::read_global_parameters(stateP.ManagerStimulation->global_params_path, *stateP.ManagerStimulation);
    loadFunc::read_pixel_parameters(stateP.ManagerStimulation->pixel_params_path, *stateP.ManagerStimulation);

    loadFunc::read_traffic_data(stateP.ManagerStimulation->path_Config_Traffic, stateP.ManagerStimulation->traffic_L, stateP.ManagerStimulation->n_pixel, 24 * 3 );

    size_t free_mem_before = 0, total_mem_before = 0;
    debugFunc::printCudaDeviceAndMemory("[Before CUDA allocations]", &free_mem_before, &total_mem_before);

    copyParamsToCUDA(stateP);
    stateP.ManagerResult->dt_model_import = stateP.ManagerTimer->print_step_end("Read Parameters");

    stateP.ManagerTimer->print_step_begin("Import EPW");
    import_epw(stateP);
    stateP.ManagerResult->dt_model_import = stateP.ManagerTimer->print_step_end("Import EPW");

    stateP.ManagerTimer->print_step_begin("Simulation");
    _simulation(stateP);
    stateP.ManagerResult->dt_model_import = stateP.ManagerTimer->print_step_end("Simulation");

    stateP.ManagerTimer->print_step_begin("Save");
    _save_data(stateP);

    stateP.ManagerResult->dt_model_import = stateP.ManagerTimer->print_step_end("Save");

    size_t free_mem_after = 0, total_mem_after = 0;
    debugFunc::printCudaDeviceAndMemory("[After CUDA allocations]", &free_mem_after, &total_mem_after);
    prec used_mb = (static_cast<double>(free_mem_before) - free_mem_after) / 1024.0 / 1024.0;
    stateP.ManagerStimulation->used_mb = used_mb;
    printf("Change in used GPU memory: %.2f MiB\n", used_mb);

    stateP.ManagerTimer->print_step_begin("Free");
    freeBEMData(stateP);
    freeSch(stateP);
    freeWeatherP(stateP);
    freeParams(stateP);

    stateP.ManagerResult->dt_model_import = stateP.ManagerTimer->print_step_end("Free");

    stateP.clear_state();

    return 0;
}

int main(int argc, char* argv[])
{
    try { return run(argc, argv); }
    catch (const std::exception& e) {
        std::cerr << "PUWG: " << e.what() << std::endl;
        return 1;
    }
}
