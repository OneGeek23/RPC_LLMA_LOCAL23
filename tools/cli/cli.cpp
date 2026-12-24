#include "arg.h"
#include "common.h"
#include "log.h"

#include "cli-context.h"

// --- ДОБАВЛЕНО ДЛЯ PRE-FLIGHT ПРОВЕРКИ ---
#include "ggml-backend.h"
#include <vector>
#include <iostream>
#include <iomanip>

#include <signal.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

bool preflight_memory_check(common_params & params) {
    ggml_backend_load_all();
    
    size_t n_devices = ggml_backend_dev_count();
    if (n_devices == 0) return false;
    if (n_devices > 128) n_devices = 128;

    std::cout << "\n[Pre-flight] Проверка доступной памяти устройств...\n";
    std::cout << "------------------------------------------------------------------\n";
    
    int total_offload_layers = 0;
    const double approx_layer_size_mb = 500.0; 

    for (size_t i = 0; i < n_devices; i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        size_t free_mem = 0, total_mem = 0;
        
        ggml_backend_dev_memory(dev, &free_mem, &total_mem);
        double free_mb = free_mem / 1024.0 / 1024.0;
        
        std::string name = ggml_backend_dev_name(dev);
        bool is_rpc = name.find("RPC") != std::string::npos;
        bool is_gpu = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU;
        
        double usable_mb = 0.0;
        
        // --- НОВЫЙ БЕЗОПАСНЫЙ ЛИМИТ: 2 ГБ на Android ---
        if (is_rpc) {
            double capped_free_mb = 2000.0; // Жестко 2 ГБ
            double overhead_mb = 200.0;     // 200 МБ на систему
            usable_mb = capped_free_mb - overhead_mb;
        } else if (is_gpu) {
            double reserve_mb = 2000.0; 
            usable_mb = free_mb > reserve_mb ? free_mb - reserve_mb : 0;
        } else {
            double reserve_mb = 4000.0; 
            usable_mb = free_mb > reserve_mb ? free_mb - reserve_mb : 0;
        }
        
        int layers_fit = (int)(usable_mb / approx_layer_size_mb);
        
        std::cout << "  - " << name 
                  << " | Свободно: " << (int)free_mb << " MB";
        if (is_rpc) std::cout << " | Лимит: 2000 MB";
        else if (is_gpu) std::cout << " | Резерв: 2000 MB";
        else std::cout << " | Резерв: 4000 MB";
        std::cout << " | Влезает слоев: ~" << layers_fit << "\n";

        // Записываем количество слоев как вес
        if (is_rpc || is_gpu) {
            params.tensor_split[i] = (float)layers_fit;
            total_offload_layers += layers_fit;
        } else {
            params.tensor_split[i] = 0.0f; 
        }
    }

    std::cout << "------------------------------------------------------------------\n";
    std::cout << "Всего можно выгрузить на GPU/RPC слоев: ~" << total_offload_layers << "\n";

    const int required_layers = 80; 
    if (total_offload_layers < required_layers) {
        std::cout << "⚠️ ВНИМАНИЕ: Не все слои помещаются в GPU/RPC. Остальные возьмет на себя CPU ПК.\n";
    }

    std::cout << "✅ Автоматическое распределение слоев...\n";
    
    // Жестко задаем, сколько слоев выгружать на GPU/RPC
    params.n_gpu_layers = std::min(total_offload_layers, required_layers);
    
    for (size_t i = n_devices; i < 128; i++) {
        params.tensor_split[i] = 0.0f;
    }
    
    return true;
}

#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__)) || defined (_WIN32)
static void signal_handler(int) {
    if (cli_context::interrupted().load()) {
        fprintf(stdout, "\033[0m\n");
        fflush(stdout);
        std::exit(130);
    }
    cli_context::interrupted().store(true);
}
#endif

int llama_cli(int argc, char ** argv);

int llama_cli(int argc, char ** argv) {
    common_params params;

    params.verbosity = LOG_LEVEL_ERROR;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_CLI)) {
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    // --- ЗАПУСК НАШЕЙ ПРОВЕРКИ ---
    // Если первый элемент массива равен 0.0f, значит пользователь не задал --tensor-split
    if (params.tensor_split[0] == 0.0f) {
        if (!preflight_memory_check(params)) {
            return 1; // Выходим, если памяти не хватило
        }
    }
    // -----------------------------

#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
    struct sigaction sigint_action;
    sigint_action.sa_handler = signal_handler;
    sigemptyset (&sigint_action.sa_mask);
    sigint_action.sa_flags = 0;
    sigaction(SIGINT, &sigint_action, NULL);
    sigaction(SIGTERM, &sigint_action, NULL);
#elif defined (_WIN32)
    auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
        return (ctrl_type == CTRL_C_EVENT) ? (signal_handler(SIGINT), true) : false;
    };
    SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif

    cli_context ctx_cli(params);

    if (!ctx_cli.init()) {
        return 1;
    }

    return ctx_cli.run();
}