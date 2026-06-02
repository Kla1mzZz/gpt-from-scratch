#include "model.h"
#include "backend.h"
#include "tokenizer.h"

#include <iostream>
#include <vector>
#include <string>
#include <chrono>

// Функция для вывода справки
void print_help(const char* program_name) {
    std::cout << "Usage: " << program_name << " [options]\n\n"
              << "Options:\n"
              << "  --prompt <string>       Input text prompt for the model\n"
              << "  --max_tokens <int>      Number of tokens to generate (default: 50)\n"
              << "  --temperature <float>   Sampling temperature (default: 1.0)\n"
              << "  --weights <path>        Path to binary weights file (default: ../models/2_bpe/weights.bin)\n"
              << "  --vocab <path>          Path to vocabulary JSON file (default: ../models/2_bpe/vocab.json)\n"
              << "  --help                  Show this help message\n";
}

int main(int argc, char* argv[])
{
    std::string prompt = "";
    int tokens_to_generate = 50;
    float temperature = 1.0f;
    std::string weights_path = "../models/2_bpe/weights.bin";
    std::string vocab_path = "../models/2_bpe/vocab.json";

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];

        if (arg == "--help") {
            print_help(argv[0]);
            return 0;
        } else if (arg == "--prompt" && i + 1 < argc) {
            prompt = argv[++i];
        } else if (arg == "--max_tokens" && i + 1 < argc) {
            tokens_to_generate = std::stoi(argv[++i]);
        } else if (arg == "--temperature" && i + 1 < argc) {
            temperature = std::stof(argv[++i]);
        } else if (arg == "--weights" && i + 1 < argc) {
            weights_path = argv[++i];
        } else if (arg == "--vocab" && i + 1 < argc) {
            vocab_path = argv[++i];
        } else {
            std::cerr << "Unknown or invalid argument: " << arg << "\n";
            print_help(argv[0]);
            return -1;
        }
    }

    if (prompt.empty()) {
        std::cout << "Enter prompt: ";
        std::getline(std::cin, prompt);
        if (prompt.empty()) {
            std::cerr << "Error: Prompt cannot be empty.\n";
            return -1;
        }
    }

    Weights weights;
    Config config;
    std::cout << "[Loading] Loading weights from: " << weights_path << " ... " << std::flush;
    load_weights(weights_path.c_str(), &config, &weights);
    std::cout << "Done.\n";

    Tokenizer tokenizer;
    std::cout << "[Loading] Loading tokenizer from: " << vocab_path << " ... " << std::flush;
    if (!tokenizer.load(vocab_path))
    {
        std::cerr << "\n[Error] Failed to load tokenizer schema.\n";
        return -1;
    }
    std::cout << "Done.\n";

    std::vector<int> encoded = tokenizer.encode(prompt);
    std::cout << "\nEncoded token IDs: ";
    for (int id : encoded) {
        std::cout << id << " ";
    }
    std::cout << "\n";

    std::vector<int> out_tokens;
    std::cout << "Generating " << tokens_to_generate << " tokens (temp=" << temperature << ")..." << std::endl;

    auto start_time = std::chrono::high_resolution_clock::now();

    generate(encoded, tokens_to_generate, temperature, &weights, &config, out_tokens);

    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time).count();

    double duration_seconds = duration / 1000.0;
    double tokens_per_second = tokens_to_generate / duration_seconds;

    std::cout << "\n--- Generated Result ---" << std::endl;
    std::cout << tokenizer.decode(out_tokens) << std::endl;
    std::cout << "------------------------" << std::endl;

    std::cout << "Generation time: " << duration << " ms (" << duration_seconds << " seconds)" << std::endl;
    std::cout << "Performance:     " << tokens_per_second << " tokens/sec" << std::endl;

    return 0;
}