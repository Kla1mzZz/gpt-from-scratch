#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include "include/json.hpp"

using ordered_json = nlohmann::ordered_json;

struct BpeMerge
{
    std::string pair_first;
    std::string pair_second;
    std::string new_token;
};

class Tokenizer
{
public:
    std::unordered_map<std::string, int> token_to_id;
    std::unordered_map<int, std::string> id_to_token;
    std::vector<BpeMerge> merges;

    Tokenizer() = default;

    bool load(const std::string &path);
    std::vector<int> encode(const std::string &text);
    std::string decode(const std::vector<int> &ids);
};