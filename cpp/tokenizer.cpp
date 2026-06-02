#include "tokenizer.h"
#include <fstream>
#include <iostream>

bool Tokenizer::load(const std::string &path)
{
    std::ifstream file(path);
    if (!file.is_open())
    {
        std::cerr << "[Tokenizer Error] Failed to open file: " << path << std::endl;
        return false;
    }

    ordered_json data;
    try
    {
        file >> data;
    }
    catch (const ordered_json::parse_error &e)
    {
        std::cerr << "[Tokenizer Error] JSON parse error: " << e.what() << std::endl;
        return false;
    }
    file.close();

    if (data.contains("vocab"))
    {
        for (auto &el : data["vocab"].items())
        {
            int id = std::stoi(el.key());
            std::string token = el.value();

            id_to_token[id] = token;
            token_to_id[token] = id;
        }
    }

    if (data.contains("merges"))
    {
        for (auto &el : data["merges"].items())
        {
            std::string pair_str = el.key();
            std::string new_token = el.value();

            size_t delimiter_pos = pair_str.find('|');
            if (delimiter_pos != std::string::npos)
            {
                BpeMerge merge;
                merge.pair_first = pair_str.substr(0, delimiter_pos);
                merge.pair_second = pair_str.substr(delimiter_pos + 1);
                merge.new_token = new_token;

                merges.push_back(merge);
            }
        }
    }

    std::cout << "[Tokenizer] Successfully loaded vocab: " << token_to_id.size()
              << ", Merges: " << merges.size() << std::endl;
    return true;
}

std::vector<std::string> bpe_merge_tokens(const std::vector<std::string> &tokens, const BpeMerge &merge)
{
    std::vector<std::string> result;
    size_t i = 0;
    while (i < tokens.size())
    {
        if (i < tokens.size() - 1 && tokens[i] == merge.pair_first && tokens[i + 1] == merge.pair_second)
        {
            result.push_back(merge.new_token);
            i += 2;
        }
        else
        {
            result.push_back(tokens[i]);
            i += 1;
        }
    }
    return result;
}

std::vector<int> Tokenizer::encode(const std::string &text)
{
    std::vector<std::string> current_tokens;
    for (char c : text)
    {
        current_tokens.push_back(std::string(1, c));
    }

    for (const auto &merge : merges)
    {
        current_tokens = bpe_merge_tokens(current_tokens, merge);
    }

    std::vector<int> ids;
    for (const auto &token : current_tokens)
    {
        auto it = token_to_id.find(token);
        if (it != token_to_id.end())
        {
            ids.push_back(it->second);
        }
        else
        {
            ids.push_back(0);
        }
    }

    return ids;
}

std::string Tokenizer::decode(const std::vector<int> &ids)
{
    std::string result = "";
    for (int id : ids)
    {
        auto it = id_to_token.find(id);
        if (it != id_to_token.end())
        {
            result += it->second;
        }
        else
        {
            result += "???";
        }
    }
    return result;
}