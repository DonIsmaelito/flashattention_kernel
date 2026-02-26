// Origin: adapted from Lab 3 helper.h (string packing utilities reused for config/address setup).
#ifndef HELPER_H
#define HELPER_H

#include <cassert>
#include <sstream>
#include <string>
#include <vector>

#include <nvhls_int.h>

// Split input string by delimiter
inline std::vector<std::string> split(std::string s, std::string delimiter) {
  size_t pos_start = 0, pos_end, delim_len = delimiter.length();
  std::string token;
  std::vector<std::string> res;

  while ((pos_end = s.find(delimiter, pos_start)) != std::string::npos) {
    token = s.substr(pos_start, pos_end - pos_start);
    pos_start = pos_end + delim_len;
    res.push_back(token);
  }

  res.push_back(s.substr(pos_start));
  return res;
}

template <int num_bytes>
// Pack hex bytes into word
NVUINTW(8 * num_bytes) set_bytes(std::string str) {
  std::vector<std::string> str_list = split(str, "_");
  NVUINT8 bytes[num_bytes];

  assert(str_list.size() == static_cast<size_t>(num_bytes));
  for (int i = 0; i < num_bytes; i++) {
    std::istringstream converter(str_list[i]);
    unsigned int value;
    converter >> std::hex >> value;
    bytes[num_bytes - i - 1] = value;
  }

  NVUINTW(8 * num_bytes) tmp;
  for (int i = 0; i < num_bytes; i++) {
    tmp.set_slc(8 * i, bytes[i]);
  }
  return tmp;
}

#endif
