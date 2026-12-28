/*
Copyright 2026 Haihao Lu, Zedong Peng, Jinwen Yang

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

// Minimal JSON reader: enough for UnitCommitment.jl instance files. Keeps object key order.
#pragma once
#include <charconv>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace json {

struct Value {
  enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
  double num = 0;  // also holds booleans
  std::string str;
  std::vector<Value> arr;
  std::vector<std::pair<std::string, Value>> obj;

  const Value* find(std::string_view key) const {
    for (auto& kv : obj)
      if (kv.first == key) return kv.second.kind == Null ? nullptr : &kv.second;
    return nullptr;
  }
  const Value& at(std::string_view key) const {
    if (auto* v = find(key)) return *v;
    throw std::runtime_error("missing field: " + std::string(key));
  }
};

class Parser {
 public:
  explicit Parser(std::string_view s) : p_(s.data()), end_(s.data() + s.size()) {}
  Value parse() {
    Value v = value();
    ws();
    if (p_ != end_) fail("trailing characters");
    return v;
  }

 private:
  const char *p_, *end_;
  [[noreturn]] void fail(const char* m) const { throw std::runtime_error(std::string("JSON: ") + m); }
  void ws() {
    while (p_ < end_ && (*p_ == ' ' || *p_ == '\n' || *p_ == '\t' || *p_ == '\r')) ++p_;
  }
  char peek() {
    ws();
    if (p_ >= end_) fail("unexpected end");
    return *p_;
  }
  void expect(char c) {
    if (peek() != c) fail("unexpected character");
    ++p_;
  }
  bool lit(std::string_view s) {
    if (size_t(end_ - p_) >= s.size() && std::string_view(p_, s.size()) == s) { p_ += s.size(); return true; }
    return false;
  }
  std::string string() {
    expect('"');
    std::string out;
    while (true) {
      if (p_ >= end_) fail("unterminated string");
      char c = *p_++;
      if (c == '"') return out;
      if (c != '\\') { out += c; continue; }
      if (p_ >= end_) fail("bad escape");
      char e = *p_++;
      switch (e) {
        case 'n': out += '\n'; break;
        case 't': out += '\t'; break;
        case 'r': out += '\r'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'u': out += '?'; p_ += (end_ - p_ >= 4) ? 4 : 0; break;
        default: out += e;
      }
    }
  }
  Value value() {
    Value v;
    char c = peek();
    if (c == '{') {
      v.kind = Value::Object;
      ++p_;
      if (peek() == '}') { ++p_; return v; }
      while (true) {
        peek();
        std::string k = string();
        expect(':');
        v.obj.emplace_back(std::move(k), value());
        if (peek() == ',') { ++p_; continue; }
        expect('}');
        return v;
      }
    }
    if (c == '[') {
      v.kind = Value::Array;
      ++p_;
      if (peek() == ']') { ++p_; return v; }
      while (true) {
        v.arr.push_back(value());
        if (peek() == ',') { ++p_; continue; }
        expect(']');
        return v;
      }
    }
    if (c == '"') { v.kind = Value::String; v.str = string(); return v; }
    if (lit("true")) { v.kind = Value::Bool; v.num = 1; return v; }
    if (lit("false")) { v.kind = Value::Bool; return v; }
    if (lit("null")) return v;
    v.kind = Value::Number;
    auto r = std::from_chars(p_, end_, v.num);
    if (r.ec != std::errc()) fail("bad number");
    p_ = r.ptr;
    return v;
  }
};

}  // namespace json
