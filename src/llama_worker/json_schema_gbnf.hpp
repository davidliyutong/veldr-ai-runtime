#pragma once

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace veldr {

// Self-contained JSON Schema -> GBNF grammar compiler for llama_sampler_init_grammar.
// Supports object (properties, required, additionalProperties), array (items, min/maxItems),
// string, integer, number, boolean, null, enum, const, anyOf, oneOf, and local #/ $ref.
class JsonSchemaGbnfCompiler {
public:
    explicit JsonSchemaGbnfCompiler(const nlohmann::json & root_schema) : root_schema_(root_schema) {}

    std::string compile() {
        if (!root_schema_.is_object()) {
            throw std::runtime_error("jsonSchema must be an object");
        }
        const std::string expr = visit(root_schema_, "root");
        add_rule("root", expr);

        std::ostringstream out;
        // Emit base JSON primitives used by generated rules.
        out << "ws ::= [ \\t\\n\\r]*\n";
        out << "json-string ::= \"\\\"\" ([^\"\\\\\\x7F\\x00-\\x1F] | \"\\\\\" ([\"\\\\bfnrt/] | \"u\" [0-9a-fA-F]{4}))* \"\\\"\" ws\n";
        out << "json-integer ::= (\"-\"? ([0-9] | [1-9] [0-9]{0,15})) ws\n";
        out << "json-number ::= (\"-\"? ([0-9] | [1-9] [0-9]{0,15})) (\".\" [0-9]+)? ([eE] [+-]? [0-9]+)? ws\n";
        out << "json-boolean ::= (\"true\" | \"false\") ws\n";
        out << "json-null ::= \"null\" ws\n";
        out << "json-value ::= json-object | json-array | json-string | json-number | json-boolean | json-null\n";
        out << "json-array ::= \"[\" ws (json-value (\",\" ws json-value)*)? \"]\" ws\n";
        out << "json-kv ::= json-string \":\" ws json-value\n";
        out << "json-object ::= \"{\" ws (json-kv (\",\" ws json-kv)*)? \"}\" ws\n";

        for (const auto & [name, body] : rules_) {
            out << name << " ::= " << body << "\n";
        }
        return out.str();
    }

private:
    static std::string gbnf_literal(const std::string & s) {
        std::string out;
        out.reserve(s.size() + 4);
        out.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
                case '\\': out += "\\\\"; break;
                case '"':  out += "\\\""; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20 || c == 0x7F) {
                        char hex[8];
                        std::snprintf(hex, sizeof(hex), "\\x%02X", c);
                        out += hex;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
                    break;
            }
        }
        out.push_back('"');
        return out;
    }

    static std::string json_literal_rule(const nlohmann::json & v) {
        return gbnf_literal(v.dump()) + " ws";
    }

    std::string next_rule_name(const std::string & hint) {
        std::string clean;
        for (unsigned char c : hint) {
            if (std::isalnum(c)) {
                clean.push_back(static_cast<char>(std::tolower(c)));
            } else if (c == '-' || c == '_') {
                clean.push_back('-');
            }
        }
        if (clean.empty() || !std::isalpha(static_cast<unsigned char>(clean[0]))) {
            clean = "r-" + clean;
        }
        return clean + "-" + std::to_string(rule_counter_++);
    }

    void add_rule(const std::string & name, const std::string & body) {
        if (rule_names_.insert(name).second) {
            rules_.emplace_back(name, body);
        }
    }

    const nlohmann::json * resolve_ref(const std::string & ref) const {
        if (ref.size() < 2 || ref[0] != '#' || ref[1] != '/') {
            return nullptr;
        }
        const nlohmann::json * cur = &root_schema_;
        size_t pos = 2;
        while (pos <= ref.size()) {
            size_t slash = ref.find('/', pos);
            std::string part = (slash == std::string::npos) ? ref.substr(pos) : ref.substr(pos, slash - pos);
            // Unescape RFC 6901 JSON Pointer (~1 -> /, ~0 -> ~).
            std::string key;
            for (size_t i = 0; i < part.size(); ++i) {
                if (part[i] == '~' && i + 1 < part.size()) {
                    if (part[i + 1] == '1') {
                        key.push_back('/');
                        ++i;
                        continue;
                    }
                    if (part[i + 1] == '0') {
                        key.push_back('~');
                        ++i;
                        continue;
                    }
                }
                key.push_back(part[i]);
            }
            if (!cur->is_object() || !cur->contains(key)) {
                return nullptr;
            }
            cur = &(*cur)[key];
            if (slash == std::string::npos) {
                break;
            }
            pos = slash + 1;
        }
        return cur;
    }

    std::string visit(const nlohmann::json & schema, const std::string & hint) {
        if (!schema.is_object()) {
            return "json-value";
        }

        if (schema.contains("$ref") && schema["$ref"].is_string()) {
            const std::string ref = schema["$ref"].get<std::string>();
            auto it = ref_rule_names_.find(ref);
            if (it != ref_rule_names_.end()) {
                return it->second;
            }
            const nlohmann::json * target = resolve_ref(ref);
            if (!target) {
                return "json-value";
            }
            const std::string rname = next_rule_name("ref");
            ref_rule_names_[ref] = rname;
            const std::string body = visit(*target, rname);
            add_rule(rname, body);
            return rname;
        }

        if (schema.contains("const")) {
            return json_literal_rule(schema["const"]);
        }

        if (schema.contains("enum") && schema["enum"].is_array() && !schema["enum"].empty()) {
            std::vector<std::string> alts;
            for (const auto & v : schema["enum"]) {
                alts.push_back(json_literal_rule(v));
            }
            std::string body = "(";
            for (size_t i = 0; i < alts.size(); ++i) {
                if (i > 0) body += " | ";
                body += alts[i];
            }
            body += ")";
            return body;
        }

        for (const char * comb : { "anyOf", "oneOf" }) {
            if (schema.contains(comb) && schema[comb].is_array() && !schema[comb].empty()) {
                std::vector<std::string> alts;
                for (size_t i = 0; i < schema[comb].size(); ++i) {
                    const std::string sub = visit(schema[comb][i], hint + "-alt" + std::to_string(i));
                    alts.push_back("(" + sub + ")");
                }
                std::string body = "(";
                for (size_t i = 0; i < alts.size(); ++i) {
                    if (i > 0) body += " | ";
                    body += alts[i];
                }
                body += ")";
                const std::string rname = next_rule_name(hint);
                add_rule(rname, body);
                return rname;
            }
        }

        // Handle array of types, e.g. ["string", "null"]
        if (schema.contains("type") && schema["type"].is_array() && !schema["type"].empty()) {
            std::vector<std::string> alts;
            for (const auto & t : schema["type"]) {
                if (!t.is_string()) continue;
                nlohmann::json sub = schema;
                sub["type"] = t;
                alts.push_back("(" + visit(sub, hint + "-" + t.get<std::string>()) + ")");
            }
            if (!alts.empty()) {
                std::string body = "(";
                for (size_t i = 0; i < alts.size(); ++i) {
                    if (i > 0) body += " | ";
                    body += alts[i];
                }
                body += ")";
                return body;
            }
        }

        std::string type;
        if (schema.contains("type") && schema["type"].is_string()) {
            type = schema["type"].get<std::string>();
        } else if (schema.contains("properties")) {
            type = "object";
        } else if (schema.contains("items")) {
            type = "array";
        }

        if (type == "string")  return "json-string";
        if (type == "integer") return "json-integer";
        if (type == "number")  return "json-number";
        if (type == "boolean") return "json-boolean";
        if (type == "null")    return "json-null";

        if (type == "array") {
            const std::string item_rule = schema.contains("items") && schema["items"].is_object()
                ? visit(schema["items"], hint + "-item")
                : "json-value";
            const int min_items = (schema.contains("minItems") && schema["minItems"].is_number_integer())
                ? std::max(0, schema["minItems"].get<int>())
                : 0;
            const std::string rname = next_rule_name(hint + "-arr");
            std::string body;
            if (min_items == 0) {
                body = "\"[\" ws (" + item_rule + " (\",\" ws " + item_rule + ")*)? \"]\" ws";
            } else {
                body = "\"[\" ws " + item_rule;
                for (int i = 1; i < min_items; ++i) {
                    body += " \",\" ws " + item_rule;
                }
                body += " (\",\" ws " + item_rule + ")* \"]\" ws";
            }
            add_rule(rname, body);
            return rname;
        }

        if (type == "object") {
            if (!schema.contains("properties") || !schema["properties"].is_object() || schema["properties"].empty()) {
                return "json-object";
            }
            const auto & props = schema["properties"];
            std::set<std::string> req_set;
            if (schema.contains("required") && schema["required"].is_array()) {
                for (const auto & r : schema["required"]) {
                    if (r.is_string()) req_set.insert(r.get<std::string>());
                }
            }

            // Deterministic ordering: required properties first (preserving schema iteration order),
            // then optional properties.
            std::vector<std::string> req_keys;
            std::vector<std::string> opt_keys;
            for (auto it = props.begin(); it != props.end(); ++it) {
                if (req_set.count(it.key())) {
                    req_keys.push_back(it.key());
                } else {
                    opt_keys.push_back(it.key());
                }
            }

            bool allow_additional = true;
            if (schema.contains("additionalProperties") && schema["additionalProperties"].is_boolean()) {
                allow_additional = schema["additionalProperties"].get<bool>();
            }

            std::vector<std::pair<std::string, std::string>> prop_rules;
            auto make_kv_rule = [&](const std::string & key) -> std::string {
                const std::string val_expr = visit(props.at(key), hint + "-" + key);
                const std::string kv_name = next_rule_name(hint + "-kv-" + key);
                const std::string key_lit = gbnf_literal(nlohmann::json(key).dump());
                add_rule(kv_name, key_lit + " ws \":\" ws " + val_expr);
                return kv_name;
            };

            std::vector<std::string> req_kv;
            for (const auto & k : req_keys) req_kv.push_back(make_kv_rule(k));
            std::vector<std::string> opt_kv;
            for (const auto & k : opt_keys) opt_kv.push_back(make_kv_rule(k));

            const std::string rname = next_rule_name(hint + "-obj");
            std::string body = "\"{\" ws ";

            if (!req_kv.empty()) {
                for (size_t i = 0; i < req_kv.size(); ++i) {
                    if (i > 0) body += " \",\" ws ";
                    body += req_kv[i];
                }
                for (const auto & okv : opt_kv) {
                    body += " (\",\" ws " + okv + ")?";
                }
                if (allow_additional) {
                    body += " (\",\" ws json-kv)*";
                }
            } else if (!opt_kv.empty()) {
                // All properties optional: nest chained optional tail.
                std::string tail;
                if (allow_additional) {
                    tail = "(json-kv (\",\" ws json-kv)*)?";
                }
                for (auto it = opt_kv.rbegin(); it != opt_kv.rend(); ++it) {
                    if (tail.empty()) {
                        tail = "(" + *it + ")?";
                    } else {
                        tail = "(" + *it + " (\",\" ws " + tail + ")? | " + tail + ")?";
                    }
                }
                body += tail;
            } else if (allow_additional) {
                body += "(json-kv (\",\" ws json-kv)*)?";
            }

            body += " \"}\" ws";
            add_rule(rname, body);
            return rname;
        }

        return "json-value";
    }

    const nlohmann::json & root_schema_;
    int rule_counter_ = 0;
    std::vector<std::pair<std::string, std::string>> rules_;
    std::set<std::string> rule_names_;
    std::unordered_map<std::string, std::string> ref_rule_names_;
};

inline std::string json_schema_to_gbnf(const nlohmann::json & schema) {
    JsonSchemaGbnfCompiler compiler(schema);
    return compiler.compile();
}

} // namespace veldr
