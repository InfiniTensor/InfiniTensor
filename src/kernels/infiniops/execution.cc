#include "execution.h"
#include "tensor_view.h"
#include <cctype>
#include <nlohmann/json.hpp>
#include <stdexcept>
namespace infini::infiniops {
NLOHMANN_JSON_SERIALIZE_ENUM(Role, {{Role::Unknown, "unknown"},
                                    {Role::Input, "input"},
                                    {Role::Output, "output"},
                                    {Role::Attribute, "attribute"},
                                    {Role::InPlace, "inplace"}})
namespace {
Value normalize(const std::string &type, const Value &value) {
    auto base = type;
    if (base.rfind("std::optional<", 0) == 0)
        base = base.substr(14, base.size() - 15);
    if (base == "std::vector<Tensor>" &&
        std::holds_alternative<TensorView>(value))
        return std::vector<TensorView>{std::get<TensorView>(value)};
    if (base == "DataType" && !std::holds_alternative<std::monostate>(value)) {
        if (std::holds_alternative<int64_t>(value)) {
            const auto index = std::get<int64_t>(value);
            IT_ASSERT(index > 0 && index < static_cast<int64_t>(std::size(
                                               ::infini::DataType::names)),
                      "Invalid ONNX dtype code");
            return toInfiniOpsDataType(
                ::infini::DataType(static_cast<int>(index)));
        }
        if (std::holds_alternative<std::string>(value)) {
            auto text = std::get<std::string>(value);
            std::transform(text.begin(), text.end(), text.begin(),
                           [](unsigned char c) { return std::tolower(c); });
            for (size_t index = 1; index < std::size(::infini::DataType::names);
                 ++index) {
                if (::infini::DataType::cpuType[index] < 0)
                    continue;
                auto dtype = toInfiniOpsDataType(
                    ::infini::DataType(static_cast<int>(index)));
                auto name =
                    std::string(::infini::rt::kDataTypeToDesc.at(dtype));
                std::transform(name.begin(), name.end(), name.begin(),
                               [](unsigned char c) { return std::tolower(c); });
                if (name == text)
                    return toInfiniOpsDataType(
                        ::infini::DataType(static_cast<int>(index)));
            }
            IT_ASSERT(false, "Unknown dtype name: " + text);
        }
    }
    return value;
}
bool accepts(const std::string &type, const Value &value) {
    if (type.rfind("std::optional<", 0) == 0) {
        return std::holds_alternative<std::monostate>(value) ||
               accepts(type.substr(14, type.size() - 15), value);
    }
    if (type == "Tensor")
        return std::holds_alternative<TensorView>(value);
    if (type == "std::vector<Tensor>")
        return std::holds_alternative<std::vector<TensorView>>(value);
    if (type == "bool")
        return std::holds_alternative<bool>(value);
    if (type == "std::string")
        return std::holds_alternative<std::string>(value);
    if (type == "std::vector<int64_t>")
        return std::holds_alternative<std::vector<int64_t>>(value);
    if (type == "DataType")
        return std::holds_alternative<DataType>(value);
    if (type == "float" || type == "double")
        return std::holds_alternative<double>(value) ||
               std::holds_alternative<int64_t>(value);
    return std::holds_alternative<int64_t>(value);
}
} // namespace
void Plan::run(const Handle &handle) const {
    for (const auto &step : steps)
        step.run(handle);
}
Registry &Registry::instance() {
    static Registry registry = [] {
        Registry value;
        registerGeneratedBindings(value);
        return value;
    }();
    return registry;
}
void Registry::add(std::string name, std::vector<Parameter> parameters,
                   Factory factory) {
    operations[std::move(name)].push_back(
        {std::move(parameters), std::move(factory)});
}
Step Registry::prepare(const std::string &name, const Values &values,
                       const WorkspaceAllocator &allocate) const {
    const auto found = operations.find(name);
    IT_ASSERT(found != operations.end(),
              "InfiniOps SDK does not export operator '" + name + "'");
    for (const auto &overload : found->second) {
        if (values.size() != overload.parameters.size())
            continue;
        bool matches = true;
        for (size_t i = 0; i < values.size(); ++i)
            matches &= accepts(overload.parameters[i].type, values[i]);
        if (matches) {
            try {
                auto step = overload.factory(values, allocate);
                step.name = name;
                return step;
            } catch (const std::exception &error) {
                throw std::runtime_error("InfiniOps prepare '" + name +
                                         "': " + error.what());
            }
        }
    }
    IT_ASSERT(false,
              "InfiniOps argument signature mismatch for '" + name + "'");
    return {};
}
Step Registry::prepare(const std::string &name, const NamedValues &values,
                       const WorkspaceAllocator &allocate) const {
    // The named graph API has no write edges for inputs. These SDK calls
    // change their access mode at runtime, even with an unchanged signature.
    if (name == "NativeBatchNorm") {
        const auto it = values.find("training");
        const auto *training = it == values.end()
                                   ? nullptr
                                   : std::get_if<bool>(&it->second.second);
        IT_ASSERT(training && !*training,
                  "NativeBatchNorm requires training=false for inference");
        const auto tensor = [&](const char *key) {
            const auto entry = values.find(key);
            return entry == values.end()
                       ? nullptr
                       : std::get_if<TensorView>(&entry->second.second);
        };
        const auto *input = tensor("input");
        IT_ASSERT(input && input->shape().size() >= 2,
                  "NativeBatchNorm requires a channel dimension");
        const auto *out = tensor("out");
        IT_ASSERT(out && out->shape() == input->shape(),
                  "NativeBatchNorm requires out to match the input shape");
        const auto isVector = [&](const char *key, size_t length) {
            const auto *t = tensor(key);
            return t && t->shape().size() == 1 && t->size(0) == length;
        };
        const auto channels = input->size(1);
        IT_ASSERT(isVector("running_mean", channels) &&
                      isVector("running_var", channels),
                  "NativeBatchNorm requires running_mean and running_var "
                  "of shape [C]");
        for (const auto *key : {"weight", "bias"})
            IT_ASSERT(!values.count(key) || isVector(key, channels),
                      "NativeBatchNorm expects shape [C] for " +
                          std::string(key));
        // Inference never writes the SDK's required saved statistics.
        IT_ASSERT(isVector("save_mean", 0) && isVector("save_invstd", 0),
                  "NativeBatchNorm inference requires empty save_mean and "
                  "save_invstd of shape [0]");
    }
    if (name == "FlashAttnWithKvcache")
        IT_ASSERT(!values.count("k") && !values.count("v"),
                  "FlashAttnWithKvcache cannot update graph inputs");
    const auto found = operations.find(name);
    IT_ASSERT(found != operations.end(),
              "InfiniOps SDK does not export operator '" + name + "'");
    for (const auto &overload : found->second) {
        Values ordered;
        size_t consumed = 0;
        bool matches = true;
        for (const auto &param : overload.parameters) {
            const auto value = values.find(param.name);
            if (value == values.end()) {
                if (param.type.rfind("std::optional<", 0) != 0) {
                    matches = false;
                    break;
                }
                ordered.emplace_back(std::monostate{});
            } else {
                if (param.role != value->second.first) {
                    matches = false;
                    break;
                }
                auto normalized = normalize(param.type, value->second.second);
                matches &= accepts(param.type, normalized);
                ordered.push_back(std::move(normalized));
                ++consumed;
            }
        }
        if (matches && consumed == values.size()) {
            auto step = overload.factory(ordered, allocate);
            step.name = name;
            return step;
        }
    }
    IT_ASSERT(false, "InfiniOps named argument signature or input/output role "
                     "mismatch for '" +
                         name + "'");
    return {};
}
bool Registry::simple(const std::string &name, size_t inputs,
                      size_t outputs) const {
    const auto found = operations.find(name);
    if (found == operations.end() || outputs != 1)
        return false;
    for (const auto &overload : found->second) {
        if (overload.parameters.size() != inputs + 1 ||
            overload.parameters.back().name != "out")
            continue;
        bool match = true;
        for (const auto &p : overload.parameters)
            match &= p.type == "Tensor";
        if (match)
            return true;
    }
    return false;
}
std::string Registry::schemas() const {
    auto result = nlohmann::json::object();
    for (const auto &[name, overloads] : operations) {
        for (const auto &overload : overloads) {
            auto params = nlohmann::json::array();
            for (const auto &p : overload.parameters)
                params.push_back(
                    {{"name", p.name}, {"type", p.type}, {"role", p.role}});
            result[name].push_back(params);
        }
    }
    return result.dump();
}
} // namespace infini::infiniops
