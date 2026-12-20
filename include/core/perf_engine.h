#pragma once
#include "core/graph.h"
#include "core/kernel.h"
#include <mutex>
#include <nlohmann/json_fwd.hpp>
namespace infini {
using json = nlohmann::json;

class PerfEngine {
  public:
    // TODO: Key should be OpPerfKey + Context(maybe implicat) to support
    // multiple candiate kernels.
    using Key = std::pair<KernelAttrs, OpPerfKey>;
    PerfEngine() = default;
    // PerfEngine is singleton
    PerfEngine(PerfEngine &other) = delete;
    PerfEngine &operator=(PerfEngine const &) = delete;

  private:
    std::mutex mutex;
    map<Key, PerfRecord> data;

  public:
    static PerfEngine &getInstance() {
        static PerfEngine instance;
        return instance;
    }

    /**
     * @brief Get the Perf Data object
     *
     * @return PerfRecord nullptr if no record is fnoud.
     */
    PerfRecord getPerfData(const Key &key) {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = data.find(key);
        return it == data.end() ? nullptr : it->second;
    }

    void setPerfData(const Key &key, PerfRecord record) {
        // Independent runtimes may finish measuring the same key concurrently.
        std::lock_guard<std::mutex> lock(mutex);
        data.emplace(key, record);
    }
    map<Key, PerfRecord> get_data() {
        std::lock_guard<std::mutex> lock(mutex);
        return data;
    }
    void set_data(map<Key, PerfRecord> data) {
        std::lock_guard<std::mutex> lock(mutex);
        this->data = std::move(data);
    }
    void savePerfEngineData(std::string file_path);
    void loadPerfEngineData(std::string file_path);
};
void to_json(json &j, const PerfEngine &p);
void from_json(const json &j, PerfEngine &p);

} // namespace infini
