#pragma once

#include "seppia/gpu.h"

#include <nlohmann/json.hpp>

#include <string>

namespace seppia::cli {

struct BuildInfo {
    std::string cuda_toolkit;
    bool l2_hints = false;
    std::string l2_hints_reason;

    static BuildInfo from(int cuda_toolkit_version, bool l2_hints_on) {
        return {
            gpu::format_cuda_version(cuda_toolkit_version),
            l2_hints_on,
            l2_hints_on ? std::string{} : gpu::l2_hints_build_off_reason(cuda_toolkit_version),
        };
    }

    nlohmann::ordered_json to_json() const {
        nlohmann::ordered_json out = {
            {"cuda_toolkit", cuda_toolkit},
            {"l2_hints", l2_hints},
        };
        if (!l2_hints && !l2_hints_reason.empty()) out["l2_hints_reason"] = l2_hints_reason;
        return out;
    }

    std::string l2_status() const {
        if (l2_hints) return "on";
        return "off (" + (l2_hints_reason.empty() ? std::string("unknown") : l2_hints_reason) + ")";
    }
};

}
