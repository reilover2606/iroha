#include "iroha/core/expected.hpp"

namespace iroha {

std::string_view toString(ErrorCode code) {
    switch (code) {
    case ErrorCode::Unknown: return "Unknown";
    case ErrorCode::InvalidArgument: return "InvalidArgument";
    case ErrorCode::NotFound: return "NotFound";
    case ErrorCode::IoError: return "IoError";
    case ErrorCode::ParseError: return "ParseError";
    case ErrorCode::PlatformError: return "PlatformError";
    case ErrorCode::VulkanError: return "VulkanError";
    case ErrorCode::ShaderError: return "ShaderError";
    case ErrorCode::OutOfMemory: return "OutOfMemory";
    case ErrorCode::Unsupported: return "Unsupported";
    }
    return "?";
}

} // namespace iroha
