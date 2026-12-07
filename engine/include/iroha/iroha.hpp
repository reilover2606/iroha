#pragma once

/// @file iroha.hpp
/// @brief Umbrella header: everything an application normally needs.

#include "iroha/core/assert.hpp"
#include "iroha/core/expected.hpp"
#include "iroha/core/log.hpp"
#include "iroha/core/math.hpp"
#include "iroha/core/paths.hpp"
#include "iroha/core/time.hpp"
#include "iroha/core/types.hpp"
#include "iroha/assets/image.hpp"
#include "iroha/assets/model.hpp"
#include "iroha/platform/event.hpp"
#include "iroha/platform/input.hpp"
#include "iroha/platform/key.hpp"
#include "iroha/platform/window.hpp"
#include "iroha/render/device.hpp"
#include "iroha/render/gpu_scene.hpp"
#include "iroha/render/pipeline.hpp"
#include "iroha/render/post_process.hpp"
#include "iroha/render/render_graph.hpp"
#include "iroha/render/renderer.hpp"
#include "iroha/render/resources.hpp"
#include "iroha/scene/components.hpp"
#include "iroha/scene/scene.hpp"
#include "iroha/app/application.hpp"
#include "iroha/version.hpp"
