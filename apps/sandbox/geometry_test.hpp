#pragma once
// --geometry-test: the memory of the scene's vertex and index buffers follows what is in them.

#include <iroha/render/gpu_scene.hpp>

#include <vector>

namespace sandbox {

class GeometryTest {
public:
    /// Once per frame, before the scene is drawn. For kFrames frames after the meshes are split.
    void step(iroha::GpuScene& gpu);
    [[nodiscard]] bool done() const { return done_; }
    [[nodiscard]] iroha::u32 failed() const { return failed_; }

private:
    void check(bool ok, const char* what);
    void add(iroha::GpuScene& gpu, iroha::u32 count);

    std::vector<iroha::MeshHandle> meshes_;
    iroha::GpuSceneStats start_, full_;
    iroha::u32 frame_ = 0, failed_ = 0;
    bool done_ = false;
};

} // namespace sandbox
