#include "geometry_test.hpp"

#include <iroha/core/log.hpp>

#include <algorithm>
#include <chrono>
#include <thread>

namespace sandbox {

using namespace iroha;

namespace {
constexpr u64 kBlock = 8ull << 20;
constexpr u32 kPerFrame = 8;

f64 mib(u64 bytes) { return static_cast<f64>(bytes) / (1024.0 * 1024.0); }
} // namespace

void GeometryTest::check(bool ok, const char* what) {
    if (ok) return;
    ++failed_;
    log::error("Geometry test: {}", what);
}

/// 7.3 MB each.
void GeometryTest::add(GpuScene& gpu, u32 count) {
    for (u32 i = 0; i < count; ++i) {
        const auto mesh = gpu.createGridMesh({320, 320}, {1.f, 1.f}, {0.f, 0.f}, {1.f, 1.f}, "geometry test");
        check(mesh.has_value(), "a mesh");
        if (mesh) meshes_.push_back(*mesh);
    }
}

void GeometryTest::step(GpuScene& gpu) {
    const GpuSceneStats st = gpu.stats();
    if (done_) return;
    if (frame_ == 0 && st.clustersPending > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        return;
    }
    const auto report = [&](const char* what) {
        log::info("Geometry test: {}: {:.1f} MiB used, {:.1f} MiB of memory{}", what, mib(st.geometryBytesUsed), mib(st.geometryBytes),
                  st.sparseGeometry ? "" : " (copied)");
    };
    const u32 f = frame_++;
    if (f == 150) { // what loading left empty is gone by now
        report("start");
        start_ = st;
        check(st.geometryBytesUsed <= st.geometryBytes, "there is memory for what is used");
    }
    if (f >= 150 && f < 153) add(gpu, kPerFrame);
    if (f == 155) {
        report("24 meshes more");
        full_ = st;
        const u64 grown = st.geometryBytes - start_.geometryBytes, used = st.geometryBytesUsed - start_.geometryBytesUsed;
        check(used > 24 * 7'000'000ull, "they count");
        check(st.geometryBytesUsed <= st.geometryBytes, "there is memory for more");
        if (st.sparseGeometry) check(grown <= used + 3 * kBlock, "no more memory than needed");
        // Every other one goes, and as many come.
        std::vector<MeshHandle> kept;
        for (usize i = 0; i < meshes_.size(); ++i) {
            if (i % 2) kept.push_back(meshes_[i]);
            else gpu.destroyMesh(meshes_[i]);
        }
        meshes_ = kept;
    }
    if (f == 160) {
        report("half of them gone");
        check(st.geometryBytesUsed < full_.geometryBytesUsed, "their room is free");
        check(st.geometryBytes == full_.geometryBytes, "memory stays for a while");
        add(gpu, 12);
    }
    if (f == 165) {
        report("as many new ones");
        check(st.geometryBytesUsed == full_.geometryBytesUsed && st.geometryBytes == full_.geometryBytes, "new meshes take the room of old ones");
        for (const MeshHandle m : meshes_) gpu.destroyMesh(m);
        meshes_.clear();
    }
    if (f == 300) {
        report("all gone");
        check(st.geometryBytesUsed == start_.geometryBytesUsed, "nothing is left of them");
        if (st.sparseGeometry) check(st.geometryBytes <= start_.geometryBytes, "all memory is given back");
        else check(st.geometryBytes < full_.geometryBytes / 2, "the buffers shrink");
        add(gpu, kPerFrame);
    }
    if (f == 303) {
        check(st.geometryBytesUsed > start_.geometryBytesUsed, "meshes to reclaim");
        for (const MeshHandle m : meshes_) gpu.destroyMesh(m);
        meshes_.clear();
        check(gpu.reclaim().has_value(), "reclaim");
        check(gpu.stats().geometryBytesUsed == start_.geometryBytesUsed, "reclaim frees their room at once");
    }
    if (f == 306) { // drawn a few frames since
        report("reclaimed");
        done_ = true;
        if (failed_ == 0) log::info("Geometry test: passed");
    }
}

} // namespace sandbox
