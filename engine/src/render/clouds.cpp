// The kinds of clouds, whole skies, and turning one into another. Drawing them: cloud_renderer.cpp.

#include "iroha/render/clouds.hpp"

#include <glm/common.hpp>

#include <algorithm>
#include <cmath>

namespace iroha {

CloudLayer CloudLayer::of(CloudType type) {
    CloudLayer l;
    l.type = type;
    switch (type) {
    case CloudType::FairCumulus:
        l.base = 1200.f, l.thickness = 700.f, l.coverage = 0.25f, l.variation = 0.5f, l.size = 1500.f, l.density = 0.045f;
        l.relief = 0.75f, l.bottomFade = 0.1f, l.topFade = 0.6f, l.softness = 0.45f, l.billows = 0.7f, l.detail = 0.6f, l.wisps = 0.25f;
        l.lean = 120.f;
        break;
    case CloudType::Cumulus: break; // the defaults
    case CloudType::ToweringCumulus:
        l.base = 1000.f, l.thickness = 5000.f, l.coverage = 0.35f, l.variation = 0.7f, l.size = 5000.f, l.density = 0.07f;
        l.relief = 0.95f, l.bottomFade = 0.04f, l.topFade = 0.3f, l.softness = 0.6f, l.billows = 0.8f, l.detail = 0.45f, l.wisps = 0.05f;
        l.lean = 500.f;
        break;
    case CloudType::Cumulonimbus:
        l.base = 900.f, l.thickness = 10000.f, l.coverage = 0.4f, l.variation = 0.9f, l.size = 14000.f, l.density = 0.08f;
        l.relief = 0.75f, l.bottomFade = 0.03f, l.topFade = 0.25f, l.softness = 0.55f, l.billows = 0.75f, l.detail = 0.4f, l.wisps = 0.1f;
        l.anvil = 0.8f, l.rain = 0.7f, l.lean = 2500.f;
        break;
    case CloudType::Stratocumulus:
        l.base = 1100.f, l.thickness = 700.f, l.coverage = 0.75f, l.variation = 0.4f, l.size = 2000.f, l.density = 0.04f;
        l.relief = 0.5f, l.bottomFade = 0.25f, l.topFade = 0.5f, l.softness = 0.6f, l.billows = 0.6f, l.detail = 0.4f, l.wisps = 0.3f;
        l.stretch = 1.6f, l.lean = 60.f;
        break;
    case CloudType::Stratus:
        l.base = 500.f, l.thickness = 450.f, l.coverage = 1.f, l.variation = 0.f, l.size = 4000.f, l.density = 0.06f;
        l.relief = 0.15f, l.bottomFade = 0.4f, l.topFade = 0.4f, l.softness = 1.f, l.billows = 0.35f, l.detail = 0.3f, l.wisps = 0.9f;
        l.lean = 0.f;
        break;
    case CloudType::Nimbostratus:
        l.base = 700.f, l.thickness = 3000.f, l.coverage = 1.f, l.variation = 0.f, l.size = 6000.f, l.density = 0.035f;
        l.relief = 0.2f, l.bottomFade = 0.15f, l.topFade = 0.4f, l.softness = 1.f, l.billows = 0.6f, l.detail = 0.5f, l.wisps = 0.8f;
        l.rain = 0.9f, l.lean = 200.f;
        break;
    case CloudType::Altocumulus:
        l.base = 3800.f, l.thickness = 300.f, l.coverage = 0.55f, l.variation = 0.7f, l.size = 380.f, l.density = 0.025f;
        l.relief = 0.5f, l.bottomFade = 0.35f, l.topFade = 0.6f, l.softness = 0.7f, l.billows = 0.4f, l.detail = 0.35f, l.wisps = 0.4f;
        l.stretch = 1.8f, l.streakDirection = 70.f, l.windScale = 2.f, l.lean = 40.f;
        break;
    case CloudType::Altostratus:
        l.base = 3500.f, l.thickness = 900.f, l.coverage = 1.f, l.variation = 0.f, l.size = 9000.f, l.density = 0.005f;
        l.relief = 0.2f, l.bottomFade = 0.5f, l.topFade = 0.5f, l.softness = 1.f, l.billows = 0.4f, l.detail = 0.2f, l.wisps = 1.f;
        l.stretch = 2.f, l.windScale = 2.f, l.lean = 0.f;
        break;
    }
    return l;
}

CloudSheet CloudSheet::of(CloudSheetType type) {
    CloudSheet s;
    s.type = type;
    switch (type) {
    case CloudSheetType::Cirrus: break; // the defaults
    case CloudSheetType::Cirrocumulus:
        s.height = 6500.f, s.coverage = 0.45f, s.thickness = 0.35f, s.size = 9000.f, s.stretch = 1.5f, s.windScale = 2.5f;
        break;
    case CloudSheetType::Cirrostratus:
        s.height = 7000.f, s.coverage = 0.95f, s.thickness = 0.35f, s.size = 25000.f;
        break;
    }
    return s;
}

void CloudSettings::setQuality(CloudQuality quality) {
    switch (quality) {
    case CloudQuality::Low:
        resolutionDivisor = 4, interleaved = true, steps = 48, stepGrowth = 0.03f, lightSteps = 4, response = 0.2f;
        break;
    case CloudQuality::Medium:
        resolutionDivisor = 2, interleaved = true, steps = 96, stepGrowth = 0.015f, lightSteps = 6, response = 0.25f;
        break;
    case CloudQuality::High:
        resolutionDivisor = 2, interleaved = false, steps = 160, stepGrowth = 0.01f, lightSteps = 7, response = 0.15f;
        break;
    case CloudQuality::Cinematic:
        resolutionDivisor = 1, interleaved = false, steps = 384, stepGrowth = 0.005f, lightSteps = 10, response = 0.1f;
        break;
    }
}

CloudSettings CloudSettings::sky(CloudSky sky) {
    CloudSettings s;
    s.enabled = true;
    s.layers.clear();
    auto layer = [&s](CloudType t) -> CloudLayer& { return s.layers.emplace_back(CloudLayer::of(t)); };
    auto sheet = [&s](CloudSheetType t) -> CloudSheet& { return s.sheets.emplace_back(CloudSheet::of(t)); };
    switch (sky) {
    case CloudSky::Clear: sheet(CloudSheetType::Cirrus).coverage = 0.35f; break;
    case CloudSky::Fair: layer(CloudType::FairCumulus); break;
    case CloudSky::Scattered:
        layer(CloudType::Cumulus);
        sheet(CloudSheetType::Cirrus);
        break;
    case CloudSky::Broken:
        layer(CloudType::Stratocumulus);
        sheet(CloudSheetType::Cirrus).coverage = 0.3f;
        break;
    case CloudSky::Overcast: layer(CloudType::Stratus); break;
    case CloudSky::Rain: layer(CloudType::Nimbostratus); break;
    case CloudSky::Storm:
        layer(CloudType::Cumulonimbus);
        layer(CloudType::Cumulus).coverage = 0.45f;
        break;
    case CloudSky::Mackerel:
        layer(CloudType::Altocumulus);
        sheet(CloudSheetType::Cirrocumulus);
        break;
    case CloudSky::Veiled:
        layer(CloudType::Altostratus);
        sheet(CloudSheetType::Cirrostratus);
        break;
    }
    return s;
}

namespace {

CloudLayer mixed(const CloudLayer& a, const CloudLayer& b, f32 t) {
    CloudLayer l = a; // with its size, stretch and directions: changing those moves the whole pattern
    for (f32 CloudLayer::* m : {&CloudLayer::base, &CloudLayer::thickness, &CloudLayer::coverage, &CloudLayer::variation, &CloudLayer::density,
                                &CloudLayer::relief, &CloudLayer::bottomFade, &CloudLayer::topFade, &CloudLayer::softness, &CloudLayer::billows,
                                &CloudLayer::detail, &CloudLayer::wisps, &CloudLayer::anvil, &CloudLayer::rain, &CloudLayer::windScale, &CloudLayer::lean})
        l.*m = glm::mix(a.*m, b.*m, t);
    return l;
}

CloudSheet mixed(const CloudSheet& a, const CloudSheet& b, f32 t) {
    CloudSheet s = a;
    for (f32 CloudSheet::* m : {&CloudSheet::height, &CloudSheet::coverage, &CloudSheet::thickness, &CloudSheet::windScale})
        s.*m = glm::mix(a.*m, b.*m, t);
    return s;
}

/// Pairs of the same type turn into each other; what only one side has grows or shrinks.
template <class T>
std::vector<T> mixedList(const std::vector<T>& a, const std::vector<T>& b, f32 t, usize most) {
    std::vector<T> out;
    std::vector<bool> used(b.size(), false);
    for (const T& x : a) {
        const auto it = std::find_if(b.begin(), b.end(), [&](const T& y) { return y.type == x.type && !used[static_cast<usize>(&y - b.data())]; });
        if (it != b.end()) {
            used[static_cast<usize>(it - b.begin())] = true;
            out.push_back(mixed(x, *it, t));
        } else {
            out.push_back(x);
            out.back().coverage *= 1.f - t;
        }
    }
    for (usize i = 0; i < b.size(); ++i) {
        if (used[i]) continue;
        out.push_back(b[i]);
        out.back().coverage *= t;
    }
    std::erase_if(out, [](const T& x) { return x.coverage <= 0.f; });
    // Too many: without those there is least of.
    while (out.size() > most) out.erase(std::min_element(out.begin(), out.end(), [](const T& x, const T& y) { return x.coverage < y.coverage; }));
    return out;
}

} // namespace

CloudSettings CloudSettings::mix(const CloudSettings& a, const CloudSettings& b, f32 t) {
    t = std::clamp(t, 0.f, 1.f);
    if (t <= 0.f) return a;
    if (t >= 1.f) return b;
    CloudSettings s = a;
    s.enabled = a.enabled || b.enabled;
    const std::vector<CloudLayer> noLayers;
    const std::vector<CloudSheet> noSheets;
    s.layers = mixedList(a.enabled ? a.layers : noLayers, b.enabled ? b.layers : noLayers, t, kMaxLayers);
    s.sheets = mixedList(a.enabled ? a.sheets : noSheets, b.enabled ? b.sheets : noSheets, t, kMaxSheets);
    s.albedo = glm::mix(a.albedo, b.albedo, t);
    for (f32 CloudSettings::* m : {&CloudSettings::sunScale, &CloudSettings::ambientScale, &CloudSettings::anisotropy, &CloudSettings::hazeDistance})
        s.*m = glm::mix(a.*m, b.*m, t);
    return s;
}

} // namespace iroha
