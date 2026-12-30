#pragma once

// --trains: an oval of track with a platform and a siding between two switches, a passenger train that stops at
// the platform by itself, and a shunter with freight cars. The engine's Railway runs them; this file only
// builds them, and drives until you take over.

#include <iroha/iroha.hpp>

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace sandbox {

class RailDemo {
public:
    /// `box`: a mesh of size 1. The scene has a Physics.
    RailDemo(iroha::Scene& scene, iroha::MeshHandle box, const glm::vec3& origin);
    ~RailDemo();
    RailDemo(const RailDemo&) = delete;
    RailDemo& operator=(const RailDemo&) = delete;

    /// Around Scene::stepPhysics, in onFixedUpdate.
    void beforeStep(iroha::f32 dt);
    void afterStep();
    /// Keys: up and down pull, Space brakes, X is the emergency brake, V throws the switches, C looks from elsewhere.
    void update(iroha::Input& input);
    struct View {
        glm::vec3 eye, target;
    };
    /// After Scene::applyPhysics; empty: the camera is free.
    [[nodiscard]] std::optional<View> look() const;
    void free() { watched_ = kFree; }
    void gui();
    /// The passenger train goes this fast (m/s), and does not stop.
    void rush(iroha::f32 speed);
    /// The switches lead to the siding, where the freight cars stand.
    void wreck() { throwSwitches(1); }
    void reset();
    void report() const;
    /// Go on by so many seconds at once. The scene's Physics steps, too.
    void skip(iroha::f32 seconds);
    [[nodiscard]] iroha::u32 count(iroha::RailEventKind kind) const { return heard_[static_cast<iroha::usize>(kind)]; }
    [[nodiscard]] iroha::RailCarState train() const { return railway_->state(scene_.railCar(cars_[0].entity)); }
    [[nodiscard]] iroha::Entity locomotive() const { return cars_[0].entity; }
    [[nodiscard]] iroha::u32 stops() const { return stopped_; }

private:
    static constexpr iroha::usize kFree = 4;
    struct Car {
        std::string name;
        iroha::Entity entity = iroha::kNullEntity;
        iroha::RailCarDesc desc;
        iroha::BodyDesc body;
        iroha::RailPosition start;
        iroha::RailCarParts parts;
    };
    iroha::MaterialHandle paint(std::string_view name, const glm::vec3& color, iroha::f32 roughness = 0.6f, iroha::f32 metallic = 0.f);
    iroha::Entity part(iroha::Entity parent, iroha::MaterialHandle material, const glm::vec3& at, const glm::vec3& size, const glm::quat& rotation = {1.f, 0.f, 0.f, 0.f});
    iroha::Entity drum(iroha::Entity parent, iroha::MaterialHandle material, const glm::vec3& at, const glm::vec3& size, const glm::quat& rotation = {1.f, 0.f, 0.f, 0.f});
    void fixed(std::string_view name, iroha::MaterialHandle material, iroha::StepSurface surface, const glm::vec3& at, const glm::vec3& size);
    void lay();
    Car& make(std::string_view name, iroha::TrackHandle track, iroha::f32 distance);
    void bogie(Car& c, iroha::f32 along, iroha::u32 axles, iroha::f32 radius);
    void finish(Car& c, iroha::f32 length, iroha::f32 mass, const glm::vec3& low, const glm::vec3& high);
    void makeLoco();
    void makeCoach(iroha::u32 number);
    void makeShunter();
    void makeFreight(iroha::u32 number);
    void put();
    void throwSwitches(iroha::u32 branch);
    [[nodiscard]] iroha::RailInput automatic(iroha::f32 dt);

    iroha::Scene& scene_;
    iroha::MeshHandle box_, drum_; ///< drum: a cylinder of radius and width 1 around X
    glm::vec3 origin_;
    iroha::MaterialHandle grass_, ballast_, wood_, rust_, steel_, dark_, red_, cream_, green_, glass_, yellow_, tank_, concrete_;
    std::unique_ptr<iroha::Railway> railway_;
    iroha::TrackHandle main_, round_, siding_;
    std::array<iroha::SwitchHandle, 2> switches_;
    std::vector<Car> cars_;       ///< the passenger train, then the shunter and its cars
    iroha::usize shunter_ = 0;
    iroha::usize watched_ = 0;    ///< 0 = beside the train, 1 = its cab, 2 = the platform, 3 = the shunter
    std::array<bool, 2> manual_{};
    std::array<iroha::RailInput, 2> input_;
    iroha::f32 speed_ = 13.f, waits_ = 0.f, passed_ = 0.f, time_ = 0.f;
    bool stops_ = true, coupled_ = false;
    iroha::u32 stopped_ = 0;
    std::array<iroha::u32, 8> heard_{};
    iroha::f32 fastest_ = 0.f, side_ = 0.f;
};

} // namespace sandbox
