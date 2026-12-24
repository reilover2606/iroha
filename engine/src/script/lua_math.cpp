// iroha.vec3 and iroha.quat. Values: they do not change, so that `e.position.x = 1`, which could only
// change a copy, is an error and not a silent nothing.

#include "lua_support.hpp"

#include <glm/gtc/quaternion.hpp>

#include <cmath>

namespace iroha::script {

namespace {

int makeVector(Call& c) {
    glm::vec3 v{0.f};
    if (c.count() == 1 && lua_type(c.L, 1) != LUA_TNUMBER) v = vector(c, 1, "the value");
    else if (c.count() > 0) v = {number(c, 1, "x"), number(c, 2, "y"), number(c, 3, "z")};
    pushObject(c.L, v, c.vm.vectorMeta);
    return 1;
}
int makeQuat(Call& c) {
    glm::quat q{1.f, 0.f, 0.f, 0.f};
    if (c.count() == 1) {
        q = quat(c, 1, "the value");
    } else if (c.count() > 0) {
        q = glm::quat(number(c, 4, "w"), number(c, 1, "x"), number(c, 2, "y"), number(c, 3, "z"));
        if (!(glm::length(q) > 1e-6f)) fail("a rotation cannot be all zeros");
        q = glm::normalize(q);
    }
    pushQuat(c.vm, c.L, q);
    return 1;
}
int angles(Call& c) {
    pushQuat(c.vm, c.L, Transform::fromEuler({number(c, 1, "pitch"), numberOr(c, 2, 0.f, "yaw"), numberOr(c, 3, 0.f, "roll")}));
    return 1;
}
int axisAngle(Call& c) {
    const glm::vec3 axis = vector(c, 1, "the axis");
    if (!(glm::length(axis) > 1e-6f)) fail("the axis has no direction");
    pushQuat(c.vm, c.L, glm::angleAxis(number(c, 2, "the angle"), glm::normalize(axis)));
    return 1;
}
int facing(Call& c) {
    const glm::vec3 d = vector(c, 1, "the direction");
    if (!(glm::length(d) > 1e-6f)) fail("the direction has no length");
    const glm::vec3 n = glm::normalize(d);
    pushQuat(c.vm, c.L, glm::quatLookAtRH(n, std::abs(n.y) > 0.999f ? glm::vec3(1.f, 0.f, 0.f) : glm::vec3(0.f, 1.f, 0.f)));
    return 1;
}

// -- Vectors ------------------------------------------------------------------------------------

int give(Call& c, const glm::vec3& v) {
    pushObject(c.L, v, c.vm.vectorMeta);
    return 1;
}
int add(Call& c) { return give(c, vector(c, 1, "the left side") + vector(c, 2, "the right side")); }
int subtract(Call& c) { return give(c, vector(c, 1, "the left side") - vector(c, 2, "the right side")); }
int multiply(Call& c) {
    if (lua_type(c.L, 1) == LUA_TNUMBER) return give(c, number(c, 1, "the left side") * vector(c, 2, "the right side"));
    if (lua_type(c.L, 2) == LUA_TNUMBER) return give(c, vector(c, 1, "the left side") * number(c, 2, "the right side"));
    return give(c, vector(c, 1, "the left side") * vector(c, 2, "the right side"));
}
int divide(Call& c) {
    const f32 d = number(c, 2, "the divisor");
    if (d == 0.f) fail("a vector cannot be divided by zero");
    return give(c, vector(c, 1, "the left side") / d);
}
int negate(Call& c) { return give(c, -vector(c, 1, "the vector")); }
int equalVectors(Call& c) {
    glm::vec3 a{0.f}, b{1.f};
    lua_pushboolean(c.L, readVector(c.vm, c.L, 1, a) && readVector(c.vm, c.L, 2, b) && a == b);
    return 1;
}
int showVector(Call& c) {
    const glm::vec3 v = vector(c, 1, "the vector");
    lua_pushstring(c.L, std::format("({:.6g}, {:.6g}, {:.6g})", v.x, v.y, v.z).c_str());
    return 1;
}
int length(Call& c) {
    lua_pushnumber(c.L, glm::length(vector(c, 1, "the vector")));
    return 1;
}
int normalized(Call& c) {
    const glm::vec3 v = vector(c, 1, "the vector");
    const f32 l = glm::length(v);
    return give(c, l > 1e-12f ? v / l : glm::vec3(0.f));
}
int dot(Call& c) {
    lua_pushnumber(c.L, glm::dot(vector(c, 1, "the vector"), vector(c, 2, "the other vector")));
    return 1;
}
int cross(Call& c) { return give(c, glm::cross(vector(c, 1, "the vector"), vector(c, 2, "the other vector"))); }
int distance(Call& c) {
    lua_pushnumber(c.L, glm::distance(vector(c, 1, "the vector"), vector(c, 2, "the other vector")));
    return 1;
}
int lerp(Call& c) { return give(c, glm::mix(vector(c, 1, "the vector"), vector(c, 2, "the other vector"), number(c, 3, "t"))); }

/// The components, then the methods (upvalue 2). `Count`: 3 or 4 numbers, x y z (w).
template <int Count>
int indexNumbers(lua_State* L) {
    size_t size = 0;
    const char* key = lua_type(L, 2) == LUA_TSTRING ? lua_tolstring(L, 2, &size) : nullptr;
    if (key && size == 1) {
        const f32* v = static_cast<const f32*>(lua_touserdata(L, 1));
        const int k = *key == 'w' ? 3 : *key - 'x';
        if (k >= 0 && k < Count) {
            if constexpr (Count == 3) {
                lua_pushnumber(L, v[k]);
            } else {
                const glm::quat& q = *static_cast<const glm::quat*>(lua_touserdata(L, 1));
                lua_pushnumber(L, k == 0 ? q.x : k == 1 ? q.y : k == 2 ? q.z : q.w);
            }
            return 1;
        }
    }
    lua_pushvalue(L, 2);
    lua_rawget(L, lua_upvalueindex(2));
    return 1;
}
int refuseVector(Call&) { fail("a vector cannot be changed; make a new one: iroha.vec3(x, y, z)"); }
int refuseQuat(Call&) { fail("a rotation cannot be changed; make a new one"); }

// -- Rotations ------------------------------------------------------------------------------------

int turn(Call& c) {
    const glm::quat q = quat(c, 1, "the left side");
    if (isObject(c.L, 2, c.vm.quatMeta)) pushQuat(c.vm, c.L, glm::normalize(q * quat(c, 2, "the right side")));
    else pushVector(c.vm, c.L, q * vector(c, 2, "the right side"));
    return 1;
}
int equalQuats(Call& c) {
    glm::quat a{1.f, 0.f, 0.f, 0.f}, b{0.f, 1.f, 0.f, 0.f};
    lua_pushboolean(c.L, readQuat(c.vm, c.L, 1, a) && readQuat(c.vm, c.L, 2, b) && a == b);
    return 1;
}
int showQuat(Call& c) {
    const glm::quat q = quat(c, 1, "the rotation");
    lua_pushstring(c.L, std::format("quat({:.6g}, {:.6g}, {:.6g}, {:.6g})", q.x, q.y, q.z, q.w).c_str());
    return 1;
}
int inverse(Call& c) {
    pushQuat(c.vm, c.L, glm::conjugate(quat(c, 1, "the rotation")));
    return 1;
}
int slerp(Call& c) {
    pushQuat(c.vm, c.L, glm::normalize(glm::slerp(quat(c, 1, "the rotation"), quat(c, 2, "the other rotation"), number(c, 3, "t"))));
    return 1;
}
int toAngles(Call& c) {
    pushVector(c.vm, c.L, Transform::toEuler(quat(c, 1, "the rotation")));
    return 1;
}

int makeMeta(lua_State* L, Vm& vm, std::span<const Entry> operators, std::span<const Entry> methods, lua_CFunction index, const char* name) {
    lua_newtable(L);
    addFunctions(L, vm, operators);
    lua_rawgetp(L, LUA_REGISTRYINDEX, &vm);
    lua_newtable(L);
    addFunctions(L, vm, methods);
    lua_pushcclosure(L, index, 2);
    lua_setfield(L, -2, "__index");
    setField(L, "__name", std::string_view(name));
    setField(L, "__metatable", false); // scripts cannot take it apart
    return luaL_ref(L, LUA_REGISTRYINDEX);
}

} // namespace

void installMath(lua_State* L, Vm& vm) {
    static constexpr Entry kVectorOperators[] = {{"__add", call<add>},           {"__sub", call<subtract>},       {"__mul", call<multiply>},
                                                 {"__div", call<divide>},        {"__unm", call<negate>},         {"__eq", call<equalVectors>},
                                                 {"__tostring", call<showVector>}, {"__newindex", call<refuseVector>}};
    static constexpr Entry kVectorMethods[] = {{"length", call<length>}, {"normalized", call<normalized>}, {"dot", call<dot>},
                                               {"cross", call<cross>},   {"distance", call<distance>},     {"lerp", call<lerp>}};
    static constexpr Entry kQuatOperators[] = {
        {"__mul", call<turn>}, {"__eq", call<equalQuats>}, {"__tostring", call<showQuat>}, {"__newindex", call<refuseQuat>}};
    static constexpr Entry kQuatMethods[] = {{"inverse", call<inverse>}, {"slerp", call<slerp>}, {"angles", call<toAngles>}};
    vm.vectorMeta = makeMeta(L, vm, kVectorOperators, kVectorMethods, indexNumbers<3>, "vec3");
    vm.quatMeta = makeMeta(L, vm, kQuatOperators, kQuatMethods, indexNumbers<4>, "quat");

    static constexpr Entry kFunctions[] = {{"vec3", call<makeVector>},
                                           {"quat", call<makeQuat>},
                                           {"angles", call<angles>},
                                           {"axisAngle", call<axisAngle>},
                                           {"facing", call<facing>}};
    addFunctions(L, vm, kFunctions);
}

} // namespace iroha::script
