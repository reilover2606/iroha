-- A guard who walks a round between pillars, and a visitor who should not be there.
--   iroha_sandbox --script apps/sandbox/assets/scripts/guard.lua
-- What the engine gives scripts is described in docs/scripting.md.

local vec3 = iroha.vec3
local origin = vec3(-90, 0, 60)

-- Where the sandbox puts the camera.
eye = origin + {9, 9, 13}
target = origin + {0, 0, 0.5}

-- The place ------------------------------------------------------------------------------------

local function block(name, material, position, size, surface)
    local e = iroha.scene.create(name, {position = origin + position, scale = size})
    e:setMesh("box", material)
    e:setBody{surface = surface or "stone"} -- without a shape: a box around the mesh
    return e
end

block("ground", "stone", {0, -0.25, 0}, {20, 0.5, 16})
for _, at in ipairs{{-4, -2}, {0, -2}, {4, -2}, {-4, 2.5}, {0, 2.5}, {4, 2.5}} do
    block("pillar", "stone", {at[1], 1.5, at[2]}, {0.9, 3, 0.9})
end

for k = 1, 6 do
    local crate = iroha.scene.create("crate", {position = origin + {6.5, 0.3 + 0.6 * ((k - 1) % 3), -5 + 0.7 * (k // 4)}, scale = 0.6})
    crate:setMesh("box", "wood")
    crate:setBody{type = "dynamic", density = 250, surface = "wood"}
    crate:on("touch", function(_, contact)
        if contact.speed > 1 and iroha.sound then
            crate:playSound("wood knock", {volume = math.min(contact.speed / 5, 1), pitchVariation = 0.1})
        end
    end)
end

local lamp = iroha.scene.create("lamp", {position = origin + {0, 5, 0.2}})
lamp:setMesh("ball", "green")
lamp.scale = 0.25
local function alarm(on)
    lamp:setMaterial(on and "red" or "green") -- to see it by day; at night its light shows (--preset night)
    lamp:setLight{type = "point", intensity = on and 150 or 60, range = 18, color = on and {1, 0.08, 0.04} or {1, 0.8, 0.55}}
end
alarm(false)

-- Someone on foot: walks toward a goal, turns there, moves its legs as fast ---------------------

local Walker = {}
Walker.__index = Walker

function Walker.new(name, position, speed, color)
    local body = iroha.scene.spawn("robot", {name = name, position = origin + position})
    body:setCharacter{radius = 0.28, height = 1.7}
    body:play("idle")
    local hat = iroha.scene.create("hat", {parent = body, position = {0, 1.78, 0}, scale = {0.2, 0.08, 0.2}})
    hat:setMesh("ball", color)
    return setmetatable({body = body, speed = speed, yaw = 0, clip = "idle", stuck = 0}, Walker)
end

function Walker:goTo(point) self.goal = point end

--- Called every frame. True once it is there.
function Walker:update(dt)
    local way = self.goal and self.goal - self.body.position or vec3()
    way = vec3(way.x, 0, way.z)
    local there = way:length() < 0.35
    self.body:walk(there and vec3() or way:normalized() * self.speed)

    local v = self.body:character().velocity
    local pace = vec3(v.x, 0, v.z):length()
    self.stuck = (not there and pace < 0.3) and self.stuck + dt or 0
    if pace > 0.2 then
        local turn = (math.atan(v.x, v.z) - self.yaw + math.pi) % (2 * math.pi) - math.pi
        self.yaw = self.yaw + turn * (1 - math.exp(-8 * dt))
        self.body.angles = {0, self.yaw, 0}
    end
    local clip = pace < 0.2 and "idle" or pace < 2.2 and "walk" or "run"
    if clip ~= self.clip then
        self.body:play(clip, {matchPhase = true})
        self.clip = clip
    end
    return there or self.stuck > 1.5
end

--- Whether it sees the other: near enough, in front, and nothing between their heads.
function Walker:sees(other)
    local from, to = self.body.position + {0, 1.5, 0}, other.body.position + {0, 1.3, 0}
    local way = to - from
    if way:length() > 7 then return false end
    local ahead = vec3(math.sin(self.yaw), 0, math.cos(self.yaw)) -- the robot's face is toward +Z
    if way:normalized():dot(ahead) < 0.3 then return false end
    local hit = iroha.physics.raycast(from, way, 7, {ignore = self.body})
    return hit ~= nil and hit.entity == other.body
end

-- The two ------------------------------------------------------------------------------------------

local guard = Walker.new("guard", {-6, 0, 0.2}, 1.4, "red")
local visitor = Walker.new("visitor", {6, 0, 5}, 1.7, "green")
local round = {vec3(-6, 0, 0.2), vec3(6, 0, 0.2), vec3(6, 0, 5), vec3(-6, 0, 5)}
local stop, seen = 1, 0
local state = "patrol"

local function stroll() visitor:goTo(origin + {math.random(-7, 7), 0, math.random(-6, 6)}) end
stroll()
guard:goTo(origin + round[stop])

local function become(what)
    iroha.log.info("guard:", state, "->", what)
    state = what
    alarm(what == "chase")
    guard.speed = what == "chase" and 3.4 or 1.4
end

local function resume()
    become("patrol")
    guard:goTo(origin + round[stop])
    visitor.speed = 1.7
    stroll()
end

iroha.on("update", function(dt)
    if dt == 0 then return end -- paused
    local guardThere, visitorThere = guard:update(dt), visitor:update(dt)
    if visitorThere and state ~= "caught" then stroll() end

    if state == "patrol" then
        if guardThere then
            stop = stop % #round + 1
            guard:goTo(origin + round[stop])
        end
        if guard:sees(visitor) then
            seen = iroha.time()
            visitor.speed = 2.6
            become("chase")
        end
    elseif state == "chase" then
        guard:goTo(visitor.body.position)
        if guard:sees(visitor) then seen = iroha.time() end
        if guard.body:distanceTo(visitor.body) < 1 then
            become("caught")
            guard:goTo(nil)
            visitor:goTo(nil)
            guard.body:play("wave", {loop = false, layer = 1, stopAtEnd = true})
        elseif iroha.time() - seen > 3 then
            resume() -- lost
        end
    end
end)

-- They part when the guard has waved.
guard.body:on("animationEnd", function(clip)
    if clip == "wave" and state == "caught" then iroha.after(0.5, resume) end
end)
