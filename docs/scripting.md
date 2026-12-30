# Lua scripting reference

What the engine gives to Lua scripts. How an application adds it to its own Lua state is in
[hooks.md, section 30](hooks.md#30-lua-scripts).

Everything is in one global table, `iroha` (the application may name it differently). Parts the
application did not give are missing: test with `if iroha.sound then`.

```lua
local npc = iroha.scene.spawn("robot", {position = {3, 0, 5}})
npc:setCharacter{height = 1.7}
npc:walk({0, 0, -1.5})
npc:play("walk")

npc:on("touch", function(other, contact)
    if other and other.name == "player" then npc:play("wave", {loop = false}) end
end)

iroha.every(0.5, function()
    local hit = iroha.physics.raycast(npc.position + {0, 1.5, 0}, npc.forward, 10, {ignore = npc})
    if hit and hit.entity then iroha.log.info(npc.name, "sees", hit.entity.name) end
end)
```

**Units** are those of the engine: meters, seconds, kilograms, radians (`math.rad(90)`). +Y is up. An
entity's `forward` is its -Z, as for cameras and lights; many models face +Z.

**Options** in braces are tables with names. All can be left out unless noted. A name that does not
exist is an error that lists the right ones, so typing mistakes show.

**Errors.** A wrong argument raises a Lua error with the line of the script; `pcall` catches it. An error
in a function the engine called (an event, a timer) goes to the log with its traceback, once and not every
frame, and the others go on.

## Vectors and rotations

Wherever a vector is wanted, `{1, 2, 3}`, `{x = 1, y = 2, z = 3}`, an `iroha.vec3` or any object with `x`, `y`
and `z` will do, so an application's own vector type works too.

| | |
|---|---|
| `iroha.vec3(x, y, z)`, `iroha.vec3()`, `iroha.vec3(v)` | A vector. `.x .y .z`; `+ - * /`, `==`, unary `-`; `tostring`. `v * w` multiplies each part. |
| `v:length()`, `v:normalized()`, `v:dot(w)`, `v:cross(w)`, `v:distance(w)`, `v:lerp(w, t)` | |
| `iroha.angles(pitch, yaw, roll)` | A rotation: about X, Y and Z, yaw first. |
| `iroha.axisAngle(axis, angle)`, `iroha.facing(direction)`, `iroha.quat(x, y, z, w)` | Others. `facing` turns -Z to the direction. |
| `q * r`, `q * v`, `q:inverse()`, `q:slerp(r, t)`, `q:angles()`, `.x .y .z .w` | `q * v` turns a vector. |

Both are values and do not change: `e.position.x = 5` is an error. Write
`e.position = {5, e.position.y, e.position.z}`.

## iroha.scene

| | |
|---|---|
| `find(name)`, `findAll(name)` | The first entity of that name (or nil), or a list of all. Searches the whole scene: keep the result. |
| `entity(id)` | The entity with an `id`, or nil. |
| `roots()` | A list of the entities without a parent. |
| `create(name, {position, rotation, angles, scale, parent})` | A new, empty entity. `scale`: a number or a vector. |
| `spawn(model, {position, rotation, angles, scale, parent, name})` | An instance of a model the application knows by that name. |
| `camera()`, `setCamera(entity)` | The one the picture is taken from. |

## Entities

The same entity is always the same value, so it compares with `==` and works as a key:
`mood[npc] = "angry"`. After it is destroyed, only `valid`, `id` and `destroy` still work.

| Field | |
|---|---|
| `valid`, `id` | Whether it still exists; a number for the application or a saved game (of this run only). Read-only. |
| `name` | |
| `position`, `rotation`, `angles`, `scale` | Relative to the parent. `angles` is the rotation as (pitch, yaw, roll). |
| `worldPosition` | |
| `worldRotation`, `forward`, `right`, `up` | In the world. Read-only. |
| `parent` | An entity or nil. Setting it keeps the entity where it is. |
| `visible`, `castShadows` | Of its meshes and those below it: a whole model at once. |
| `visibleToCamera`, `visibleInReflections` | The same: false leaves it out of the camera's view alone (its shadow and mirror image stay), or out of ray-traced reflections alone. |
| `velocity`, `angularVelocity`, `mass` | With a body or as a character. `mass` is read-only, and nil before the first physics step. |

| Method | |
|---|---|
| `destroy()` | With all its children. |
| `children()`, `child(name)` | A list; the first of that name anywhere below it. |
| `move(v)`, `rotate(axis, angle)`, `lookAt(target)` | `target`: a point or an entity. |
| `distanceTo(target)`, `toWorld(point)`, `toLocal(point)` | |
| `on(event, function)` | See [events](#events-and-time). |
| `setMesh(mesh, material)`, `setMaterial(material)` | By the application's names. `setMesh(nil)` removes it. |
| `setLight{type, color, intensity, range, innerAngle, outerAngle, castShadows, radius}` | Adds or changes a light: what is left out stays. `type`: `"point"`, `"spot"`, `"directional"`. `setLight(nil)` removes it, `light()` reads it. |
| `setCamera{fov, zNear, zFar, aperture, shutter, iso, focus}` | Adds or changes a camera. |
| `setMorph(target, weight)` | A morph target by name or number, of all meshes below it. |

A name of the script's own cannot be set on an entity (`npc.mood = 1` is an error). But `iroha.Entity` holds the
methods, and takes more of them:

```lua
function iroha.Entity:greet() iroha.log.info("I am " .. self.name) end
```

### Animation

On the entity `spawn` returned, if the model has clips.

| | |
|---|---|
| `play(clip, {fade, loop, speed, weight, time, layer, stopAtEnd, matchPhase, restart})` | Cross-fade to a clip (0.2 s). Playing it already: it goes on. `layer = 1` plays over the others, `stopAtEnd` fades it out when it ends, `matchPhase` keeps step (walk to run). |
| `stop(clip, fade)` | Without a clip: all. |
| `animations()` | The names of its clips. |
| `animation(clip)` | nil, or `{time, duration, speed, weight, paused, finished}`. |
| `setAnimation(clip, {time, speed, weight, paused})` | While it plays. |

### Bodies and characters

For a scene with physics. A new body is solid from the next physics step on; `push` and joints wait for it.

| | |
|---|---|
| `setBody{...}`, `setBody(nil)` | Makes it solid. `type`: `"static"` (default), `"kinematic"` (moved by you), `"dynamic"`. `shape`: `"box"` with `size`, `"ball"` with `radius`, `"capsule"` or `"cylinder"` with `radius` and `height` (whole), or `geometry = "name"`; none: a box around the mesh. The entity's scale applies on top. Also `offset`, `mass` or `density`, `friction`, `bounce`, `gravity` (a factor), `linearDamping`, `angularDamping`, `velocity`, `angularVelocity`, `layer` (0 to 15), `sensor`, `continuous` (for fast things), `canSleep`, `lockRotation`, `surface`. |
| `push(impulse, point)` | At once, in N·s: mass x speed. Without a point: at its center. |
| `addForce(force, point)`, `addTorque(torque)` | For the next step only: call it in `"fixedUpdate"`. |
| `touching()`, `touches(other)` | What it touches now. |
| `setCharacter{radius, height, maxSlope, stepHeight, mass, strength, acceleration, airAcceleration, layer}` | Someone on foot; the entity's position is that of the feet. `setCharacter(nil)` removes it. |
| `walk(velocity)` | Until told otherwise; `walk()` stops. |
| `jump(speed)` | 4.5 m/s, the default, is a meter high. Only from the ground. |
| `swim(floating)`, `setHeight(height)` | Without gravity (then `walk` also goes up and down); duck (false: no room to stand up). |
| `character()` | nil, or `{velocity, height, onGround, sliding, groundNormal, ground, surface}`. |

### Vehicles

| | |
|---|---|
| `setVehicle{wheels = {...}, ...}`, `setVehicle(nil)` | Needs a dynamic body first, whose shape is the chassis without the wheels. |
| `drive(throttle, steer, brake, handBrake)` | Until told otherwise. `throttle` -1 (back) to 1, `steer` -1 (left) to 1, the brakes 0 to 1. `drive()` lets go of everything. |
| `shift(gear)` | By hand: -1 = reverse, 0 = neutral, 1 = first. `shift()`: automatic again. |
| `setLamps{{kind = "head", entity = e}, ...}`, `setLamps(nil)` | `kind`: `"head"`, `"tail"`, `"reverse"`, `"left"`, `"right"`. `entity` or `position`, `color`, `glow`, `intensity`, `castShadows`. |
| `lamps{on = true, highBeam = false, indicator = "left"}` | Switches them; `indicator`: `"off"`, `"left"`, `"right"`, `"hazard"`. `lamps()` reads it. |
| `setDamage{parts = {{entity = e, kind = "glass"}, ...}, ...}`, `setDamage(nil)` | Crashes break it, from now on; needs a dynamic body. A part: `entity`, `kind` (`"panel"`, `"glass"`), `toughness`, `mass`, `hinge`, `axis`, `opens`. The rest: `toughness`, `yield`, `maxDent`, `wheels`, `engine`, `engineRadius`, `lostLife`: [hooks.md](hooks.md#damage). The app says which meshes can bend. |
| `damage()` | nil, or `{taken, engine, partsLost, wheels = {{flat, bent, lost}, ...}}`. |
| `repair()`, `dent(point, direction, depth, radius)` | As new; a blow by hand, in meters. |
| `vehicle()` | nil, or `{speed, rpm, gear, shifting, throttle, brake, steer, wheelsOnGround, slide, surface}`. |

```lua
car:setBody{type = "dynamic", shape = "box", size = {1.7, 0.6, 4}, offset = {0, 0.65, 0}, mass = 1200, massOffset = {0, -0.25, 0}}
car:setVehicle{torque = 250, wheels = {
    {entity = car:child("wheel_fl"), steer = 0.6}, {entity = car:child("wheel_fr"), steer = 0.6},
    {entity = car:child("wheel_rl"), drive = 1, handBrake = 1}, {entity = car:child("wheel_rr"), drive = 1, handBrake = 1}}}
car:drive(1)
```

A wheel has an `entity` (below the vehicle) that shows it, from which `position`, `radius` and `width` are measured, or these
three; and `drive`, `steer` (radians), `brake`, `handBrake`, `grip`, `springFrequency`, `springDamping`, `travelUp`,
`travelDown`, `suspension`, `mass`. The vehicle: `forward` (`"-z"`, the default, `"+z"`, `"+x"`, `"-x"`), `torque`, `idleRpm`,
`maxRpm`, `gears` (a list), `reverseGear`, `finalDrive`, `shiftUpRpm`, `shiftDownRpm`, `shiftTime`, `brake`, `handBrake`,
`antiRoll`, `drag`, `downforce`, `steerTime`, `steerAssist`, `antiLock`, `antiSpin`, `antiSkid`, `hold`, `leans`, `maxLean`, `softGround` (true: wheels sink into snow, sand and dirt). What they mean:
[hooks.md](hooks.md#vehicles).

### Trains

For a scene with a railway (`Scene::setRailway`). Tracks and switches: [`iroha.rail`](#iroharail).

| | |
|---|---|
| `setRailCar{track = "main", distance = 60, ...}`, `setRailCar(nil)` | Puts it on the rails, its middle `distance` meters from the start of the track; `reversed = true`: facing back. Give it a `"kinematic"` body first if it should be solid. |
| `driveTrain(throttle, brake)`, `driveTrain{...}`, `driveTrain()` | From this car, for the whole train, until told otherwise: `throttle` -1 to 1, `brake` 0 to 1. The table also takes `speed` (keep it, m/s), `engineBrake`, `emergency`, `sand`. Without anything: nobody drives. |
| `railCar()` | nil, or `{speed, acceleration, throttle, force, brake, slip, side, grade, radius, derailed, track, distance, reversed, front, rear}`; `front` and `rear` are the cars coupled to it. |
| `train()` | A list of all its cars, from front to rear. |
| `couple("rear", reach)`, `uncouple("rear", brake)` | Or `"front"`. False if there is nothing. `brake = false`: what is let go rolls on. |
| `derail()`, `placeOnRails(track, distance, reversed)` | Off, and (back) on. |

```lua
loco:setBody{type = "kinematic", shape = "box", size = {2.8, 3.2, 18}, offset = {0, 2.2, 0}}
loco:setRailCar{track = "main", distance = 60, mass = 80000, power = 2e6, force = 2.5e5, wheels = wheels, bogieEntities = bogies}
loco:driveTrain{speed = 15}
loco:on("rail", function(e) if e.kind == "derailed" then print("oh no") end end)
```

Measured from the meshes unless given: `length`, `width`, `middle`, `rail`, `bogies` (a list of meters from the origin), `wheelRadius`. The rest: `forward`, `mass`,
`centerHeight`, `power`, `force`, `maxSpeed`, `throttleTime`, `driven`, `brake`, `brakeTime`, `brakeDelay`, `rolling`, `drag`, `slack`, `strength`, `autoCouple`, `sway`,
`tilt`, `clamped`. What they mean: [hooks.md](hooks.md#trains).

### Ragdolls

| | |
|---|---|
| `setRagdoll{mass, stiffness, friction, bounce, forward, layer, solid}`, `setRagdoll(nil)` | Lets a model with bones go limp when told to; everything is measured from it. False if it has no bones. |
| `goLimp{bone, muscles, velocity, off}` | It falls, as fast as it moved. `bone`: only this one and what is below it. `muscles`: 0 = limp (default), 1 = holds the animation's pose about as well as a person. `off`: an entity it does not collide with, e.g. the motorcycle it is thrown from. |
| `hit(impulse)`, `hit(impulse, "head")`, `hit(impulse, point)` | A blow to the hips, a bone, or the part closest to a point, once it is limp. |
| `setMuscles(strength)` | While limp. |
| `recover(seconds)` | Up again where it lies, into the animation that plays (default 0.5 s). |
| `ragdoll()` | nil, or `{limp, whole, recovering, still, position, upright, faceUp, facing}`. `still`: seconds since it came to rest. |

```lua
npc:setCharacter{}
npc:setRagdoll{mass = 75}
npc:on("touch", function(other, contact)
    if npc:ragdoll().limp or contact.sensor or contact.speed < 5 or contact.mass < 3 then return end
    npc:goLimp()                                                   -- run over, or hit by something
    npc:hit(contact.normal * contact.speed * 5, contact.position)
end)
iroha.on("update", function()
    if npc:ragdoll().still > 1.5 then npc:recover(0.8) end
end)
```

While all of it is limp, the entity follows the hips, `walk` waits, and `velocity` is that of the hips. More:
[hooks.md](hooks.md#ragdolls).

A `surface` is one of `"grass" "dirt" "sand" "gravel" "stone" "wood" "metal" "snow" "water"`.

### Cloth

| | |
|---|---|
| `iroha.scene.cloth(name, {width, height, ...})` | A new entity: a sheet that hangs down from its position, facing +Z. |
| `cloth()` | nil, or `{active, vertices, pins, touching, stretch, speed, center}`. |
| `hold(point, by, breakForce)` | Take hold of it at the vertex closest to a point (world); `by`: an entity with a body, else the world. |
| `letGo(point, radius)` | Free what is held there (default 0.1 m); `letGo()`: everywhere. Returns how many vertices came off. |
| `pushCloth(impulse, point, radius)` | A blow, in N·s. |

```lua
flag = iroha.scene.cloth("flag", {width = 3, height = 2, cell = 0.1, fabric = "nylon", pins = "left", material = "red",
                                  position = pole.worldPosition + {1.5, 7, 0}})
```

`fabric`: `"cotton"` (default), `"silk"`, `"nylon"`, `"jersey"`, `"wool"`, `"denim"`, `"leather"`, `"canvas"`, `"rubber"`; `weight`, `stretch`, `shear`, `bend`,
`damping`, `friction` and `air` change it. `pins`: `"top"` (default), `"bottom"`, `"left"`, `"right"`, `"corners"`, `"none"`, or places on it, `{{0, 0}, {1, 0}}`
(across and down, 0 to 1). `by`: the entity that holds them. Also `cell` (size of its mesh, 0.07 m), `breakForce` (N), `selfCollision`, `iterations`,
`thickness`, `wind`, `gravity`, `layer`, `canSleep`, `parent`, `rotation`, `angles`, `scale`. What they mean: [hooks.md](hooks.md#cloth).

### Clothes

| | |
|---|---|
| `dress(model, garment, {over, sewnAbove, loose, ...})` | The part `garment` of a character that was spawned from `model` moves like cloth. |
| `clothes(garment)` | nil, or what `cloth()` returns. |
| `setClothes(garment, {active, range})` | `active = false`: skinned like the rest of it. |
| `undress(garment)` | For good. False if it is not worn. |

```lua
hero = iroha.scene.spawn("hero")
hero:dress("hero", "skirt", {over = "body", fabric = "wool", sewnAbove = 1.0, loose = 0.5})
hero:dress("hero", "cape", {over = {"body", "skirt"}, sewnAbove = 1.4, loose = 0.9, vertices = 400, range = 30})
```

Parts go by the names of the model's nodes. `over`: what is worn or bare beneath. `loose` (0.3): how far it may get from the skin, m; with `sewnAbove`, a height in the
model, it holds there and gets looser over the next `within` (0.3) m below. Also `shape`, `inertia`, `vertices`, `range`, `fabric` and its
values, `thickness`, `iterations`, `selfCollision`, `wind`, `gravity`, `layer`. The application must set `LuaApiDesc::modelData`. What they mean:
[hooks.md](hooks.md#clothes).

### Sound

| | |
|---|---|
| `playSound(name, options)` | Once, where the entity is now. Options as for `iroha.sound.play`. |
| `setSound{sound, volume, pitch, loop, playing, fade, bus, minDistance, maxDistance, rolloff, reverb, doppler, priority}` | A sound that stays with it. What is left out stays; `sound` is needed the first time. `setSound(nil)` removes it. |

## iroha.physics

| | |
|---|---|
| `raycast(origin, direction, distance, filter)` | nil, or the first hit: `{entity, position, normal, distance, surface}`, and `bone` (a name) of a ragdoll. `entity` is nil if the application made the body without one. |
| `ballcast(origin, radius, direction, distance, filter)` | The same with a thick ray. |
| `inBall(center, radius, filter)`, `inBox(center, size, rotation, filter)` | A list of the entities there. |
| `gravity()`, `setGravity(v)` | |
| `joint{type, a, b, anchor, axis, min, max, ...}` | Joins `a` to `b`, or to the world without `b`. `type`: `"point"` (default), `"fixed"`, `"hinge"`, `"slider"`, `"distance"`, `"cone"`. `anchor` is in the world (default: at `a`). Also `anchorB`, `coneAngle`, `springFrequency`, `springDamping`, `friction`, `breakForce`, `collide`: as in `JointDesc`. |

A `filter` is `{ignore = entity, layers = {0, 2}, sensors = true, cloth = true}`; without `cloth`, rays pass through it.

A joint has `valid()`, `value()` (angle, position or distance; nil once it is gone), `motor(speed, strength)`,
`moveTo(value, strength)`, `release()` (motor off), `onBreak(function)` and `remove()`.

## iroha.rail

For a scene with a railway. Tracks and switches go by their names. An end of a track is `{"name", "start"}` or `{"name", "end"}`.

| | |
|---|---|
| `addTrack(name, points, {loop, cantSpeed, gauge, roughness, open})` | A smooth curve through the points, on top of the rails. `open`: no buffers at its ends. |
| `show(name, {rails, sleepers, bed, solid})` | An entity that shows it; the first three are names of materials. Make its switches first. |
| `connect(a, b)` | Trains go on from the end of `a` to the start of `b`, or between other ends. False if they do not meet. |
| `split(name, distance)` | Cut it in two; returns the name of the second part. |
| `addSwitch(name, stem, {a, b, ...})` | From the end of `stem` to the start of one of the others. |
| `setSwitch(name, 2)`, `switch(name)` | Counted from 1. False while a car stands on it. `switch` returns the branch, and whether it is occupied. |
| `length(name)`, `at(name, distance)`, `nearest(point, reach)` | `at`: position, direction, up. `nearest`: the track and the distance along it, or nil. |
| `grip(value)` | Of wheels on rails: dry 0.3, wet 0.18. Without a value: reads it. |

## iroha.sound

| | |
|---|---|
| `play(name, {...})` | Returns the playing sound. Options: `volume`, `pitch`, `pitchVariation`, `volumeVariation`, `pan`, `loop`, `fadeIn`, `delay`, `startAt`, `bus`, `position`, `minDistance`, `maxDistance`, `rolloff`, `reverb`, `doppler`, `priority`, `finished` (a function: it played to its end). |
| `volume(bus)`, `setVolume(bus, v)` | Without a bus: the master volume. Buses: `"effects" "music" "ambience" "speech" "interface"`. |
| `stopAll(bus, fade)` | Without a bus: every sound, `stopAll(fade)`. |

A playing sound has `playing()`, `stop(fade)`, `pause(paused)`, `setVolume(v, seconds)`, `setPitch(p)`,
`setPosition(v)` and `time()`. Keeping it is not necessary.

## iroha.input

`down(key)`, `pressed(key)` and `released(key)`; the last two are true for one frame. `mouseDown(button)`,
`mousePressed(button)`, `mouseReleased(button)` (`"left"`, the default, `"middle"`, `"right"`, `"x1"`, `"x2"`).
`mousePosition()`, `mouseMotion()` and `mouseWheel()` return two numbers.

Keys are named after their place on a US keyboard, in any case: `"A"` to `"Z"`, `"0"` to `"9"`, `"F1"` to `"F12"`,
`"Space" "Return" "Escape" "Tab" "Backspace" "Up" "Down" "Left" "Right" "LeftShift" "LeftCtrl" "LeftAlt" "LeftSuper"` (and
`Right...`), `"Insert" "Delete" "Home" "End" "PageUp" "PageDown" "CapsLock" "ScrollLock" "PrintScreen" "Pause"`, `"Minus" "Equals"
"LeftBracket" "RightBracket" "Backslash" "Semicolon" "Apostrophe" "Grave" "Comma" "Period" "Slash"`, and `"Kp0"` to `"Kp9"`,
`"KpEnter" "KpPlus" "KpMinus" "KpMultiply" "KpDivide" "KpPeriod"`.

## iroha.world

| | |
|---|---|
| `wind()`, `setWind{speed, direction, gusts, gustSize, turbulence}` | m/s; `direction` in degrees, as `Wind::direction`: 0 blows toward +X, 90 toward +Z. |
| `sky()`, `setSky{zenith, horizon, ground, intensity, ambient}` | Colors and brightness of the procedural sky. |
| `cloudDensity(point)`, `cloudSunlight(point)`, `cloudTransmittance(from, to)` | How thick the cloud is there (1/m), and shares of light that get through: see [hooks.md](hooks.md#clouds). |
| `waterDepth(point)` | Meters under water, 0 = not. Only if the application gave it. |

## Events and time

| | |
|---|---|
| `iroha.on(event, function)` | See below. |
| `iroha.after(seconds, function)`, `iroha.every(seconds, function)` | Once; again and again (0: every frame). |
| `iroha.time()`, `iroha.delta()` | Seconds of game time since the start, and of this frame. They stand still while the game is paused. |
| `iroha.log.debug(...)`, `.info(...)`, `.warn(...)`, `.error(...)` | Like `print`, to the engine's log. |

`on`, `after`, `every` and `onBreak` return a handle with `remove()` and `active()`.

| Event | On | The function gets |
|---|---|---|
| `"update"` | `iroha` | `dt`, once per frame |
| `"fixedUpdate"` | `iroha` | `dt`, after each physics step |
| `"touch"` | an entity | `other` (nil if it has no entity), `{position, normal, speed, mass, surface, sensor}`: `normal` points toward this entity, `speed` is how hard they met (m/s), `surface` is the other's |
| | `iroha` | `a`, `b` and the same: every touch in the scene; `normal` points from `a` to `b`, `surface` is `b`'s |
| `"touchEnd"` | both | the same without the details, only `{sensor}` |
| `"rail"` | an entity, or `iroha.on` | `{kind, entity, other, position, speed}`; `kind`: `"coupled"`, `"uncoupled"`, `"couplerBroke"`, `"bumped"`, `"collided"`, `"derailed"`, `"obstacle"`, `"switchForced"` |
| `"damage"` | an entity, or `iroha.on` | `{kind, entity, part, position, normal, strength, surface}`; `kind`: `"blow"`, `"scrape"`, `"partLoose"`, `"partLost"`, `"glassBroke"`, `"lampBroke"`, `"wheelBent"`, `"tireBurst"`, `"wheelLost"`, `"engineDied"` |
| `"animationEnd"` | an entity | the clip's name, when one that does not loop is over |
| `"destroy"` | an entity | the entity, which is gone by then |

A sensor (`setBody{sensor = true}`) lets things through and tells of them with `"touch"` and `"touchEnd"`: a trigger zone.
When an entity is destroyed, its listeners go with it.
