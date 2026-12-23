// Single translation unit that compiles miniaudio, with stb_vorbis for Ogg Vorbis.
// Compiled without warnings (engine/CMakeLists.txt).

#define STB_VORBIS_HEADER_ONLY
#include <stb_vorbis.c> // before miniaudio, which looks for its include guard

#define MINIAUDIO_IMPLEMENTATION
#include "audio/miniaudio.hpp"

#undef STB_VORBIS_HEADER_ONLY
#include <stb_vorbis.c> // last: it defines short macro names
