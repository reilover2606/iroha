#pragma once

// miniaudio with the engine's options: every file that uses it must see the same ones.

#define MA_NO_ENCODING
#define MA_NO_GENERATION

#if defined(_MSC_VER)
    #pragma warning(push, 0)
#endif
#include <miniaudio.h>
#if defined(_MSC_VER)
    #pragma warning(pop)
#endif
