/*
 * Copyright © 2026 Chris Durham
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_SHADER_CACHE_H
#define PVR_SHADER_CACHE_H

#include <stdbool.h>
#include <stdint.h>

#include "compiler/shader_enums.h"
#include "pco/pco.h"
#include "pco/pco_data.h"
#include "util/mesa-blake3.h"
#include "vk_pipeline_cache.h"

struct pvr_device;

/* What a pipeline keeps of one compiled stage. */
struct pvr_compiled_shader {
   pco_data data;

   uint32_t code_size;
   const void *code;
};

/* The stages of one pipeline, which are compiled and linked together. */
struct pvr_compiled_shaders {
   struct vk_pipeline_cache_object base;
   blake3_hash key;

   struct pvr_compiled_shader *stages[MESA_SHADER_COMPUTE + 1];
};

struct pvr_compiled_shaders *pvr_compiled_shaders_create(struct pvr_device *device,
                                                         const blake3_hash key);

bool pvr_compiled_shaders_add(struct pvr_compiled_shaders *shaders,
                              mesa_shader_stage stage,
                              pco_shader *shader);

struct pvr_compiled_shaders *pvr_compiled_shaders_lookup(struct pvr_device *device,
                                                         struct vk_pipeline_cache *cache,
                                                         const blake3_hash key);

struct pvr_compiled_shaders *pvr_compiled_shaders_insert(struct pvr_device *device,
                                                         struct vk_pipeline_cache *cache,
                                                         struct pvr_compiled_shaders *shaders);

void pvr_compiled_shaders_unref(struct pvr_device *device,
                                struct pvr_compiled_shaders *shaders);

#endif /* PVR_SHADER_CACHE_H */
