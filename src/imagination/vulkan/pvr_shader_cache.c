/*
 * Copyright © 2026 Chris Durham
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Compiled shaders as objects of the runtime's pipeline cache, which keeps
 * them in the application's VkPipelineCache and in Mesa's disk cache. Both are
 * bound to this build of the driver (pipelineCacheUUID, disk_cache_create()),
 * so the structs are stored as they are.
 */

#include "pvr_shader_cache.h"

#include <string.h>

#include "compiler/nir/nir_xfb_info.h"
#include "pvr_device.h"
#include "util/blob.h"
#include "util/ralloc.h"

static const struct vk_pipeline_cache_object_ops pvr_compiled_shaders_ops;

static struct pvr_compiled_shaders *
to_compiled_shaders(struct vk_pipeline_cache_object *object)
{
   return container_of(object, struct pvr_compiled_shaders, base);
}

struct pvr_compiled_shaders *
pvr_compiled_shaders_create(struct pvr_device *device, const blake3_hash key)
{
   struct pvr_compiled_shaders *shaders =
      rzalloc(NULL, struct pvr_compiled_shaders);
   if (!shaders)
      return NULL;

   memcpy(shaders->key, key, sizeof(shaders->key));
   vk_pipeline_cache_object_init(&device->vk,
                                 &shaders->base,
                                 &pvr_compiled_shaders_ops,
                                 shaders->key,
                                 sizeof(shaders->key));

   return shaders;
}

/* Takes over what the shader's data points to. */
bool pvr_compiled_shaders_add(struct pvr_compiled_shaders *shaders,
                              mesa_shader_stage stage,
                              pco_shader *shader)
{
   struct pvr_compiled_shader *out =
      rzalloc(shaders, struct pvr_compiled_shader);
   pco_data *data = pco_shader_data(shader);

   for (unsigned u = 0; u < ARRAY_SIZE(data->common.desc_sets); ++u) {
      if (data->common.desc_sets[u].bindings)
         ralloc_steal(shaders, data->common.desc_sets[u].bindings);
   }

   if (stage == MESA_SHADER_VERTEX && data->vs.xfb_info)
      ralloc_steal(shaders, data->vs.xfb_info);

   if (!out)
      return false;

   out->data = *data;
   out->code_size = pco_shader_binary_size(shader);
   out->code =
      ralloc_memdup(out, pco_shader_binary_data(shader), out->code_size);
   shaders->stages[stage] = out;

   return out->code != NULL;
}

static bool
pvr_compiled_shaders_serialize(struct vk_pipeline_cache_object *object,
                               struct blob *blob)
{
   const struct pvr_compiled_shaders *shaders = to_compiled_shaders(object);

   for (unsigned stage = 0; stage < ARRAY_SIZE(shaders->stages); ++stage) {
      const struct pvr_compiled_shader *shader = shaders->stages[stage];

      blob_write_uint32(blob, shader != NULL);
      if (!shader)
         continue;

      pco_data data = shader->data;
      const nir_xfb_info *xfb_info = NULL;

      if (stage == MESA_SHADER_VERTEX) {
         xfb_info = data.vs.xfb_info;
         data.vs.xfb_info = NULL;
      }

      for (unsigned u = 0; u < ARRAY_SIZE(data.common.desc_sets); ++u)
         data.common.desc_sets[u].bindings = NULL;

      blob_write_bytes(blob, &data, sizeof(data));
      blob_write_uint32(blob, shader->code_size);
      blob_write_bytes(blob, shader->code, shader->code_size);

      const uint32_t xfb_size =
         xfb_info ? nir_xfb_info_size(xfb_info->output_count) : 0;
      blob_write_uint32(blob, xfb_size);
      if (xfb_size)
         blob_write_bytes(blob, xfb_info, xfb_size);

      for (unsigned u = 0; u < ARRAY_SIZE(data.common.desc_sets); ++u) {
         const pco_descriptor_set_data *set = &shader->data.common.desc_sets[u];

         if (set->binding_count)
            blob_write_bytes(blob,
                             set->bindings,
                             set->binding_count * sizeof(*set->bindings));
      }
   }

   return !blob->out_of_memory;
}

static struct vk_pipeline_cache_object *
pvr_compiled_shaders_deserialize(struct vk_pipeline_cache *cache,
                                 const void *key_data,
                                 size_t key_size,
                                 struct blob_reader *blob)
{
   struct pvr_device *device =
      container_of(cache->base.device, struct pvr_device, vk);
   struct pvr_compiled_shaders *shaders;

   assert(key_size == sizeof(shaders->key));
   shaders = pvr_compiled_shaders_create(device, key_data);
   if (!shaders)
      return NULL;

   for (unsigned stage = 0; stage < ARRAY_SIZE(shaders->stages); ++stage) {
      if (!blob_read_uint32(blob))
         continue;

      struct pvr_compiled_shader *shader =
         rzalloc(shaders, struct pvr_compiled_shader);
      if (!shader)
         goto fail;

      blob_copy_bytes(blob, &shader->data, sizeof(shader->data));

      const uint32_t code_size = blob_read_uint32(blob);
      const void *code = blob_read_bytes(blob, code_size);
      const uint32_t xfb_size = blob_read_uint32(blob);
      const void *xfb_info = xfb_size ? blob_read_bytes(blob, xfb_size) : NULL;
      if (blob->overrun)
         goto fail;

      shader->code_size = code_size;
      shader->code = ralloc_memdup(shader, code, code_size);
      if (!shader->code)
         goto fail;

      if (xfb_size) {
         shader->data.vs.xfb_info = ralloc_memdup(shader, xfb_info, xfb_size);
         if (!shader->data.vs.xfb_info)
            goto fail;
      }

      for (unsigned u = 0; u < ARRAY_SIZE(shader->data.common.desc_sets); ++u) {
         pco_descriptor_set_data *set = &shader->data.common.desc_sets[u];
         const size_t size = set->binding_count * sizeof(*set->bindings);

         if (!size)
            continue;

         const void *bindings = blob_read_bytes(blob, size);
         if (!bindings)
            goto fail;

         set->bindings = ralloc_memdup(shader, bindings, size);
         if (!set->bindings)
            goto fail;
      }

      shaders->stages[stage] = shader;
   }

   if (blob->overrun || blob->current != blob->end)
      goto fail;

   return &shaders->base;

fail:
   ralloc_free(shaders);
   return NULL;
}

static void pvr_compiled_shaders_destroy(struct vk_device *device,
                                         struct vk_pipeline_cache_object *object)
{
   vk_pipeline_cache_object_finish(object);
   ralloc_free(to_compiled_shaders(object));
}

static const struct vk_pipeline_cache_object_ops pvr_compiled_shaders_ops = {
   .serialize = pvr_compiled_shaders_serialize,
   .deserialize = pvr_compiled_shaders_deserialize,
   .destroy = pvr_compiled_shaders_destroy,
};

struct pvr_compiled_shaders *
pvr_compiled_shaders_lookup(struct pvr_device *device,
                            struct vk_pipeline_cache *cache,
                            const blake3_hash key)
{
   struct vk_pipeline_cache_object *object =
      vk_pipeline_cache_lookup_object(cache ? cache : device->vk.mem_cache,
                                      key,
                                      sizeof(blake3_hash),
                                      &pvr_compiled_shaders_ops,
                                      NULL);

   return object ? to_compiled_shaders(object) : NULL;
}

/* Consumes the reference to the shaders and returns one to the cached ones. */
struct pvr_compiled_shaders *
pvr_compiled_shaders_insert(struct pvr_device *device,
                            struct vk_pipeline_cache *cache,
                            struct pvr_compiled_shaders *shaders)
{
   return to_compiled_shaders(
      vk_pipeline_cache_add_object(cache ? cache : device->vk.mem_cache,
                                   &shaders->base));
}

void pvr_compiled_shaders_unref(struct pvr_device *device,
                                struct pvr_compiled_shaders *shaders)
{
   vk_pipeline_cache_object_unref(&device->vk, &shaders->base);
}
