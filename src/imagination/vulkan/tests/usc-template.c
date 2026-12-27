/*
 * Copyright © 2026 Chris Durham
 *
 * SPDX-License-Identifier: MIT
 */

/* A filled-in template must be the code the compiler gives for the same words. */

#include <stdio.h>
#include <string.h>

#include "pco/pco.h"
#include "pco/pco_data.h"
#include "pvr_device_info.h"
#include "pvr_usc.h"
#include "pvr_usc_template.h"
#include "util/ralloc.h"

static unsigned failures;

#define CHECK(cond, ...)                 \
   do {                                  \
      if (!(cond)) {                     \
         failures++;                     \
         fprintf(stderr, __VA_ARGS__);   \
         fputc('\n', stderr);            \
      }                                  \
   } while (0)

static void check_same(const char *what,
                       const struct pvr_usc_template *tmpl,
                       const void *code,
                       pco_shader *ref)
{
   const pco_data *data = pco_shader_data(ref);

   CHECK(tmpl->size == pco_shader_binary_size(ref) &&
            !memcmp(code, pco_shader_binary_data(ref), tmpl->size),
         "%s: the code differs from the compiler's", what);
   CHECK(tmpl->temps == data->common.temps &&
            tmpl->entry_offset == data->common.entry_offset &&
            tmpl->phase_change == data->fs.uses.phase_change,
         "%s: the shader data differs from the compiler's", what);
}

/* Not in PCO's constant registers, which would give other code. */
static void next_words(uint32_t *words, unsigned count)
{
   static uint32_t seed = 0x12345679;

   for (unsigned i = 0; i < count; i++) {
      seed = seed * 1664525 + 1013904223;
      words[i] = seed | 0x00010100;
   }
}

static void test_words(pco_ctx *ctx, const struct pvr_device_info *dev_info)
{
   uint8_t code[PVR_USC_TEMPLATE_MAX_FILLED_SIZE];
   uint32_t words[PVR_USC_TEMPLATE_MAX_WORDS];
   struct pvr_usc_templates templates;

   pvr_usc_templates_init(&templates);

   for (unsigned emits = 1; emits <= PVR_MAX_COLOR_ATTACHMENTS; emits++) {
      const struct pvr_usc_template *tmpl =
         pvr_usc_template_eot(&templates, ctx, dev_info, emits);

      CHECK(tmpl, "end of tile, %u emits: no template", emits);
      for (unsigned i = 0; tmpl && i < 16; i++) {
         struct pvr_eot_props props = { .emit_count = emits,
                                        .state_words = words };

         next_words(words, emits * 2);
         pvr_usc_template_fill(tmpl, words, code);

         pco_shader *ref = pvr_usc_eot(ctx, &props, dev_info);
         check_same("end of tile", tmpl, code, ref);
         ralloc_free(ref);
      }
      CHECK(tmpl == pvr_usc_template_eot(&templates, ctx, dev_info, emits),
            "end of tile, %u emits: compiled again", emits);
   }

   for (unsigned count = 1; count <= 2; count++) {
      const struct pvr_usc_template *tmpl =
         pvr_usc_template_a7_clear(&templates, ctx, count);

      CHECK(tmpl, "clear, %u words: no template", count);
      for (unsigned i = 0; tmpl && i < 16; i++) {
         next_words(words, count);
         pvr_usc_template_fill(tmpl, words, code);

         pco_shader *ref = pvr_usc_a7_clear(ctx, words, count);
         check_same("clear", tmpl, code, ref);
         ralloc_free(ref);
      }
      CHECK(tmpl == pvr_usc_template_a7_clear(&templates, ctx, count),
            "clear, %u words: compiled again", count);
   }

   pvr_usc_templates_finish(&templates);
}

static void test_load_op(pco_ctx *ctx, bool a7)
{
   static const VkFormat formats[] = {
      VK_FORMAT_B8G8R8A8_UNORM,
      VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_FORMAT_R32_UINT,
   };
   const struct pvr_usc_template *seen[ARRAY_SIZE(formats) * 2];
   struct pvr_usc_templates templates;
   unsigned count = 0;

   pvr_usc_templates_init(&templates);

   for (unsigned f = 0; f < ARRAY_SIZE(formats); f++) {
      for (unsigned load = 0; load < 2; load++) {
         struct usc_mrt_resource res = {
            .type = USC_MRT_RESOURCE_TYPE_OUTPUT_REG,
            .intermediate_size = 4,
         };
         struct usc_mrt_setup setup = {
            .num_render_targets = 1,
            .num_output_regs = 2,
            .mrt_resources = &res,
         };
         struct pvr_load_op op = { .a7_f16 = a7 };

         op.clears_loads_state.rt_clear_mask = !load;
         op.clears_loads_state.rt_load_mask = load;
         op.clears_loads_state.dest_vk_format[0] = formats[f];
         op.clears_loads_state.depth_clear_to_reg = PVR_NO_DEPTH_CLEAR_TO_REG;
         op.clears_loads_state.mrt_setup = &setup;

         struct pvr_load_op ref_op = op;
         const struct pvr_usc_template *tmpl =
            pvr_usc_template_load_op(&templates, ctx, &op);

         CHECK(tmpl, "load op: no template");
         if (!tmpl)
            continue;

         pco_shader *ref = pvr_uscgen_loadop(ctx, &ref_op);
         check_same("load op", tmpl, tmpl->code, ref);
         ralloc_free(ref);
         CHECK(tmpl->shareds_count == ref_op.shareds_count &&
                  tmpl->const_shareds_count == ref_op.const_shareds_count &&
                  tmpl->num_tile_buffers == ref_op.num_tile_buffers,
               "load op: the register counts differ");
         CHECK(tmpl == pvr_usc_template_load_op(&templates, ctx, &op),
               "load op: compiled again");

         for (unsigned i = 0; i < count; i++)
            CHECK(seen[i] != tmpl, "load op: one template for two shapes");
         seen[count++] = tmpl;
      }
   }

   pvr_usc_templates_finish(&templates);
}

int main(void)
{
   static const struct {
      uint64_t bvnc;
      bool a7;
   } devices[] = {
      { PVR_BVNC_PACK(1, 70, 4, 3), true }, /* Apple A7 */
      { PVR_BVNC_PACK(36, 53, 104, 796), false }, /* BXS-4-64 */
   };

   glsl_type_singleton_init_or_ref();

   for (unsigned i = 0; i < ARRAY_SIZE(devices); i++) {
      struct pvr_device_runtime_info runtime_info = { 0 };
      struct pvr_device_info info;

      if (pvr_device_info_init(&info, devices[i].bvnc)) {
         fprintf(stderr, "device %u is not known\n", i);
         return 1;
      }

      pco_ctx *ctx = pco_ctx_create(&info, &runtime_info, NULL);
      test_words(ctx, &info);
      test_load_op(ctx, devices[i].a7);
      ralloc_free(ctx);
   }

   glsl_type_singleton_decref();

   printf("%u failures\n", failures);
   return failures != 0;
}
