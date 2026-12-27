/*
 * Copyright © 2026 Chris Durham
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pvr_usc_template.c
 *
 * \brief Internal shaders compiled once per shape and reused by every pass.
 */

#include <stdlib.h>
#include <string.h>

#include "hwdef/rogue_hw_defs.h"
#include "pco/pco_data.h"
#include "pvr_usc.h"
#include "pvr_usc_template.h"
#include "util/bitscan.h"
#include "util/log.h"
#include "util/ralloc.h"

static_assert(ROGUE_NUM_PBESTATE_STATE_WORDS == 2,
              "pvr_usc_eot() takes two state words per emit");

/* A word to compile with and then find in the code: no constant register holds
 * it (pco_const_imms.c), or it would not be an immediate.
 */
static uint32_t placeholder(unsigned word)
{
   return 0xa5c396e0 + word;
}

static void write_word(uint8_t *code, uint32_t word)
{
   /* PCO encodes a 32-bit immediate low byte first. */
   for (unsigned i = 0; i < 4; i++)
      code[i] = word >> (8 * i);
}

static bool find_word(const uint8_t *code,
                      uint32_t size,
                      uint32_t word,
                      uint32_t *offset_out)
{
   uint8_t bytes[4];
   unsigned found = 0;

   write_word(bytes, word);
   for (uint32_t i = 0; i + sizeof(bytes) <= size; i++) {
      if (!memcmp(code + i, bytes, sizeof(bytes))) {
         *offset_out = i;
         found++;
      }
   }

   return found == 1;
}

void pvr_usc_templates_init(struct pvr_usc_templates *templates)
{
   simple_mtx_init(&templates->lock, mtx_plain);
   list_inithead(&templates->list);
}

void pvr_usc_templates_finish(struct pvr_usc_templates *templates)
{
   list_for_each_entry_safe (struct pvr_usc_template,
                             tmpl,
                             &templates->list,
                             link) {
      free(tmpl);
   }
   simple_mtx_destroy(&templates->lock);
}

static struct pvr_usc_template *
template_create(const struct pvr_usc_template_key *key, pco_shader *shader)
{
   const pco_data *data = pco_shader_data(shader);
   const uint32_t size = pco_shader_binary_size(shader);
   struct pvr_usc_template *tmpl = calloc(1, sizeof(*tmpl) + size);

   if (!tmpl)
      return NULL;

   tmpl->key = *key;
   tmpl->temps = data->common.temps;
   tmpl->entry_offset = data->common.entry_offset;
   tmpl->phase_change = data->fs.uses.phase_change;
   tmpl->size = size;
   memcpy(tmpl->code, pco_shader_binary_data(shader), size);

   for (unsigned i = 0; i < key->word_count; i++) {
      if (size > PVR_USC_TEMPLATE_MAX_FILLED_SIZE ||
          !find_word(tmpl->code, size, placeholder(i), &tmpl->word_offsets[i])) {
         mesa_loge("pvr: word %u of internal shader %u can't be filled in",
                   i,
                   key->kind);
         free(tmpl);
         return NULL;
      }
   }

   return tmpl;
}

static const struct pvr_usc_template *
template_get(struct pvr_usc_templates *templates,
             const struct pvr_usc_template_key *key,
             pco_ctx *ctx,
             const struct pvr_device_info *dev_info,
             struct pvr_load_op *load_op)
{
   uint32_t words[PVR_USC_TEMPLATE_MAX_WORDS];
   struct pvr_usc_template *tmpl = NULL;
   pco_shader *shader = NULL;

   simple_mtx_lock(&templates->lock);

   list_for_each_entry (struct pvr_usc_template, it, &templates->list, link) {
      if (!memcmp(&it->key, key, sizeof(*key))) {
         simple_mtx_unlock(&templates->lock);
         return it;
      }
   }

   assert(key->word_count <= ARRAY_SIZE(words));
   for (unsigned i = 0; i < key->word_count; i++)
      words[i] = placeholder(i);

   switch ((enum pvr_usc_template_kind)key->kind) {
   case PVR_USC_TEMPLATE_EOT: {
      struct pvr_eot_props props = {
         .emit_count = key->word_count / ROGUE_NUM_PBESTATE_STATE_WORDS,
         .state_words = words,
      };
      shader = pvr_usc_eot(ctx, &props, dev_info);
      break;
   }
   case PVR_USC_TEMPLATE_A7_CLEAR:
      shader = pvr_usc_a7_clear(ctx, words, key->word_count);
      break;
   case PVR_USC_TEMPLATE_LOAD_OP:
      shader = pvr_uscgen_loadop(ctx, load_op);
      break;
   }

   tmpl = template_create(key, shader);
   ralloc_free(shader);

   if (tmpl) {
      if (load_op) {
         tmpl->const_shareds_count = load_op->const_shareds_count;
         tmpl->shareds_count = load_op->shareds_count;
         tmpl->num_tile_buffers = load_op->num_tile_buffers;
      }
      list_add(&tmpl->link, &templates->list);
   }

   simple_mtx_unlock(&templates->lock);

   return tmpl;
}

const struct pvr_usc_template *
pvr_usc_template_eot(struct pvr_usc_templates *templates,
                     pco_ctx *ctx,
                     const struct pvr_device_info *dev_info,
                     unsigned emit_count)
{
   struct pvr_usc_template_key key;

   memset(&key, 0, sizeof(key));
   key.kind = PVR_USC_TEMPLATE_EOT;
   key.word_count = emit_count * ROGUE_NUM_PBESTATE_STATE_WORDS;

   return template_get(templates, &key, ctx, dev_info, NULL);
}

const struct pvr_usc_template *
pvr_usc_template_a7_clear(struct pvr_usc_templates *templates,
                          pco_ctx *ctx,
                          unsigned word_count)
{
   struct pvr_usc_template_key key;

   memset(&key, 0, sizeof(key));
   key.kind = PVR_USC_TEMPLATE_A7_CLEAR;
   key.word_count = word_count;

   return template_get(templates, &key, ctx, NULL, NULL);
}

const struct pvr_usc_template *
pvr_usc_template_load_op(struct pvr_usc_templates *templates,
                         pco_ctx *ctx,
                         struct pvr_load_op *load_op)
{
   const struct usc_mrt_setup *mrt_setup =
      load_op->clears_loads_state.mrt_setup;
   const int32_t depth_idx = load_op->clears_loads_state.depth_clear_to_reg;
   struct pvr_usc_template_key key;
   uint32_t rt_mask;

   memset(&key, 0, sizeof(key));
   key.kind = PVR_USC_TEMPLATE_LOAD_OP;
   key.load_op.a7_f16 = load_op->a7_f16;
   key.load_op.clear_mask = load_op->clears_loads_state.rt_clear_mask;
   key.load_op.load_mask = load_op->clears_loads_state.rt_load_mask;
   key.load_op.view_3d_mask = load_op->clears_loads_state.rt_2d_view_3d_mask;
   key.load_op.msaa_mask = load_op->clears_loads_state.unresolved_msaa_mask;
   key.load_op.depth_clear_to_reg = depth_idx;

   rt_mask = key.load_op.clear_mask | key.load_op.load_mask;
   if (depth_idx != PVR_NO_DEPTH_CLEAR_TO_REG)
      rt_mask |= BITFIELD_BIT(depth_idx);

   u_foreach_bit (i, rt_mask) {
      const struct usc_mrt_resource *res = &mrt_setup->mrt_resources[i];

      key.load_op.rts[i].format = load_op->clears_loads_state.dest_vk_format[i];
      key.load_op.rts[i].type = res->type;
      key.load_op.rts[i].size = res->intermediate_size;
      if (res->type == USC_MRT_RESOURCE_TYPE_OUTPUT_REG) {
         key.load_op.rts[i].start = res->reg.output_reg;
      } else {
         key.load_op.rts[i].start = res->mem.tile_buffer;
         key.load_op.rts[i].offset = res->mem.offset_dw;
      }
   }

   return template_get(templates, &key, ctx, NULL, load_op);
}

void pvr_usc_template_fill(const struct pvr_usc_template *tmpl,
                           const uint32_t *words,
                           uint8_t code[static PVR_USC_TEMPLATE_MAX_FILLED_SIZE])
{
   assert(tmpl->key.word_count);
   assert(tmpl->size <= PVR_USC_TEMPLATE_MAX_FILLED_SIZE);

   memcpy(code, tmpl->code, tmpl->size);
   for (unsigned i = 0; i < tmpl->key.word_count; i++)
      write_word(code + tmpl->word_offsets[i], words[i]);
}
