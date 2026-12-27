/*
 * Copyright © 2026 Chris Durham
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_USC_TEMPLATE_H
#define PVR_USC_TEMPLATE_H

/**
 * \file pvr_usc_template.h
 *
 * \brief Internal shaders compiled once per shape and reused by every pass.
 *
 * What changes from one pass to the next (a clear colour, a target's PBE words)
 * is an immediate in the code. It is not part of the shape: it is written into a
 * copy of the code, so the compiler does not run again for it.
 */

#include <stdbool.h>
#include <stdint.h>

#include "pco/pco.h"
#include "pvr_mrt.h"
#include "util/list.h"
#include "util/simple_mtx.h"

struct pvr_device_info;

/* Two PBE state words for each of an end of tile's emits. */
#define PVR_USC_TEMPLATE_MAX_WORDS (PVR_MAX_COLOR_ATTACHMENTS * 2)

/* The largest code with words to fill in, for the caller's copy. */
#define PVR_USC_TEMPLATE_MAX_FILLED_SIZE 1024

enum pvr_usc_template_kind {
   PVR_USC_TEMPLATE_EOT,
   PVR_USC_TEMPLATE_A7_CLEAR,
   PVR_USC_TEMPLATE_LOAD_OP,
};

/* Compared with memcmp(): zero it before filling it in. */
struct pvr_usc_template_key {
   uint32_t kind;
   uint32_t word_count;

   /* What pvr_uscgen_loadop() reads. */
   struct {
      uint32_t a7_f16;
      uint32_t clear_mask;
      uint32_t load_mask;
      uint32_t view_3d_mask;
      uint32_t msaa_mask;
      int32_t depth_clear_to_reg;
      struct {
         uint32_t format;
         uint32_t type;
         uint32_t size;
         uint32_t start;
         uint32_t offset;
      } rts[PVR_LOAD_OP_CLEARS_LOADS_MAX_RTS];
   } load_op;
};

struct pvr_usc_template {
   struct list_head link;
   struct pvr_usc_template_key key;

   uint32_t temps;
   uint32_t entry_offset;
   bool phase_change;

   /* Load ops: the registers the shader expects. */
   uint32_t const_shareds_count;
   uint32_t shareds_count;
   uint32_t num_tile_buffers;

   /* Where each word goes in the code. */
   uint32_t word_offsets[PVR_USC_TEMPLATE_MAX_WORDS];

   uint32_t size;
   uint8_t code[];
};

/* Templates stay until the device goes, so a returned one needs no lock. */
struct pvr_usc_templates {
   simple_mtx_t lock;
   struct list_head list;
};

void pvr_usc_templates_init(struct pvr_usc_templates *templates);
void pvr_usc_templates_finish(struct pvr_usc_templates *templates);

/* These return NULL when out of memory or when the code can't be filled in. */
const struct pvr_usc_template *
pvr_usc_template_eot(struct pvr_usc_templates *templates,
                     pco_ctx *ctx,
                     const struct pvr_device_info *dev_info,
                     unsigned emit_count);

const struct pvr_usc_template *
pvr_usc_template_a7_clear(struct pvr_usc_templates *templates,
                          pco_ctx *ctx,
                          unsigned word_count);

const struct pvr_usc_template *
pvr_usc_template_load_op(struct pvr_usc_templates *templates,
                         pco_ctx *ctx,
                         struct pvr_load_op *load_op);

void pvr_usc_template_fill(const struct pvr_usc_template *tmpl,
                           const uint32_t *words,
                           uint8_t code[static PVR_USC_TEMPLATE_MAX_FILLED_SIZE]);

#endif /* PVR_USC_TEMPLATE_H */
