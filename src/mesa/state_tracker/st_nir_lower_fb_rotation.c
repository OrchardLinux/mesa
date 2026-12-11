/*
 * Copyright 2026 Orchard contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * Shader side of GL pre-rotation (see st_rotation.h for the coordinate
 * systems).  These passes only run for variants made while the draw
 * framebuffer is a pre-rotated window, so unrotated rendering keeps its NIR.
 *
 * Last vertex stage: clip-space x/y of every gl_Position store are mapped by
 * P = A * diag(1, s), s = -1 for GL_UPPER_LEFT clip control; the viewport
 * (st_atom_viewport.c) supplies the matching positive scale.  A position
 * captured by transform feedback keeps its unrotated value: it is stored
 * again to a free generic slot that takes over the XFB info.
 *
 * Fragment stage: gallium delivers physical values; the pass turns them
 * into the logical GL window values an unflipped FBO would see (the
 * WPOS/PNTC transform uniforms use their FBO values for a rotated window,
 * see prog_statevars.c):
 *  - frag coord xy:   (x, y) = A^-1 * (G - b)
 *  - derivatives:     d/dx = A00 ddx + A10 ddy,  d/dy = A01 ddx + A11 ddy
 *  - sample position: 0.5 + A^T (p - 0.5)
 *  - at_offset:       physical offset = A * offset
 *  - point coord:     0.5 + F A^T (p - 0.5), F = diag(1, -1) for an
 *                     upper-left sprite origin (the rasterizer delivers the
 *                     physical upper-left point coordinate)
 */

#include "st_nir.h"
#include "st_rotation.h"

#include "nir.h"
#include "nir_builder.h"
#include "util/u_dynarray.h"
#include "program/prog_statevars.h"

/* gl_Position, last vertex stage */

static nir_def *
rotate_xy(nir_builder *b, nir_def *x, nir_def *y, const int m[2])
{
   nir_def *r = m[0] ? (m[0] > 0 ? x : nir_fneg(b, x))
                     : (m[1] > 0 ? y : nir_fneg(b, y));
   return r;
}

static bool
is_pos_store(const nir_intrinsic_instr *intr)
{
   return (intr->intrinsic == nir_intrinsic_store_output ||
           intr->intrinsic == nir_intrinsic_store_per_view_output) &&
          nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_POS;
}

static bool
has_xfb(const nir_intrinsic_instr *intr)
{
   if (!nir_intrinsic_has_io_xfb(intr))
      return false;
   nir_io_xfb xfb = nir_intrinsic_io_xfb(intr);
   for (unsigned i = 0; i < ARRAY_SIZE(xfb.out); i++) {
      if (xfb.out[i].num_components)
         return true;
   }
   return false;
}

/* the x/y components a store writes, as a mask of the output's components */
static unsigned
xy_mask(const nir_intrinsic_instr *intr)
{
   return (nir_intrinsic_write_mask(intr) << nir_intrinsic_component(intr)) & 0x3;
}

/**
 * \p key: bits 0-1 the rotation (1..3), bit 2 GL_UPPER_LEFT clip control.
 *
 * gl_Position's x/y are rotated by P (see the top of the file).  A store that
 * writes x and y together is rewritten in place.  Otherwise (x and y written
 * by different stores) x/y go through a temporary, and one rotated x/y store
 * is emitted at the end of the shader, or before every EmitVertex of a
 * geometry shader.  A position captured by transform feedback is first
 * stored unrotated to a free generic slot that takes over the XFB info.
 */
bool
st_nir_lower_fb_rotation_position(nir_shader *nir, unsigned key)
{
   assert(nir->info.io_lowered);
   const unsigned rot = key & 3;
   if (!rot || !(nir->info.outputs_written & VARYING_BIT_POS))
      return false;

   int p[2][2];
   {
      int a[2][2];
      st_rotation_matrix(rot, a);
      const int s = key & 4 ? -1 : 1;
      for (unsigned r = 0; r < 2; r++) {
         p[r][0] = a[r][0];
         p[r][1] = a[r][1] * s;
      }
   }

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   struct util_dynarray stores;
   util_dynarray_init(&stores, NULL);
   bool any_xfb = false, split = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (!is_pos_store(intr))
            continue;
         util_dynarray_append(&stores, intr);
         any_xfb |= has_xfb(intr);
         const unsigned m = xy_mask(intr);
         split |= m && (m != 0x3 || nir_intrinsic_component(intr) != 0 ||
                        intr->intrinsic != nir_intrinsic_store_output);
      }
   }
   if (!util_dynarray_num_elements(&stores, nir_intrinsic_instr *)) {
      util_dynarray_fini(&stores);
      return false;
   }

   nir_builder b = nir_builder_create(impl);

   /* Transform feedback captures the GL (unrotated) position. */
   if (any_xfb) {
      int slot = -1;
      for (unsigned i = 0; i < 32; i++) {
         if (!(nir->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_VAR0 + i))) {
            slot = VARYING_SLOT_VAR0 + i;
            break;
         }
      }
      if (slot < 0) {
         /* 32 generic varyings plus a captured position: beyond what the
          * GL limits of this stack (MAX_VARYING_COMPONENTS) allow
          */
         mesa_loge("st: no free varying for the captured gl_Position");
      } else {
         const unsigned base = nir->num_outputs++;
         nir->info.outputs_written |= BITFIELD64_BIT(slot);
         util_dynarray_foreach(&stores, nir_intrinsic_instr *, it) {
            nir_intrinsic_instr *intr = *it;
            nir_intrinsic_instr *copy =
               nir_instr_as_intrinsic(nir_instr_clone(nir, &intr->instr));
            nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            sem.location = slot;
            nir_intrinsic_set_io_semantics(copy, sem);
            nir_intrinsic_set_base(copy, base);
            b.cursor = nir_before_instr(&intr->instr);
            nir_builder_instr_insert(&b, &copy->instr);
            if (nir_intrinsic_has_io_xfb(intr))
               nir_intrinsic_set_io_xfb(intr, (nir_io_xfb){0});
         }
      }
   }

   if (!split) {
      util_dynarray_foreach(&stores, nir_intrinsic_instr *, it) {
         nir_intrinsic_instr *intr = *it;
         if (!xy_mask(intr))
            continue;
         nir_def *value = intr->src[0].ssa;
         b.cursor = nir_before_instr(&intr->instr);
         nir_def *x = nir_channel(&b, value, 0);
         nir_def *y = nir_channel(&b, value, 1);
         nir_def *comps[NIR_MAX_VEC_COMPONENTS];
         for (unsigned i = 0; i < value->num_components; i++)
            comps[i] = nir_channel(&b, value, i);
         comps[0] = rotate_xy(&b, x, y, p[0]);
         comps[1] = rotate_xy(&b, x, y, p[1]);
         nir_src_rewrite(&intr->src[0], nir_vec(&b, comps, value->num_components));
      }
      util_dynarray_fini(&stores);
      nir_progress(true, impl, nir_metadata_control_flow);
      return true;
   }

   /* x and y written separately: gather them in a temporary */
   nir_intrinsic_instr *tpl = *util_dynarray_element(&stores, nir_intrinsic_instr *, 0);
   const unsigned tpl_base = nir_intrinsic_base(tpl);
   nir_io_semantics tpl_sem = nir_intrinsic_io_semantics(tpl);
   nir_variable *tmp = nir_local_variable_create(impl, glsl_vec_type(2), "pos_xy_prerot");

   util_dynarray_foreach(&stores, nir_intrinsic_instr *, it) {
      nir_intrinsic_instr *intr = *it;
      const unsigned m = xy_mask(intr);
      if (!m)
         continue;
      if (intr->intrinsic != nir_intrinsic_store_output) {
         mesa_loge("st: per-view gl_Position store not pre-rotated");
         continue;
      }
      const unsigned c = nir_intrinsic_component(intr);
      nir_def *value = intr->src[0].ssa;
      b.cursor = nir_before_instr(&intr->instr);
      nir_def *xy[2];
      for (unsigned k = 0; k < 2; k++)
         xy[k] = (m & (1 << k)) ? nir_channel(&b, value, k - c) : nir_imm_float(&b, 0.0f);
      nir_store_var(&b, tmp, nir_vec(&b, xy, 2), m);

      const unsigned rest = (nir_intrinsic_write_mask(intr) << c) & ~0x3u;
      if (rest)
         nir_intrinsic_set_write_mask(intr, rest >> c);
      else
         nir_instr_remove(&intr->instr);
   }
   util_dynarray_fini(&stores);

   /* one rotated x/y store per vertex */
   tpl_sem.no_varying = false;
   struct util_dynarray emits;
   util_dynarray_init(&emits, NULL);
   if (nir->info.stage == MESA_SHADER_GEOMETRY) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_emit_vertex ||
                intr->intrinsic == nir_intrinsic_emit_vertex_with_counter)
               util_dynarray_append(&emits, intr);
         }
      }
   }
   const unsigned n_emit = util_dynarray_num_elements(&emits, nir_intrinsic_instr *);
   for (unsigned e = 0; e < MAX2(n_emit, 1); e++) {
      if (n_emit)
         b.cursor = nir_before_instr(&(*util_dynarray_element(&emits, nir_intrinsic_instr *, e))->instr);
      else
         b.cursor = nir_after_impl(impl);
      nir_def *v = nir_load_var(&b, tmp);
      nir_def *x = nir_channel(&b, v, 0), *y = nir_channel(&b, v, 1);
      nir_def *r = nir_vec2(&b, rotate_xy(&b, x, y, p[0]), rotate_xy(&b, x, y, p[1]));
      nir_store_output(&b, r, nir_imm_int(&b, 0), .base = tpl_base,
                       .component = 0, .write_mask = 0x3,
                       .src_type = nir_type_float32, .io_semantics = tpl_sem);
   }
   util_dynarray_fini(&emits);

   nir_progress(true, impl, nir_metadata_none);
   /* the temporary becomes SSA again */
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   return true;
}

/* Fragment stage */

struct fs_state {
   unsigned rot;
   int a[2][2];
   bool sprite_upper_left;
   nir_variable *fb_size;
};

/* (W, H) of the draw framebuffer (logical) */
static nir_def *
load_fb_size(nir_builder *b, struct fs_state *state, unsigned bit_size)
{
   nir_def *size = nir_channels(b, nir_load_var(b, state->fb_size), 0x3);
   size = nir_fadd_imm(b, size, 1.0); /* STATE_FB_SIZE holds W-1, H-1 */
   return nir_f2fN(b, size, bit_size);
}

/* 0.5 + M * (p - 0.5) for a signed permutation M */
static nir_def *
permute_unit(nir_builder *b, nir_def *p, const int m[2][2])
{
   nir_def *c = nir_fadd_imm(b, p, -0.5);
   nir_def *x = nir_channel(b, c, 0), *y = nir_channel(b, c, 1);
   nir_def *rx = rotate_xy(b, x, y, m[0]);
   nir_def *ry = rotate_xy(b, x, y, m[1]);
   return nir_fadd_imm(b, nir_vec2(b, rx, ry), 0.5);
}

static nir_def *
replace_xy(nir_builder *b, nir_def *v, nir_def *xy)
{
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < v->num_components; i++)
      comps[i] = nir_channel(b, v, i);
   comps[0] = nir_channel(b, xy, 0);
   comps[1] = nir_channel(b, xy, 1);
   return nir_vec(b, comps, v->num_components);
}

/* logical (x, y) from physical frag coord xy */
static nir_def *
logical_xy(nir_builder *b, struct fs_state *state, nir_def *gx, nir_def *gy)
{
   nir_def *size = load_fb_size(b, state, gx->bit_size);
   nir_def *w = nir_channel(b, size, 0), *h = nir_channel(b, size, 1);
   nir_def *x, *y;
   switch (state->rot) {
   case 1: x = gy; y = gx; break;
   case 2: x = nir_fsub(b, w, gx); y = gy; break;
   default: x = nir_fsub(b, w, gy); y = nir_fsub(b, h, gx); break;
   }
   return nir_vec2(b, x, y);
}

/*
 * gl_FragCoord read as a POS input (drivers without fs_position_is_sysval):
 * the load may cover only some components, so load x/y again whole.
 */
static bool
lower_pos_input(nir_builder *b, struct fs_state *state, nir_intrinsic_instr *intr)
{
   const unsigned c = nir_intrinsic_component(intr);
   const unsigned n = intr->def.num_components;
   if (c > 1)
      return false;

   nir_intrinsic_instr *xy =
      nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
   xy->num_components = 2;
   xy->def.num_components = 2;
   nir_intrinsic_set_component(xy, 0);
   /* before the original, so this pass doesn't visit the copy */
   b->cursor = nir_before_instr(&intr->instr);
   nir_builder_instr_insert(b, &xy->instr);
   b->cursor = nir_after_instr(&intr->instr);

   nir_def *l = logical_xy(b, state, nir_channel(b, &xy->def, 0),
                           nir_channel(b, &xy->def, 1));
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < n; i++) {
      const unsigned comp = c + i;
      comps[i] = comp < 2 ? nir_channel(b, l, comp) : nir_channel(b, &intr->def, i);
   }
   nir_def_rewrite_uses_after(&intr->def, nir_vec(b, comps, n));
   return true;
}

static bool
is_pntc_input(nir_intrinsic_instr *intr)
{
   return (intr->intrinsic == nir_intrinsic_load_interpolated_input ||
           intr->intrinsic == nir_intrinsic_load_input) &&
          nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_PNTC;
}

static bool
lower_fs_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct fs_state *state = data;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_frag_coord:
   case nir_intrinsic_load_frag_coord_xy: {
      b->cursor = nir_after_instr(&intr->instr);
      nir_def *gx = nir_channel(b, &intr->def, 0);
      nir_def *gy = nir_channel(b, &intr->def, 1);
      nir_def *res = replace_xy(b, &intr->def, logical_xy(b, state, gx, gy));
      nir_def_rewrite_uses_after(&intr->def, res);
      return true;
   }

   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_fine:
   case nir_intrinsic_ddy_coarse: {
      const bool is_x = intr->intrinsic == nir_intrinsic_ddx ||
                        intr->intrinsic == nir_intrinsic_ddx_fine ||
                        intr->intrinsic == nir_intrinsic_ddx_coarse;
      /* column of A: d/dx_logical = A[0][c] d/dGx + A[1][c] d/dGy */
      const unsigned c = is_x ? 0 : 1;
      const bool phys_x = state->a[0][c] != 0;
      const int sign = phys_x ? state->a[0][c] : state->a[1][c];
      nir_intrinsic_op op;
      switch (intr->intrinsic) {
      case nir_intrinsic_ddx:
      case nir_intrinsic_ddy:
         op = phys_x ? nir_intrinsic_ddx : nir_intrinsic_ddy;
         break;
      case nir_intrinsic_ddx_fine:
      case nir_intrinsic_ddy_fine:
         op = phys_x ? nir_intrinsic_ddx_fine : nir_intrinsic_ddy_fine;
         break;
      default:
         op = phys_x ? nir_intrinsic_ddx_coarse : nir_intrinsic_ddy_coarse;
         break;
      }
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *d = nir_build_deriv(b, intr->src[0].ssa, op);
      if (sign < 0)
         d = nir_fneg(b, d);
      nir_def_replace(&intr->def, d);
      return true;
   }

   case nir_intrinsic_load_sample_pos: {
      b->cursor = nir_after_instr(&intr->instr);
      int at[2][2] = {
         { state->a[0][0], state->a[1][0] },
         { state->a[0][1], state->a[1][1] },
      };
      nir_def *res = permute_unit(b, nir_channels(b, &intr->def, 0x3), at);
      nir_def_rewrite_uses_after(&intr->def, replace_xy(b, &intr->def, res));
      return true;
   }

   case nir_intrinsic_load_barycentric_at_offset: {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *off = intr->src[0].ssa;
      nir_def *x = nir_channel(b, off, 0), *y = nir_channel(b, off, 1);
      nir_def *px = rotate_xy(b, x, y, state->a[0]);
      nir_def *py = rotate_xy(b, x, y, state->a[1]);
      nir_src_rewrite(&intr->src[0], nir_vec2(b, px, py));
      return true;
   }

   case nir_intrinsic_load_point_coord:
   case nir_intrinsic_load_interpolated_input:
   case nir_intrinsic_load_input: {
      if (intr->intrinsic != nir_intrinsic_load_point_coord &&
          nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_POS) {
         b->cursor = nir_after_instr(&intr->instr);
         return lower_pos_input(b, state, intr);
      }
      if (intr->intrinsic != nir_intrinsic_load_point_coord &&
          !is_pntc_input(intr))
         return false;
      /* the load may cover only one component: read x/y whole */
      const unsigned c = intr->intrinsic == nir_intrinsic_load_point_coord ?
                         0 : nir_intrinsic_component(intr);
      const unsigned n = intr->def.num_components;
      nir_def *pc;
      if (c == 0 && n >= 2) {
         b->cursor = nir_after_instr(&intr->instr);
         pc = nir_channels(b, &intr->def, 0x3);
      } else {
         if (c > 1)
            return false;
         nir_intrinsic_instr *xy =
            nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
         xy->num_components = 2;
         xy->def.num_components = 2;
         nir_intrinsic_set_component(xy, 0);
         b->cursor = nir_before_instr(&intr->instr);
         nir_builder_instr_insert(b, &xy->instr);
         b->cursor = nir_after_instr(&intr->instr);
         pc = &xy->def;
      }
      /* F * A^T */
      int m[2][2] = {
         { state->a[0][0], state->a[1][0] },
         { state->a[0][1], state->a[1][1] },
      };
      if (state->sprite_upper_left) {
         m[1][0] = -m[1][0];
         m[1][1] = -m[1][1];
      }
      nir_def *res = permute_unit(b, pc, m);
      nir_def *comps[NIR_MAX_VEC_COMPONENTS];
      for (unsigned i = 0; i < n; i++)
         comps[i] = c + i < 2 ? nir_channel(b, res, c + i) : nir_channel(b, &intr->def, i);
      nir_def_rewrite_uses_after(&intr->def, nir_vec(b, comps, n));
      return true;
   }

   default:
      return false;
   }
}

/**
 * \p key: bits 0-1 the rotation (1..3), bit 2 an upper-left sprite origin.
 */
bool
st_nir_lower_fb_rotation_fs(nir_shader *nir, unsigned key,
                            struct gl_program_parameter_list *params,
                            bool packed_driver_uniform_storage)
{
   assert(nir->info.stage == MESA_SHADER_FRAGMENT);
   const unsigned rot = key & 3;
   if (!rot)
      return false;

   static const gl_state_index16 fb_size_state[STATE_LENGTH] = {
      STATE_FB_SIZE
   };

   struct fs_state state = {
      .rot = rot,
      .sprite_upper_left = key & 4,
   };
   st_rotation_matrix(rot, state.a);
   state.fb_size = st_nir_state_variable_create(nir, glsl_vec4_type(), params,
                                                fb_size_state,
                                                "gl_FbSizeRotationMESA",
                                                packed_driver_uniform_storage);

   return nir_shader_intrinsics_pass(nir, lower_fs_instr,
                                     nir_metadata_control_flow, &state);
}
