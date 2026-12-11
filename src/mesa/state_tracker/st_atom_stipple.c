/**************************************************************************
 * 
 * Copyright 2007 VMware, Inc.
 * All Rights Reserved.
 * 
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sub license, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 * 
 * The above copyright notice and this permission notice (including the
 * next paragraph) shall be included in all copies or substantial portions
 * of the Software.
 * 
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
 * OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT.
 * IN NO EVENT SHALL VMWARE AND/OR ITS SUPPLIERS BE LIABLE FOR
 * ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 * 
 **************************************************************************/

 /*
  * \brief polygon stipple state
  *
  * Authors:
  *   Brian Paul
  */
 

#include <assert.h>

#include "st_context.h"
#include "st_rotation.h"
#include "st_atom.h"
#include "main/framebuffer.h"
#include "pipe/p_context.h"
#include "pipe/p_defines.h"
#include "util/u_pstipple.h"


/**
 * OpenGL's polygon stipple is indexed with window coordinates in which
 * the origin (0,0) is the lower-left corner of the window.
 * With Gallium, the origin is the upper-left corner of the window.
 * To convert GL's polygon stipple to what gallium expects we need to
 * invert the pattern vertically and rotate the stipple rows according
 * to the window height.
 */
static void
invert_stipple(GLuint dest[32], const GLuint src[32], GLuint winHeight)
{
   GLuint i;

   for (i = 0; i < 32; i++) {
      dest[i] = src[(winHeight - 1 - i) & 0x1f];
   }
}


/**
 * Lay the GL pattern out for a pre-rotated window (st_rotation.h): the
 * driver indexes the pattern with physical surface coordinates.
 */
static void
rotate_stipple(GLuint dest[32], const GLuint src[32], unsigned rot,
               unsigned w, unsigned h)
{
   const GLuint bit31 = 1u << 31;
   for (unsigned gy = 0; gy < 32; gy++) {
      dest[gy] = 0;
      for (unsigned gx = 0; gx < 32; gx++) {
         /* physical pixel -> GL window pixel (mod 32) */
         unsigned x, y;
         switch (rot) {
         case 1: x = gy; y = gx; break;
         case 2: x = w - 1 - gx; y = gy; break;
         default: x = w - 1 - gy; y = h - 1 - gx; break;
         }
         if (src[y & 0x1f] & (bit31 >> (x & 0x1f)))
            dest[gy] |= bit31 >> gx;
      }
   }
}

/** Update the stipple when the pattern or window height changes */
void
st_update_polygon_stipple( struct st_context *st )
{
   const struct gl_context *ctx = st->ctx;
   const GLuint sz = sizeof(st->state.poly_stipple);
   assert(sz == sizeof(ctx->PolygonStipple));

   const unsigned rot = _mesa_fb_rotation(ctx->DrawBuffer);
   const unsigned layout[3] = {
      /* unrotated layouts keep the existing (pattern-only) update rule */
      rot,
      rot ? ctx->DrawBuffer->Width : 0,
      rot ? ctx->DrawBuffer->Height : 0,
   };

   if (memcmp(st->state.poly_stipple, ctx->PolygonStipple, sz) ||
       memcmp(st->state.poly_stipple_layout, layout, sizeof(layout)) ||
       (st->emulate_polygon_stipple && !st->pstipple.texture)) {
      /* state has changed */
      struct pipe_poly_stipple newStipple;

      memcpy(st->state.poly_stipple, ctx->PolygonStipple, sz);
      memcpy(st->state.poly_stipple_layout, layout, sizeof(layout));

      if (rot && st->emulate_polygon_stipple) {
         /* the emulation samples with logical (FBO-convention) fragment
          * coordinates, see st_nir_lower_fb_rotation_fs()
          */
         memcpy(newStipple.stipple, ctx->PolygonStipple, sizeof(newStipple.stipple));
      } else if (rot) {
         rotate_stipple(newStipple.stipple, ctx->PolygonStipple, rot,
                        ctx->DrawBuffer->Width, ctx->DrawBuffer->Height);
      } else if (!ctx->DrawBuffer->FlipY) {
         memcpy(newStipple.stipple, ctx->PolygonStipple, sizeof(newStipple.stipple));
      } else {
         invert_stipple(newStipple.stipple, ctx->PolygonStipple,
                        ctx->DrawBuffer->Height);
      }

      if (!st->emulate_polygon_stipple) {
         st->pipe->set_polygon_stipple(st->pipe, &newStipple);
      } else {
         /* The driver doesn't support polygon stipple, so we emulate it by
          * sampling a stipple texture in the fragment shader (see
          * nir_lower_pstipple_fs).  Keep that texture's contents up to date;
          * st_atom_texture.c / st_atom_sampler.c bind it for stippled draws.
          */
         if (!st->pstipple.texture) {
            st->pstipple.texture =
               util_pstipple_create_stipple_texture(st->pipe, newStipple.stipple);
         } else {
            util_pstipple_update_stipple_texture(st->pipe, st->pstipple.texture,
                                                 newStipple.stipple);
         }

         if (!st->pstipple.sampler_view) {
            st->pstipple.sampler_view =
               util_pstipple_create_sampler_view(st->pipe, st->pstipple.texture);
         }
      }
   }
}
