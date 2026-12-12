/*
 * Copyright 2026 Orchard contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * glBlitFramebuffer with a pre-rotated window framebuffer on either side
 * (st_rotation.h).  A pipe blit cannot swap axes, so:
 *  - color is drawn as one textured quad: the destination corners are
 *    mapped through the draw framebuffer's transform, the matching source
 *    corners through the read framebuffer's, so scaling, mirroring, filtering
 *    and any pair of rotations come out of the rasterizer; the clipped
 *    destination rect (buffer bounds + scissor) is the scissor;
 *  - depth/stencil (identical formats by GL rule, NEAREST only) are copied
 *    texel by texel through the rotation-aware renderbuffer mappings.
 */

#include "main/framebuffer.h"
#include "main/macros.h"
#include "main/renderbuffer.h"
#include "main/texobj.h"
#include "main/formats.h"
#include "main/glformats.h"

#include "st_cb_rotblit.h"
#include "st_context.h"
#include "st_rotation.h"
#include "st_texture.h"
#include "st_cb_texture.h"

#include "cso_cache/cso_context.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "tgsi/tgsi_from_mesa.h"
#include "util/format/u_format.h"
#include "util/u_draw_quad.h"
#include "util/u_inlines.h"
#include "util/u_sampler.h"
#include "util/u_simple_shaders.h"
#include "util/u_surface.h"
#include "util/u_upload_mgr.h"

#include <limits.h>
#include <math.h>

struct rotblit_src {
   struct pipe_resource *res;   /* referenced */
   enum pipe_format format;
   unsigned level, layer;
   const struct gl_framebuffer *fb;
   GLenum base_format;
   /* physical origin of res inside the source level (temp copies) */
   int ox, oy;
   unsigned width, height;      /* physical size of the sampled level */
};

static void *
rotblit_fs(struct st_context *st, enum pipe_format format)
{
   unsigned i = util_format_is_pure_uint(format) ? 1 :
                util_format_is_pure_sint(format) ? 2 : 0;
   if (!st->rotblit.fs[i]) {
      static const enum tgsi_return_type types[3] = {
         TGSI_RETURN_TYPE_FLOAT, TGSI_RETURN_TYPE_UINT, TGSI_RETURN_TYPE_SINT,
      };
      st->rotblit.fs[i] =
         util_make_fragment_tex_shader(st->pipe, TGSI_TEXTURE_2D, types[i],
                                       types[i], false, false);
   }
   return st->rotblit.fs[i];
}

static void *
rotblit_vs(struct st_context *st)
{
   if (!st->rotblit.vs) {
      const enum tgsi_semantic names[] = { TGSI_SEMANTIC_POSITION,
                                           TGSI_SEMANTIC_GENERIC };
      const unsigned indexes[] = { 0, 0 };
      st->rotblit.vs =
         util_make_vertex_passthrough_shader(st->pipe, 2, names, indexes, false);
   }
   return st->rotblit.vs;
}

void
st_destroy_rotblit(struct st_context *st)
{
   if (st->rotblit.vs)
      st->pipe->delete_vs_state(st->pipe, st->rotblit.vs);
   for (unsigned i = 0; i < ARRAY_SIZE(st->rotblit.fs); i++) {
      if (st->rotblit.fs[i])
         st->pipe->delete_fs_state(st->pipe, st->rotblit.fs[i]);
   }
   memset(&st->rotblit, 0, sizeof(st->rotblit));
}

/* physical bounding rect of the GL rect [x0,x1] x [y0,y1] of a source */
static void
src_physical_rect(const struct rotblit_src *src, float x0, float y0,
                  float x1, float y1, int *minx, int *miny, int *maxx, int *maxy)
{
   float ax, ay, bx, by;
   st_fb_map_point(src->fb, x0, y0, &ax, &ay);
   st_fb_map_point(src->fb, x1, y1, &bx, &by);
   *minx = CLAMP((int)floorf(MIN2(ax, bx)), 0, (int)src->width);
   *maxx = CLAMP((int)ceilf(MAX2(ax, bx)), 0, (int)src->width);
   *miny = CLAMP((int)floorf(MIN2(ay, by)), 0, (int)src->height);
   *maxy = CLAMP((int)ceilf(MAX2(ay, by)), 0, (int)src->height);
}

/**
 * Sources that a 2D sampler view can't read directly (multisampled, 3D,
 * cube, rect, 1D), and sources that are also the destination (a window to
 * window blit), are first copied 1:1 (resolving) into a temporary 2D
 * texture covering the region the quad samples.
 */
static bool
normalize_src(struct st_context *st, struct rotblit_src *src,
              GLint srcX0, GLint srcY0, GLint srcX1, GLint srcY1, bool force)
{
   struct pipe_resource *res = src->res;
   if (!force && res->nr_samples <= 1 &&
       (res->target == PIPE_TEXTURE_2D || res->target == PIPE_TEXTURE_2D_ARRAY))
      return true;

   int x0, y0, x1, y1;
   src_physical_rect(src, srcX0, srcY0, srcX1, srcY1, &x0, &y0, &x1, &y1);
   /* one texel of margin for linear filtering */
   x0 = MAX2(x0 - 1, 0);
   y0 = MAX2(y0 - 1, 0);
   x1 = MIN2(x1 + 1, (int)src->width);
   y1 = MIN2(y1 + 1, (int)src->height);
   if (x1 <= x0 || y1 <= y0)
      return false;

   struct pipe_resource templ = {0};
   templ.target = PIPE_TEXTURE_2D;
   templ.format = src->format;
   templ.width0 = x1 - x0;
   templ.height0 = y1 - y0;
   templ.depth0 = 1;
   templ.array_size = 1;
   templ.bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET;
   struct pipe_resource *tmp = st->screen->resource_create(st->screen, &templ);
   if (!tmp)
      return false;

   struct pipe_blit_info blit = {0};
   blit.src.resource = res;
   blit.src.format = src->format;
   blit.src.level = src->level;
   blit.src.box.x = x0;
   blit.src.box.y = y0;
   blit.src.box.z = src->layer;
   blit.src.box.width = x1 - x0;
   blit.src.box.height = y1 - y0;
   blit.src.box.depth = 1;
   blit.dst.resource = tmp;
   blit.dst.format = src->format;
   blit.dst.box = blit.src.box;
   blit.dst.box.x = blit.dst.box.y = blit.dst.box.z = 0;
   blit.mask = PIPE_MASK_RGBA;
   blit.filter = PIPE_TEX_FILTER_NEAREST;
   st->pipe->blit(st->pipe, &blit);

   pipe_resource_reference(&src->res, tmp);
   pipe_resource_reference(&tmp, NULL);
   src->level = 0;
   src->layer = 0;
   src->ox = x0;
   src->oy = y0;
   return true;
}

static void
draw_color(struct st_context *st, struct rotblit_src *src,
           const struct gl_framebuffer *drawFB, struct gl_renderbuffer *dstRb,
           enum pipe_format dst_format,
           GLint srcX0, GLint srcY0, GLint srcX1, GLint srcY1,
           GLint dstX0, GLint dstY0, GLint dstX1, GLint dstY1,
           const struct pipe_scissor_state *scissor, GLenum filter)
{
   struct pipe_context *pipe = st->pipe;
   struct cso_context *cso = st->cso_context;
   unsigned pw, ph;
   pipe_surface_size(&dstRb->surface, &pw, &ph);

   /* corners (x0,y0) (x1,y0) (x1,y1) (x0,y1) of both rects */
   const float dx[4] = { dstX0, dstX1, dstX1, dstX0 };
   const float dy[4] = { dstY0, dstY0, dstY1, dstY1 };
   const float sx[4] = { srcX0, srcX1, srcX1, srcX0 };
   const float sy[4] = { srcY0, srcY0, srcY1, srcY1 };
   const float tw = u_minify(src->res->width0, src->level);
   const float th = u_minify(src->res->height0, src->level);

   struct pipe_resource *vbuf = NULL;
   unsigned offset = 0;
   float *v = NULL;
   struct pipe_resource *releasebuf = NULL;
   u_upload_alloc(pipe->stream_uploader, 0, 4 * 2 * 4 * sizeof(float), 4,
                  &offset, &vbuf, &releasebuf, (void **)&v);
   if (!vbuf)
      return;
   for (unsigned i = 0; i < 4; i++) {
      float gx, gy, tx, ty;
      st_fb_map_point(drawFB, dx[i], dy[i], &gx, &gy);
      st_fb_map_point(src->fb, sx[i], sy[i], &tx, &ty);
      v[i * 8 + 0] = gx / pw * 2.0f - 1.0f;
      v[i * 8 + 1] = gy / ph * 2.0f - 1.0f;
      v[i * 8 + 2] = 0.0f;
      v[i * 8 + 3] = 1.0f;
      v[i * 8 + 4] = (tx - src->ox) / tw;
      v[i * 8 + 5] = (ty - src->oy) / th;
      v[i * 8 + 6] = 0.0f;
      v[i * 8 + 7] = 1.0f;
   }
   u_upload_unmap(pipe->stream_uploader);

   cso_save_state(cso, CSO_BIT_BLEND | CSO_BIT_DEPTH_STENCIL_ALPHA |
                       CSO_BIT_FRAGMENT_SAMPLERS | CSO_BIT_FRAMEBUFFER |
                       CSO_BIT_MIN_SAMPLES | CSO_BIT_RASTERIZER |
                       CSO_BIT_SAMPLE_MASK | CSO_BIT_STREAM_OUTPUTS |
                       CSO_BIT_VIEWPORT | CSO_BIT_PAUSE_QUERIES |
                       CSO_BIT_VERTEX_ELEMENTS | CSO_BIT_FRAGMENT_SHADER |
                       CSO_BITS_VERTEX_PIPE_SHADERS);

   struct pipe_framebuffer_state fb = {0};
   fb.width = pw;
   fb.height = ph;
   fb.nr_cbufs = 1;
   fb.cbufs[0] = dstRb->surface;
   fb.cbufs[0].format = dst_format;
   fb.samples = dstRb->texture->nr_samples;
   fb.layers = 1;
   cso_set_framebuffer(cso, &fb);

   struct pipe_blend_state blend = {0};
   blend.rt[0].colormask = PIPE_MASK_RGBA;
   cso_set_blend(cso, &blend);
   struct pipe_depth_stencil_alpha_state dsa = {0};
   cso_set_depth_stencil_alpha(cso, &dsa);

   struct pipe_rasterizer_state rs = {0};
   rs.half_pixel_center = 1;
   rs.scissor = 1;
   rs.depth_clip_near = rs.depth_clip_far = 1;
   rs.cull_face = PIPE_FACE_NONE;
   rs.fill_front = rs.fill_back = PIPE_POLYGON_MODE_FILL;
   cso_set_rasterizer(cso, &rs);
   cso_set_sample_mask(cso, ~0);
   cso_set_min_samples(cso, 1);
   cso_set_stream_outputs(cso, 0, NULL, NULL, 0);

   struct cso_velems_state velems = {0};
   velems.count = 2;
   for (unsigned i = 0; i < 2; i++) {
      velems.velems[i].src_offset = i * 4 * sizeof(float);
      velems.velems[i].src_format = PIPE_FORMAT_R32G32B32A32_FLOAT;
      velems.velems[i].src_stride = 8 * sizeof(float);
   }
   cso_set_vertex_elements(cso, &velems);

   struct pipe_viewport_state vp = {
      .scale = { pw * 0.5f, ph * 0.5f, 1.0f },
      .translate = { pw * 0.5f, ph * 0.5f, 0.0f },
      .swizzle_x = PIPE_VIEWPORT_SWIZZLE_POSITIVE_X,
      .swizzle_y = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Y,
      .swizzle_z = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Z,
      .swizzle_w = PIPE_VIEWPORT_SWIZZLE_POSITIVE_W,
   };
   cso_set_viewport(cso, &vp);
   pipe->set_scissor_states(pipe, 0, 1, scissor);

   const bool integer = util_format_is_pure_integer(src->format);
   struct pipe_sampler_state sampler = {0};
   sampler.wrap_s = sampler.wrap_t = sampler.wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE;
   sampler.min_img_filter = sampler.mag_img_filter =
      filter == GL_NEAREST || integer ? PIPE_TEX_FILTER_NEAREST : PIPE_TEX_FILTER_LINEAR;
   sampler.min_mip_filter = PIPE_TEX_MIPFILTER_NONE;
   const struct pipe_sampler_state *samplers[] = { &sampler };
   cso_set_samplers(cso, MESA_SHADER_FRAGMENT, 1, samplers);

   struct pipe_sampler_view templ;
   u_sampler_view_default_template(&templ, src->res, src->format);
   templ.target = PIPE_TEXTURE_2D;
   templ.u.tex.first_level = templ.u.tex.last_level = src->level;
   templ.u.tex.first_layer = templ.u.tex.last_layer = src->layer;
   if (src->base_format != dstRb->_BaseFormat) {
      /* as the pipe blit path: 0/1 for the components the source lacks */
      uint8_t map[6];
      _mesa_compute_component_mapping(src->base_format, dstRb->_BaseFormat, map);
      for (unsigned i = 0; i < 4; i++) {
         unsigned sw;
         if (map[i] == MESA_FORMAT_SWIZZLE_ZERO)
            sw = PIPE_SWIZZLE_0;
         else if (map[i] == MESA_FORMAT_SWIZZLE_ONE)
            sw = PIPE_SWIZZLE_1;
         else
            continue;
         switch (i) {
         case 0: templ.swizzle_r = sw; break;
         case 1: templ.swizzle_g = sw; break;
         case 2: templ.swizzle_b = sw; break;
         default: templ.swizzle_a = sw; break;
         }
      }
   }
   struct pipe_sampler_view *view = pipe->create_sampler_view(pipe, src->res, &templ);
   if (view) {
      pipe->set_sampler_views(pipe, MESA_SHADER_FRAGMENT, 0, 1, 0, &view);

      cso_set_vertex_shader_handle(cso, rotblit_vs(st));
      cso_set_tessctrl_shader_handle(cso, NULL);
      cso_set_tesseval_shader_handle(cso, NULL);
      cso_set_geometry_shader_handle(cso, NULL);
      cso_set_fragment_shader_handle(cso, rotblit_fs(st, src->format));

      util_draw_vertex_buffer(pipe, cso, vbuf, offset, MESA_PRIM_TRIANGLE_FAN,
                              4, 2);

      pipe->set_sampler_views(pipe, MESA_SHADER_FRAGMENT, 0, 0, 1, NULL);
      pipe_sampler_view_release(view);
   }
   pipe_resource_release(pipe, releasebuf);

   cso_restore_state(cso, 0);
   pipe->set_scissor_states(pipe, 0, 1, &st->state.scissor[0]);
   st_context_invalidate_state(st, ST_INVALIDATE_VERTEX_BUFFERS |
                                   ST_INVALIDATE_FS_SAMPLER_VIEWS |
                                   ST_INVALIDATE_FS_SAMPLERS);
}

/* GL window pixel -> physical texel of a (possibly rotated) renderbuffer
 * as _mesa_map_renderbuffer() lays it out: logical rows bottom-to-top.
 */
static void
copy_zs(struct gl_context *ctx, struct gl_renderbuffer *srcRb,
        struct gl_renderbuffer *dstRb, bool depth, bool stencil,
        GLint srcX0, GLint srcY0, GLint srcX1, GLint srcY1,
        GLint dstX0, GLint dstY0, GLint dstX1, GLint dstY1,
        const GLint clip[4], bool src_flip, bool dst_flip)
{
   const int cx0 = clip[0], cy0 = clip[1], cx1 = clip[2], cy1 = clip[3];
   if (cx1 <= cx0 || cy1 <= cy0)
      return;
   const float scale_x = (float)(srcX1 - srcX0) / (dstX1 - dstX0);
   const float scale_y = (float)(srcY1 - srcY0) / (dstY1 - dstY0);

   /* source pixels the clipped destination reads */
   int sx_min = INT_MAX, sx_max = INT_MIN, sy_min = INT_MAX, sy_max = INT_MIN;
   for (int corner = 0; corner < 4; corner++) {
      float dxc = (corner & 1 ? cx1 - 1 : cx0) + 0.5f;
      float dyc = (corner & 2 ? cy1 - 1 : cy0) + 0.5f;
      int sx = (int)floorf(srcX0 + (dxc - dstX0) * scale_x);
      int sy = (int)floorf(srcY0 + (dyc - dstY0) * scale_y);
      sx_min = MIN2(sx_min, sx); sx_max = MAX2(sx_max, sx);
      sy_min = MIN2(sy_min, sy); sy_max = MAX2(sy_max, sy);
   }
   sx_min = CLAMP(sx_min, 0, (int)srcRb->Width - 1);
   sx_max = CLAMP(sx_max, 0, (int)srcRb->Width - 1);
   sy_min = CLAMP(sy_min, 0, (int)srcRb->Height - 1);
   sy_max = CLAMP(sy_max, 0, (int)srcRb->Height - 1);

   GLubyte *smap, *dmap;
   GLint sstride, dstride;
   const unsigned bpp = util_format_get_blocksize(srcRb->texture->format);
   const enum pipe_format sfmt = srcRb->texture->format;
   const enum pipe_format dfmt = dstRb->texture->format;
   const bool whole_texel = sfmt == dfmt &&
      ((depth || !util_format_has_depth(util_format_description(sfmt))) &&
       (stencil || !util_format_has_stencil(util_format_description(sfmt))));

   /* The source is copied out and unmapped first: it may be the same
    * renderbuffer as the destination (a window to window blit), which can't
    * be mapped twice, and the regions may overlap.
    */
   const unsigned sw = sx_max - sx_min + 1, sh = sy_max - sy_min + 1;
   GLubyte *src_copy = malloc((size_t)sw * sh * bpp);
   if (!src_copy)
      return;
   _mesa_map_renderbuffer(ctx, srcRb, sx_min, sy_min, sw, sh, GL_MAP_READ_BIT,
                          &smap, &sstride, src_flip);
   if (!smap) {
      free(src_copy);
      return;
   }
   for (unsigned r = 0; r < sh; r++)
      memcpy(src_copy + (size_t)r * sw * bpp, smap + (GLint)r * sstride, (size_t)sw * bpp);
   _mesa_unmap_renderbuffer(ctx, srcRb);
   smap = src_copy;
   sstride = sw * bpp;

   _mesa_map_renderbuffer(ctx, dstRb, cx0, cy0, cx1 - cx0, cy1 - cy0,
                          GL_MAP_READ_BIT | GL_MAP_WRITE_BIT, &dmap, &dstride,
                          dst_flip);
   if (!dmap) {
      free(src_copy);
      return;
   }

   for (int y = cy0; y < cy1; y++) {
      int sy = CLAMP((int)floorf(srcY0 + (y + 0.5f - dstY0) * scale_y), sy_min, sy_max);
      const GLubyte *srow = smap + (sy - sy_min) * sstride;
      GLubyte *drow = dmap + (y - cy0) * dstride;
      for (int x = cx0; x < cx1; x++) {
         int sx = CLAMP((int)floorf(srcX0 + (x + 0.5f - dstX0) * scale_x), sx_min, sx_max);
         const GLubyte *s = srow + (sx - sx_min) * bpp;
         GLubyte *d = drow + (x - cx0) * util_format_get_blocksize(dfmt);
         if (whole_texel) {
            memcpy(d, s, bpp);
            continue;
         }
         if (depth) {
            uint32_t z;
            util_format_unpack_z_32unorm(sfmt, &z, s, 1);
            util_format_pack_z_32unorm(dfmt, d, &z, 1);
         }
         if (stencil) {
            uint8_t st;
            util_format_unpack_s_8uint(sfmt, &st, s, 1);
            util_format_pack_s_8uint(dfmt, d, &st, 1);
         }
      }
   }

   _mesa_unmap_renderbuffer(ctx, dstRb);
   free(src_copy);
}

void
st_blit_framebuffer_rotated(struct gl_context *ctx,
                            struct gl_framebuffer *readFB,
                            struct gl_framebuffer *drawFB,
                            GLint srcX0, GLint srcY0, GLint srcX1, GLint srcY1,
                            GLint dstX0, GLint dstY0, GLint dstX1, GLint dstY1,
                            const GLint clip[4], GLbitfield mask, GLenum filter)
{
   struct st_context *st = st_context(ctx);

   if (dstX0 == dstX1 || dstY0 == dstY1 || srcX0 == srcX1 || srcY0 == srcY1)
      return;

   /* the clipped destination rect, as a physical scissor */
   struct pipe_scissor_state scissor;
   {
      int x0, y0, x1, y1;
      st_fb_map_rect(drawFB, clip[0], clip[1], clip[2], clip[3], &x0, &y0, &x1, &y1);
      scissor.minx = MAX2(x0, 0);
      scissor.miny = MAX2(y0, 0);
      scissor.maxx = MAX2(x1, 0);
      scissor.maxy = MAX2(y1, 0);
   }

   if (mask & GL_COLOR_BUFFER_BIT) {
      struct gl_renderbuffer_attachment *srcAtt =
         &readFB->Attachment[readFB->_ColorReadBufferIndex];
      struct rotblit_src src = { .fb = readFB };

      if (srcAtt->Type == GL_TEXTURE) {
         st_finalize_texture(ctx, ctx->pipe, srcAtt->Texture, srcAtt->CubeMapFace);
         struct gl_texture_object *srcObj = srcAtt->Texture;
         if (!srcObj || !srcObj->pt)
            return;
         src.base_format = srcObj->Image[0][0]->_BaseFormat;
         pipe_resource_reference(&src.res, srcObj->pt);
         src.level = srcAtt->TextureLevel;
         src.layer = srcAtt->Zoffset + srcAtt->CubeMapFace +
                     srcAtt->Texture->Attrib.MinLayer;
         src.format = srcObj->surface_based ? srcObj->surface_format : srcObj->pt->format;
         if (!ctx->Color.sRGBEnabled)
            src.format = util_format_linear(src.format);
      } else {
         struct gl_renderbuffer *srcRb = readFB->_ColorReadBuffer;
         if (!srcRb)
            return;
         _mesa_update_renderbuffer_surface(ctx, srcRb);
         src.base_format = srcRb->_BaseFormat;
         pipe_resource_reference(&src.res, srcRb->texture);
         src.level = srcRb->surface.level;
         src.layer = srcRb->surface.first_layer;
         src.format = _mesa_renderbuffer_get_format(ctx, srcRb);
      }
      src.width = u_minify(src.res->width0, src.level);
      src.height = u_minify(src.res->height0, src.level);

      /* never sample the texture being drawn */
      bool same = false;
      for (unsigned i = 0; i < drawFB->_NumColorDrawBuffers; i++) {
         struct gl_renderbuffer *dstRb = drawFB->_ColorDrawBuffers[i];
         same |= dstRb && dstRb->texture == src.res;
      }
      if (normalize_src(st, &src, srcX0, srcY0, srcX1, srcY1, same)) {
         for (unsigned i = 0; i < drawFB->_NumColorDrawBuffers; i++) {
            struct gl_renderbuffer *dstRb = drawFB->_ColorDrawBuffers[i];
            if (!dstRb)
               continue;
            _mesa_update_renderbuffer_surface(ctx, dstRb);
            draw_color(st, &src, drawFB, dstRb,
                       _mesa_renderbuffer_get_format(ctx, dstRb),
                       srcX0, srcY0, srcX1, srcY1, dstX0, dstY0, dstX1, dstY1,
                       &scissor, filter);
            dstRb->defined = true; /* front buffer tracking */
         }
      }
      pipe_resource_reference(&src.res, NULL);
   }

   if (mask & (GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT)) {
      struct gl_renderbuffer *srcDepth = readFB->Attachment[BUFFER_DEPTH].Renderbuffer;
      struct gl_renderbuffer *dstDepth = drawFB->Attachment[BUFFER_DEPTH].Renderbuffer;
      struct gl_renderbuffer *srcStencil = readFB->Attachment[BUFFER_STENCIL].Renderbuffer;
      struct gl_renderbuffer *dstStencil = drawFB->Attachment[BUFFER_STENCIL].Renderbuffer;
      const bool depth = (mask & GL_DEPTH_BUFFER_BIT) && srcDepth && dstDepth;
      const bool stencil = (mask & GL_STENCIL_BUFFER_BIT) && srcStencil && dstStencil;

      /* the CPU copy reads what the GPU has written */
      st->pipe->flush(st->pipe, NULL, 0);
      if (depth && stencil && srcDepth == srcStencil && dstDepth == dstStencil) {
         copy_zs(ctx, srcDepth, dstDepth, true, true, srcX0, srcY0, srcX1, srcY1,
                 dstX0, dstY0, dstX1, dstY1, clip, readFB->FlipY, drawFB->FlipY);
      } else {
         if (depth)
            copy_zs(ctx, srcDepth, dstDepth, true, false, srcX0, srcY0, srcX1,
                    srcY1, dstX0, dstY0, dstX1, dstY1, clip, readFB->FlipY,
                    drawFB->FlipY);
         if (stencil)
            copy_zs(ctx, srcStencil, dstStencil, false, true, srcX0, srcY0,
                    srcX1, srcY1, dstX0, dstY0, dstX1, dstY1, clip,
                    readFB->FlipY, drawFB->FlipY);
      }
   }
}
