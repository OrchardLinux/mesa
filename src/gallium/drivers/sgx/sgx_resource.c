/*
 * Copyright 2026 Project Cascadia
 * SPDX-License-Identifier: MIT
 *
 * Resources: one buffer object each, linear, mapped write-combined on the
 * CPU side; maps wait for the renders that use the buffer.
 */
#include "sgx_resource.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xf86drm.h>

#include "drm-uapi/apple_sgx_drm.h"
#include "drm-uapi/drm_fourcc.h"
#include "frontend/winsys_handle.h"
#include "util/format/u_format.h"
#include "util/half_float.h"
#include "util/log.h"
#include "util/u_gen_mipmap.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include "util/u_memory.h"
#include "util/os_time.h"

#include "sgx_context.h"
#include "sgx_device.h"
#include "sgx_draw.h"
#include "sgx_frame.h"
#include "sgx_screen.h"

static struct pipe_resource *
sgx_resource_create(struct pipe_screen *pscreen, const struct pipe_resource *templ)
{
   struct sgx_screen *screen = sgx_screen(pscreen);
   struct sgx_resource *res = CALLOC_STRUCT(sgx_resource);
   uint32_t size = 0;

   if (!res)
      return NULL;
   res->base = *templ;
   res->base.screen = pscreen;
   pipe_reference_init(&res->base.reference, 1);

   if (templ->target == PIPE_BUFFER) {
      size = templ->width0;
   } else {
      for (unsigned l = 0; l <= templ->last_level; l++) {
         unsigned w = u_minify(templ->width0, l), h = u_minify(templ->height0, l);
         unsigned layers = templ->target == PIPE_TEXTURE_3D ?
                           u_minify(templ->depth0, l) : templ->array_size;

         res->stride[l] = align(util_format_get_stride(templ->format, w), 64);
         res->layer_size[l] = res->stride[l] * util_format_get_nblocksy(templ->format, h);
         res->offset[l] = align(size, 64);
         size = res->offset[l] + res->layer_size[l] * layers;
      }
   }

   /* a buffer: CPU memory, which maps read and write without waiting
    * (M25); the GPU's copy is made when a draw reads it (M26:
    * sgx_buffer_bo).  64-byte aligned: GL's MIN_MAP_BUFFER_ALIGNMENT
    * (musl's malloc gives 16; piglit's map_invalidate cases pass or fail
    * with where the heap is) */
   if (templ->target == PIPE_BUFFER) {
      simple_mtx_init(&res->dirty_lock, mtx_plain);
      if (!(res->data = align_malloc(MAX2(size, 1), 64))) {
         FREE(res);
         return NULL;
      }
      return &res->base;
   }
   size = align(MAX2(size, 1), 4096);
   /* (M45) a texture or a target of this process's alone from the cache,
    * as buffers' GPU copies are (M26): glamor makes one for every pixmap,
    * and a new buffer is the kernel's pages cleared and cleaned out of the
    * CPU's cache -- 190 of them a terminal opened, 15% of Xorg's time.  Its
    * content is no one's (GL's new texture is undefined).  Not one to be
    * shared (sgx_resource_get_handle takes it out of the cache's hands
    * later), nor depth: its tiles are buffers of their own */
   if (!res->bo &&
       !(templ->bind & (PIPE_BIND_SHARED | PIPE_BIND_SCANOUT | PIPE_BIND_DISPLAY_TARGET)) &&
       !util_format_is_depth_or_stencil(templ->format))
      res->bo = sgx_bo_cache_get(&screen->dev, size);
   /* one the screen may show (M49), where the kernel has the flag: it makes
    * the buffer contiguous when it is the screen's size, and KMS points the
    * display at it instead of copying it (DRI3's back buffers, GBM's
    * scanout buffers) */
   if (!res->bo)
      res->bo = sgx_bo_create(&screen->dev, size,
                              templ->bind & PIPE_BIND_SCANOUT ?
                              screen->dev.bo_flags & APPLE_SGX_BO_SCANOUT : 0, 0);
   if (!res->bo) {
      FREE(res);
      return NULL;
   }
   return &res->base;
}

static void
sgx_resource_destroy(struct pipe_screen *pscreen, struct pipe_resource *prsc)
{
   struct sgx_resource *res = sgx_resource(prsc);

   /* a render still using it holds the kernel's reference */
   sgx_bo_destroy(res->tw);
   FREE(res->tw_cpu);
   for (unsigned i = 0; i < res->nzls; i++)
      sgx_bo_destroy(res->zls[i].bo);
   FREE(res->zls);
   sgx_bo_destroy(res->bo);
   if (res->data)
      simple_mtx_destroy(&res->dirty_lock);
   align_free(res->data);
   FREE(res);
}

static bool
sgx_resource_get_handle(struct pipe_screen *pscreen, struct pipe_context *pctx,
                        struct pipe_resource *prsc, struct winsys_handle *handle,
                        unsigned usage)
{
   struct sgx_resource *res = sgx_resource(prsc);
   int fd;

   if (prsc->target == PIPE_BUFFER || !res->bo)
      return false;
   /* (M45) another process's too from now on: closed when it goes, not
    * handed to another resource by the cache */
   res->bo->cached = false;
   handle->stride = res->stride[0];
   handle->offset = 0;
   handle->modifier = DRM_FORMAT_MOD_LINEAR;
   switch (handle->type) {
   case WINSYS_HANDLE_TYPE_KMS:
      handle->handle = res->bo->handle;
      res->external = true;
      return true;
   case WINSYS_HANDLE_TYPE_FD:
      if (drmPrimeHandleToFD(res->bo->dev->fd, res->bo->handle, DRM_CLOEXEC | DRM_RDWR, &fd))
         return false;
      handle->handle = fd;
      res->external = true;
      return true;
   default:
      return false;
   }
}

/* A dma-buf (or a handle on this device) as a texture or a render target:
 * linear, its stride and offset as given.  A plane of a YUV image is one
 * too, whichever plane it is: the frontend imports NV12 as an R8 and a
 * GR88 resource (dri2's lowered planes, or an EGLImage for each) -- a video
 * decoder's frame, one dma-buf with the CbCr plane at an offset, or a
 * dma-buf a plane.  Both are external, so sampled as they are (type 6, no
 * copy: sgx_resource_linear) when their stride and offset allow it. */
static struct pipe_resource *
sgx_resource_from_handle(struct pipe_screen *pscreen, const struct pipe_resource *templ,
                         struct winsys_handle *whandle, unsigned usage)
{
   struct sgx_screen *screen = sgx_screen(pscreen);
   struct sgx_device *dev = &screen->dev;
   struct sgx_resource *res;
   uint32_t handle;

   if ((templ->target != PIPE_TEXTURE_2D && templ->target != PIPE_TEXTURE_RECT) ||
       templ->last_level || templ->array_size > 1 ||
       (whandle->modifier != DRM_FORMAT_MOD_INVALID &&
        whandle->modifier != DRM_FORMAT_MOD_LINEAR))
      return NULL;
   switch (whandle->type) {
   case WINSYS_HANDLE_TYPE_FD:
      /* (another device's dma-buf: the kernel imports it from 2026-12-08
       * on, EINVAL before) */
      if (drmPrimeFDToHandle(dev->fd, whandle->handle, &handle)) {
         mesa_logw_once("sgx: the kernel did not take a dma-buf: %s", strerror(errno));
         return NULL;
      }
      break;
   case WINSYS_HANDLE_TYPE_KMS:
      handle = whandle->handle;
      break;
   default:
      return NULL;
   }
   if (!(res = CALLOC_STRUCT(sgx_resource)))
      return NULL;
   res->base = *templ;
   res->base.screen = pscreen;
   pipe_reference_init(&res->base.reference, 1);
   res->stride[0] = whandle->stride;
   res->offset[0] = whandle->offset;
   res->layer_size[0] = whandle->stride * util_format_get_nblocksy(templ->format,
                                                                     templ->height0);
   res->external = true;
   if (!(res->bo = sgx_bo_import(dev, handle)) ||
       (uint64_t)res->offset[0] + res->layer_size[0] > res->bo->size) {
      sgx_bo_destroy(res->bo);
      FREE(res);
      return NULL;
   }
   return &res->base;
}

/* Morton order, y in the even bits (the layout iOS's GL driver uploads); a
 * rectangle is a row (or column) of such squares, the side of the shorter
 * edge, one after another (docs/research/p105-gpu.md, M7).  By tables
 * (M37): x's bits spread to the odd places, y's to the even ones, for the
 * square's side -- not a loop and two divisions a texel. */
struct twiddle {
   uint32_t *mx, *my;           /* the side's entries each */
   unsigned shift;              /* log2 of the side */
   bool wide;                   /* the squares go along x */
};

static bool
twiddle_init(struct twiddle *t, unsigned w, unsigned h)
{
   unsigned m = MIN2(w, h);

   t->shift = util_logbase2(m);
   t->wide = w >= h;
   if (!(t->mx = MALLOC(2 * m * sizeof(uint32_t))))
      return false;
   t->my = t->mx + m;
   for (unsigned v = 0; v < m; v++) {
      t->mx[v] = t->my[v] = 0;
      for (unsigned b = 0; (1u << b) < m; b++) {
         t->mx[v] |= ((v >> b) & 1) << (2 * b + 1);
         t->my[v] |= ((v >> b) & 1) << (2 * b);
      }
   }
   return true;
}

static inline uint32_t
twiddle_at(const struct twiddle *t, unsigned x, unsigned y)
{
   unsigned mask = (1u << t->shift) - 1;

   return ((t->wide ? x : y) >> t->shift << 2 * t->shift) + t->mx[x & mask] + t->my[y & mask];
}

/* a row of the texture's content as 8-bit RGBA -- depth as F32 (M37: the
 * sampler's F32 format, iOS's m04..m08 read it raw and compare in the
 * program; the program makes it d, d, d, 1) */
static void
unpack_row(enum pipe_format format, const uint8_t *line, unsigned w, uint32_t *row)
{
   if (util_format_is_depth_or_stencil(format)) {
      util_format_unpack_z_float(format, (float *)row, line, w);
   } else {
      /* (sRGB as the bytes are: the program decodes them, or not, as the
       * view says) */
      util_format_unpack_rgba_8unorm_rect(util_format_linear(format), (uint8_t *)row, w * 4,
                                          line, 0, w, 1);
   }
}

/* The copy the sampler reads, made again from the linear content: every
 * level of every face (a cube map's six, in GL's order), one after another,
 * each RGBA8 in Morton order at its own size padded to powers of two --
 * iOS's layout (a 64x64's levels at +0, +0x4000, +0x5000, ...,
 * p105-gpu.md's mipmap transfers); a cube map's faces each as far apart as
 * a whole chain down to 1 x 1, whatever levels it has, rounded up to 2 KiB
 * once level 0 is 512 bytes or more (glmip --probe, RGBA8: 4 x 4 faces 21
 * texels apart, 8 x 8 85, 16 x 16 512, 32 x 32 1536, 64 x 64 5632; Vita3K's
 * texture cache has the same rules for the same GPU -- M43: in bytes, as
 * one-byte and eight-byte texels' cube maps showed).  A 2D texture's size not a power of two is
 * padded, the last column and row repeated: the sampler takes the size as
 * it is (sgx_resource_texture), the padding is its memory's layout.  A cube
 * map's is scaled up to one, the nearest texel (GXM's arbitrary cube map,
 * type 7, read past the copy here and hung the renders): a direction cannot
 * be scaled to a part of a face.
 *
 * M37: made in cached memory and copied over in one go (Morton order's
 * scattered stores into a write-combined map were most of the time); into
 * a new buffer from the cache when a render may still read the old one --
 * gathered or running -- the old one left to it (the batch references it),
 * not waiting for the GPU to be idle.  A texture of one level written in
 * boxes of it since (glamor's glyphs, a game's streamed sprites) keeps its
 * copy's shadow, tw_cpu: only the box is made again there, and the range of
 * the copy it falls in copied over. */
/* M37: formats the sampler reads as they are in memory -- iOS's corpus
 * m10..m19, the words of PS Vita's SceGxmTexture: the base format in word 1
 * bits 28:24, the swizzle in word 3 bits 30:28 (named from the top bits
 * down: ABGR is R in the low byte).  Their texels are twiddled as they are,
 * 1, 2 or 4 bytes; the sampler hands each back as the four bytes an RGBA8
 * texel's are, in the same order (iOS's program for 565 and 4444 is `or o0,
 * pa0`).  0: not one of them -- made RGBA8 by util_format. */
static unsigned
native_format(const struct pipe_resource *p, uint32_t *fmt, uint32_t *swizzle)
{
   *fmt = 0x0c;
   *swizzle = 0;
   switch (util_format_linear(p->format)) {
   case PIPE_FORMAT_R8G8B8A8_UNORM: *fmt = 0x0c; *swizzle = 0; return 4;  /* ABGR */
   case PIPE_FORMAT_B8G8R8A8_UNORM: *fmt = 0x0c; *swizzle = 1; return 4;  /* ARGB */
   case PIPE_FORMAT_R8G8B8X8_UNORM: *fmt = 0x0c; *swizzle = 4; return 4;  /* 1BGR: iOS's RGB8 */
   case PIPE_FORMAT_B8G8R8X8_UNORM: *fmt = 0x0c; *swizzle = 5; return 4;  /* 1RGB */
   case PIPE_FORMAT_B5G6R5_UNORM:   *fmt = 0x05; *swizzle = 5; return 2;  /* 1RGB: iOS's 565 */
   case PIPE_FORMAT_B4G4R4A4_UNORM: *fmt = 0x02; *swizzle = 1; return 2;  /* ARGB */
   case PIPE_FORMAT_B5G5R5A1_UNORM: *fmt = 0x04; *swizzle = 1; return 2;  /* ARGB */
   case PIPE_FORMAT_L8_UNORM:       *fmt = 0x00; *swizzle = 5; return 1;  /* 1RRR: iOS's L8 */
   case PIPE_FORMAT_A8_UNORM:       *fmt = 0x00; *swizzle = 6; return 1;  /* R000: A8 */
   case PIPE_FORMAT_I8_UNORM:       *fmt = 0x00; *swizzle = 3; return 1;  /* RRRR: I8 (M43) */
   case PIPE_FORMAT_L8A8_UNORM:     *fmt = 0x07; *swizzle = 2; return 2;  /* GRRR: LA8 */
   /* (M45) R8, RG8 -- glamor's a8 pixmaps, every mask XFCE's programs
    * draw with: RRRR and GRRR, the rest the program's (sgx_resource_swizzle) */
   case PIPE_FORMAT_R8_UNORM:       *fmt = 0x00; *swizzle = 3; return 1;
   case PIPE_FORMAT_R8G8_UNORM:     *fmt = 0x07; *swizzle = 2; return 2;
   default:                         return 0;
   }
}

/* (M45) What the program makes of the sampler's texel for p, as a
 * pipe_swizzle each of R G B A, where the sampler's own swizzles cannot give
 * GL's: U8 and U8U8 have none with a 1 for alpha and zeros besides (GXM's
 * SWIZZLE1 and SWIZZLE2 lists, whose numbers native_format's are) -- R8's X 0
 * 0 1 of RRRR, RG8's X W 0 1 of GRRR.  false: the texel as it comes. */
bool
sgx_resource_swizzle(const struct pipe_resource *p, uint8_t swz[4])
{
   uint32_t fmt, swizzle;

   if (!native_format(p, &fmt, &swizzle))
      return false;
   switch (util_format_linear(p->format)) {
   case PIPE_FORMAT_R8_UNORM:
      swz[0] = PIPE_SWIZZLE_X, swz[1] = PIPE_SWIZZLE_0, swz[2] = PIPE_SWIZZLE_0;
      swz[3] = PIPE_SWIZZLE_1;
      return true;
   case PIPE_FORMAT_R8G8_UNORM:
      swz[0] = PIPE_SWIZZLE_X, swz[1] = PIPE_SWIZZLE_W, swz[2] = PIPE_SWIZZLE_0;
      swz[3] = PIPE_SWIZZLE_1;
      return true;
   default:
      return false;
   }
}

/* Whether a format the sampler has not is copied as four half floats
 * (GXM's F16F16F16F16, 0x1b, which it filters) instead of RGBA8 (M43):
 * floats, signed and wider than 8-bit channels, the packed float and shared
 * exponent formats -- ARB_texture_float, EXT_texture_snorm and the rest of
 * GL 3.0's.  Its texels come back F32 (sgx_blend_key's tex_f16). */
bool
sgx_resource_copy_f16(const struct pipe_resource *p)
{
   const struct util_format_description *desc = util_format_description(p->format);
   uint32_t fmt, swizzle;

   if (!desc || util_format_is_depth_or_stencil(p->format) ||
       util_format_is_pure_integer(p->format) || util_format_is_compressed(p->format) ||
       native_format(p, &fmt, &swizzle))
      return false;
   if (p->format == PIPE_FORMAT_R11G11B10_FLOAT || p->format == PIPE_FORMAT_R9G9B9E5_FLOAT)
      return true;
   for (unsigned c = 0; c < desc->nr_channels; c++)
      if (desc->channel[c].type == UTIL_FORMAT_TYPE_FLOAT ||
          desc->channel[c].type == UTIL_FORMAT_TYPE_SIGNED || desc->channel[c].size > 8)
         return true;
   return false;
}

/* the texel bytes of res's copy: its own, half floats' or RGBA8's */
static unsigned
copy_bytes(const struct sgx_resource *res)
{
   uint32_t fmt, swizzle;
   unsigned b = native_format(&res->base, &fmt, &swizzle);

   return b ? b : sgx_resource_copy_f16(&res->base) ? 8 : 4;
}

/* a row of a format the copy holds as half floats: R, G, B, A each */
static void
unpack_row_f16(enum pipe_format format, const uint8_t *line, unsigned w, uint32_t *row)
{
   float rgba[4 * 64];

   for (unsigned x = 0; x < w; x += 64) {
      unsigned n = MIN2(w - x, 64);

      util_format_unpack_rgba(format, rgba, line + x * util_format_get_blocksize(format), n);
      for (unsigned i = 0; i < 4 * n; i++)
         ((uint16_t *)row)[4 * x + i] = _mesa_float_to_half(rgba[i]);
   }
}

/* Rows y0..y1, columns x0..x1 of a level of the copy, from the linear
 * content: the texels as they are (native, b bytes) or made RGBA8 (row: a
 * row's worth of room) */
static void
copy_level(const struct sgx_resource *res, unsigned level, unsigned face_layer, uint8_t *dst,
           unsigned dw, unsigned dh, bool scale, unsigned x0, unsigned y0, unsigned x1,
           unsigned y1, uint32_t *row, const struct twiddle *t)
{
   const struct pipe_resource *p = &res->base;
   unsigned lw = u_minify(p->width0, level), lh = u_minify(p->height0, level);
   const uint8_t *src = (const uint8_t *)res->bo->map + res->offset[level] +
                        face_layer * res->layer_size[level];
   uint32_t fmt, swizzle;
   unsigned native = native_format(p, &fmt, &swizzle);
   bool f16 = !native && sgx_resource_copy_f16(p);
   unsigned out = native ? native : f16 ? 8 : 4;
   /* the columns of content the box reads (padding: the last one) */
   unsigned cx0 = scale ? 0 : MIN2(x0, lw - 1), cx1 = scale ? lw : MAX2(MIN2(x1, lw), cx0 + 1);
   unsigned bytes = util_format_get_blocksize(p->format);
   uint8_t *lin = native ? NULL : MALLOC(MAX2(cx1 - cx0, 1) * bytes);

   for (unsigned y = y0; y < y1; y++) {
      unsigned sy = scale ? (2 * y + 1) * lh / (2 * dh) : MIN2(y, lh - 1);
      const uint8_t *line = src + sy * res->stride[level];

      /* padding: the last column and row repeated (a bilinear lookup at
       * the edge reads it) */
#define SX(x) ((scale ? (2 * (x) + 1) * lw / (2 * dw) : MIN2((x), lw - 1)) - cx0)
      /* (the row read in one go: the linear content is mapped
       * write-combined, word by word reads of it were slower than the
       * unpacking) */
      if (native) {
         memcpy(row, line + cx0 * bytes, (cx1 - cx0) * bytes);
      } else {
         /* (converted formats too: the row into cached memory first, then
          * unpacked there -- util_format's unpackers read element by
          * element, an uncached bus round trip each from this map; a
          * depth texture is this way every time a render wrote it) */
         const uint8_t *in = line + cx0 * bytes;

         if (lin) {
            memcpy(lin, in, (cx1 - cx0) * bytes);
            in = lin;
         }
         if (f16)
            unpack_row_f16(p->format, in, cx1 - cx0, row);
         else
            unpack_row(p->format, in, cx1 - cx0, row);
      }
      switch (out) {
      case 1:
         for (unsigned x = x0; x < x1; x++)
            dst[twiddle_at(t, x, y)] = ((const uint8_t *)row)[SX(x)];
         break;
      case 2:
         for (unsigned x = x0; x < x1; x++)
            ((uint16_t *)dst)[twiddle_at(t, x, y)] = ((const uint16_t *)row)[SX(x)];
         break;
      case 8:
         for (unsigned x = x0; x < x1; x++)
            ((uint64_t *)dst)[twiddle_at(t, x, y)] = ((const uint64_t *)row)[SX(x)];
         break;
      default:
         for (unsigned x = x0; x < x1; x++)
            ((uint32_t *)dst)[twiddle_at(t, x, y)] = row[SX(x)];
         break;
      }
#undef SX
   }
   FREE(lin);
}

static bool zs_to_linear(struct sgx_resource *res, unsigned level, unsigned layer);

static bool
copy_texture(struct sgx_context *ctx, struct sgx_resource *res, unsigned first)
{
   struct sgx_screen *screen = sgx_screen(res->base.screen);
   struct pipe_resource *p = &res->base;
   unsigned w = u_minify(p->width0, first), h = u_minify(p->height0, first);
   unsigned tw = util_next_power_of_two(w), th = util_next_power_of_two(h);
   unsigned faces = p->target == PIPE_TEXTURE_CUBE ? 6 : 1;
   unsigned levels = p->last_level + 1 - first;
   unsigned b = copy_bytes(res);
   bool scale = faces > 1 && (tw != w || th != h);
   bool same = res->tw && res->tw_w == tw && res->tw_h == th && res->tw_levels == levels &&
               res->tw_first == first;
   /* boxes of level 0 alone written since the copy was made */
   bool boxed = same && faces == 1 && levels == 1 && !first &&
                !util_format_is_compressed(p->format) && res->tw_writes &&
                res->tw_writes == res->seq - res->tw_seq;
   uint32_t size = 0, face = 0, lo = 0, hi, *row;
   unsigned x0 = 0, y0 = 0, x1 = tw, y1 = th;
   uint8_t *out;
   struct twiddle t;
   bool fresh, partial;

   /* (renders wrote the copy itself: the linear content first; and the
    * copy made again is not a render's target until tw_prepare says) */
   if (res->tw_gpu)
      sgx_resource_bo_current(res);
   res->tw_rt = false;
   for (unsigned l = 0; l < levels; l++)
      size += MAX2(tw >> l, 1) * MAX2(th >> l, 1) * b;
   for (unsigned l = 0; faces > 1 && (tw >> l || th >> l); l++)
      face += MAX2(tw >> l, 1) * MAX2(th >> l, 1) * b;
   /* (M43: a face 2 KiB aligned when level 0's is 512 bytes or more --
    * 16 x 16 of four-byte texels, 8 x 8 of eight, 32 x 32 of one: dEQP's
    * random_teximage2d.cube_7, an 8 x 8 cube map of half floats) */
   if (faces > 1 && tw * th * b >= 512)
      face = align(face, 2048);
   if (faces > 1)
      size = 5 * face + size;
   hi = size;
   if (!same || (!boxed && res->tw_cpu)) {
      FREE(res->tw_cpu);
      res->tw_cpu = NULL;
   }
   /* the first box written: from now on a shadow of the copy */
   partial = boxed && res->tw_cpu;
   if (boxed && !res->tw_cpu)
      res->tw_cpu = MALLOC(size);
   if (partial) {
      /* (the padding of the box's last column and row too) */
      x0 = res->tw_x0;
      y0 = res->tw_y0;
      x1 = res->tw_x1 >= w ? tw : res->tw_x1;
      y1 = res->tw_y1 >= h ? th : res->tw_y1;
   }
   /* a new copy, or the old one again if no render reads it -- or if a
    * small box of a big copy changed: then the renders that read it go
    * first and are waited for, cheaper than copying all of it over (64
    * boxes of 16 x 16 into 1024 x 1024: 1.2 s the other way, glupload) */
   if (partial && same && size >= (512u << 10) && res->tw_cpu) {
      unsigned bw = (x1 - x0) * (y1 - y0) * b * 4;

      if (bw <= size / 8) {
         if (sgx_batch_reads(ctx, res->tw))
            sgx_batch_flush(ctx);
         if (!sgx_bo_idle(res->tw))
            sgx_bo_wait(res->tw, -1);
      }
   }
   fresh = !same || sgx_batch_reads(ctx, res->tw) || !sgx_bo_idle(res->tw);
   if (fresh) {
      struct sgx_bo *bo = sgx_bo_cache_get(&screen->dev, size);

      if (!bo)
         return false;
      sgx_bo_destroy(res->tw);
      res->tw = bo;
      res->tw_w = tw;
      res->tw_h = th;
      res->tw_levels = levels;
      res->tw_first = first;
   }
   out = res->tw_cpu ? res->tw_cpu : MALLOC(size);
   row = MALLOC(MAX2(tw, 1) * 8);
   if (!out || !row || !sgx_bo_map(res->bo)) {
      if (out != res->tw_cpu)
         FREE(out);
      FREE(row);
      return false;
   }
   /* what the GPU wrote into the texture, done first -- a depth buffer's
    * from the ISP's tiles (M37: a shadow map) */
   if (res->gpu_written || res->external)
      sgx_bo_wait(res->bo, -1);
   for (unsigned i = 0; util_format_is_depth_or_stencil(p->format) && i < res->nzls; i++)
      if (res->zls[i].valid || res->zls[i].cleared)
         zs_to_linear(res, i / p->array_size, i % p->array_size);
   for (unsigned f = 0; f < faces; f++) {
      uint8_t *dst = out + f * face;

      for (unsigned l = 0; l < levels; l++) {
         unsigned dw = MAX2(tw >> l, 1), dh = MAX2(th >> l, 1);

         if (!twiddle_init(&t, dw, dh)) {
            if (out != res->tw_cpu)
               FREE(out);
            FREE(row);
            return false;
         }
         if (partial) {
            /* (the boxes already in the shadow, written there from the
             * application's memory by sgx_texture_subdata: the range alone
             * to copy over) */
            if (res->tw_cpu_writes != res->tw_writes)
               copy_level(res, first + l, f, dst, dw, dh, scale, x0, y0, x1, y1, row, &t);
            lo = twiddle_at(&t, x0, y0) * b;
            hi = (twiddle_at(&t, x1 - 1, y1 - 1) + 1) * b;
         } else {
            copy_level(res, first + l, f, dst, dw, dh, scale, 0, 0, dw, dh, row, &t);
         }
         FREE(t.mx);
         dst += dw * dh * b;
      }
   }
   FREE(row);
   /* a new buffer takes all of it; the old one the range the box is in */
   if (fresh)
      lo = 0, hi = size;
   memcpy((uint8_t *)res->tw->map + lo, out + lo, hi - lo);
   if (out != res->tw_cpu)
      FREE(out);
   /* SGX_DEBUG=copies: each copy made, what of it and why */
   {
      static int on = -1;

      if (on < 0)
         on = sgx_debug("copies");
      if (on)
         mesa_logi("sgx: copy %p %s %ux%u l%u: %s, %s buffer, %u bytes (%u writes, seq +%u%s%s)",
                   (void *)res, util_format_short_name(p->format), w, h, levels,
                   partial ? (res->tw_cpu_writes == res->tw_writes ? "a box (shadow)" : "a box") :
                             "all",
                   fresh ? "a new" : "the same", hi - lo,
                   res->tw_writes, res->seq - res->tw_seq, res->gpu_written ? ", GPU-written" : "",
                   same ? "" : ", new size");
   }
   res->tw_seq = res->seq;
   res->tw_writes = 0;
   res->tw_cpu_writes = 0;
   return true;
}

/* ---- twiddled render-to-texture -------------------------------------------
 *
 * iOS renders into a texture in the sampler's own layout: its end-of-tile
 * program's pixel back end words for a texture target (the iPhone 5's
 * 12H321, gltrace, targets 8 x 8 to 512 x 128) are the format with
 * bit 27 set (GXM's swizzled surface: 0x08010000 for RGBA8; bit 26, tiled,
 * is a renderbuffer's), the level's address, its width / 2 - 1, 0,
 * log2(height) - 4 in bits 31:28 and log2(width) - 4 in 27:24 (0 below
 * 16), and its size -- each level of a mipmapped texture at its place in
 * the chain, one after another at their own sizes: the copy's layout here
 * (copy_texture).  So a texture of more than one level -- the copy is what
 * the sampler reads -- takes its renders into the copy, and nothing is
 * copied for it after a render: the GPU drew what it samples.  The linear
 * content is then behind, made current from the copy only when the CPU
 * reads or writes it.  A size not a power of two is padded to one, as the
 * copy is (iOS renders those tiled, without mipmaps); the padding's first
 * column and row, which a bilinear lookup at the edge reads, are made the
 * edge's on the CPU before the texture is sampled. */
static bool
tw_rt_ok(const struct sgx_resource *res)
{
   const struct pipe_resource *p = &res->base;

   if ((p->target != PIPE_TEXTURE_2D && p->target != PIPE_TEXTURE_RECT) ||
       p->array_size != 1 || !p->last_level || res->external ||
       (p->bind & (PIPE_BIND_SHARED | PIPE_BIND_SCANOUT | PIPE_BIND_DISPLAY_TARGET)))
      return false;
   /* (the four-byte targets the frame's table has, sgx_frame.c rt_fmts:
    * the copy's texel is the target's) */
   switch (p->format) {
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_R8G8B8A8_SRGB:
   case PIPE_FORMAT_B8G8R8A8_UNORM:
   case PIPE_FORMAT_B8G8R8A8_SRGB:
   case PIPE_FORMAT_B8G8R8X8_UNORM:
   case PIPE_FORMAT_B8G8R8X8_SRGB:
      break;
   default:
      return false;
   }
   return true;
}

/* whether level `level` of the copy is one the pixel back end can write
 * twiddled: a copy of the whole chain (its level 0 the texture's), the
 * level 4 x 4 and up both as it is and padded, 64-byte aligned (smaller
 * ones: the linear content's way, or tw_tail) */
bool
sgx_resource_tw_target(const struct sgx_resource *res, unsigned level)
{
   const struct pipe_resource *p = &res->base;
   uint32_t off;
   unsigned dw, dh;

   if (!res->tw || res->tw_first || level >= res->tw_levels || level > p->last_level ||
       u_minify(p->width0, level) < 4 || u_minify(p->height0, level) < 4)
      return false;
   sgx_resource_tw_level(res, level, &off, &dw, &dh);
   /* (word 4 has log2 less 4 for each side, 0 at 16 and below: a square
    * under 16 x 16 is right with it -- iOS's 8 x 8 and 16 x 16 have 0 --
    * one that is not square, with a side under 16, is not: glrtt's 32 x 8
    * and 8 x 32 levels came out in the wrong places) */
   if (dw != dh && (dw < 16 || dh < 16))
      return false;
   return dw >= 4 && dh >= 4 && !((res->tw->va + off) & 63);
}

void
sgx_resource_tw_level(const struct sgx_resource *res, unsigned level, uint32_t *offset,
                      unsigned *w, unsigned *h)
{
   unsigned b = copy_bytes(res), i = level - res->tw_first;
   uint32_t o = 0;

   for (unsigned l = 0; l < i; l++)
      o += MAX2(res->tw_w >> l, 1) * MAX2(res->tw_h >> l, 1) * b;
   *offset = o;
   *w = MAX2(res->tw_w >> i, 1);
   *h = MAX2(res->tw_h >> i, 1);
}

/* the copy's levels back into the linear content: each read out of the
 * write-combined copy in one memcpy, then untwiddled from cached memory */
void
sgx_resource_bo_current(struct sgx_resource *res)
{
   const struct pipe_resource *p = &res->base;
   uint8_t *bo, *in = NULL;

   if (!res->tw_gpu)
      return;
   res->tw_gpu = false;
   if (!res->tw || !sgx_bo_wait(res->tw, -1) || !sgx_bo_map(res->tw) ||
       !(bo = sgx_bo_map(res->bo)))
      return;
   for (unsigned l = res->tw_first; l < res->tw_first + res->tw_levels && l <= p->last_level; l++) {
      unsigned aw = u_minify(p->width0, l), ah = u_minify(p->height0, l), dw, dh;
      uint32_t off;
      struct twiddle t;

      sgx_resource_tw_level(res, l, &off, &dw, &dh);
      if (!(in = REALLOC(in, 0, dw * dh * 4)) || !twiddle_init(&t, dw, dh))
         break;
      memcpy(in, (uint8_t *)res->tw->map + off, dw * dh * 4);
      for (unsigned y = 0; y < ah; y++) {
         uint32_t *row = (uint32_t *)(bo + res->offset[l] + y * res->stride[l]);

         for (unsigned x = 0; x < aw; x++)
            row[x] = ((const uint32_t *)in)[twiddle_at(&t, x, y)];
      }
      FREE(t.mx);
   }
   FREE(in);
}

bool
sgx_resource_tw_prepare(struct sgx_context *ctx, struct sgx_resource *res, unsigned level)
{
   const struct pipe_resource *p = &res->base;
   unsigned tw = util_next_power_of_two(p->width0), th = util_next_power_of_two(p->height0);

   if (!tw_rt_ok(res)) {
      sgx_resource_bo_current(res);
      res->tw_rt = false;
      return false;
   }
   /* (the whole chain, up to date: once, then renders keep it so) */
   if (!res->tw_gpu &&
       (!res->tw || res->tw_first || res->tw_levels != p->last_level + 1 || res->tw_w != tw ||
        res->tw_h != th || res->tw_seq != res->seq) &&
       !copy_texture(ctx, res, 0)) {
      res->tw_rt = false;
      return false;
   }
   /* (a smaller level's render: the linear content's) */
   if (!sgx_resource_tw_target(res, level)) {
      sgx_resource_bo_current(res);
      res->tw_rt = false;
      return false;
   }
   res->tw_rt = true;
   return true;
}

/* each level's padding's first column and row made its edge's (a bilinear
 * lookup at the edge reads them): from the copy renders wrote, read and
 * written in place -- a column and a row a level */
static bool
tw_pad_fill(struct sgx_context *ctx, struct sgx_resource *res)
{
   const struct pipe_resource *p = &res->base;

   res->tw_pad = false;
   if (sgx_batch_uses(ctx, &res->base))
      sgx_batch_flush(ctx);
   if (!sgx_bo_wait(res->tw, -1) || !sgx_bo_map(res->tw))
      return false;
   for (unsigned l = res->tw_first; l < res->tw_first + res->tw_levels && l <= p->last_level; l++) {
      unsigned aw = u_minify(p->width0, l), ah = u_minify(p->height0, l), dw, dh;
      uint32_t off, *m;
      struct twiddle t;

      sgx_resource_tw_level(res, l, &off, &dw, &dh);
      if ((aw == dw && ah == dh) || !twiddle_init(&t, dw, dh))
         continue;
      m = (uint32_t *)((uint8_t *)res->tw->map + off);
      for (unsigned y = 0; aw < dw && y < ah; y++)
         m[twiddle_at(&t, aw, y)] = m[twiddle_at(&t, aw - 1, y)];
      for (unsigned x = 0; ah < dh && x < MIN2(aw + 1, dw); x++)
         m[twiddle_at(&t, x, ah)] = m[twiddle_at(&t, x, ah - 1)];
      FREE(t.mx);
   }
   return true;
}

/* a wrap mode as the sampler takes it: 0 repeat, 1 mirrored, 2 clamped */
static uint32_t
wrap_bits(unsigned wrap)
{
   return wrap == PIPE_TEX_WRAP_REPEAT ? 0 : wrap == PIPE_TEX_WRAP_MIRROR_REPEAT ? 1 : 2;
}

/* The sampler's half of the state's word 0.  Wrap: t in bits 5:3, s in
 * 8:6 (iOS's for CLAMP_TO_EDGE on both axes is 0x90, the corpus's t* cases;
 * the axes and mirroring found with a texture drawn three times over, M24).
 * Filters, found by flipping bits under gltex: bits 13:12 the
 * magnification filter, 11:10 the minification one, 0 point and 1 (or 2)
 * bilinear -- 3 samples as point again; bit 9 the linear mip filter, a
 * level and the next mixed (glmip, M28: the nearest level without it).
 * Whether there is mipmapping at all is the last level's field
 * (sgx_resource_texture). */
static uint32_t
sampler_bits(const struct pipe_sampler_state *ss)
{
   if (!ss)
      return 0;
   return wrap_bits(ss->wrap_t) << 3 | wrap_bits(ss->wrap_s) << 6 |
          (ss->min_mip_filter == PIPE_TEX_MIPFILTER_LINEAR ? 1u << 9 : 0) |
          (ss->min_img_filter == PIPE_TEX_FILTER_LINEAR ? 1u << 10 : 0) |
          (ss->mag_img_filter == PIPE_TEX_FILTER_LINEAR ? 1u << 12 : 0);
}

bool
sgx_resource_linear(const struct sgx_resource *res, const struct pipe_sampler_state *ss)
{
   const struct pipe_resource *p = &res->base;
   uint32_t fmt, swizzle;

   if (!native_format(p, &fmt, &swizzle) || p->last_level ||
       p->array_size > 1 || (res->stride[0] & 15) || res->stride[0] < 32 ||
       ((res->offset[0] + res->bo->va) & 15) ||
       (p->target != PIPE_TEXTURE_2D && p->target != PIPE_TEXTURE_RECT))
      return false;
   /* (a size not a power of two is twiddled too, M28: the minification
    * filter is lost here) -- and, M37, one sampled with the nearest texel
    * whether minified or magnified, clamped both ways: nothing is lost
    * then (dEQP's nearest_linear_clamp_*_npot, piglit's texwrap 2d with
    * repeat and mirror went wrong linear), and no copy is made (glamor's
    * masks, a new texture of the window's size at every step of a window
    * dragged, were copied once each) */
   return res->external || res->gpu_written ||
          (ss && ss->min_img_filter == PIPE_TEX_FILTER_NEAREST &&
           ss->mag_img_filter == PIPE_TEX_FILTER_NEAREST &&
           wrap_bits(ss->wrap_s) == 2 && wrap_bits(ss->wrap_t) == 2);
}

/* The levels a lookup through view with ss may take (M35): from *first
 * to *last.  The sampler's own are from its copy's level 0 to the last
 * level in word 0, so GL's base and maximum levels and its LOD clamps are
 * the copy's: it starts at the base level -- or, with a minimum LOD m, m
 * levels further (the sampler's LOD, worked out from that level's size, is
 * then GL's less m, and its level 0 GL's level m: max(lambda, m)) -- and
 * the last level is the maximum level's or the maximum LOD's.  Exact for
 * whole numbers. */
static void
sampled_levels(const struct sgx_resource *res, const struct pipe_sampler_view *view,
               const struct pipe_sampler_state *ss, unsigned *first, unsigned *last)
{
   unsigned base = view ? MIN2(view->u.tex.first_level, res->base.last_level) : 0;
   unsigned top = view ? CLAMP(view->u.tex.last_level, base, res->base.last_level) :
                         res->base.last_level;

   *first = *last = base;
   if (!ss || ss->min_mip_filter == PIPE_TEX_MIPFILTER_NONE)
      return;
   if (ss->max_lod < (float)(top - base))
      top = base + (unsigned)MAX2(ss->max_lod, 0.0f);
   *last = top;
   if (ss->min_lod > 0)
      *first = MIN2(base + (unsigned)ceilf(ss->min_lod), top);
}

/* A depth texture the GPU drew, sampled where the ISP stored it, as iOS
 * does (p105-mesa.md, the shader oracle's m04..m06: a depth texture's words
 * are type 4, GXM's tiled, format F32M 0x13, the depth buffer's own tiles):
 * no copy for a shadow map.  The ZLS's F32 layout is GXM's tiled one -- 32 x
 * 32 texels a tile, row by row, the tiles row by row -- but ZLSCTL counts a
 * row's tiles in twos (sgx_frame_zls_size) and the sampler from the width:
 * the same where the width takes an even number of tiles, or for one row of
 * tiles.  Depth alone (the F32 store; D24S8's and F32S8's are not the
 * sampler's), level 0 of a 2D texture, tiles the GPU stored and no clear
 * since.  Everything else keeps the copy. */
static struct sgx_zls *
zls_sampled(struct sgx_resource *res)
{
   struct pipe_resource *p = &res->base;
   struct sgx_zls *zls;

   if (!util_format_is_depth_or_stencil(p->format) ||
       util_format_has_stencil(util_format_description(p->format)) ||
       sgx_zls_format(p->format) != SGX_ZLS_F32 || p->last_level || p->array_size != 1 ||
       (p->target != PIPE_TEXTURE_2D && p->target != PIPE_TEXTURE_RECT) || !res->nzls ||
       p->width0 > 4096 || p->height0 > 4096)
      return NULL;
   if (DIV_ROUND_UP(p->width0, 32) % 2 && DIV_ROUND_UP(p->height0, 32) > 1)
      return NULL;
   zls = &res->zls[0];
   return zls->bo && zls->valid && !zls->cleared ? zls : NULL;
}

bool
sgx_resource_texture(struct sgx_context *ctx, struct sgx_resource *res,
                     const struct pipe_sampler_view *view,
                     const struct pipe_sampler_state *ss, uint32_t words[4])
{
   struct pipe_resource *p = &res->base;
   struct sgx_zls *zls;

   if ((p->target != PIPE_TEXTURE_1D && p->target != PIPE_TEXTURE_2D &&
        p->target != PIPE_TEXTURE_RECT && p->target != PIPE_TEXTURE_CUBE) ||
       p->array_size != (p->target == PIPE_TEXTURE_CUBE ? 6 : 1) || !p->width0 || !p->height0)
      return false;
   if ((zls = zls_sampled(res))) {
      int bias = 31 + (ss ? (int)lroundf(ss->lod_bias * 8) : 0);

      /* word 0 as a copy's of one level, nearest (no F32 is filtered);
       * word 1 type 4, F32M, the size as w - 1 and h - 1 (GXM's for every
       * type but the twiddled square and the cube map); word 2 the tiles */
      words[0] = (uint32_t)CLAMP(bias, 0, 63) << 21 |
                 (sampler_bits(ss) & ~(1u << 9 | 3u << 10 | 3u << 12));
      words[1] = 4u << 29 | 0x13u << 24 | (p->width0 - 1) << 12 | (p->height0 - 1);
      words[2] = zls->bo->va;
      words[3] = 0;
      res->sampled = zls->bo;
   } else if (sgx_resource_linear(res, ss)) {
      uint32_t fmt, swizzle;

      /* the 2D engine's way (apple_sgx_hw.c, blt_tex: iOS's for an
       * IOSurface): the content itself, its stride in 16 bytes less 2;
       * bits 11:9 all set, or the rows come out skewed -- every other value
       * of the three was tried (gltex), and the minification filter they
       * are for twiddled textures is lost: point sampling.  Type 6 (GXM's
       * linear strided), the format and its swizzle as a copy's (M37: the
       * sampler reads B G R A by swizzle 1, ARGB, not by itself) */
      native_format(p, &fmt, &swizzle);
      words[0] = (res->stride[0] / 16 - 2) << 16 | (sampler_bits(ss) & ~0xe00u) | 7u << 9;
      words[1] = 6u << 29 | fmt << 24 | (p->width0 - 1) << 12 | (p->height0 - 1);
      words[2] = res->bo->va + res->offset[0];
      words[3] = swizzle << 28;
      res->sampled = res->bo;
   } else {
      bool cube = p->target == PIPE_TEXTURE_CUBE;
      unsigned first, last, w, h, cw, ch, clevels;
      uint32_t fmt, swizzle, va;
      int bias;

      sampled_levels(res, view, ss, &first, &last);
      if (res->tw_gpu && res->tw && res->tw_seq == res->seq && first >= res->tw_first &&
          first < res->tw_first + res->tw_levels) {
         /* (twiddled render-to-texture) the chain renders wrote: its
          * level `first` where it is, the padding made the edge's first */
         uint32_t off;

         if (res->tw_pad && !tw_pad_fill(ctx, res))
            return false;
         sgx_resource_tw_level(res, first, &off, &cw, &ch);
         va = res->tw->va + off;
         clevels = res->tw_levels - (first - res->tw_first);
      } else {
         if ((!res->tw || res->tw_seq != res->seq || res->tw_first != first) &&
             !copy_texture(ctx, res, first))
            return false;
         va = res->tw->va;
         cw = res->tw_w;
         ch = res->tw_h;
         clevels = res->tw_levels;
      }
      w = u_minify(p->width0, first);
      h = u_minify(p->height0, first);
      /* bits 20:17 the last level the sampler goes down to (iOS's 4 x 4
       * cube map, one level, has 0; glmip): with no mip filter, level 0's
       * alone; bits 26:21 the LOD bias in eighths, 31 none (iOS's corpus:
       * 39 for 1.0, 43 for 1.5 -- Vita3K's SceGxmTexture, the same words) */
      bias = 31 + (ss ? (int)lroundf(ss->lod_bias * 8) : 0);
      words[0] = (uint32_t)CLAMP(bias, 0, 63) << 21 |
                 MIN2(last - first, clevels - 1) << 17 | sampler_bits(ss);
      /* word 1: the type in bits 31:29 (0 twiddled, 2 a cube map -- iOS's
       * t04, 0x4c020002 -- 5 twiddled of any size, 6 strided: GXM's
       * SceGxmTextureType), the format in 28:24, the size: log2 w in 19:16
       * and log2 h in 3:0, or w - 1 in 23:12 and h - 1 in 11:0 */
      native_format(p, &fmt, &swizzle);
      /* (M43) a copy of half floats, R G B A: swizzle ABGR */
      if (sgx_resource_copy_f16(p)) {
         fmt = 0x1b;
         swizzle = 0;
      }
      /* depth: F32 (0x12), its one channel raw; nearest -- the sampler
       * filters no F32 (iOS has no OES_texture_float_linear) */
      if (util_format_is_depth_or_stencil(p->format)) {
         fmt = 0x12;
         swizzle = 0;
         words[0] &= ~(1u << 9 | 3u << 10 | 3u << 12);
      }
      if (cube || (util_is_power_of_two_nonzero(w) && util_is_power_of_two_nonzero(h)))
         words[1] = (cube ? 2u << 29 : 0) | fmt << 24 |
                    util_logbase2(cw) << 16 | util_logbase2(ch);
      else
         words[1] = 5u << 29 | fmt << 24 | (w - 1) << 12 | (h - 1);
      words[2] = va;
      words[3] = swizzle << 28;
      res->sampled = res->tw;
   }
   return true;
}

void
sgx_resource_screen_init(struct sgx_screen *screen)
{
   screen->base.resource_create = sgx_resource_create;
   screen->base.resource_destroy = sgx_resource_destroy;
   screen->base.resource_get_handle = sgx_resource_get_handle;
   screen->base.resource_from_handle = sgx_resource_from_handle;
}

/* ---- a depth/stencil buffer's content for the CPU (M35) -------------------
 *
 * Depth and stencil live in the render's tiles, and in memory only as the
 * ISP stores them (M24, res->zls): 32 x 32 pixels a tile, row by row, 4
 * bytes a pixel -- F32 depth alone, or 24-bit depth with the stencil in the
 * top byte -- tile (x, y) at (x + y * S) * 4 KiB, S two tiles for every 64
 * pixels of the width (the level's).  F32 depth with stencil (M43,
 * SGX_ZLS_F32S8): 5 bytes a pixel, 5 KiB a tile, each row of 32 a stream
 * of 160 bytes -- for each pixel the stencil, then the depth's bits as a
 * key that sorts as an integer (a positive float's sign bit flipped, a
 * negative one's every bit), most significant byte first -- each 16 bytes
 * of which are stored reversed (found from a pattern of known depths and
 * stencils, every pixel of a 256 x 256 buffer).  A map of a level's layer
 * brings the resource's own linear copy of it, in its format, up to date
 * from them (or from a clear no render has done yet); an unmap that wrote
 * puts it back, for the next render to load. */
struct sgx_zls *
sgx_resource_zls(struct sgx_resource *res, unsigned level, unsigned layer)
{
   unsigned n = (res->base.last_level + 1) * res->base.array_size;

   if (level > res->base.last_level || layer >= res->base.array_size)
      return NULL;
   if (!res->zls) {
      if (!(res->zls = CALLOC(n, sizeof(*res->zls))))
         return NULL;
      res->nzls = n;
   }
   return &res->zls[level * res->base.array_size + layer];
}

/* (map: the tiles -- the buffer's, or a cached copy of one row of them,
 * y then within it) */
static uint32_t *
zls_texel(uint8_t *map, unsigned w, unsigned x, unsigned y)
{
   unsigned s = 2 * DIV_ROUND_UP(w, 64);

   return (uint32_t *)(map + (x / 32 + y / 32 * s) * 4096) + (y % 32) * 32 + x % 32;
}

/* (M43) an SGX_ZLS_F32S8 pixel's byte i (0 the stencil, 1..4 the key) */
static uint8_t *
zls_f32s8_byte(uint8_t *map, unsigned w, unsigned x, unsigned y, unsigned i)
{
   unsigned s = 2 * DIV_ROUND_UP(w, 64), at = 5 * (x % 32) + i;

   return map + (x / 32 + y / 32 * s) * 5120 + (y % 32) * 160 + (at & ~15u) + 15 - at % 16;
}

/* pixel (x, y)'s depth and stencil as the ISP stored them in format f */
static void
zls_get(uint8_t *map, enum sgx_zls_format f, unsigned w, unsigned x, unsigned y, float *z,
        uint8_t *st)
{
   uint32_t wd;

   if (f == SGX_ZLS_F32S8) {
      uint32_t key = 0;

      for (unsigned i = 1; i <= 4; i++)
         key = key << 8 | *zls_f32s8_byte(map, w, x, y, i);
      wd = key & 0x80000000u ? key ^ 0x80000000u : ~key;
      memcpy(z, &wd, 4);
      *st = *zls_f32s8_byte(map, w, x, y, 0);
      return;
   }
   wd = *zls_texel(map, w, x, y);
   if (f == SGX_ZLS_D24S8) {
      *z = (wd & 0xffffff) / 16777215.0f;
      *st = wd >> 24;
   } else {
      memcpy(z, &wd, 4);
      *st = 0;
   }
}

static void
zls_put(uint8_t *map, enum sgx_zls_format f, unsigned w, unsigned x, unsigned y, float z,
        uint8_t st)
{
   uint32_t wd;

   if (f == SGX_ZLS_F32S8) {
      uint32_t key;

      memcpy(&wd, &z, 4);
      key = wd & 0x80000000u ? ~wd : wd ^ 0x80000000u;
      *zls_f32s8_byte(map, w, x, y, 0) = st;
      for (unsigned i = 1; i <= 4; i++)
         *zls_f32s8_byte(map, w, x, y, i) = key >> (32 - 8 * i);
      return;
   }
   if (f == SGX_ZLS_D24S8) {
      /* (in doubles: 1.0 in floats came to 2^24, a carry into the
       * stencil) */
      wd = (uint32_t)st << 24 | (uint32_t)(CLAMP(z, 0.0f, 1.0f) * 16777215.0 + 0.5);
   } else {
      memcpy(&wd, &z, 4);
   }
   *zls_texel(map, w, x, y) = wd;
}

/* One row of tiles (32 rows of pixels) of a level's ZLS buffer: its bytes
 * and where row r of them starts.  The buffer is write-combined, so the CPU
 * never reads or writes it a texel at a time: a texel-by-texel read of
 * uncached memory is a bus round trip each (a 640 x 1136 shadow map was
 * seconds a frame, glmark2 shadow and refract) -- a row of tiles is moved
 * in one memcpy, into or out of a cached copy, and decoded there. */
static uint32_t
zls_band_bytes(unsigned w, enum sgx_zls_format f)
{
   return 2 * DIV_ROUND_UP(w, 64) * (f == SGX_ZLS_F32S8 ? 5120 : 4096);
}

static bool
zs_to_linear(struct sgx_resource *res, unsigned level, unsigned layer)
{
   struct pipe_resource *p = &res->base;
   struct sgx_zls *zls = sgx_resource_zls(res, level, layer);
   unsigned w = u_minify(p->width0, level), h = u_minify(p->height0, level);
   bool stencil = util_format_has_stencil(util_format_description(p->format));
   bool depth = util_format_has_depth(util_format_description(p->format));
   bool tiles = zls && zls->bo && zls->valid && sgx_bo_map(zls->bo);
   enum sgx_zls_format f = sgx_zls_format(p->format);
   uint8_t *map = sgx_bo_map(res->bo);
   uint32_t bb = zls_band_bytes(w, f);
   float *z = MALLOC(w * sizeof(float));
   uint8_t *st = MALLOC(w);
   uint8_t *band = NULL;

   if (!map || !z || !st || !zls) {
      FREE(z);
      FREE(st);
      return false;
   }
   /* (never stored nor cleared: the copy is what there is) */
   if (!tiles && !zls->cleared) {
      FREE(z);
      FREE(st);
      return true;
   }
   /* (a clear's depth replaces the stored one: the tiles are read for the
    * stencil alone then) */
   if (tiles && zls->cleared && !stencil)
      tiles = false;
   if (tiles && !(band = MALLOC(bb))) {
      FREE(z);
      FREE(st);
      return false;
   }
   if (tiles)
      sgx_bo_wait(zls->bo, -1);
   for (unsigned y = 0; y < h; y++) {
      uint8_t *row = map + res->offset[level] + layer * res->layer_size[level] +
                     y * res->stride[level];

      if (tiles && y % 32 == 0) {
         uint32_t at = y / 32 * bb;

         memcpy(band, zls->bo->map + at, MIN2(bb, zls->bo->size - MIN2(at, zls->bo->size)));
      }
      for (unsigned x = 0; x < w; x++) {
         z[x] = 0;
         st[x] = 0;
         if (tiles)
            zls_get(band, f, w, x, y % 32, &z[x], &st[x]);
         if (zls->cleared)
            z[x] = zls->clear;
      }
      if (depth)
         util_format_pack_z_float(p->format, row, z, w);
      if (stencil)
         util_format_pack_s_8uint(p->format, row, st, w);
   }
   FREE(band);
   FREE(z);
   FREE(st);
   return true;
}

static void
linear_to_zs(struct sgx_screen *screen, struct sgx_resource *res, unsigned level,
             unsigned layer)
{
   struct pipe_resource *p = &res->base;
   struct sgx_zls *zls = sgx_resource_zls(res, level, layer);
   unsigned lw = u_minify(p->width0, level), lh = u_minify(p->height0, level);
   bool stencil = util_format_has_stencil(util_format_description(p->format));
   bool depth = util_format_has_depth(util_format_description(p->format));
   enum sgx_zls_format f = sgx_zls_format(p->format);
   uint8_t *map = sgx_bo_map(res->bo);
   uint32_t bb = zls_band_bytes(lw, f);
   float *z = MALLOC(lw * sizeof(float));
   uint8_t *st = MALLOC(lw);
   uint8_t *band = CALLOC(1, bb);

   if (zls && !zls->bo) {
      zls->bo = sgx_bo_create(&screen->dev, sgx_frame_zls_size(lw, lh, f), 0, 0);
      zls->valid = false;
   }
   if (map && z && st && band && zls && zls->bo && sgx_bo_map(zls->bo)) {
      sgx_bo_wait(zls->bo, -1);
      for (unsigned y = 0; y < lh; y++) {
         const uint8_t *row = map + res->offset[level] + layer * res->layer_size[level] +
                              y * res->stride[level];

         if (depth)
            util_format_unpack_z_float(p->format, z, row, lw);
         if (stencil)
            util_format_unpack_s_8uint(p->format, st, row, lw);
         for (unsigned x = 0; x < lw; x++)
            zls_put(band, f, lw, x, y % 32, depth ? z[x] : 0, stencil ? st[x] : 0);
         /* a row of tiles done (or the last rows): out in one go */
         if (y % 32 == 31 || y == lh - 1) {
            uint32_t at = y / 32 * bb;

            memcpy(zls->bo->map + at, band, MIN2(bb, zls->bo->size - MIN2(at, zls->bo->size)));
         }
      }
      zls->valid = true;
      zls->cleared = false;
   }
   FREE(band);
   FREE(z);
   FREE(st);
}

/* (M46) data's bytes that only the GPU copy has made the CPU's again (the
 * buffer's dirty_lock held): a read of write-combined memory, slow, and
 * only for a buffer written by sgx_buffer_subdata that the CPU then reads */
static void
buffer_fresh_locked(struct sgx_resource *res)
{
   if (res->stale_lo < res->stale_hi && res->bo && res->data) {
      memcpy(res->data + res->stale_lo, (const uint8_t *)res->bo->map + res->stale_lo,
             res->stale_hi - res->stale_lo);
      sgx_stat_up[SGX_UP_BACK] += res->stale_hi - res->stale_lo;
   }
   res->stale_lo = res->stale_hi = 0;
}

void
sgx_buffer_fresh(struct sgx_resource *res)
{
   if (res->base.target != PIPE_BUFFER || res->stale_lo >= res->stale_hi)
      return;
   simple_mtx_lock(&res->dirty_lock);
   buffer_fresh_locked(res);
   simple_mtx_unlock(&res->dirty_lock);
}

const uint8_t *
sgx_buffer_read_in_place(struct sgx_resource *res, uint32_t lo, uint32_t hi)
{
   const uint8_t *p;

   if (res->base.target != PIPE_BUFFER || lo > hi || hi > res->base.width0)
      return NULL;
   simple_mtx_lock(&res->dirty_lock);
   if (res->stale_lo < res->stale_hi && lo < res->stale_hi && hi > res->stale_lo &&
       lo >= res->stale_lo && hi <= res->stale_hi && res->bo &&
       (res->bo->map || sgx_bo_map(res->bo))) {
      p = res->bo->map;
      simple_mtx_unlock(&res->dirty_lock);
      return p;
   }
   simple_mtx_unlock(&res->dirty_lock);
   /* (only partly behind: those bytes made the CPU's) */
   sgx_buffer_fresh_range(res, lo, hi);
   return res->data ? res->data : res->bo ? sgx_bo_map(res->bo) : NULL;
}

void
sgx_buffer_fresh_range(struct sgx_resource *res, uint32_t lo, uint32_t hi)
{
   if (res->base.target != PIPE_BUFFER || res->stale_lo >= res->stale_hi)
      return;
   simple_mtx_lock(&res->dirty_lock);
   if (lo <= res->stale_lo && hi >= res->stale_hi) {
      buffer_fresh_locked(res);
   } else {
      /* (the rest stays behind: copied again later, the same bytes) */
      lo = MAX2(lo, res->stale_lo);
      hi = MIN2(hi, res->stale_hi);
      if (lo < hi && res->bo && res->data) {
         memcpy(res->data + lo, (const uint8_t *)res->bo->map + lo, hi - lo);
         sgx_stat_up[SGX_UP_BACK] += hi - lo;
      }
   }
   simple_mtx_unlock(&res->dirty_lock);
}

/* (M46) a map that is to write a buffer's new content, its old content
 * discarded (GL_MAP_INVALIDATE_BUFFER_BIT; glBufferData's and a whole
 * buffer's glBufferSubData too, through u_default_buffer_subdata): the
 * buffer's GPU copy itself, mapped -- the application writes where the GPU
 * reads.  A copy a render reads, gathered or running, is left to it and a
 * fresh one taken from the cache: PPSSPP maps its push buffers at a frame's
 * end, right after the draws that read them, and its emulator thread
 * writes the next frame's vertices and indices there -- 1.75 MB a frame
 * the GL thread copied before (glBufferSubData: sgx_buffer_subdata).  The
 * CPU copy is behind by the box then (stale_lo, stale_hi); what it has
 * besides was discarded with the rest.  A vertex or index buffer (not
 * constants: the CPU reads those for every draw), mapped by one thread at a
 * time (not glthread's maps nor persistent ones: a draw takes what those
 * wrote from the CPU copy as it goes), 4 KiB or more of it.  The GPU copy's
 * map, or NULL: the CPU copy then, as before. */
static uint8_t *
buffer_map_direct(struct sgx_context *ctx, struct sgx_resource *res, unsigned usage,
                  const struct pipe_box *box)
{
   struct sgx_screen *screen = sgx_screen(ctx->base.screen);
   const unsigned want = PIPE_MAP_WRITE | PIPE_MAP_DISCARD_WHOLE_RESOURCE;
   uint32_t lo = box->x, hi = box->x + box->width;
   struct sgx_bo *bo;

   if (!(usage & PIPE_MAP_WRITE) ||
       (usage & (PIPE_MAP_READ | PIPE_MAP_THREAD_SAFE | PIPE_MAP_PERSISTENT)) || !res->data ||
       (res->base.bind & PIPE_BIND_CONSTANT_BUFFER) || hi > res->base.width0 || hi - lo < 4096)
      return NULL;
   simple_mtx_lock(&res->dirty_lock);
   if (p_atomic_read(&res->live_maps) > 0) {
      simple_mtx_unlock(&res->dirty_lock);
      return NULL;
   }
   bo = res->bo;
   /* A write that keeps the rest of the buffer (glMapBufferOES with
    * GL_WRITE_ONLY: glmark2's buffer scene, 562 KB a frame written into the
    * CPU copy, then copied on into the GPU's by the next draw): into the GPU
    * copy itself when it holds the content (the CPU copy is not ahead of it)
    * and nothing reads it -- no render gathered or running.  The CPU copy is
    * behind by the box as well then.  Else the CPU copy, as before. */
   if ((usage & want) != want) {
      if (!bo || res->dirty_lo < res->dirty_hi || sgx_batch_reads(ctx, bo) || !sgx_bo_idle(bo) ||
          !(bo->map || sgx_bo_map(bo))) {
         simple_mtx_unlock(&res->dirty_lock);
         return NULL;
      }
      if (res->stale_lo < res->stale_hi) {
         lo = MIN2(lo, res->stale_lo);
         hi = MAX2(hi, res->stale_hi);
      }
      res->stale_lo = lo;
      res->stale_hi = hi;
      sgx_stat_up[SGX_UP_MAPPED] += box->width;
      simple_mtx_unlock(&res->dirty_lock);
      return bo->map;
   }
   if (!bo || sgx_batch_reads(ctx, bo) || !sgx_bo_idle(bo)) {
      /* (four bytes more, as sgx_buffer_bo's: a fetch reads whole words) */
      if (!(bo = sgx_bo_cache_get(&screen->dev, res->base.width0 + 4))) {
         simple_mtx_unlock(&res->dirty_lock);
         return NULL;
      }
      /* (the gathered draws and the kernel hold the old one for their
       * renders: back to the cache after them, M26) */
      sgx_bo_destroy(res->bo);
      res->bo = bo;
      sgx_stat_up[SGX_UP_RENAMED] += hi - lo;
   }
   res->dirty_lo = res->dirty_hi = 0;
   res->dirty_sync = false;
   res->stale_lo = lo;
   res->stale_hi = hi;
   sgx_stat_up[SGX_UP_MAPPED] += hi - lo;
   simple_mtx_unlock(&res->dirty_lock);
   return bo->map;
}

static void *
sgx_transfer_map(struct pipe_context *pctx, struct pipe_resource *prsc, unsigned level,
                 unsigned usage, const struct pipe_box *box, struct pipe_transfer **out)
{
   struct sgx_context *ctx = sgx_context(pctx);
   struct sgx_resource *res = sgx_resource(prsc);
   struct sgx_transfer *trans;
   bool direct = false;
   uint8_t *map;

   /* draws gathered but not rendered that write or read it go first, and
    * renders that do -- not for a buffer: its CPU copy is no render's
    * (M26: sgx_buffer_bo).  Nor for a texture whose linear content no
    * render reads -- sampled through its copy -- or writes (M37): it is the
    * CPU's alone (glamor's glyphs went one render and a wait each). */
   if (!(usage & PIPE_MAP_UNSYNCHRONIZED) && prsc->target != PIPE_BUFFER) {
      bool gpu = res->gpu_written || res->external ||
                 util_format_is_depth_or_stencil(prsc->format) ||
                 ctx->batch.rt == prsc || ctx->batch.zs == prsc ||
                 sgx_batch_reads(ctx, res->bo) || !sgx_bo_idle(res->bo);

      if (gpu && sgx_batch_uses(ctx, prsc))
         sgx_batch_flush(ctx);
      if (gpu && !sgx_bo_wait(res->bo, -1))
         return NULL;
   }
   /* (twiddled render-to-texture: what renders wrote is in the copy) */
   if (prsc->target != PIPE_BUFFER && res->tw_gpu) {
      if (sgx_batch_uses(ctx, prsc))
         sgx_batch_flush(ctx);
      sgx_resource_bo_current(res);
   }
   /* a depth clear at the start of a render that has no draws yet: the
    * buffer's own from now on (what the CPU reads, or writes over) */
   if (ctx->batch.zs_cleared && !ctx->batch.ndraws && ctx->fb.zsbuf.texture == prsc) {
      struct sgx_zls *zls = sgx_resource_zls(res, ctx->fb.zsbuf.level, ctx->fb.zsbuf.first_layer);

      if (zls) {
         zls->cleared = true;
         zls->clear = ctx->batch.depth_clear;
      }
      ctx->batch.zs_cleared = false;
   }
   /* depth and stencil from the ISP's tiles, unless all of it is to be
    * written (the level's layers the box takes) */
   if (util_format_is_depth_or_stencil(prsc->format) && prsc->target != PIPE_BUFFER &&
       !(usage & PIPE_MAP_DISCARD_WHOLE_RESOURCE) &&
       !((usage & PIPE_MAP_DISCARD_RANGE) && box->width == (int)u_minify(prsc->width0, level) &&
         box->height == (int)u_minify(prsc->height0, level))) {
      for (int z = box->z; z < box->z + MAX2(box->depth, 1); z++)
         if (!zs_to_linear(res, level, z))
            return NULL;
   }
   /* (M46) the GPU copy itself, or what only the GPU copy has the CPU's
    * again first */
   if (prsc->target == PIPE_BUFFER && (map = buffer_map_direct(ctx, res, usage, box))) {
      direct = true;
   } else {
      if (prsc->target == PIPE_BUFFER)
         sgx_buffer_fresh(res);
      if (!(map = res->data ? res->data : sgx_bo_map(res->bo)))
         return NULL;
   }
   /* (a map glthread makes in the application's thread: nothing of the
    * context's -- M34) */
   trans = usage & PIPE_MAP_THREAD_SAFE ? CALLOC_STRUCT(sgx_transfer) :
                                          slab_zalloc(&ctx->transfer_pool);
   if (!trans)
      return NULL;
   if (prsc->target == PIPE_BUFFER && (usage & (PIPE_MAP_THREAD_SAFE | PIPE_MAP_PERSISTENT)))
      p_atomic_inc(&res->live_maps);
   trans->direct = direct;
   pipe_resource_reference(&trans->base.resource, prsc);
   trans->base.level = level;
   trans->base.usage = usage;
   trans->base.box = *box;
   *out = &trans->base;

   if (prsc->target == PIPE_BUFFER)
      return map + box->x;

   trans->base.stride = res->stride[level];
   trans->base.layer_stride = res->layer_size[level];
   return map + res->offset[level] + box->z * res->layer_size[level] +
          (box->y / util_format_get_blockheight(prsc->format)) * res->stride[level] +
          (box->x / util_format_get_blockwidth(prsc->format)) *
          util_format_get_blocksize(prsc->format);
}

/* bytes [lo, hi) of a buffer written: what its GPU copy is behind by */
static void
dirty_add(struct sgx_resource *res, uint32_t lo, uint32_t hi)
{
   if (res->dirty_lo >= res->dirty_hi) {
      res->dirty_lo = lo;
      res->dirty_hi = hi;
   } else {
      res->dirty_lo = MIN2(res->dirty_lo, lo);
      res->dirty_hi = MAX2(res->dirty_hi, hi);
   }
}

static void
buffer_written(struct sgx_resource *res, uint32_t lo, uint32_t hi, unsigned usage)
{
   if (lo >= hi)
      return;
   simple_mtx_lock(&res->dirty_lock);
   dirty_add(res, lo, hi);
   res->dirty_sync |= !(usage & PIPE_MAP_UNSYNCHRONIZED);
   simple_mtx_unlock(&res->dirty_lock);
}

/* a map with PIPE_MAP_FLUSH_EXPLICIT wrote what it flushes (u_upload_mgr
 * maps the rest of its buffer, and flushes what it handed out) */
static void
sgx_transfer_flush_region(struct pipe_context *pctx, struct pipe_transfer *ptrans,
                          const struct pipe_box *box)
{
   if (ptrans->resource->target == PIPE_BUFFER && !((struct sgx_transfer *)ptrans)->direct)
      buffer_written(sgx_resource(ptrans->resource), ptrans->box.x + box->x,
                     ptrans->box.x + box->x + box->width, ptrans->usage);
}

static void
sgx_transfer_unmap(struct pipe_context *pctx, struct pipe_transfer *ptrans)
{
   struct sgx_context *ctx = sgx_context(pctx);
   struct sgx_resource *res = sgx_resource(ptrans->resource);

   if (ptrans->usage & PIPE_MAP_WRITE) {
      const struct pipe_box *box = &ptrans->box;

      res->seq++;
      /* a box of level 0 of a 2D texture of one level: the copy made again
       * for it alone (M37: copy_texture) */
      if (ptrans->resource->target != PIPE_BUFFER && !ptrans->level &&
          !ptrans->resource->last_level && ptrans->resource->array_size == 1 &&
          (ptrans->resource->target == PIPE_TEXTURE_2D ||
           ptrans->resource->target == PIPE_TEXTURE_RECT) &&
          !box->z && box->depth == 1 && box->width > 0 && box->height > 0) {
         if (!res->tw_writes) {
            res->tw_x0 = box->x;
            res->tw_y0 = box->y;
            res->tw_x1 = box->x + box->width;
            res->tw_y1 = box->y + box->height;
         } else {
            res->tw_x0 = MIN2(res->tw_x0, (unsigned)box->x);
            res->tw_y0 = MIN2(res->tw_y0, (unsigned)box->y);
            res->tw_x1 = MAX2(res->tw_x1, (unsigned)(box->x + box->width));
            res->tw_y1 = MAX2(res->tw_y1, (unsigned)(box->y + box->height));
         }
         res->tw_writes++;
      }
      /* (a map that was the GPU copy: written where the GPU reads, M46) */
      if (ptrans->resource->target == PIPE_BUFFER && !(ptrans->usage & PIPE_MAP_FLUSH_EXPLICIT) &&
          !((struct sgx_transfer *)ptrans)->direct)
         buffer_written(res, ptrans->box.x, ptrans->box.x + ptrans->box.width, ptrans->usage);
      if (util_format_is_depth_or_stencil(ptrans->resource->format) &&
          ptrans->resource->target != PIPE_BUFFER) {
         for (int z = box->z; z < box->z + MAX2(box->depth, 1); z++)
            linear_to_zs(sgx_screen(pctx->screen), res, ptrans->level, z);
      }
   }
   if (ptrans->resource->target == PIPE_BUFFER &&
       (ptrans->usage & (PIPE_MAP_THREAD_SAFE | PIPE_MAP_PERSISTENT)))
      p_atomic_dec(&res->live_maps);

   pipe_resource_reference(&ptrans->resource, NULL);
   if (ptrans->usage & PIPE_MAP_THREAD_SAFE)
      FREE(ptrans);
   else
      slab_free(&ctx->transfer_pool, ptrans);
}

struct sgx_bo *
sgx_buffer_bo(struct sgx_context *ctx, struct sgx_resource *res, uint32_t read_lo,
              uint32_t read_hi)
{
   struct sgx_screen *screen = sgx_screen(ctx->base.screen);
   struct sgx_bo *bo;
   uint32_t lo, hi;

   simple_mtx_lock(&res->dirty_lock);
   /* mapped while it is drawn from: what the draw reads, as it is (glthread
    * writes its uploads on and on, before the draws that read them) */
   if (p_atomic_read(&res->live_maps) > 0 && read_lo < MIN2(read_hi, res->base.width0))
      dirty_add(res, read_lo, MIN2(read_hi, res->base.width0));
   bo = res->bo;
   lo = res->dirty_lo;
   hi = res->dirty_hi;
   if (bo && lo >= hi) {
      simple_mtx_unlock(&res->dirty_lock);
      return bo;
   }
   if (bo && res->dirty_sync && (sgx_batch_reads(ctx, bo) || !sgx_bo_idle(bo))) {
      /* a render reads the old content: the gathered draws or the kernel
       * keep the old copy for it */
      sgx_bo_destroy(bo);
      res->bo = bo = NULL;
   }
   if (!bo) {
      /* (four bytes more: a fetch reads whole words, three bytes of RGB8
       * at the end too) */
      if (!(bo = sgx_bo_cache_get(&screen->dev, res->base.width0 + 4))) {
         simple_mtx_unlock(&res->dirty_lock);
         return NULL;
      }
      res->bo = bo;
      lo = 0;
      hi = res->base.width0;
   }
   sgx_copy((uint8_t *)bo->map + lo, res->data + lo, hi - lo);
   sgx_stat_up[SGX_UP_ON] += hi - lo;
   res->dirty_lo = res->dirty_hi = 0;
   res->dirty_sync = false;
   simple_mtx_unlock(&res->dirty_lock);
   return bo;
}

/* (twiddled render-to-texture) levels from `from` + 1 to `to` of the copy
 * by the CPU, in the copy itself: each a 2 x 2 box filter of the one
 * above, its bytes rounded -- the small ones the pixel back end does not
 * take (under 4 x 4), a few texels each */
static bool
tw_tail(struct sgx_context *ctx, struct sgx_resource *res, unsigned from, unsigned to)
{
   const struct pipe_resource *p = &res->base;

   if (sgx_batch_uses(ctx, &res->base))
      sgx_batch_flush(ctx);
   if (!sgx_bo_wait(res->tw, -1) || !sgx_bo_map(res->tw))
      return false;
   for (unsigned l = from + 1; l <= to; l++) {
      unsigned asw = u_minify(p->width0, l - 1), ash = u_minify(p->height0, l - 1);
      unsigned aw = u_minify(p->width0, l), ah = u_minify(p->height0, l), sw, sh, dw, dh;
      uint32_t so, d_o;
      struct twiddle ts, td;
      const uint8_t *s;
      uint8_t *d;

      sgx_resource_tw_level(res, l - 1, &so, &sw, &sh);
      sgx_resource_tw_level(res, l, &d_o, &dw, &dh);
      if (!twiddle_init(&ts, sw, sh))
         return false;
      if (!twiddle_init(&td, dw, dh)) {
         FREE(ts.mx);
         return false;
      }
      s = (const uint8_t *)res->tw->map + so;
      d = (uint8_t *)res->tw->map + d_o;
      for (unsigned y = 0; y < ah; y++) {
         unsigned y0 = MIN2(2 * y, ash - 1), y1 = MIN2(2 * y + 1, ash - 1);

         for (unsigned x = 0; x < aw; x++) {
            unsigned x0 = MIN2(2 * x, asw - 1), x1 = MIN2(2 * x + 1, asw - 1);
            const uint8_t *a = s + 4 * twiddle_at(&ts, x0, y0), *b = s + 4 * twiddle_at(&ts, x1, y0);
            const uint8_t *c = s + 4 * twiddle_at(&ts, x0, y1), *e = s + 4 * twiddle_at(&ts, x1, y1);
            uint8_t *o = d + 4 * twiddle_at(&td, x, y);

            for (unsigned k = 0; k < 4; k++)
               o[k] = (a[k] + b[k] + c[k] + e[k] + 2) >> 2;
         }
      }
      FREE(ts.mx);
      FREE(td.mx);
   }
   res->seq++;
   res->tw_seq = res->seq;
   res->tw_gpu = true;
   return true;
}

/* (twiddled render-to-texture) glGenerateMipmap on the GPU, for a texture
 * renders wrote: each level drawn from the one above into its place in the
 * copy by u_blitter's blit (bilinear, which is the box filter at half the
 * size), the copy sampled where renders wrote it -- nothing copied; the
 * levels under 4 x 4 by tw_tail, after a wait for the blits.  A texture
 * the CPU wrote keeps the CPU's way for now.  False: the CPU's way. */
static bool
gen_mipmap_gpu(struct sgx_context *ctx, struct sgx_resource *res, enum pipe_format format,
               unsigned base_level, unsigned last_level, unsigned first_layer,
               unsigned last_layer)
{
   const struct pipe_resource *p = &res->base;
   unsigned lg = base_level;
   bool ok;

   if (first_layer || last_layer || format != p->format || !res->gpu_written ||
       !tw_rt_ok(res) || !sgx_resource_tw_prepare(ctx, res, base_level))
      return false;
   while (lg < last_level && sgx_resource_tw_target(res, lg + 1))
      lg++;
   /* (the padding is made the edge's once, at the end: the blits at half
    * the size do not read it) */
   res->tw_pad = false;
   ctx->in_genmip = true;
   ok = lg == base_level ||
        util_gen_mipmap(&ctx->base, &res->base, format, base_level, lg, 0, 0,
                        PIPE_TEX_FILTER_LINEAR);
   ctx->in_genmip = false;
   if (ok && lg < last_level)
      ok = tw_tail(ctx, res, lg, last_level);
   if (!ok)
      return false;
   res->tw_pad = !util_is_power_of_two_nonzero(p->width0) ||
                 !util_is_power_of_two_nonzero(p->height0);
   return true;
}

/* glGenerateMipmap by the CPU (M28): each level a 2 x 2 box filter of the
 * one above (one texel of it where the level above has only one across or
 * down), through util_format's floats -- the blit util_gen_mipmap would
 * use scales, which the driver does not */
static bool
sgx_generate_mipmap(struct pipe_context *pctx, struct pipe_resource *prsc,
                    enum pipe_format format, unsigned base_level, unsigned last_level,
                    unsigned first_layer, unsigned last_layer)
{
   struct sgx_context *ctx = sgx_context(pctx);
   struct sgx_resource *res = sgx_resource(prsc);
   unsigned w = prsc->width0;
   float *buf;
   uint8_t *map, *line;

   if (prsc->target == PIPE_BUFFER || prsc->target == PIPE_TEXTURE_3D || !res->bo ||
       util_format_is_compressed(format) || util_format_is_depth_or_stencil(format) ||
       util_format_is_pure_integer(format))
      return false;
   if (gen_mipmap_gpu(ctx, res, format, base_level, last_level, first_layer, last_layer))
      return true;
   /* draws that write or read it go first, and renders that do */
   if (sgx_batch_uses(ctx, prsc))
      sgx_batch_flush(ctx);
   /* (what renders wrote into the twiddled copy: the linear content first) */
   sgx_resource_bo_current(res);
   if (!sgx_bo_wait(res->bo, -1) || !(map = sgx_bo_map(res->bo)) ||
       !(buf = MALLOC(3 * 4 * MAX2(w, 1) * sizeof(float))))
      return false;
   /* (the level above's two rows into cached memory first, each in one
    * memcpy: the map is write-combined, and util_format's unpackers read it
    * element by element, an uncached bus round trip each -- glmark2
    * refract's 1280 x 2272 target, mipmapped every frame) */
   if (!(line = MALLOC(2 * MAX2(res->stride[base_level], 1)))) {
      FREE(buf);
      return false;
   }
   for (unsigned layer = first_layer; layer <= last_layer; layer++) {
      for (unsigned l = base_level + 1; l <= last_level; l++) {
         unsigned sw = u_minify(prsc->width0, l - 1), sh = u_minify(prsc->height0, l - 1);
         unsigned dw = u_minify(prsc->width0, l), dh = u_minify(prsc->height0, l);
         const uint8_t *src = map + res->offset[l - 1] + layer * res->layer_size[l - 1];
         uint8_t *dst = map + res->offset[l] + layer * res->layer_size[l];
         float *r0 = buf, *r1 = buf + 4 * w, *out = buf + 8 * w;
         unsigned bytes = util_format_get_stride(format, sw);

         for (unsigned y = 0; y < dh; y++) {
            unsigned y0 = MIN2(2 * y, sh - 1), y1 = MIN2(2 * y + 1, sh - 1);

            memcpy(line, src + y0 * res->stride[l - 1], bytes);
            memcpy(line + bytes, src + y1 * res->stride[l - 1], bytes);
            util_format_unpack_rgba(format, r0, line, sw);
            util_format_unpack_rgba(format, r1, line + bytes, sw);
            for (unsigned x = 0; x < dw; x++) {
               unsigned x0 = MIN2(2 * x, sw - 1), x1 = MIN2(2 * x + 1, sw - 1);

               for (unsigned c = 0; c < 4; c++)
                  out[4 * x + c] = (r0[4 * x0 + c] + r0[4 * x1 + c] + r1[4 * x0 + c] +
                                    r1[4 * x1 + c]) / 4;
            }
            util_format_pack_rgba(format, dst + y * res->stride[l], out, dw);
         }
      }
   }
   FREE(line);
   FREE(buf);
   res->seq++;
   return true;
}

/* (M46) glBufferSubData into a vertex buffer whose GPU copy no render
 * reads: straight into that copy, once -- where Mesa's default wrote the CPU
 * copy and the next draw copied the bytes on into the GPU's (sgx_buffer_bo):
 * PPSSPP uploads every vertex of every frame, and those two copies were 90%
 * of its GL thread's memcpy.  The CPU copy is behind by those bytes then
 * (stale_lo, stale_hi) until something maps it.  Index buffers too (the
 * VDM reads PPSSPP's where they are; a draw whose indices the CPU reads
 * makes the copy the CPU's again first); not constant buffers (the CPU
 * reads those for every draw), a buffer mapped while drawn from, or one
 * without a GPU copy yet. */
static void
sgx_buffer_subdata(struct pipe_context *pctx, struct pipe_resource *prsc, unsigned usage,
                   unsigned offset, unsigned size, const void *data)
{
   struct sgx_context *ctx = sgx_context(pctx);
   struct sgx_resource *res = sgx_resource(prsc);

   if (size >= 64 && res->bo && res->data && offset + size <= prsc->width0 &&
       !(prsc->bind & PIPE_BIND_CONSTANT_BUFFER)) {
      simple_mtx_lock(&res->dirty_lock);
      if (p_atomic_read(&res->live_maps) == 0 && !sgx_batch_reads(ctx, res->bo) &&
          sgx_bo_idle(res->bo)) {
         /* what the CPU copy has that the GPU's has not, first (the next
          * draw's copy, now: never both behind at once) */
         int64_t t0 = ctx->debug_fps ? os_time_get_nano() : 0;

         if (res->dirty_lo < res->dirty_hi) {
            sgx_copy((uint8_t *)res->bo->map + res->dirty_lo, res->data + res->dirty_lo,
                     res->dirty_hi - res->dirty_lo);
            sgx_stat_up[SGX_UP_ON] += res->dirty_hi - res->dirty_lo;
            res->dirty_lo = res->dirty_hi = 0;
            res->dirty_sync = false;
         }
         sgx_copy((uint8_t *)res->bo->map + offset, data, size);
         sgx_stat_up[SGX_UP_DIRECT] += size;
         if (t0)
            sgx_stat_up_ns += os_time_get_nano() - t0;
         if (res->stale_lo >= res->stale_hi) {
            res->stale_lo = offset;
            res->stale_hi = offset + size;
         } else {
            res->stale_lo = MIN2(res->stale_lo, offset);
            res->stale_hi = MAX2(res->stale_hi, offset + size);
         }
         simple_mtx_unlock(&res->dirty_lock);
         return;
      }
      simple_mtx_unlock(&res->dirty_lock);
   }
   sgx_stat_up[SGX_UP_CPU] += size;
   u_default_buffer_subdata(pctx, prsc, usage, offset, size, data);
}

/* glTexSubImage2D, the compositor's way of taking a client's shared-memory
 * frame (labwc while Firefox scrolls: 640 x 1136 a frame, labwc's CPU most
 * of it in copies).  The linear content is written as before
 * (u_default_texture_subdata).  Two things on top:
 *
 *  - a texture of one level written whole while a render may still read
 *    its linear content (sampled linear): a fresh buffer from the cache,
 *    the old one left to the renders, instead of waiting for them;
 *  - a texture the sampler reads through its copy, with the copy's CPU
 *    shadow (tw_cpu, M37): the box twiddled into the shadow straight from
 *    the application's memory too -- the next copy then only copies the
 *    shadow's range over, and never reads the write-combined linear
 *    content back (copy_level's row reads, the slow half of the upload).
 *    The padding beyond the edge: its first column and row, which a
 *    bilinear lookup at the edge reads.
 *
 * SGX_SUBDATA=0: the default's alone. */
static void
sgx_texture_subdata(struct pipe_context *pctx, struct pipe_resource *prsc, unsigned level,
                    unsigned usage, const struct pipe_box *box, const void *data,
                    unsigned stride, uintptr_t layer_stride)
{
   struct sgx_context *ctx = sgx_context(pctx);
   struct sgx_resource *res = sgx_resource(prsc);
   struct sgx_screen *screen = sgx_screen(prsc->screen);
   const struct pipe_resource *p = prsc;
   static int on = -1;
   uint32_t fmt, swizzle;
   unsigned b = 0, tw = 0, th = 0;
   bool simple, shadow = false;

   if (on < 0)
      on = debug_get_bool_option("SGX_SUBDATA", true);
   simple = on && prsc->target != PIPE_BUFFER && !level && !p->last_level &&
            p->array_size == 1 && box->depth == 1 && !box->z &&
            (p->target == PIPE_TEXTURE_2D || p->target == PIPE_TEXTURE_RECT) &&
            !res->external && !res->gpu_written && !res->tw_gpu &&
            !(p->bind & (PIPE_BIND_SHARED | PIPE_BIND_SCANOUT | PIPE_BIND_DISPLAY_TARGET)) &&
            !util_format_is_depth_or_stencil(p->format) && res->bo;
   if (simple) {
      b = native_format(p, &fmt, &swizzle);
      tw = util_next_power_of_two(p->width0);
      th = util_next_power_of_two(p->height0);
   }
   /* (a whole one, the old buffer busy: a fresh one) */
   if (simple && !box->x && !box->y && box->width == (int)p->width0 &&
       box->height == (int)p->height0 && ctx->batch.rt != prsc &&
       (sgx_batch_reads(ctx, res->bo) || !sgx_bo_idle(res->bo))) {
      struct sgx_bo *bo = sgx_bo_cache_get(&screen->dev, res->bo->size);

      if (bo) {
         sgx_bo_destroy(res->bo);
         res->bo = bo;
      }
   }
   /* (the shadow current for every box since the copy was made) */
   shadow = simple && b && b == util_format_get_blocksize(p->format) && res->tw_cpu &&
            res->tw && !res->tw_first && res->tw_levels == 1 && res->tw_w == tw &&
            res->tw_h == th && res->tw_cpu_writes == res->tw_writes &&
            res->tw_writes == res->seq - res->tw_seq;
   u_default_texture_subdata(pctx, prsc, level, usage, box, data, stride, layer_stride);
   if (shadow) {
      struct twiddle t;
      unsigned x1 = box->x + box->width, y1 = box->y + box->height;

      if (!twiddle_init(&t, tw, th)) {
         res->tw_cpu_writes = 0;
         return;
      }
      for (unsigned y = box->y; y < y1 + (y1 == p->height0 && th > p->height0); y++) {
         /* (the row past the bottom edge: the last one's again) */
         const uint8_t *src = (const uint8_t *)data + (MIN2(y, y1 - 1) - box->y) * stride;

         for (unsigned x = box->x; x < x1 + (x1 == p->width0 && tw > p->width0); x++) {
            uint8_t *d = res->tw_cpu + twiddle_at(&t, x, y) * b;
            const uint8_t *s = src + (MIN2(x, x1 - 1) - box->x) * b;

            /* (fixed sizes: inlined, unaligned-safe) */
            if (b == 4)
               memcpy(d, s, 4);
            else if (b == 2)
               memcpy(d, s, 2);
            else
               *d = *s;
         }
      }
      FREE(t.mx);
      /* (u_default_texture_subdata's unmap counted the box in tw_writes) */
      res->tw_cpu_writes++;
   } else if (simple) {
      res->tw_cpu_writes = 0;
   }
}

void
sgx_resource_context_init(struct pipe_context *pctx)
{
   pctx->buffer_map = sgx_transfer_map;
   pctx->texture_map = sgx_transfer_map;
   pctx->buffer_unmap = sgx_transfer_unmap;
   pctx->texture_unmap = sgx_transfer_unmap;
   pctx->transfer_flush_region = sgx_transfer_flush_region;
   pctx->buffer_subdata = sgx_buffer_subdata;
   pctx->generate_mipmap = sgx_generate_mipmap;
   pctx->texture_subdata = sgx_texture_subdata;
}
