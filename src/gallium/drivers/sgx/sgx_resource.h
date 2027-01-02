/*
 * Copyright 2026 Project Cascadia
 * SPDX-License-Identifier: MIT
 */
#ifndef SGX_RESOURCE_H
#define SGX_RESOURCE_H

#include "pipe/p_state.h"
#include "util/simple_mtx.h"
#include "util/u_transfer.h"

struct sgx_bo;
struct sgx_context;
struct sgx_screen;

/* Every resource is linear: rows of stride bytes, levels and layers one
 * after another.  A texture the GPU samples also gets a twiddled copy, made
 * by the CPU when the linear content has changed since (seq): every level
 * and face, in Morton order, padded to powers of two, as the sampler
 * lays them out (M28: sgx_resource_texture) -- its texels as they are for
 * the formats the sampler has (M37: native_format()), else RGBA8 -- unless
 * it is sampled as it is (sgx_resource_linear()). */
struct sgx_resource {
   struct pipe_resource base;
   struct sgx_bo *bo;
   /* a buffer's (M26): data is the CPU's copy, what maps see; bo the
    * GPU's, made at the first draw that reads the buffer from there, and
    * behind data by the bytes [dirty_lo, dirty_hi) -- written since by maps
    * that were synchronized too if dirty_sync */
   uint8_t *data;
   uint32_t dirty_lo, dirty_hi;
   bool dirty_sync;
   /* (M34) the maps that stay while draws read it -- glthread's uploads, in
    * the application's thread: each draw takes what it reads of data as it
    * is -- and the lock the dirty bytes are under (both threads') */
   int live_maps;
   simple_mtx_t dirty_lock;
   /* (M46) and data behind the GPU copy by the bytes [stale_lo, stale_hi):
    * written into it alone (sgx_buffer_subdata: a vertex buffer the CPU
    * does not read), made the CPU's again before anything maps data (never
    * both behind at once) */
   uint32_t stale_lo, stale_hi;
   uint32_t stride[PIPE_MAX_TEXTURE_LEVELS];      /* bytes per row */
   uint32_t layer_size[PIPE_MAX_TEXTURE_LEVELS];  /* bytes per layer or slice */
   uint32_t offset[PIPE_MAX_TEXTURE_LEVELS];      /* of each level */
   uint32_t seq;                                  /* bumped at every write */
   struct sgx_bo *tw;                             /* the twiddled copy */
   uint32_t tw_seq;                               /* the content it was made from */
   unsigned tw_w, tw_h;                           /* its size (linear: the stride's) */
   unsigned tw_levels;                            /* its levels (of each face, M28) */
   unsigned tw_first;                             /* the level its level 0 is (M35) */
   /* (M37) the writes since the copy was made, when every one of them was
    * a box of level 0 of a texture of one level (tw_writes of the seq
    * bumps since tw_seq): that box alone made again, in the CPU's shadow
    * of the copy (tw_cpu, cached memory) and from there into the copy --
    * a new one when a render may read the old (copy on write) */
   unsigned tw_writes;
   /* of those, the ones sgx_texture_subdata also wrote into tw_cpu (from
    * the application's cached memory): all of them, and the box needs no
    * read of the write-combined linear content */
   unsigned tw_cpu_writes;
   unsigned tw_x0, tw_y0, tw_x1, tw_y1;
   uint8_t *tw_cpu;
   struct sgx_bo *sampled;                        /* what the last state words point at */
   bool external;                                 /* shared: others may write it */
   bool gpu_written;                              /* a render has written it */
   /* GL_EXT_discard_framebuffer / glInvalidateFramebuffer: skip
    * SGX_TP_BG_RELOAD on the next render into this single-level 2D target. */
   bool color_discarded;
   /* renders into it go into the twiddled copy, at the level's place
    * (sgx_resource_tw_prepare: iOS's twiddled render-to-texture), the
    * copy then newer than the linear content (tw_gpu) */
   bool tw_rt, tw_gpu;
   /* a depth buffer's tiles (M24), each level's face or layer its own
    * (M43: a depth texture's levels rendered to), level * array_size +
    * layer; made at their first use */
   struct sgx_zls *zls;
   unsigned nzls;
};

static inline struct sgx_resource *
sgx_resource(struct pipe_resource *p)
{
   return (struct sgx_resource *)p;
}

/* The ISP's tiles of one level and layer of a depth buffer, as a render
 * stores them (M24) */
struct sgx_zls {
   struct sgx_bo *bo;
   bool valid;                                    /* a render has stored them */
   bool cleared;                                  /* cleared since, to clear */
   float clear;
};

/* a level's layer's tiles (state made the first time, the buffer not), or
 * NULL when there is no memory for the state */
struct sgx_zls *sgx_resource_zls(struct sgx_resource *res, unsigned level, unsigned layer);

/* whether p's copy for the sampler is four half floats (M43) */
bool sgx_resource_copy_f16(const struct pipe_resource *p);

/* the program's swizzle on the sampler's texel for p's format (M45: R8,
 * RG8), pipe_swizzle each; false when there is none */
bool sgx_resource_swizzle(const struct pipe_resource *p, uint8_t swz[4]);

struct sgx_transfer {
   struct pipe_transfer base;
   /* (M46) a buffer's map that is its GPU copy itself (buffer_map_direct()):
    * nothing to copy on at the unmap */
   bool direct;
};

/* Whether res is sampled as it is, linear (M16): a format the sampler has
 * (native_format(), M37), one level, written by the GPU or by others (a
 * render's target, a shared buffer) -- the CPU's copy would read it back
 * each time -- or sampled with ss's nearest texel both ways.
 * Minification is point sampling then. */
bool sgx_resource_linear(const struct sgx_resource *res, const struct pipe_sampler_state *ss);

/* The four state words the sampler reads for res sampled through view
 * with ss (M14): the twiddled copy brought up to date first.  False when
 * res cannot be sampled yet (not 2D, no copy).  A copy the gathered draws
 * or a running render read is not written over: a new one is made (M37),
 * the old one kept for them (the batch holds the buffer res->sampled). */
bool sgx_resource_texture(struct sgx_context *ctx, struct sgx_resource *res,
                          const struct pipe_sampler_view *view,
                          const struct pipe_sampler_state *ss, uint32_t words[4]);

/* Twiddled render-to-texture (iOS's: its texture targets' pixel back end
 * writes GXM's swizzled layout, the sampler's).  Whether renders into
 * level `level` of res go into its twiddled copy: made ready (the copy of
 * all its levels, up to date) and res->tw_rt set when they can; else the
 * linear content made current and res->tw_rt cleared.  Called at a
 * render's first draw into res. */
bool sgx_resource_tw_prepare(struct sgx_context *ctx, struct sgx_resource *res, unsigned level);
/* whether level `level`'s renders can go into the copy as it is now (4 x 4
 * and up, aligned, the copy the whole chain's): tw_prepare's test, and the
 * frame's and the render's end's, so the three agree */
bool sgx_resource_tw_target(const struct sgx_resource *res, unsigned level);
/* Where level `level` is in the twiddled copy: its byte offset and its
 * padded size (powers of two) */
void sgx_resource_tw_level(const struct sgx_resource *res, unsigned level, uint32_t *offset,
                           unsigned *w, unsigned *h);
/* The linear content made current from a twiddled copy renders wrote
 * (the CPU's read or write of it, a render into a level the copy's
 * target cannot take) */
void sgx_resource_bo_current(struct sgx_resource *res);

/* (M46) a buffer's CPU copy brought up to date with what was written into
 * its GPU copy alone: before the CPU reads data (a draw's constants, its
 * vertices repacked, the draw module's) */
void sgx_buffer_fresh(struct sgx_resource *res);
/* (M46) the same for the bytes [lo, hi) alone: a draw's indices */
void sgx_buffer_fresh_range(struct sgx_resource *res, uint32_t lo, uint32_t hi);
/* (M46) where the CPU reads the buffer's bytes [lo, hi) as they are, in
 * place (the pointer is the buffer's byte 0): the GPU copy where only it
 * has them -- write-combined, slow, for a few bytes here and there --
 * else the CPU copy; NULL if neither */
const uint8_t *sgx_buffer_read_in_place(struct sgx_resource *res, uint32_t lo, uint32_t hi);

/* A buffer's copy for the GPU (M26), brought up to date with the CPU's
 * first: written in place when no render reads it -- gathered or running
 * -- or when only unsynchronized maps wrote it since, else made anew (the
 * old one stays with the renders that read it).  NULL if it cannot be. */
struct sgx_bo *sgx_buffer_bo(struct sgx_context *ctx, struct sgx_resource *res, uint32_t read_lo,
                             uint32_t read_hi);

void sgx_resource_screen_init(struct sgx_screen *screen);
void sgx_resource_context_init(struct pipe_context *pctx);

#endif
