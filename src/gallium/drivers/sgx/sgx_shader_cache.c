/* SPDX-License-Identifier: MIT */
#include "sgx_shader_cache.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_serialize.h"
#include "util/blend.h"
#include "util/blob.h"
#include "util/disk_cache.h"
#ifdef ENABLE_SHADER_CACHE
#include "util/disk_cache_os.h"
#endif
#include "sgx_context.h"
#include "sgx_screen.h"

#define SGX_CACHE_MAGIC 0x43584753u /* SGXC */
#define SGX_CACHE_VERSION 1
/* Bump for changes to sgx_nir_options, the VS overrides or compiler policy. */
#define SGX_COMPILER_VERSION 1
#define SGX_CACHE_MAX_CODE 65536

struct disk_cache *
sgx_disk_cache_create(struct sgx_screen *screen)
{
#ifdef ENABLE_SHADER_CACHE
   const struct sgx_device *d = &screen->dev;
   char renderer[96], timestamp[BLAKE3_HEX_LEN];
   blake3_hasher ctx;
   blake3_hash id;

   if (!disk_cache_enabled())
      return NULL;

   _mesa_blake3_init(&ctx);
   if (!disk_cache_get_function_identifier(sgx_screen_create, &ctx))
      return NULL;
   _mesa_blake3_final(&ctx, id);
   _mesa_blake3_format(timestamp, id);
   snprintf(renderer, sizeof(renderer), "%s-%08x-%08x-%u",
            screen->base.get_name(&screen->base), d->core_id, d->core_rev, d->num_cores);
   uint64_t flags = ((uint64_t)SGX_CACHE_VERSION << 32) |
                    ((uint64_t)SGX_COMPILER_VERSION << 8) |
                    ((uint64_t)d->sgx554 << 2) |
                    ((uint64_t)d->rc2 << 1) |
                    (uint64_t)sgx_compiler_pixels_apart;
   return disk_cache_create(renderer, timestamp, flags);
#else
   (void)screen;
   return NULL;
#endif
}

void
sgx_shader_cache_init(struct sgx_shader *sh, struct disk_cache *cache)
{
   sh->disk_cache = NULL;
   if (!cache)
      return;

   struct blob b;
   blob_init(&b);
   nir_serialize(&b, sh->nir, true);
   if (!b.out_of_memory) {
      _mesa_blake3_compute(b.data, b.size, sh->nir_hash);
      sh->disk_cache = cache;
   }
   blob_finish(&b);
}

/* One description for both directions. Only scalar fields and fixed arrays
 * of scalars cross this boundary. No struct padding, CPU pointers, GPU
 * addresses or PDS upload state. Never copy an unchecked byte into a bool.
 */
struct cache_io {
   struct blob *out;
   struct blob_reader *in;
};

static void
field(struct cache_io io, void *p, size_t size)
{
   if (io.out)
      blob_write_bytes(io.out, p, size);
   else
      blob_copy_bytes(io.in, p, size);
}

static void
flag(struct cache_io io, bool *p)
{
   if (io.out) {
      blob_write_uint8(io.out, *p);
   } else {
      uint8_t v = blob_read_uint8(io.in);
      if (v > 1)
         io.in->overrun = true;
      *p = v == 1;
   }
}

#define FIELD(x) field(io, &(x), sizeof(x))

static void
blend_fields(struct cache_io io, struct sgx_blend_key *k)
{
   FIELD(k->enable);
   FIELD(k->rgb_func);
   FIELD(k->rgb_src);
   FIELD(k->rgb_dst);
   FIELD(k->alpha_func);
   FIELD(k->alpha_src);
   FIELD(k->alpha_dst);
   FIELD(k->colormask);
   FIELD(k->tex_swap);
   FIELD(k->tex_x8);
   FIELD(k->tex_srgb);
   FIELD(k->front_ccw);
   FIELD(k->logicop);
   FIELD(k->tex_depth);
   FIELD(k->tex_shadow);
   FIELD(k->shadow_func);
   FIELD(k->depth_swizzle);
   FIELD(k->tex_swz);
   FIELD(k->tex_swizzle);
   FIELD(k->tex_f16);
   FIELD(k->rt_kind);
   FIELD(k->rt_srgb);
   FIELD(k->rt_intensity);
   FIELD(k->texclamp_free);
   FIELD(k->nsel);
   FIELD(k->sel_word);
   FIELD(k->sel_value);
}

static void
fs_fields(struct cache_io io, struct sgx_fs *f)
{
   struct sgx_pixel_program *p = &f->prog;

   FIELD(p->ncode);
   FIELD(p->ntemps);
   FIELD(p->ninputs);
   FIELD(p->iter_src);
   FIELD(p->nvaryings);
   FIELD(p->ncolours);
   FIELD(p->nsa);
   FIELD(p->nubuf);
   FIELD(p->ubuf_sa);
   FIELD(p->ubo_mask);
   FIELD(p->ubo_sa);
   FIELD(p->nfetch);
   FIELD(p->fetch_src);
   FIELD(p->fetch_sa);
   FIELD(p->fetch_proj);
   flag(io, &p->branches);
   flag(io, &p->f16);
   FIELD(p->in_f32);
   FIELD(f->input_slot);
   FIELD(f->varying_slot);
   FIELD(f->nuniforms);
   FIELD(f->nsamplers);
   FIELD(f->sampler_sa);
   FIELD(f->sampler_unit);
   FIELD(f->blend_sa);
   flag(io, &f->blend_packed);
   FIELD(f->scale_sa);
   FIELD(f->size_sa);
   blend_fields(io, &f->blend);
   flag(io, &f->sop2);
   FIELD(f->kconst);
   FIELD(f->nkconst);
   FIELD(f->kconst_sa);
   FIELD(f->smp_norm);
   for (unsigned i = 0; i < SGX_FS_MAX_DERIVED; i++) {
      struct sgx_fs_derived *d = &f->derived[i];
      FIELD(d->kind);
      FIELD(d->pair);
      FIELD(d->a);
      FIELD(d->b);
      flag(io, &d->neg_a);
      flag(io, &d->neg_b);
   }
   FIELD(f->nderived);
   FIELD(f->vary_fix);
   FIELD(f->vary_unit);
}

static void
vs_fields(struct cache_io io, struct sgx_vs *v)
{
   FIELD(v->ncode);
   FIELD(v->ntemps);
   FIELD(v->nattrs);
   FIELD(v->nuniforms);
   FIELD(v->attr);
   FIELD(v->attr_sa);
   FIELD(v->clip_sa);
   FIELD(v->nubuf);
   FIELD(v->ubuf_sa);
   FIELD(v->ubo_mask);
   FIELD(v->ubo_sa);
   FIELD(v->varying_slot);
   FIELD(v->nvaryings);
   FIELD(v->vary_fix);
   FIELD(v->fix_sa);
   flag(io, &v->branches);
}

#undef FIELD

static bool
valid_factor(unsigned x)
{
   return (x >= PIPE_BLENDFACTOR_ONE && x <= PIPE_BLENDFACTOR_SRC1_ALPHA) ||
          (x >= PIPE_BLENDFACTOR_ZERO && x <= PIPE_BLENDFACTOR_INV_DST_COLOR) ||
          (x >= PIPE_BLENDFACTOR_INV_CONST_COLOR && x <= PIPE_BLENDFACTOR_INV_SRC1_ALPHA);
}

static bool
valid_blend(const struct sgx_blend_key *k)
{
   if (k->enable > 1 || k->front_ccw > 1 || k->rt_srgb > 1 || k->rt_intensity > 1 ||
       k->colormask > 15 || k->rt_kind > SGX_RT_F32X2 || k->logicop > PIPE_LOGICOP_SET + 1 ||
       k->rgb_func > PIPE_BLEND_MAX || k->alpha_func > PIPE_BLEND_MAX ||
       k->nsel > SGX_FS_MAX_SEL || (k->tex_shadow & ~k->tex_depth))
      return false;

   const uint8_t factors[] = { k->rgb_src, k->rgb_dst, k->alpha_src, k->alpha_dst };
   for (unsigned i = 0; i < ARRAY_SIZE(factors); i++)
      if ((k->enable || factors[i]) && !valid_factor(factors[i]))
         return false;

   for (unsigned i = 0; i < k->nsel; i++)
      if (k->sel_word[i] >= SGX_UBUF_MAX)
         return false;
   for (unsigned i = 0; i < ARRAY_SIZE(k->shadow_func); i++) {
      if (k->shadow_func[i] > PIPE_FUNC_ALWAYS)
         return false;
      for (unsigned j = 0; j < 4; j++)
         if (k->depth_swizzle[i][j] > PIPE_SWIZZLE_1 || k->tex_swizzle[i][j] > PIPE_SWIZZLE_1)
            return false;
   }
   return true;
}

static bool
valid_uniforms(unsigned words, unsigned nubuf, unsigned ubuf_sa, unsigned mask,
               const uint8_t *ubo_sa)
{
   if (words > 128 || nubuf > SGX_UBUF_MAX || (nubuf ? ubuf_sa >= words : ubuf_sa != 0) ||
       (mask & 1) || mask >> SGX_FRAME_MAX_UBOS)
      return false;
   for (unsigned i = 0; i < SGX_FRAME_MAX_UBOS; i++)
      if ((mask >> i & 1) ? ubo_sa[i] >= words : ubo_sa[i] != 0)
         return false;
   return true;
}

static bool
valid_varying(unsigned slot, uint8_t fix)
{
   return slot < VARYING_SLOT_MAX && !(fix & ~0x1f) && SGX_FIX_DIV(fix) != 1 &&
          SGX_FIX_SHIFT_OF(fix) <= 2;
}

static bool
valid_range(int start, unsigned count, unsigned words)
{
   return start == -1 || (start >= 0 && (unsigned)start <= words && count <= words - start);
}

static bool
valid_fs(const struct sgx_fs *f)
{
   const struct sgx_pixel_program *p = &f->prog;
   if (!p->ncode || p->ncode > SGX_CACHE_MAX_CODE || p->ntemps > 64 ||
       p->ninputs > SGX_FRAME_MAX_VARYINGS || p->nvaryings > SGX_FRAME_MAX_VARYINGS ||
       p->ncolours > 2 || p->ncolours > p->ninputs || p->ncolours > p->nvaryings ||
       p->nfetch > SGX_FRAME_MAX_FETCH || p->fetch_proj >> p->nfetch ||
       p->in_f32 >> p->ninputs || (p->f16 && p->ncolours) ||
       (!p->f16 && (p->in_f32 || f->smp_norm)) ||
       !valid_uniforms(p->nsa, p->nubuf, p->ubuf_sa, p->ubo_mask, p->ubo_sa) ||
       f->nuniforms > p->nsa || f->nsamplers > SGX_FS_MAX_SAMPLERS ||
       f->smp_norm >> f->nsamplers || f->sampler_sa > 128 || (f->sampler_sa & 3) ||
       (f->nsamplers && f->sampler_sa + 4 * f->nsamplers > p->nsa) ||
       !valid_range(f->scale_sa, 2 * f->nsamplers, p->nsa) ||
       !valid_range(f->size_sa, SGX_FS_SIZE_WORDS * f->nsamplers, p->nsa) ||
       !valid_range(f->blend_sa, 4, p->nsa) || (f->blend_packed && f->blend_sa < 0) ||
       f->nkconst > SGX_FS_MAX_KCONST || f->kconst_sa > p->nsa ||
       f->kconst_sa + 2 * f->nkconst > p->nsa || f->nderived > SGX_FS_MAX_DERIVED ||
       f->nderived > f->nkconst || !valid_blend(&f->blend))
      return false;

   unsigned pa = p->nfetch * (p->f16 ? 2 : 1);
   for (unsigned i = 0; i < p->ninputs; i++) {
      unsigned src = p->iter_src[i];
      if (src == SGX_ITERATE_POSITION) {
         if (f->input_slot[i] != VARYING_SLOT_POS)
            return false;
      } else if (src >= p->nvaryings || f->input_slot[i] != f->varying_slot[src]) {
         return false;
      }
      pa += p->f16 && !(p->in_f32 >> i & 1) ? 2 : src < p->ncolours ? 1 : 4;
   }
   if (((pa + 3) & ~3u) + p->ntemps > 64)
      return false;
   for (unsigned i = 0; i < p->nvaryings; i++)
      if (!valid_varying(f->varying_slot[i], f->vary_fix[i]) ||
          f->vary_unit[i] >= SGX_FS_MAX_SAMPLERS)
         return false;
   for (unsigned i = 0; i < p->nfetch; i++)
      if (p->fetch_src[i] >= p->nvaryings || (p->fetch_sa[i] & 3) ||
          p->fetch_sa[i] < f->sampler_sa || p->fetch_sa[i] >= f->sampler_sa + 4 * f->nsamplers)
         return false;
   for (unsigned i = 0; i < f->nsamplers; i++)
      if (f->sampler_unit[i] >= SGX_FS_MAX_SAMPLERS)
         return false;
   for (unsigned i = 0; i < f->nderived; i++) {
      const struct sgx_fs_derived *d = &f->derived[i];
      unsigned end = f->kconst_sa + 2 * d->pair;
      if (d->kind > SGX_DERIVED_F16 || d->pair >= f->nkconst ||
          d->a + (d->kind == SGX_DERIVED_F16 ? 4u : 1u) > end || d->b >= end)
         return false;
   }
   return true;
}

static bool
valid_vs(const struct sgx_vs *v)
{
   if (!v->ncode || v->ncode > SGX_CACHE_MAX_CODE || v->ntemps > 64 ||
       !v->nattrs || v->nattrs > SGX_VS_MAX_ATTRIBS || v->ntemps + 4 * v->nattrs > 64 ||
       v->nvaryings > SGX_FRAME_MAX_VARYINGS ||
       !valid_uniforms(v->nuniforms, v->nubuf, v->ubuf_sa, v->ubo_mask, v->ubo_sa) ||
       v->clip_sa > v->nuniforms || (v->clip_sa & 1) || v->fix_sa != v->clip_sa + 4)
      return false;
   unsigned end = v->fix_sa;
   for (unsigned i = 0; i < v->nvaryings; i++) {
      if (!valid_varying(v->varying_slot[i], v->vary_fix[i]))
         return false;
      if (v->vary_fix[i] & SGX_FIX_SCALE)
         end += 2;
   }
   for (unsigned i = 0; i < SGX_VS_MAX_ATTRIBS; i++) {
      unsigned kind = SGX_ATTR_KIND(v->attr[i]), n = SGX_ATTR_COMPS(v->attr[i]);
      if (kind > SGX_ATTR_CONST || !n || n > 4 || (kind == SGX_ATTR_CONST && n != 4))
         return false;
      if (v->attr_sa[i] != 0xff &&
          (i >= v->nattrs || kind != SGX_ATTR_CONST || v->attr_sa[i] + 4u > v->clip_sa))
         return false;
   }
   return end == v->nuniforms;
}

static void
header(struct blob *b, unsigned stage)
{
   blob_write_uint32(b, SGX_CACHE_MAGIC);
   blob_write_uint32(b, SGX_CACHE_VERSION);
   blob_write_uint32(b, stage);
}

static bool
shader_key(const struct sgx_shader *sh, cache_key key, unsigned stage,
           const struct sgx_blend_key *blend, const unsigned *slots,
           unsigned n, const uint8_t *attr, const uint8_t *fix)
{
   if (!sh->disk_cache)
      return false;

   uint32_t storage[32 + sizeof(struct sgx_blend_key) / 4];
   struct blob b;
   blob_init_fixed(&b, storage, sizeof(storage));
   header(&b, stage);
   blob_write_uint32(&b, SGX_COMPILER_VERSION);
   blob_write_uint32(&b, sgx_compiler_pixels_apart);
   blob_write_bytes(&b, sh->nir_hash, sizeof(sh->nir_hash));

   if (stage == MESA_SHADER_FRAGMENT) {
      blob_write_uint8(&b, blend != NULL);
      if (blend) {
         struct sgx_blend_key k = *blend;
         blend_fields((struct cache_io){ .out = &b }, &k);
      }
   } else {
      unsigned count = sh->vs_nattrs;
      if (n > SGX_FRAME_MAX_VARYINGS || count > SGX_VS_MAX_ATTRIBS)
         return false;
      blob_write_uint32(&b, n);
      for (unsigned i = 0; i < n; i++)
         blob_write_uint32(&b, slots[i]);
      blob_write_uint32(&b, count);
      if (count)
         blob_write_bytes(&b, attr, count);
      /* compile_vs uses a zero-initialized array for NULL. */
      for (unsigned i = 0; i < n; i++)
         blob_write_uint8(&b, fix ? fix[i] : 0);
   }
   if (b.out_of_memory)
      return false;
   disk_cache_compute_key(sh->disk_cache, b.data, b.size, key);
   return true;
}

static bool
serialize(struct blob *b, const cache_key key, struct sgx_fs *f, struct sgx_vs *v)
{
   header(b, f ? MESA_SHADER_FRAGMENT : MESA_SHADER_VERTEX);
   /* Fossilize indexes a prefix. Also bind the binary to the full key. */
   blob_write_bytes(b, key, CACHE_KEY_SIZE);
   if (f)
      fs_fields((struct cache_io){ .out = b }, f);
   else
      vs_fields((struct cache_io){ .out = b }, v);
   unsigned n = f ? f->prog.ncode : v->ncode;
   if (!n || n > SGX_CACHE_MAX_CODE || b->out_of_memory ||
       !blob_write_bytes(b, f ? f->prog.code : v->code, n * sizeof(uint64_t)))
      return false;

   blake3_hash digest;
   _mesa_blake3_compute(b->data, b->size, digest);
   return blob_write_bytes(b, digest, sizeof(digest));
}

static void *
deserialize(const void *data, size_t size, const cache_key key, unsigned stage)
{
   blake3_hash digest;
   size_t header_size = 3 * sizeof(uint32_t) + CACHE_KEY_SIZE;
   if (!data || size < header_size + sizeof(digest) ||
       size > header_size + MAX2(sizeof(struct sgx_fs), sizeof(struct sgx_vs)) +
              SGX_CACHE_MAX_CODE * sizeof(uint64_t) + sizeof(digest))
      return NULL;

   size -= sizeof(digest);
   _mesa_blake3_compute(data, size, digest);
   if (memcmp(digest, (const uint8_t *)data + size, sizeof(digest)))
      return NULL;

   struct blob_reader r;
   blob_reader_init(&r, data, size);
   if (blob_read_uint32(&r) != SGX_CACHE_MAGIC ||
       blob_read_uint32(&r) != SGX_CACHE_VERSION || blob_read_uint32(&r) != stage ||
       memcmp(blob_read_bytes(&r, CACHE_KEY_SIZE), key, CACHE_KEY_SIZE))
      return NULL;

   struct sgx_fs f = {0};
   struct sgx_vs v = {0};
   bool fs = stage == MESA_SHADER_FRAGMENT;
   if (fs)
      fs_fields((struct cache_io){ .in = &r }, &f);
   else if (stage == MESA_SHADER_VERTEX)
      vs_fields((struct cache_io){ .in = &r }, &v);
   else
      return NULL;

   if (r.overrun || !(fs ? valid_fs(&f) : valid_vs(&v)))
      return NULL;

   size_t bytes = (fs ? f.prog.ncode : v.ncode) * sizeof(uint64_t);
   const void *src = blob_read_bytes(&r, bytes);
   if (r.overrun || r.current != r.end)
      return NULL;

   void *result = malloc(fs ? sizeof(f) : sizeof(v));
   if (!result)
      return NULL;
   uint64_t *code = malloc(bytes);
   if (!code) {
      free(result);
      return NULL;
   }
   memcpy(code, src, bytes);
   if (fs) {
      f.prog.code = code;
      *(struct sgx_fs *)result = f;
   } else {
      v.code = code;
      *(struct sgx_vs *)result = v;
   }
   return result;
}

static void *
lookup(struct disk_cache *cache, const cache_key key, unsigned stage)
{
   size_t size;
   void *data = disk_cache_get(cache, key, &size);
   if (!data)
      return NULL;
   void *shader = deserialize(data, size, key, stage);
   free(data);
   return shader;
}

static void
store(struct disk_cache *cache, const cache_key key, struct sgx_fs *f, struct sgx_vs *v)
{
   struct blob b;
   blob_init(&b);
   if (serialize(&b, key, f, v))
      disk_cache_put(cache, key, b.data, b.size, NULL);
   blob_finish(&b);
}

struct sgx_fs *
sgx_cached_fs(const struct sgx_shader *sh, const struct sgx_blend_key *blend,
              char *why, unsigned why_size)
{
   cache_key key;
   bool use = shader_key(sh, key, MESA_SHADER_FRAGMENT, blend, NULL, 0, NULL, NULL);
   struct sgx_fs *f = use ? lookup(sh->disk_cache, key, MESA_SHADER_FRAGMENT) : NULL;
   if (f) {
      why[0] = 0;
      return f;
   }
   f = sgx_compile_fs(sh->nir, blend, why, why_size);
   if (f && use && valid_fs(f))
      store(sh->disk_cache, key, f, NULL);
   return f;
}

struct sgx_vs *
sgx_cached_vs(const struct sgx_shader *sh, const unsigned *slots, unsigned n,
              const uint8_t *attr, const uint8_t *fix, char *why, unsigned why_size)
{
   cache_key key;
   bool use = shader_key(sh, key, MESA_SHADER_VERTEX, NULL, slots, n, attr, fix);
   struct sgx_vs *v = use ? lookup(sh->disk_cache, key, MESA_SHADER_VERTEX) : NULL;
   if (v) {
      why[0] = 0;
      return v;
   }
   v = sgx_compile_vs(sh->nir, slots, n, attr, fix, why, why_size);
   if (v && use && valid_vs(v))
      store(sh->disk_cache, key, NULL, v);
   return v;
}
