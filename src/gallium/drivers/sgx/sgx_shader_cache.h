/* SPDX-License-Identifier: MIT */
#ifndef SGX_SHADER_CACHE_H
#define SGX_SHADER_CACHE_H

#include <stdint.h>

struct disk_cache;
struct sgx_blend_key;
struct sgx_screen;
struct sgx_shader;

struct disk_cache *sgx_disk_cache_create(struct sgx_screen *screen);
void sgx_shader_cache_init(struct sgx_shader *sh, struct disk_cache *cache);

struct sgx_fs *sgx_cached_fs(const struct sgx_shader *sh, const struct sgx_blend_key *blend,
                             char *why, unsigned why_size);
struct sgx_vs *sgx_cached_vs(const struct sgx_shader *sh, const unsigned *slots, unsigned n,
                             const uint8_t *attr, const uint8_t *fix,
                             char *why, unsigned why_size);

#endif
