/* SPDX-License-Identifier: MIT */
/*
 * The Apple A7's (G3) compute paths of the driver (pvr_arch_g3_compute.c):
 * the A8's job, stream, CDM and PDS glue with the A7's own USC programs
 * (g3/g3_compute.h). Reached from the A8/A9 compute paths when the device
 * has apple_g3.
 */
#ifndef PVR_G3_COMPUTE_H
#define PVR_G3_COMPUTE_H

#include <stdint.h>
#include <vulkan/vulkan_core.h>

#include "util/macros.h"
#include "util/u_math.h"

#include "pvr_macros.h"

/* The index of a texel in a 3D level of w x h x d texels, powers of two of at least 4: blocks of 4x4x4 in the order
 * y, x, z, each of four 4x4 tiles (J85; upstream's usclib_twiddle3d()). The sum of its values for x, y and z alone. */
static inline uint32_t
pvr_g3_twiddle3d(uint32_t x, uint32_t y, uint32_t z, uint32_t w, uint32_t h, uint32_t d)
{
   const unsigned xb = util_logbase2(w), yb = util_logbase2(h), zb = util_logbase2(d);
   uint32_t at = (y & 1) | (x & 1) << 1 | (y & 2) << 1 | (x & 2) << 2 | (z & 3) << 4;

   for (unsigned i = 2, n = 6; i < MAX3(xb, yb, zb); i++) {
      if (i < yb)
         at |= (y >> i & 1) << n++;
      if (i < xb)
         at |= (x >> i & 1) << n++;
      if (i < zb)
         at |= (z >> i & 1) << n++;
   }
   return at;
}

/* A side of a 3D level for pvr_g3_twiddle3d(): the level's own side rounded up, which can be less than the rounded
 * side of level 0 shifted down, the space the level has (9 texels: 4 at level 1, in the space of 8; J85) */
static inline uint32_t
pvr_g3_twiddle3d_side(uint32_t side, uint32_t level)
{
   return MAX2(util_next_power_of_two(u_minify(side, level)), 4);
}

struct pvr_device;
struct pvr_compute_pipeline;
struct pvr_cmd_buffer;
struct pvr_sub_cmd_compute;

#ifdef PVR_PER_ARCH
VkResult PVR_PER_ARCH(g3_compute_pipeline_compile)(struct pvr_device *, const VkComputePipelineCreateInfo *,
                                                   struct pvr_compute_pipeline *);
VkResult PVR_PER_ARCH(g3_cmd_dispatch)(struct pvr_cmd_buffer *, struct pvr_sub_cmd_compute *, uint64_t,
                                       const uint32_t[3], const uint32_t[3]);
struct pvr_buffer;
struct pvr_image;
void PVR_PER_ARCH(g3_copy_buffer_image)(struct pvr_cmd_buffer *, const struct pvr_buffer *, const struct pvr_image *,
                                        bool to_image, uint32_t, const VkBufferImageCopy2 *);
void PVR_PER_ARCH(g3_copy_image)(struct pvr_cmd_buffer *, const struct pvr_image *, const struct pvr_image *, uint32_t,
                                 const VkImageCopy2 *);
void PVR_PER_ARCH(g3_copy_buffer)(struct pvr_cmd_buffer *, uint64_t src, uint64_t dst, uint64_t size);
void PVR_PER_ARCH(g3_fill_buffer)(struct pvr_cmd_buffer *, uint64_t dst, uint64_t size, uint32_t value);
void PVR_PER_ARCH(g3_clear_color_image)(struct pvr_cmd_buffer *, const struct pvr_image *, const VkClearColorValue *,
                                        uint32_t, const VkImageSubresourceRange *);
#   define pvr_arch_g3_compute_pipeline_compile PVR_PER_ARCH(g3_compute_pipeline_compile)
#   define pvr_arch_g3_cmd_dispatch PVR_PER_ARCH(g3_cmd_dispatch)
#endif

#endif
