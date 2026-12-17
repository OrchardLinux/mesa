/* SPDX-License-Identifier: MIT */
/*
 * Copies that share one compute job. A batch stays open across vkCmdPipelineBarrier2(): the job waits for all the
 * work before it, all the work after it waits for the job, and a copy that touches the memory of one already in the
 * batch starts the next job (pvr_copy_batch_fits()).
 */
#ifndef PVR_COPY_BATCH_H
#define PVR_COPY_BATCH_H

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>

#define PVR_COPY_BATCH_COPIES 64
#define PVR_COPY_BATCH_BYTES (4u * 1024u * 1024u)

/* A copy's source or destination: height rows of width bytes, pitch bytes apart */
struct pvr_copy_rows {
   uint64_t addr;
   uint32_t pitch, width, height;
};

struct pvr_copy_batch {
   bool open;
   unsigned count, kernels;
   uint64_t bytes;
   struct {
      struct pvr_copy_rows src, dst;
   } copies[PVR_COPY_BATCH_COPIES];
};

/* The rows in whole dwords: copies of 8- and 16-bit texels read and write back the dwords at a row's ends */
static inline struct pvr_copy_rows
pvr_copy_rows_dwords(struct pvr_copy_rows r)
{
   if (r.height == 1)
      r.pitch = 0;
   const uint32_t before = r.pitch % 4 ? 3 : r.addr % 4;

   r.addr -= before;
   r.width = r.pitch % 4 ? r.width + 6 : (before + r.width + 3) & ~3u;
   return r;
}

/* Exact for rows of the same pitch (rectangles of one image), else whether the address ranges meet */
static inline bool
pvr_copy_rows_overlap(struct pvr_copy_rows a, struct pvr_copy_rows b)
{
   if (!a.width || !a.height || !b.width || !b.height)
      return false;
   a = pvr_copy_rows_dwords(a);
   b = pvr_copy_rows_dwords(b);
   if (b.addr < a.addr) {
      const struct pvr_copy_rows t = a;
      a = b;
      b = t;
   }
   if (b.addr >= a.addr + (uint64_t)(a.height - 1) * a.pitch + a.width)
      return false;

   const uint32_t pitch = a.height > 1 ? a.pitch : b.pitch;
   if (!pitch || (b.height > 1 && b.pitch != pitch) || a.width > pitch || b.width > pitch)
      return true;

   /* b's first row starts x bytes into row y of a's pitch, and may run on into the row after it */
   const uint64_t y = (b.addr - a.addr) / pitch;
   const uint32_t x = (b.addr - a.addr) % pitch;
   return (x < a.width && y < a.height) || ((uint64_t)x + b.width > pitch && y + 1 < a.height);
}

static inline bool
pvr_copy_batch_fits(const struct pvr_copy_batch *batch, const struct pvr_copy_rows *src,
                    const struct pvr_copy_rows *dst, unsigned kernels, unsigned max_kernels)
{
   if (!batch->open || batch->count == PVR_COPY_BATCH_COPIES || batch->kernels + kernels > max_kernels ||
       batch->bytes + (uint64_t)dst->width * dst->height > PVR_COPY_BATCH_BYTES)
      return false;
   for (unsigned i = 0; i < batch->count; i++) {
      if (pvr_copy_rows_overlap(batch->copies[i].dst, *dst) || pvr_copy_rows_overlap(batch->copies[i].src, *dst) ||
          pvr_copy_rows_overlap(batch->copies[i].dst, *src))
         return false;
   }
   return true;
}

static inline void
pvr_copy_batch_open(struct pvr_copy_batch *batch)
{
   batch->open = true;
   batch->count = 0;
   batch->kernels = 0;
   batch->bytes = 0;
}

static inline void
pvr_copy_batch_add(struct pvr_copy_batch *batch, const struct pvr_copy_rows *src, const struct pvr_copy_rows *dst,
                   unsigned kernels)
{
   assert(batch->open && batch->count < PVR_COPY_BATCH_COPIES);
   batch->copies[batch->count].src = *src;
   batch->copies[batch->count].dst = *dst;
   batch->count++;
   batch->kernels += kernels;
   batch->bytes += (uint64_t)dst->width * dst->height;
}

#endif
