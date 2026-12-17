/* SPDX-License-Identifier: MIT */
/*
 * pvr_copy_batch.h against a byte map: every pair of small row sets. Never a missed overlap, and no false one for
 * rows of the same dword-aligned pitch.
 */
#include <stdio.h>

#include "pvr_copy_batch.h"

#define BASE 64u

static bool
meet(const struct pvr_copy_rows *a, const struct pvr_copy_rows *b)
{
   bool touched[512] = { false };

   for (uint32_t y = 0; y < a->height; y++)
      for (uint64_t i = a->addr + y * a->pitch; i < a->addr + y * a->pitch + a->width; i++)
         touched[i / 4] = true;
   for (uint32_t y = 0; y < b->height; y++)
      for (uint64_t i = b->addr + y * b->pitch; i < b->addr + y * b->pitch + b->width; i++)
         if (touched[i / 4])
            return true;
   return false;
}

int
main(void)
{
   static const uint32_t pitches[] = { 8, 10, 12, 16 };
   unsigned long pairs = 0, loose = 0;

   for (unsigned pa = 0; pa < 4; pa++)
   for (unsigned pb = 0; pb < 4; pb++)
   for (uint32_t wa = 0; wa <= pitches[pa]; wa++)
   for (uint32_t wb = 0; wb <= pitches[pb]; wb++)
   for (uint32_t ha = 0; ha <= 4; ha++)
   for (uint32_t hb = 0; hb <= 4; hb++)
   for (uint32_t oa = 0; oa < 4; oa++)
   for (uint32_t ob = 0; ob < 72; ob++) {
      const struct pvr_copy_rows a = { BASE + oa, pitches[pa], wa, ha }, b = { BASE + ob, pitches[pb], wb, hb };
      const bool real = meet(&a, &b), got = pvr_copy_rows_overlap(a, b);

      pairs++;
      if (got != pvr_copy_rows_overlap(b, a) || (real && !got)) {
         printf("FAIL: +%u %ux%u/%u, +%u %ux%u/%u: meet %d, reported %d\n", oa, wa, ha, a.pitch, ob, wb, hb, b.pitch,
                real, got);
         return 1;
      }
      if (got && !real) {
         /* a dword-aligned row as wide as its pitch is the widest the exact test takes */
         const bool exact = pa == pb && !(a.pitch % 4) && oa % 4 + wa <= a.pitch && ob % 4 + wb <= b.pitch;

         loose++;
         if (exact) {
            printf("FAIL: false overlap: +%u %ux%u, +%u %ux%u, pitch %u\n", oa, wa, ha, ob, wb, hb, a.pitch);
            return 1;
         }
      }
   }
   printf("ok: %lu pairs, %lu conservative\n", pairs, loose);
   return 0;
}
