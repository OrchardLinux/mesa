/* SPDX-License-Identifier: MIT */
/* Host checks for the A7 USC and PDS encoders. */
#include <stdio.h>

#include "g3_compute.h"

/* PCO buffer indices can exceed G3_MAX_STORES. Run with array bounds
 * sanitization to catch even the formation of an invalid store pointer.
 */
static bool
test_pds_buffers(void)
{
   struct g3_program p = {
      .pco = true,
      .shmem_size = 64,
      .num_buffers = G3_MAX_BUFFERS,
   };
   uint64_t buffers[G3_MAX_BUFFERS];
   uint32_t data[G3_MAX_PDS_DATA];

   for (unsigned i = 0; i < p.num_buffers; i++) {
      buffers[i] = 0x123400000000ull + 0x1000 * i;
      p.writes[p.num_writes++] = (struct g3_pds_write){
         .src = i == p.num_buffers - 1 ? G3_PDS_SHMEM : G3_PDS_BUFFER,
         .store = i,
         .ao = 8 + 2 * i,
      };
   }

   /* After DOUTU, expect one address per buffer. Only threadgroup
    * memory advances by two slices for workgroup 2.
    */
   g3_pds_data(&p, 0, buffers, 2, 3, data);
   for (unsigned i = 0; i < p.num_buffers; i++) {
      const uint64_t addr = data[2 + 2 * i] | (uint64_t)data[3 + 2 * i] << 32;
      if (addr != buffers[i] + (i == p.num_buffers - 1 ? 128 : 0)) {
         printf("g3 self-test FAIL PDS buffer %u\n", i);
         return false;
      }
   }
   return true;
}

int
main(void)
{
   char why[256];

   if (!g3_selftest(why, sizeof(why))) {
      printf("g3 self-test FAIL %s\n", why);
      return 1;
   }
   if (!test_pds_buffers())
      return 1;
   printf("g3 self-test PASS (R6 store32, lanes, combo and nop.end re-encoded byte for byte)\n");
   return 0;
}
