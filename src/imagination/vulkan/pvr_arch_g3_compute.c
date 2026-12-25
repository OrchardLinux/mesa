/* SPDX-License-Identifier: MIT */
/*
 * The Apple A7's (G3) compute: pipelines compiled by g3/g3_compute.c and
 * dispatches in the A7's measured forms (compute/A7-ISA.md of the A7 bring-up):
 *
 *  - one CDM kernel record per workgroup: KERNEL0 = unified units << 12 |
 *    PDS temps 1 | data units << 2 | any cluster, no fence; KERNEL3-5 = 0
 *    (one workgroup); KERNEL8 = size_x - 1 << 18. Its PDS data carries the
 *    workgroup's buffer addresses and value addends (g3_pds_data()), so no
 *    workgroup ID, coefficient register or common store is needed;
 *  - the PDS program: branch past the (empty) IF1 part, DOUTWs of PDS data
 *    and of the lane (temps q0) into the unified store, DOUTU.END.CC, HALT;
 *  - the end of pass and the job stream are the A8's
 *    (g5p_compute_end_pass_g4p() with the A7's nop.end, g5p_compute_stream()).
 *
 * PVR_G3_DUMP=1 logs each pipeline's USC and PDS code and each record.
 */
#include <inttypes.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "g3_compute.h"
#include "nir.h"
#include "pvr_bo.h"
#include "pvr_cmd_buffer.h"
#include "pvr_csb.h"
#include "pvr_descriptor_set.h"
#include "pvr_device.h"
#include "pvr_g3_compute.h"
#include "pvr_g5p.h"
#include "pvr_buffer.h"
#include "pvr_image.h"
#include "vk_format.h"
#include "vk_log.h"
#include "util/format/u_format.h"
#include "util/u_math.h"
#include "pvr_physical_device.h"
#include "pvr_pipeline.h"
#include "g9p_compile.h"
#include "util/log.h"
#include "util/ralloc.h"
#include "util/u_debug.h"
#include "vk_alloc.h"
#include "vk_pipeline.h"

static uint32_t
pipeline_usc_offset(const struct pvr_device *d, const struct pvr_suballoc_bo *bo)
{
   return bo->dev_addr.addr - PVR_G5P_USC_EXEC_BASE(d);
}

static bool
g3_dump(void)
{
   static int on = -1;
   if (on < 0)
      on = debug_get_bool_option("PVR_G3_DUMP", false);
   return on;
}

static void
g3_dump_bytes(const char *what, const uint8_t *b, unsigned n)
{
   char line[3 * G3_MAX_USC_BYTES + 1];
   unsigned at = 0;
   for (unsigned i = 0; i < n && at + 3 < sizeof(line); i++)
      at += snprintf(line + at, sizeof(line) - at, "%02x", b[i]);
   line[at] = 0;
   mesa_logi("pvr/g3: %s %s", what, line);
}

static void
g3_dump_words(const char *what, const uint32_t *w, unsigned n)
{
   char line[9 * (G3_MAX_PDS_DATA + 8) + 1];
   unsigned at = 0;
   for (unsigned i = 0; i < n && at + 10 < sizeof(line); i++)
      at += snprintf(line + at, sizeof(line) - at, "%s%08x", i ? " " : "", w[i]);
   line[at] = 0;
   mesa_logi("pvr/g3: %s %s", what, line);
}

VkResult
PVR_PER_ARCH(g3_compute_pipeline_compile)(struct pvr_device *device,
                                          const VkComputePipelineCreateInfo *create_info,
                                          struct pvr_compute_pipeline *pipeline)
{
   void *mem_ctx = ralloc_context(NULL);
   struct g3_program *p = NULL;
   nir_shader *nir;
   VkResult result;

   /* PVR_G3_PATH=narrow|pco|auto (default auto): the narrow path first, whose forms all ran on the A7, then
    * pco's pipeline (g3_pco.c) for what it refuses */
   const char *path = getenv("PVR_G3_PATH") ? getenv("PVR_G3_PATH") : "auto";
   const bool try_narrow = strcmp(path, "pco"), try_pco = strcmp(path, "narrow");
   char narrow_refusal[sizeof(p->refusal)] = "not tried";
   bool compiled = false;

   p = vk_zalloc(&device->vk.alloc, sizeof(*p), 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!p) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto out;
   }
   if (try_narrow) {
      result = vk_pipeline_shader_stage_to_nir(&device->vk, pipeline->base.pipeline_flags, &create_info->stage,
                                               g9p_spirv_options(), g9p_nir_options(), mem_ctx, &nir);
      if (result != VK_SUCCESS)
         goto out;
      compiled = g3_compile_compute(nir, p);
      if (!compiled)
         snprintf(narrow_refusal, sizeof(narrow_refusal), "%s", p->refusal);
   }
   if (!compiled && try_pco) {
      result = vk_pipeline_shader_stage_to_nir(&device->vk, pipeline->base.pipeline_flags, &create_info->stage,
                                               g3_pco_spirv_options(), g3_pco_nir_options(), mem_ctx, &nir);
      if (result != VK_SUCCESS)
         goto out;
      compiled = g3_compile_pco(device->pdevice->pco_ctx, nir, p);
   }
   if (!compiled) {
      mesa_logw("pvr/g3: compute pipeline refused: narrow path: %s; %s", narrow_refusal,
                try_pco ? p->refusal : "pco: not tried");
      result = vk_errorf(device, VK_ERROR_FEATURE_NOT_PRESENT, "A7 compute: %s", p->refusal);
      goto out;
   }
   if (g3_dump()) {
      char d[512];
      uint32_t code[G3_MAX_PDS_CODE];
      g3_describe(p, d, sizeof(d));
      if (p->pco)
         mesa_logi("pvr/g3: pipeline (pco) local %u, %u buffer(s), %u temps, entry %#x; registers %u",
                   p->local_size, p->num_buffers, p->usc_temps, p->entry_offset, p->unified_regs);
      else
         mesa_logi("pvr/g3: pipeline %s; registers %u", d, p->unified_regs);
      g3_dump_bytes("usc", p->code, p->code_size);
      g3_dump_words("pds", code, g3_pds_code(p, code));
   }
   result = pvr_gpu_upload_usc(device, p->code, p->code_size, 64, &pipeline->g9p.shader_bo);
   if (result != VK_SUCCESS)
      goto out;
   memcpy(pipeline->g9p.local_size, (uint32_t[3]){ p->local_size, 1, 1 }, sizeof(pipeline->g9p.local_size));
   pipeline->g3 = p;
   p = NULL;

out:
   if (p)
      vk_free(&device->vk.alloc, p);
   ralloc_free(mem_ctx);
   return pvr_refusal_to_api(result);
}

/* The address of store i's buffer, from the bound descriptor set */
static VkResult
g3_buffer_address(struct pvr_cmd_buffer *cmd, unsigned set_index, unsigned binding, uint64_t *addr)
{
   const struct { unsigned set, binding; } st = { set_index, binding }, *s = &st;
   const struct pvr_descriptor_state *desc = &cmd->state.compute_desc_state;
   const struct pvr_descriptor_set *set = s->set < PVR_MAX_DESCRIPTOR_SETS ? desc->sets[s->set] : NULL;

   if (!set || !set->layout || s->binding >= set->layout->binding_count)
      return vk_errorf(cmd, VK_ERROR_UNKNOWN, "A7 compute: set %u binding %u is not bound", s->set, s->binding);
   const struct pvr_descriptor_set_layout_binding *b = &set->layout->bindings[s->binding];
   if (b->type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER && b->type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
      return vk_errorf(cmd, VK_ERROR_UNKNOWN, "A7 compute: set %u binding %u is not a storage buffer", s->set,
                       s->binding);
   if (pvr_descriptor_set_binding_is_dynamic(b)) {
      uint32_t range;
      if (!pvr_descriptor_set_dynamic_buffer(set, b, 0, addr, &range))
         return vk_errorf(cmd, VK_ERROR_UNKNOWN, "A7 compute: set %u binding %u holds no buffer", s->set,
                          s->binding);
      return VK_SUCCESS;
   }
   if (!set->mapping)
      return vk_errorf(cmd, VK_ERROR_UNKNOWN, "A7 compute: set %u has no descriptor memory", s->set);
   struct pvr_buffer_descriptor d;
   memcpy(&d, (const uint8_t *)set->mapping + b->offset, sizeof(d));
   if (!d.addr)
      return vk_errorf(cmd, VK_ERROR_UNKNOWN, "A7 compute: set %u binding %u holds no buffer", s->set, s->binding);
   *addr = d.addr + d.offset;
   return VK_SUCCESS;
}

VkResult
PVR_PER_ARCH(g3_cmd_dispatch)(struct pvr_cmd_buffer *cmd, struct pvr_sub_cmd_compute *sub, uint64_t indirect_va,
                              const uint32_t base_group[3], const uint32_t group_count[3])
{
   struct pvr_device *device = cmd->device;
   const struct g3_program *p = cmd->state.compute_pipeline->g3;
   if (getenv("PVR_G3_LOG_COPY")) {
      fprintf(stderr, "pvr/g3 dispatch: groups %ux%ux%u base %u,%u,%u indirect 0x%" PRIx64 " code %u bytes\n",
              group_count[0], group_count[1], group_count[2], base_group[0], base_group[1], base_group[2],
              indirect_va, p ? p->code_size : 0);
      fflush(stderr);
   }
   uint64_t buffer[MAX2(G3_MAX_STORES, G3_MAX_BUFFERS)];
   uint32_t code[G3_MAX_PDS_CODE], data[G3_MAX_PDS_DATA];
   struct pvr_pds_upload first = { 0 };
   VkResult result;

   if (!p)
      return vk_errorf(cmd, VK_ERROR_UNKNOWN, "A7 compute: the pipeline has no A7 program");
   if (indirect_va)
      return vk_errorf(cmd, VK_ERROR_FEATURE_NOT_PRESENT, "A7 compute: an indirect dispatch");
   /* vkCmdDispatchBase along x: the workgroup IDs the CPU folds into each record start at the base */
   if (base_group[1] || base_group[2])
      return vk_errorf(cmd, VK_ERROR_FEATURE_NOT_PRESENT, "A7 compute: a base workgroup along y or z");
   if (!group_count[0] || !group_count[1] || !group_count[2])
      return VK_SUCCESS;
   if (group_count[1] != 1 || group_count[2] != 1)
      return vk_errorf(cmd, VK_ERROR_FEATURE_NOT_PRESENT, "A7 compute: %ux%ux%u workgroups (Nx1x1 only)",
                       group_count[0], group_count[1], group_count[2]);
   if (group_count[0] > G3_MAX_WORKGROUPS)
      return vk_errorf(cmd, VK_ERROR_FEATURE_NOT_PRESENT,
                       "A7 compute: %u workgroups (at most %u: one CDM record each, one control stream block)",
                       group_count[0], G3_MAX_WORKGROUPS);
   /* no store: no observable invocation (the A8 omits such a dispatch too) */
   if (!p->pco && !p->num_stores)
      return VK_SUCCESS;
   for (unsigned j = 0; j < p->num_stores; j++) {
      result = g3_buffer_address(cmd, p->stores[j].set, p->stores[j].binding, &buffer[j]);
      if (result != VK_SUCCESS)
         return result;
   }
   for (unsigned k = 0; p->pco && k < p->num_buffers; k++) {
      if (p->buffers[k].set == G3_SHMEM_SET) {
         /* threadgroup memory: shmem_size bytes for each workgroup ID up to the last (g3_pco.c lower_shmem()) */
         const uint64_t size = (uint64_t)p->shmem_size * (base_group[0] + group_count[0]);
         if (size > (1u << 20))
            return vk_errorf(cmd, VK_ERROR_FEATURE_NOT_PRESENT, "A7 compute: %" PRIu64 " bytes of threadgroup "
                             "memory in one dispatch (at most 1 MiB)", size);
         void *zero = calloc(1, size);
         struct pvr_suballoc_bo *bo;
         if (!zero)
            return vk_error(cmd, VK_ERROR_OUT_OF_HOST_MEMORY);
         result = pvr_arch_cmd_buffer_upload_general(cmd, zero, size, &bo);
         free(zero);
         if (result != VK_SUCCESS)
            return result;
         buffer[k] = bo->dev_addr.addr;
         continue;
      }
      result = g3_buffer_address(cmd, p->buffers[k].set, p->buffers[k].binding, &buffer[k]);
      if (result != VK_SUCCESS)
         return result;
   }

   const uint32_t usc = pipeline_usc_offset(device, cmd->state.compute_pipeline->g9p.shader_bo);
   const unsigned ncode = g3_pds_code(p, code);
   const uint32_t k8 = g3_cdm_kernel8(p);
   struct pvr_csb *csb = &sub->control_stream;

   /* a banded transfer: each workgroup's own rows (pvr_arch_g3_compute.c g3_cmd_copy2d()) */
   struct g3_program *band = NULL;
   if (p->band_rows) {
      band = malloc(sizeof(*band));
      if (!band)
         return vk_error(cmd, VK_ERROR_OUT_OF_HOST_MEMORY);
      memcpy(band, p, sizeof(*band));
   }

   for (uint32_t g = 0; g < group_count[0]; g++) {
      const struct g3_program *pg = p;
      if (band && p->band_table) {
         const uint32_t y0 = g * p->band_rows, height = p->pool[G3_TABLE_COPY_HEIGHT];
         band->pool[G3_TABLE_COPY_ROWS_LO] = p->pool[G3_TABLE_COPY_ROWS_LO] + y0 * 8;
         band->pool[G3_TABLE_COPY_HEIGHT] = y0 < height ? MIN2(p->band_rows, height - y0) : 0;
         pg = band;
      } else if (band) {
         const uint32_t y0 = g * p->band_rows, height = p->pool[G3_COPY_HEIGHT];
         const uint64_t src = (p->pool[G3_COPY_SRC_LO] | (uint64_t)p->pool[G3_COPY_SRC_HI] << 32) +
                              (uint64_t)y0 * p->pool[G3_COPY_SRC_PITCH];
         const uint64_t dst = (p->pool[G3_COPY_DST_LO] | (uint64_t)p->pool[G3_COPY_DST_HI] << 32) +
                              (uint64_t)y0 * p->pool[G3_COPY_DST_PITCH];
         band->pool[G3_COPY_SRC_LO] = (uint32_t)src;
         band->pool[G3_COPY_SRC_HI] = (uint32_t)(src >> 32);
         band->pool[G3_COPY_DST_LO] = (uint32_t)dst;
         band->pool[G3_COPY_DST_HI] = (uint32_t)(dst >> 32);
         band->pool[G3_COPY_HEIGHT] = y0 < height ? MIN2(p->band_rows, height - y0) : 0;
         pg = band;
      }
      const unsigned ndata = g3_pds_data(pg, usc, buffer, base_group[0] + g, group_count[0], data);
      struct pvr_pds_upload up;

      /* the code once, with workgroup 0's data; the other workgroups' data alone */
      result = pvr_arch_cmd_buffer_upload_pds(cmd, data, ndata, ROGUE_CDMCTRL_KERNEL1_DATA_ADDR_ALIGNMENT,
                                              g ? NULL : code, g ? 0 : ncode,
                                              ROGUE_CDMCTRL_KERNEL2_CODE_ADDR_ALIGNMENT,
                                              ROGUE_CDMCTRL_KERNEL1_DATA_ADDR_ALIGNMENT, &up);
      if (result != VK_SUCCESS) {
         free(band);
         return result;
      }
      if (!g)
         first = up;
      const uint32_t rec[7] = {
         g3_cdm_kernel0(p, ndata), up.data_offset, first.code_offset, 0, 0, 0, k8,
      };
      if (g3_dump()) {
         char what[32];
         snprintf(what, sizeof(what), "wg %u data", base_group[0] + g);
         g3_dump_words(what, data, ndata);
         g3_dump_words("record", rec, 7);
      }
      pvr_csb_set_relocation_mark(csb);
      uint32_t *w = pvr_arch_csb_alloc_dwords(csb, 7);
      if (w)
         memcpy(w, rec, sizeof(rec));
      pvr_csb_clear_relocation_mark(csb);
      result = pvr_csb_get_status(csb);
      if (result != VK_SUCCESS) {
         free(band);
         return result;
      }
   }
   free(band);
   sub->g5p_kernel_since_end = true;
   return VK_SUCCESS;
}

/* ---- transfers on the A7 (vkCmdCopy*, vkCmdFillBuffer, vkCmdUpdateBuffer, vkCmdClearColorImage, 1:1 blits) ----
 *
 * The A8's transfer programs are Apple-agx1 code, so on the A7 every transfer is a compute job of the A7's copy
 * kernel (g3/g3_pco.c g3_build_copy(): 32 lanes copy or fill a 2D region of dwords). Most images are linear on the
 * A7 (pvr_image.c), so a region is rows of bytes at the image's pitch; the twiddled 3D and cube ones have a kernel of
 * their own (g3_cmd_copy_table()). An event barrier before the job waits for every earlier job, and one after it
 * makes every later job wait for it (Zink's transfer-stage barriers name the transfer stage, which no A7 job has).
 * Copies of separate memory recorded one after another share a job (pvr_copy_batch.h).
 */
/* Measured on the J85: a 1536x2048 copy takes 64 ms in 2 workgroups, 28 in 4, 21 in 16 and 27 in 64; a 48x48 one is
 * fastest in 1 or 2 */
#define G3_COPY_WORKGROUPS 16
#define G3_COPY_WORKGROUP_DWORDS 2048

/* PVR_G3_COPY_BATCH=0: a job for every copy. PVR_G3_COPY_WGS: the most workgroups a copy is split over (1 = one).
 * PVR_G3_COPY_BURST: dwords per ld and st of the dword kernel (1, 2, 4, 8 or 16; 0 = the fastest measured).
 * PVR_G3_COPY_LANES: log2 of its lanes side by side in a row (-1 = by the region's shape) */
DEBUG_GET_ONCE_BOOL_OPTION(g3_copy_batch, "PVR_G3_COPY_BATCH", true)
DEBUG_GET_ONCE_NUM_OPTION(g3_copy_wgs, "PVR_G3_COPY_WGS", G3_COPY_WORKGROUPS)
DEBUG_GET_ONCE_NUM_OPTION(g3_copy_burst, "PVR_G3_COPY_BURST", 0)
DEBUG_GET_ONCE_NUM_OPTION(g3_copy_lanes, "PVR_G3_COPY_LANES", -1)

static unsigned
g3_copy_burst(bool fill)
{
   const int64_t burst = debug_get_option_g3_copy_burst();
   if (burst <= 0)
      return fill ? 16 : 8;
   return 1u << util_logbase2(MIN2(burst, 16));
}

/* As many lanes side by side as the row has bursts for (or dwords, below one burst): the others take the rows after it */
static unsigned
g3_copy_lanes(uint32_t width, unsigned burst)
{
   const int64_t forced = debug_get_option_g3_copy_lanes();
   if (forced >= 0)
      return MIN2(forced, 5);
   return MIN2(util_logbase2_ceil(width >= burst ? width / burst : width), 5);
}

enum g3_copy_kernel {
   G3_KERNEL_COPY, G3_KERNEL_FILL, G3_KERNEL_COPY_BYTES, G3_KERNEL_FILL_BYTES, G3_KERNEL_TABLE, G3_KERNEL_TABLE_BYTES,
};

static VkResult
g3_copy_program(struct pvr_device *device, enum g3_copy_kernel i, const struct g3_program **out,
                struct pvr_suballoc_bo **bo)
{
   struct pvr_g5p_device *g = device->g5p;
   void *pco = device->pdevice->pco_ctx;
   const bool fill = i == G3_KERNEL_FILL || i == G3_KERNEL_FILL_BYTES;
   VkResult result = VK_SUCCESS;

   STATIC_ASSERT(ARRAY_SIZE(g->a7_copy) == G3_KERNEL_TABLE_BYTES + 1);
   simple_mtx_lock(&g->clear_lock);
   if (!g->a7_copy[i]) {
      struct g3_program *p = vk_zalloc(&device->vk.alloc, sizeof(*p), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
      if (!p) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      } else if (i >= G3_KERNEL_TABLE ? !g3_build_copy_table(pco, p, i == G3_KERNEL_TABLE)
                 : i >= G3_KERNEL_COPY_BYTES
                    ? !g3_build_copy_bytes(pco, p, fill)
                    : !g3_build_copy(pco, p, NULL, getenv("PVR_G3_COPY_BYPASS") != NULL, fill, g3_copy_burst(fill))) {
         mesa_logw("pvr/g3: the A7 copy kernel %u: %s", i, p->refusal);
         result = vk_errorf(device, VK_ERROR_UNKNOWN, "A7 copy kernel: %s", p->refusal);
         vk_free(&device->vk.alloc, p);
      } else {
         result = pvr_gpu_upload_usc(device, p->code, p->code_size, 64, &g->a7_copy_bo[i]);
         if (result == VK_SUCCESS) {
            g->a7_copy[i] = p;
            if (g3_dump())
               g3_dump_bytes("copy usc", p->code, p->code_size);
         } else {
            vk_free(&device->vk.alloc, p);
         }
      }
   }
   *out = g->a7_copy[i];
   *bo = g->a7_copy_bo[i];
   simple_mtx_unlock(&g->clear_lock);
   return result;
}

static VkResult
g3_barrier(struct pvr_cmd_buffer *cmd, uint32_t wait_for, uint32_t wait_at)
{
   VkResult result = pvr_arch_cmd_buffer_start_sub_cmd(cmd, PVR_SUB_CMD_TYPE_EVENT);
   if (result != VK_SUCCESS)
      return result;
   cmd->state.current_sub_cmd->event = (struct pvr_sub_cmd_event){
      .type = PVR_EVENT_TYPE_BARRIER,
      .barrier = { .wait_for_stage_mask = wait_for, .wait_at_stage_mask = wait_at },
   };
   return pvr_arch_cmd_buffer_end_sub_cmd(cmd);
}

/* The batch's kernel records, its end of pass and the terminate fit one 4 KiB control stream block */
#define G3_COPY_BATCH_KERNELS 128

/* Open a compute job for the copy, or keep the one open for the copies before it */
static VkResult
g3_copy_batch_begin(struct pvr_cmd_buffer *cmd, const struct pvr_copy_rows *src, const struct pvr_copy_rows *dst,
                    unsigned kernels)
{
   struct pvr_copy_batch *batch = &cmd->state.copy_batch;

   if (!debug_get_option_g3_copy_batch() ||
       !pvr_copy_batch_fits(batch, src, dst, kernels, G3_COPY_BATCH_KERNELS)) {
      VkResult result = g3_barrier(cmd, PVR_PIPELINE_STAGE_ALL_BITS | PVR_PIPELINE_STAGE_QUERY_BIT,
                                   PVR_PIPELINE_STAGE_COMPUTE_BIT);
      if (result == VK_SUCCESS)
         result = pvr_arch_cmd_buffer_start_sub_cmd(cmd, PVR_SUB_CMD_TYPE_COMPUTE);
      if (result != VK_SUCCESS)
         return result;
      pvr_copy_batch_open(batch);
      for (uint32_t i = 0; i < ARRAY_SIZE(cmd->state.barriers_needed); i++)
         cmd->state.barriers_needed[i] |= PVR_PIPELINE_STAGE_TRANSFER_BIT | PVR_PIPELINE_STAGE_COMPUTE_BIT;
   }
   pvr_copy_batch_add(batch, src, dst, kernels);
   return VK_SUCCESS;
}

static VkResult
g3_copy_dispatch(struct pvr_cmd_buffer *cmd, struct g3_program *p, struct pvr_suballoc_bo *bo, uint32_t wgs)
{
   const struct pvr_compute_pipeline *saved = cmd->state.compute_pipeline;
   struct pvr_compute_pipeline pipeline = { .g3 = p, .g9p.shader_bo = bo };

   cmd->state.compute_pipeline = &pipeline;
   const VkResult result =
      PVR_PER_ARCH(g3_cmd_dispatch)(cmd, &cmd->state.current_sub_cmd->compute, 0, (const uint32_t[3]){ 0, 0, 0 },
                                    (const uint32_t[3]){ wgs, 1, 1 });
   cmd->state.compute_pipeline = saved;
   return result;
}

/* one 2D dword copy (fill: mode 1) */
static VkResult
g3_cmd_copy2d(struct pvr_cmd_buffer *cmd, uint64_t src, uint64_t dst, uint32_t width_bytes, uint32_t height,
              uint32_t src_pitch, uint32_t dst_pitch, bool fill, uint32_t value)
{
   if (!width_bytes || !height)
      return VK_SUCCESS;
   /* rows that are not whole aligned dwords (8/16-bit texels, sub-rectangles): the byte-granular kernel */
   const bool bytes = width_bytes % 4 || (!fill && src % 4) || dst % 4 || (!fill && src_pitch % 4) || dst_pitch % 4;
   /* rows whose edge dwords the kernel writes with a read-modify-write must not share a dword with a row it runs
    * at the same time (tight 8/16-bit rows): every k-th row per dispatch, k rows apart by at least a dword */
   if (bytes && height > 1 && dst_pitch < width_bytes + 3) {
      const uint32_t k = dst_pitch ? DIV_ROUND_UP(width_bytes + 3, dst_pitch) : height;
      VkResult result = VK_SUCCESS;
      for (uint32_t r = 0; r < k && r < height && result == VK_SUCCESS; r++)
         result = g3_cmd_copy2d(cmd, src + (uint64_t)r * src_pitch, dst + (uint64_t)r * dst_pitch, width_bytes,
                                DIV_ROUND_UP(height - r, k), k * src_pitch, k * dst_pitch, fill, value);
      return result;
   }
   /* the kernel adds offsets to the lower words only */
   const uint64_t span = (uint64_t)(height - 1) * MAX2(src_pitch, dst_pitch) + width_bytes;
   if ((!fill && (src >> 32) != ((src + span) >> 32)) || (dst >> 32) != ((dst + span) >> 32))
      return vk_errorf(cmd, VK_ERROR_FEATURE_NOT_PRESENT, "A7 transfer: a region across a 4 GiB boundary");

   const struct g3_program *proto;
   struct pvr_suballoc_bo *bo;
   VkResult result = g3_copy_program(cmd->device, (bytes ? G3_KERNEL_COPY_BYTES : G3_KERNEL_COPY) + fill, &proto, &bo);
   if (result != VK_SUCCESS)
      return result;
   struct g3_program *p = malloc(sizeof(*p));
   if (!p)
      return vk_error(cmd, VK_ERROR_OUT_OF_HOST_MEMORY);
   memcpy(p, proto, sizeof(*p));
   p->pool[G3_COPY_SRC_LO] = (uint32_t)src;
   p->pool[G3_COPY_SRC_HI] = (uint32_t)(src >> 32);
   p->pool[G3_COPY_DST_LO] = (uint32_t)dst;
   p->pool[G3_COPY_DST_HI] = (uint32_t)(dst >> 32);
   p->pool[G3_COPY_WIDTH] = bytes ? width_bytes : width_bytes / 4;
   p->pool[G3_COPY_HEIGHT] = height;
   p->pool[G3_COPY_SRC_PITCH] = src_pitch;
   p->pool[G3_COPY_DST_PITCH] = dst_pitch;
   p->pool[G3_COPY_FILL] = value;
   p->pool[G3_COPY_LANES] = 5;
   if (fill) {
      /* the kernel still loads (and discards) the source: let it read the destination */
      p->pool[G3_COPY_SRC_LO] = (uint32_t)dst;
      p->pool[G3_COPY_SRC_HI] = (uint32_t)(dst >> 32);
      p->pool[G3_COPY_SRC_PITCH] = dst_pitch;
   }

   /* diagnostics (overlay 13): PVR_G3_COPY_IMM=1 compiles the kernel with this copy's parameters as constants
    * and uploads it (no parameter registers) */
   if (getenv("PVR_G3_COPY_IMM") && !bytes) {
      uint32_t imm[G3_COPY_PARAMS];
      memcpy(imm, p->pool, sizeof(imm));
      if (!g3_build_copy(cmd->device->pdevice->pco_ctx, p, imm, getenv("PVR_G3_COPY_BYPASS") != NULL, fill,
                         g3_copy_burst(fill))) {
         mesa_logw("pvr/g3: the copy kernel with constants: %s", p->refusal);
         free(p);
         return vk_errorf(cmd, VK_ERROR_UNKNOWN, "A7 copy kernel (constants)");
      }
      struct pvr_suballoc_bo *ibo;
      result = pvr_suballoc_upload_usc(pvr_cmd_suballocator(cmd->device, &cmd->device->suballoc_usc), p->code,
                                       p->code_size, 64, &ibo);
      if (result != VK_SUCCESS) {
         free(p);
         return result;
      }
      list_add(&ibo->link, &cmd->bo_list);
      bo = ibo;
      if (g3_dump())
         g3_dump_bytes("copy (constants) usc", p->code, p->code_size);
   }

   /* Dword rows share no dword, so workgroups can take bands of rows at the same time: one workgroup copied
    * a 1536x2048 surface in ~350 ms. The byte kernel's edge read-modify-writes stay in one workgroup. */
   uint32_t wgs = 1;
   if (!bytes && !getenv("PVR_G3_COPY_IMM")) {
      const uint32_t max_wgs = CLAMP(debug_get_option_g3_copy_wgs(), 1, G3_MAX_WORKGROUPS);
      wgs = MIN3(max_wgs, height, DIV_ROUND_UP((uint64_t)width_bytes / 4 * height, G3_COPY_WORKGROUP_DWORDS));
      if (wgs > 1) {
         p->band_rows = DIV_ROUND_UP(height, wgs);
         wgs = DIV_ROUND_UP(height, p->band_rows);
      }
      if (wgs <= 1) {
         wgs = 1;
         p->band_rows = 0;
      }
   }

   if (!bytes && !getenv("PVR_G3_COPY_IMM"))
      p->pool[G3_COPY_LANES] = g3_copy_lanes(width_bytes / 4, g3_copy_burst(fill));

   const struct pvr_copy_rows dst_rows = { dst, dst_pitch, width_bytes, height };
   const struct pvr_copy_rows src_rows = fill ? dst_rows
                                              : (struct pvr_copy_rows){ src, src_pitch, width_bytes, height };
   result = g3_copy_batch_begin(cmd, &src_rows, &dst_rows, wgs);
   /* diagnostics: PVR_G3_LOG_COPY=1 logs every A7 copy/fill as it is recorded (which one hangs) and its place in
    * its job */
   if (getenv("PVR_G3_LOG_COPY")) {
      fprintf(stderr, "pvr/g3 copy: %s src 0x%" PRIx64 " dst 0x%" PRIx64 " %ux%u pitch %u/%u value 0x%x batch %u\n",
              fill ? "fill" : "copy", src, dst, width_bytes, height, src_pitch, dst_pitch, value,
              cmd->state.copy_batch.count);
      fflush(stderr);
   }
   if (result == VK_SUCCESS)
      result = g3_copy_dispatch(cmd, p, bo, wgs);
   free(p);
   return result;
}

/* One side of a copy of texels: a buffer, or a level of an image */
struct g3_texels {
   uint64_t base;
   uint32_t bpp, pitch;
   uint64_t slice;                      /* bytes from one slice or layer to the next (not of a twiddled 3D level) */
   enum pvr_memlayout layout;
   uint32_t w, h, d;                    /* a twiddled level's sides */
   VkOffset3D o;                        /* z: the slice or layer */
};

/* The index of a texel in a twiddled level, the sum of its values for x, y and z alone */
static uint32_t
g3_twiddle(const struct g3_texels *t, uint32_t x, uint32_t y, uint32_t z)
{
   if (t->layout == PVR_MEMLAYOUT_3DTWIDDLED)
      return pvr_g3_twiddle3d(x, y, z, t->w, t->h, t->d);

   const unsigned xb = util_logbase2(t->w), yb = util_logbase2(t->h);
   uint32_t at = 0;
   for (unsigned i = 0, n = 0; i < MAX2(xb, yb); i++) {
      if (i < yb)
         at |= (y >> i & 1) << n++;
      if (i < xb)
         at |= (x >> i & 1) << n++;
   }
   return at;
}

static uint64_t
g3_texel_row(const struct g3_texels *t, uint32_t y, uint32_t z)
{
   if (t->layout == PVR_MEMLAYOUT_LINEAR)
      return (t->o.z + z) * t->slice + (uint64_t)(t->o.y + y) * t->pitch;
   if (t->layout == PVR_MEMLAYOUT_3DTWIDDLED)
      return (uint64_t)g3_twiddle(t, 0, t->o.y + y, t->o.z + z) * t->bpp;
   return (t->o.z + z) * t->slice + (uint64_t)g3_twiddle(t, 0, t->o.y + y, 0) * t->bpp;
}

static uint64_t
g3_texel_col(const struct g3_texels *t, uint32_t x)
{
   return (uint64_t)(t->layout == PVR_MEMLAYOUT_LINEAR ? t->o.x + x : g3_twiddle(t, t->o.x + x, 0, 0)) * t->bpp;
}

static VkResult
g3_image_texels(struct pvr_cmd_buffer *cmd, const struct pvr_image *image, const VkImageSubresourceLayers *sub,
                VkOffset3D o, struct g3_texels *t)
{
   if (vk_format_is_compressed(image->vk.format) || vk_format_is_depth_or_stencil(image->vk.format) ||
       image->plane_count != 1)
      return vk_errorf(cmd, VK_ERROR_FEATURE_NOT_PRESENT, "A7 transfer: a %s image (single-plane colour images only)",
                       vk_Format_to_str(image->vk.format));
   const struct pvr_image_plane *plane = pvr_single_plane_const(image);
   const struct pvr_mip_level *l = &plane->mip_levels[sub->mipLevel];
   const bool is3d = image->vk.image_type == VK_IMAGE_TYPE_3D;

   *t = (struct g3_texels){
      .base = pvr_image_addr(image).addr + plane->offset + l->offset,
      .bpp = vk_format_get_blocksize(image->vk.format),
      .pitch = l->pitch,
      .slice = is3d ? (uint64_t)l->pitch * l->height_pitch : plane->layer_size,
      .layout = image->memlayout,
      .w = is3d ? pvr_g3_twiddle3d_side(image->vk.extent.width, sub->mipLevel)
                : l->pitch / vk_format_get_blocksize(image->vk.format),
      .h = is3d ? pvr_g3_twiddle3d_side(image->vk.extent.height, sub->mipLevel) : l->height_pitch,
      .d = is3d ? pvr_g3_twiddle3d_side(image->vk.extent.depth, sub->mipLevel) : 1,
      .o = { o.x, o.y, is3d ? o.z : sub->baseArrayLayer },
   };
   return VK_SUCCESS;
}

/* A dispatch's rows are few enough for its tables and its time */
#define G3_TABLE_COPY_ROWS 4096
#define G3_TABLE_COPY_ELEMENTS (1u << 20)

/*
 * rows x columns elements (dwords, or 8- or 16-bit texels), element (r, c) from src + rows[r][0] + cols[c][0] to
 * dst + rows[r][1] + cols[c][1]. Two 8- or 16-bit elements of one job must not share a destination dword: both
 * tables are then of entries whose destination offsets are the same modulo 4.
 */
static VkResult
g3_cmd_copy_table(struct pvr_cmd_buffer *cmd, uint64_t src, uint64_t dst, unsigned element,
                  const uint32_t (*rows)[2], uint32_t num_rows, const uint32_t (*cols)[2], uint32_t num_cols)
{
   if (!num_rows || !num_cols)
      return VK_SUCCESS;

   uint32_t first[2] = { UINT32_MAX, UINT32_MAX }, last[2] = { 0, 0 }, first_col[2] = { UINT32_MAX, UINT32_MAX },
            last_col[2] = { 0, 0 };
   for (unsigned i = 0; i < 2; i++) {
      for (uint32_t r = 0; r < num_rows; r++) {
         first[i] = MIN2(first[i], rows[r][i]);
         last[i] = MAX2(last[i], rows[r][i]);
      }
      for (uint32_t c = 0; c < num_cols; c++) {
         first_col[i] = MIN2(first_col[i], cols[c][i]);
         last_col[i] = MAX2(last_col[i], cols[c][i]);
      }
   }
   const struct pvr_copy_rows from = { src + first[0] + first_col[0], 0,
                                       last[0] - first[0] + last_col[0] - first_col[0] + element, 1 };
   const struct pvr_copy_rows to = { dst + first[1] + first_col[1], 0,
                                     last[1] - first[1] + last_col[1] - first_col[1] + element, 1 };
   /* the kernel adds offsets to the lower words only */
   if (src >> 32 != (from.addr + from.width) >> 32 || dst >> 32 != (to.addr + to.width) >> 32)
      return vk_errorf(cmd, VK_ERROR_FEATURE_NOT_PRESENT, "A7 transfer: a region across a 4 GiB boundary");

   const struct g3_program *proto;
   struct pvr_suballoc_bo *bo, *tables;
   VkResult result = g3_copy_program(cmd->device, element == 4 ? G3_KERNEL_TABLE : G3_KERNEL_TABLE_BYTES, &proto, &bo);
   if (result != VK_SUCCESS)
      return result;

   const uint32_t rows_size = num_rows * sizeof(*rows), cols_size = num_cols * sizeof(*cols);
   uint8_t *data = malloc(rows_size + cols_size);
   struct g3_program *p = malloc(sizeof(*p));
   if (!data || !p) {
      free(data);
      free(p);
      return vk_error(cmd, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   memcpy(data, rows, rows_size);
   memcpy(data + rows_size, cols, cols_size);
   result = pvr_arch_cmd_buffer_upload_general(cmd, data, rows_size + cols_size, &tables);
   free(data);
   if (result != VK_SUCCESS) {
      free(p);
      return result;
   }
   const uint64_t at = tables->dev_addr.addr;
   if (at >> 32 != (at + rows_size + cols_size) >> 32) {
      free(p);
      return vk_errorf(cmd, VK_ERROR_FEATURE_NOT_PRESENT, "A7 transfer: a table across a 4 GiB boundary");
   }

   memcpy(p, proto, sizeof(*p));
   p->pool[G3_TABLE_COPY_SRC_LO] = (uint32_t)src;
   p->pool[G3_TABLE_COPY_SRC_HI] = (uint32_t)(src >> 32);
   p->pool[G3_TABLE_COPY_DST_LO] = (uint32_t)dst;
   p->pool[G3_TABLE_COPY_DST_HI] = (uint32_t)(dst >> 32);
   p->pool[G3_TABLE_COPY_WIDTH] = num_cols;
   p->pool[G3_TABLE_COPY_HEIGHT] = num_rows;
   p->pool[G3_TABLE_COPY_ROWS_LO] = (uint32_t)at;
   p->pool[G3_TABLE_COPY_COLS_LO] = (uint32_t)at + rows_size;
   p->pool[G3_TABLE_COPY_TABLES_HI] = (uint32_t)(at >> 32);
   p->pool[G3_TABLE_COPY_LANES] = g3_copy_lanes(num_cols, 1);
   if (element < 4)
      p->pool[G3_TABLE_COPY_MASK] = BITFIELD_MASK(8 * element);

   uint32_t wgs = MIN3(CLAMP(debug_get_option_g3_copy_wgs(), 1, G3_MAX_WORKGROUPS), num_rows,
                       DIV_ROUND_UP((uint64_t)num_rows * num_cols, G3_COPY_WORKGROUP_DWORDS));
   if (wgs > 1) {
      p->band_table = true;
      p->band_rows = DIV_ROUND_UP(num_rows, wgs);
      wgs = DIV_ROUND_UP(num_rows, p->band_rows);
   }

   result = g3_copy_batch_begin(cmd, &from, &to, wgs);
   if (getenv("PVR_G3_LOG_COPY")) {
      fprintf(stderr, "pvr/g3 table copy: src 0x%" PRIx64 " dst 0x%" PRIx64 " %ux%u of %u batch %u\n", src, dst,
              num_cols, num_rows, element, cmd->state.copy_batch.count);
      fflush(stderr);
   }
   if (result == VK_SUCCESS)
      result = g3_copy_dispatch(cmd, p, bo, wgs);
   free(p);
   return result;
}

/* The entries of a table whose destination offsets are k modulo 4 */
static uint32_t
g3_table_class(const uint32_t (*all)[2], uint32_t n, unsigned k, uint32_t (*out)[2])
{
   uint32_t count = 0;
   for (uint32_t i = 0; i < n; i++) {
      if (all[i][1] % 4 == k)
         memcpy(out[count++], all[i], sizeof(*out));
   }
   return count;
}

/* w x h x d texels (d: slices or layers) between two sides, at least one of them twiddled */
static VkResult
g3_cmd_copy_twiddled(struct pvr_cmd_buffer *cmd, const struct g3_texels *src, const struct g3_texels *dst, uint32_t w,
                     uint32_t h, uint32_t d)
{
   const unsigned bpp = src->bpp;
   if (bpp > 2 && bpp % 4)
      return vk_errorf(cmd, VK_ERROR_FEATURE_NOT_PRESENT, "A7 twiddled copy of %u bytes a texel", bpp);
   const unsigned element = MIN2(bpp, 4), per_texel = bpp / element;
   const uint32_t num_cols = w * per_texel;
   const uint32_t max_rows = CLAMP(G3_TABLE_COPY_ELEMENTS / num_cols, 1, G3_TABLE_COPY_ROWS);
   uint32_t(*cols)[2] = malloc(2 * (num_cols + max_rows) * sizeof(*cols));
   if (!cols)
      return vk_error(cmd, VK_ERROR_OUT_OF_HOST_MEMORY);
   uint32_t(*rows)[2] = cols + num_cols, (*some_cols)[2] = rows + max_rows, (*some_rows)[2] = some_cols + num_cols;
   VkResult result = VK_SUCCESS;

   for (uint32_t x = 0; x < w; x++) {
      for (unsigned i = 0; i < per_texel; i++) {
         cols[x * per_texel + i][0] = g3_texel_col(src, x) + i * element;
         cols[x * per_texel + i][1] = g3_texel_col(dst, x) + i * element;
      }
   }
   for (uint64_t r = 0, total = (uint64_t)h * d; r < total && result == VK_SUCCESS;) {
      const uint64_t src_row = g3_texel_row(src, r % h, r / h), dst_row = g3_texel_row(dst, r % h, r / h);
      /* offsets from the first row's slice: a 3D level's are within it, a layer's are not */
      const uint64_t src_base = src->layout == PVR_MEMLAYOUT_LINEAR ? src_row & ~3ull : 0;
      const uint64_t dst_base = dst->layout == PVR_MEMLAYOUT_LINEAR ? dst_row & ~3ull : 0;
      uint32_t n = 0;

      for (; n < max_rows && r < total; n++, r++) {
         const uint64_t s = g3_texel_row(src, r % h, r / h) - src_base, t = g3_texel_row(dst, r % h, r / h) - dst_base;
         if ((s | t) >> 32) {
            free(cols);
            return vk_errorf(cmd, VK_ERROR_FEATURE_NOT_PRESENT, "A7 twiddled copy: a row past 4 GiB");
         }
         rows[n][0] = s;
         rows[n][1] = t;
      }
      const uint64_t sa = src->base + src_base, da = dst->base + dst_base;
      if (element == 4) {
         result = g3_cmd_copy_table(cmd, sa, da, 4, rows, n, cols, num_cols);
         continue;
      }
      for (unsigned i = 0; i < 4; i++) {
         const uint32_t some_n = g3_table_class(rows, n, i, some_rows);
         for (unsigned k = 0; some_n && k < 4 && result == VK_SUCCESS; k++)
            result = g3_cmd_copy_table(cmd, sa, da, element, some_rows, some_n, some_cols,
                                       g3_table_class(cols, num_cols, k, some_cols));
      }
   }
   free(cols);
   return result;
}

static VkResult
g3_cmd_copy_texels(struct pvr_cmd_buffer *cmd, const struct g3_texels *src, const struct g3_texels *dst, VkExtent3D e)
{
   VkResult result = VK_SUCCESS;
   if (!e.width || !e.height || !e.depth)
      return VK_SUCCESS;
   if (src->layout != PVR_MEMLAYOUT_LINEAR || dst->layout != PVR_MEMLAYOUT_LINEAR)
      return g3_cmd_copy_twiddled(cmd, src, dst, e.width, e.height, e.depth);
   for (uint32_t z = 0; z < e.depth && result == VK_SUCCESS; z++)
      result = g3_cmd_copy2d(cmd, src->base + g3_texel_row(src, 0, z) + g3_texel_col(src, 0),
                             dst->base + g3_texel_row(dst, 0, z) + g3_texel_col(dst, 0), e.width * src->bpp, e.height,
                             src->pitch, dst->pitch, false, 0);
   return result;
}

static void
g3_transfer_error(struct pvr_cmd_buffer *cmd, const char *what, VkResult result)
{
   if (result == VK_SUCCESS)
      return;
   mesa_logw("pvr/g3: %s refused or failed (%d)", what, result);
   vk_command_buffer_set_error(&cmd->vk, result);
}

void
PVR_PER_ARCH(g3_copy_buffer_image)(struct pvr_cmd_buffer *cmd, const struct pvr_buffer *buffer,
                                   const struct pvr_image *image, bool to_image, uint32_t count,
                                   const VkBufferImageCopy2 *r)
{
   VkResult result = VK_SUCCESS;
   for (uint32_t i = 0; i < count && result == VK_SUCCESS; i++) {
      VkExtent3D e = r[i].imageExtent;
      struct g3_texels texels;
      result = g3_image_texels(cmd, image, &r[i].imageSubresource, r[i].imageOffset, &texels);
      if (result != VK_SUCCESS)
         break;
      const uint32_t pitch = (r[i].bufferRowLength ? r[i].bufferRowLength : e.width) * texels.bpp;
      const struct g3_texels rows = {
         .base = buffer->dev_addr.addr + r[i].bufferOffset,
         .bpp = texels.bpp,
         .pitch = pitch,
         .slice = (uint64_t)pitch * (r[i].bufferImageHeight ? r[i].bufferImageHeight : e.height),
         .layout = PVR_MEMLAYOUT_LINEAR,
      };
      e.depth = MAX2(e.depth, vk_image_subresource_layer_count(&image->vk, &r[i].imageSubresource));
      result = to_image ? g3_cmd_copy_texels(cmd, &rows, &texels, e) : g3_cmd_copy_texels(cmd, &texels, &rows, e);
   }
   if (result != VK_SUCCESS && count)
      mesa_logw("pvr/g3: the copy: %s, %ux%u at (%d, %d), buffer offset %" PRIu64 " row length %u",
                vk_Format_to_str(image->vk.format), r[0].imageExtent.width, r[0].imageExtent.height,
                r[0].imageOffset.x, r[0].imageOffset.y, (uint64_t)r[0].bufferOffset, r[0].bufferRowLength);
   g3_transfer_error(cmd, to_image ? "vkCmdCopyBufferToImage2" : "vkCmdCopyImageToBuffer2", result);
}

void
PVR_PER_ARCH(g3_copy_image)(struct pvr_cmd_buffer *cmd, const struct pvr_image *src, const struct pvr_image *dst,
                            uint32_t count, const VkImageCopy2 *r)
{
   VkResult result = VK_SUCCESS;
   for (uint32_t i = 0; i < count && result == VK_SUCCESS; i++) {
      VkExtent3D e = r[i].extent;
      struct g3_texels from, to;
      result = g3_image_texels(cmd, src, &r[i].srcSubresource, r[i].srcOffset, &from);
      if (result == VK_SUCCESS)
         result = g3_image_texels(cmd, dst, &r[i].dstSubresource, r[i].dstOffset, &to);
      if (result == VK_SUCCESS && from.bpp != to.bpp)
         result = vk_errorf(cmd, VK_ERROR_FEATURE_NOT_PRESENT, "A7 image copy between %u and %u bytes a texel",
                            from.bpp, to.bpp);
      /* slices of a 3D image may be layers of the other */
      if (src->vk.image_type != VK_IMAGE_TYPE_3D)
         e.depth = vk_image_subresource_layer_count(&src->vk, &r[i].srcSubresource);
      if (result == VK_SUCCESS)
         result = g3_cmd_copy_texels(cmd, &from, &to, e);
   }
   g3_transfer_error(cmd, "vkCmdCopyImage2", result);
}

void
PVR_PER_ARCH(g3_copy_buffer)(struct pvr_cmd_buffer *cmd, uint64_t src, uint64_t dst, uint64_t size)
{
   VkResult result = VK_SUCCESS;
   /* rows of at most 64 KiB, so that a row's offsets stay small */
   const uint64_t row = 65536;
   if (size >= row)
      result = g3_cmd_copy2d(cmd, src, dst, row, size / row, row, row, false, 0);
   if (result == VK_SUCCESS && size % row)
      result = g3_cmd_copy2d(cmd, src + size / row * row, dst + size / row * row, size % row, 1, 0, 0, false, 0);
   g3_transfer_error(cmd, "a buffer copy", result);
}

void
PVR_PER_ARCH(g3_fill_buffer)(struct pvr_cmd_buffer *cmd, uint64_t dst, uint64_t size, uint32_t value)
{
   VkResult result = VK_SUCCESS;
   const uint64_t row = 65536;
   if (size >= row)
      result = g3_cmd_copy2d(cmd, dst, dst, row, size / row, row, row, true, value);
   if (result == VK_SUCCESS && size % row)
      result = g3_cmd_copy2d(cmd, dst, dst + size / row * row, size % row, 1, 0, 0, true, value);
   g3_transfer_error(cmd, "vkCmdFillBuffer", result);
}

void
PVR_PER_ARCH(g3_clear_color_image)(struct pvr_cmd_buffer *cmd, const struct pvr_image *image,
                                   const VkClearColorValue *color, uint32_t count,
                                   const VkImageSubresourceRange *ranges)
{
   VkResult result = VK_SUCCESS;
   const enum pipe_format pf = vk_format_to_pipe_format(image->vk.format);
   uint32_t word = 0;
   const unsigned bs = util_format_get_blocksize(pf);
   if (bs != 1 && bs != 2 && bs != 4)
      result = vk_errorf(cmd, VK_ERROR_FEATURE_NOT_PRESENT, "A7 clear of %s (8-, 16- and 32-bit formats only)",
                         vk_Format_to_str(image->vk.format));
   else
      util_format_pack_rgba(pf, &word, color, 1);
   /* the fill pattern: the texel replicated over the dword */
   if (bs == 1)
      word = (word & 0xff) * 0x01010101u;
   else if (bs == 2)
      word = (word & 0xffff) * 0x00010001u;
   for (uint32_t i = 0; i < count && result == VK_SUCCESS; i++) {
      const uint32_t levels = vk_image_subresource_level_count(&image->vk, &ranges[i]);
      const uint32_t layers = vk_image_subresource_layer_count(&image->vk, &ranges[i]);
      for (uint32_t m = 0; m < levels && result == VK_SUCCESS; m++) {
         const uint32_t level = ranges[i].baseMipLevel + m;
         const bool is3d = image->vk.image_type == VK_IMAGE_TYPE_3D;
         const uint32_t slices = is3d ? u_minify(image->vk.extent.depth, level) : layers;
         const VkImageSubresourceLayers sub = { ranges[i].aspectMask, level, ranges[i].baseArrayLayer, layers };
         struct g3_texels t;
         result = g3_image_texels(cmd, image, &sub, (VkOffset3D){ 0, 0, 0 }, &t);
         if (result != VK_SUCCESS)
            break;
         /* a twiddled level whole, with its padding */
         const bool twiddled = t.layout != PVR_MEMLAYOUT_LINEAR;
         const struct pvr_mip_level *l = &pvr_single_plane_const(image)->mip_levels[level];
         const uint32_t w = twiddled ? l->pitch / bs : u_minify(image->vk.extent.width, level);
         const uint32_t h = twiddled ? l->height_pitch : u_minify(image->vk.extent.height, level);
         const uint32_t d = is3d && twiddled ? l->size / l->pitch / l->height_pitch : slices;
         for (uint32_t z = 0; z < d && result == VK_SUCCESS; z++) {
            const uint64_t a = t.base + (t.o.z + z) * t.slice;
            result = g3_cmd_copy2d(cmd, a, a, w * bs, h, t.pitch, t.pitch, true, word);
         }
      }
   }
   g3_transfer_error(cmd, "vkCmdClearColorImage", result);
}
