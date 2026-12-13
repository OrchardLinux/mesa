/*
 * SPDX-License-Identifier: MIT
 */

/*
 * Apple A9X GPU (S8001, iPad Pro 9.7-inch and 12.9-inch 1st gen): the A9's
 * G5 core with twice the clusters (Apple's AGXG5G, twelve clusters, three
 * phantoms, three raster pipes). BVNC 9.13.12.1 as the kernel decodes the
 * legacy CORE_REVISION and CORE_ID registers, read on a J128 with the S8001
 * support in OrchardLinux/linux#413.
 *
 * Everything but the identity and the cluster count is the A9's (apple-a9.h):
 * values marked "A9" there are established on the A9 only and are not
 * verified on the A9X yet. The A9X takes the A9's paths of the driver
 * (has_apple_g5p; see g5p/README.md).
 */

#ifndef APPLE_A9X_H
#define APPLE_A9X_H

#include <stdbool.h>

#include "pvr_device_info.h"

#define PVR_DEVICE_IDENT_9_V_12_1 \
   .device_id = 0x8001, .series_name = "Apple", \
   .public_name = "A9X", .arch = PVR_DEVICE_ARCH_ROGUE

static const struct pvr_device_features pvr_device_features_9_V_12_1 = {
   .has_apple_g5p = true,
   .has_apple_compute_dispatch = true,
   /* Inherited from A9 (apple-a9.h); not verified on A9X yet. */
   .apple_compute_dispatch = {
      .bank0_budget = 3329U,
      .bank1_budget = 393216U,
      .register_granularity = 8U,
      .bank0_scale = 4U,
      .bank0_rounding_bias = 28U,
      .bank0_granularity = 32U,
      .bank1_scale = 64U,
      .bank1_rounding_bias = 448U,
      .bank1_granularity = 512U,
      .task_size = 32U,
      .max_workgroup_size = 512U,
   },
   .has_num_clusters = true,            /* A9X */
   .has_tile_size_x = true,             /* A9 */
   .has_tile_size_y = true,             /* A9 */

   /* A10 (GX6650) placeholders */
   .has_cluster_grouping = true,
   .has_common_store_size_in_dwords = true,
   .has_isp_max_tiles_in_flight = true,
   .has_isp_samples_per_pixel = true,
   .has_max_instances_per_pds_task = true,
   .has_max_multisample = true,
   .has_max_partitions = true,
   .has_max_usc_tasks = true,
   .has_num_raster_pipes = true,
   .has_slc_cache_line_size_bits = true,
   .has_slc_mcu_cache_controls = true,
   .has_unified_store_depth = true,
   .has_usc_min_output_registers_per_pix = true,
   .has_usc_slots = true,
   .has_uvs_banks = true,
   .has_uvs_pba_entries = true,
   .has_uvs_vtx_entries = true,
   .has_vdm_cam_size = true,
   .has_xt_top_infrastructure = true,

   .num_clusters = 12U,                 /* A9X: CORE_ID N = 12 */
   .tile_size_x = 32U,                  /* A9: render jobs, 32x32 tiles */
   .tile_size_y = 32U,                  /* A9 */

   .common_store_size_in_dwords = 1280U * 4U * 4U,
   .isp_max_tiles_in_flight = 8U,
   .isp_samples_per_pixel = 2U,
   .max_instances_per_pds_task = 32U,
   .max_multisample = 8U,
   .max_partitions = 8U,
   .max_usc_tasks = 56U,
   .num_raster_pipes = 2U,
   .slc_cache_line_size_bits = 512U,
   .unified_store_depth = 256U,
   .usc_min_output_registers_per_pix = 2U,
   .usc_slots = 32U,
   .uvs_banks = 8U,
   .uvs_pba_entries = 320U,
   .uvs_vtx_entries = 288U,
   .vdm_cam_size = 256U,
   .has_lazy_zls_default = true,
   .has_rt_dataset_trim_default = true,
   .rt_dataset_cache_max = 256U,
};

static const struct pvr_device_enhancements pvr_device_enhancements_9_13_12_1 = { 0 };

static const struct pvr_device_quirks pvr_device_quirks_9_13_12_1 = { 0 };

static const struct pvr_device_info pvr_device_info_9_13_12_1 = {
   .ident = {
      PVR_DEVICE_IDENT_9_V_12_1,
      .b = 9,
      .v = 13,
      .n = 12,
      .c = 1,
   },
   .features = pvr_device_features_9_V_12_1,
   .enhancements = pvr_device_enhancements_9_13_12_1,
   .quirks = pvr_device_quirks_9_13_12_1,
};

#endif /* APPLE_A9X_H */
