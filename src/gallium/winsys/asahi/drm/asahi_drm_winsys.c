/*
 * Copyright 2014 Broadcom
 * Copyright 2018 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include <errno.h>
#include <fcntl.h>
#include <unistd.h>

#include "util/format/u_format.h"
#include "util/os_file.h"
#include "util/u_math.h"
#include "util/u_memory.h"
#include "util/u_screen.h"

#include "asahi/agx_public.h"
#include "drm-uapi/drm.h"
#include "drm-uapi/pvr_drm.h"
#include <xf86drm.h>
#include "renderonly/renderonly.h"
#include "asahi_drm_public.h"

static struct pipe_screen *
asahi_screen_create(int fd, const struct pipe_screen_config *config,
                    struct renderonly *ro)
{
   return agx_screen_create(fd, ro, config);
}

struct pipe_screen *
asahi_drm_screen_create(int fd, const struct pipe_screen_config *config)
{
   return u_pipe_screen_lookup_or_create(os_dupfd_cloexec(fd), config, NULL,
                                         asahi_screen_create);
}

/* BVNC 14.10.6.2, as agx_pvr_is_g10p() */
bool
asahi_drm_is_powervr_g10p(int fd)
{
   struct drm_pvr_dev_query_gpu_info gpu_info = {0};
   struct drm_pvr_ioctl_dev_query_args query = {
      .type = DRM_PVR_DEV_QUERY_GPU_INFO_GET,
      .size = sizeof(gpu_info),
      .pointer = (uintptr_t)&gpu_info,
   };

   return drmIoctl(fd, DRM_IOCTL_PVR_DEV_QUERY, &query) == 0 &&
          gpu_info.gpu_id ==
             ((14ull << 48) | (10ull << 32) | (6ull << 16) | 2ull);
}

struct pipe_screen *
asahi_drm_screen_create_renderonly(int fd, struct renderonly *ro,
                                   const struct pipe_screen_config *config)
{
   return u_pipe_screen_lookup_or_create(os_dupfd_cloexec(fd), config, ro,
                                         asahi_screen_create);
}
