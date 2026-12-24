/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based on intel anv code:
 * Copyright © 2015 Intel Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include "pvr_wsi.h"

#include <stdalign.h>
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <vulkan/vulkan.h>
#include <xf86drm.h>

#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_instance.h"
#include "pvr_physical_device.h"
#include "pvr_queue.h"

#include "util/u_atomic.h"
#include "util/u_debug.h"
#include "vk_alloc.h"
#include "vk_instance.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_util.h"
#include "wsi_common.h"
#include "wsi_common_entrypoints.h"

static PFN_vkVoidFunction pvr_wsi_proc_addr(VkPhysicalDevice physicalDevice,
                                            const char *pName)
{
   VK_FROM_HANDLE(pvr_physical_device, pdevice, physicalDevice);

   return vk_instance_get_proc_addr_unchecked(&pdevice->instance->vk, pName);
}

static bool pvr_can_present_on_device(VkPhysicalDevice pdevice, int fd)
{
   drmDevicePtr device;
   if (drmGetDevice2(fd, 0, &device) != 0)
      return false;
   /* Allow on-device presentation for all devices with bus type PLATFORM.
    * Other device types such as PCI or USB should use the PRIME blit path. */
   bool match = device->bustype == DRM_BUS_PLATFORM;

   drmFreeDevice(&device);

   return match;
}

VkResult pvr_wsi_init(struct pvr_physical_device *pdevice)
{
   VkResult result;

   result = wsi_device_init(&pdevice->wsi_device,
                            pvr_physical_device_to_handle(pdevice),
                            pvr_wsi_proc_addr,
                            &pdevice->vk.instance->alloc,
                            pdevice->ws->display_fd,
                            &pdevice->instance->drirc.options,
                            &(struct wsi_device_options){ .sw_device = false });
   if (result != VK_SUCCESS)
      return result;

   pdevice->wsi_device.supports_modifiers = true;
   /* pvr advertises only DRM_FORMAT_MOD_LINEAR, and linear images do not
    * support VK_IMAGE_USAGE_STORAGE_BIT (pvr_formats.c / pvr_g5p_formats.c).
    * Advertising STORAGE_BIT in surface capabilities makes clients such as
    * libplacebo/mpv request it on swapchain images, leaving
    * wsi_configure_native_image() with no supported modifiers and returning
    * VK_ERROR_OUT_OF_HOST_MEMORY. */
   pdevice->wsi_device.unsupported_image_usage = VK_IMAGE_USAGE_STORAGE_BIT;
   pdevice->wsi_device.can_present_on_device = pvr_can_present_on_device;

   /* The Apple PowerVR devices (A7 to A10) have 1 to 2 GiB for everything
    * and full-screen 1536x2048 surfaces: Wayland's four images per swapchain
    * (without the compositor's FIFO protocol) cost 48 MiB a surface. Two are
    * enough while the present waits for the frame callback. PVR_WSI_WL_IMAGES
    * (2..4) overrides it; 0 keeps the WSI's own count. */
   const bool apple = PVR_HAS_FEATURE(&pdevice->dev_info, apple_g5p) ||
                      PVR_HAS_FEATURE(&pdevice->dev_info, apple_g9p);
   const int64_t wl_images =
      debug_get_num_option("PVR_WSI_WL_IMAGES", apple ? 2 : 0);
   if (wl_images >= 2 && wl_images <= 4)
      pdevice->wsi_device.wayland.override_min_image_count = (uint32_t)wl_images;
   pdevice->vk.wsi_device = &pdevice->wsi_device;

   return VK_SUCCESS;
}

void pvr_wsi_finish(struct pvr_physical_device *pdevice)
{
   pdevice->vk.wsi_device = NULL;
   wsi_device_finish(&pdevice->wsi_device, &pdevice->vk.instance->alloc);
}

VkResult pvr_QueuePresentKHR(VkQueue _queue,
                             const VkPresentInfoKHR *pPresentInfo)
{
   VK_FROM_HANDLE(pvr_queue, queue, _queue);
   VkResult result;

   result = wsi_common_queue_present(&queue->device->pdevice->wsi_device,
                                     &queue->vk,
                                     pPresentInfo);
   if (result != VK_SUCCESS)
      return result;

   p_atomic_inc(&queue->device->global_queue_present_count);

   return VK_SUCCESS;
}

static bool
pvr_wsi_omit_surface_format(const struct pvr_physical_device *pdevice,
                            VkFormat format)
{
   /* The A8/A8X LOAD_OP_LOAD / partial-renderArea background path
    * (pvr_arch_g5p.c) has no capture for VK_FORMAT_A2B10G10R10_UNORM_PACK32.
    * Keep it in optimalTilingFeatures so Vulkan's mandatory format table and
    * GLES 3.0 RGB10_A2 FBOs remain intact, but omit it from WSI surface
    * formats so Wayland clients pick an 8-bit swapchain format that supports
    * damage-area and letterboxed redraws cleanly. */
   return PVR_HAS_FEATURE(&pdevice->dev_info, apple_g4p) &&
          format == VK_FORMAT_A2B10G10R10_UNORM_PACK32;
}

VkResult pvr_GetPhysicalDeviceSurfaceFormatsKHR(
   VkPhysicalDevice physicalDevice,
   VkSurfaceKHR surface,
   uint32_t *pSurfaceFormatCount,
   VkSurfaceFormatKHR *pSurfaceFormats)
{
   VK_FROM_HANDLE(pvr_physical_device, pdevice, physicalDevice);

   if (!PVR_HAS_FEATURE(&pdevice->dev_info, apple_g4p)) {
      return wsi_GetPhysicalDeviceSurfaceFormatsKHR(physicalDevice,
                                                    surface,
                                                    pSurfaceFormatCount,
                                                    pSurfaceFormats);
   }

   uint32_t count = 0;
   VkResult result = wsi_GetPhysicalDeviceSurfaceFormatsKHR(physicalDevice,
                                                            surface,
                                                            &count,
                                                            NULL);
   if (result != VK_SUCCESS)
      return result;

   if (count == 0) {
      *pSurfaceFormatCount = 0;
      return VK_SUCCESS;
   }

   VkSurfaceFormatKHR *all = vk_alloc(&pdevice->vk.instance->alloc,
                                      count * sizeof(*all),
                                      alignof(VkSurfaceFormatKHR),
                                      VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!all)
      return vk_error(pdevice, VK_ERROR_OUT_OF_HOST_MEMORY);

   result = wsi_GetPhysicalDeviceSurfaceFormatsKHR(physicalDevice,
                                                   surface,
                                                   &count,
                                                   all);
   if (result != VK_SUCCESS && result != VK_INCOMPLETE) {
      vk_free(&pdevice->vk.instance->alloc, all);
      return result;
   }

   VK_OUTARRAY_MAKE_TYPED(VkSurfaceFormatKHR,
                          out,
                          pSurfaceFormats,
                          pSurfaceFormatCount);
   for (uint32_t i = 0; i < count; i++) {
      if (pvr_wsi_omit_surface_format(pdevice, all[i].format))
         continue;
      vk_outarray_append_typed(VkSurfaceFormatKHR, &out, out_fmt) {
         *out_fmt = all[i];
      }
   }

   vk_free(&pdevice->vk.instance->alloc, all);
   return vk_outarray_status(&out);
}

VkResult pvr_GetPhysicalDeviceSurfaceFormats2KHR(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceSurfaceInfo2KHR *pSurfaceInfo,
   uint32_t *pSurfaceFormatCount,
   VkSurfaceFormat2KHR *pSurfaceFormats)
{
   VK_FROM_HANDLE(pvr_physical_device, pdevice, physicalDevice);

   if (!PVR_HAS_FEATURE(&pdevice->dev_info, apple_g4p)) {
      return wsi_GetPhysicalDeviceSurfaceFormats2KHR(physicalDevice,
                                                     pSurfaceInfo,
                                                     pSurfaceFormatCount,
                                                     pSurfaceFormats);
   }

   uint32_t count = 0;
   VkResult result = wsi_GetPhysicalDeviceSurfaceFormats2KHR(physicalDevice,
                                                             pSurfaceInfo,
                                                             &count,
                                                             NULL);
   if (result != VK_SUCCESS)
      return result;

   if (count == 0) {
      *pSurfaceFormatCount = 0;
      return VK_SUCCESS;
   }

   VkSurfaceFormat2KHR *all = vk_zalloc(&pdevice->vk.instance->alloc,
                                        count * sizeof(*all),
                                        alignof(VkSurfaceFormat2KHR),
                                        VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!all)
      return vk_error(pdevice, VK_ERROR_OUT_OF_HOST_MEMORY);

   for (uint32_t i = 0; i < count; i++)
      all[i].sType = VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR;

   result = wsi_GetPhysicalDeviceSurfaceFormats2KHR(physicalDevice,
                                                    pSurfaceInfo,
                                                    &count,
                                                    all);
   if (result != VK_SUCCESS && result != VK_INCOMPLETE) {
      vk_free(&pdevice->vk.instance->alloc, all);
      return result;
   }

   VK_OUTARRAY_MAKE_TYPED(VkSurfaceFormat2KHR,
                          out,
                          pSurfaceFormats,
                          pSurfaceFormatCount);
   for (uint32_t i = 0; i < count; i++) {
      if (pvr_wsi_omit_surface_format(pdevice, all[i].surfaceFormat.format))
         continue;
      vk_outarray_append_typed(VkSurfaceFormat2KHR, &out, out_fmt) {
         out_fmt->surfaceFormat = all[i].surfaceFormat;
      }
   }

   vk_free(&pdevice->vk.instance->alloc, all);
   return vk_outarray_status(&out);
}
