/*
 * Copyright © 2026 Berkay Kösebay
 * SPDX-License-Identifier: MIT
 */

#include <errno.h>
#include <poll.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#include <wayland-client.h>

#include "util/macros.h"
#include "util/simple_mtx.h"
#include "loader_wayland_output_heads.h"
#include "wlr-output-management-unstable-v1-client-protocol.h"

struct head {
   struct wl_list link;
   struct zwlr_output_head_v1 *head;
   bool enabled;
   int32_t transform;
};

struct loader_wayland_output_heads {
   simple_mtx_t lock; /* protects everything below */
   struct wl_display *display;
   struct wl_event_queue *queue;
   struct wl_display *wrapper;
   struct wl_registry *registry;
   struct zwlr_output_manager_v1 *manager;
   struct wl_list heads;
};

/* zwlr_output_mode_v1: only released when it goes away */
static void
mode_size(void *data, struct zwlr_output_mode_v1 *mode, int32_t width, int32_t height)
{
}

static void
mode_refresh(void *data, struct zwlr_output_mode_v1 *mode, int32_t refresh)
{
}

static void
mode_preferred(void *data, struct zwlr_output_mode_v1 *mode)
{
}

static void
mode_finished(void *data, struct zwlr_output_mode_v1 *mode)
{
   if (wl_proxy_get_version((struct wl_proxy *)mode) >= ZWLR_OUTPUT_MODE_V1_RELEASE_SINCE_VERSION)
      zwlr_output_mode_v1_release(mode);
   else
      zwlr_output_mode_v1_destroy(mode);
}

static const struct zwlr_output_mode_v1_listener mode_listener = {
   .size = mode_size,
   .refresh = mode_refresh,
   .preferred = mode_preferred,
   .finished = mode_finished,
};

static void
head_destroy(struct head *h)
{
   wl_list_remove(&h->link);
   if (wl_proxy_get_version((struct wl_proxy *)h->head) >= ZWLR_OUTPUT_HEAD_V1_RELEASE_SINCE_VERSION)
      zwlr_output_head_v1_release(h->head);
   else
      zwlr_output_head_v1_destroy(h->head);
   free(h);
}

static void
head_name(void *data, struct zwlr_output_head_v1 *head, const char *name)
{
}

static void
head_description(void *data, struct zwlr_output_head_v1 *head, const char *description)
{
}

static void
head_physical_size(void *data, struct zwlr_output_head_v1 *head, int32_t width, int32_t height)
{
}

static void
head_mode(void *data, struct zwlr_output_head_v1 *head, struct zwlr_output_mode_v1 *mode)
{
   zwlr_output_mode_v1_add_listener(mode, &mode_listener, NULL);
}

static void
head_enabled(void *data, struct zwlr_output_head_v1 *head, int32_t enabled)
{
   struct head *h = data;
   h->enabled = enabled;
}

static void
head_current_mode(void *data, struct zwlr_output_head_v1 *head, struct zwlr_output_mode_v1 *mode)
{
}

static void
head_position(void *data, struct zwlr_output_head_v1 *head, int32_t x, int32_t y)
{
}

static void
head_transform(void *data, struct zwlr_output_head_v1 *head, int32_t transform)
{
   struct head *h = data;
   h->transform = transform;
}

static void
head_scale(void *data, struct zwlr_output_head_v1 *head, wl_fixed_t scale)
{
}

static void
head_finished(void *data, struct zwlr_output_head_v1 *head)
{
   head_destroy(data);
}

static void
head_make(void *data, struct zwlr_output_head_v1 *head, const char *make)
{
}

static void
head_model(void *data, struct zwlr_output_head_v1 *head, const char *model)
{
}

static void
head_serial_number(void *data, struct zwlr_output_head_v1 *head, const char *serial_number)
{
}

static void
head_adaptive_sync(void *data, struct zwlr_output_head_v1 *head, uint32_t state)
{
}

static const struct zwlr_output_head_v1_listener head_listener = {
   .name = head_name,
   .description = head_description,
   .physical_size = head_physical_size,
   .mode = head_mode,
   .enabled = head_enabled,
   .current_mode = head_current_mode,
   .position = head_position,
   .transform = head_transform,
   .scale = head_scale,
   .finished = head_finished,
   .make = head_make,
   .model = head_model,
   .serial_number = head_serial_number,
   .adaptive_sync = head_adaptive_sync,
};

static void
manager_head(void *data, struct zwlr_output_manager_v1 *manager, struct zwlr_output_head_v1 *head)
{
   struct loader_wayland_output_heads *heads = data;
   struct head *h = calloc(1, sizeof(*h));
   if (!h) {
      zwlr_output_head_v1_destroy(head);
      return;
   }
   h->head = head;
   h->transform = WL_OUTPUT_TRANSFORM_NORMAL;
   wl_list_insert(&heads->heads, &h->link);
   zwlr_output_head_v1_add_listener(head, &head_listener, h);
}

static void
manager_done(void *data, struct zwlr_output_manager_v1 *manager, uint32_t serial)
{
}

static void
manager_finished(void *data, struct zwlr_output_manager_v1 *manager)
{
   struct loader_wayland_output_heads *heads = data;
   zwlr_output_manager_v1_destroy(manager);
   heads->manager = NULL;
}

static const struct zwlr_output_manager_v1_listener manager_listener = {
   .head = manager_head,
   .done = manager_done,
   .finished = manager_finished,
};

static void
registry_global(void *data, struct wl_registry *registry, uint32_t name, const char *interface,
                uint32_t version)
{
   struct loader_wayland_output_heads *heads = data;

   if (heads->manager || strcmp(interface, zwlr_output_manager_v1_interface.name) != 0)
      return;
   heads->manager = wl_registry_bind(registry, name, &zwlr_output_manager_v1_interface, MIN2(version, 4));
   if (heads->manager)
      zwlr_output_manager_v1_add_listener(heads->manager, &manager_listener, heads);
}

static void
registry_global_remove(void *data, struct wl_registry *registry, uint32_t name)
{
}

static const struct wl_registry_listener registry_listener = {
   .global = registry_global,
   .global_remove = registry_global_remove,
};

void
loader_wayland_output_heads_destroy(struct loader_wayland_output_heads *heads)
{
   struct head *h, *tmp;

   if (!heads)
      return;
   wl_list_for_each_safe(h, tmp, &heads->heads, link)
      head_destroy(h);
   if (heads->manager) {
      zwlr_output_manager_v1_stop(heads->manager);
      zwlr_output_manager_v1_destroy(heads->manager);
   }
   if (heads->registry)
      wl_registry_destroy(heads->registry);
   if (heads->wrapper)
      wl_proxy_wrapper_destroy(heads->wrapper);
   if (heads->queue)
      wl_event_queue_destroy(heads->queue);
   simple_mtx_destroy(&heads->lock);
   free(heads);
}

struct loader_wayland_output_heads *
loader_wayland_output_heads_create(struct wl_display *display)
{
   struct loader_wayland_output_heads *heads = calloc(1, sizeof(*heads));
   if (!heads)
      return NULL;
   simple_mtx_init(&heads->lock, mtx_plain);
   wl_list_init(&heads->heads);
   heads->display = display;
   heads->queue = wl_display_create_queue(display);
   if (heads->queue)
      heads->wrapper = wl_proxy_create_wrapper(display);
   if (heads->wrapper) {
      wl_proxy_set_queue((struct wl_proxy *)heads->wrapper, heads->queue);
      heads->registry = wl_display_get_registry(heads->wrapper);
   }
   if (!heads->registry)
      goto fail;
   wl_registry_add_listener(heads->registry, &registry_listener, heads);
   /* the globals, then the manager's heads and their state */
   if (wl_display_roundtrip_queue(display, heads->queue) < 0 || !heads->manager ||
       wl_display_roundtrip_queue(display, heads->queue) < 0)
      goto fail;
   return heads;

fail:
   loader_wayland_output_heads_destroy(heads);
   return NULL;
}

int32_t
loader_wayland_output_heads_single_transform(struct loader_wayland_output_heads *heads, int *enabled)
{
   struct wl_display *d = heads->display;
   int32_t transform = -1;
   int n = 0;

   simple_mtx_lock(&heads->lock);
   /* Read what the socket has without blocking: the application may not be
    * dispatching its own queues while it draws. */
   while (wl_display_prepare_read_queue(d, heads->queue) != 0) {
      if (wl_display_dispatch_queue_pending(d, heads->queue) < 0)
         goto out;
   }
   if (wl_display_flush(d) < 0 && errno != EAGAIN) {
      wl_display_cancel_read(d);
      goto out;
   }
   struct pollfd pfd = { .fd = wl_display_get_fd(d), .events = POLLIN };
   if (poll(&pfd, 1, 0) > 0) {
      if (wl_display_read_events(d) < 0)
         goto out;
   } else {
      wl_display_cancel_read(d);
   }
   if (wl_display_dispatch_queue_pending(d, heads->queue) < 0)
      goto out;

   struct head *h;
   wl_list_for_each(h, &heads->heads, link) {
      if (h->enabled) {
         n++;
         transform = h->transform;
      }
   }
   if (n != 1)
      transform = -1;

out:
   simple_mtx_unlock(&heads->lock);
   if (enabled)
      *enabled = n;
   return transform;
}
