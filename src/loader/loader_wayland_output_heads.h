/*
 * Copyright © 2026 Berkay Kösebay
 * SPDX-License-Identifier: MIT
 */

#ifndef LOADER_WAYLAND_OUTPUT_HEADS_H
#define LOADER_WAYLAND_OUTPUT_HEADS_H

#include <stdint.h>

struct wl_display;
struct loader_wayland_output_heads;

/*
 * The compositor's outputs (heads) and their transforms, read through
 * wlr-output-management (zwlr_output_manager_v1) on a private event queue
 * of the application's own connection.
 *
 * GL and Vulkan pre-rotation need the output transform, which arrives only
 * on the application's wl_surface (preferred_buffer_transform) or on
 * wl_output. Binding wl_output on the application's connection is visible to
 * it: the compositor sends wl_surface.enter/leave for every wl_output
 * resource the client owns, naming outputs the application never bound (GTK
 * turns that into a NULL monitor; WebKitGTK aborts). zwlr_output_head_v1
 * objects are not wl_output resources, so they cause no enter/leave events.
 * This also works where a second connection to the compositor cannot be
 * made, e.g. through Firefox's Wayland proxy.
 *
 * Returns NULL when the compositor does not offer zwlr_output_manager_v1.
 * The object must be destroyed before the wl_display is disconnected.
 */
struct loader_wayland_output_heads *
loader_wayland_output_heads_create(struct wl_display *display);

/* Picks up head changes without blocking, then returns the transform
 * (enum wl_output_transform) of the only enabled head, or -1 without exactly
 * one. *enabled (if not NULL) receives the number of enabled heads.
 * Thread-safe. */
int32_t
loader_wayland_output_heads_single_transform(struct loader_wayland_output_heads *heads,
                                             int *enabled);

void
loader_wayland_output_heads_destroy(struct loader_wayland_output_heads *heads);

#endif
