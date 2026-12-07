/*
 * Copyright 2026 Orchard contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * GL pre-rotation of window-system framebuffers.
 *
 * A window framebuffer with Rotation R (0..3 = 0/90/180/270 degrees
 * clockwise, the VkSurfaceTransformFlagBitsKHR order) keeps its logical GL
 * size W x H, while its window textures are physical-shaped (H x W for 90
 * and 270) and hold the GL image rotated by R.  GL window coordinates
 * (x right, y up) map to gallium surface coordinates (top-left origin) by
 *
 *    G = A * (x, y) + b
 *
 *    R    G               A
 *    0    (x, H - y)      [[ 1, 0], [ 0,-1]]   (the plain window Y flip)
 *    90   (y, x)          [[ 0, 1], [ 1, 0]]
 *    180  (W - x, y)      [[-1, 0], [ 0, 1]]
 *    270  (H - y, W - x)  [[ 0,-1], [-1, 0]]
 *
 * det(A) = -1 for every R, so polygon facing is handled exactly like the
 * unrotated window flip.  FBOs (FlipY false) map with the identity.
 */

#ifndef ST_ROTATION_H
#define ST_ROTATION_H

#include <string.h>

#include "main/framebuffer.h"
#include "main/macros.h"
#include "main/mtypes.h"

#ifdef __cplusplus
extern "C" {
#endif

/** A for window rotation \p rot (0 = the unrotated window flip). */
static inline void
st_rotation_matrix(unsigned rot, int a[2][2])
{
   static const int m[4][2][2] = {
      { { 1, 0 }, { 0, -1 } },
      { { 0, 1 }, { 1, 0 } },
      { { -1, 0 }, { 0, 1 } },
      { { 0, -1 }, { -1, 0 } },
   };
   memcpy(a, m[rot & 3], sizeof(m[0]));
}

/** GL window coordinates -> gallium surface coordinates of \p fb. */
static inline void
st_fb_map_point(const struct gl_framebuffer *fb, float x, float y,
                float *gx, float *gy)
{
   if (!fb->FlipY) {
      *gx = x;
      *gy = y;
      return;
   }
   const float w = fb->Width, h = fb->Height;
   switch (fb->Rotation & 3) {
   case 0: *gx = x;     *gy = h - y; break;
   case 1: *gx = y;     *gy = x;     break;
   case 2: *gx = w - x; *gy = y;     break;
   default: *gx = h - y; *gy = w - x; break;
   }
}

/** Gallium surface coordinates of \p fb -> GL window coordinates. */
static inline void
st_fb_unmap_point(const struct gl_framebuffer *fb, float gx, float gy,
                  float *x, float *y)
{
   if (!fb->FlipY) {
      *x = gx;
      *y = gy;
      return;
   }
   const float w = fb->Width, h = fb->Height;
   switch (fb->Rotation & 3) {
   case 0: *x = gx;     *y = h - gy; break;
   case 1: *x = gy;     *y = gx;     break;
   case 2: *x = w - gx; *y = gy;     break;
   default: *x = w - gy; *y = h - gx; break;
   }
}

/**
 * Map the GL window rect [x0,x1) x [y0,y1) of \p fb to a gallium surface
 * rect (min/max form).
 */
static inline void
st_fb_map_rect(const struct gl_framebuffer *fb,
               int x0, int y0, int x1, int y1,
               int *minx, int *miny, int *maxx, int *maxy)
{
   float ax, ay, bx, by;
   st_fb_map_point(fb, x0, y0, &ax, &ay);
   st_fb_map_point(fb, x1, y1, &bx, &by);
   *minx = (int)MIN2(ax, bx);
   *maxx = (int)MAX2(ax, bx);
   *miny = (int)MIN2(ay, by);
   *maxy = (int)MAX2(ay, by);
}

/** Whether \p fb is a pre-rotated window framebuffer that swaps axes. */
static inline bool
st_fb_swaps_axes(const struct gl_framebuffer *fb)
{
   return _mesa_fb_rotation(fb) & 1;
}

/**
 * Map the four corners of the GL window quad [x0,x1] x [y0,y1] of \p fb to
 * normalized device coordinates of its (physical) surface, in the order
 * (x0,y0) (x1,y0) (x1,y1) (x0,y1).  For quads that internal st draws
 * (DrawPixels, Bitmap, DrawTex, clears) emit with per-corner texcoords.
 */
static inline void
st_fb_window_quad_to_ndc(const struct gl_framebuffer *fb,
                         float x0, float y0, float x1, float y1,
                         float out[4][2])
{
   const float cx[4] = { x0, x1, x1, x0 };
   const float cy[4] = { y0, y0, y1, y1 };
   float pw = fb->Width, ph = fb->Height;
   if (st_fb_swaps_axes(fb)) {
      pw = fb->Height;
      ph = fb->Width;
   }
   for (unsigned i = 0; i < 4; i++) {
      float gx, gy;
      st_fb_map_point(fb, cx[i], cy[i], &gx, &gy);
      /* gallium NDC: y=-1 is the surface's first row */
      out[i][0] = gx / pw * 2.0f - 1.0f;
      out[i][1] = gy / ph * 2.0f - 1.0f;
   }
}

#ifdef __cplusplus
}
#endif

#endif
