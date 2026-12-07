/*
 * Copyright 2026 Orchard contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef ST_CB_ROTBLIT_H
#define ST_CB_ROTBLIT_H

#include "util/glheader.h"

struct gl_context;
struct gl_framebuffer;
struct st_context;

/**
 * glBlitFramebuffer when the read or draw framebuffer is a pre-rotated
 * window (st_rotation.h).  The src/dst rects are the unclipped GL rects;
 * clip is the clipped destination rect (x0, y0, x1, y1).
 */
void
st_blit_framebuffer_rotated(struct gl_context *ctx,
                            struct gl_framebuffer *readFB,
                            struct gl_framebuffer *drawFB,
                            GLint srcX0, GLint srcY0, GLint srcX1, GLint srcY1,
                            GLint dstX0, GLint dstY0, GLint dstX1, GLint dstY1,
                            const GLint clip[4], GLbitfield mask, GLenum filter);

void
st_destroy_rotblit(struct st_context *st);

#endif
