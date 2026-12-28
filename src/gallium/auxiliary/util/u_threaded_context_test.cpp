/* SPDX-License-Identifier: MIT */

/* What the threaded context tells the driver about a renderpass
 * (tc_renderpass_info), with a driver that does nothing but look at it.
 */

#include "util/u_threaded_context.h"
#include "util/u_inlines.h"
#include "util/u_upload_mgr.h"
#include <gtest/gtest.h>

struct test_driver {
   struct pipe_context base;
   struct threaded_context *tc;
   /* the info of the renderpass of the last clear that was executed */
   struct tc_renderpass_info seen;
   unsigned clears;
};

static void
test_set_framebuffer_state(struct pipe_context *pipe,
                           const struct pipe_framebuffer_state *fb)
{
}

static void
test_clear(struct pipe_context *pipe, unsigned buffers,
           uint32_t color_clear_mask, uint8_t stencil_clear_mask,
           const struct pipe_scissor_state *scissor,
           const union pipe_color_union *color, double depth, unsigned stencil)
{
   struct test_driver *driver = (struct test_driver *)pipe;

   driver->seen = *threaded_context_get_renderpass_info(driver->tc);
   driver->clears++;
}

static void
test_resource(struct pipe_context *pipe, struct pipe_resource *resource)
{
}

static void
test_flush(struct pipe_context *pipe, struct pipe_fence_handle **fence,
           unsigned flags)
{
}

static void
test_image_copy_buffer(struct pipe_context *pipe, struct pipe_resource *dst,
                       struct pipe_resource *src, unsigned buffer_offset,
                       unsigned buffer_stride, unsigned buffer_layer_stride,
                       unsigned level, const struct pipe_box *box)
{
}

static void
test_destroy(struct pipe_context *pipe)
{
   u_upload_destroy(pipe->stream_uploader);
}

static void
test_dsa_parse(void *state, struct tc_renderpass_info *info)
{
}

static void
test_fs_parse(void *state, struct tc_renderpass_info *info)
{
}

class tc_renderpass : public ::testing::Test {
protected:
   struct test_driver driver;
   struct pipe_screen *screen;
   struct slab_parent_pool transfers;
   struct pipe_context *pipe;
   struct threaded_resource color, zs;

   void init_resource(struct threaded_resource *res, enum pipe_format format,
                      unsigned bind)
   {
      memset(res, 0, sizeof(*res));
      pipe_reference_init(&res->b.reference, 1);
      res->b.screen = screen;
      res->b.target = PIPE_TEXTURE_2D;
      res->b.format = format;
      res->b.width0 = res->b.height0 = 64;
      res->b.depth0 = res->b.array_size = 1;
      res->b.bind = bind;
      threaded_resource_init(&res->b, false);
   }

   void SetUp() override
   {
      memset(&driver, 0, sizeof(driver));
      /* not a member: C++ wants its constant members initialized */
      screen = (struct pipe_screen *)calloc(1, sizeof(*screen));
      struct pipe_caps *caps = (struct pipe_caps *)&screen->caps;
      caps->prefer_real_buffer_in_constbuf0 = true;
      caps->min_map_buffer_alignment = 64;
      caps->constant_buffer_offset_alignment = 64;
      driver.base.screen = screen;
      driver.base.destroy = test_destroy;
      driver.base.set_framebuffer_state = test_set_framebuffer_state;
      driver.base.clear = test_clear;
      driver.base.invalidate_resource = test_resource;
      driver.base.flush_resource = test_resource;
      driver.base.flush = test_flush;
      driver.base.image_copy_buffer = test_image_copy_buffer;
      driver.base.stream_uploader = driver.base.const_uploader =
         u_upload_create(&driver.base, 4096, 0, PIPE_USAGE_STREAM, 0);
      slab_create_parent(&transfers, sizeof(struct threaded_transfer), 16);

      struct threaded_context_options options = {};
      options.parse_renderpass_info = true;
      options.dsa_parse = test_dsa_parse;
      options.fs_parse = test_fs_parse;
      pipe = threaded_context_create(&driver.base, &transfers, NULL, &options,
                                     &driver.tc);
      ASSERT_NE(driver.tc, nullptr);

      init_resource(&color, PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_BIND_RENDER_TARGET);
      init_resource(&zs, PIPE_FORMAT_Z32_FLOAT, PIPE_BIND_DEPTH_STENCIL);

      struct pipe_framebuffer_state fb = {};
      fb.width = fb.height = 64;
      fb.nr_cbufs = 1;
      fb.cbufs[0].texture = &color.b;
      fb.cbufs[0].format = color.b.format;
      fb.zsbuf.texture = &zs.b;
      fb.zsbuf.format = zs.b.format;
      pipe->set_framebuffer_state(pipe, &fb);
   }

   void TearDown() override
   {
      struct pipe_framebuffer_state none = {};
      pipe->set_framebuffer_state(pipe, &none);
      pipe->destroy(pipe);
      slab_destroy_parent(&transfers);
      free(screen);
   }

   void clear(unsigned buffers, const struct pipe_scissor_state *scissor = NULL)
   {
      union pipe_color_union black = {};

      pipe->clear(pipe, buffers, ~0u, 0xff, scissor, &black, 1.0, 0);
   }

   /* the driver sees the renderpass's info once all of it is known */
   struct tc_renderpass_info info()
   {
      pipe->flush(pipe, NULL, 0);
      threaded_context_unwrap_sync(pipe);
      return driver.seen;
   }
};

TEST_F(tc_renderpass, invalidate_after_clear)
{
   clear(PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTHSTENCIL);
   pipe->invalidate_resource(pipe, &zs.b);

   const struct tc_renderpass_info i = info();
   ASSERT_EQ(driver.clears, 1u);
   EXPECT_TRUE(i.zsbuf_invalidate);
   EXPECT_EQ(i.cbuf_invalidate, 0);
}

/* What is cleared after the invalidation has to be stored */
TEST_F(tc_renderpass, clear_after_invalidate)
{
   pipe->invalidate_resource(pipe, &color.b);
   pipe->invalidate_resource(pipe, &zs.b);
   clear(PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTHSTENCIL);

   const struct tc_renderpass_info i = info();
   ASSERT_EQ(driver.clears, 1u);
   EXPECT_FALSE(i.zsbuf_invalidate);
   EXPECT_EQ(i.cbuf_invalidate, 0);
}

/* Only that, not the other attachments */
TEST_F(tc_renderpass, clear_depth_after_invalidate)
{
   pipe->invalidate_resource(pipe, &color.b);
   pipe->invalidate_resource(pipe, &zs.b);
   clear(PIPE_CLEAR_DEPTHSTENCIL);

   const struct tc_renderpass_info i = info();
   ASSERT_EQ(driver.clears, 1u);
   EXPECT_FALSE(i.zsbuf_invalidate);
   EXPECT_EQ(i.cbuf_invalidate, 1);
}

TEST_F(tc_renderpass, scissored_clear_after_invalidate)
{
   struct pipe_scissor_state scissor = {};
   scissor.maxx = scissor.maxy = 32;

   pipe->invalidate_resource(pipe, &zs.b);
   clear(PIPE_CLEAR_DEPTHSTENCIL, &scissor);

   const struct tc_renderpass_info i = info();
   ASSERT_EQ(driver.clears, 1u);
   EXPECT_FALSE(i.zsbuf_invalidate);
}
