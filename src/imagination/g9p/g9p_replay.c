/*
 * Copyright © 2026 OrchardLinux
 * SPDX-License-Identifier: MIT
 *
 * Compiles shaders captured with G9P_CAPTURE (g9p_capture_failure()) again, off the
 * device: g9p_replay FILE... prints each one's result and code size.
 */
#include <stdio.h>
#include <stdlib.h>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_serialize.h"
#include "util/blob.h"
#include "util/hash_table.h"
#include "util/ralloc.h"
#include "g9p_compile.h"

static bool
replay(const char *path)
{
   FILE *f = fopen(path, "rb");
   uint32_t head[2];
   struct g9p_capture_args args;
   uint64_t size;
   bool ok = false;

   memset(&args, 0, sizeof(args));
   if (!f || fread(head, sizeof(head), 1, f) != 1 || head[0] != G9P_CAPTURE_MAGIC ||
       (head[1] != sizeof(args) &&
        head[1] != sizeof(args) - (G9P_MAX_TARGETS - G9P_MAX_HW_TARGETS) * sizeof(args.targets[0])) ||
       fread(&args, head[1], 1, f) != 1 ||
       fread(&size, sizeof(size), 1, f) != 1) {
      fprintf(stderr, "%s: not a capture of this build\n", path);
      if (f)
         fclose(f);
      return false;
   }
   void *mem_ctx = ralloc_context(NULL);
   void *data = ralloc_size(mem_ctx, size);

   if (fread(data, size, 1, f) == 1) {
      struct blob_reader reader;
      struct g9p_shader out;

      blob_reader_init(&reader, data, size);
      nir_shader *nir = nir_deserialize(mem_ctx, g9p_nir_options(), &reader);

      if (getenv("G9P_REPLAY_NIR"))
         nir_print_shader(nir, stdout);
      switch (args.stage) {
      case MESA_SHADER_VERTEX:
         ok = g9p_compile_vertex(nir, args.attribs, args.frag_coord_slot, args.point_coord, &out,
                                 args.point_size, mem_ctx);
         break;
      case MESA_SHADER_FRAGMENT:
         ok = g9p_compile_fragment(nir, args.frag_coord_slot, args.has_blend ? &args.blend : NULL,
                                   args.has_coverage ? &args.coverage : NULL, args.targets, args.zs_attachment,
                                   &out, mem_ctx);
         break;
      default:
         ok = g9p_compile_compute(nir, &out, mem_ctx);
         break;
      }
      printf("%s: %s", path, ok ? "ok" : "REFUSED");
      if (ok)
         printf(", %u bytes, %u registers, code %08x", out.code_size, out.num_regs,
                _mesa_hash_data(out.code, out.code_size));
      printf("\n");
      /* G9P_REPLAY_ARGS: the pipeline state the capture carries and what the shader uses */
      if (getenv("G9P_REPLAY_ARGS") && args.stage == MESA_SHADER_FRAGMENT) {
         for (unsigned t = 0; t < G9P_MAX_TARGETS; t++)
            if (args.targets[t].present || args.targets[t].overflow)
               printf("  target %u: output %d int %d float %d keep %d mask %#x overflow %d\n", t,
                      args.targets[t].output, args.targets[t].integer, args.targets[t].is_float,
                      args.targets[t].keep, args.targets[t].write_mask, args.targets[t].overflow);
         printf("  blend %d coverage %d frag_coord_slot %d\n", args.has_blend, args.has_coverage,
                args.frag_coord_slot);
         if (ok)
            printf("  buffers %u textures %u varyings %u outputs %u fs_runs %u discard %d depth %d "
                   "derivs %d fbfetch %d native_blend %d frag_coord %d coverage %d\n",
                   out.num_buffers, out.num_textures, out.num_varyings, out.num_outputs,
                   out.num_fs_runs, out.uses_discard, out.writes_depth, out.uses_derivatives,
                   out.uses_fbfetch, out.native_blend, out.uses_frag_coord, out.writes_coverage);
      }
   }
   fclose(f);
   ralloc_free(mem_ctx);
   return ok;
}

int
main(int argc, char **argv)
{
   unsigned failed = 0;

   glsl_type_singleton_init_or_ref();
   for (int i = 1; i < argc; i++)
      failed += !replay(argv[i]);
   glsl_type_singleton_decref();
   return failed ? 1 : 0;
}
