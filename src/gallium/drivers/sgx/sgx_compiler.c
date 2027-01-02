/*
 * Copyright 2026 Project Cascadia
 * SPDX-License-Identifier: MIT
 *
 * NIR to USSE, fragment shaders (sgx_compiler.h; docs/research/p105-mesa.md,
 * M13c).  The first compiler is deliberately plain:
 *
 *  - every value is a scalar 32-bit word (NIR scalarised): an F32, or
 *    (M44) an integer -- the hardware's own, booleans 0 and ~0; until M44
 *    ints and bools were lowered to floats, as for the float-only GPUs;
 *  - the shader is one block: NIR unrolls loops and turns ifs into
 *    selects, and what it cannot flatten is not compiled;
 *  - values live in temporaries, one each, always the even (x) lane of a
 *    64-bit register, so no instruction ever has to line lanes up; the
 *    varyings stay where the PDS iterated them (input i in pa4i..pa4i+3,
 *    F32) and the uniforms where it loaded them (constant buffer word n in
 *    san), any lane, which the float instructions' swizzles reach;
 *  - a temporary is taken when a value is made and given back after its
 *    last use, in the order NIR has the instructions;
 *  - constants are loaded (LIMM) where they are used;
 *  - negation and absolute value fold into the operands that have them;
 *  - comparisons subtract and test the difference (a conditional move);
 *  - the colour is moved into four registers in a row and packed to 8 bits
 *    a channel into o0.
 *
 * Speed (F16 for mediump, two lanes an instruction, constants from the
 * hardware's table, sharing loaded constants) comes later -- but for one
 * kind of program, a colour of varyings and texels multiplied and added,
 * which is all F16, four lanes an instruction (M38, f16_colour()).
 */
#include "sgx_compiler.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/bitscan.h"
#include "compiler/nir/nir_format_convert.h"
#include "compiler/nir/nir_lower_blend.h"
#include "util/format/u_formats.h"
#include "util/half_float.h"
#include "util/hash_table.h"
#include "util/ralloc.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "util/u_memory.h"

#include "sgx_device.h"
#include "sgx_usse.h"

/* 32-bit words. A pixel must fit its primary attributes AND temporaries
 * in 64 words. See compile_fs() and pixel_word5(). */
#define MAX_TEMPS 64
#define MAX_UNITS 32

struct operand {
   unsigned id;         /* the value: its def's index * 4 + the component */
   bool neg, abs;
   bool is_const;
   float c;
   uint32_t u;          /* (M44) a constant's bits: an integer's, or c's */
};

/* temporaries made for one instruction, given back after it */
struct scratch {
   unsigned reg[12];
   unsigned n;
};

/* a loop's span: its first instruction's index, its end marker's */
struct loop_span {
   int start, end;
};

/* (M47) the components of a vector a dot product reads, made in registers
 * in a row from an even one (VDP's src1 as it is, or one V32NMAD loading it
 * into an internal register): the first, -1 until one is made; the
 * components that are values (bit k: component k) */
struct vgroup {
   int base;
   unsigned n, mask;
};

/* (M47) an internal register (i0..i2) as a vertex program's: the values
 * its lanes hold (copies: the values stay where they are too), the
 * instruction that wrote it and the last that read it */
struct ireg {
   bool valid;
   unsigned n;
   struct operand lane[4];
   unsigned from, last;
};

struct comp {
   struct sgx_fs *fs;                   /* a fragment shader's, or */
   struct sgx_vs *vs;                   /* a vertex shader's */
   struct util_dynarray code;           /* uint64_t */
   struct usse_reg *loc;                /* where each value is */
   bool *owned;                         /* loc is a temporary of its own (any lane) */
   unsigned nvalues;                    /* of loc, owned, last_use */
   unsigned spare;                      /* (M47) an id of no value's, for a temporary */
   int *last_use;                       /* the last instruction that reads it */
   bool used[MAX_TEMPS];
   unsigned top;                        /* temporaries used: highest + 1 */
   int input_of_slot[VARYING_SLOT_MAX];
   unsigned ninputs, nuniforms;
   /* the uniform words the shader reads (M32): in sa when they fit with
    * the rest -- otherwise words 0..sa_uniforms in sa, and all of them in
    * memory, read by VLDST from the address (less 4) in sa word ubuf_sa */
   unsigned uwords, sa_uniforms, ubuf_sa;
   /* (M43) the uniform buffers read (bit k for buffer k), each one's
    * address less 4 in sa word ubo_sa[k] */
   uint16_t ubo_mask;
   unsigned ubo_sa[SGX_FRAME_MAX_UBOS];
   bool ubuf;
   /* a fragment program whose branches go alike for every pixel (M33):
    * the pixels run together, the branches all of theirs -- or one with
    * some that do not, its pixels each on its own (M20's way) */
   bool divergent;
   bool derivatives;                    /* DSX or DSY in it */
   /* (M34) the colour's four registers, from the start: the values the
    * colour is made of are made there (colour_id: their operands' ids,
    * -1 none), not moved there at the end */
   int out_base;
   int colour_id[4];
   int slot_of_unit[MAX_UNITS];         /* a texture unit's state words, by slot */
   unsigned nsamplers, sampler_sa;
   bool smp;                            /* an SMP in the program */
   /* (M35) the lookups the PDS makes before the program runs -- a 2D
    * texture at a varying's x and y, nothing else -- their varyings, and
    * the varyings only they read (not iterated into the registers) */
   const nir_tex_instr *fetch[SGX_FRAME_MAX_FETCH];
   unsigned fetch_slot[SGX_FRAME_MAX_FETCH];
   unsigned nfetch;
   bool fetch_only[VARYING_SLOT_MAX];
   /* (M39) lookups lower_fetch_coords() gave a varying's x and y as they
    * are, the vertex side doing the rest: each one's SGX_FIX_*; and each
    * lookup's of the PDS (fetch[k]'s) */
   const nir_tex_instr *fixed[SGX_FRAME_MAX_FETCH];
   uint8_t fixed_fix[SGX_FRAME_MAX_FETCH];
   unsigned nfixed;
   uint8_t fetch_fix[SGX_FRAME_MAX_FETCH];
   const uint8_t *vary_fix;             /* a vertex shader's: each varying's SGX_FIX_* */
   /* (M37) the flat-shaded varyings (st's nir_lower_flatshade: GL's
    * glShadeModel(GL_FLAT) colours): the TA's colours, two at most, each
    * iterated into one register after the inputs, its bytes as o0's --
    * colour_of_slot[] their index, -1 not one */
   bool flat[VARYING_SLOT_MAX];
   int colour_of_slot[VARYING_SLOT_MAX];
   unsigned colour_slot[2], ncolours;
   /* a rectangle texture's 1 / width, 1 / height, two words a texture
    * after their state words (nir_lower_tex's lower_rect: GL's rectangle
    * textures are 2D ones to the sampler) -- -1 none */
   int scale_sa;
   bool scales;
   /* (M44) the textures' sizes, SGX_FS_SIZE_WORDS a texture after the
    * scales (sgx_fs.size_sa): textureSize, texelFetch -- -1 none */
   int size_sa;
   bool sizes;
   int blend_sa;                        /* the blend colour's words, -1 none */
   /* (M46) the program's constants, in sa after the rest, two words each
    * from an even word: an F32's (its bits, 0: lane x), or four F16 (the F16
    * path's) -- the driver's to write per draw */
   uint32_t kconst[2 * SGX_FS_MAX_KCONST];
   unsigned nkconst, kconst_sa;
   /* (M46) the pool's pairs the draw works out (bit k: pair k is one) */
   struct sgx_fs_derived derived[SGX_FS_MAX_DERIVED];
   unsigned nderived;
   uint32_t kconst_derived;
   /* GL's blending by a SOP2 on the colour packed to bytes and the tile's
    * (o0): src1 the colour unless swapped (M25) */
   bool sop2, sop2_swap;
   struct usse_sop2 sop2_factors;
   /* (M46) GL's constant factors with it: the colour times the packed
    * blend colour (sa blend_sa) before the blending, the tile's colour, or
    * the result's alpha after it -- a SOP2 each (sop2_plan) */
   bool sop2_pre_src, sop2_pre_dst, sop2_post;
   struct usse_sop2 sop2_src_f, sop2_dst_f, sop2_post_f;
   bool f16;                            /* the whole program F16's (M38: f16_colour) */
   bool f16_v2;                         /* f16_colour()'s second way trying */
   /* (M46) an F16 program's lookups at coordinates it works out: their
    * varyings iterated as F32 (input i: bit i), each input's first primary
    * attribute then, the PDS's texels' first, and where the instructions
    * that write the output start (the sampler's 2x2 blocks: skipinv) */
   uint8_t in_f32;
   uint8_t smp_norm;                    /* (M46) slots whose state says F16, 0..1 */
   unsigned in_pa[SGX_FRAME_MAX_VARYINGS], fetch_pa;
   unsigned f16_out_at;
   int logicop;                         /* GL's logic op (pipe_logicop), -1 none (M37) */
   struct operand colour[4];
   bool have_colour[4];
   int kill;                            /* the temporary that is not 0 for a pixel discarded, or -1 */
   bool kills;                          /* the shader discards (scan) */
   /* control flow (M20): the ifs and loops around the instruction, each
    * SSA def's instruction, each loop's span (its first instruction, its
    * end marker), the loops a walk is in, whether the code branches */
   int depth;
   int *def_at;
   struct util_dynarray loops;          /* struct loop_span */
   unsigned nloops;
   struct loop_span active[16];
   unsigned nactive;
   bool branches;
   bool front_when_set;                 /* gl_FrontFacing: the facing bit set is the front */
   /* a vertex shader's outputs: 0 the position, 1 + k varying k of the
    * layout (varying_slot[k]) -- which are written, and the position's
    * values (the varyings go to their registers as they are stored); the
    * attributes it reads */
   const unsigned *varying_slot;
   unsigned nvaryings, nattrs;
   unsigned pa_base;                    /* a vertex program's temporaries: pa from here */
   const uint8_t *attr;                 /* how each attribute comes (M26) */
   struct operand vout[1 + SGX_FRAME_MAX_VARYINGS][4];
   bool have_vout[1 + SGX_FRAME_MAX_VARYINGS][4];
   /* (M46) a value made straight into a varying's output register (its
    * number + 1; 0: a temporary): plan_vs_outputs() */
   unsigned *vs_out;
   char *why;
   unsigned why_size;
   bool failed;
   unsigned instance_attr;              /* VS instance ID, after the application's */
   bool pack_lanes;                     /* scalar F32 and phi copies in either lane */
   bool sink_alu;                       /* last chance after local moves */
   bool move_fetches;                   /* pressure retry: shorten texel lifetimes */
   bool keep_order;                     /* NIR's order, not nir_opt_move's (M36) */
   /* (M44) the shader and NIR's range analysis of it: an integer known
    * small enough for one instruction (a product, a shift) */
   nir_shader *nir;
   struct hash_table *range;
   /* (M47) a vertex program's vector instructions (VDP) on the internal
    * registers: what each holds, and the spans of code (pairs of indices,
    * from and the last read) over which one held a value read later --
    * nosched on each instruction of a span, the registers being the
    * pipe's */
   bool vec;
   struct ireg ireg[USSE_NINTERNAL];
   struct util_dynarray ispans;
   /* (M47) the vectors made in a row (plan_groups()): each value's group *
    * 4 + its component, -1 none */
   struct vgroup *vgroups;
   unsigned nvgroups;
   int *group_of;
   /* (M47) defs another instruction made already (a comparison of the
    * other lane, compare_mask()): skipped, by def index */
   bool *premade;
};

static void
fail(struct comp *c, const char *fmt, ...)
{
   va_list ap;

   if (c->failed)
      return;
   va_start(ap, fmt);
   vsnprintf(c->why, c->why_size, fmt, ap);
   va_end(ap);
   c->failed = true;
}

static void
emit(struct comp *c, uint64_t w)
{
   util_dynarray_append(&c->code, w);
}

static unsigned here(struct comp *c);

/* n free temporaries in a row, the first a multiple of align */
static unsigned
block(struct comp *c, unsigned n, unsigned align)
{
   for (unsigned r = 0; r + n <= MAX_TEMPS; r += align) {
      unsigned i;

      for (i = 0; i < n && !c->used[r + i]; i++)
         ;
      if (i < n)
         continue;
      for (i = 0; i < n; i++)
         c->used[r + i] = true;
      c->top = MAX2(c->top, r + n);
      return r;
   }
   fail(c, "more values live at once than %u temporaries hold", MAX_TEMPS);
   return 0;
}

/* block()'s, -1 when there is no room (and the compile goes on) */
static int
block_try(struct comp *c, unsigned n, unsigned align)
{
   for (unsigned r = 0; r + n <= MAX_TEMPS; r += align) {
      unsigned i;

      for (i = 0; i < n && !c->used[r + i]; i++)
         ;
      if (i < n)
         continue;
      for (i = 0; i < n; i++)
         c->used[r + i] = true;
      c->top = MAX2(c->top, r + n);
      return r;
   }
   return -1;
}

static unsigned
take(struct comp *c)            /* an even temporary */
{
   return block(c, 1, 2);
}

static void
give_back(struct comp *c, unsigned r)
{
   c->used[r] = false;
}

/* temporary r as a register: a vertex program's are primary attributes
 * after the vertex's (iOS's vertex programs use them as scratch too, the
 * corpus's x03: the fetch's register count covers them) */
static struct usse_reg
treg(struct comp *c, unsigned r)
{
   return c->vs ? usse_reg(USSE_PA, c->pa_base + r) : usse_reg(USSE_TEMP, r);
}

static unsigned
scratch_take(struct comp *c, struct scratch *s)
{
   unsigned r = take(c);

   assert(s->n < ARRAY_SIZE(s->reg));
   s->reg[s->n++] = r;
   return r;
}

static void
scratch_give_back(struct comp *c, struct scratch *s)
{
   for (unsigned i = 0; i < s->n; i++)
      give_back(c, s->reg[i]);
   s->n = 0;
}

static uint32_t
f32_bits(float f)
{
   uint32_t u;

   memcpy(&u, &f, 4);
   return u;
}

/* a constant's bits in a temporary made for this instruction */
static struct usse_reg
constant_bits(struct comp *c, struct scratch *s, uint32_t u)
{
   struct usse_reg r = treg(c, scratch_take(c, s));

   emit(c, usse_limm(r, u));
   return r;
}

static struct usse_reg
constant(struct comp *c, struct scratch *s, float f)
{
   return constant_bits(c, s, f32_bits(f));
}

/* (M46) a constant from the program's pool in sa (plan_constants()), for an
 * operand slot that reads sa; else made in a temporary as above */
static struct usse_reg
constant_sa(struct comp *c, struct scratch *s, uint32_t u)
{
   for (unsigned k = 0; k < c->nkconst; k++)
      if (c->kconst[2 * k] == u && !c->kconst[2 * k + 1])
         return usse_reg(USSE_SA, c->kconst_sa + 2 * k);
   return constant_bits(c, s, u);
}

/* The value a source reads, through moves, vectors, negation and absolute
 * value (outermost first: an fabs keeps an outer negation, an fneg under an
 * fabs does nothing). */
static struct operand
resolve(nir_scalar s)
{
   struct operand o = { 0 };

   for (;;) {
      s = nir_scalar_chase_movs(s);
      if (!nir_scalar_is_alu(s))
         break;
      if (nir_scalar_alu_op(s) == nir_op_fneg) {
         if (!o.abs)
            o.neg = !o.neg;
      } else if (nir_scalar_alu_op(s) == nir_op_fabs) {
         o.abs = true;
      } else {
         break;
      }
      s = nir_scalar_chase_alu_src(s, 0);
   }
   o.id = s.def->index * 4 + s.comp;
   if (nir_scalar_is_const(s)) {
      /* (M44) the bits as they are -- an integer's, or a float's with the
       * float modifiers applied to its sign bit */
      uint32_t u = (uint32_t)nir_scalar_as_uint(s);

      o.is_const = true;
      u = o.abs ? u & 0x7fffffffu : u;
      u = o.neg ? u ^ 0x80000000u : u;
      o.u = u;
      memcpy(&o.c, &u, 4);
      o.neg = o.abs = false;
   }
   return o;
}

static struct operand
alu_operand(nir_alu_instr *alu, unsigned i)
{
   return resolve(nir_get_scalar(alu->src[i].src.ssa, alu->src[i].swizzle[0]));
}

/* (M46) a float constant V32NMAD's src1 swizzle makes -- 0, 1, 2, 0.5,
 * either sign (the sign src1's negation): no LIMM for it */
static bool
k_code(uint32_t u, unsigned *code, bool *neg)
{
   *neg = u >> 31;
   switch (u & 0x7fffffffu) {
   case 0x00000000: *code = USSE_K_0; return true;
   case 0x3f800000: *code = USSE_K_1; return true;
   case 0x40000000: *code = USSE_K_2; return true;
   case 0x3f000000: *code = USSE_K_HALF; return true;
   default: return false;
   }
}

/* operand slots: what each takes without a move first */
enum {
   TAKES_NEG = 1 << 0,
   TAKES_ABS = 1 << 1,
   TAKES_LANE_Y = 1 << 2,
   TAKES_SA = 1 << 3,
   TAKES_ALL = TAKES_NEG | TAKES_ABS | TAKES_LANE_Y | TAKES_SA,
};

/* d = r with its modifiers applied, times one: (+-1) * |r| -- the one
 * src1's swizzle constant, carrying r's negation (src2 takes none) */
static uint64_t
times_one(struct comp *c, struct usse_reg d, struct usse_reg r, struct scratch *s)
{
   struct usse_reg one = r, x = r;
   unsigned code;
   bool neg;

   if (!k_code(f32_bits(1.0f), &code, &neg))
      return usse_fop(USSE_NMAD_MUL, d, r, constant(c, s, 1.0f));
   one.abs = false;
   x.neg = false;
   return usse_fop_sw(USSE_NMAD_MUL, d, one, USSE_SW_CONST(code), x);
}

/* The register for an operand in a slot that takes what `takes` says: the
 * value where it is, or a temporary made for this instruction. */
static struct usse_reg
get(struct comp *c, struct operand o, unsigned takes, struct scratch *s)
{
   struct usse_reg r, t;

   if (o.is_const)
      return takes & TAKES_SA ? constant_sa(c, s, o.u) : constant_bits(c, s, o.u);
   r = c->loc[o.id];
   r.neg = o.neg;
   r.abs = o.abs;
   if ((r.neg && !(takes & TAKES_NEG)) || (r.abs && !(takes & TAKES_ABS)) ||
       ((r.num & 1) && !(takes & TAKES_LANE_Y)) ||
       (r.bank == USSE_SA && !(takes & TAKES_SA))) {
      t = treg(c, scratch_take(c, s));
      if (r.neg || r.abs)        /* the modifiers applied: times one */
         emit(c, times_one(c, t, r, s));
      else
         emit(c, usse_fmov(t, r));
      return t;
   }
   return r;
}

/* (M47) a value of a vector made in a row (plan_groups()): its register in
 * its group's -- taken at the group's first value, the components that
 * are not values given back -- false when it is none's (or there is no
 * room for the group) */
static bool
vgroup_member(struct comp *c, unsigned id, unsigned *r)
{
   struct vgroup *g;
   unsigned k;

   if (!c->group_of || c->group_of[id] < 0)
      return false;
   g = &c->vgroups[c->group_of[id] / 4];
   k = c->group_of[id] % 4;
   if (g->base == -1) {
      g->base = block_try(c, g->n, 2);
      if (g->base < 0) {
         g->base = -2;
         return false;
      }
      for (unsigned i = 0; i < g->n; i++)
         if (!(g->mask & 1u << i))
            give_back(c, g->base + i);
   }
   if (g->base < 0)
      return false;
   *r = g->base + k;
   c->loc[id] = treg(c, *r);
   c->owned[id] = true;
   if (c->last_use[id] < 0) {
      give_back(c, *r);
      c->owned[id] = false;
   }
   return true;
}

/* the value an instruction makes, in a temporary of its own */
static struct usse_reg
define_aligned(struct comp *c, nir_def *def, unsigned alignment)
{
   unsigned id = def->index * 4, r;

   for (unsigned i = 0; i < 4; i++)
      if (c->colour_id[i] == (int)id) {
         /* (the colour's registers taken at its first value: from the
          * start they held four the program wanted -- 67 a pixel) */
         if (c->out_base == -1 && (c->out_base = block_try(c, 4, 2)) < 0)
            c->out_base = -2;
         if (c->out_base < 0)
            break;
         c->loc[id] = treg(c, c->out_base + i);
         c->owned[id] = false;
         return c->loc[id];
      }
   if (c->vs_out && c->vs_out[id]) {
      c->loc[id] = usse_reg(USSE_OUTPUT, c->vs_out[id] - 1);
      c->owned[id] = false;
      return c->loc[id];
   }
   if (vgroup_member(c, id, &r))
      return c->loc[id];
   r = block(c, 1, alignment);

   c->loc[id] = treg(c, r);
   c->owned[id] = true;
   if (c->last_use[id] < 0) {    /* never read */
      give_back(c, r);
      c->owned[id] = false;
   }
   return c->loc[id];
}

static struct usse_reg
define(struct comp *c, nir_def *def)
{
   return define_aligned(c, def, 2);
}

/* V32NMAD selects x/y with a destination mask (as for colour_id),
 * and get() copies y to x for users without a lane selector. Keep the
 * aligned allocation for scratch, conditional moves and other opcodes. */
static struct usse_reg
define_nmad(struct comp *c, nir_def *def)
{
   return define_aligned(c, def, c->pack_lanes ? 1 : 2);
}

/* (M44) the same for a 32-bit word an integer instruction makes (VBW,
 * I32MAD2, VMOV's INT32 moves, LIMM): any temporary, odd ones too -- a
 * float instruction that wants lane x moves it first (get()).  atan's
 * copysign, bits, took 67 registers a pixel in even ones alone (dEQP's
 * atan2.*_vec4_fragment) */
static struct usse_reg
define_word(struct comp *c, nir_def *def)
{
   unsigned id = def->index * 4, r;

   if (vgroup_member(c, id, &r))
      return c->loc[id];
   r = block(c, 1, 1);

   c->loc[id] = treg(c, r);
   c->owned[id] = true;
   if (c->last_use[id] < 0) {
      give_back(c, r);
      c->owned[id] = false;
   }
   return c->loc[id];
}

/* d = op(a, b) into def's register -- or, def NULL, into dest */
static void
binary_ops(struct comp *c, enum usse_nmad_op op, struct operand a, struct operand b,
           nir_def *def, struct usse_reg dest, struct scratch *s)
{
   struct operand t;
   struct usse_reg ra, rb;
   unsigned code;
   bool kneg;

   /* (M46) a constant 0, 1, 2 or 0.5 in src1's swizzle (all four commute),
    * the other in src2 -- which takes no negation: a product's goes onto
    * the constant */
   if (a.is_const && !b.is_const) {
      t = a;
      a = b;
      b = t;
   }
   if (b.is_const && !a.is_const && k_code(b.u, &code, &kneg) &&
       (!a.neg || op == USSE_NMAD_MUL)) {
      struct usse_reg k;

      if (a.neg) {
         a.neg = false;
         kneg = !kneg;
      }
      ra = get(c, a, TAKES_ALL & ~TAKES_NEG, s);
      k = ra;
      k.neg = kneg;
      k.abs = false;
      emit(c, usse_fop_sw(op, def ? define_nmad(c, def) : dest, k, USSE_SW_CONST(code), ra));
      return;
   }

   /* the second source takes no negation: swap (all four commute), and
    * a product of two negations is the product */
   if (b.neg && !a.neg) {
      t = a;
      a = b;
      b = t;
   }
   if (op == USSE_NMAD_MUL && a.neg && b.neg)
      a.neg = b.neg = false;
   ra = get(c, a, TAKES_ALL, s);
   rb = get(c, b, TAKES_ALL & ~TAKES_NEG, s);
   emit(c, usse_fop(op, def ? define_nmad(c, def) : dest, ra, rb));
}

static void
binary(struct comp *c, enum usse_nmad_op op, nir_alu_instr *alu, struct scratch *s)
{
   binary_ops(c, op, alu_operand(alu, 0), alu_operand(alu, 1), &alu->def, usse_reg(USSE_TEMP, 0),
              s);
}

/* (M46) ffma (a vertex shader's: sgx_screen.c fuses them there): FMAD,
 * d = src0 * src1 + src2 -- src0 a temporary or a primary attribute
 * without negation (a product's sign goes onto src1), src1 and src2
 * anything with their modifiers, each its own lane */
static void
fma_ops(struct comp *c, struct operand a, struct operand b, struct operand x, nir_def *def,
        struct usse_reg dest, struct scratch *s)
{
   struct operand t;
   struct usse_reg r0, r1, r2;

   /* src0: one in a register that is not sa */
   if (a.is_const || c->loc[a.id].bank == USSE_SA) {
      t = a;
      a = b;
      b = t;
   }
   if (a.neg) {
      a.neg = false;
      if (b.is_const) {
         b.u ^= 0x80000000u;
         memcpy(&b.c, &b.u, 4);
      } else {
         b.neg = !b.neg;
      }
   }
   r0 = get(c, a, TAKES_ABS | TAKES_LANE_Y, s);
   r1 = get(c, b, TAKES_ALL, s);
   r2 = get(c, x, TAKES_ALL, s);
   emit(c, usse_fmad(def ? define(c, def) : dest, r0, r1, r2));
}

static void
fma_(struct comp *c, nir_alu_instr *alu, struct scratch *s)
{
   fma_ops(c, alu_operand(alu, 0), alu_operand(alu, 1), alu_operand(alu, 2), &alu->def,
           usse_reg(USSE_TEMP, 0), s);
}

/* ---- vector instructions (M47) ---------------------------------------------
 *
 * A vertex program's dot products (NIR's fdot2..4 and fdph, which the
 * scalar lowering leaves whole in a vertex shader) as VDPs: dot(src1, i<k>),
 * one instruction -- src1 four registers in a row (a uniform's, an
 * attribute's) through a swizzle of its own, the other vector in one of the
 * three internal registers.  That one is loaded there (V32NMAD's add of 0
 * to four lanes at once) and kept: the next dot product of it -- a vector
 * times a matrix is three or four -- reads it where it is.  The internal
 * registers are the pipe's, not the task's: another task's program writes
 * them between two of ours unless every instruction from the write to the
 * last read has its nosched flag (usse_nosched(), set over each span when
 * the code is made). */

/* (M47) the dot products a vertex shader keeps whole (vec_filter()) */
static bool
is_dot(nir_op op)
{
   return op == nir_op_fdot2 || op == nir_op_fdot3 || op == nir_op_fdot4 || op == nir_op_fdph;
}

static bool
same_operand(const struct operand *a, const struct operand *b)
{
   if (a->is_const || b->is_const)
      return a->is_const && b->is_const && a->u == b->u;
   return a->id == b->id && a->neg == b->neg && a->abs == b->abs;
}

/* a constant as a channel of src1's swizzle (0, 1, 2, 0.5) */
static bool
k_channel(const struct operand *o, unsigned *code)
{
   bool neg;

   return o->is_const && k_code(o->u, code, &neg) && !neg;
}

/* the n operands as src1 of a VDP or a V32NMAD: their registers four in a
 * row from an even one (the swizzle's x y z w), the constants 0, 1, 2 and
 * 0.5 the swizzle's own, the same modifiers on all -- the first register
 * (its modifiers) and the swizzle; false when they are not that */
static bool
src1_group(struct comp *c, const struct operand *o, unsigned n, struct usse_reg *base,
           unsigned *sw)
{
   int lo = -1, bank = -1;
   bool neg = false, abs = false, any = false;
   unsigned code;

   for (unsigned k = 0; k < n; k++) {
      struct usse_reg r;

      if (o[k].is_const)
         continue;
      r = c->loc[o[k].id];
      if (r.bank != USSE_TEMP && r.bank != USSE_PA && r.bank != USSE_SA &&
          r.bank != USSE_OUTPUT)
         return false;
      if (any && (r.bank != bank || o[k].neg != neg || o[k].abs != abs))
         return false;
      bank = r.bank;
      neg = o[k].neg;
      abs = o[k].abs;
      any = true;
      lo = lo < 0 ? r.num & ~1 : MIN2(lo, r.num & ~1);
   }
   *sw = 0;
   for (unsigned k = 0; k < 4; k++) {
      unsigned ch = USSE_K_0;

      if (k < n && o[k].is_const) {
         /* (a negated vector negates its constants too: 0 only) */
         if (!k_channel(&o[k], &code) || (neg && o[k].u))
            return false;
         ch = code;
      } else if (k < n) {
         unsigned d = c->loc[o[k].id].num - lo;

         if (d > 3)
            return false;
         ch = d;
      }
      *sw |= ch << 3 * k;
   }
   *base = any ? usse_reg(bank, lo) : usse_reg(USSE_TEMP, 0);
   base->neg = neg;
   base->abs = abs;
   return true;
}

static void
ireg_close(struct comp *c, unsigned k)
{
   struct ireg *r = &c->ireg[k];

   if (r->valid && r->last > r->from) {
      util_dynarray_append(&c->ispans, r->from);
      util_dynarray_append(&c->ispans, r->last);
   }
   r->valid = false;
}

/* every internal register forgotten: before a wait (WDF), which lets the
 * pipe run other tasks whatever the flags say */
static void
ireg_barrier(struct comp *c)
{
   for (unsigned k = 0; k < USSE_NINTERNAL; k++)
      ireg_close(c, k);
}

/* the internal register that holds o[k] in lane k for each k of mask, -1
 * none */
static int
ireg_find(struct comp *c, const struct operand *o, unsigned mask)
{
   for (unsigned k = 0; k < USSE_NINTERNAL; k++) {
      unsigned l;

      if (!c->ireg[k].valid)
         continue;
      for (l = 0; l < 4; l++)
         if ((mask & 1u << l) &&
             (l >= c->ireg[k].n || !same_operand(&c->ireg[k].lane[l], &o[l])))
            break;
      if (l == 4)
         return k;
   }
   return -1;
}

/* o[0..n-1] into an internal register's lanes: the one free, or the one
 * read longest ago -- by one V32NMAD when they are four registers in a row
 * (or constants of the swizzle's), else a lane at a time */
static unsigned
ireg_load(struct comp *c, const struct operand *o, unsigned n, struct scratch *s)
{
   unsigned k = 0, sw;
   struct usse_reg base;

   for (unsigned i = 1; i < USSE_NINTERNAL; i++)
      if (c->ireg[k].valid && (!c->ireg[i].valid || c->ireg[i].last < c->ireg[k].last))
         k = i;
   ireg_close(c, k);
   c->ireg[k].from = here(c);
   if (src1_group(c, o, n, &base, &sw)) {
      emit(c, usse_fop_ex(USSE_NMAD_ADD, usse_ireg(k, 0), (1u << n) - 1, base, sw, USSE_ZERO,
                          USSE_SW2_X));
   } else {
      for (unsigned l = 0; l < n; l++) {
         struct usse_reg r;
         unsigned code;

         if (k_channel(&o[l], &code)) {
            emit(c, usse_fop_ex(USSE_NMAD_ADD, usse_ireg(k, l), 1u << l, usse_reg(USSE_TEMP, 0),
                                USSE_SW_CONST(code), USSE_ZERO, USSE_SW2_X));
            continue;
         }
         r = get(c, o[l], TAKES_ALL, s);
         emit(c, usse_fop_ex(USSE_NMAD_ADD, usse_ireg(k, l), 1u << l, r,
                             (r.bank == USSE_SPECIAL ? 0 : r.num & 1) * 0x249, USSE_ZERO,
                             USSE_SW2_X));
      }
   }
   c->ireg[k].valid = true;
   c->ireg[k].n = n;
   memcpy(c->ireg[k].lane, o, n * sizeof(*o));
   c->ireg[k].last = c->ireg[k].from;
   return k;
}

/* the dot product of a[] and b[] (n components) as instructions of one
 * lane: a product, products added to it (FMAD) -- where VDP cannot take
 * them, or the program does not use the internal registers */
static void
dot_scalar(struct comp *c, const struct operand *a, const struct operand *b, unsigned n,
           nir_def *def, struct scratch *s)
{
   int terms[4], nt = 0;
   struct usse_reg acc = usse_reg(USSE_TEMP, 0);

   for (unsigned k = 0; k < n; k++)
      if (!(a[k].is_const && !(a[k].u & 0x7fffffffu)) && !(b[k].is_const && !(b[k].u & 0x7fffffffu)))
         terms[nt++] = k;
   if (!nt) {
      emit(c, usse_limm(define(c, def), 0));
      return;
   }
   for (int i = 0; i < nt; i++) {
      unsigned k = terms[i];
      bool last = i == nt - 1;
      struct usse_reg d = last ? usse_reg(USSE_TEMP, 0) : treg(c, scratch_take(c, s));
      struct operand x;

      if (!i) {
         binary_ops(c, USSE_NMAD_MUL, a[k], b[k], last ? def : NULL, d, s);
      } else {
         x = (struct operand){ 0 };
         /* (the sum so far: a temporary of this instruction's -- an
          * operand of its own, through loc's spare entry) */
         x.id = c->spare;
         c->loc[x.id] = acc;
         fma_ops(c, a[k], b[k], x, last ? def : NULL, d, s);
      }
      acc = d;
   }
}

static void
dot_product(struct comp *c, nir_alu_instr *alu, struct scratch *s)
{
   struct operand a[4], b[4], one = { .is_const = true, .c = 1.0f, .u = 0x3f800000u };
   struct operand zero = { .is_const = true };
   unsigned n = nir_ssa_alu_instr_src_components(alu, 1), sw = 0, swg0 = USSE_SW2_XYZW, mask;
   struct usse_reg base = usse_reg(USSE_TEMP, 0);
   const struct operand *g;
   bool dp4;
   int k = -1;

   for (unsigned i = 0; i < n; i++) {
      a[i] = i < nir_ssa_alu_instr_src_components(alu, 0) ?
             resolve(nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[i])) : one;
      b[i] = resolve(nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[i]));
   }
   /* (fdph: a's w the 1 above, dot(a.xyz, b.xyz) + b.w) */
   if (!c->vec) {
      dot_scalar(c, a, b, n, &alu->def, s);
      return;
   }
   if (n == 2) {
      a[2] = b[2] = zero;
      n = 3;
   }
   dp4 = n == 4;
   /* gpi0: a vector an internal register holds already (a's with w 1 by
    * the swizzle xyz1), the other src1; or the one not in sa loaded, the
    * uniform the swizzle's (a vector times the columns of a matrix) */
   mask = (1u << n) - 1;
   g = NULL;
   if ((k = ireg_find(c, a, mask)) >= 0 && src1_group(c, b, n, &base, &sw)) {
      g = a;
   } else if (dp4 && same_operand(&a[3], &one) && (k = ireg_find(c, a, 7)) >= 0 &&
              src1_group(c, b, n, &base, &sw)) {
      g = a;
      swg0 = USSE_SWG_XYZ1;
   } else if ((k = ireg_find(c, b, mask)) >= 0 && src1_group(c, a, n, &base, &sw)) {
      g = b;
   } else {
      bool a_sa = true;

      for (unsigned i = 0; i < n; i++)
         a_sa &= a[i].is_const || c->loc[a[i].id].bank == USSE_SA;
      if (!a_sa && src1_group(c, b, n, &base, &sw))
         g = a;
      else if (src1_group(c, a, n, &base, &sw))
         g = b;
      else if (src1_group(c, b, n, &base, &sw))
         g = a;
      if (!g) {
         dot_scalar(c, a, b, n, &alu->def, s);
         return;
      }
      /* (w 1 from the swizzle: three lanes loaded, which the next vector
       * with that w finds too) */
      if (dp4 && same_operand(&g[3], &one)) {
         k = ireg_load(c, g, 3, s);
         swg0 = USSE_SWG_XYZ1;
      } else {
         k = ireg_load(c, g, n, s);
      }
   }
   c->ireg[k].last = here(c);
   {
      struct usse_reg d = define(c, &alu->def);

      emit(c, usse_vdp(d, 1u << (d.bank == USSE_INTERNAL ? d.num & 3 : d.num & 1), dp4, base, sw,
                       k, swg0));
   }
}

static void fsat_ops(struct comp *c, struct operand o, nir_def *def, struct usse_reg dest,
                     struct scratch *s);

/* (M47) a vertex shader's vector arithmetic -- fadd, fmul, fmin, fmax, ffma
 * and fsat of two to four components, which the scalar lowering leaves
 * whole there (vec_filter()) -- two lanes an instruction (V32NMAD, VMAD2
 * with a mask of x and y): the components made in registers in a row from
 * an even one (or the output registers they are bound for), an instruction
 * a pair, where each operand's half is a pair of registers in order or one
 * value for both lanes (a uniform's, an attribute's, a vector made so, a
 * scalar); else a lane at a time, as the scalar code */
static bool
is_vec_op(nir_op op)
{
   return op == nir_op_fadd || op == nir_op_fmul || op == nir_op_fmin || op == nir_op_fmax ||
          op == nir_op_ffma || op == nir_op_fsat;
}

static struct usse_reg
op_reg(struct comp *c, const struct operand *o)
{
   struct usse_reg r = c->loc[o->id];

   r.neg = o->neg;
   r.abs = o->abs;
   return r;
}

/* whether two lanes' operand o[0], o[1] can be read as a pair by a source
 * of a table's swizzle (V32NMAD's src2: VEC4_STD; VMAD2's three: each has
 * xxxx yyyy zzzz wwww at 0..3, xyzw at 4): one value for both (a register's
 * lane broadcast, a constant), or two registers in order from an even one.
 * Negation: src0's and src2's take none -- neg_ok; sa: sa_ok */
static bool
pair_ok(struct comp *c, const struct operand *o, bool neg_ok, bool sa_ok)
{
   struct usse_reg a, b;

   if (same_operand(&o[0], &o[1])) {
      if (o[0].is_const)
         return true;
      a = op_reg(c, &o[0]);
      return (neg_ok || !a.neg) && (sa_ok || a.bank != USSE_SA) &&
             (a.bank == USSE_TEMP || a.bank == USSE_PA || a.bank == USSE_SA ||
              a.bank == USSE_OUTPUT || a.bank == USSE_INTERNAL);
   }
   if (o[0].is_const || o[1].is_const || o[0].neg != o[1].neg || o[0].abs != o[1].abs)
      return false;
   a = op_reg(c, &o[0]);
   b = op_reg(c, &o[1]);
   return (neg_ok || !a.neg) && (sa_ok || a.bank != USSE_SA) && a.bank == b.bank &&
          (a.bank == USSE_TEMP || a.bank == USSE_PA || a.bank == USSE_SA ||
           a.bank == USSE_OUTPUT) && !(a.num & 1) && b.num == a.num + 1;
}

/* pair_ok()'s register and swizzle (a constant made in a temporary) */
static struct usse_reg
pair_get(struct comp *c, const struct operand *o, bool sa_ok, struct scratch *s, unsigned *sw)
{
   struct usse_reg r;

   if (same_operand(&o[0], &o[1])) {
      r = o[0].is_const ? (sa_ok ? constant_sa(c, s, o[0].u) : constant_bits(c, s, o[0].u)) :
                          op_reg(c, &o[0]);
      *sw = r.bank == USSE_INTERNAL ? r.num & 3 : r.num & 1;
      return r;
   }
   *sw = 4;
   return op_reg(c, &o[0]);
}

/* o's negation moved: the constants' signs, the values' modifiers */
static void
negate2(struct operand *o)
{
   for (unsigned l = 0; l < 2; l++) {
      if (o[l].is_const) {
         o[l].u ^= 0x80000000u;
         memcpy(&o[l].c, &o[l].u, 4);
      } else {
         o[l].neg = !o[l].neg;
      }
   }
}

/* d.xy = op(x, y), two lanes: one operand through src1's swizzle (any four
 * registers in a row, constants), the other src2 as a pair */
static bool
binary2(struct comp *c, enum usse_nmad_op op, struct usse_reg d, const struct operand *x,
        const struct operand *y, struct scratch *s)
{
   for (int swap = 0; swap < 2; swap++) {
      struct operand p[2] = { swap ? y[0] : x[0], swap ? y[1] : x[1] };
      struct operand q[2] = { swap ? x[0] : y[0], swap ? x[1] : y[1] };
      struct usse_reg r1, r2;
      unsigned sw1, sw2;

      /* (src2 takes no negation: a product's onto src1) */
      if (!q[0].is_const && !q[1].is_const && q[0].neg && q[1].neg && op == USSE_NMAD_MUL) {
         negate2(q);
         negate2(p);
      }
      if (!src1_group(c, p, 2, &r1, &sw1) || !pair_ok(c, q, false, true))
         continue;
      r2 = pair_get(c, q, true, s, &sw2);
      emit(c, usse_fop_ex(op, d, 3, r1, sw1, r2, sw2));
      return true;
   }
   return false;
}

/* d.xy = a * b + x, two lanes (VMAD2): src0 a or b in a temporary or a
 * primary attribute, without negation */
static bool
fma2(struct comp *c, struct usse_reg d, const struct operand *a, const struct operand *b,
     const struct operand *x, struct scratch *s)
{
   for (int swap = 0; swap < 2; swap++) {
      struct operand p[2] = { swap ? b[0] : a[0], swap ? b[1] : a[1] };
      struct operand q[2] = { swap ? a[0] : b[0], swap ? a[1] : b[1] };
      struct usse_reg r0, r1, r2;
      unsigned sw0, sw1, sw2;
      bool p_reg = !p[0].is_const && !p[1].is_const;

      if (p_reg && p[0].neg && p[1].neg) {
         negate2(p);
         negate2(q);
      }
      if (!pair_ok(c, p, false, false) || !pair_ok(c, q, true, true) || !pair_ok(c, x, true, true))
         continue;
      if (p_reg) {
         struct usse_reg r = op_reg(c, &p[0]);

         if (r.bank != USSE_TEMP && r.bank != USSE_PA && r.bank != USSE_INTERNAL)
            continue;
      }
      r0 = pair_get(c, p, false, s, &sw0);
      r1 = pair_get(c, q, true, s, &sw1);
      r2 = pair_get(c, x, true, s, &sw2);
      emit(c, usse_fmad_ex(d, 3, r0, sw0, r1, sw1, r2, sw2));
      return true;
   }
   return false;
}

/* d.xy = fsat(x), two lanes: max with 0 (c0) through src1's swizzle (any
 * modifiers), then min with 1 (src1's constant) of that pair */
static bool
sat2(struct comp *c, struct usse_reg d, const struct operand *x, struct scratch *s)
{
   struct usse_reg r1, t;
   unsigned sw1, code1;
   bool n1;
   int b;

   if (!src1_group(c, x, 2, &r1, &sw1) || !k_code(f32_bits(1.0f), &code1, &n1) ||
       (b = block_try(c, 2, 2)) < 0)
      return false;
   assert(s->n + 2 <= ARRAY_SIZE(s->reg));
   s->reg[s->n++] = b;
   s->reg[s->n++] = b + 1;
   t = treg(c, b);
   emit(c, usse_fop_ex(USSE_NMAD_MAX, t, 3, r1, sw1, USSE_ZERO, USSE_SW2_X));
   emit(c, usse_fop_ex(USSE_NMAD_MIN, d, 3, t, USSE_SW_CONST(code1), t, USSE_SW2_XYZW));
   return true;
}

/* the registers a vector's components are made in: the output registers
 * the ones bound for one are (plan_vs_outputs()), the rest temporaries in a
 * row from an even one; *base that block's first */
static void
vec_dest(struct comp *c, nir_def *def, unsigned n, struct usse_reg *d, int *base)
{
   unsigned id = def->index * 4;

   /* (no room for them in a row: one each, as the scalar code's) */
   *base = block_try(c, n, 2);
   for (unsigned l = 0; l < n; l++) {
      if (c->vs_out && c->vs_out[id + l]) {
         d[l] = usse_reg(USSE_OUTPUT, c->vs_out[id + l] - 1);
         c->owned[id + l] = false;
      } else {
         d[l] = treg(c, *base >= 0 ? *base + l : take(c));
         c->owned[id + l] = true;
      }
      c->loc[id + l] = d[l];
   }
}

static void
vector_alu(struct comp *c, nir_alu_instr *alu, struct scratch *s)
{
   unsigned n = alu->def.num_components, id = alu->def.index * 4;
   unsigned nin = nir_op_infos[alu->op].num_inputs;
   int base;
   enum usse_nmad_op op = alu->op == nir_op_fadd ? USSE_NMAD_ADD :
                          alu->op == nir_op_fmul ? USSE_NMAD_MUL :
                          alu->op == nir_op_fmin ? USSE_NMAD_MIN : USSE_NMAD_MAX;
   struct operand o[3][4];
   struct usse_reg d[4];

   for (unsigned i = 0; i < nin; i++)
      for (unsigned l = 0; l < n; l++)
         o[i][l] = resolve(nir_get_scalar(alu->src[i].src.ssa, alu->src[i].swizzle[l]));
   vec_dest(c, &alu->def, n, d, &base);
   for (unsigned l = 0; l < n; l += 2) {
      bool done = false;

      if (l + 1 < n && d[l].bank == d[l + 1].bank && !(d[l].num & 1) &&
          d[l + 1].num == d[l].num + 1) {
         if (alu->op == nir_op_ffma)
            done = fma2(c, d[l], &o[0][l], &o[1][l], &o[2][l], s);
         else if (alu->op == nir_op_fsat)
            done = sat2(c, d[l], &o[0][l], s);
         else
            done = binary2(c, op, d[l], &o[0][l], &o[1][l], s);
      }
      for (unsigned j = l; !done && j < MIN2(l + 2, n); j++) {
         if (alu->op == nir_op_ffma)
            fma_ops(c, o[0][j], o[1][j], o[2][j], NULL, d[j], s);
         else if (alu->op == nir_op_fsat)
            fsat_ops(c, o[0][j], NULL, d[j], s);
         else
            binary_ops(c, op, o[0][j], o[1][j], NULL, d[j], s);
      }
      scratch_give_back(c, s);
   }
   /* (the components nothing reads: their registers back; the block's
    * for the ones bound for outputs too) */
   for (unsigned l = 0; l < n; l++)
      if (c->owned[id + l] && c->last_use[id + l] < 0) {
         give_back(c, d[l].num - (c->vs ? c->pa_base : 0));
         c->owned[id + l] = false;
      } else if (!c->owned[id + l] && d[l].bank == USSE_OUTPUT && base >= 0) {
         give_back(c, base + l);
      }
}

/* nosched over each span an internal register held something alive
 * (struct comp's ispans) */
static void
ireg_nosched(struct comp *c)
{
   unsigned *span;

   ireg_barrier(c);
   /* the instruction before the write and the last reader too: with the
    * flag from the write to the one before the last read, a vertex
    * program's dot products still read another task's vector now and then
    * (glvsmath's ppsspp: 8 runs of 12 wrong, PPSSPP's three lights each
    * reading the normal) -- 0 of 12 with either (M47) */
   for (span = util_dynarray_begin(&c->ispans); span < (unsigned *)util_dynarray_end(&c->ispans);
        span += 2)
      for (unsigned i = span[0] - (span[0] > 1); i < span[1] + 1; i++)
         if (!usse_nosched(util_dynarray_element(&c->code, uint64_t, i)) &&
             i >= span[0] && i < span[1])
            fail(c, "an instruction with no nosched flag known among the internal "
                    "registers' (%016llx)",
                 (unsigned long long)*util_dynarray_element(&c->code, uint64_t, i));
}

/* fsat: max with 0, min with 1 -- into def's register, or (def NULL) dest */
static void
fsat_ops(struct comp *c, struct operand o, nir_def *def, struct usse_reg dest, struct scratch *s)
{
   unsigned code0, code1;
   struct usse_reg a, t, d;
   bool n0, n1;

   if (k_code(f32_bits(0.0f), &code0, &n0) && k_code(f32_bits(1.0f), &code1, &n1)) {
      /* (M46) the bounds from src1's swizzle, the value in src2 */
      struct usse_reg k;

      a = get(c, o, TAKES_ALL & ~TAKES_NEG, s);
      t = treg(c, scratch_take(c, s));
      k = a;
      k.neg = k.abs = false;
      emit(c, usse_fop_sw(USSE_NMAD_MAX, t, k, USSE_SW_CONST(code0), a));
      d = def ? define_nmad(c, def) : dest;
      k = t;
      emit(c, usse_fop_sw(USSE_NMAD_MIN, d, k, USSE_SW_CONST(code1), t));
      return;
   }
   a = get(c, o, TAKES_ALL, s);
   t = treg(c, scratch_take(c, s));
   emit(c, usse_fop(USSE_NMAD_MAX, t, a, constant_sa(c, s, f32_bits(0.0f))));
   d = def ? define_nmad(c, def) : dest;
   emit(c, usse_fop(USSE_NMAD_MIN, d, t, constant_sa(c, s, f32_bits(1.0f))));
}

static void
comparison(struct comp *c, nir_alu_instr *alu, struct scratch *s)
{
   struct operand a = alu_operand(alu, 0), b = alu_operand(alu, 1);
   struct usse_reg diff = treg(c, scratch_take(c, s)), one, zero, ra, rb;
   enum usse_test test = alu->op == nir_op_slt || alu->op == nir_op_sge ?
                         USSE_TEST_LT0 : USSE_TEST_EQ0;
   bool swap = alu->op == nir_op_sge || alu->op == nir_op_sne;
   uint64_t w;

   /* a - b = -b + a */
   b.neg = !b.neg;
   if (b.is_const)
      b.c = -b.c, b.u ^= 0x80000000u, b.neg = false;
   ra = get(c, a, TAKES_ALL & ~TAKES_NEG, s);
   rb = get(c, b, TAKES_ALL, s);
   emit(c, usse_fop(USSE_NMAD_ADD, diff, rb, ra));
   one = constant(c, s, 1.0f);
   zero = constant(c, s, 0.0f);
   usse_fmovc(&w, test, define(c, &alu->def), diff, swap ? zero : one, swap ? one : zero);
   emit(c, w);
}

bool sgx_compiler_pixels_apart;

static void
select_(struct comp *c, nir_alu_instr *alu, struct scratch *s)
{
   /* fcsel: c != 0 ? a : b -- a conditional move: no modifiers, one lane;
    * the test not in sa (VMOV's first source read 0 from there, dEQP's
    * select_iteration_count loops; iOS tests a uniform with VTST, M31) */
   struct usse_reg rc = get(c, alu_operand(alu, 0), 0, s);
   struct usse_reg ra = get(c, alu_operand(alu, 1), TAKES_SA, s);
   struct usse_reg rb = get(c, alu_operand(alu, 2), TAKES_SA, s);
   uint64_t w;

   if (!usse_fmovc(&w, USSE_TEST_NE0, define(c, &alu->def), rc, ra, rb))
      fail(c, "a select's operands in different lanes");
   emit(c, w);
}

/* ---- 32-bit integers (M44) ------------------------------------------------
 *
 * NIR's integers, the hardware's own; booleans 0 and ~0
 * (nir_lower_bool_to_int32).  Each instruction found on the device (glldr
 * --probe; docs/research/p105-mesa.md, M44): I32MAD2 for sums, differences
 * and products (it multiplies src1's low 16 bits, unsigned: a full product
 * is two of them and two shifts), VBW for the bits and the shifts (by the
 * count as it is: NIR's is taken modulo 32), VTST's integer subtraction for
 * the comparisons -- right where the difference overflows -- into p0 and
 * then the word under it, VMOV's INT32 moves for the selects, VPCK through
 * 16-bit halves for the conversions. */

/* an operand as a 32-bit word: any register, any lane, a constant in a
 * temporary */
static struct usse_reg
word(struct comp *c, struct operand o, struct scratch *s)
{
   return get(c, o, TAKES_SA | TAKES_LANE_Y, s);
}

/* the same, an immediate where it fits one (I32MAD2's and VTST's sources:
 * 0..127) */
static struct usse_reg
word_or_imm(struct comp *c, struct operand o, struct scratch *s)
{
   if (o.is_const && o.u < 128)
      return usse_reg(USSE_IMM, o.u);
   return word(c, o, s);
}

/* the same for VMOV's INT32 moves, which name registers 0..63 -- and its
 * test (src0) not in sa (M31's VMOV read 0 there); the constants 0 and ~0
 * are the hardware's own (c0, c56) */
static struct usse_reg
word64(struct comp *c, struct operand o, bool test, struct scratch *s)
{
   struct usse_reg r, t;

   if (o.is_const && !test && (o.u == 0 || o.u == ~0u))
      return o.u ? USSE_ALL_ONES : USSE_ZERO;
   r = word(c, o, s);
   if (r.num < 64 && !(test && r.bank == USSE_SA))
      return r;
   /* (M47) a value read where it is (a uniform past sa63, PPSSPP's
    * u_cullRangeMax.w in four selects): moved into a temporary of its own
    * once, which the reads after read, in a program's straight line */
   if (!o.is_const && !o.neg && !o.abs && c->depth == 0 && r.bank == c->loc[o.id].bank &&
       r.num == c->loc[o.id].num && !c->owned[o.id] && c->last_use[o.id] >= 0) {
      int k = block_try(c, 1, 1);

      if (k >= 0 && k + (c->vs ? c->pa_base : 0) < 64) {
         t = treg(c, k);
         emit(c, usse_vbw_or(t, r, 0));
         c->loc[o.id] = t;
         c->owned[o.id] = true;
         return t;
      }
      if (k >= 0)
         give_back(c, k);
   }
   t = treg(c, scratch_take(c, s));
   emit(c, usse_vbw_or(t, r, 0));
   return t;
}

/* v as VBW's immediate: 16 bits, rotated left */
static bool
vbw_immediate(uint32_t v, unsigned *imm, unsigned *rot)
{
   for (unsigned r = 0; r < 32; r++) {
      uint32_t x = r ? v >> r | v << (32 - r) : v;

      if (x <= 0xffff) {
         *imm = x;
         *rot = r;
         return true;
      }
   }
   return false;
}

/* the largest value source i of alu can have, unsigned (NIR's range
 * analysis; a constant's own) */
static uint32_t
upper_bound(struct comp *c, nir_alu_instr *alu, unsigned i)
{
   return nir_unsigned_upper_bound(c->nir, c->range,
                                   nir_get_scalar(alu->src[i].src.ssa, alu->src[i].swizzle[0]));
}

/* iadd, isub: src0 * 1 + src2, src2 negated for a difference */
static void
int_add(struct comp *c, nir_alu_instr *alu, struct scratch *s)
{
   struct operand a = alu_operand(alu, 0), b = alu_operand(alu, 1), t;
   struct usse_reg one = usse_reg(USSE_IMM, 1), ra, rb;
   bool sub = alu->op == nir_op_isub;

   if (a.is_const && !b.is_const) {
      /* the constant src2: b + a, or -b + a */
      t = a;
      a = b;
      b = t;
      one.neg = sub;
      sub = false;
   }
   ra = word(c, a, s);
   rb = word_or_imm(c, b, s);
   rb.neg = sub;
   emit(c, usse_imad(define_word(c, &alu->def), ra, one, rb, true));
}

/* imul: one I32MAD2 when either operand fits its 16 bits, else a * hi16(b)
 * shifted up, plus a * lo16(b) */
static void
int_mul(struct comp *c, nir_alu_instr *alu, struct scratch *s)
{
   struct operand a = alu_operand(alu, 0), b = alu_operand(alu, 1), t;
   uint32_t bound_a = upper_bound(c, alu, 0), bound_b = upper_bound(c, alu, 1);
   struct usse_reg ra, rb, h;

   if (bound_b > 0xffff && bound_a <= 0xffff) {
      t = a;
      a = b;
      b = t;
      bound_b = bound_a;
   }
   ra = word(c, a, s);
   if (bound_b <= 0xffff) {
      rb = word_or_imm(c, b, s);
      emit(c, usse_imad(define_word(c, &alu->def), ra, rb, usse_reg(USSE_IMM, 0), true));
      return;
   }
   rb = word(c, b, s);
   h = treg(c, scratch_take(c, s));
   emit(c, usse_vbw_imm(USSE_VBW_SHR, h, rb, 16, 0));
   emit(c, usse_imad(h, ra, h, usse_reg(USSE_IMM, 0), true));
   emit(c, usse_vbw_imm(USSE_VBW_SHL, h, h, 16, 0));
   emit(c, usse_imad(define_word(c, &alu->def), ra, rb, h, true));
}

static void
bitwise(struct comp *c, nir_alu_instr *alu, struct scratch *s)
{
   enum usse_vbw_op op = alu->op == nir_op_iand ? USSE_VBW_AND :
                         alu->op == nir_op_ior ? USSE_VBW_OR : USSE_VBW_XOR;
   struct operand a = alu_operand(alu, 0), b = alu_operand(alu, 1), t;
   unsigned imm, rot;
   struct usse_reg ra;

   if (a.is_const && !b.is_const) {
      t = a;
      a = b;
      b = t;
   }
   ra = word(c, a, s);
   if (b.is_const && vbw_immediate(b.u, &imm, &rot)) {
      emit(c, usse_vbw_imm(op, define_word(c, &alu->def), ra, imm, rot));
      return;
   }
   {
      struct usse_reg rb = word(c, b, s);

      emit(c, usse_vbw(op, define_word(c, &alu->def), ra, rb, false));
   }
}

static void
shift(struct comp *c, nir_alu_instr *alu, struct scratch *s)
{
   enum usse_vbw_op op = alu->op == nir_op_ishl ? USSE_VBW_SHL :
                         alu->op == nir_op_ishr ? USSE_VBW_ASR : USSE_VBW_SHR;
   struct operand b = alu_operand(alu, 1);
   struct usse_reg ra = word(c, alu_operand(alu, 0), s), rb;

   if (b.is_const) {
      emit(c, usse_vbw_imm(op, define_word(c, &alu->def), ra, b.u & 31, 0));
      return;
   }
   rb = word(c, b, s);
   if (upper_bound(c, alu, 1) > 31) {
      /* (the hardware shifts by the count as it is: 36 is all out) */
      struct usse_reg t = treg(c, scratch_take(c, s));

      emit(c, usse_vbw_imm(USSE_VBW_AND, t, rb, 31, 0));
      rb = t;
   }
   emit(c, usse_vbw(op, define_word(c, &alu->def), ra, rb, false));
}

/* two F32 operands in one lane, for VTST: the one in lane y moved */
static void
same_lane(struct comp *c, struct usse_reg *ra, struct usse_reg *rb, struct scratch *s)
{
   struct usse_reg *y, t;

   if ((ra->bank == USSE_SPECIAL || !(ra->num & 1)) == (rb->bank == USSE_SPECIAL || !(rb->num & 1)))
      return;
   y = ra->bank != USSE_SPECIAL && (ra->num & 1) ? ra : rb;
   t = treg(c, scratch_take(c, s));
   emit(c, usse_fmov(t, *y));
   *y = t;
}

/* a comparison into p0: integers by VTST's ISUB32 / ISUBU32, floats by its
 * F32 subtraction; lt or eq -- the rest their inverse */
static void
test_p0(struct comp *c, nir_alu_instr *alu, bool fl, bool is_signed, bool eq, struct scratch *s)
{
   struct operand a = alu_operand(alu, 0), b = alu_operand(alu, 1);
   struct usse_reg ra, rb;
   uint64_t w;

   /* an equality with an infinity (isinf: |x| == inf): its bits, as an
    * integer's -- inf - inf is NaN, which no zero test passes */
   if (fl && eq && ((b.is_const && (b.u & 0x7fffffffu) == 0x7f800000u) ||
                    (a.is_const && (a.u & 0x7fffffffu) == 0x7f800000u)))
      fl = false;
   if (!fl) {
      /* (VTST's immediate is src2's alone, seven bits sign-extended: #64
       * is -64, and 3 < #100 false -- glldr --probe) */
      ra = word(c, a, s);
      rb = b.is_const && (b.u < 64 || b.u >= 0xffffffc0u) ? usse_reg(USSE_IMM, b.u & 0x7f) :
                                                            word(c, b, s);
      emit(c, usse_vtst_int(0, ra, rb, is_signed, eq));
      return;
   }
   ra = get(c, a, TAKES_SA | TAKES_LANE_Y, s);
   rb = get(c, b, TAKES_SA | TAKES_LANE_Y, s);
   same_lane(c, &ra, &rb, s);
   if (!usse_vtst_f32(&w, 0, ra, rb, eq))
      fail(c, "a comparison's operands in different lanes");
   emit(c, w);
}

static enum usse_cmp
float_cmp(nir_op op, bool *ok)
{
   *ok = true;
   switch (op) {
   case nir_op_flt32: return USSE_CMP_LT;
   case nir_op_fge32: return USSE_CMP_GE;
   case nir_op_feq32: return USSE_CMP_EQ;
   case nir_op_fneu32: return USSE_CMP_NE;
   default: *ok = false; return USSE_CMP_LT;
   }
}

/* whether operand o is now in register r's other lane (r's pair, the
 * other half, the same bank and modifiers) -- or, r c0, the constant 0 */
static bool
other_lane(struct comp *c, const struct operand *o, struct operand ref, struct usse_reg r,
           int at)
{
   struct usse_reg q;

   if (r.bank == USSE_SPECIAL)
      return o->is_const && !(o->u & 0x7fffffffu);
   if (o->is_const || o->neg != ref.neg || o->abs != ref.abs || r.bank == USSE_INTERNAL ||
       c->def_at[o->id / 4] >= at)
      return false;
   q = c->loc[o->id];
   return q.bank == r.bank && q.num == (r.num ^ 1u);
}

/* (M47) a float comparison soon after alu's (32 instructions on, in its
 * block) of the same kind whose operands are the other lanes of ra's and
 * rb's pairs, operands made already: VTSTMSK compares both lanes at once
 * (PPSSPP's projPos.x < min.x, projPos.y < min.y) -- its def, or NULL */
static nir_def *
pair_compare(struct comp *c, nir_alu_instr *alu, struct operand a, struct operand b,
             struct usse_reg ra, struct usse_reg rb, enum usse_cmp cmp)
{
   static const enum usse_cmp swapped[] = { USSE_CMP_GT, USSE_CMP_GE, USSE_CMP_EQ, USSE_CMP_NE,
                                            USSE_CMP_LE, USSE_CMP_LT };
   int at = c->def_at[alu->def.index];
   nir_instr *i = &alu->instr;

   if (!c->premade || ra.bank == USSE_SPECIAL || ra.num != c->loc[a.id].num ||
       ra.bank != c->loc[a.id].bank ||
       (rb.bank != USSE_SPECIAL && (b.is_const || rb.num != c->loc[b.id].num ||
                                    rb.bank != c->loc[b.id].bank)))
      return NULL;
   for (unsigned n = 0; n < 32 && (i = nir_instr_next(i)); n++) {
      nir_alu_instr *x;
      struct operand a2, b2, t;
      enum usse_cmp k;
      bool ok;

      if (i->type != nir_instr_type_alu)
         continue;
      x = nir_instr_as_alu(i);
      k = float_cmp(x->op, &ok);
      if (!ok || c->premade[x->def.index] || x->def.num_components != 1)
         continue;
      a2 = alu_operand(x, 0);
      b2 = alu_operand(x, 1);
      if (a2.is_const && !(a2.u & 0x7fffffffu) && !(b2.is_const && !(b2.u & 0x7fffffffu))) {
         t = a2;
         a2 = b2;
         b2 = t;
         k = swapped[k];
      }
      if (k == cmp && other_lane(c, &a2, a, ra, at) && other_lane(c, &b2, b, rb, at))
         return &x->def;
   }
   return NULL;
}

/* (M47) a float comparison as a boolean in one instruction: VTSTMSK's mask
 * (~0 or 0) for each lane of a pair -- both written, so the result's
 * register a pair of its own, the other half given back; 0 the hardware's
 * c0 (either lane) */
static bool
compare_mask(struct comp *c, nir_alu_instr *alu, struct scratch *s)
{
   static const enum usse_cmp swapped[] = { USSE_CMP_GT, USSE_CMP_GE, USSE_CMP_EQ, USSE_CMP_NE,
                                            USSE_CMP_LE, USSE_CMP_LT };
   struct operand a = alu_operand(alu, 0), b = alu_operand(alu, 1), t;
   enum usse_cmp cmp;
   struct usse_reg ra, rb;
   unsigned id = alu->def.index * 4, l;
   int base;

   switch (alu->op) {
   case nir_op_flt32: cmp = USSE_CMP_LT; break;
   case nir_op_fge32: cmp = USSE_CMP_GE; break;
   case nir_op_feq32: cmp = USSE_CMP_EQ; break;
   case nir_op_fneu32: cmp = USSE_CMP_NE; break;
   default: return false;
   }
   /* (0 as src2, the constant's register c0; src1 negated, src2 not) */
   if (a.is_const && !(a.u & 0x7fffffffu) && !(b.is_const && !(b.u & 0x7fffffffu))) {
      t = a;
      a = b;
      b = t;
      cmp = swapped[cmp];
   }
   if (b.neg || b.abs || a.abs)
      return false;
   ra = get(c, a, TAKES_SA | TAKES_LANE_Y | TAKES_NEG, s);
   if (b.is_const && !(b.u & 0x7fffffffu)) {
      rb = USSE_ZERO;
   } else {
      rb = get(c, b, TAKES_SA | TAKES_LANE_Y, s);
      same_lane(c, &ra, &rb, s);
   }
   l = ra.bank == USSE_SPECIAL ? 0 : ra.num & 1;
   if ((base = block_try(c, 2, 2)) < 0)
      return false;
   emit(c, usse_vtstmsk_f32(treg(c, base), ra, rb, cmp));
   c->loc[id] = treg(c, base + l);
   c->owned[id] = c->last_use[id] >= 0;
   if (!c->owned[id])
      give_back(c, base + l);
   /* the other lane: a comparison after this one, the same, of the other
    * lanes of these registers -- made here, skipped there */
   {
      nir_def *other = pair_compare(c, alu, a, b, ra, rb, cmp);
      unsigned oid;

      if (!other) {
         give_back(c, base + 1 - l);
         return true;
      }
      oid = other->index * 4;
      c->loc[oid] = treg(c, base + 1 - l);
      c->owned[oid] = c->last_use[oid] >= 0;
      if (!c->owned[oid])
         give_back(c, base + 1 - l);
      c->premade[other->index] = true;
   }
   return true;
}

/* a comparison as a boolean: p0, then 0 or ~0 under it */
static void
compare32(struct comp *c, nir_alu_instr *alu, struct scratch *s)
{
   bool fl = false, is_signed = true, eq = false, inv = false;
   struct usse_reg d;

   if (compare_mask(c, alu, s))
      return;

   switch (alu->op) {
   case nir_op_ilt32: break;
   case nir_op_ige32: inv = true; break;
   case nir_op_ult32: is_signed = false; break;
   case nir_op_uge32: is_signed = false; inv = true; break;
   case nir_op_ieq32: eq = true; break;
   case nir_op_ine32: eq = inv = true; break;
   case nir_op_flt32: fl = true; break;
   case nir_op_fge32: fl = inv = true; break;
   case nir_op_feq32: fl = eq = true; break;
   default:           fl = eq = inv = true; break;  /* fneu32 */
   }
   test_p0(c, alu, fl, is_signed, eq, s);
   d = define_word(c, &alu->def);
   emit(c, usse_limm(d, inv ? ~0u : 0));
   emit(c, usse_limm_pred(d, inv ? 0 : ~0u, 1));
}

/* imin, imax, umin, umax: a < b into p0, then one moved and the other
 * under it */
static void
min_max(struct comp *c, nir_alu_instr *alu, struct scratch *s)
{
   bool is_signed = alu->op == nir_op_imin || alu->op == nir_op_imax;
   bool min = alu->op == nir_op_imin || alu->op == nir_op_umin;
   struct usse_reg ra = word(c, alu_operand(alu, 0), s), rb = word(c, alu_operand(alu, 1), s);
   struct usse_reg d;

   emit(c, usse_vtst_int(0, ra, rb, is_signed, false));
   d = define_word(c, &alu->def);
   emit(c, usse_vbw_or(d, min ? rb : ra, 0));
   emit(c, usse_pred(usse_vbw_or(d, min ? ra : rb, 0), 1));
}

/* b32csel: c != 0 ? a : b, a 32-bit move whatever the words are */
static void
select32(struct comp *c, nir_alu_instr *alu, struct scratch *s)
{
   struct usse_reg rc = word64(c, alu_operand(alu, 0), true, s);
   struct usse_reg ra = word64(c, alu_operand(alu, 1), false, s);
   struct usse_reg rb = word64(c, alu_operand(alu, 2), false, s);
   uint64_t w;

   if (!usse_imovc(&w, USSE_TEST_NE0, define_word(c, &alu->def), rc, ra, rb))
      fail(c, "a select past register 63");
   emit(c, w);
}

/* d = the integer r as F32: the two halves to F32, hi * 65536 + lo --
 * exact, rounded once */
static void
emit_i2f(struct comp *c, struct usse_reg d, struct usse_reg r, bool is_signed)
{
   struct scratch s = { 0 };
   struct usse_reg hi = treg(c, scratch_take(c, &s)), lo = treg(c, scratch_take(c, &s));

   emit(c, usse_cvt16_f32(hi, r, 1, is_signed));
   emit(c, usse_cvt16_f32(lo, r, 0, false));
   emit(c, usse_fmad(d, hi, constant(c, &s, 65536.0f), lo));
   scratch_give_back(c, &s);
}

/* i2f32, u2f32 */
static void
int_to_float(struct comp *c, nir_alu_instr *alu, struct scratch *s)
{
   struct usse_reg r = word(c, alu_operand(alu, 0), s);

   emit_i2f(c, define(c, &alu->def), r, alu->op == nir_op_i2f32);
}

/* f2i32, f2u32: |x| truncated in F32 (|x| - fract |x|), split into its 16-bit
 * halves -- hi = floor(t / 65536), lo = t - 65536 hi, both exact whole
 * numbers -- packed into the word's halves by VPCK (which rounds: they are
 * whole already), and the sign put back for f2i.  f2i makes |x| larger by
 * 2^-13 of itself first (1/16 at most), as lower_ftrunc() does: a whole
 * number interpolated a little short is that number (M31: 24 comes as
 * 23.9995) -- not f2u, which only nir_lower_idiv's reciprocal makes here. */
static void
float_to_int(struct comp *c, nir_alu_instr *alu, struct scratch *s)
{
   bool is_signed = alu->op == nir_op_f2i32;
   struct operand o = alu_operand(alu, 0);
   struct usse_reg x = { 0 }, a, k, p, q, r, u, d;

   /* (f2i: x as it is, modifiers applied -- its sign tested at the end) */
   if (is_signed)
      a = x = word64(c, o, true, s);
   else
      a = get(c, o, TAKES_ALL, s);
   a.neg = false;
   a.abs = true;
   k = treg(c, scratch_take(c, s));
   p = treg(c, scratch_take(c, s));
   q = treg(c, scratch_take(c, s));
   r = treg(c, scratch_take(c, s));
   if (is_signed) {
      emit(c, usse_limm(k, f32_bits(1.0f / (1 << 13))));
      emit(c, usse_fop(USSE_NMAD_MUL, p, a, k));
      emit(c, usse_limm(k, f32_bits(0.0625f)));
      emit(c, usse_fop(USSE_NMAD_MIN, p, p, k));
      emit(c, usse_fop(USSE_NMAD_ADD, q, a, p));
      a = q;
   }
   emit(c, usse_fop(USSE_NMAD_FRC, p, a, a));
   p.neg = true;
   emit(c, usse_fop(USSE_NMAD_ADD, r, p, a));           /* t */
   p.neg = false;
   emit(c, usse_limm(k, f32_bits(1.0f / 65536.0f)));
   emit(c, usse_fop(USSE_NMAD_MUL, p, r, k));           /* t / 65536 */
   emit(c, usse_fop(USSE_NMAD_FRC, q, p, p));
   q.neg = true;
   emit(c, usse_fop(USSE_NMAD_ADD, p, q, p));           /* hi */
   q.neg = false;
   emit(c, usse_limm(k, f32_bits(-65536.0f)));
   emit(c, usse_fmad(q, p, k, r));                       /* lo */
   u = is_signed ? r : define_word(c, &alu->def);
   emit(c, usse_cvt_f32_16(u, q, 0, false));
   emit(c, usse_cvt_f32_16(u, p, 1, false));
   if (is_signed) {
      struct usse_reg n = usse_reg(USSE_IMM, 1);
      uint64_t w;

      n.neg = true;
      emit(c, usse_imad(p, u, n, usse_reg(USSE_IMM, 0), true));
      d = define_word(c, &alu->def);
      if (!usse_imovc(&w, USSE_TEST_LT0, d, x, p, u))
         fail(c, "a conversion past register 63");
      emit(c, w);
   }
}

/* the integer and boolean operations; false: not one */
static bool
int_alu(struct comp *c, nir_alu_instr *alu, struct scratch *s)
{
   struct usse_reg ra, n;
   uint64_t w;

   switch (alu->op) {
   case nir_op_iadd:
   case nir_op_isub:
      int_add(c, alu, s);
      return true;
   case nir_op_ineg:
      n = usse_reg(USSE_IMM, 1);
      n.neg = true;
      ra = word(c, alu_operand(alu, 0), s);
      emit(c, usse_imad(define_word(c, &alu->def), ra, n, usse_reg(USSE_IMM, 0), true));
      return true;
   case nir_op_iabs:
      /* x < 0 ? -x : x */
      ra = word64(c, alu_operand(alu, 0), true, s);
      n = usse_reg(USSE_IMM, 1);
      n.neg = true;
      {
         struct usse_reg t = treg(c, scratch_take(c, s));

         emit(c, usse_imad(t, ra, n, usse_reg(USSE_IMM, 0), true));
         if (!usse_imovc(&w, USSE_TEST_LT0, define_word(c, &alu->def), ra, t, ra))
            fail(c, "an iabs past register 63");
         emit(c, w);
      }
      return true;
   case nir_op_imul:
      int_mul(c, alu, s);
      return true;
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
      bitwise(c, alu, s);
      return true;
   case nir_op_inot:
      ra = word(c, alu_operand(alu, 0), s);
      emit(c, usse_vbw(USSE_VBW_XOR, define_word(c, &alu->def), ra, USSE_ALL_ONES, false));
      return true;
   case nir_op_ishl:
   case nir_op_ishr:
   case nir_op_ushr:
      shift(c, alu, s);
      return true;
   case nir_op_imin:
   case nir_op_imax:
   case nir_op_umin:
   case nir_op_umax:
      min_max(c, alu, s);
      return true;
   case nir_op_ilt32:
   case nir_op_ige32:
   case nir_op_ult32:
   case nir_op_uge32:
   case nir_op_ieq32:
   case nir_op_ine32:
   case nir_op_flt32:
   case nir_op_fge32:
   case nir_op_feq32:
   case nir_op_fneu32:
      compare32(c, alu, s);
      return true;
   case nir_op_b32csel:
      select32(c, alu, s);
      return true;
   case nir_op_b2f32:
      /* ~0 & 1.0's bits */
      ra = word(c, alu_operand(alu, 0), s);
      emit(c, usse_vbw_imm(USSE_VBW_AND, define_word(c, &alu->def), ra, 0x3f80, 16));
      return true;
   case nir_op_b2i32:
      ra = word(c, alu_operand(alu, 0), s);
      emit(c, usse_vbw_imm(USSE_VBW_AND, define_word(c, &alu->def), ra, 1, 0));
      return true;
   case nir_op_i2f32:
   case nir_op_u2f32:
      int_to_float(c, alu, s);
      return true;
   case nir_op_f2i32:
   case nir_op_f2u32:
      float_to_int(c, alu, s);
      return true;
   default:
      return false;
   }
}

static void
alu(struct comp *c, nir_alu_instr *alu, struct scratch *s)
{
   struct usse_reg a, t;

   if (alu->op == nir_op_mov || alu->op == nir_op_fneg || alu->op == nir_op_fabs ||
       nir_op_is_vec(alu->op))
      return;           /* read through by resolve() */
   if (c->premade && c->premade[alu->def.index])
      return;           /* (made with another comparison) */
   if (is_dot(alu->op)) {
      dot_product(c, alu, s);
      return;
   }
   if (alu->def.num_components > 1 && is_vec_op(alu->op) && alu->def.bit_size == 32) {
      vector_alu(c, alu, s);
      return;
   }
   if (alu->def.bit_size != 32 || alu->def.num_components != 1) {
      fail(c, "%s: %u x %u bits", nir_op_infos[alu->op].name, alu->def.num_components,
           alu->def.bit_size);
      return;
   }
   if (int_alu(c, alu, s))
      return;
   switch (alu->op) {
   case nir_op_fadd: binary(c, USSE_NMAD_ADD, alu, s); return;
   case nir_op_fmul: binary(c, USSE_NMAD_MUL, alu, s); return;
   case nir_op_fmin: binary(c, USSE_NMAD_MIN, alu, s); return;
   case nir_op_fmax: binary(c, USSE_NMAD_MAX, alu, s); return;
   case nir_op_ffma: fma_(c, alu, s); return;
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_flog2:
   case nir_op_fexp2:
      a = get(c, alu_operand(alu, 0), TAKES_ALL, s);
      emit(c, usse_fcomp(alu->op == nir_op_frcp ? USSE_COMP_RCP :
                         alu->op == nir_op_frsq ? USSE_COMP_RSQ :
                         alu->op == nir_op_flog2 ? USSE_COMP_LOG2 : USSE_COMP_EXP2,
                         define(c, &alu->def), a));
      return;
   case nir_op_fsqrt:   /* 1 / (1 / sqrt x): 0 for 0, where x * rsq x is not */
      a = get(c, alu_operand(alu, 0), TAKES_ALL, s);
      t = treg(c, scratch_take(c, s));
      emit(c, usse_fcomp(USSE_COMP_RSQ, t, a));
      emit(c, usse_fcomp(USSE_COMP_RCP, define(c, &alu->def), t));
      return;
   case nir_op_ffract:
      a = get(c, alu_operand(alu, 0), TAKES_LANE_Y | TAKES_SA, s);
      emit(c, usse_fop(USSE_NMAD_FRC, define(c, &alu->def), a, a));
      return;
   case nir_op_fsat:
      fsat_ops(c, alu_operand(alu, 0), &alu->def, usse_reg(USSE_TEMP, 0), s);
      return;
   case nir_op_slt:
   case nir_op_sge:
   case nir_op_seq:
   case nir_op_sne:
      comparison(c, alu, s);
      return;
   case nir_op_fcsel:
      select_(c, alu, s);
      return;
   default:
      fail(c, "no %s yet", nir_op_infos[alu->op].name);
      return;
   }
}

static bool uniform_word(struct comp *c, nir_intrinsic_instr *in, unsigned *at);

/* an operand into a given register (any lane) */
static void
move_into(struct comp *c, struct usse_reg d, struct operand o, struct scratch *s)
{
   struct usse_reg r;

   if (o.is_const) {
      emit(c, usse_limm(d, o.u));
      return;
   }
   r = c->loc[o.id];
   r.neg = o.neg;
   r.abs = o.abs;
   if (r.neg || r.abs)          /* the modifiers applied: times one */
      emit(c, times_one(c, d, r, s));
   else
      emit(c, usse_fmov(d, r));
}

static struct operand
tex_operand(nir_tex_instr *tex, int src, unsigned comp)
{
   return resolve(nir_get_scalar(tex->src[src].src.ssa, comp));
}

/* (M44) textureSize (its level 0: nir_lower_tex's lower_txs_lod does the
 * rest) and textureQueryLevels: the words the draw puts in sa (size_sa) --
 * no instruction */
static void
texture_size(struct comp *c, nir_tex_instr *tex)
{
   unsigned id = tex->def.index * 4, z;

   if (tex->texture_index >= MAX_UNITS || c->slot_of_unit[tex->texture_index] < 0 ||
       c->size_sa < 0) {
      fail(c, "a texture's size for a texture not sampled");
      return;
   }
   z = c->size_sa + SGX_FS_SIZE_WORDS * c->slot_of_unit[tex->texture_index];
   for (unsigned i = 0; i < tex->def.num_components; i++) {
      c->loc[id + i] = usse_reg(USSE_SA, z + (tex->op == nir_texop_query_levels ? 2 : MIN2(i, 1)));
      c->owned[id + i] = false;
   }
}

/* (M44) texelFetch's coordinates as the sampler takes them: each whole
 * number's texel centre over its level's size, (x + 0.5) / max(w >> lod,
 * 1) -- at level 0 x * (1 / w) + 0.5 / w, both words the draw's -- into a
 * pair; the level, a float, into lodreg, sampled at it */
static void
txf_coords(struct comp *c, nir_tex_instr *tex, struct scratch *s, struct usse_reg *coords,
           struct usse_reg *lodreg)
{
   int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   struct operand lod = li >= 0 ? tex_operand(tex, li, 0) : (struct operand){ .is_const = true };
   unsigned z = c->size_sa + SGX_FS_SIZE_WORDS * c->slot_of_unit[tex->texture_index];
   unsigned pair = block(c, 2, 2);
   bool level0 = lod.is_const && lod.u == 0;

   for (unsigned i = 0; i < 2; i++) {
      struct usse_reg u = treg(c, pair + i), x;

      s->reg[s->n++] = pair + i;
      x = i < tex->coord_components ? word(c, tex_operand(tex, ci, i), s) : constant_bits(c, s, 0);
      emit_i2f(c, u, x, true);
      if (level0) {
         emit(c, usse_fmad(u, u, usse_reg(USSE_SA, z + 4 + i), usse_reg(USSE_SA, z + 6 + i)));
      } else {
         struct scratch t = { 0 };
         struct usse_reg w = treg(c, scratch_take(c, &t)), l = word(c, lod, &t);

         emit(c, usse_vbw(USSE_VBW_SHR, w, usse_reg(USSE_SA, z + i), l, false));
         emit(c, usse_vtst_int(0, w, usse_reg(USSE_IMM, 1), true, false));
         emit(c, usse_limm_pred(w, 1, 1));
         emit_i2f(c, w, w, false);
         emit(c, usse_fcomp(USSE_COMP_RCP, w, w));
         emit(c, usse_fop(USSE_NMAD_ADD, u, u, constant(c, &t, 0.5f)));
         emit(c, usse_fop(USSE_NMAD_MUL, u, u, w));
         scratch_give_back(c, &t);
      }
   }
   *coords = treg(c, pair);
   *lodreg = treg(c, scratch_take(c, s));
   if (level0)
      emit(c, usse_limm(*lodreg, 0));
   else
      emit_i2f(c, *lodreg, word(c, lod, s), true);
}

/* texture2D and textureCube, with a bias or a level: the coordinates into
 * registers in a row (a pair; a cube map's direction three), SMP for the
 * texel, wait for it.  The texture's four state words are in sa, after the
 * uniforms (the draw puts them there, sgx_draw.c).  (M44) And texelFetch:
 * txf_coords() */
static void
texture(struct comp *c, nir_tex_instr *tex, struct scratch *s)
{
   int coord = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   int bias = nir_tex_instr_src_index(tex, nir_tex_src_bias);
   int lod = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   enum usse_smp_lod mode = USSE_SMP_NONE;
   struct usse_reg coords;
   struct usse_reg lodreg = treg(c, 0);
   unsigned pair, d, id = tex->def.index * 4;
   bool cube = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
   unsigned ncoord = cube ? 3 : 2;
   uint64_t (*smp)(enum usse_smp_out, enum usse_smp_coord, struct usse_reg, struct usse_reg,
                   struct usse_reg, enum usse_smp_lod, struct usse_reg) =
      cube ? usse_smp3d : usse_smp2d;

   if (tex->op == nir_texop_txs || tex->op == nir_texop_query_levels) {
      texture_size(c, tex);
      return;
   }
   for (unsigned k = 0; k < c->nfetch; k++) {
      if (c->fetch[k] != tex)
         continue;
      /* the PDS's lookup (M35): the texel in the primary attribute after
       * the inputs, as it is -- two VPCKs to F32 0..1 */
      d = block(c, 4, 4);
      emit(c, usse_unpack_unorm8(treg(c, d),
                                 usse_reg(USSE_PA, 4 * c->ninputs + c->ncolours + k), 0));
      emit(c, usse_unpack_unorm8(treg(c, d + 2),
                                 usse_reg(USSE_PA, 4 * c->ninputs + c->ncolours + k), 2));
      goto out;
   }
   /* (a rectangle texture's coordinates are scaled by now: load_texture_scale,
    * and the dimension left as it was) */
   if ((tex->op != nir_texop_tex && tex->op != nir_texop_txb && tex->op != nir_texop_txl &&
        tex->op != nir_texop_txf) ||
       (tex->sampler_dim != GLSL_SAMPLER_DIM_2D && tex->sampler_dim != GLSL_SAMPLER_DIM_EXTERNAL &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_RECT && !cube) ||
       (tex->op == nir_texop_txf && (cube || c->size_sa < 0)) ||
       tex->is_shadow || tex->is_array ||
       coord < 0 || tex->texture_index >= MAX_UNITS ||
       c->slot_of_unit[tex->texture_index] < 0) {
      fail(c, "no such texture lookups yet");
      return;
   }
   if (tex->op == nir_texop_txf) {
      txf_coords(c, tex, s, &coords, &lodreg);
      mode = USSE_SMP_LOD;
      goto sample;
   }
   /* the coordinates where they are when they are registers in a row
    * from an even one -- a varying's x and y (M34) -- else moved there */
   {
      struct operand o0 = tex_operand(tex, coord, 0);
      bool in_place = true;

      for (unsigned i = 0; i < ncoord && in_place; i++) {
         struct operand o = tex_operand(tex, coord, i);

         in_place = !o.is_const && !o.neg && !o.abs && c->loc[o.id].bank == USSE_PA &&
                    !(c->loc[o0.id].num & 1) && c->loc[o.id].num == c->loc[o0.id].num + i;
      }
      if (in_place) {
         coords = c->loc[o0.id];
      } else {
         pair = block(c, ncoord, 2);
         for (unsigned i = 0; i < ncoord; i++) {
            s->reg[s->n++] = pair + i;
            move_into(c, treg(c, pair + i), tex_operand(tex, coord, i), s);
         }
         coords = treg(c, pair);
      }
   }
   if (bias >= 0 || lod >= 0) {
      /* (a bias where the pixels run each on their own: the level the bias
       * names, from level 0 -- see below) */
      mode = bias >= 0 && !c->divergent ? USSE_SMP_BIAS : USSE_SMP_LOD;
      lodreg = treg(c, scratch_take(c, s));
      move_into(c, lodreg, tex_operand(tex, bias >= 0 ? bias : lod, 0), s);
   } else if (c->divergent) {
      /* A program whose pixels each run on their own: a lookup with its
       * level of detail from the 2x2 block hangs the GPU or reads the wrong
       * level (the block's pixels are not there together) -- level 0
       * (exact for a texture without levels whose filters agree; GLSL
       * leaves the derivatives undefined where pixels part, M33) */
      mode = USSE_SMP_LOD;
      lodreg = constant(c, s, 0.0f);
      mesa_logw_once("sgx: a texture sampled in a program whose branches differ between "
                     "pixels: level 0");
   }
sample:
   d = block(c, 4, 4);
   if (c->fs->blend.tex_f16 >> tex->texture_index & 1) {
      /* (M43) a copy of half floats: four F32 back, as they are */
      emit(c, smp(USSE_SMP_F32, USSE_SMP_COORD_F32, treg(c, d), coords,
                  usse_reg(USSE_SA, c->sampler_sa + 4 * c->slot_of_unit[tex->texture_index]),
                  mode, lodreg));
      emit(c, USSE_WDF0);
   } else {
      /* the texel as it is, four bytes in one register (the copy it reads
       * is always RGBA8), then two VPCKs to F32 0..1 -- not four F32s
       * scaled by 1/255 one by one (M25) */
      struct usse_reg raw = treg(c, scratch_take(c, s));

      emit(c, smp(USSE_SMP_RAW, USSE_SMP_COORD_F32, raw, coords,
                         usse_reg(USSE_SA, c->sampler_sa + 4 * c->slot_of_unit[tex->texture_index]),
                         mode, lodreg));
      emit(c, USSE_WDF0);
      if (c->fs->blend.tex_depth >> tex->texture_index & 1) {
         /* a depth texture's texel is F32 (M37): d, 0, 0, 1 through the
          * view's swizzle (a shadow lookup's comparison has its own) */
         const uint8_t *swz = c->fs->blend.depth_swizzle[tex->texture_index];
         bool shadow_done = c->fs->blend.tex_shadow >> tex->texture_index & 1;

         for (unsigned i = 0; i < 4; i++) {
            unsigned w = shadow_done ? PIPE_SWIZZLE_X : swz[i];

            if (w == PIPE_SWIZZLE_X)
               emit(c, usse_fmov(treg(c, d + i), raw));
            else
               emit(c, usse_fmov(treg(c, d + i), constant(c, s, w == PIPE_SWIZZLE_W ||
                                                                 w == PIPE_SWIZZLE_1 ? 1.0f : 0.0f)));
         }
      } else {
         emit(c, usse_unpack_unorm8(treg(c, d), raw, 0));
         emit(c, usse_unpack_unorm8(treg(c, d + 2), raw, 2));
      }
   }
   c->smp = true;
out:
   for (unsigned i = 0; i < 4; i++) {
      c->loc[id + i] = treg(c, d + i);
      c->owned[id + i] = i < tex->def.num_components && c->last_use[id + i] >= 0;
      if (!c->owned[id + i])
         give_back(c, d + i);
   }
}

/* a varying the vertex side hands over as it does the generic ones: the
 * colours, fog, texture coordinates -- and the back colours (M37: st's
 * nir_lower_two_sided_color picks them by gl_FrontFacing in the program) */
static bool
colour_or_generic(int slot)
{
   return slot >= VARYING_SLOT_VAR0 ||
          (slot >= VARYING_SLOT_COL0 && slot <= VARYING_SLOT_TEX7) ||
          slot == VARYING_SLOT_BFC0 || slot == VARYING_SLOT_BFC1;
}

/* a fragment shader input's varying slot, -1 if it is not a varying read
 * at a constant offset */
static int
input_slot(nir_intrinsic_instr *in)
{
   nir_src *offset;

   if (in->intrinsic == nir_intrinsic_load_frag_coord)
      return VARYING_SLOT_POS;
   if (in->intrinsic != nir_intrinsic_load_input)
      return -1;
   offset = nir_get_io_offset_src(in);
   if (!nir_src_is_const(*offset))
      return -1;
   return nir_intrinsic_io_semantics(in).location + nir_src_as_uint(*offset);
}

/* A lookup the PDS can make (M35): a 2D texture, the level of detail its
 * own, at x and y of a varying as the PDS iterates it -- what iOS's driver
 * does for them (corpus s00..s04, s11).  Its varying's slot. */
static int
fixed_index(const struct comp *c, const nir_tex_instr *tex)
{
   for (unsigned i = 0; i < c->nfixed; i++)
      if (c->fixed[i] == tex)
         return i;
   return -1;
}

static int
fetch_slot(const struct comp *c, nir_tex_instr *tex, unsigned *shift)
{
   int coord = nir_tex_instr_src_index(tex, nir_tex_src_coord), slot = -1;

   /* (a rectangle texture's: when the vertex side scales the coordinates) */
   if (tex->op != nir_texop_tex || tex->is_shadow || tex->is_array || tex->num_srcs != 1 ||
       (tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_EXTERNAL &&
        (tex->sampler_dim != GLSL_SAMPLER_DIM_RECT || fixed_index(c, tex) < 0)) ||
       coord < 0 || tex->coord_components != 2 || tex->texture_index >= MAX_UNITS)
      return -1;
   for (unsigned i = 0; i < 2; i++) {
      nir_scalar x = nir_scalar_chase_movs(nir_get_scalar(tex->src[coord].src.ssa, i));
      nir_intrinsic_instr *in;
      int at;

      if (!nir_def_is_intrinsic(x.def) ||
          (in = nir_def_as_intrinsic(x.def))->intrinsic != nir_intrinsic_load_input)
         return -1;
      at = input_slot(in);
      /* (M46) x and y, or two components further on (SGX_FIX_SHIFT) */
      if (!i)
         *shift = nir_intrinsic_component(in) + x.comp;
      if (at < 0 || !colour_or_generic(at) || *shift > 2 ||
          nir_intrinsic_component(in) + x.comp != *shift + i || (i && at != slot) ||
          (*shift && fixed_index(c, tex) >= 0))
         return -1;
      slot = at;
   }
   return slot;
}

/* ---- coordinates the vertex side makes ready (M39) ------------------------
 *
 * A projective lookup's coordinates (texture2DProj, the fixed function's
 * TXP: x and y times 1 / z or w, NIR's lower_txp) and a rectangle
 * texture's (x and y times 1 / its size, load_texture_scale), at a varying
 * that nothing else reads: the lookup is made at the varying's x and y as
 * they are, the PDS's -- its projective kind divides them -- and the
 * vertex side does the rest to the varying (SGX_FIX_*: sgx_fs.vary_fix).
 * xfwm4's composition, the fixed function's texture2DRect of TEX0 /
 * TEX0.w, is one texel then. */

/* a varying's component, as a load_input's scalar: its slot and which */
static bool
input_component(nir_scalar s, int *slot, unsigned *comp)
{
   nir_intrinsic_instr *in;
   int at;

   if (!nir_scalar_is_intrinsic(s) ||
       (in = nir_def_as_intrinsic(s.def))->intrinsic != nir_intrinsic_load_input ||
       (at = input_slot(in)) < 0 || !colour_or_generic(at) || (*slot >= 0 && at != *slot))
      return false;
   *slot = at;
   *comp = nir_intrinsic_component(in) + s.comp;
   return true;
}

/* coordinate i of tex, a product: of the varying's component i (bit 0 of
 * have), the texture's scale's i (bit 1), 1 / the varying's z or w (bit 2,
 * which in *div) -- each once, nothing else */
static bool
coord_factors(nir_scalar s, unsigned i, const nir_tex_instr *tex, unsigned *have, int *slot,
              unsigned *div, unsigned depth)
{
   unsigned comp;

   s = nir_scalar_chase_movs(s);
   if (depth > 4)
      return false;
   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_fmul)
      return coord_factors(nir_scalar_chase_alu_src(s, 0), i, tex, have, slot, div, depth + 1) &&
             coord_factors(nir_scalar_chase_alu_src(s, 1), i, tex, have, slot, div, depth + 1);
   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_frcp) {
      if ((*have & 4) ||
          !input_component(nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0)), slot, &comp) ||
          comp < 2 || comp > 3 || (*div && *div != comp))
         return false;
      *div = comp;
      *have |= 4;
      return true;
   }
   if (nir_scalar_is_intrinsic(s) &&
       nir_def_as_intrinsic(s.def)->intrinsic == nir_intrinsic_load_texture_scale) {
      nir_intrinsic_instr *in = nir_def_as_intrinsic(s.def);

      if ((*have & 2) || tex->sampler_dim != GLSL_SAMPLER_DIM_RECT ||
          !nir_src_is_const(in->src[0]) || nir_src_as_uint(in->src[0]) != tex->texture_index ||
          s.comp != i)
         return false;
      *have |= 2;
      return true;
   }
   if ((*have & 1) || !input_component(s, slot, &comp) || comp != i)
      return false;
   *have |= 1;
   return true;
}

/* def's every use, through ALU instructions, ends in the coordinates of
 * one of the lookups tex[] */
static bool
feeds_only(nir_def *def, nir_tex_instr *const *tex, unsigned n, unsigned depth)
{
   if (depth > 6)
      return false;
   nir_foreach_use_including_if(src, def) {
      nir_instr *p;
      bool ok = false;

      if (nir_src_is_if(src))
         return false;
      p = nir_src_use_instr(src);
      if (p->type == nir_instr_type_alu) {
         if (!feeds_only(&nir_instr_as_alu(p)->def, tex, n, depth + 1))
            return false;
         continue;
      }
      for (unsigned k = 0; k < n && !ok; k++)
         ok = p == &tex[k]->instr;
      if (!ok)
         return false;
   }
   return true;
}

static void
lower_fetch_coords(struct comp *c, nir_shader *s, nir_function_impl *impl)
{
   nir_tex_instr *cand[SGX_FRAME_MAX_FETCH];
   int cand_slot[SGX_FRAME_MAX_FETCH];
   uint8_t cand_fix[SGX_FRAME_MAX_FETCH];
   unsigned ncand = 0, nplain = 0;
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_tex_instr *tex;
         unsigned have[2] = { 0, 0 }, div = 0, fix;
         int coord, slot = -1;

         if (instr->type != nir_instr_type_tex)
            continue;
         tex = nir_instr_as_tex(instr);
         coord = nir_tex_instr_src_index(tex, nir_tex_src_coord);
         if (tex->op != nir_texop_tex || tex->is_shadow || tex->is_array ||
             tex->num_srcs != 1 || coord < 0 || tex->coord_components != 2 ||
             tex->texture_index >= MAX_UNITS ||
             ((c->fs->blend.tex_depth | c->fs->blend.tex_f16) >> tex->texture_index & 1) ||
             (tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
              tex->sampler_dim != GLSL_SAMPLER_DIM_EXTERNAL &&
              tex->sampler_dim != GLSL_SAMPLER_DIM_RECT))
            continue;
         for (unsigned i = 0; i < 2; i++)
            if (!coord_factors(nir_get_scalar(tex->src[coord].src.ssa, i), i, tex, &have[i],
                               &slot, &div, 0))
               have[0] = 0;
         if (!(have[0] & 1) || !(have[1] & 1) || ((have[0] ^ have[1]) & 6) ||
             (tex->sampler_dim == GLSL_SAMPLER_DIM_RECT && !(have[0] & 2)) || c->flat[slot])
            continue;
         fix = (have[0] & 2 ? SGX_FIX_SCALE : 0) | (have[0] & 4 ? div : 0);
         if (!fix) {
            nplain++;            /* the PDS's already */
            continue;
         }
         if (ncand == SGX_FRAME_MAX_FETCH)
            continue;
         cand[ncand] = tex;
         cand_slot[ncand] = slot;
         cand_fix[ncand++] = fix;
      }
   }
   for (unsigned k = 0; k < ncand; k++) {
      nir_tex_instr *same[SGX_FRAME_MAX_FETCH];
      nir_intrinsic_instr *first = NULL;
      unsigned n = 0;
      bool ok = cand[k] != NULL && nplain + c->nfixed < SGX_FRAME_MAX_FETCH;

      if (!cand[k])
         continue;
      /* every lookup of the varying the same (and the same texture's
       * scale), nothing else reading it */
      for (unsigned j = k; j < ncand; j++)
         if (cand[j] && cand_slot[j] == cand_slot[k]) {
            ok &= cand_fix[j] == cand_fix[k] &&
                  (!(cand_fix[k] & SGX_FIX_SCALE) ||
                   cand[j]->texture_index == cand[k]->texture_index);
            same[n++] = cand[j];
         }
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            nir_intrinsic_instr *in;

            if (!ok || instr->type != nir_instr_type_intrinsic ||
                (in = nir_instr_as_intrinsic(instr))->intrinsic != nir_intrinsic_load_input ||
                input_slot(in) != cand_slot[k])
               continue;
            ok = feeds_only(&in->def, same, n, 0) && nir_intrinsic_component(in) == 0 &&
                 nir_src_is_const(*nir_get_io_offset_src(in));
            if (!first)
               first = in;
         }
      }
      ok &= first != NULL && c->nfixed + n + nplain <= SGX_FRAME_MAX_FETCH;
      for (unsigned j = k; j < ncand; j++) {
         if (!cand[j] || cand_slot[j] != cand_slot[k])
            continue;
         if (ok) {
            nir_tex_instr *tex = cand[j];
            nir_builder b = nir_builder_at(nir_before_instr(&tex->instr));
            nir_def *xy = nir_load_input(&b, 2, 32,
                                         nir_imm_int(&b, nir_src_as_uint(*nir_get_io_offset_src(first))),
                                         .base = nir_intrinsic_base(first), .component = 0,
                                         .dest_type = nir_intrinsic_dest_type(first),
                                         .io_semantics = nir_intrinsic_io_semantics(first));

            nir_src_rewrite(&tex->src[nir_tex_instr_src_index(tex, nir_tex_src_coord)].src, xy);
            c->fixed[c->nfixed] = tex;
            c->fixed_fix[c->nfixed++] = cand_fix[j];
            progress = true;
         }
         if (j != k)
            cand[j] = NULL;
      }
   }
   if (progress) {
      nir_progress(true, impl, nir_metadata_control_flow);
      NIR_PASS(_, s, nir_opt_dce);
   }
}

static bool
is_fetch(const struct comp *c, const nir_instr *instr)
{
   for (unsigned k = 0; k < c->nfetch; k++)
      if (&c->fetch[k]->instr == instr)
         return true;
   return false;
}

/* Before anything is emitted, a fragment shader's lookups the PDS makes
 * (M35), the varyings only they read, and the inputs
 * (the varyings iterated into the registers) in their order -- the
 * texels go after them */
static void
plan_inputs(struct comp *c, nir_function_impl *impl)
{
   bool read[VARYING_SLOT_MAX] = { false };

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         int slot;
         unsigned shift = 0;
         int fix;

         if (instr->type != nir_instr_type_tex || c->nfetch == SGX_FRAME_MAX_FETCH ||
             (slot = fetch_slot(c, nir_instr_as_tex(instr), &shift)) < 0 || c->flat[slot] ||
             ((c->fs->blend.tex_depth | c->fs->blend.tex_f16) >>
              nir_instr_as_tex(instr)->texture_index & 1))
            continue;
         fix = fixed_index(c, nir_instr_as_tex(instr));
         c->fetch_fix[c->nfetch] = fix < 0 ? SGX_FIX_SHIFT(shift) : c->fixed_fix[fix];
         c->fetch_slot[c->nfetch] = slot;
         c->fetch[c->nfetch++] = nir_instr_as_tex(instr);
      }
   }
   /* the varyings something besides the lookups reads */
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_intrinsic_instr *in;
         int slot;

         if (instr->type != nir_instr_type_intrinsic ||
             (slot = input_slot(in = nir_instr_as_intrinsic(instr))) < 0)
            continue;
         nir_foreach_use_including_if(src, &in->def)
            read[slot] |= nir_src_is_if(src) || !is_fetch(c, nir_src_use_instr(src));
      }
   }
   for (unsigned k = 0; k < c->nfetch; k++)
      c->fetch_only[c->fetch_slot[k]] = !read[c->fetch_slot[k]];
   /* (a lookup lower_fetch_coords() made ready is the PDS's, its varying
    * only the lookups') */
   for (unsigned i = 0; i < c->nfixed; i++) {
      bool ok = false;

      for (unsigned k = 0; k < c->nfetch && !ok; k++)
         ok = c->fetch[k] == c->fixed[i] && c->fetch_only[c->fetch_slot[k]];
      if (!ok)
         fail(c, "a lookup made ready for the PDS not its");
   }
   /* the inputs, as intrinsic() would number them */
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         int slot;

         if (instr->type != nir_instr_type_intrinsic ||
             (slot = input_slot(nir_instr_as_intrinsic(instr))) < 0 ||
             c->fetch_only[slot] || c->input_of_slot[slot] >= 0 ||
             c->colour_of_slot[slot] >= 0 || c->ninputs == SGX_FRAME_MAX_VARYINGS)
            continue;
         /* (two of the TA's colours: flat shading with two-sided colours
          * besides has its back ones smooth) */
         if (c->flat[slot] && c->ncolours < 2) {
            c->colour_slot[c->ncolours] = slot;
            c->colour_of_slot[slot] = c->ncolours++;
            continue;
         }
         c->fs->input_slot[c->ninputs] = slot;
         c->input_of_slot[slot] = c->ninputs++;
      }
   }
}

/* Before anything is emitted: how many uniform words the shader reads (the
 * texture states go after them) and a slot for each texture unit. */
static void
scan(struct comp *c, nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            unsigned at;

            if (in->intrinsic == nir_intrinsic_load_ubo) {
               /* (M43) a uniform buffer: its address in sa.  The uniforms
                * are load_uniform's (lower_uniforms_to_ubo is off): block
                * k is the state tracker's constant buffer k + 1 */
               if (!nir_src_is_const(in->src[0]) ||
                   nir_src_as_uint(in->src[0]) + 1 >= SGX_FRAME_MAX_UBOS) {
                  fail(c, "a uniform buffer chosen by an index");
                  return;
               }
               c->ubo_mask |= 1u << (nir_src_as_uint(in->src[0]) + 1);
            } else if (in->intrinsic == nir_intrinsic_load_uniform &&
                !nir_src_is_const(in->src[0])) {
               /* an array read through an index: all of it (M21) */
               at = (nir_intrinsic_base(in) + nir_intrinsic_range(in)) * 4;
               c->uwords = MAX2(c->uwords, at);
            } else if (in->intrinsic == nir_intrinsic_load_uniform && uniform_word(c, in, &at)) {
               c->uwords = MAX2(c->uwords, at + in->def.num_components);
            }
            if (in->intrinsic == nir_intrinsic_terminate ||
                in->intrinsic == nir_intrinsic_terminate_if ||
                in->intrinsic == nir_intrinsic_demote ||
                in->intrinsic == nir_intrinsic_demote_if)
               c->kills = true;
            if (c->vs && in->intrinsic == nir_intrinsic_load_input &&
                nir_src_is_const(*nir_get_io_offset_src(in)))
               c->nattrs = MAX2(c->nattrs, nir_intrinsic_base(in) +
                                           nir_src_as_uint(*nir_get_io_offset_src(in)) + 1);
            if (c->vs && in->intrinsic == nir_intrinsic_load_instance_id)
               c->nattrs = MAX2(c->nattrs, c->instance_attr + 1);
            if (c->vs && c->nattrs > SGX_VS_MAX_ATTRIBS) {
               fail(c, "too many vertex attributes");
               return;
            }
            if (in->intrinsic == nir_intrinsic_load_texture_scale)
               c->scales = true;
            if (in->intrinsic == nir_intrinsic_load_blend_const_color_r_float ||
                in->intrinsic == nir_intrinsic_load_blend_const_color_g_float ||
                in->intrinsic == nir_intrinsic_load_blend_const_color_b_float ||
                in->intrinsic == nir_intrinsic_load_blend_const_color_a_float)
               c->blend_sa = 0;      /* placed below */
         } else if (instr->type == nir_instr_type_tex) {
            nir_tex_instr *tex = nir_instr_as_tex(instr);

            if (c->vs) {
               fail(c, "texture lookups in a vertex shader");
               return;
            }
            if (tex->op == nir_texop_txs || tex->op == nir_texop_query_levels ||
                tex->op == nir_texop_txf)
               c->sizes = true;
            if (tex->texture_index < MAX_UNITS && c->slot_of_unit[tex->texture_index] < 0) {
               if (c->nsamplers == SGX_FS_MAX_SAMPLERS) {
                  fail(c, "more than %u textures", SGX_FS_MAX_SAMPLERS);
                  return;
               }
               c->fs->sampler_unit[c->nsamplers] = tex->texture_index;
               c->slot_of_unit[tex->texture_index] = c->nsamplers++;
            }
         }
      }
   }
   /* sa: the uniforms, then a fragment shader's textures' state words (four
    * each, from a multiple of four) and the blend colour, a vertex shader's
    * constant attributes and its clip words -- 128 words at most.  Past that
    * the uniforms are in memory too (M32): the first ones still in sa, the
    * block's address after them */
   {
      unsigned nconst = 0, extra;

      for (unsigned a = 0; c->vs && a < c->nattrs; a++)
         nconst += SGX_ATTR_KIND(c->attr[a]) == SGX_ATTR_CONST;
      extra = c->vs ? 4 * nconst + 4 :
                      (c->nsamplers ? 3 + 4 * c->nsamplers : 0) + (c->blend_sa >= 0 ? 4 : 0) +
                      (c->scales ? 4 + 2 * c->nsamplers : 0) +
                      (c->sizes ? SGX_FS_SIZE_WORDS * c->nsamplers : 0);
      extra += util_bitcount(c->ubo_mask);
      c->ubuf = c->uwords + extra > 128;
      if (c->ubuf) {
         c->sa_uniforms = MIN2(c->uwords, (128 - extra - 4) & ~3u);
         c->ubuf_sa = c->sa_uniforms;
         c->nuniforms = c->ubuf_sa + 1;
      } else {
         c->sa_uniforms = c->nuniforms = c->uwords;
      }
      /* (M43) the uniform buffers' addresses */
      u_foreach_bit(k, c->ubo_mask)
         c->ubo_sa[k] = c->nuniforms++;
   }
   c->sampler_sa = align(c->nuniforms, 4);
   c->pa_base = 4 * MAX2(c->nattrs, 1);
   /* a vertex shader's attributes that are constants (M26): four sa words
    * each after the uniforms */
   for (unsigned a = 0; c->vs && a < c->nattrs; a++)
      if (SGX_ATTR_KIND(c->attr[a]) == SGX_ATTR_CONST) {
         c->vs->attr_sa[a] = c->nuniforms;
         c->nuniforms += 4;
      }
   if (c->scales)
      c->scale_sa = c->sampler_sa + 4 * c->nsamplers;
   if (c->sizes)
      c->size_sa = c->scales ? c->scale_sa + 2 * c->nsamplers : c->sampler_sa + 4 * c->nsamplers;
   if (c->blend_sa >= 0)
      c->blend_sa = c->sizes ? c->size_sa + SGX_FS_SIZE_WORDS * c->nsamplers :
                    c->scales ? align(c->scale_sa + 2 * c->nsamplers, 4) :
                                c->sampler_sa + 4 * c->nsamplers;
}

static unsigned
type_size_vec4(const struct glsl_type *type, bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

/* the constant buffer word a uniform load starts at; false (and fail) if
 * it is not one we take */
static bool
uniform_word(struct comp *c, nir_intrinsic_instr *in, unsigned *at)
{
   /* vec4 slots (the screen does not pack uniforms) */
   if (!nir_src_is_const(in->src[0])) {
      fail(c, "an indirect uniform");
      return false;
   }
   *at = (nir_intrinsic_base(in) + nir_src_as_uint(in->src[0])) * 4;
   return true;
}

/* A uniform array's element through an index (M21): index1 = its first
 * sa word -- 4 x the offset + the array's base (M44: integers; a float's
 * low bits of 2^23 + it before) -- then each word read through index1 by
 * a 32-bit move, as iOS's c04_loop_break reads its array */
static struct usse_reg
imm_or_constant(struct comp *c, uint32_t v, struct scratch *s)
{
   return v < 128 ? usse_reg(USSE_IMM, v) : constant_bits(c, s, v);
}

static void
indirect_uniform(struct comp *c, nir_intrinsic_instr *in)
{
   unsigned id = in->def.index * 4, base = nir_intrinsic_base(in) * 4;
   struct operand off = resolve(nir_get_scalar(in->src[0].ssa, 0));
   struct scratch s = { 0 };
   struct usse_reg t = treg(c, scratch_take(c, &s)), ro = word(c, off, &s);

   emit(c, usse_imad(t, ro, usse_reg(USSE_IMM, 4), imm_or_constant(c, base, &s), true));
   emit(c, usse_vbw_and(usse_reg(USSE_INDEX, 1), t, 0xffff));
   for (unsigned i = 0; i < in->def.num_components; i++) {
      unsigned r;

      if (c->last_use[id + i] < 0)
         continue;
      r = take(c);
      c->loc[id + i] = treg(c, r);
      c->owned[id + i] = true;
      emit(c, usse_vbw_or(treg(c, r), usse_reg(USSE_IDX1, 3 << 5 | i), 0));
   }
   scratch_give_back(c, &s);
}

/* Uniform words from memory (M32): VLDST of the value's words from word
 * at of the block -- through an index, at + 4 x the offset, with 4 in the
 * high half (4 bytes a word) -- into temporaries in a row, then WDF0 */
static void
memory_uniform(struct comp *c, nir_intrinsic_instr *in, unsigned at, bool indexed)
{
   unsigned id = in->def.index * 4, n = in->def.num_components, r = block(c, n, 1);
   struct scratch s = { 0 };

   ireg_barrier(c);

   if (indexed) {
      struct operand off = resolve(nir_get_scalar(in->src[0].ssa, 0));
      struct usse_reg t = treg(c, scratch_take(c, &s)), ro = word(c, off, &s);

      emit(c, usse_imad(t, ro, usse_reg(USSE_IMM, 4), imm_or_constant(c, at, &s), true));
      emit(c, usse_vbw_or_rot(t, t, 4, 16));
      emit(c, usse_ldr_reg(treg(c, r), c->ubuf_sa, t, n));
   } else if (at < 128) {
      emit(c, usse_ldr_imm(treg(c, r), c->ubuf_sa, at, n));
   } else {
      struct usse_reg t = treg(c, scratch_take(c, &s));

      emit(c, usse_limm(t, 4u << 16 | at));
      emit(c, usse_ldr_reg(treg(c, r), c->ubuf_sa, t, n));
   }
   emit(c, USSE_WDF0);
   scratch_give_back(c, &s);
   for (unsigned i = 0; i < n; i++) {
      c->loc[id + i] = treg(c, r + i);
      c->owned[id + i] = c->last_use[id + i] >= 0;
      if (!c->owned[id + i])
         give_back(c, r + i);
   }
}

/* (M43) a uniform buffer's words (ARB_uniform_buffer_object): VLDST from
 * the buffer's address in sa word ubo_sa[k], at the offset in bytes --
 * a constant, or the program's (a quarter of it the words) */
static void
ubo_load(struct comp *c, nir_intrinsic_instr *in, unsigned k)
{
   unsigned id = in->def.index * 4, n = in->def.num_components, r = block(c, n, 1);
   unsigned sa = c->ubo_sa[k];
   struct scratch s = { 0 };

   ireg_barrier(c);

   if (nir_src_is_const(in->src[1])) {
      unsigned at = nir_src_as_uint(in->src[1]) / 4;

      if (at < 128) {
         emit(c, usse_ldr_imm(treg(c, r), sa, at, n));
      } else {
         struct usse_reg t = treg(c, scratch_take(c, &s));

         emit(c, usse_limm(t, 4u << 16 | at));
         emit(c, usse_ldr_reg(treg(c, r), sa, t, n));
      }
   } else {
      struct operand off = resolve(nir_get_scalar(in->src[1].ssa, 0));
      struct usse_reg t = treg(c, scratch_take(c, &s));

      emit(c, usse_vbw_imm(USSE_VBW_SHR, t, word(c, off, &s), 2, 0));
      emit(c, usse_vbw_or_rot(t, t, 4, 16));
      emit(c, usse_ldr_reg(treg(c, r), sa, t, n));
   }
   emit(c, USSE_WDF0);
   scratch_give_back(c, &s);
   for (unsigned i = 0; i < n; i++) {
      c->loc[id + i] = treg(c, r + i);
      c->owned[id + i] = c->last_use[id + i] >= 0;
      if (!c->owned[id + i])
         give_back(c, r + i);
   }
}

static void tile_read(struct comp *c, unsigned d);

static void
intrinsic(struct comp *c, nir_intrinsic_instr *in)
{
   nir_src *offset;
   unsigned at, id = in->def.index * 4;

   switch (in->intrinsic) {
   case nir_intrinsic_load_instance_id:
      /* Raw integer bits, including for i2f32. The single-word F32
       * fetch leaves x untouched in vs_prologue(). */
      at = c->instance_attr;
      if (!c->vs || at >= c->nattrs || in->def.bit_size != 32) {
         fail(c, "no instance ID attribute");
         return;
      }
      c->loc[id] = SGX_ATTR_KIND(c->attr[at]) == SGX_ATTR_CONST ?
                   usse_reg(USSE_SA, c->vs->attr_sa[at]) : usse_reg(USSE_PA, 4 * at);
      return;
   case nir_intrinsic_load_frag_coord:
   case nir_intrinsic_load_input: {
      unsigned slot, comp = 0;

      if (c->vs) {
         /* attribute n (its vertex element) where the fetch put it -- four
          * words from pa4n, vs_prologue() made floats -- or, a constant,
          * in sa */
         offset = nir_get_io_offset_src(in);
         if (in->intrinsic != nir_intrinsic_load_input || !nir_src_is_const(*offset)) {
            fail(c, "an indirect attribute");
            return;
         }
         at = nir_intrinsic_base(in) + nir_src_as_uint(*offset);
         if (at >= SGX_VS_MAX_ATTRIBS) {
            fail(c, "attribute %u", at);
            return;
         }
         if (at >= c->nattrs) {
            fail(c, "attribute %u read but not found", at);
            return;
         }
         for (unsigned i = 0; i < in->def.num_components; i++)
            c->loc[id + i] = SGX_ATTR_KIND(c->attr[at]) == SGX_ATTR_CONST ?
                             usse_reg(USSE_SA, c->vs->attr_sa[at] + nir_intrinsic_component(in) + i) :
                             usse_reg(USSE_PA, 4 * at + nir_intrinsic_component(in) + i);
         return;
      }
      if (in->intrinsic == nir_intrinsic_load_frag_coord) {
         /* the PDS iterates the pixel's position like a varying */
         slot = VARYING_SLOT_POS;
      } else {
         offset = nir_get_io_offset_src(in);
         if (!nir_src_is_const(*offset)) {
            fail(c, "an indirect varying");
            return;
         }
         slot = nir_intrinsic_io_semantics(in).location + nir_src_as_uint(*offset);
         comp = nir_intrinsic_component(in);
         if (!colour_or_generic(slot)) {
            fail(c, "input %s", gl_varying_slot_name_for_stage(slot, MESA_SHADER_FRAGMENT));
            return;
         }
      }
      if (c->fetch_only[slot]) {
         /* read by the PDS's lookups only (M35): not in the registers */
         for (unsigned i = 0; i < in->def.num_components; i++)
            c->loc[id + i] = usse_reg(USSE_PA, 0);
         return;
      }
      if (c->colour_of_slot[slot] >= 0) {
         /* one of the TA's colours (M37): its bytes, unpacked as o0's are
          * for blending */
         struct usse_reg raw = usse_reg(USSE_PA, 4 * c->ninputs + c->colour_of_slot[slot]);
         unsigned d = block(c, 4, 4);

         emit(c, usse_unpack_unorm8(treg(c, d), raw, 0));
         emit(c, usse_unpack_unorm8(treg(c, d + 2), raw, 2));
         for (unsigned i = 0; i < 4; i++) {
            bool mine = i >= comp && i < comp + in->def.num_components;

            if (mine) {
               c->loc[id + i - comp] = treg(c, d + i);
               c->owned[id + i - comp] = c->last_use[id + i - comp] >= 0;
            }
            if (!mine || c->last_use[id + i - comp] < 0)
               give_back(c, d + i);
         }
         return;
      }
      if (c->input_of_slot[slot] < 0) {
         if (c->ninputs == SGX_FRAME_MAX_VARYINGS) {
            fail(c, "more than %u varyings", SGX_FRAME_MAX_VARYINGS);
            return;
         }
         c->fs->input_slot[c->ninputs] = slot;
         c->input_of_slot[slot] = c->ninputs++;
      }
      at = 4 * c->input_of_slot[slot] + comp;
      for (unsigned i = 0; i < in->def.num_components; i++)
         c->loc[id + i] = usse_reg(USSE_PA, at + i);
      return;
   }
   case nir_intrinsic_load_uniform:
      if (!nir_src_is_const(in->src[0])) {
         /* (in sa when all of the array is) */
         if (c->ubuf && (nir_intrinsic_base(in) + nir_intrinsic_range(in)) * 4 > c->sa_uniforms)
            memory_uniform(c, in, nir_intrinsic_base(in) * 4, true);
         else
            indirect_uniform(c, in);
         return;
      }
      if (!uniform_word(c, in, &at))
         return;
      if (at + in->def.num_components > c->sa_uniforms) {
         memory_uniform(c, in, at, false);
         return;
      }
      for (unsigned i = 0; i < in->def.num_components; i++)
         c->loc[id + i] = usse_reg(USSE_SA, at + i);
      return;
   case nir_intrinsic_load_ubo:
      /* (M43: block k, constant buffer k + 1 -- scan()) */
      ubo_load(c, in, nir_src_as_uint(in->src[0]) + 1);
      return;
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_fine:
   case nir_intrinsic_ddy_coarse: {
      /* the difference across the pixel's 2x2 block (M33; scalar: the
       * screen's scalarize_ddx) */
      struct scratch sc = { 0 };
      struct usse_reg a = get(c, resolve(nir_get_scalar(in->src[0].ssa, 0)),
                              TAKES_LANE_Y | TAKES_SA, &sc);
      bool x = in->intrinsic == nir_intrinsic_ddx || in->intrinsic == nir_intrinsic_ddx_fine ||
               in->intrinsic == nir_intrinsic_ddx_coarse;

      emit(c, usse_fop(x ? USSE_NMAD_DSX : USSE_NMAD_DSY, define(c, &in->def), a, a));
      scratch_give_back(c, &sc);
      c->derivatives = true;
      return;
   }
   case nir_intrinsic_decl_reg:
      /* a phi web's register (M20): a temporary a component, the whole
       * program long */
      if (nir_intrinsic_num_array_elems(in) || nir_intrinsic_bit_size(in) != 32) {
         fail(c, "an array register");
         return;
      }
      for (unsigned i = 0; i < nir_intrinsic_num_components(in); i++)
         /* move_into and the load's scalar VMOV take either lane. */
         c->loc[id + i] = treg(c, block(c, 1, c->pack_lanes ? 1 : 2));
      return;
   case nir_intrinsic_store_reg: {
      unsigned reg = in->src[1].ssa->index * 4, mask = nir_intrinsic_write_mask(in);
      struct scratch sc = { 0 };

      for (unsigned i = 0; i < in->src[0].ssa->num_components; i++) {
         if (mask & 1 << i)
            move_into(c, c->loc[reg + i], resolve(nir_get_scalar(in->src[0].ssa, i)), &sc);
         scratch_give_back(c, &sc);
      }
      return;
   }
   case nir_intrinsic_load_reg: {
      /* a copy: the register changes while the value may still be read */
      unsigned reg = in->src[0].ssa->index * 4;

      for (unsigned i = 0; i < in->def.num_components; i++) {
         unsigned r;

         if (c->last_use[id + i] < 0)
            continue;
         r = block(c, 1, c->pack_lanes ? 1 : 2);
         c->loc[id + i] = treg(c, r);
         c->owned[id + i] = true;
         emit(c, usse_fmov(treg(c, r), c->loc[reg + i]));
      }
      return;
   }
   case nir_intrinsic_store_output: {
      unsigned loc = nir_intrinsic_io_semantics(in).location;
      unsigned mask = nir_intrinsic_write_mask(in), comp = nir_intrinsic_component(in);

      if (c->depth) {
         fail(c, "an output written in control flow");
         return;
      }

      if (c->vs) {
         int k = -1;

         /* the position, or a varying the fragment shader reads; the rest
          * (the point size, varyings nobody reads) go nowhere */
         loc += nir_src_as_uint(*nir_get_io_offset_src(in));
         /* (M46: a varying the fragment shader reads twice, once moved --
          * SGX_FIX_SHIFT -- goes to each) */
         for (int j = -1; j < (int)c->nvaryings; j++) {
            k = j < 0 ? (loc == VARYING_SLOT_POS ? 0 : -1) :
                        c->varying_slot[j] == loc ? 1 + j : -1;
            for (unsigned i = 0; k >= 0 && i < in->src[0].ssa->num_components; i++) {
               struct operand o;

               if (!(mask & 1 << i) || comp + i >= 4)
                  continue;
               o = resolve(nir_get_scalar(in->src[0].ssa, i));
               c->have_vout[k][comp + i] = true;
               /* (the position, and a varying the vertex side does more to:
                * at the end, vertex_output()) */
               if (k == 0 || (c->vary_fix && c->vary_fix[k - 1])) {
                  c->vout[k][comp + i] = o;
               } else {
                  /* a varying straight into its output register: kept until
                   * the end, eight vec4s took more temporaries than there
                   * are (M30) */
                  struct scratch sc = { 0 };

                  if (!o.is_const && !o.neg && !o.abs &&
                      c->loc[o.id].bank == USSE_OUTPUT && c->loc[o.id].num == 4 * k + comp + i)
                     continue;  /* (made there: plan_vs_outputs) */
                  move_into(c, usse_reg(USSE_OUTPUT, 4 * k + comp + i), o, &sc);
                  scratch_give_back(c, &sc);
               }
            }
         }
         return;
      }
      /* (M43) the second colour of dual-source blending: nir_lower_blend
       * took it into the blending; with no blending, nothing */
      if (nir_intrinsic_io_semantics(in).dual_source_blend_index)
         return;
      if (loc != FRAG_RESULT_COLOR && loc != FRAG_RESULT_DATA0) {
         fail(c, "output %s", gl_frag_result_name(loc));
         return;
      }
      for (unsigned i = 0; i < in->src[0].ssa->num_components; i++) {
         if (!(mask & 1 << i) || comp + i >= 4)
            continue;
         c->colour[comp + i] = resolve(nir_get_scalar(in->src[0].ssa, i));
         c->have_colour[comp + i] = true;
      }
      return;
   }
   case nir_intrinsic_load_output: {
      /* the colour the tile holds (blending, nir_lower_blend): o0's four
       * 8-bit channels into four temporaries */
      unsigned d;

      if (!nir_intrinsic_io_semantics(in).fb_fetch_output ||
          (nir_intrinsic_io_semantics(in).location != FRAG_RESULT_DATA0 &&
           nir_intrinsic_io_semantics(in).location != FRAG_RESULT_COLOR)) {
         fail(c, "reads an output");
         return;
      }
      d = block(c, 4, 2);
      {
         struct usse_reg src = usse_reg(USSE_OUTPUT, 0);

         if (c->fs->blend.rt_kind != SGX_RT_UNORM8) {
            tile_read(c, d);
         } else {
            emit(c, usse_unpack_unorm8(treg(c, d), src, 0));
            emit(c, usse_unpack_unorm8(treg(c, d + 2), src, 2));
         }
         for (unsigned i = 0; i < 4; i++) {
            c->loc[id + i] = treg(c, d + i);
            c->owned[id + i] = i < in->def.num_components && c->last_use[id + i] >= 0;
            if (!c->owned[id + i])
               give_back(c, d + i);
         }
      }
      return;
   }
   case nir_intrinsic_load_texture_scale: {
      unsigned unit = nir_src_is_const(in->src[0]) ? nir_src_as_uint(in->src[0]) : MAX_UNITS;

      if (unit >= MAX_UNITS || c->slot_of_unit[unit] < 0 || c->scale_sa < 0) {
         fail(c, "a texture's size for a texture not sampled");
         return;
      }
      c->loc[id] = usse_reg(USSE_SA, c->scale_sa + 2 * c->slot_of_unit[unit]);
      c->loc[id + 1] = usse_reg(USSE_SA, c->scale_sa + 2 * c->slot_of_unit[unit] + 1);
      return;
   }
   case nir_intrinsic_load_blend_const_color_r_float:
   case nir_intrinsic_load_blend_const_color_g_float:
   case nir_intrinsic_load_blend_const_color_b_float:
   case nir_intrinsic_load_blend_const_color_a_float:
      /* (the intrinsics are not in rgba order) */
      c->loc[id] = usse_reg(USSE_SA, c->blend_sa +
         (in->intrinsic == nir_intrinsic_load_blend_const_color_r_float ? 0 :
          in->intrinsic == nir_intrinsic_load_blend_const_color_g_float ? 1 :
          in->intrinsic == nir_intrinsic_load_blend_const_color_b_float ? 2 : 3));
      return;
   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
   case nir_intrinsic_demote:
   case nir_intrinsic_demote_if: {
      /* discard: the conditions gathered (or'ed: booleans 0 and ~0, M44)
       * into a temporary of its own (two: output() copies it to the odd
       * one, made 0.0 or 1.0 first), which output() tests */
      bool cond = in->intrinsic == nir_intrinsic_terminate_if ||
                  in->intrinsic == nir_intrinsic_demote_if;
      struct operand o = cond ? resolve(nir_get_scalar(in->src[0].ssa, 0)) :
                                (struct operand){ .is_const = true, .u = ~0u };
      struct scratch sc = { 0 };

      if (!c->fs || c->kill < 0) {
         fail(c, "discard in a vertex shader");
         break;
      }
      /* (kill is 0 from the program's start: a discard in a branch may
       * not run) */
      if (o.is_const) {
         if (o.u)
            emit(c, usse_limm(treg(c, c->kill), ~0u));
      } else {
         emit(c, usse_vbw(USSE_VBW_OR, treg(c, c->kill), treg(c, c->kill), word(c, o, &sc), false));
      }
      scratch_give_back(c, &sc);
      break;
   }
   case nir_intrinsic_load_front_face_fsign: {
      /* +1 front, -1 back, by the facing bit (iOS's v09_frontfacing) */
      struct usse_reg d = define(c, &in->def);

      emit(c, usse_limm(d, f32_bits(c->front_when_set ? -1.0f : 1.0f)));
      emit(c, usse_vtst_facing(0));
      emit(c, usse_limm_pred(d, f32_bits(c->front_when_set ? 1.0f : -1.0f), 1));
      break;
   }
   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_centroid:
   case nir_intrinsic_load_barycentric_sample:
      return;
   default:
      fail(c, "no %s yet", nir_intrinsic_infos[in->intrinsic].name);
      return;
   }
}

static bool
is_derivative(const nir_intrinsic_instr *in)
{
   switch (in->intrinsic) {
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_fine:
   case nir_intrinsic_ddy_coarse:
      return true;
   default:
      return false;
   }
}

/* what an instruction reads, for liveness: f(c, operand) for each */
static void
for_each_read(struct comp *c, nir_instr *instr, void (*f)(struct comp *, struct operand, int),
              int index)
{
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);

      if (alu->op == nir_op_mov || alu->op == nir_op_fneg || alu->op == nir_op_fabs ||
          nir_op_is_vec(alu->op))
         return;
      /* (M47: a vector instruction's every component) */
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
         for (unsigned k = 0; k < nir_ssa_alu_instr_src_components(alu, i); k++)
            f(c, resolve(nir_get_scalar(alu->src[i].src.ssa, alu->src[i].swizzle[k])), index);
   } else if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);

      if (in->intrinsic == nir_intrinsic_store_output)
         for (unsigned i = 0; i < in->src[0].ssa->num_components; i++)
            f(c, resolve(nir_get_scalar(in->src[0].ssa, i)), index);
      if (in->intrinsic == nir_intrinsic_terminate_if ||
          in->intrinsic == nir_intrinsic_demote_if || is_derivative(in))
         f(c, resolve(nir_get_scalar(in->src[0].ssa, 0)), index);
      if (in->intrinsic == nir_intrinsic_store_reg)
         for (unsigned i = 0; i < in->src[0].ssa->num_components; i++)
            f(c, resolve(nir_get_scalar(in->src[0].ssa, i)), index);
      if (in->intrinsic == nir_intrinsic_load_uniform && !nir_src_is_const(in->src[0]))
         f(c, resolve(nir_get_scalar(in->src[0].ssa, 0)), index);
      if (in->intrinsic == nir_intrinsic_load_ubo && !nir_src_is_const(in->src[1]))
         f(c, resolve(nir_get_scalar(in->src[1].ssa, 0)), index);
   } else if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);

      for (unsigned i = 0; i < tex->num_srcs; i++) {
         if (tex->src[i].src_type == nir_tex_src_coord) {
            for (unsigned k = 0; k < MIN2(tex->src[i].src.ssa->num_components, 3); k++)
               f(c, tex_operand(tex, i, k), index);
         } else if (tex->src[i].src_type == nir_tex_src_bias ||
                    tex->src[i].src_type == nir_tex_src_lod) {
            f(c, tex_operand(tex, i, 0), index);
         }
      }
   }
}

static void
note_use(struct comp *c, struct operand o, int index)
{
   if (o.is_const)
      return;
   /* read in a loop it was made before: alive until that loop's end (the
    * outermost such), every iteration reads it */
   for (unsigned i = 0; i < c->nactive; i++)
      if (c->active[i].start > c->def_at[o.id / 4]) {
         index = MAX2(index, c->active[i].end);
         break;
      }
   c->last_use[o.id] = MAX2(c->last_use[o.id], index);
}

static void
release(struct comp *c, struct operand o, int index)
{
   /* the colour's values stay until output() has moved them */
   if (c->have_colour[0] || c->have_colour[1] || c->have_colour[2] || c->have_colour[3])
      for (unsigned i = 0; i < 4; i++)
         if (c->have_colour[i] && !c->colour[i].is_const && c->colour[i].id == o.id)
            return;
   /* and the position's until vertex_output() has, and those of the
    * varyings the vertex side does more to (M39) */
   for (unsigned k = 0; c->vs && k <= c->nvaryings; k++) {
      if (k && !(c->vary_fix && c->vary_fix[k - 1]))
         continue;
      for (unsigned i = 0; i < 4; i++)
         if (c->have_vout[k][i] && !c->vout[k][i].is_const && c->vout[k][i].id == o.id)
            return;
   }
   if (!o.is_const && c->last_use[o.id] == index && c->owned[o.id]) {
      give_back(c, c->loc[o.id].num - (c->vs ? c->pa_base : 0));
      c->owned[o.id] = false;
   }
}

/* GL's logic op (M37) as iOS's driver does it (es1 e03..e10): the colour
 * packed to bytes, then a VBW with the tile's (o0) -- `xor o0, pa0, o0`;
 * not x is `and c56, ~x`, c56 all ones.  The colour mask after it, on the
 * bytes (o0 is B G R A, as the target), and a discarded pixel keeps o0:
 * both through a temporary, the result moved or unpacked at the end. */
static void
logic_output(struct comp *c, unsigned base)
{
   const unsigned mask = c->fs->blend.colormask;
   const bool direct = c->kill < 0 && mask == 0xf;
   struct usse_reg src = treg(c, take(c)), t = treg(c, take(c));
   struct usse_reg o0 = usse_reg(USSE_OUTPUT, 0), ones = USSE_ALL_ONES;
   struct usse_reg r = direct ? o0 : t;
   uint64_t w;

   emit(c, usse_pack_unorm8_to(src, treg(c, base)));
   switch (c->logicop) {
   case PIPE_LOGICOP_CLEAR:         w = usse_vbw(USSE_VBW_XOR, r, o0, o0, false); break;
   case PIPE_LOGICOP_NOR:
      emit(c, usse_vbw(USSE_VBW_OR, t, src, o0, false));
      w = usse_vbw(USSE_VBW_AND, r, ones, t, true);
      break;
   case PIPE_LOGICOP_AND_INVERTED:  w = usse_vbw(USSE_VBW_AND, r, o0, src, true); break;
   case PIPE_LOGICOP_COPY_INVERTED: w = usse_vbw(USSE_VBW_AND, r, ones, src, true); break;
   case PIPE_LOGICOP_AND_REVERSE:   w = usse_vbw(USSE_VBW_AND, r, src, o0, true); break;
   case PIPE_LOGICOP_INVERT:        w = usse_vbw(USSE_VBW_AND, r, ones, o0, true); break;
   case PIPE_LOGICOP_XOR:           w = usse_vbw(USSE_VBW_XOR, r, src, o0, false); break;
   case PIPE_LOGICOP_NAND:
      emit(c, usse_vbw(USSE_VBW_AND, t, src, o0, false));
      w = usse_vbw(USSE_VBW_AND, r, ones, t, true);
      break;
   case PIPE_LOGICOP_AND:           w = usse_vbw(USSE_VBW_AND, r, src, o0, false); break;
   case PIPE_LOGICOP_EQUIV:
      emit(c, usse_vbw(USSE_VBW_XOR, t, src, o0, false));
      w = usse_vbw(USSE_VBW_AND, r, ones, t, true);
      break;
   case PIPE_LOGICOP_NOOP:          w = usse_vbw(USSE_VBW_OR, r, o0, o0, false); break;
   case PIPE_LOGICOP_OR_INVERTED:   w = usse_vbw(USSE_VBW_OR, r, o0, src, true); break;
   case PIPE_LOGICOP_COPY:          w = usse_vbw(USSE_VBW_OR, r, src, src, false); break;
   case PIPE_LOGICOP_OR_REVERSE:    w = usse_vbw(USSE_VBW_OR, r, src, o0, true); break;
   case PIPE_LOGICOP_OR:            w = usse_vbw(USSE_VBW_OR, r, src, o0, false); break;
   default:                         w = usse_vbw(USSE_VBW_OR, r, o0, o0, true); break;  /* SET */
   }
   if (direct) {
      emit(c, w | USSE_END);
      return;
   }
   emit(c, w);
   if (mask != 0xf) {
      /* t = (t & m) | (o0 & ~m), m the bytes of the channels written */
      struct usse_reg m = treg(c, take(c));
      uint32_t bytes = (mask & PIPE_MASK_R ? 0x00ff0000u : 0) |
                       (mask & PIPE_MASK_G ? 0x0000ff00u : 0) |
                       (mask & PIPE_MASK_B ? 0x000000ffu : 0) |
                       (mask & PIPE_MASK_A ? 0xff000000u : 0);

      emit(c, usse_limm(m, bytes));
      emit(c, usse_vbw(USSE_VBW_AND, t, t, m, false));
      emit(c, usse_vbw(USSE_VBW_AND, src, o0, m, true));
      emit(c, usse_vbw(USSE_VBW_OR, t, t, src, false));
   }
   if (c->kill < 0) {
      emit(c, usse_vbw_or(o0, t, 0) | USSE_END);
      return;
   }
   /* discarded: o0 as it was -- the result and the tile's unpacked, the
    * channels chosen, packed again (exact for bytes) */
   {
      unsigned d = block(c, 4, 2);

      emit(c, usse_vbw_imm(USSE_VBW_AND, treg(c, c->kill), treg(c, c->kill), 0x3f80, 16));
      emit(c, usse_fmov(treg(c, c->kill + 1), treg(c, c->kill)));
      emit(c, usse_unpack_unorm8(treg(c, base), t, 0));
      emit(c, usse_unpack_unorm8(treg(c, base + 2), t, 2));
      emit(c, usse_unpack_unorm8(treg(c, d), o0, 0));
      emit(c, usse_unpack_unorm8(treg(c, d + 2), o0, 2));
      for (unsigned i = 0; i < 4; i++) {
         usse_fmovc(&w, USSE_TEST_NE0, treg(c, base + i), treg(c, c->kill + (i & 1)),
                    treg(c, d + i), treg(c, base + i));
         emit(c, w);
      }
      emit(c, usse_pack_unorm8(0, treg(c, base)) | USSE_END);
   }
}

/* the colour: four registers in a row, packed into o0 */
/* (M43) the colour the tile holds, R G B A as F32 into d..d + 3 (d even),
 * for a target not of RGBA bytes: half floats (o0, o1 or o0 alone), F32
 * (o0, o1 or o0 alone); the channels it has not 0, alpha 1 */
static void
tile_read(struct comp *c, unsigned d)
{
   struct usse_reg o0 = usse_reg(USSE_OUTPUT, 0);

   switch (c->fs->blend.rt_kind) {
   case SGX_RT_F16X4:
      emit(c, usse_unpack_f16(treg(c, d), o0, 0));
      emit(c, usse_unpack_f16(treg(c, d + 2), o0, 2));
      return;
   case SGX_RT_F16X2:
      emit(c, usse_unpack_f16(treg(c, d), o0, 0));
      break;
   case SGX_RT_F32:
      emit(c, usse_fmov(treg(c, d), o0));
      emit(c, usse_limm(treg(c, d + 1), 0));
      break;
   default:
      emit(c, usse_fmov(treg(c, d), o0));
      emit(c, usse_fmov(treg(c, d + 1), usse_reg(USSE_OUTPUT, 1)));
      break;
   }
   emit(c, usse_limm(treg(c, d + 2), 0));
   emit(c, usse_limm(treg(c, d + 3), 0x3f800000));
}

static void emit_sop2(struct comp *c, struct usse_reg packed, struct usse_reg t1,
                      struct usse_reg t2);

static void
output(struct comp *c)
{
   struct scratch s = { 0 };
   unsigned base;

   if (!c->have_colour[0] && !c->have_colour[1] && !c->have_colour[2] && !c->have_colour[3]) {
      /* a colour mask of nothing (nir_lower_blend took the output away),
       * or a shader that writes no colour (depth alone, M35): o0 keeps the
       * tile's colour, as it came in (M23) */
      emit(c, USSE_NOP_END);
      return;
   }
   base = c->out_base >= 0 ? (unsigned)c->out_base : block(c, 4, 2);
   for (unsigned i = 0; i < 4; i++) {
      struct operand o = c->colour[i];

      if (!c->have_colour[i]) {
         o.is_const = true;
         o.c = i == 3 ? 1.0f : 0.0f;
         o.u = f32_bits(o.c);
      }
      /* (made where it goes already) */
      if (!o.is_const && !o.neg && !o.abs && c->colour_id[i] == (int)o.id &&
          c->loc[o.id].bank == USSE_TEMP && c->loc[o.id].num == treg(c, base + i).num)
         continue;
      move_into(c, treg(c, base + i), o, &s);
      scratch_give_back(c, &s);
   }
   if (c->logicop >= 0) {
      logic_output(c, base);
      return;
   }
   if (c->kill >= 0) {
      /* discarded: the pixel keeps the colour its tile holds (o0, as the
       * blending reads it) -- every draw is a translucent object, shaded in
       * order.  The hardware's own way, iOS's c00_discard (a punch-through
       * pass, two phases, `p1? KILL`), does not work here yet (M19). */
      unsigned d = block(c, 4, 2);

      /* (the booleans or'ed: 0.0 or 1.0, as the F32 tests below take it) */
      emit(c, usse_vbw_imm(USSE_VBW_AND, treg(c, c->kill), treg(c, c->kill), 0x3f80, 16));
      emit(c, usse_fmov(treg(c, c->kill + 1), treg(c, c->kill)));
      if (c->fs->blend.rt_kind != SGX_RT_UNORM8) {
         tile_read(c, d);
      } else {
         emit(c, usse_unpack_unorm8(treg(c, d), usse_reg(USSE_OUTPUT, 0), 0));
         emit(c, usse_unpack_unorm8(treg(c, d + 2), usse_reg(USSE_OUTPUT, 0), 2));
      }
      for (unsigned i = 0; i < 4; i++) {
         uint64_t w;

         usse_fmovc(&w, USSE_TEST_NE0, treg(c, base + i), treg(c, c->kill + (i & 1)),
                    treg(c, d + i), treg(c, base + i));
         emit(c, w);
      }
   }
   if (c->sop2) {
      struct usse_reg packed = treg(c, take(c));
      struct usse_reg t1 = c->sop2_pre_dst ? treg(c, take(c)) : packed;
      struct usse_reg t2 = c->sop2_post ? treg(c, take(c)) : packed;

      emit(c, usse_pack_unorm8_to(packed, treg(c, base)));
      emit_sop2(c, packed, t1, t2);
      return;
   }
   switch (c->fs->blend.rt_kind) {
   case SGX_RT_F16X4:
      emit(c, usse_pack_f16(usse_reg(USSE_OUTPUT, 0), treg(c, base), 0xf) | USSE_END);
      break;
   case SGX_RT_F16X2:
      emit(c, usse_pack_f16(usse_reg(USSE_OUTPUT, 0), treg(c, base), 0x3) | USSE_END);
      break;
   case SGX_RT_F32:
      emit(c, usse_fmov(usse_reg(USSE_OUTPUT, 0), treg(c, base)) | USSE_END);
      break;
   case SGX_RT_F32X2:
      emit(c, usse_pack_f32x2(usse_reg(USSE_OUTPUT, 0), treg(c, base)) | USSE_END);
      break;
   default:
      emit(c, usse_pack_unorm8(0, treg(c, base)) | USSE_END);
   }
}

/* A blend factor as SOP2 takes it, the source being SOP2's first operand
 * (src1, swapped: its second); false: not one it has (the constant's) */
static bool
sop2_colour_factor(unsigned f, bool swapped, uint8_t *sel, uint8_t *mod)
{
   unsigned src = swapped ? USSE_SOP2_SRC2 : USSE_SOP2_SRC1;
   unsigned dst = swapped ? USSE_SOP2_SRC1 : USSE_SOP2_SRC2;

   *mod = f >= PIPE_BLENDFACTOR_ZERO;
   switch (f) {
   case PIPE_BLENDFACTOR_ONE: *sel = USSE_SOP2_ZERO; *mod = 1; return true;
   case PIPE_BLENDFACTOR_ZERO: *sel = USSE_SOP2_ZERO; *mod = 0; return true;
   case PIPE_BLENDFACTOR_SRC_COLOR: case PIPE_BLENDFACTOR_INV_SRC_COLOR:
      *sel = src;
      return true;
   case PIPE_BLENDFACTOR_SRC_ALPHA: case PIPE_BLENDFACTOR_INV_SRC_ALPHA:
      *sel = src + 2;
      return true;
   case PIPE_BLENDFACTOR_DST_COLOR: case PIPE_BLENDFACTOR_INV_DST_COLOR:
      *sel = dst;
      return true;
   case PIPE_BLENDFACTOR_DST_ALPHA: case PIPE_BLENDFACTOR_INV_DST_ALPHA:
      *sel = dst + 2;
      return true;
   default:
      return false;
   }
}

static bool
sop2_alpha_factor(unsigned f, bool swapped, uint8_t *sel, uint8_t *mod)
{
   unsigned src = swapped ? USSE_SOP2_A_SRC2 : USSE_SOP2_A_SRC1;
   unsigned dst = swapped ? USSE_SOP2_A_SRC1 : USSE_SOP2_A_SRC2;

   *mod = f >= PIPE_BLENDFACTOR_ZERO;
   switch (f) {
   case PIPE_BLENDFACTOR_ONE: case PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE:
      *sel = USSE_SOP2_A_ZERO; *mod = 1; return true;
   case PIPE_BLENDFACTOR_ZERO: *sel = USSE_SOP2_A_ZERO; *mod = 0; return true;
   case PIPE_BLENDFACTOR_SRC_COLOR: case PIPE_BLENDFACTOR_INV_SRC_COLOR:
   case PIPE_BLENDFACTOR_SRC_ALPHA: case PIPE_BLENDFACTOR_INV_SRC_ALPHA:
      *sel = src;
      return true;
   case PIPE_BLENDFACTOR_DST_COLOR: case PIPE_BLENDFACTOR_INV_DST_COLOR:
   case PIPE_BLENDFACTOR_DST_ALPHA: case PIPE_BLENDFACTOR_INV_DST_ALPHA:
      *sel = dst;
      return true;
   default:
      return false;
   }
}

/* (M46) A colour mask of all three of R, G and B or none of them, alpha or
 * not, folded into the blending for SOP2: a channel kept is blended as the
 * tile's own (ZERO, ONE -- reverse subtract keeps it too, dst x 1 - src x 0),
 * and a draw not blended is ONE, ZERO.  One SOP2 then, where the mask had
 * the tile's colour unpacked, selected and packed in F32 (nir_lower_blend):
 * PPSSPP keeps the target's alpha -- the PSP's stencil -- in most of its
 * draws.  False: a mask SOP2 cannot do (some of R, G, B; nothing at all is
 * a program that leaves o0 as it is). */
static bool
fold_colormask(const struct sgx_blend_key *k, struct sgx_blend_key *out)
{
   const unsigned rgb = k->colormask & 7;
   const bool alpha = k->colormask & 8;

   *out = *k;
   if (k->colormask == 0xf)
      return true;
   if ((rgb != 0 && rgb != 7) || !k->colormask)
      return false;
   if (!out->enable) {
      out->enable = 1;
      out->rgb_func = out->alpha_func = PIPE_BLEND_ADD;
      out->rgb_src = out->alpha_src = PIPE_BLENDFACTOR_ONE;
      out->rgb_dst = out->alpha_dst = PIPE_BLENDFACTOR_ZERO;
   }
   if (!rgb) {
      if (out->rgb_func != PIPE_BLEND_REVERSE_SUBTRACT)
         out->rgb_func = PIPE_BLEND_ADD;
      out->rgb_src = PIPE_BLENDFACTOR_ZERO;
      out->rgb_dst = PIPE_BLENDFACTOR_ONE;
   }
   if (!alpha) {
      out->alpha_func = out->rgb_func == PIPE_BLEND_REVERSE_SUBTRACT ?
                        PIPE_BLEND_REVERSE_SUBTRACT : PIPE_BLEND_ADD;
      out->alpha_src = PIPE_BLENDFACTOR_ZERO;
      out->alpha_dst = PIPE_BLENDFACTOR_ONE;
   }
   out->colormask = 0xf;
   return true;
}

/* GL's blending as one SOP2 (M25): the colour and the tile's, 8 bits a
 * channel, as iOS blends -- not F32 arithmetic on the tile's colour
 * unpacked (nir_lower_blend), some 30 instructions more.  Not for the
 * blend colour's factors (sop2_plan's SOP2s around it, M46), a colour mask
 * (but those fold_colormask() makes blending, M46), or min/max with the
 * other channels' funcs not the same kind. */
static bool
sop2_blend(const struct sgx_blend_key *k, struct usse_sop2 *f, bool *swap)
{
   static const uint8_t op[] = {
      [PIPE_BLEND_ADD] = USSE_SOP2_ADD, [PIPE_BLEND_SUBTRACT] = USSE_SOP2_SUB,
      [PIPE_BLEND_REVERSE_SUBTRACT] = USSE_SOP2_SUB, [PIPE_BLEND_MIN] = USSE_SOP2_MIN,
      [PIPE_BLEND_MAX] = USSE_SOP2_MAX,
   };
   bool rev = k->rgb_func == PIPE_BLEND_REVERSE_SUBTRACT;
   unsigned rgb_src = k->rgb_src, rgb_dst = k->rgb_dst;
   unsigned alpha_src = k->alpha_src, alpha_dst = k->alpha_dst;

   if (!k->enable || k->colormask != 0xf || k->rgb_func > PIPE_BLEND_MAX ||
       k->alpha_func > PIPE_BLEND_MAX ||
       (k->alpha_func == PIPE_BLEND_REVERSE_SUBTRACT) != rev ||
       (rev && (rgb_src == PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE)))
      return false;
   /* min and max ignore the factors */
   if (k->rgb_func == PIPE_BLEND_MIN || k->rgb_func == PIPE_BLEND_MAX)
      rgb_src = rgb_dst = PIPE_BLENDFACTOR_ONE;
   if (k->alpha_func == PIPE_BLEND_MIN || k->alpha_func == PIPE_BLEND_MAX)
      alpha_src = alpha_dst = PIPE_BLENDFACTOR_ONE;
   *swap = rev;
   memset(f, 0, sizeof(*f));
   f->cop = op[k->rgb_func];
   f->aop = op[k->alpha_func];
   if (rgb_src == PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE)
      f->csel1 = USSE_SOP2_SRC_ALPHA_SAT;
   else if (!sop2_colour_factor(rgb_src, rev, rev ? &f->csel2 : &f->csel1,
                                rev ? &f->cmod2 : &f->cmod1))
      return false;
   /* (swapped: the source's factor goes with src2, the tile's with src1) */
   return sop2_colour_factor(rgb_dst, rev, rev ? &f->csel1 : &f->csel2,
                             rev ? &f->cmod1 : &f->cmod2) &&
          sop2_alpha_factor(alpha_src, rev, rev ? &f->asel2 : &f->asel1,
                            rev ? &f->amod2 : &f->amod1) &&
          sop2_alpha_factor(alpha_dst, rev, rev ? &f->asel1 : &f->asel2,
                            rev ? &f->amod1 : &f->amod2);
}

static bool
const_factor(unsigned f)
{
   return f == PIPE_BLENDFACTOR_CONST_COLOR || f == PIPE_BLENDFACTOR_CONST_ALPHA ||
          f == PIPE_BLENDFACTOR_INV_CONST_COLOR || f == PIPE_BLENDFACTOR_INV_CONST_ALPHA;
}

/* a SOP2 that multiplies src1 by the constant factors fc (its colour) and
 * fa (its alpha) -- 0: by one -- the packed blend colour being src2 */
static void
const_mul(struct usse_sop2 *f, unsigned fc, unsigned fa)
{
   memset(f, 0, sizeof(*f));
   f->cop = f->aop = USSE_SOP2_ADD;
   f->csel1 = !fc ? USSE_SOP2_ZERO :
              fc == PIPE_BLENDFACTOR_CONST_COLOR || fc == PIPE_BLENDFACTOR_INV_CONST_COLOR ?
              USSE_SOP2_SRC2 : USSE_SOP2_SRC2_ALPHA;
   f->cmod1 = !fc || fc >= PIPE_BLENDFACTOR_ZERO;        /* one, or 1 - the constant */
   f->asel1 = fa ? USSE_SOP2_A_SRC2 : USSE_SOP2_A_ZERO;
   f->amod1 = !fa || fa >= PIPE_BLENDFACTOR_ZERO;
   /* (src2's terms zero) */
}

/* the factors that read the source's alpha, colour; the tile's (an alpha
 * factor's colour is its alpha) */
static bool
reads_src_alpha(unsigned f, bool alpha)
{
   return f == PIPE_BLENDFACTOR_SRC_ALPHA || f == PIPE_BLENDFACTOR_INV_SRC_ALPHA ||
          (!alpha && f == PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE) ||
          (alpha && (f == PIPE_BLENDFACTOR_SRC_COLOR || f == PIPE_BLENDFACTOR_INV_SRC_COLOR));
}

static bool
reads_dst_alpha(unsigned f, bool alpha)
{
   return f == PIPE_BLENDFACTOR_DST_ALPHA || f == PIPE_BLENDFACTOR_INV_DST_ALPHA ||
          (!alpha && f == PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE) ||
          (alpha && (f == PIPE_BLENDFACTOR_DST_COLOR || f == PIPE_BLENDFACTOR_INV_DST_COLOR));
}

/* (M46) GL's blending as SOP2s, the blend colour's factors too: PPSSPP
 * blends the PSP's fixed colours with them (ONE, CONSTANT_COLOR and the
 * like; CONSTANT_ALPHA, ZERO for the stencil it keeps in alpha), which
 * were F32 blending in the program, ~30 instructions.  The blend colour is
 * one sa word of RGBA bytes (the tile's order whatever the target), and a
 * constant factor of the source's is a SOP2 multiplying the packed colour
 * first, of the tile's one multiplying the tile into a temporary; the
 * blending's then has ONE there.  When the rest reads the source's alpha
 * as it was, a constant alpha factor of the source's (the tile's alpha
 * factor ZERO) multiplies the result's alpha after.  False: what that
 * cannot do (a factor reading what was multiplied). */
static bool
sop2_plan(struct comp *c, const struct sgx_blend_key *k)
{
   struct sgx_blend_key m = *k;
   bool mm_c = k->rgb_func == PIPE_BLEND_MIN || k->rgb_func == PIPE_BLEND_MAX;
   bool mm_a = k->alpha_func == PIPE_BLEND_MIN || k->alpha_func == PIPE_BLEND_MAX;
   unsigned cs = !mm_c && const_factor(k->rgb_src) ? k->rgb_src : 0;
   unsigned cd = !mm_c && const_factor(k->rgb_dst) ? k->rgb_dst : 0;
   unsigned as = !mm_a && const_factor(k->alpha_src) ? k->alpha_src : 0;
   unsigned ad = !mm_a && const_factor(k->alpha_dst) ? k->alpha_dst : 0;
   bool post = false;

   c->sop2_pre_src = c->sop2_pre_dst = c->sop2_post = false;
   if (!cs && !cd && !as && !ad)
      return sop2_blend(k, &c->sop2_factors, &c->sop2_swap);
   if (!k->enable)
      return false;
   if (cs)
      m.rgb_src = PIPE_BLENDFACTOR_ONE;
   if (cd)
      m.rgb_dst = PIPE_BLENDFACTOR_ONE;
   if (as)
      m.alpha_src = PIPE_BLENDFACTOR_ONE;
   if (ad)
      m.alpha_dst = PIPE_BLENDFACTOR_ONE;
   /* the source's colour multiplied: nothing else may read it */
   if (cs && (m.rgb_dst == PIPE_BLENDFACTOR_SRC_COLOR ||
              m.rgb_dst == PIPE_BLENDFACTOR_INV_SRC_COLOR))
      return false;
   /* its alpha: nothing else may read that -- or, the tile's alpha factor
    * ZERO, the result's alpha is multiplied after instead */
   if (as && (reads_src_alpha(m.rgb_src, false) || reads_src_alpha(m.rgb_dst, false) ||
              reads_src_alpha(m.alpha_dst, true))) {
      if (k->alpha_dst != PIPE_BLENDFACTOR_ZERO)
         return false;
      post = true;
   }
   /* the tile's, the same */
   if (cd && (m.rgb_src == PIPE_BLENDFACTOR_DST_COLOR ||
              m.rgb_src == PIPE_BLENDFACTOR_INV_DST_COLOR))
      return false;
   if (ad && (reads_dst_alpha(m.rgb_src, false) || reads_dst_alpha(m.rgb_dst, false) ||
              reads_dst_alpha(m.alpha_src, true)))
      return false;
   if (!sop2_blend(&m, &c->sop2_factors, &c->sop2_swap))
      return false;
   if (cs || (as && !post)) {
      c->sop2_pre_src = true;
      const_mul(&c->sop2_src_f, cs, post ? 0 : as);
   }
   if (cd || ad) {
      c->sop2_pre_dst = true;
      const_mul(&c->sop2_dst_f, cd, ad);
   }
   if (post) {
      c->sop2_post = true;
      const_mul(&c->sop2_post_f, 0, as);
   }
   return true;
}

/* (M46) the blending's SOP2s on the colour packed (and the constant's
 * around them, sop2_plan), the last one the program's end; t1 and t2
 * temporaries for the tile multiplied and the result before its alpha */
static void
emit_sop2(struct comp *c, struct usse_reg packed, struct usse_reg t1, struct usse_reg t2)
{
   struct usse_reg o0 = usse_reg(USSE_OUTPUT, 0), tile = o0;
   struct usse_reg k = usse_reg(USSE_SA, c->blend_sa >= 0 ? c->blend_sa : 0);

   if (c->sop2_pre_src)
      emit(c, usse_sop2(packed, packed, k, &c->sop2_src_f));
   if (c->sop2_pre_dst) {
      emit(c, usse_sop2(t1, o0, k, &c->sop2_dst_f));
      tile = t1;
   }
   if (c->sop2_post) {
      emit(c, usse_sop2(t2, c->sop2_swap ? tile : packed, c->sop2_swap ? packed : tile,
                        &c->sop2_factors));
      emit(c, usse_sop2(o0, t2, k, &c->sop2_post_f) | USSE_END);
   } else {
      emit(c, usse_sop2(o0, c->sop2_swap ? tile : packed, c->sop2_swap ? packed : tile,
                        &c->sop2_factors) | USSE_END);
   }
}

/* (M47) the scalar lowering's filter for a vertex shader: its dot products
 * left whole (VDP) */
static bool is_vec_op(nir_op op);

static bool
vec_filter(const nir_instr *instr, const void *data)
{
   const nir_alu_instr *alu;

   if (instr->type != nir_instr_type_alu)
      return true;
   alu = nir_instr_as_alu(instr);
   return !is_dot(alu->op) && !(is_vec_op(alu->op) && alu->def.bit_size == 32);
}

static nir_instr_filter_cb
scalar_filter(const nir_shader *s)
{
   return s->info.stage == MESA_SHADER_VERTEX ? vec_filter : NULL;
}

static void
optimize(nir_shader *s)
{
   /* ifs of up to 32 instructions a side flattened (selects); bigger ones
    * branch -- an unrolled loop with a break flattened whole needed 65
    * registers a pixel (M20) */
   const nir_opt_peephole_select_options flatten = {
      .limit = 32,
      .indirect_load_ok = true, .expensive_alu_ok = true,
      .discard_ok = true,        /* if (c) discard: terminate_if(c) */
   };
   bool progress;

   do {
      progress = false;
      NIR_PASS(progress, s, nir_lower_vars_to_ssa);
      NIR_PASS(progress, s, nir_lower_alu_to_scalar, scalar_filter(s), NULL);
      NIR_PASS(progress, s, nir_lower_phis_to_scalar, NULL, NULL);
      NIR_PASS(progress, s, nir_opt_copy_prop);
      NIR_PASS(progress, s, nir_opt_remove_phis);
      NIR_PASS(progress, s, nir_opt_dce);
      NIR_PASS(progress, s, nir_opt_dead_cf);
      NIR_PASS(progress, s, nir_opt_cse);
      NIR_PASS(progress, s, nir_opt_if, nir_opt_if_optimize_phi_true_false);
      NIR_PASS(progress, s, nir_opt_peephole_select, &flatten);
      NIR_PASS(progress, s, nir_opt_algebraic);
      NIR_PASS(progress, s, nir_opt_constant_folding);
      NIR_PASS(progress, s, nir_opt_undef);
      NIR_PASS(progress, s, nir_opt_loop_unroll);
   } while (progress);
}

/* GL's blending (and colour mask) for render target 0 into the shader:
 * NIR's own lowering, which reads the destination with load_output */
/* (M43) the colour to an intensity target: R into all four channels */
static bool
lower_intensity_target(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   nir_io_semantics sem;
   nir_def *v;

   if (in->intrinsic != nir_intrinsic_store_output)
      return false;
   sem = nir_intrinsic_io_semantics(in);
   if ((sem.location != FRAG_RESULT_COLOR && sem.location != FRAG_RESULT_DATA0) ||
       sem.dual_source_blend_index || nir_intrinsic_component(in))
      return false;
   v = in->src[0].ssa;
   b->cursor = nir_before_instr(&in->instr);
   nir_src_rewrite(&in->src[0], nir_replicate(b, nir_channel(b, v, 0), 4));
   nir_intrinsic_set_write_mask(in, 0xf);
   return true;
}

/* (M43) the colour to an sRGB target: its RGB encoded on the way out (a
 * store of the colour), decoded on the way in (blending's fetch of it) */
static bool
lower_srgb_target(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   nir_io_semantics sem;

   if (in->intrinsic != nir_intrinsic_store_output && in->intrinsic != nir_intrinsic_load_output)
      return false;
   sem = nir_intrinsic_io_semantics(in);
   if (sem.location != FRAG_RESULT_COLOR && sem.location != FRAG_RESULT_DATA0)
      return false;
   if (in->intrinsic == nir_intrinsic_store_output) {
      nir_def *v = in->src[0].ssa;

      if (v->num_components < 3)
         return false;
      b->cursor = nir_before_instr(&in->instr);
      nir_def *rgb = nir_format_linear_to_srgb(b, nir_channels(b, v, 0x7));
      nir_def *out = v->num_components == 4 ?
                     nir_vec4(b, nir_channel(b, rgb, 0), nir_channel(b, rgb, 1),
                              nir_channel(b, rgb, 2), nir_channel(b, v, 3)) : rgb;

      nir_src_rewrite(&in->src[0], out);
      return true;
   }
   if (!sem.fb_fetch_output || in->def.num_components < 3)
      return false;
   b->cursor = nir_after_instr(&in->instr);
   {
      nir_def *v = &in->def;
      nir_def *rgb = nir_format_srgb_to_linear(b, nir_channels(b, v, 0x7));
      nir_def *lin = v->num_components == 4 ?
                     nir_vec4(b, nir_channel(b, rgb, 0), nir_channel(b, rgb, 1),
                              nir_channel(b, rgb, 2), nir_channel(b, v, 3)) : rgb;

      nir_def_rewrite_uses_after(v, lin);
   }
   return true;
}

static bool
lower_every_offset(const nir_instr *instr, const void *data)
{
   return true;
}

/* ---- (M46) a lookup's clamp the draw finds does nothing ------------------ */

/* s (sign 1 or -1) into e: constants, uniform words (a constant offset),
 * fneg and fadd of them -- two words at most */
static bool
uexpr_add(nir_scalar s, int sign, struct sgx_uexpr *e, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (depth > 4)
      return false;
   if (nir_scalar_is_const(s)) {
      if (s.def->bit_size != 32)
         return false;
      e->k += sign * nir_scalar_as_float(s);
      return true;
   }
   if (nir_scalar_is_alu(s)) {
      nir_op op = nir_scalar_alu_op(s);

      if (op == nir_op_fneg)
         return uexpr_add(nir_scalar_chase_alu_src(s, 0), -sign, e, depth + 1);
      if (op == nir_op_fadd)
         return uexpr_add(nir_scalar_chase_alu_src(s, 0), sign, e, depth + 1) &&
                uexpr_add(nir_scalar_chase_alu_src(s, 1), sign, e, depth + 1);
      return false;
   }
   if (nir_scalar_is_intrinsic(s) && nir_scalar_intrinsic_op(s) == nir_intrinsic_load_uniform) {
      nir_intrinsic_instr *in = nir_instr_as_intrinsic(nir_def_instr(s.def));
      unsigned w;

      if (!nir_src_is_const(in->src[0]) || in->def.bit_size != 32)
         return false;
      w = (nir_intrinsic_base(in) + nir_src_as_uint(in->src[0])) * 4 + s.comp;
      for (unsigned i = 0; i < 2; i++) {
         if (!e->s[i]) {
            e->w[i] = w;
            e->s[i] = sign;
            return true;
         }
      }
   }
   return false;
}

float
sgx_uexpr_eval(const struct sgx_uexpr *e, const float *u, unsigned nwords)
{
   float v = e->k;

   /* (in the order the program adds them: word 0's first) */
   for (unsigned i = 0; i < 2; i++)
      if (e->s[i])
         v += (e->w[i] < nwords && u ? u[e->w[i]] : 0.0f) * e->s[i];
   return v;
}

/* a varying's component as it comes (load_deref of a shader input): its
 * gl_varying_slot and component */
static bool
varying_scalar(nir_scalar s, uint8_t *slot, uint8_t *comp)
{
   nir_intrinsic_instr *in;
   nir_deref_instr *d;

   if (!nir_scalar_is_intrinsic(s) || nir_scalar_intrinsic_op(s) != nir_intrinsic_load_deref)
      return false;
   in = nir_instr_as_intrinsic(nir_def_instr(s.def));
   d = nir_src_as_deref(in->src[0]);
   if (!d || d->deref_type != nir_deref_type_var || !d->var ||
       d->var->data.mode != nir_var_shader_in || !glsl_type_is_vector_or_scalar(d->var->type) ||
       !glsl_type_is_float(glsl_without_array(d->var->type)) || s.def->bit_size != 32 ||
       d->var->data.location >= VARYING_SLOT_MAX)
      return false;
   *slot = d->var->data.location;
   *comp = d->var->data.location_frac + s.comp;
   return true;
}

/* s as clamp(x, lo, hi) [+ off]: fmin(fmax(x, lo), hi) or fmax(fmin(x,
 * hi), lo), x a varying's component, lo, hi and off uniforms' */
static bool
clamped_coord(nir_scalar s, nir_scalar *x, uint8_t *slot, uint8_t *comp, struct sgx_uexpr *lo,
              struct sgx_uexpr *hi, struct sgx_uexpr *off)
{
   nir_op outer, inner;

   memset(off, 0, sizeof(*off));
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s))
      return false;
   if (nir_scalar_alu_op(s) == nir_op_fadd) {
      bool found = false;

      for (unsigned i = 0; i < 2 && !found; i++) {
         nir_scalar a = nir_scalar_chase_alu_src(s, i);

         memset(off, 0, sizeof(*off));
         if (nir_scalar_is_alu(a) &&
             (nir_scalar_alu_op(a) == nir_op_fmin || nir_scalar_alu_op(a) == nir_op_fmax) &&
             uexpr_add(nir_scalar_chase_alu_src(s, !i), 1, off, 0)) {
            s = nir_scalar_chase_movs(a);
            found = true;
         }
      }
      if (!found)
         return false;
   }
   outer = nir_scalar_alu_op(s);
   if (outer != nir_op_fmin && outer != nir_op_fmax)
      return false;
   inner = outer == nir_op_fmin ? nir_op_fmax : nir_op_fmin;
   for (unsigned i = 0; i < 2; i++) {
      nir_scalar in = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, i));
      nir_scalar bound = nir_scalar_chase_alu_src(s, !i);

      if (!nir_scalar_is_alu(in) || nir_scalar_alu_op(in) != inner)
         continue;
      for (unsigned j = 0; j < 2; j++) {
         nir_scalar v = nir_scalar_chase_movs(nir_scalar_chase_alu_src(in, j));
         nir_scalar b2 = nir_scalar_chase_alu_src(in, !j);

         memset(lo, 0, sizeof(*lo));
         memset(hi, 0, sizeof(*hi));
         if (!varying_scalar(v, slot, comp))
            continue;
         if (uexpr_add(outer == nir_op_fmin ? b2 : bound, 1, lo, 0) &&
             uexpr_add(outer == nir_op_fmin ? bound : b2, 1, hi, 0)) {
            *x = v;
            return true;
         }
      }
   }
   return false;
}

/* tex as a TClampST lookup: a plain 2D one, both coordinates clamped */
static bool
texclamp_of(nir_tex_instr *tex, struct sgx_texclamp *tc, nir_scalar x[2])
{
   int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);

   if (tex->op != nir_texop_tex || tex->sampler_dim != GLSL_SAMPLER_DIM_2D || tex->is_array ||
       tex->is_shadow || ci < 0 || tex->num_srcs != 1 || tex->coord_components != 2 ||
       tex->texture_index != tex->sampler_index || tex->texture_index >= 8)
      return false;
   memset(tc, 0, sizeof(*tc));
   tc->unit = tex->texture_index;
   for (unsigned c = 0; c < 2; c++)
      if (!clamped_coord(nir_get_scalar(tex->src[ci].src.ssa, c), &x[c], &tc->slot[c],
                         &tc->comp[c], &tc->lo[c], &tc->hi[c], &tc->off[c]))
         return false;
   return true;
}

/* the shader's TClampST lookup: one, its unit's only lookup */
bool
sgx_fs_texclamp(const nir_shader *fs, struct sgx_texclamp *tc)
{
   nir_function_impl *impl = nir_shader_get_entrypoint((nir_shader *)fs);
   unsigned found = 0, on_unit[8] = { 0 };

   if (!impl)
      return false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_tex_instr *tex;
         struct sgx_texclamp t;
         nir_scalar x[2];

         if (instr->type != nir_instr_type_tex)
            continue;
         tex = nir_instr_as_tex(instr);
         if (tex->texture_index < 8)
            on_unit[tex->texture_index]++;
         if (!found && texclamp_of(tex, &t, x)) {
            *tc = t;
            found = 1;
         }
      }
   }
   return found && on_unit[tc->unit] == 1;
}

/* ---- uniforms that only choose (M47) ---------------------------------- */

/* (integers and booleans only: a float compared with a constant is a
 * threshold or a time more often than a choice -- new values every frame) */
static bool
is_int_compare(nir_op op)
{
   switch (op) {
   case nir_op_ieq: case nir_op_ine: case nir_op_ilt: case nir_op_ige:
   case nir_op_ult: case nir_op_uge:
      return true;
   default:
      return false;
   }
}

/* the uniform word of a load_uniform at a constant offset, channel 0 */
static int
load_uniform_word(const nir_intrinsic_instr *in)
{
   if (in->intrinsic != nir_intrinsic_load_uniform || !nir_src_is_const(in->src[0]) ||
       in->def.bit_size != 32)
      return -1;
   return (nir_intrinsic_base(in) + nir_src_as_uint(in->src[0])) * 4;
}

unsigned
sgx_fs_selectors(const nir_shader *fs, uint16_t *word, unsigned max)
{
   nir_shader *s;
   nir_function_impl *impl;
   unsigned n = 0;
   bool ints = false;

   /* (no integer or boolean uniform, nothing to look for) */
   nir_foreach_uniform_variable(var, fs) {
      enum glsl_base_type t = glsl_get_base_type(glsl_without_array(var->type));

      ints |= t == GLSL_TYPE_INT || t == GLSL_TYPE_UINT || t == GLSL_TYPE_BOOL;
   }
   if (!ints)
      return 0;
   /* (scalar, folded: as translate() sees it) */
   s = nir_shader_clone(NULL, fs);
   optimize(s);
   impl = nir_shader_get_entrypoint(s);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_intrinsic_instr *in;
         unsigned ok = 0, bad = 0;
         int w0;

         if (instr->type != nir_instr_type_intrinsic ||
             (w0 = load_uniform_word(in = nir_instr_as_intrinsic(instr))) < 0)
            continue;
         /* each channel: every use an integer comparison with a constant
          * (a boolean uniform's too: its i2b is ine x, 0) */
         nir_foreach_use_including_if(src, &in->def) {
            nir_alu_instr *alu;
            nir_alu_src *as;
            unsigned i, read = 0;

            if (nir_src_is_if(src) || nir_src_use_instr(src)->type != nir_instr_type_alu) {
               bad = ~0u;
               continue;
            }
            alu = nir_instr_as_alu(nir_src_use_instr(src));
            as = container_of(src, nir_alu_src, src);
            i = as - alu->src;
            for (unsigned k = 0; k < nir_ssa_alu_instr_src_components(alu, i); k++)
               read |= 1u << as->swizzle[k];
            if (alu->def.num_components == 1 && is_int_compare(alu->op) &&
                nir_src_is_const(alu->src[!i].src))
               ok |= read;
            else
               bad |= read;
         }
         u_foreach_bit(k, ok & ~bad) {
            unsigned w = w0 + k, j;

            for (j = 0; j < n && word[j] != w; j++)
               ;
            if (j == n && n < max)
               word[n++] = w;
         }
      }
   }
   ralloc_free(s);
   return n;
}

/* a variant's: the selector words as the draw has them, constants */
static bool
inline_selectors(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   const struct sgx_blend_key *k = data;
   nir_def *ch[NIR_MAX_VEC_COMPONENTS], *v;
   int w0 = load_uniform_word(in);
   bool any = false;
   int at[NIR_MAX_VEC_COMPONENTS];

   if (w0 < 0)
      return false;
   for (unsigned c = 0; c < in->def.num_components; c++) {
      at[c] = -1;
      for (unsigned i = 0; i < k->nsel && at[c] < 0; i++)
         if (k->sel_word[i] == w0 + c)
            at[c] = i;
      any |= at[c] >= 0;
   }
   if (!any)
      return false;
   b->cursor = nir_after_instr(&in->instr);
   for (unsigned c = 0; c < in->def.num_components; c++)
      ch[c] = at[c] >= 0 ? nir_imm_int(b, k->sel_value[at[c]]) : nir_channel(b, &in->def, c);
   v = nir_vec(b, ch, in->def.num_components);
   nir_def_rewrite_uses_after(&in->def, v);
   return true;
}

/* (M46) the vertex shader's varying slot, component comp, as it writes it:
 * one store, in a shader of one block, of an attribute's component copied
 * (PPSSPP's through-mode texture coordinates).  Its value at each vertex
 * is the attribute's then, bit for bit */
bool
sgx_vs_varying_attr(const nir_shader *vs, unsigned slot, unsigned comp, unsigned *attr,
                    unsigned *acomp)
{
   nir_function_impl *impl = nir_shader_get_entrypoint((nir_shader *)vs);
   unsigned stores = 0;
   bool ok = false;

   if (!impl || nir_start_block(impl) != nir_impl_last_block(impl))
      return false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_intrinsic_instr *in;
         nir_deref_instr *d;
         nir_variable *var;
         nir_scalar v;
         unsigned frac;

         if (instr->type != nir_instr_type_intrinsic)
            continue;
         in = nir_instr_as_intrinsic(instr);
         if (in->intrinsic != nir_intrinsic_store_deref)
            continue;
         d = nir_src_as_deref(in->src[0]);
         var = d ? nir_deref_instr_get_variable(d) : NULL;
         if (!var || var->data.mode != nir_var_shader_out)
            continue;
         /* (an array or a block over the slot: not followed) */
         if (d->deref_type != nir_deref_type_var || !glsl_type_is_vector_or_scalar(var->type)) {
            if (var->data.location <= (int)slot &&
                var->data.location + (int)glsl_count_attribute_slots(var->type, false) > (int)slot)
               return false;
            continue;
         }
         frac = var->data.location_frac;
         if (var->data.location != (int)slot || comp < frac ||
             comp >= frac + glsl_get_vector_elements(var->type) ||
             !(nir_intrinsic_write_mask(in) >> (comp - frac) & 1))
            continue;
         stores++;
         v = nir_scalar_chase_movs(nir_get_scalar(in->src[1].ssa, comp - frac));
         ok = false;
         if (nir_scalar_is_intrinsic(v) && nir_scalar_intrinsic_op(v) == nir_intrinsic_load_deref &&
             v.def->bit_size == 32) {
            nir_intrinsic_instr *ld = nir_instr_as_intrinsic(nir_def_instr(v.def));
            nir_deref_instr *ldd = nir_src_as_deref(ld->src[0]);

            if (ldd && ldd->deref_type == nir_deref_type_var && ldd->var &&
                ldd->var->data.mode == nir_var_shader_in &&
                glsl_type_is_vector_or_scalar(ldd->var->type) &&
                glsl_type_is_float(ldd->var->type)) {
               *attr = ldd->var->data.driver_location;
               *acomp = ldd->var->data.location_frac + v.comp;
               ok = true;
            }
         }
      }
   }
   return stores == 1 && ok;
}

/* the variant's lookup at the varying itself (sgx_blend_key.texclamp_free) */
static bool
lower_texclamp_free(nir_shader *s, unsigned units)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_tex_instr *tex;
         struct sgx_texclamp t;
         nir_scalar x[2];

         if (instr->type != nir_instr_type_tex)
            continue;
         tex = nir_instr_as_tex(instr);
         if (!(units >> tex->texture_index & 1) || !texclamp_of(tex, &t, x))
            continue;
         b.cursor = nir_before_instr(instr);
         nir_src_rewrite(&tex->src[nir_tex_instr_src_index(tex, nir_tex_src_coord)].src,
                         nir_vec2(&b, nir_mov_scalar(&b, x[0]), nir_mov_scalar(&b, x[1])));
         progress = true;
      }
   }
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

/* (M46) whether k's blending leaves the target as it is where the source
 * colour is 0, on the channels written: an add or a reverse subtract onto
 * the destination times one (0 times any source factor is 0) -- PPSSPP's
 * blend-colour additions (God of War's GLSL19: src * const + dst) */
static bool
blend_keeps_dst_for_zero(const struct sgx_blend_key *k)
{
   bool rgb = (k->rgb_func == PIPE_BLEND_ADD || k->rgb_func == PIPE_BLEND_REVERSE_SUBTRACT) &&
              k->rgb_dst == PIPE_BLENDFACTOR_ONE;
   bool a = (k->alpha_func == PIPE_BLEND_ADD || k->alpha_func == PIPE_BLEND_REVERSE_SUBTRACT) &&
            k->alpha_dst == PIPE_BLENDFACTOR_ONE;

   return k->enable && !k->logicop && (rgb || !(k->colormask & 7)) && (a || !(k->colormask & 8));
}

/* (M46) Discard as a source of 0, for a blend that leaves the target as it
 * is then (blend_keeps_dst_for_zero): the colour stored is 0 where a
 * discard would have taken the pixel -- the same pixels, depth written as
 * the emulation writes it (M19: no punch-through pass yet).  The program
 * has no discard left, so the SOP2 may blend it, and the tile is not read
 * back for the pixels discarded (twice a layer's cost, glverts -k).  Only
 * the plain shape: one block, the discards before the one colour store,
 * nothing else stored. */
static bool
discard_shape_ok(const nir_shader *s)
{
   nir_function_impl *impl = nir_shader_get_entrypoint((nir_shader *)s);
   bool stored = false;

   if (exec_list_length(&impl->body) != 1 ||
       (s->info.outputs_written & ~(BITFIELD64_BIT(FRAG_RESULT_COLOR) |
                                    BITFIELD64_BIT(FRAG_RESULT_DATA0))))
      return false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_intrinsic_instr *in;

         if (instr->type != nir_instr_type_intrinsic)
            continue;
         in = nir_instr_as_intrinsic(instr);
         switch (in->intrinsic) {
         case nir_intrinsic_terminate_if:
         case nir_intrinsic_demote_if:
         case nir_intrinsic_terminate:
         case nir_intrinsic_demote:
            if (stored)
               return false;
            break;
         case nir_intrinsic_store_deref:
         case nir_intrinsic_store_output:
            if (stored)
               return false;
            stored = true;
            break;
         default:
            break;
         }
      }
   }
   return stored;
}

/* the same after nir_lower_io: the discards' conditions or'ed, the store's
 * colour 0 where that is true */
static bool
lower_discard_to_zero(nir_shader *s)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_builder b = nir_builder_create(impl);
   nir_intrinsic_instr *store = NULL;
   nir_def *kill = NULL;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         nir_intrinsic_instr *in;

         if (instr->type != nir_instr_type_intrinsic)
            continue;
         in = nir_instr_as_intrinsic(instr);
         if (in->intrinsic == nir_intrinsic_store_output) {
            store = in;
            continue;
         }
         if (in->intrinsic != nir_intrinsic_terminate_if &&
             in->intrinsic != nir_intrinsic_demote_if &&
             in->intrinsic != nir_intrinsic_terminate && in->intrinsic != nir_intrinsic_demote)
            continue;
         b.cursor = nir_before_instr(instr);
         {
            nir_def *cond = in->intrinsic == nir_intrinsic_terminate_if ||
                            in->intrinsic == nir_intrinsic_demote_if ?
                            in->src[0].ssa : nir_imm_true(&b);

            kill = kill ? nir_ior(&b, kill, cond) : cond;
         }
         nir_instr_remove(instr);
      }
   }
   if (!store || !kill)
      return false;
   b.cursor = nir_before_instr(&store->instr);
   {
      nir_def *v = store->src[0].ssa;

      nir_src_rewrite(&store->src[0],
                      nir_bcsel(&b, kill, nir_imm_zero(&b, v->num_components, v->bit_size), v));
   }
   s->info.fs.uses_discard = false;
   return nir_progress(true, impl, nir_metadata_control_flow);
}

static void
lower_blend(nir_shader *s, const struct sgx_blend_key *k)
{
   nir_lower_blend_options o = { .scalar_blend_const = true };

   /* (floats: not clamped, M43) */
   o.rt[0].format = k->rt_kind == SGX_RT_F16X4 ? PIPE_FORMAT_R16G16B16A16_FLOAT :
                    k->rt_kind == SGX_RT_F16X2 ? PIPE_FORMAT_R16G16_FLOAT :
                    k->rt_kind == SGX_RT_F32 ? PIPE_FORMAT_R32_FLOAT :
                    k->rt_kind == SGX_RT_F32X2 ? PIPE_FORMAT_R32G32_FLOAT :
                    k->rt_srgb ? PIPE_FORMAT_B8G8R8A8_SRGB : PIPE_FORMAT_B8G8R8A8_UNORM;
   o.rt[0].colormask = k->colormask;
   if (k->enable) {
      o.rt[0].rgb.func = k->rgb_func;
      o.rt[0].rgb.src_factor = k->rgb_src;
      o.rt[0].rgb.dst_factor = k->rgb_dst;
      o.rt[0].alpha.func = k->alpha_func;
      o.rt[0].alpha.src_factor = k->alpha_src;
      o.rt[0].alpha.dst_factor = k->alpha_dst;
   } else {
      o.rt[0].rgb.func = o.rt[0].alpha.func = PIPE_BLEND_ADD;
      o.rt[0].rgb.src_factor = o.rt[0].alpha.src_factor = PIPE_BLENDFACTOR_ONE;
      o.rt[0].rgb.dst_factor = o.rt[0].alpha.dst_factor = PIPE_BLENDFACTOR_ZERO;
   }
   NIR_PASS(_, s, nir_lower_blend, &o);
}

/* (M46) a vertex shader's varyings made straight into their output
 * registers: a component stored once, by a store of the program's one
 * block, of a value an fadd, fmul, fmin, fmax, ffma or fsat makes (V32NMAD
 * and FMAD, which write either lane of an output) and nothing else reads --
 * not the position's, nor a varying the vertex side does more to (M39).
 * define() puts it there; the store has nothing to move. */
static void
plan_vs_outputs(struct comp *c, nir_function_impl *impl)
{
   unsigned *stores;

   if (exec_list_length(&impl->body) != 1 ||
       !(c->vs_out = calloc(c->nvalues, sizeof(*c->vs_out))) ||
       !(stores = calloc(c->nvalues, sizeof(*stores))))
      return;
   for (int pass = 0; pass < 2; pass++) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            nir_intrinsic_instr *in;
            unsigned loc, mask, comp;

            if (instr->type != nir_instr_type_intrinsic)
               continue;
            in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic != nir_intrinsic_store_output)
               continue;
            loc = nir_intrinsic_io_semantics(in).location + nir_src_as_uint(*nir_get_io_offset_src(in));
            mask = nir_intrinsic_write_mask(in);
            comp = nir_intrinsic_component(in);
            for (unsigned i = 0; i < in->src[0].ssa->num_components; i++) {
               nir_scalar sc = nir_scalar_chase_movs(nir_get_scalar(in->src[0].ssa, i));
               struct operand o = resolve(nir_get_scalar(in->src[0].ssa, i));
               int k = -1;
               nir_op op;

               if (!(mask & 1 << i) || comp + i >= 4 || o.is_const)
                  continue;
               /* (pass 0 counts the stores of each value) */
               if (!pass) {
                  stores[o.id]++;
                  continue;
               }
               /* (the varying the fragment shader reads as it is; one it
                * reads moved too -- SGX_FIX_SHIFT -- vertex_output() makes
                * from there) */
               for (unsigned j = 0; j < c->nvaryings; j++)
                  if (c->varying_slot[j] == loc && !(c->vary_fix && c->vary_fix[j]))
                     k = k < 0 ? (int)(1 + j) : -2;
               if (k <= 0 || o.neg || o.abs ||
                   stores[o.id] != 1 || !nir_scalar_is_alu(sc) ||
                   o.id != sc.def->index * 4 + sc.comp || !list_is_singular(&sc.def->uses))
                  continue;
               op = nir_scalar_alu_op(sc);
               /* (M47: a vector instruction's components, each its own) */
               if (sc.def->num_components != 1 && !is_vec_op(op))
                  continue;
               if (op != nir_op_fadd && op != nir_op_fmul && op != nir_op_fmin &&
                   op != nir_op_fmax && op != nir_op_ffma && op != nir_op_fsat && !is_dot(op))
                  continue;
               /* (its one use the store's, or a vec only the store reads) */
               {
                  nir_src *use = list_first_entry(&sc.def->uses, nir_src, use_link);
                  nir_instr *u = nir_src_is_if(use) ? NULL : nir_src_use_instr(use);

                  if (u != instr && !(u && u->type == nir_instr_type_alu &&
                                      (nir_op_is_vec(nir_instr_as_alu(u)->op) ||
                                       nir_instr_as_alu(u)->op == nir_op_mov) &&
                                      &nir_instr_as_alu(u)->def == in->src[0].ssa &&
                                      list_is_singular(&in->src[0].ssa->uses)))
                     continue;
               }
               c->vs_out[o.id] = 4 * k + comp + i + 1;
            }
         }
      }
   }
   free(stores);
}

/* (M47) the vectors a vertex program's dot products read that are values
 * made one by one -- a vector times a matrix's results times the next
 * matrix, a normal made unit length -- made in registers in a row
 * (struct vgroup): a dot product of them loads them into an internal
 * register with one instruction, not one a component.  Only values made by
 * instructions that write any register (V32NMAD, FMAD, VDP; INT32 VMOV's
 * selects), each in one group, none bound for an output */
static bool
groupable(nir_scalar sc)
{
   if (!nir_scalar_is_alu(sc) || sc.def->num_components != 1 || sc.def->bit_size != 32)
      return false;
   switch (nir_scalar_alu_op(sc)) {
   case nir_op_fadd: case nir_op_fmul: case nir_op_ffma: case nir_op_fmin: case nir_op_fmax:
   case nir_op_fsat: case nir_op_fdot2: case nir_op_fdot3: case nir_op_fdot4: case nir_op_fdph:
   case nir_op_b32csel:
      return true;
   default:
      return false;
   }
}

static void
plan_groups(struct comp *c, nir_function_impl *impl)
{
   if (!c->vec || !(c->group_of = malloc(c->nvalues * sizeof(*c->group_of))))
      return;
   for (unsigned i = 0; i < c->nvalues; i++)
      c->group_of[i] = -1;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_alu_instr *alu;

         if (instr->type != nir_instr_type_alu || !is_dot(nir_instr_as_alu(instr)->op))
            continue;
         alu = nir_instr_as_alu(instr);
         for (unsigned i = 0; i < 2; i++) {
            unsigned n = nir_ssa_alu_instr_src_components(alu, i), ids[4], mask = 0, nm = 0;
            bool ok = true;

            for (unsigned k = 0; k < n && ok; k++) {
               nir_scalar sc = nir_scalar_chase_movs(nir_get_scalar(alu->src[i].src.ssa,
                                                                   alu->src[i].swizzle[k]));
               struct operand o = resolve(nir_get_scalar(alu->src[i].src.ssa,
                                                         alu->src[i].swizzle[k]));

               if (o.is_const)
                  continue;
               ok = groupable(sc) && !o.neg && !o.abs && o.id == sc.def->index * 4 + sc.comp &&
                    c->group_of[o.id] < 0 && !(c->vs_out && c->vs_out[o.id]);
               for (unsigned j = 0; j < k && ok; j++)
                  ok = !(mask & 1u << j) || ids[j] != o.id;
               ids[k] = o.id;
               mask |= 1u << k;
               nm++;
            }
            if (!ok || nm < 2 || !(c->vgroups = realloc(c->vgroups, (c->nvgroups + 1) *
                                                                   sizeof(*c->vgroups))))
               continue;
            c->vgroups[c->nvgroups] = (struct vgroup){ .base = -1, .n = n, .mask = mask };
            u_foreach_bit(k, mask)
               c->group_of[ids[k]] = c->nvgroups * 4 + k;
            c->nvgroups++;
         }
      }
   }
}

/* A vertex's outputs into o0.. -- the position, then the varyings, four
 * words each, as the TA state's vertex size says -- and out to the tiler.
 * What the shader does not write is 0, w 1; the varyings it does are there
 * already. */
#define USSE_EMIT_VERTEX_END 0xfb275000a0200000ull
#define USSE_PHAS_BRANCHES   0xfa44270000000000ull

/* the position's x and y as a x + b w, a and b the draw's (the TA's clip
 * rectangle, sgx_draw.c: a_x, a_y, b_x, b_y from an even sa word) -- (M47)
 * both at once: t = w (b_x, b_y), then (x, y) (a_x, a_y) + t (VMAD2) where x
 * and y are a register pair; else a lane at a time (M46: x a + t, an FMAD) */
static void
position_xy(struct comp *c, const struct operand *ov, struct scratch *s)
{
   struct usse_reg t, w, a = usse_reg(USSE_SA, c->vs->clip_sa);
   unsigned l;
   int b;

   w = get(c, ov[3], TAKES_ALL, s);
   l = w.bank == USSE_INTERNAL ? w.num & 3 : w.bank == USSE_SPECIAL ? 0 : w.num & 1;
   if ((b = block_try(c, 2, 2)) < 0) {
      /* (no pair free: w b a lane at a time) */
      unsigned t0 = scratch_take(c, s), t1 = scratch_take(c, s);

      emit(c, usse_fop(USSE_NMAD_MUL, treg(c, t0), w, usse_reg(USSE_SA, c->vs->clip_sa + 2)));
      emit(c, usse_fop(USSE_NMAD_MUL, treg(c, t1), w, usse_reg(USSE_SA, c->vs->clip_sa + 3)));
      for (unsigned i = 0; i < 2; i++) {
         struct usse_reg u = treg(c, scratch_take(c, s));

         emit(c, usse_fop(USSE_NMAD_MUL, u, get(c, ov[i], TAKES_ALL, s),
                          usse_reg(USSE_SA, c->vs->clip_sa + i)));
         emit(c, usse_fop(USSE_NMAD_ADD, usse_reg(USSE_OUTPUT, i), u, treg(c, i ? t1 : t0)));
      }
      scratch_give_back(c, s);
      return;
   }
   assert(s->n + 2 <= ARRAY_SIZE(s->reg));
   s->reg[s->n++] = b;
   s->reg[s->n++] = b + 1;
   t = treg(c, b);
   emit(c, usse_fop_ex(USSE_NMAD_MUL, t, 3, w, USSE_SW(l, l, l, l),
                       usse_reg(USSE_SA, c->vs->clip_sa + 2), USSE_SW2_XYZW));
   if (pair_ok(c, ov, false, false) && !ov[0].is_const && !same_operand(&ov[0], &ov[1]) &&
       (op_reg(c, &ov[0]).bank == USSE_TEMP || op_reg(c, &ov[0]).bank == USSE_PA)) {
      emit(c, usse_fmad_ex(usse_reg(USSE_OUTPUT, 0), 3, op_reg(c, &ov[0]), 4, a, 4, t, 4));
      scratch_give_back(c, s);
      return;
   }
   for (unsigned i = 0; i < 2; i++) {
      struct usse_reg ai = usse_reg(USSE_SA, c->vs->clip_sa + i), ti = treg(c, b + i), u;

      if (!ov[i].neg) {
         emit(c, usse_fmad(usse_reg(USSE_OUTPUT, i), get(c, ov[i], TAKES_ABS | TAKES_LANE_Y, s),
                           ai, ti));
         continue;
      }
      u = treg(c, scratch_take(c, s));
      emit(c, usse_fop(USSE_NMAD_MUL, u, get(c, ov[i], TAKES_ALL, s), ai));
      emit(c, usse_fop(USSE_NMAD_ADD, usse_reg(USSE_OUTPUT, i), u, ti));
   }
   scratch_give_back(c, s);
}

static void
vertex_output(struct comp *c)
{
   struct scratch s = { 0 };

   if (!c->have_vout[0][0] || !c->have_vout[0][1] || !c->have_vout[0][3]) {
      fail(c, "no position written");
      return;
   }
   for (unsigned k = 0, nscaled = 0; k <= c->nvaryings; k++) {
      unsigned fix = k && c->vary_fix ? c->vary_fix[k - 1] : 0;
      struct operand ov[4];
      bool skip[4];

      for (unsigned i = 0; i < 4; i++) {
         /* (M39) a lookup's varying: the divisor where the PDS divides */
         unsigned from = SGX_FIX_DIV(fix) && i == SGX_PROJ_DIV ? SGX_FIX_DIV(fix) : i;
         /* (M46) a lookup's coordinates moved into x and y */
         if (i < 2 && SGX_FIX_SHIFT_OF(fix))
            from = SGX_FIX_SHIFT_OF(fix) + i;
         ov[i] = c->vout[k][from];
         skip[i] = k && c->have_vout[k][i] && !fix;
         if (!c->have_vout[k][from]) {
            ov[i].is_const = true;
            ov[i].c = from == 3 ? 1.0f : 0.0f;
            ov[i].u = f32_bits(ov[i].c);
         }
      }
      if (k == 0)
         position_xy(c, ov, &s);
      for (unsigned i = k ? 0 : 2; i < 4; i++) {
         struct operand *o = &ov[i];

         if (skip[i])
            continue;
         if (i < 2 && (fix & SGX_FIX_SCALE)) {
            /* x and y times a rectangle texture's 1 / width, 1 / height */
            emit(c, usse_fop(USSE_NMAD_MUL, usse_reg(USSE_OUTPUT, 4 * k + i),
                             get(c, *o, TAKES_ALL, &s),
                             usse_reg(USSE_SA, c->vs->fix_sa + 2 * nscaled + i)));
         } else if (!(i & 1) && i + 1 < 4 && !skip[i + 1] &&
                    !(i + 1 < 2 && (fix & SGX_FIX_SCALE)) && pair_ok(c, o, false, true) &&
                    !o[0].is_const && !o[0].abs && !same_operand(&o[0], &o[1])) {
            /* (M47) two in a register pair: one move */
            emit(c, usse_fmov2(usse_reg(USSE_OUTPUT, 4 * k + i), op_reg(c, o)));
            i++;
         } else {
            move_into(c, usse_reg(USSE_OUTPUT, 4 * k + i), *o, &s);
         }
         scratch_give_back(c, &s);
      }
      nscaled += !!(fix & SGX_FIX_SCALE);
   }
   emit(c, USSE_EMIT_VERTEX_END);
}

/* (M47) sqrt(a) == 0 as a == 0 (the same for every a, NaN and -0 too):
 * GLSL's length(v) == 0.0, PPSSPP's normalizeOr001 */
static bool
lower_sqrt_tests(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if ((alu->op == nir_op_feq || alu->op == nir_op_fneu) && alu->def.num_components == 1) {
      for (unsigned i = 0; i < 2; i++) {
         nir_scalar z = nir_get_scalar(alu->src[1 - i].src.ssa, alu->src[1 - i].swizzle[0]);
         nir_scalar q = nir_scalar_chase_movs(nir_get_scalar(alu->src[i].src.ssa,
                                                             alu->src[i].swizzle[0]));

         if (nir_scalar_is_const(z) && nir_scalar_as_float(z) == 0.0 && nir_scalar_is_alu(q) &&
             nir_scalar_alu_op(q) == nir_op_fsqrt && q.def->num_components == 1) {
            nir_scalar a = nir_scalar_chase_alu_src(q, 0);

            b->cursor = nir_before_instr(&alu->instr);
            nir_src_rewrite(&alu->src[i].src, nir_mov_scalar(b, a));
            alu->src[i].swizzle[0] = 0;
            return true;
         }
      }
   }
   return false;
}

/* (M47) the square roots left as 1 / rsq(a), the code alu() makes of them,
 * where the rsq of a normalize() of the same vector is the one CSE keeps
 * -- after the last algebraic pass (which makes rcp(rsq(a)) sqrt(a) again) */
static bool
lower_fsqrt(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_fsqrt || alu->def.bit_size != 32)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def_replace(&alu->def, nir_frcp(b, nir_frsq(b, nir_ssa_for_alu_src(b, alu, 0))));
   return true;
}

/* (Mesa 27) the vertex shaders' fused products and sums are fmad: what the
 * code below calls ffma, FMAD (fma_), vec2 ones kept by scalar_filter --
 * after each late algebraic pass (nir_opt_algebraic would split an fmad) */
static bool
fmad_to_ffma(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_fmad)
      return false;
   alu->op = nir_op_ffma;
   return true;
}

/* A uniform's constant offset into its base (until M44 nir_lower_int_to_float
 * made the integer constants floats, an offset of 1 among them -- 0x3f800000:
 * a matrix's second column read as word 4261412864) */
static bool
fold_uniform_offset(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   if (in->intrinsic != nir_intrinsic_load_uniform || !nir_src_is_const(in->src[0]) ||
       !nir_src_as_uint(in->src[0]))
      return false;
   b->cursor = nir_before_instr(&in->instr);
   nir_intrinsic_set_base(in, nir_intrinsic_base(in) + nir_src_as_uint(in->src[0]));
   nir_src_rewrite(&in->src[0], nir_imm_int(b, 0));
   return true;
}

/* ftrunc (GLSL's trunc(); int(x) until M44, made by nir_lower_int_to_float)
 * as its sign times floor(|x|), floor y as y - fract y -- |x| a little
 * larger first, by 2^-13 of itself (1/16 at most): a whole number that
 * comes a bit short is that number still.  A varying that is 24 at every
 * vertex comes 23.9995 into a viewport of 128 x 112 (dEQP's div cases,
 * glvary; M31).  f2i32 does the same (float_to_int()) */
static bool
lower_ftrunc(nir_builder *b, nir_alu_instr *alu, void *data)
{
   nir_def *x, *a, *f;

   if (alu->op != nir_op_ftrunc)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   x = nir_ssa_for_alu_src(b, alu, 0);
   a = nir_fabs(b, x);
   a = nir_fadd(b, a, nir_fmin(b, nir_fmul_imm(b, a, 1.0 / (1 << 13)), nir_imm_float(b, 0.0625f)));
   f = nir_fadd(b, a, nir_fneg(b, nir_ffract(b, a)));
   nir_def_replace(&alu->def, nir_bcsel(b, nir_flt_imm(b, x, 0.0), nir_fneg(b, f), f));
   return true;
}

/* gl_FrontFacing as 0 < its sign, which intrinsic() makes */
static bool
lower_front_face(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   if (in->intrinsic != nir_intrinsic_load_front_face)
      return false;
   b->cursor = nir_before_instr(&in->instr);
   nir_def_replace(&in->def, nir_flt(b, nir_imm_float(b, 0.0f), nir_load_front_face_fsign(b)));
   return true;
}

/* A branch (iOS's c04_loop_break: `p0? br +21`, `br -21`): relative, in
 * instructions from itself, under an extended predicate (0 always, 1 p0,
 * 5 !p0) */
#define USSE_BR   0xf800004000000000ull

static void
branch_to(struct comp *c, unsigned at, unsigned target)
{
   uint64_t *w = util_dynarray_element(&c->code, uint64_t, at);

   *w = (*w & ~0xfffffull) | ((uint32_t)(target - at) & 0xfffff);
}

static unsigned
branch(struct comp *c, unsigned pred)
{
   unsigned at = util_dynarray_num_elements(&c->code, uint64_t);

   /* (pixels run together: taken when all of them take it -- bit 20,
    * Vita3K's all_inst; any_inst, bit 21, did the same with branches
    * that go alike, M33) */
   emit(c, USSE_BR | (uint64_t)pred << 56 | (!c->vs && !c->divergent ? 1ull << 20 : 0));
   c->branches = true;
   return at;
}

static unsigned
here(struct comp *c)
{
   return util_dynarray_num_elements(&c->code, uint64_t);
}

static void
instruction(struct comp *c, nir_instr *instr, struct util_dynarray *breaks, unsigned head)
{
   struct scratch sc = { 0 };

   switch (instr->type) {
   case nir_instr_type_alu:
      alu(c, nir_instr_as_alu(instr), &sc);
      break;
   case nir_instr_type_intrinsic:
      intrinsic(c, nir_instr_as_intrinsic(instr));
      break;
   case nir_instr_type_tex:
      texture(c, nir_instr_as_tex(instr), &sc);
      break;
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      break;
   case nir_instr_type_jump:
      switch (nir_instr_as_jump(instr)->type) {
      case nir_jump_break:
         if (breaks) {
            unsigned at = branch(c, 0);

            util_dynarray_append(breaks, at);
            break;
         }
         FALLTHROUGH;
      case nir_jump_continue:
         if (breaks) {
            branch_to(c, branch(c, 0), head);
            break;
         }
         FALLTHROUGH;
      default:
         fail(c, "a jump out of no loop");
         break;
      }
      break;
   default:
      fail(c, "no such instructions yet");
      break;
   }
   scratch_give_back(c, &sc);
}

/* What one walk over the shader's control flow does: number the
 * instructions (each def's, each loop's span), note what each reads (the
 * liveness), or make the code.  The three number alike: an instruction, an
 * if's test and a loop's end marker an index each. */
enum walk_pass { WALK_NUMBER, WALK_USES, WALK_CODE };

static void
walk(struct comp *c, struct exec_list *list, enum walk_pass pass, int *index,
     struct util_dynarray *breaks, unsigned head)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (c->failed)
         return;
      switch (node->type) {
      case nir_cf_node_block:
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            nir_def *def = nir_instr_def(instr);

            if (pass == WALK_NUMBER && def)
               c->def_at[def->index] = *index;
            else if (pass == WALK_USES)
               for_each_read(c, instr, note_use, *index);
            else if (pass == WALK_CODE) {
               instruction(c, instr, breaks, head);
               for_each_read(c, instr, release, *index);
            }
            (*index)++;
            if (c->failed)
               return;
         }
         break;
      case nir_cf_node_if: {
         /* the test -- p0 = cond's bits are 0 (a boolean is 0.0 or 1.0
          * here), then `p0? br`, as iOS's branches have it -- past the
          * then-list where it fails; the else-list past the then-list's
          * end */
         nir_if *nif = nir_cf_node_as_if(node);
         struct operand cond = resolve(nir_get_scalar(nif->condition.ssa, 0));
         int at = (*index)++;
         unsigned to_else = 0, to_end = 0;

         if (pass == WALK_USES)
            note_use(c, cond, at);
         if (pass == WALK_CODE) {
            struct scratch sc = { 0 };

            emit(c, usse_vtst_bits(0, get(c, cond, TAKES_LANE_Y | TAKES_SA, &sc), true));
            scratch_give_back(c, &sc);
            release(c, cond, at);
            to_else = branch(c, 1);
         }
         c->depth++;
         walk(c, &nif->then_list, pass, index, breaks, head);
         if (pass == WALK_CODE && !exec_list_is_empty(&nif->else_list) &&
             !nir_cf_list_is_empty_block(&nif->else_list))
            to_end = branch(c, 0);
         if (pass == WALK_CODE)
            branch_to(c, to_else, here(c));
         walk(c, &nif->else_list, pass, index, breaks, head);
         if (pass == WALK_CODE && to_end)
            branch_to(c, to_end, here(c));
         c->depth--;
         break;
      }
      case nir_cf_node_loop: {
         /* the body, a branch back to its start; a break past it */
         nir_loop *loop = nir_cf_node_as_loop(node);
         unsigned k = c->nloops++, start_code = here(c);
         struct util_dynarray mine;
         int start = *index, end;

         if (nir_loop_has_continue_construct(loop)) {
            fail(c, "a loop with a continue construct");
            return;
         }
         /* (a loop's span is k-th in the order the loops start, the same
          * in every pass: an inner loop's after its outer one's -- taken
          * at the end, the outer loop had the inner one's span, and what
          * it reads lived to the inner loop's end, M31) */
         if (pass == WALK_NUMBER) {
            struct loop_span span = { start, -1 };

            util_dynarray_append(&c->loops, span);
         }
         if (pass == WALK_USES) {
            if (c->nactive == ARRAY_SIZE(c->active)) {
               fail(c, "loops nested too deep");
               return;
            }
            c->active[c->nactive++] = *util_dynarray_element(&c->loops, struct loop_span, k);
         }
         util_dynarray_init(&mine, NULL);
         c->depth++;
         walk(c, &loop->body, pass, index, &mine, start_code);
         c->depth--;
         end = (*index)++;
         if (pass == WALK_NUMBER)
            util_dynarray_element(&c->loops, struct loop_span, k)->end = end;
         if (pass == WALK_USES)
            c->nactive--;
         if (pass == WALK_CODE) {
            branch_to(c, branch(c, 0), start_code);
            util_dynarray_foreach(&mine, unsigned, at)
               branch_to(c, *at, here(c));
            /* what was kept alive for the loop */
            for (unsigned id = 0; id < c->nvalues; id++)
               if (c->last_use[id] == end && c->owned[id]) {
                  give_back(c, c->loc[id].num - (c->vs ? c->pa_base : 0));
                  c->owned[id] = false;
               }
         }
         util_dynarray_fini(&mine);
         break;
      }
      default:
         fail(c, "no such control flow");
         return;
      }
   }
}

/* NIR to instructions, after the opening PHAS, for either stage: the
 * shader lowered to scalar float arithmetic, its ifs flattened where they
 * can be, what is left of them and the loops as branches (M20), its values
 * given temporaries in the order NIR has them.  False (c->failed, c->why)
 * when it cannot be. */
/* A vertex program's start (M26): each attribute the fetch put in pa4n..
 * as it is in memory made four floats -- bytes unpacked (the top two
 * first, the word they come from last), the components the format does
 * not have 0, 0, 1 */
static void
vs_prologue(struct comp *c)
{
   for (unsigned a = 0; a < c->nattrs; a++) {
      unsigned kind = SGX_ATTR_KIND(c->attr[a]), n = SGX_ATTR_COMPS(c->attr[a]);
      struct usse_reg r = usse_reg(USSE_PA, 4 * a);

      if (kind == SGX_ATTR_CONST)
         continue;
      if (kind == SGX_ATTR_U8N) {
         if (n > 2)
            emit(c, usse_unpack_unorm8(usse_reg(USSE_PA, 4 * a + 2), r, 2));
         emit(c, usse_unpack_unorm8(r, r, 0));
      }
      for (unsigned i = n; i < 4; i++)
         emit(c, usse_limm(usse_reg(USSE_PA, 4 * a + i), f32_bits(i == 3 ? 1.0f : 0.0f)));
   }
}

struct latest {
   nir_block *block;
   nir_instr *instr;
};

static bool
note_latest(nir_src *src, void *data)
{
   struct latest *l = data;
   nir_instr *d = nir_def_instr(src->ssa);

   if (d->block == l->block && (!l->instr || d->index > l->instr->index))
      l->instr = d;
   return true;
}

/* instr up to just after the last of what it reads in its block (or of
 * after, when that is later) -- the block's start when it reads nothing of
 * the block's */
static void
hoist(nir_function_impl *impl, nir_instr *instr, nir_instr *after)
{
   struct latest l = { instr->block, after };
   nir_block *b = instr->block;

   nir_foreach_src(instr, note_latest, &l);
   nir_instr_remove(instr);
   if (l.instr)
      nir_instr_insert_after(l.instr, instr);
   else
      nir_instr_insert(nir_before_block_after_phis(b), instr);
   nir_index_instrs(impl);
}

/* A vertex shader's outputs stored as soon as their values are there: the
 * GLSL compiler stores them all at the end, and every value for them was
 * alive until then -- eight vec4 varyings took more temporaries than there
 * are (glvary, M30).  A store stays after the ones before it to the same
 * output. */
static void
store_outputs_early(nir_shader *s)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);

   nir_foreach_block(b, impl)
      nir_foreach_instr(instr, b)
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_output)
            return;     /* (an output read back: left as it is) */
   nir_index_instrs(impl);
   nir_foreach_block(b, impl) {
      nir_foreach_instr_safe(instr, b) {
         nir_intrinsic_instr *in;
         nir_instr *vec, *after = NULL;

         if (instr->type != nir_instr_type_intrinsic)
            continue;
         in = nir_instr_as_intrinsic(instr);
         if (in->intrinsic != nir_intrinsic_store_output)
            continue;
         for (nir_instr *p = nir_instr_prev(instr); p && !after; p = nir_instr_prev(p))
            if (p->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(p)->intrinsic == nir_intrinsic_store_output &&
                nir_intrinsic_base(nir_instr_as_intrinsic(p)) == nir_intrinsic_base(in))
               after = p;
         /* (the vec4 the value is made into first, when it is the store's
          * alone) */
         vec = nir_def_instr(in->src[0].ssa);
         if (vec->block == b && vec->type == nir_instr_type_alu &&
             nir_op_is_vec(nir_instr_as_alu(vec)->op) && list_is_singular(&in->src[0].ssa->uses))
            hoist(impl, vec, NULL);
         hoist(impl, instr, after);
      }
   }
}

/* ---- a colour of four F16 at once (M38, M46) ------------------------------
 *
 * iOS's SDL sprite (corpus s00, s03, s11): the colour iterated and the
 * texel fetched as F16 by the PDS, two registers each (four F16 a 64-bit
 * register), then `mul.f16 pa0.xyzw, pa2.xyzw, pa0.xyzw`, `pck.u8.f16`,
 * the SOP2 that blends -- four instructions where the general way takes
 * nine (texels unpacked to F32, a channel an instruction).  A pixel's cost
 * is its instructions (M34).
 *
 * (M46) Any tree of fmul, fadd, fsub, fmin, fmax, ffma, fsat and fneg over
 * the varyings (any of their channels), the PDS's texels, constants and
 * uniforms, a tree for each channel: the four channels worked out
 * together -- one instruction for the channels that do the same operation
 * (a write mask for the others), a channel that only passes a value on
 * padded to the others' operation (times 1, plus 0).  The constants 0, 1,
 * 2 and 0.5 are src1's swizzle's own (Vita3K's SwizzleChannel); others go
 * into the program's sa pool as F16 pairs; a uniform's vec4 is packed to
 * F16 once.  PPSSPP's texture times colour, doubled (God of War's
 * commonest program), 11 instructions in F32 -> 4.
 *
 * Taken when nothing else is in the program: no discard, branch, TA
 * colour, gl_FragCoord, lookup but the PDS's, blending in the program or
 * logic op.  The colour goes to 8 bits: F16's 11 bits of mantissa are
 * what mediump's are, and enough for highp's colour too. */
#define F16_SEL_0   4           /* src1's swizzle's constants */
#define F16_SEL_1   5
#define F16_SEL_2   6
#define F16_SEL_H   7
#define F16_NO_SEL  0xff
#define F16_MAX_MADE 96
/* 96: iOS's own blur of 11 taps is 47 instructions, ours a few
 * more; the general way's was 138 */
#define F16_MAX_CODE 96

/* four F16: lane i is lane sw[i] (0..3) of the pair reg, or src1's
 * constant sw[i] (F16_SEL_*) */
struct f16o {
   struct usse_reg reg;
   uint8_t sw[4];
   bool neg;
};

struct f16g {
   struct comp *c;
   unsigned ntemp;                      /* temporary pairs: treg(c, 2 k) */
   struct {
      nir_def *def;
      uint8_t comp, pair, lane;
   } made[F16_MAX_MADE];                /* the values worked out, where */
   unsigned nmade;
   struct {
      unsigned word;                    /* a uniform vec4's first sa word */
      struct usse_reg reg;              /* its four F16 */
   } packed[8];
   unsigned npacked;
   /* (M46) the F32 values of lookups' coordinates worked out, where; the
    * odd half of a pair taken for them, or -1 */
   struct {
      nir_def *def;
      uint8_t comp;
      struct usse_reg reg;
   } f32made[16];
   unsigned nf32made;
   int f32_spare;
   bool failed;
   unsigned hw;                         /* the most pairs ever taken at once */
   /* (M50) a lookup's coordinates or a kill's comparison being worked out:
    * what F32 cannot make (a texel, a varying iterated as F16, the colour's
    * arithmetic of them) the colour's tree makes in F16, then unpacked --
    * of a texel, and of no varying but the colour's own (colour_inputs: a
    * texture coordinate keeps F32's precision, or the program is not F16) */
   bool chain;
   unsigned colour_inputs;
   /* the pair f16_into() is asked to fill next, and its lanes that
    * hold nothing (written over freely: VMAD2 writes lanes by halves), or
    * -1 */
   int spare_pair;
   unsigned spare_lanes;
   bool no_mad;                         /* f16_mad() not taken */
   unsigned nmad;                       /* the VMAD2s it made */
   /* (v2) the second way, for programs the first refuses: the
    * values used more than once made once, at the points where nothing is
    * half made (f16_share()), and kept below floor -- a pop never goes
    * under it.  nodes: the program's ALU values reached from the colour and
    * the chained lookups' coordinates, uses counted, order a post-order
    * (what a value reads before it) */
   bool v2;
   unsigned floor;
   struct {
      nir_def *def;
      uint8_t comp, uses;
      uint16_t roots;     /* what reads it: bit k lookup k's coordinates, 15 the colour */
   } nodes[256];          /* (glmark2 refract's real shader: over 128) */
   bool roots_ok;         /* every node's roots known (f16_roots()); each
                           * shared value is then made when the first root
                           * that reads it is about to be worked out, not as
                           * soon as it can be */
   /* p0 holds the comparison p0_c (the last VTST's) */
   bool p0_ok;
   nir_scalar p0_c;
   /* what reads each lookup's texel (its def, the roots of the
    * values that read it): a texel only finished roots read is dead, its
    * pair room for shared values (f16_room()) */
   nir_def *texdef[12];
   uint16_t texroots[12];
   unsigned ntex;
   uint16_t order[256];
   unsigned nnodes, norder;
   bool nodes_full;
};

/* src2's swizzles, Vita3K's table (usse-dis.py's VEC4_STD) but its last,
 * xyz1 */
static const uint8_t f16_sw2[15][4] = {
   { 0, 0, 0, 0 }, { 1, 1, 1, 1 }, { 2, 2, 2, 2 }, { 3, 3, 3, 3 },
   { 0, 1, 2, 3 }, { 1, 2, 3, 3 }, { 0, 1, 2, 2 }, { 0, 0, 1, 2 },
   { 0, 1, 0, 1 }, { 0, 1, 3, 2 }, { 2, 0, 1, 3 }, { 2, 3, 2, 3 },
   { 1, 2, 0, 2 }, { 0, 0, 1, 1 }, { 0, 2, 3, 3 },
};
static const uint8_t f16_xyzw[4] = { 0, 1, 2, 3 };

static unsigned fs_sa_end(const struct comp *c);

static unsigned
f16_temp(struct f16g *g)
{
   if (2 * (g->ntemp + 1) > MAX_TEMPS)
      g->failed = true;
   g->ntemp++;
   g->hw = MAX2(g->hw, g->ntemp);
   return g->ntemp - 1;
}

/* the pairs from level on free again: what was worked out in them
 * forgotten (made again where it is needed).  An operand of the colour's
 * tree is worked out into its own pair, and the pairs its operands took
 * on the way are dead once it is there -- a stack, as deep as the tree:
 * glmark2's blur of 10 lookups took 70 registers a pixel, a pair for every
 * product and sum, where 64 is all a pixel has */
static void
f16_pop(struct f16g *g, unsigned level)
{
   if (g->v2)
      level = MAX2(level, g->floor);
   if (g->ntemp <= level)
      return;
   g->ntemp = level;
   for (unsigned k = 0; k < g->nmade;) {
      if (g->made[k].pair >= level)
         g->made[k] = g->made[--g->nmade];
      else
         k++;
   }
   for (unsigned k = 0; k < g->npacked;) {
      if (g->packed[k].reg.bank == USSE_TEMP && g->packed[k].reg.num >= 2 * level)
         g->packed[k] = g->packed[--g->npacked];
      else
         k++;
   }
   for (unsigned k = 0; k < g->nf32made;) {
      if (g->f32made[k].reg.bank == USSE_TEMP && g->f32made[k].reg.num >= 2 * level)
         g->f32made[k] = g->f32made[--g->nf32made];
      else
         k++;
   }
   if (g->f32_spare >= (int)(2 * level))
      g->f32_spare = -1;
}

static struct usse_reg
f16_reg(struct f16g *g, unsigned pair)
{
   return treg(g->c, 2 * pair);
}

static uint8_t
f16_const_sel(uint32_t bits)
{
   switch (bits) {
   case 0x00000000: return F16_SEL_0;
   case 0x3f800000: return F16_SEL_1;
   case 0x40000000: return F16_SEL_2;
   case 0x3f000000: return F16_SEL_H;
   default:         return F16_NO_SEL;
   }
}

/* an F16 pair in the program's sa pool (plan_constants()'s): its word */
static int
f16_pool(struct comp *c, const uint16_t h[4])
{
   uint32_t lo = h[0] | (uint32_t)h[1] << 16, hi = h[2] | (uint32_t)h[3] << 16;
   unsigned k;

   for (k = 0; k < c->nkconst; k++)
      if (!(c->kconst_derived >> k & 1) && c->kconst[2 * k] == lo && c->kconst[2 * k + 1] == hi)
         return c->kconst_sa + 2 * k;
   if (k == SGX_FS_MAX_KCONST || c->kconst_sa + 2 * (k + 1) > 128) {
      if (sgx_debug("f16"))
         mesa_logi("sgx: not F16: the constant pool is full (%u pairs from sa%u)", k,
                   c->kconst_sa);
      return -1;
   }
   c->kconst[2 * k] = lo;
   c->kconst[2 * k + 1] = hi;
   c->nkconst++;
   return c->kconst_sa + 2 * k;
}

/* (M46) a pair of the constant pool that the draw works out from the sa
 * words before it (sgx_fs_derived): its first word, or -1 when the pool is
 * full */
static int
f16_derived(struct comp *c, unsigned kind, unsigned a, bool neg_a, unsigned b, bool neg_b)
{
   unsigned k = c->nkconst;

   for (unsigned i = 0; i < c->nderived; i++) {
      const struct sgx_fs_derived *d = &c->derived[i];

      if (d->kind == kind && d->a == a && d->b == b && d->neg_a == neg_a && d->neg_b == neg_b)
         return c->kconst_sa + 2 * d->pair;
   }
   if (k == SGX_FS_MAX_KCONST || c->kconst_sa + 2 * (k + 1) > 128 ||
       c->nderived == SGX_FS_MAX_DERIVED)
      return -1;
   c->kconst[2 * k] = c->kconst[2 * k + 1] = 0;
   c->kconst_derived |= 1u << k;
   c->nkconst++;
   c->derived[c->nderived++] = (struct sgx_fs_derived){ kind, k, a, b, neg_a, neg_b };
   return c->kconst_sa + 2 * k;
}

/* whether sa word w is a uniform's, or the first of a pair the draw works
 * out -- what a derived pair may be made of */
static bool
f16_derivable(const struct comp *c, struct usse_reg r)
{
   if (r.bank != USSE_SA || r.abs)
      return false;
   if (r.num < c->sa_uniforms)
      return true;
   for (unsigned i = 0; i < c->nderived; i++)
      if (r.num == c->kconst_sa + 2 * c->derived[i].pair &&
          c->derived[i].kind != SGX_DERIVED_F16)
         return true;
   return false;
}

/* a uniform's vec4 (from sa word w0) as F16: a pair of the pool the draw
 * packs (M46) -- else packed by the program, for every pixel, once */
static bool
f16_uniform(struct f16g *g, unsigned w0, struct usse_reg *r)
{
   unsigned p;
   int w;

   for (unsigned k = 0; k < g->npacked; k++)
      if (g->packed[k].word == w0) {
         *r = g->packed[k].reg;
         return true;
      }
   if (g->npacked == ARRAY_SIZE(g->packed))
      return false;
   if ((w = f16_derived(g->c, SGX_DERIVED_F16, w0, false, 0, false)) >= 0) {
      *r = usse_reg(USSE_SA, w);
   } else {
      p = f16_temp(g);
      emit(g->c, usse_pack_f16(f16_reg(g, p), usse_reg(USSE_SA, w0), 0xf));
      *r = f16_reg(g, p);
   }
   g->packed[g->npacked].word = w0;
   g->packed[g->npacked++].reg = *r;
   return true;
}

enum f16_kind { F16K_NONE, F16K_REG, F16K_CONST, F16K_UNIFORM, F16K_ALU };

struct f16leaf {
   enum f16_kind kind;
   nir_scalar s;
   struct usse_reg reg;                 /* REG: the pair, lane its lane */
   uint8_t lane;
   uint32_t bits;                       /* CONST */
   unsigned word;                       /* UNIFORM: its sa word */
   nir_op op;                           /* ALU */
};

static struct f16leaf
f16_leaf(struct f16g *g, nir_scalar s)
{
   struct comp *c = g->c;
   struct f16leaf l = { .kind = F16K_NONE };

   s = nir_scalar_chase_movs(s);
   l.s = s;
   for (unsigned k = 0; k < g->nmade; k++)
      if (g->made[k].def == s.def && g->made[k].comp == s.comp) {
         l.kind = F16K_REG;
         l.reg = f16_reg(g, g->made[k].pair);
         l.lane = g->made[k].lane;
         return l;
      }
   if (nir_scalar_is_const(s)) {
      l.kind = F16K_CONST;
      l.bits = (uint32_t)nir_scalar_as_uint(s);
      return l;
   }
   if (nir_scalar_is_alu(s)) {
      l.kind = F16K_ALU;
      l.op = nir_scalar_alu_op(s);
      return l;
   }
   if (nir_def_instr(s.def)->type == nir_instr_type_tex) {
      for (unsigned k = 0; k < c->nfetch; k++)
         if (&c->fetch[k]->instr == nir_def_instr(s.def) && s.comp < 4) {
            l.kind = F16K_REG;
            l.reg = usse_reg(USSE_PA, c->fetch_pa + 2 * k);
            l.lane = s.comp;
         }
      return l;
   }
   if (nir_scalar_is_intrinsic(s)) {
      nir_intrinsic_instr *in = nir_def_as_intrinsic(s.def);

      if (in->intrinsic == nir_intrinsic_load_input) {
         int slot = input_slot(in);
         unsigned comp = nir_intrinsic_component(in) + s.comp;

         /* (not a varying iterated F32 for a lookup's coordinates, M46) */
         if (slot >= 0 && c->input_of_slot[slot] >= 0 && comp < 4 &&
             !(c->in_f32 >> c->input_of_slot[slot] & 1)) {
            l.kind = F16K_REG;
            l.reg = usse_reg(USSE_PA, c->in_pa[c->input_of_slot[slot]]);
            l.lane = comp;
         }
      } else if (in->intrinsic == nir_intrinsic_load_uniform && nir_src_is_const(in->src[0])) {
         unsigned at = (nir_intrinsic_base(in) + nir_src_as_uint(in->src[0])) * 4 + s.comp;

         if (at < c->sa_uniforms) {
            l.kind = F16K_UNIFORM;
            l.word = at;
         }
      }
   }
   return l;
}

/* the table's swizzle for o as src2 on the lanes in mask, or -1 */
static int
f16_sw2_of(const struct f16o *o, unsigned mask)
{
   if (o->neg)
      return -1;
   for (unsigned k = 0; k < ARRAY_SIZE(f16_sw2); k++) {
      bool ok = true;

      for (unsigned i = 0; i < 4 && ok; i++)
         ok = !(mask & 1u << i) || o->sw[i] == f16_sw2[k][i];
      if (ok)
         return k;
   }
   return -1;
}

static bool f16_operand_x(struct f16g *g, const nir_scalar *s, const uint8_t *csel,
                          unsigned mask, struct f16o *o, bool into);

static bool
f16_operand(struct f16g *g, const nir_scalar *s, const uint8_t *csel, unsigned mask,
            struct f16o *o)
{
   return f16_operand_x(g, s, csel, mask, o, true);
}

/* pair's lanes in mask = o's lanes: o times 1 */
static bool
f16_move(struct f16g *g, const struct f16o *o, unsigned mask, unsigned pair)
{
   static const uint16_t ones[4] = { 0x3c00, 0x3c00, 0x3c00, 0x3c00 };
   struct usse_reg src1 = o->reg;
   int k = f16_sw2_of(o, mask), w;

   if (k >= 0) {
      /* 1 (src1's constants) times o */
      const uint8_t one[4] = { F16_SEL_1, F16_SEL_1, F16_SEL_1, F16_SEL_1 };

      emit(g->c, usse_hop_ex(USSE_NMAD_MUL, f16_reg(g, pair), mask, usse_reg(USSE_PA, 0),
                             one[0] | one[1] << 3 | one[2] << 6 | one[3] << 9, o->reg, k));
      return true;
   }
   /* o (src1, as it is) times a pair of ones from the pool */
   if ((w = f16_pool(g->c, ones)) < 0)
      return false;
   src1.neg = o->neg;
   emit(g->c, usse_hop_ex(USSE_NMAD_MUL, f16_reg(g, pair), mask, src1,
                          o->sw[0] | o->sw[1] << 3 | o->sw[2] << 6 | o->sw[3] << 9,
                          usse_reg(USSE_SA, w), 4));
   return true;
}

static bool f16_pool_const(struct f16g *g, struct f16o *o, unsigned mask);

/* pair's lanes in mask = a op b: b as src2 if the table has its swizzle,
 * else a (the operations are commutative), else b moved first */
static bool
f16_emit(struct f16g *g, enum usse_nmad_op op, unsigned pair, unsigned mask, struct f16o a,
         struct f16o b)
{
   int k = f16_sw2_of(&b, mask);

   if (k < 0 && (k = f16_sw2_of(&a, mask)) >= 0) {
      struct f16o t = a;

      a = b;
      b = t;
   }
   /* (v2) neither fits src2 but one is all constants (NIR's 1 - x:
    * x negated, 1 a swizzle constant): that one from the pool as src2, the
    * other src1 -- no move */
   if (k < 0 && g->v2) {
      struct f16o pa = a, pb = b;

      if (!pa.neg && f16_pool_const(g, &pa, mask)) {
         a = b;
         b = pa;
         k = f16_sw2_of(&b, mask);
      } else if (!pb.neg && f16_pool_const(g, &pb, mask)) {
         b = pb;
         k = f16_sw2_of(&b, mask);
      }
   }
   if (k < 0) {
      unsigned p = f16_temp(g);

      if (!f16_move(g, &b, mask, p))
         return false;
      b.reg = f16_reg(g, p);
      memcpy(b.sw, f16_xyzw, 4);
      b.neg = false;
      k = 4;
   }
   a.reg.neg = a.neg;
   emit(g->c, usse_hop_ex(op, f16_reg(g, pair), mask, a.reg,
                          a.sw[0] | a.sw[1] << 3 | a.sw[2] << 6 | a.sw[3] << 9, b.reg, k));
   return !g->failed;
}

static enum usse_nmad_op
f16_nmad(nir_op op)
{
   switch (op) {
   case nir_op_fmul: return USSE_NMAD_MUL;
   case nir_op_fmin: return USSE_NMAD_MIN;
   case nir_op_fmax: return USSE_NMAD_MAX;
   default:          return USSE_NMAD_ADD;  /* fadd, fsub (b negated) */
   }
}

static bool
f16_alu_ok(nir_op op, bool v2)
{
   return op == nir_op_fmul || op == nir_op_fadd || op == nir_op_fsub || op == nir_op_fmin ||
          op == nir_op_fmax || op == nir_op_ffma || op == nir_op_fsat || op == nir_op_fneg ||
          /* (v2) VCOMP's on F16, and a select on a comparison
           * (iOS's refract, corpus r01) */
          (v2 && (op == nir_op_frsq || op == nir_op_frcp || op == nir_op_flog2 ||
                  op == nir_op_fexp2 || op == nir_op_fsqrt || op == nir_op_bcsel ||
                  op == nir_op_b32csel));
}

/* c a comparison of two floats the F16 tree can make: its operands
 * and the comparison (a CMP b) */
static bool
f16_cmp_of(nir_scalar c, nir_scalar *a, nir_scalar *b, enum usse_cmp *cmp)
{
   c = nir_scalar_chase_movs(c);
   if (!nir_scalar_is_alu(c))
      return false;
   switch (nir_scalar_alu_op(c)) {
   case nir_op_flt: case nir_op_flt32:   *cmp = USSE_CMP_LT; break;
   case nir_op_fge: case nir_op_fge32:   *cmp = USSE_CMP_GE; break;
   case nir_op_feq: case nir_op_feq32:   *cmp = USSE_CMP_EQ; break;
   case nir_op_fneu: case nir_op_fneu32: *cmp = USSE_CMP_NE; break;
   default:
      return false;
   }
   *a = nir_scalar_chase_alu_src(c, 0);
   *b = nir_scalar_chase_alu_src(c, 1);
   return true;
}

static enum usse_comp_op
f16_comp_op(nir_op op)
{
   switch (op) {
   case nir_op_frcp:  return USSE_COMP_RCP;
   case nir_op_flog2: return USSE_COMP_LOG2;
   case nir_op_fexp2: return USSE_COMP_EXP2;
   default:           return USSE_COMP_RSQ;   /* frsq; fsqrt its rcp after */
   }
}

/* what works a lane out, for grouping lanes: an operation, or -1 for a
 * value as it is (a leaf, or a constant forced) */
static int
f16_key(const struct f16leaf *l, const uint8_t *csel, unsigned i)
{
   if ((csel && csel[i] != F16_NO_SEL) || l[i].kind != F16K_ALU || l[i].op == nir_op_fneg)
      return -1;
   return l[i].op;
}

static void
f16_remember(struct f16g *g, nir_scalar s, unsigned pair, unsigned lane)
{
   if (g->nmade < F16_MAX_MADE) {
      g->made[g->nmade].def = s.def;
      g->made[g->nmade].comp = s.comp;
      g->made[g->nmade].pair = pair;
      g->made[g->nmade++].lane = lane;
   }
}

/* what was remembered in pair's lanes in mask, forgotten (written over) */
static void
f16_forget_lanes(struct f16g *g, unsigned pair, unsigned mask)
{
   for (unsigned k = 0; k < g->nmade;) {
      if (g->made[k].pair == pair && (mask >> g->made[k].lane & 1))
         g->made[k] = g->made[--g->nmade];
      else
         k++;
   }
}

/* VMAD2's swizzles (usse_fmad_ex): src0's, src1's, src2's -- the
 * first five, the ones iOS's F16 code is seen with (xxxx .. wwww, xyzw) */
static const uint8_t f16_mad_sw[3][5][4] = {
   { { 0, 0, 0, 0 }, { 1, 1, 1, 1 }, { 2, 2, 2, 2 }, { 3, 3, 3, 3 }, { 0, 1, 2, 3 } },
   { { 0, 0, 0, 0 }, { 1, 1, 1, 1 }, { 2, 2, 2, 2 }, { 3, 3, 3, 3 }, { 0, 1, 2, 3 } },
   { { 0, 0, 0, 0 }, { 1, 1, 1, 1 }, { 2, 2, 2, 2 }, { 3, 3, 3, 3 }, { 0, 1, 2, 3 } },
};

static int
f16_mad_sw_of(const struct f16o *o, unsigned src, unsigned mask)
{
   for (unsigned k = 0; k < 5; k++) {
      bool ok = true;

      u_foreach_bit(i, mask)
         ok &= o->sw[i] == f16_mad_sw[src][k][i];
      if (ok)
         return k;
   }
   return -1;
}

static bool
f16_into(struct f16g *g, const nir_scalar *s, const uint8_t *csel, unsigned mask, unsigned pair);

/* (v2) an operand whose lanes in mask are all src1's swizzle
 * constants (0, 1, 2, 0.5) as a pair of the constant pool instead: VMAD2's
 * swizzle tables have no constants (iOS reads its constant registers,
 * `c15.yyyy`).  False when some lane is not one (left as it is) */
static bool
f16_pool_const(struct f16g *g, struct f16o *o, unsigned mask)
{
   static const uint16_t h[4] = { 0x0000, 0x3c00, 0x4000, 0x3800 };   /* 0 1 2 0.5 */
   uint16_t v[4] = { 0 };
   int w;

   u_foreach_bit(i, mask) {
      if (o->sw[i] < F16_SEL_0 || o->sw[i] > F16_SEL_H)
         return false;
      v[i] = h[o->sw[i] - F16_SEL_0];
   }
   if (!g->v2 || (w = f16_pool(g->c, v)) < 0)
      return false;
   o->reg = usse_reg(USSE_SA, w);
   o->reg.neg = false;
   memcpy(o->sw, f16_xyzw, 4);
   return true;
}

/* pair's lanes in group = x * y + d in one instruction, VMAD2 on
 * F16 -- iOS's blur (corpus b03) is a texel times its weight plus the sum
 * so far, `mad.f16 r0.xyzw, r10.xyzw, sa18.xxxx, r0.xyzw`, once a tap,
 * where a product and a sum were two (and the product a pair of its own).
 * x and y as they are (a texel, the pool's constant, a uniform); d as it
 * is, or worked out into pair itself first -- the sum of the taps before,
 * one pair however long the chain.  VMAD2 writes lanes by halves: those of
 * the halves not in group must be free (lanes free: nothing in them, or
 * written later).  *done false with nothing emitted when it does not
 * apply. */
static bool
f16_mad(struct f16g *g, const nir_scalar *x, const nir_scalar *y, const nir_scalar *d,
        unsigned group, unsigned pair, unsigned free, bool *done, bool negp)
{
   unsigned halves = (group & 3 ? 3 : 0) | (group & 0xc ? 0xc : 0);
   struct usse_reg dest = f16_reg(g, pair);
   struct f16o ox, oy, od, t;
   bool in_pair = false;
   int s0, s1, s2;

   *done = false;
   if (g->no_mad || (halves & ~group & ~free))
      return true;
   if (!f16_operand_x(g, x, NULL, group, &ox, false) ||
       !f16_operand_x(g, y, NULL, group, &oy, false)) {
      /* (v2) a factor that is not a leaf, the other one and the
       * addend leaves: the factor worked out into pair itself, the VMAD2
       * then reads and writes it -- one half written, nothing read from a
       * half written before (iOS's `mad.f16 pa2.xy, pa2.xxxx, -sa18.zzzz,
       * c15.yyyy`, refract's k) */
      const nir_scalar *nl = NULL, *lf = NULL;
      struct f16o ol;

      if (!g->v2 || (halves != 3 && halves != 0xc) ||
          !f16_operand_x(g, d, NULL, group, &od, false))
         return true;
      if (f16_operand_x(g, y, NULL, group, &ol, false))
         nl = x, lf = y;
      else if (f16_operand_x(g, x, NULL, group, &ol, false))
         nl = y, lf = x;
      if (!nl || (f16_mad_sw_of(&ol, 1, group) < 0 && !f16_pool_const(g, &ol, group)) ||
          (f16_mad_sw_of(&od, 2, group) < 0 && !f16_pool_const(g, &od, group)))
         return true;
      g->spare_pair = pair;
      g->spare_lanes = free;
      if (!f16_into(g, nl, NULL, group, pair))
         return false;
      /* (the addend and the leaf factor read again: what the factor's work
       * made may have moved them) */
      if (!f16_operand_x(g, lf, NULL, group, &oy, false) ||
          !f16_operand_x(g, d, NULL, group, &od, false))
         return false;
      ox.reg = dest;
      memcpy(ox.sw, f16_xyzw, 4);
      ox.neg = false;
      in_pair = true;
   }
   /* src0 a temporary or primary attribute, not negated: the product's
    * sign on src1 */
   if ((ox.reg.bank != USSE_TEMP && ox.reg.bank != USSE_PA) || f16_mad_sw_of(&ox, 0, group) < 0) {
      t = ox;
      ox = oy;
      oy = t;
   }
   oy.neg ^= ox.neg ^ negp;
   ox.neg = false;
   /* (v2) a factor of constants from the pool */
   if (f16_mad_sw_of(&oy, 1, group) < 0)
      f16_pool_const(g, &oy, group);
   s0 = f16_mad_sw_of(&ox, 0, group);
   s1 = f16_mad_sw_of(&oy, 1, group);
   if ((ox.reg.bank != USSE_TEMP && ox.reg.bank != USSE_PA) || s0 < 0 || s1 < 0 ||
       (!in_pair && ox.reg.bank == dest.bank && ox.reg.num == dest.num) ||
       (oy.reg.bank == dest.bank && oy.reg.num == dest.num)) {
      if (in_pair)
         return false;   /* (pair written: no way back) */
      return true;
   }
   if (in_pair) {
      s2 = f16_mad_sw_of(&od, 2, group);
      if (s2 < 0 && f16_pool_const(g, &od, group))
         s2 = f16_mad_sw_of(&od, 2, group);
      if (s2 < 0)
         return false;   /* (pair written: no way back) */
   } else if (f16_operand_x(g, d, NULL, group, &od, false)) {
      s2 = f16_mad_sw_of(&od, 2, group);
      /* (v2) an addend of constants from the pool (NIR's 1 - d d) */
      if (s2 < 0 && f16_pool_const(g, &od, group))
         s2 = f16_mad_sw_of(&od, 2, group);
      if (s2 < 0)
         return true;
   } else {
      /* (v2) an addend negated in every lane: what it negates
       * worked out into pair, the VMAD2's src2 negated (iOS's `mad.f16 r0,
       * r6, sa18.zzzz, -r2`) -- not a move that negates it first */
      nir_scalar dn[4];
      bool alln = g->v2;

      u_foreach_bit(j, group) {
         nir_scalar t = nir_scalar_chase_movs(d[j]);

         if (alln && nir_scalar_is_alu(t) && nir_scalar_alu_op(t) == nir_op_fneg)
            dn[j] = nir_scalar_chase_alu_src(t, 0);
         else
            alln = false;
      }
      g->spare_pair = pair;
      g->spare_lanes = free;
      if (!f16_into(g, alln ? dn : d, NULL, group, pair))
         return false;
      od.reg = dest;
      memcpy(od.sw, f16_xyzw, 4);
      od.neg = alln;
      s2 = 4;
   }
   oy.reg.neg = oy.neg;
   od.reg.neg = od.neg;
   emit(g->c, usse_fmad16_ex(dest, (halves & 3 ? 1 : 0) | (halves & 0xc ? 4 : 0), ox.reg, s0,
                             oy.reg, s1, od.reg, s2));
   f16_forget_lanes(g, pair, halves);
   g->nmad++;
   *done = true;
   return !g->failed;
}

/* pair's lanes in mask = s's (csel: lanes that are a constant of src1's
 * swizzle instead) */
/* (v2) the pairs working s out takes, Sethi-Ullman's way: a leaf
 * (a register, a uniform, a constant, a value made and kept) none; an
 * operation its own pair over its operands', the hungriest first -- an
 * operand's pair stays while the next is worked out above it */
static unsigned
f16_need1(struct f16g *g, nir_scalar s, unsigned depth)
{
   struct f16leaf l;
   unsigned n[3] = { 0 }, k, ni;

   s = nir_scalar_chase_movs(s);
   l = f16_leaf(g, s);
   if (l.kind != F16K_ALU)
      return 0;
   if (l.op == nir_op_fneg)
      return f16_need1(g, nir_scalar_chase_alu_src(s, 0), depth);
   if (depth > 32)
      return 1;
   ni = MIN2(nir_op_infos[l.op].num_inputs, 3);
   for (k = 0; k < ni; k++)
      n[k] = f16_need1(g, nir_scalar_chase_alu_src(s, k), depth + 1);
   /* (sorted, largest first) */
   for (unsigned i = 0; i < ni; i++)
      for (unsigned j = i + 1; j < ni; j++)
         if (n[j] > n[i]) {
            unsigned t = n[i];

            n[i] = n[j];
            n[j] = t;
         }
   return 1 + MAX3(n[0], ni > 1 ? n[1] + 1 : 0, ni > 2 ? n[2] + 2 : 0);
}

static unsigned
f16_need(struct f16g *g, const nir_scalar *s, const uint8_t *csel, unsigned mask)
{
   unsigned n = 0;

   u_foreach_bit(i, mask)
      if (!(csel && csel[i] != F16_NO_SEL))
         n = MAX2(n, f16_need1(g, s[i], 0));
   return n;
}

/* (v2) two operands, the hungrier worked out first (v2 only) */
static bool
f16_operand2(struct f16g *g, const nir_scalar *a, const uint8_t *ca, struct f16o *oa,
             const nir_scalar *b, const uint8_t *cb, struct f16o *ob, unsigned mask)
{
   if (g->v2 && f16_need(g, b, cb, mask) > f16_need(g, a, ca, mask))
      return f16_operand(g, b, cb, mask, ob) && f16_operand(g, a, ca, mask, oa);
   return f16_operand(g, a, ca, mask, oa) && f16_operand(g, b, cb, mask, ob);
}

/* (v2) s as a dot product: a sum (fadd, ffma) of 2 to 4 products
 * (fmul, or ffma's), NIR's scalarised fdot2..4.  The factors in x[] and
 * y[], each term turned so that the x's come from one value and the y's
 * from another where they do (the vectors NIR scalarised): iOS makes each
 * of refract's dot products one dp.f16 (corpus r01).  Returns the terms,
 * 0 when s is not one */
static unsigned
f16_dot_collect(nir_scalar s, nir_scalar *x, nir_scalar *y, unsigned n, unsigned depth,
                int *sign)
{
   nir_op op;
   int sg = 1;

   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s) || depth > 4 || n > 4)
      return 0;
   op = nir_scalar_alu_op(s);
   /* (a negated product: NIR's -(a.x b.x) - (a.y b.y) ..., every term the
    * same sign -- the dot product negated) */
   if (op == nir_op_fneg) {
      s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_fmul)
         return 0;
      op = nir_op_fmul;
      sg = -1;
   }
   if (op == nir_op_fmul) {
      if (n == 4 || (*sign && *sign != sg))
         return 0;
      *sign = sg;
      x[n] = nir_scalar_chase_alu_src(s, 0);
      y[n] = nir_scalar_chase_alu_src(s, 1);
      return n + 1;
   }
   if (op == nir_op_ffma) {
      if (n == 4 || (*sign && *sign != 1))
         return 0;
      *sign = 1;
      x[n] = nir_scalar_chase_alu_src(s, 0);
      y[n] = nir_scalar_chase_alu_src(s, 1);
      return f16_dot_collect(nir_scalar_chase_alu_src(s, 2), x, y, n + 1, depth + 1, sign);
   }
   if (op == nir_op_fadd) {
      unsigned m = f16_dot_collect(nir_scalar_chase_alu_src(s, 0), x, y, n, depth + 1, sign);

      return m ? f16_dot_collect(nir_scalar_chase_alu_src(s, 1), x, y, m, depth + 1, sign) : 0;
   }
   return 0;
}

static nir_def *
f16_dot_def(nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_fneg)
      s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   return s.def;
}

static unsigned
f16_dot(struct f16g *g, nir_scalar s, nir_scalar *x, nir_scalar *y, int *sign)
{
   unsigned n;

   *sign = 0;
   if (!g->v2)
      return 0;
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s) ||
       (nir_scalar_alu_op(s) != nir_op_fadd && nir_scalar_alu_op(s) != nir_op_ffma))
      return 0;
   n = f16_dot_collect(s, x, y, 0, 0, sign);
   /* (three terms or more: two are a product and a mad already, and the
    * vectors cost moves) */
   if (n < 3)
      return 0;
   /* each term turned to match the first's sides */
   for (unsigned k = 1; k < n; k++) {
      nir_def *dx = f16_dot_def(x[0]), *dy = f16_dot_def(y[0]);

      if (f16_dot_def(x[k]) != dx && f16_dot_def(y[k]) != dy &&
          (f16_dot_def(y[k]) == dx || f16_dot_def(x[k]) == dy)) {
         nir_scalar t = x[k];

         x[k] = y[k];
         y[k] = t;
      }
   }
   return n;
}

/* (v2) pair's lane j = the dot product of x[] and y[] (n terms):
 * iOS's `dp.f16 pa4.z, -pa0.xyz0, r0.xyz1` -- src1 through its swizzle,
 * the lanes past the terms its constant 0; src2 xyz1 (three terms), xyzw
 * (four) or xyxy (two), so no lane it reads is anything but a factor or 1
 * (0 times a stale NaN is not 0) */
static bool
f16_dot_emit(struct f16g *g, const nir_scalar *x, const nir_scalar *y, unsigned n, unsigned pair,
             unsigned j, int sign)
{
   unsigned mask = BITFIELD_MASK(n), sw1 = 0, sw2 = n == 4 ? 4 : n == 3 ? 15 : 8;
   nir_scalar a[4], b[4];
   struct f16o oa, ob;
   bool ident = true;

   for (unsigned i = 0; i < n; i++) {
      a[i] = x[i];
      b[i] = y[i];
   }
   if (!f16_operand2(g, a, NULL, &oa, b, NULL, &ob, mask))
      return false;
   /* the terms negated: the product's sign on src1 */
   if (sign < 0)
      oa.neg = !oa.neg;
   /* dot(a, -b) = dot(-a, b): src2 takes no negation */
   if (ob.neg) {
      ob.neg = false;
      oa.neg = !oa.neg;
   }
   for (unsigned i = 0; i < n; i++)
      ident &= ob.sw[i] == i;
   /* the terms in another order -- a sum -- so that src2's lanes
    * are one of the table's swizzles (yzw1 for pa2.wzy as well as xyz1):
    * no move first */
   if (!ident && ob.reg.bank != USSE_SA) {
      static const uint8_t perm3[6][3] = { { 0, 1, 2 }, { 0, 2, 1 }, { 1, 0, 2 },
                                           { 1, 2, 0 }, { 2, 0, 1 }, { 2, 1, 0 } };
      static const uint8_t perm2[2][3] = { { 0, 1, 2 }, { 1, 0, 2 } };

      for (unsigned q = 0; q < (n == 3 ? 6u : n == 2 ? 2u : 0u) && !ident; q++) {
         const uint8_t *pm = n == 3 ? perm3[q] : perm2[q];
         uint8_t bs[4] = { 0, 0, 0, 0 };

         for (unsigned i = 0; i < n; i++)
            bs[i] = ob.sw[pm[i]];
         /* xyz1 (15), or a table row whose first n lanes these are */
         if (n == 3 && bs[0] == 0 && bs[1] == 1 && bs[2] == 2) {
            sw2 = 15;
            ident = true;
         }
         for (unsigned k = 0; k < ARRAY_SIZE(f16_sw2) && !ident; k++) {
            bool ok = true;

            for (unsigned i = 0; i < n && ok; i++)
               ok = f16_sw2[k][i] == bs[i];
            /* (the lanes past the terms read factors' lanes: no stale
             * NaN times src1's 0) */
            for (unsigned i = n; i < 4 && ok; i++) {
               bool f = false;

               for (unsigned m = 0; m < n; m++)
                  f |= f16_sw2[k][i] == bs[m];
               ok = f;
            }
            if (ok) {
               sw2 = k;
               ident = true;
            }
         }
         if (ident) {
            uint8_t as[4];

            for (unsigned i = 0; i < n; i++)
               as[i] = oa.sw[pm[i]];
            for (unsigned i = 0; i < n; i++) {
               oa.sw[i] = as[i];
               ob.sw[i] = bs[i];
            }
         }
      }
   }
   if (!ident || ob.reg.bank == USSE_SA) {
      unsigned t = f16_temp(g);

      if (!f16_move(g, &ob, mask, t))
         return false;
      ob.reg = f16_reg(g, t);
      memcpy(ob.sw, f16_xyzw, 4);
   }
   for (unsigned i = 0; i < 4; i++)
      sw1 |= (i < n ? oa.sw[i] : F16_SEL_0) << (3 * i);
   oa.reg.neg = oa.neg;
   emit(g->c, usse_hop_ex(USSE_NMAD_DP, f16_reg(g, pair), 1u << j, oa.reg, sw1, ob.reg, sw2));
   return !g->failed;
}

static bool
f16_into(struct f16g *g, const nir_scalar *s, const uint8_t *csel, unsigned mask, unsigned pair)
{
   struct f16leaf l[4];
   unsigned todo = mask;
   /* the pair's lanes that hold nothing, when the caller said */
   unsigned spare = g->spare_pair == (int)pair ? g->spare_lanes & ~mask : 0;

   g->spare_pair = -1;

   for (unsigned i = 0; i < 4; i++)
      if ((mask & 1u << i) && !(csel && csel[i] != F16_NO_SEL)) {
         l[i] = f16_leaf(g, s[i]);
         if (l[i].kind == F16K_NONE || (l[i].kind == F16K_ALU && !f16_alu_ok(l[i].op, g->v2)))
            return false;
      }

   /* (padding) lanes whose value is what the other lanes' fmul or fadd
    * takes as an operand: times 1, plus 0, the same instruction */
   for (unsigned i = 0; i < 4 && todo; i++) {
      int key = (todo & 1u << i) ? f16_key(l, csel, i) : -2;
      unsigned xs = 0, rs = 0;

      if (key != nir_op_fmul && key != nir_op_fadd)
         continue;
      for (unsigned j = 0; j < 4; j++) {
         if (!(todo & 1u << j))
            continue;
         if (f16_key(l, csel, j) == key)
            xs |= 1u << j;
         else
            rs |= 1u << j;
      }
      for (unsigned p = 0; p < 2 && rs; p++) {
         nir_scalar a[4], b[4], *mine = p ? b : a;
         uint8_t ca[4], cb[4], *other = p ? ca : cb;
         struct f16leaf op0 = { .kind = F16K_NONE };
         bool fits = true;
         struct f16o oa, ob;

         /* the X lanes' operand p: alike (the same operation, or the same
          * pair), and each other lane the same kind of thing */
         u_foreach_bit(j, xs) {
            struct f16leaf t = f16_leaf(g, nir_scalar_chase_alu_src(l[j].s, p));

            if (op0.kind == F16K_NONE)
               op0 = t;
            fits &= t.kind == op0.kind && (t.kind != F16K_ALU || t.op == op0.op) &&
                    (t.kind != F16K_REG || (t.reg.bank == op0.reg.bank && t.reg.num == op0.reg.num));
         }
         u_foreach_bit(j, rs)
            fits &= csel && csel[j] != F16_NO_SEL ? false :
                    l[j].kind == op0.kind && (l[j].kind != F16K_ALU || l[j].op == op0.op) &&
                    (l[j].kind != F16K_REG || (l[j].reg.bank == op0.reg.bank &&
                                               l[j].reg.num == op0.reg.num));
         if (!fits || op0.kind == F16K_NONE || op0.kind == F16K_CONST)
            continue;
         memset(ca, F16_NO_SEL, 4);
         memset(cb, F16_NO_SEL, 4);
         u_foreach_bit(j, xs) {
            a[j] = nir_scalar_chase_alu_src(l[j].s, 0);
            b[j] = nir_scalar_chase_alu_src(l[j].s, 1);
         }
         u_foreach_bit(j, rs) {
            mine[j] = l[j].s;
            other[j] = key == nir_op_fmul ? F16_SEL_1 : F16_SEL_0;
         }
         if (!f16_operand2(g, a, ca, &oa, b, cb, &ob, xs | rs) ||
             !f16_emit(g, f16_nmad(key), pair, xs | rs, oa, ob))
            return false;
         u_foreach_bit(j, xs | rs)
            f16_remember(g, l[j].s, pair, j);
         todo &= ~(xs | rs);
         break;
      }
   }

   while (todo) {
      unsigned i = ffs(todo) - 1, group = 0;
      int key = f16_key(l, csel, i);

      for (unsigned j = 0; j < 4; j++)
         if ((todo & 1u << j) && f16_key(l, csel, j) == key)
            group |= 1u << j;
      todo &= ~group;

      /* (v2) the group's dot products, each one dp.f16 */
      if (g->v2 && (key == nir_op_fadd || key == nir_op_ffma)) {
         u_foreach_bit(j, group) {
            nir_scalar x[4], y[4];
            int sign;
            unsigned n = f16_dot(g, l[j].s, x, y, &sign);

            if (!n)
               continue;
            if (!f16_dot_emit(g, x, y, n, pair, j, sign))
               return false;
            f16_remember(g, l[j].s, pair, j);
            group &= ~(1u << j);
         }
         if (!group)
            continue;
      }
      /* (v2) a group whose operands lie in different registers:
       * gathered by moves into a pair each (two moves to save one
       * instruction) -- the lanes split by where their operands are, the
       * rest left for the next round */
      if (g->v2 && util_bitcount(group) > 1 && !csel &&
          (key == nir_op_fmul || key == nir_op_fadd || key == nir_op_fsub ||
           key == nir_op_fmin || key == nir_op_fmax)) {
         nir_scalar a[4], b[4];
         struct f16o oa, ob;

         u_foreach_bit(j, group) {
            a[j] = nir_scalar_chase_alu_src(l[j].s, 0);
            b[j] = nir_scalar_chase_alu_src(l[j].s, 1);
         }
         if (!f16_operand_x(g, a, NULL, group, &oa, false) ||
             !f16_operand_x(g, b, NULL, group, &ob, false)) {
            unsigned j0 = ffs(group) - 1, sub = 1u << j0;
            struct f16o a0, b0, aj, bj;

            if (f16_operand_x(g, a, NULL, sub, &a0, false) &&
                f16_operand_x(g, b, NULL, sub, &b0, false)) {
               u_foreach_bit(j, group & ~sub) {
                  if (f16_operand_x(g, a, NULL, 1u << j, &aj, false) &&
                      f16_operand_x(g, b, NULL, 1u << j, &bj, false) &&
                      aj.reg.bank == a0.reg.bank && aj.reg.num == a0.reg.num &&
                      aj.neg == a0.neg && bj.reg.bank == b0.reg.bank &&
                      bj.reg.num == b0.reg.num && bj.neg == b0.neg)
                     sub |= 1u << j;
               }
               todo |= group & ~sub;
               group = sub;
            }
         }
      }

      if (key == nir_op_fmul || key == nir_op_fadd || key == nir_op_fsub ||
          key == nir_op_fmin || key == nir_op_fmax || key == nir_op_ffma) {
         nir_scalar a[4], b[4], d[4];
         struct f16o oa, ob, od;
         unsigned t = pair;

         uint8_t cb[4];
         bool promoted = false;

         u_foreach_bit(j, group) {
            a[j] = nir_scalar_chase_alu_src(l[j].s, 0);
            b[j] = nir_scalar_chase_alu_src(l[j].s, 1);
            if (key == nir_op_ffma)
               d[j] = nir_scalar_chase_alu_src(l[j].s, 2);
         }
         /* (M46) lanes whose own value is what the others' operand pi is
          * (the same operation): times 1 (plus 0) here, their value that
          * operand's lane -- God of War's (p * t).rgb * fix with (p * t).a:
          * p * t once for the four lanes, then times fix.xyz1 (src1's
          * constant), where each operand taken lane by lane needed two
          * moves */
         if (key == nir_op_fmul || key == nir_op_fadd) {
            for (unsigned pi = 0; pi < 2 && !promoted; pi++) {
               nir_scalar pa_[4], pb_[4];
               unsigned xs = 0, ys = 0;
               struct f16o probe;

               u_foreach_bit(j, group) {
                  struct f16leaf in = f16_leaf(g, nir_scalar_chase_alu_src(l[j].s, pi));

                  if (in.kind == F16K_ALU && in.op == key)
                     xs |= 1u << j;
                  else
                     ys |= 1u << j;
               }
               if (!xs || !ys)
                  continue;
               memset(cb, F16_NO_SEL, 4);
               u_foreach_bit(j, xs) {
                  pa_[j] = nir_scalar_chase_alu_src(l[j].s, pi);
                  pb_[j] = nir_scalar_chase_alu_src(l[j].s, 1 - pi);
               }
               u_foreach_bit(j, ys) {
                  pa_[j] = pb_[j] = l[j].s;
                  cb[j] = key == nir_op_fmul ? F16_SEL_1 : F16_SEL_0;
               }
               /* (only when the other operand is one as it is) */
               if (!f16_operand_x(g, pb_, cb, group, &probe, false))
                  continue;
               memcpy(a, pa_, sizeof(a));
               memcpy(b, pb_, sizeof(b));
               promoted = true;
            }
         }
         /* a sum with a product: one VMAD2 (f16_mad) */
         if (!promoted && (key == nir_op_fadd || key == nir_op_ffma)) {
            bool done = false;

            if (key == nir_op_ffma && !f16_mad(g, a, b, d, group, pair, spare | todo, &done, false))
               return false;
            for (unsigned q = 0; q < 2 && !done && key == nir_op_fadd; q++) {
               nir_scalar x[4], y[4], dd[4];
               bool all = true;
               int neg = -1;

               u_foreach_bit(j, group) {
                  struct f16leaf m = f16_leaf(g, q ? b[j] : a[j]);
                  int ng = 0;

                  /* (v2) a negated product too: its sign on the
                   * VMAD2's src1 (NIR's 1 - d * d) */
                  if (g->v2 && m.kind == F16K_ALU && m.op == nir_op_fneg) {
                     struct f16leaf in = f16_leaf(g, nir_scalar_chase_alu_src(m.s, 0));

                     if (in.kind == F16K_ALU && in.op == nir_op_fmul) {
                        m = in;
                        ng = 1;
                     }
                  }
                  all &= m.kind == F16K_ALU && m.op == nir_op_fmul && (neg < 0 || neg == ng);
                  if (all) {
                     neg = ng;
                     x[j] = nir_scalar_chase_alu_src(m.s, 0);
                     y[j] = nir_scalar_chase_alu_src(m.s, 1);
                     dd[j] = q ? a[j] : b[j];
                  }
               }
               if (all && !f16_mad(g, x, y, dd, group, pair, spare | todo, &done, neg == 1))
                  return false;
            }
            if (done) {
               u_foreach_bit(j, group)
                  f16_remember(g, l[j].s, pair, j);
               continue;
            }
         }
         if (key == nir_op_ffma)
            t = f16_temp(g);
         if (!f16_operand2(g, a, NULL, &oa, b, promoted ? cb : NULL, &ob, group))
            return false;
         if (key == nir_op_fsub)
            ob.neg = !ob.neg;
         if (!f16_emit(g, f16_nmad(key == nir_op_ffma ? nir_op_fmul : key), t, group, oa, ob))
            return false;
         if (key == nir_op_ffma) {
            struct f16o ot = { .reg = f16_reg(g, t) };

            memcpy(ot.sw, f16_xyzw, 4);
            if (!f16_operand(g, d, NULL, group, &od) ||
                !f16_emit(g, USSE_NMAD_ADD, pair, group, ot, od))
               return false;
         }
      } else if (key == nir_op_frsq || key == nir_op_frcp || key == nir_op_flog2 ||
                 key == nir_op_fexp2 || key == nir_op_fsqrt) {
         /* VCOMP on F16: one lane of one source a time, written
          * into every lane of the group that has that source (iOS's
          * `rsq.f16.f16 pa4.z, pa4.z`); a square root the reciprocal of
          * the reciprocal square root, as iOS's (rsq, then rcp) */
         unsigned left = group;

         while (left) {
            unsigned j0 = ffs(left) - 1, same = 0;
            nir_scalar a0 = nir_scalar_chase_alu_src(l[j0].s, 0), v[4];
            struct f16o oa;

            u_foreach_bit(j, left) {
               nir_scalar aj = nir_scalar_chase_alu_src(l[j].s, 0);

               if (aj.def == a0.def && aj.comp == a0.comp)
                  same |= 1u << j;
            }
            left &= ~same;
            v[0] = v[1] = v[2] = v[3] = a0;
            if (!f16_operand(g, v, NULL, 1u << j0, &oa))
               return false;
            if (oa.sw[j0] > 3) {
               unsigned t = f16_temp(g);

               if (!f16_move(g, &oa, 1u << j0, t))
                  return false;
               oa.reg = f16_reg(g, t);
               memcpy(oa.sw, f16_xyzw, 4);
               oa.neg = false;
            }
            oa.reg.neg = oa.neg;
            emit(g->c, usse_fcomp16(f16_comp_op(key), f16_reg(g, pair), same, oa.reg, oa.sw[j0]));
            if (key == nir_op_fsqrt)
               emit(g->c, usse_fcomp16(USSE_COMP_RCP, f16_reg(g, pair), same, f16_reg(g, pair), j0));
            f16_forget_lanes(g, pair, same);
         }
      } else if (key == nir_op_bcsel || key == nir_op_b32csel) {
         /* a select on a comparison, iOS's way for refract's k < 0
          * (corpus r01: `tst p0.x = sub.f16(k, c0) ge 0`, then `p0?` on
          * what it writes): the third operand into the lanes, the
          * comparison into p0, then the second operand moved in where p0
          * holds.  The lanes of one condition together. */
         unsigned left = group;

         while (left) {
            unsigned j0 = ffs(left) - 1, same = 0, at, chan;
            nir_scalar c0 = nir_scalar_chase_alu_src(l[j0].s, 0), ca, cb, v1[4], v2[4], va[4], vb[4];
            enum usse_cmp cmp;
            struct f16o o1, oa, ob;
            uint64_t *code;

            u_foreach_bit(j, left) {
               nir_scalar cj = nir_scalar_chase_alu_src(l[j].s, 0);

               if (cj.def == c0.def && cj.comp == c0.comp)
                  same |= 1u << j;
            }
            left &= ~same;
            if (!f16_cmp_of(c0, &ca, &cb, &cmp))
               return false;
            u_foreach_bit(j, same) {
               v1[j] = nir_scalar_chase_alu_src(l[j].s, 1);
               v2[j] = nir_scalar_chase_alu_src(l[j].s, 2);
            }
            /* the second operand where it is (or worked out), the third
             * into the lanes */
            if (!f16_operand(g, v1, NULL, same, &o1) || !f16_into(g, v2, NULL, same, pair))
               return false;
            /* (v2) p0 still holding this comparison (the last VTST
             * was of it: refract's k < 0 selects three times): not tested
             * again */
            if (g->v2 && g->p0_ok && g->p0_c.def == c0.def && g->p0_c.comp == c0.comp)
               goto p0_held;
            /* the comparison's operands in one lane of their pairs: a, then
             * b in a's lane (0 is the special bank's constant) */
            va[0] = va[1] = va[2] = va[3] = ca;
            if (!f16_operand(g, va, NULL, 1u << j0, &oa))
               return false;
            if (oa.sw[j0] > 3 || oa.reg.bank == USSE_SA) {
               unsigned t = f16_temp(g);

               if (!f16_move(g, &oa, 1u << j0, t))
                  return false;
               oa.reg = f16_reg(g, t);
               memcpy(oa.sw, f16_xyzw, 4);
               oa.neg = false;
            }
            chan = oa.sw[j0];
            if (nir_scalar_is_const(cb) && !nir_scalar_as_uint(cb)) {
               ob.reg = usse_reg(USSE_SPECIAL, 0);
            } else {
               unsigned t = f16_temp(g);

               vb[0] = vb[1] = vb[2] = vb[3] = cb;
               if (!f16_into(g, vb, NULL, 1u << chan, t))
                  return false;
               ob.reg = f16_reg(g, t);
            }
            oa.reg.neg = oa.neg;
            emit(g->c, usse_vtst16(0, chan, oa.reg, ob.reg, cmp));
            g->p0_ok = true;
            g->p0_c = c0;
p0_held:
            /* the second operand moved in, each instruction on p0 */
            at = util_dynarray_num_elements(&g->c->code, uint64_t);
            if (!f16_move(g, &o1, same, pair))
               return false;
            code = util_dynarray_begin(&g->c->code);
            for (unsigned k = at; k < util_dynarray_num_elements(&g->c->code, uint64_t); k++) {
               if ((code[k] >> 59) > 0x02 && (code[k] >> 59) != 0x06)
                  return false;
               code[k] = usse_if_p0(code[k]);
            }
            f16_forget_lanes(g, pair, same);
         }
      } else if (key == nir_op_fsat) {
         nir_scalar a[4];
         struct f16o oa, zero = { .reg = usse_reg(USSE_PA, 0) }, one = zero, self;

         u_foreach_bit(j, group)
            a[j] = nir_scalar_chase_alu_src(l[j].s, 0);
         memset(zero.sw, F16_SEL_0, 4);
         memset(one.sw, F16_SEL_1, 4);
         self.reg = f16_reg(g, pair);
         memcpy(self.sw, f16_xyzw, 4);
         self.neg = false;
         if (!f16_operand(g, a, NULL, group, &oa) ||
             !f16_emit(g, USSE_NMAD_MAX, pair, group, zero, oa) ||
             !f16_emit(g, USSE_NMAD_MIN, pair, group, one, self))
            return false;
      } else {
         /* values as they are (leaves, negated ones, constants): moved, the
          * lanes one operand can hold together (else f16_operand would
          * come back here with the same lanes) */
         while (group) {
            unsigned sub = 1u << (ffs(group) - 1);
            struct f16o o;

            u_foreach_bit(j, group & ~sub)
               if (f16_operand_x(g, s, csel, sub | 1u << j, &o, false))
                  sub |= 1u << j;
            if (!f16_operand_x(g, s, csel, sub, &o, util_bitcount(sub) == 1) ||
                !f16_move(g, &o, sub, pair))
               return false;
            group &= ~sub;
         }
         continue;
      }
      u_foreach_bit(j, group)
         f16_remember(g, l[j].s, pair, j);
   }
   return !g->failed;
}

/* (v2) whether s's lanes in mask are one operation that
 * f16_late() makes: an add, a product, a difference, a min or a max in
 * every lane -- not a sum with a product of leaves (f16_mad's VMAD2, its
 * own chain in one pair) */
static bool
f16_late_ok(struct f16g *g, const struct f16leaf *l, unsigned mask)
{
   nir_op op = nir_num_opcodes;

   if (!g->v2)
      return false;
   u_foreach_bit(i, mask) {
      if (l[i].kind != F16K_ALU || (op != nir_num_opcodes && l[i].op != op))
         return false;
      op = l[i].op;
   }
   if (op != nir_op_fmul && op != nir_op_fadd && op != nir_op_fsub && op != nir_op_fmin &&
       op != nir_op_fmax)
      return false;
   if (op == nir_op_fadd)
      u_foreach_bit(i, mask) {
         nir_scalar x[4], y[4];
         int sign;

         if (f16_dot(g, l[i].s, x, y, &sign))
            return false;
      }
   /* (lanes whose leaf operands lie in different registers: f16_into
    * splits them rather than gathering them by moves) */
   if (util_bitcount(mask) > 1) {
      nir_scalar a[4], b[4];
      struct f16o oa, ob;
      bool la = true, lb = true;

      u_foreach_bit(j, mask) {
         a[j] = nir_scalar_chase_alu_src(l[j].s, 0);
         b[j] = nir_scalar_chase_alu_src(l[j].s, 1);
         la &= !f16_need1(g, a[j], 0);
         lb &= !f16_need1(g, b[j], 0);
      }
      if (la && lb && (!f16_operand_x(g, a, NULL, mask, &oa, false) ||
                       !f16_operand_x(g, b, NULL, mask, &ob, false)))
         return false;
   }
   if (op == nir_op_fadd)
      for (unsigned p = 0; p < 2; p++) {
         bool mad = true, half = (mask & 3) == mask || (mask & 0xc) == mask;

         u_foreach_bit(i, mask) {
            nir_scalar x = nir_scalar_chase_movs(nir_scalar_chase_alu_src(l[i].s, p));
            nir_scalar dd = nir_scalar_chase_alu_src(l[i].s, !p);
            struct f16leaf t = f16_leaf(g, x);
            unsigned leaves;

            /* (a negated product too: f16_mad takes its sign) */
            if (t.kind == F16K_ALU && t.op == nir_op_fneg) {
               x = nir_scalar_chase_movs(nir_scalar_chase_alu_src(x, 0));
               t = f16_leaf(g, x);
            }
            if (!(t.kind == F16K_ALU && t.op == nir_op_fmul)) {
               mad = false;
               continue;
            }
            leaves = !f16_need1(g, nir_scalar_chase_alu_src(x, 0), 0) +
                     !f16_need1(g, nir_scalar_chase_alu_src(x, 1), 0);
            /* both factors leaves; or one, with a leaf addend, in one half
             * (f16_mad works the other out into the pair) */
            mad &= leaves == 2 || (leaves == 1 && half && !f16_need1(g, dd, 0));
         }
         if (mad)
            return false;
      }
   return true;
}

/* (v2) an operand's pair, at or over base, that the result may go
 * into: each lane in mask read as itself (an F16 pair is two registers,
 * worked half by half: a lane read across would see the result's first
 * half), else -1 */
static int
f16_late_pair(struct f16g *g, const struct f16o *o, unsigned mask, unsigned base)
{
   u_foreach_bit(i, mask)
      if (o->sw[i] != i)
         return -1;
   for (unsigned k = base; k < g->ntemp; k++) {
      struct usse_reg r = f16_reg(g, k);

      if (o->reg.bank == r.bank && o->reg.num == r.num)
         return k;
   }
   return -1;
}

/* (v2) s's lanes in mask, one operation (f16_late_ok()), into a
 * pair taken late: its operands worked out first, the hungrier first, and
 * the result in the first one's pair where it can be -- a chain of sums or
 * products one pair deep, where the result's pair taken first, the
 * operands over it, went a pair a link (glmark2 refract's normalize and
 * dot products: 9 deep) */
static bool
f16_late_x(struct f16g *g, const struct f16leaf *l, unsigned mask, struct f16o *o,
           const nir_scalar *as, bool negate)
{
   nir_scalar a[4], b[4];
   struct f16o oa, ob;
   unsigned base = g->ntemp;
   nir_op op = l[ffs(mask) - 1].op;
   int dest;

   u_foreach_bit(j, mask) {
      a[j] = nir_scalar_chase_alu_src(l[j].s, 0);
      b[j] = nir_scalar_chase_alu_src(l[j].s, 1);
   }
   if (!f16_operand2(g, a, NULL, &oa, b, NULL, &ob, mask))
      return false;
   if (op == nir_op_fsub)
      ob.neg = !ob.neg;
   /* (a product negated: src1 negated, whichever that ends up) */
   if (negate) {
      if (f16_sw2_of(&ob, mask) < 0 && f16_sw2_of(&oa, mask) >= 0) {
         struct f16o t = oa;

         oa = ob;
         ob = t;
      }
      oa.neg = !oa.neg;
   }
   dest = f16_late_pair(g, &oa, mask, base);
   if (dest < 0)
      dest = f16_late_pair(g, &ob, mask, base);
   if (dest < 0)
      dest = f16_temp(g);
   f16_forget_lanes(g, dest, mask);
   if (!f16_emit(g, f16_nmad(op), dest, mask, oa, ob))
      return false;
   f16_pop(g, dest + 1);
   u_foreach_bit(j, mask)
      f16_remember(g, as ? as[j] : l[j].s, dest, j);
   o->reg = f16_reg(g, dest);
   memcpy(o->sw, f16_xyzw, 4);
   o->neg = false;
   return !g->failed;
}

static bool
f16_late(struct f16g *g, const struct f16leaf *l, unsigned mask, struct f16o *o)
{
   return f16_late_x(g, l, mask, o, NULL, false);
}

/* (v2) s's lanes in mask one VCOMP (rsq, rcp, log2, exp2, sqrt)
 * of one value: that value worked out first and the result written over it
 * in its own pair where the pair is a new one (iOS's `rsq.f16.f16 pa4.z,
 * pa4.z`) -- a chain of them (refract's pow: exp2 of a product of log2 of
 * a max) one pair deep, not a pair a link.  False with nothing done when
 * it does not apply */
static bool
f16_late_comp(struct f16g *g, const struct f16leaf *l, unsigned mask, struct f16o *o, bool *done)
{
   unsigned j0 = ffs(mask) - 1, base = g->ntemp;
   nir_op op = l[j0].op;
   nir_scalar a0, v[4];
   struct f16o oa;
   int dest;

   *done = false;
   if (!g->v2 ||
       (op != nir_op_frsq && op != nir_op_frcp && op != nir_op_flog2 && op != nir_op_fexp2 &&
        op != nir_op_fsqrt))
      return true;
   a0 = nir_scalar_chase_alu_src(l[j0].s, 0);
   u_foreach_bit(j, mask) {
      nir_scalar aj;

      if (l[j].kind != F16K_ALU || l[j].op != op)
         return true;
      aj = nir_scalar_chase_alu_src(l[j].s, 0);
      if (aj.def != a0.def || aj.comp != a0.comp)
         return true;
   }
   v[0] = v[1] = v[2] = v[3] = a0;
   if (!f16_operand(g, v, NULL, 1u << j0, &oa))
      return false;
   if (oa.sw[j0] > 3) {
      unsigned t = f16_temp(g);

      if (!f16_move(g, &oa, 1u << j0, t))
         return false;
      oa.reg = f16_reg(g, t);
      memcpy(oa.sw, f16_xyzw, 4);
      oa.neg = false;
   }
   /* (over itself only within the half its lane is in: a pair is two
    * registers, written half by half, and the second half's write would
    * read the first's result) */
   dest = -1;
   if (!(mask & ~(3u << (j0 & 2))))
      for (unsigned k = base; k < g->ntemp; k++) {
         struct usse_reg r = f16_reg(g, k);

         if (oa.reg.bank == r.bank && oa.reg.num == r.num)
            dest = k;
      }
   if (dest < 0)
      dest = f16_temp(g);
   f16_forget_lanes(g, dest, mask);
   oa.reg.neg = oa.neg;
   emit(g->c, usse_fcomp16(f16_comp_op(op), f16_reg(g, dest), mask, oa.reg, oa.sw[j0]));
   if (op == nir_op_fsqrt)
      emit(g->c, usse_fcomp16(USSE_COMP_RCP, f16_reg(g, dest), mask, f16_reg(g, dest), j0));
   f16_pop(g, dest + 1);
   u_foreach_bit(j, mask)
      f16_remember(g, l[j].s, dest, j);
   o->reg = f16_reg(g, dest);
   memcpy(o->sw, f16_xyzw, 4);
   o->neg = false;
   *done = true;
   return !g->failed;
}

/* the lanes in mask of s as one operand: a pair as it is, through a
 * swizzle (and src1's constants), negated -- or worked out into a pair of
 * its own */
static bool
f16_operand_x(struct f16g *g, const nir_scalar *s, const uint8_t *csel, unsigned mask,
              struct f16o *o, bool into)
{
   struct f16leaf l[4];
   struct usse_reg reg = usse_reg(USSE_PA, 0);
   uint16_t h[4] = { 0 };
   bool have = false, single = true, pool = false, neg = true, any = false;
   unsigned p;

   memset(o, 0, sizeof(*o));
   for (unsigned i = 0; i < 4; i++) {
      if (!(mask & 1u << i))
         continue;
      if (csel && csel[i] != F16_NO_SEL) {
         o->sw[i] = csel[i];
         neg = false;
         continue;
      }
      l[i] = f16_leaf(g, s[i]);
      if (l[i].kind == F16K_NONE)
         return false;
      any = true;
      neg &= l[i].kind == F16K_ALU && l[i].op == nir_op_fneg;
   }
   /* every lane negated: what they negate, negated */
   if (any && neg) {
      nir_scalar t[4];

      for (unsigned i = 0; i < 4; i++)
         if (mask & 1u << i)
            t[i] = nir_scalar_chase_alu_src(l[i].s, 0);
      /* (v2) a product read only negated: worked out negated
       * (src1's negation), where its negation as an operand cost a move
       * and a pair -- src2 takes none (refract's reflect and k: `mul r20,
       * -r18, 1`, each the pixel's highest pair) */
      if (into && !csel && g->v2) {
         struct f16leaf l2[4];
         nir_scalar as[4];
         bool ok = true;

         u_foreach_bit(i, mask) {
            l2[i] = f16_leaf(g, t[i]);
            as[i] = l[i].s;
            ok &= l2[i].kind == F16K_ALU && l2[i].op == nir_op_fmul &&
                  list_is_singular(&t[i].def->uses);
         }
         if (ok && f16_late_ok(g, l2, mask))
            return f16_late_x(g, l2, mask, o, as, true);
      }
      if (!f16_operand_x(g, t, NULL, mask, o, into))
         return false;
      o->neg = !o->neg;
      return true;
   }
   for (unsigned i = 0; i < 4 && single; i++) {
      struct usse_reg r;

      if (!(mask & 1u << i) || (csel && csel[i] != F16_NO_SEL))
         continue;
      switch (l[i].kind) {
      case F16K_REG:
      case F16K_UNIFORM:
         if (l[i].kind == F16K_UNIFORM) {
            if (!f16_uniform(g, l[i].word & ~3u, &r))
               return false;
            o->sw[i] = l[i].word & 3;
         } else {
            r = l[i].reg;
            o->sw[i] = l[i].lane;
         }
         single &= !have || (reg.bank == r.bank && reg.num == r.num);
         reg = r;
         have = true;
         break;
      case F16K_CONST:
         o->sw[i] = f16_const_sel(l[i].bits);
         if (o->sw[i] == F16_NO_SEL) {
            float f = uif(l[i].bits);

            h[i] = _mesa_float_to_half(f);
            pool = true;
         }
         break;
      default:
         single = false;
         break;
      }
   }
   if (single && pool && !have) {
      /* constants alone: those not src1's in a pair of the pool */
      int w = f16_pool(g->c, h);

      if (w < 0)
         return false;
      reg = usse_reg(USSE_SA, w);
      for (unsigned i = 0; i < 4; i++)
         if ((mask & 1u << i) && o->sw[i] == F16_NO_SEL)
            o->sw[i] = i;
      have = true;
      pool = false;
   }
   if (single && !pool) {
      o->reg = reg;
      return true;
   }
   if (!into)
      return false;
   if (!csel && f16_late_ok(g, l, mask))
      return f16_late(g, l, mask, o);
   if (!csel) {
      bool done;

      if (!f16_late_comp(g, l, mask, o, &done))
         return false;
      if (done)
         return true;
   }
   p = f16_temp(g);
   /* (a pair of its own: its other lanes hold nothing) */
   g->spare_pair = p;
   g->spare_lanes = ~mask & 0xf;
   if (!f16_into(g, s, csel, mask, p))
      return false;
   /* (the value is in p: what its operands took is dead) */
   f16_pop(g, p + 1);
   o->reg = f16_reg(g, p);
   memcpy(o->sw, f16_xyzw, 4);
   o->neg = false;
   return true;
}

/* (M46) A lookup an F16 program makes itself, at coordinates it works out
 * (PPSSPP's TClampST programs clamp them to a texture's rectangle: 23
 * instructions in F32, its texture times colour 11 of them): the
 * coordinates in F32 into a pair, the texel four F16 into another as the
 * PDS's are -- a plain 2D lookup of a texture of 8-bit channels. */
static bool
f16_lookup_ok(const struct comp *c, const nir_tex_instr *tex)
{
   int coord = nir_tex_instr_src_index(tex, nir_tex_src_coord);

   for (unsigned i = 0; i < tex->num_srcs; i++)
      if (tex->src[i].src_type != nir_tex_src_coord)
         return false;
   return tex->op == nir_texop_tex && tex->sampler_dim == GLSL_SAMPLER_DIM_2D &&
          !tex->is_shadow && !tex->is_array && coord >= 0 &&
          tex->src[coord].src.ssa->num_components == 2 && tex->texture_index < MAX_UNITS &&
          c->slot_of_unit[tex->texture_index] >= 0 &&
          !(c->fs->blend.tex_f16 >> tex->texture_index & 1) &&
          /* (v2) a depth texture's lookup: f16_smp() */
          (!(c->fs->blend.tex_depth >> tex->texture_index & 1) ||
           (c->f16_v2 && !(c->fs->blend.tex_shadow >> tex->texture_index & 1)));
}

static unsigned f16_temp(struct f16g *g);
static bool f16_move(struct f16g *g, const struct f16o *o, unsigned mask, unsigned pair);

/* a lookup's SMP into the texel pair tp, at coordinates coords
 * (F16 or F32): a depth texture's (v2) as the F32 way reads one -- raw, its
 * word the F32 depth (M37) -- waited for, packed to F16 into x, the view's
 * swizzle's 0s and 1s moved into the other lanes; *waited when it waited */
static bool
f16_smp(struct f16g *g, const nir_tex_instr *tex, unsigned tp, struct usse_reg coords,
        enum usse_smp_coord cf, bool *waited)
{
   struct comp *c = g->c;
   struct usse_reg state = usse_reg(USSE_SA, c->sampler_sa + 4 * c->slot_of_unit[tex->texture_index]);
   const uint8_t *swz = c->fs->blend.depth_swizzle[tex->texture_index];
   struct f16o k = { .reg = usse_reg(USSE_PA, 0) };
   unsigned rp, xs = 0, ks = 0;

   *waited = false;
   if (!(c->fs->blend.tex_depth >> tex->texture_index & 1)) {
      emit(c, usse_smp2d(USSE_SMP_F16, cf, treg(c, 2 * tp), coords, state, USSE_SMP_NONE,
                         treg(c, 0)));
      return true;
   }
   rp = f16_temp(g);
   emit(c, usse_smp2d(USSE_SMP_RAW, cf, treg(c, 2 * rp), coords, state, USSE_SMP_NONE,
                      treg(c, 0)));
   emit(c, USSE_WDF0);
   *waited = true;
   emit(c, usse_pack_f16(treg(c, 2 * tp), treg(c, 2 * rp), 0x3));
   for (unsigned i = 0; i < 4; i++) {
      if (swz[i] == PIPE_SWIZZLE_X) {
         xs |= 1u << i;
         k.sw[i] = 0;
      } else {
         ks |= 1u << i;
         k.sw[i] = swz[i] == PIPE_SWIZZLE_W || swz[i] == PIPE_SWIZZLE_1 ? F16_SEL_1 : F16_SEL_0;
      }
   }
   /* (x has the depth; another lane that reads it, then the constants) */
   if (xs & ~1u) {
      struct f16o d = { .reg = treg(c, 2 * tp) };

      memset(d.sw, 0, 4);
      if (!f16_move(g, &d, xs & ~1u, tp))
         return false;
   }
   if (ks && !f16_move(g, &k, ks, tp))
      return false;
   return !g->failed;
}

/* the varyings a coordinate of such a lookup reads, marked to be iterated
 * as F32 (in_f32) -- false if it reads anything but varyings, uniforms,
 * constants (M50: the pool's) and fadd, fmul, fmin, fmax and fneg of them */
static bool
f16_coord_inputs(struct comp *c, nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (depth > 8)
      return false;
   if (nir_scalar_is_const(s))
      return true;
   if (nir_scalar_is_alu(s)) {
      nir_op op = nir_scalar_alu_op(s);

      if (op != nir_op_fadd && op != nir_op_fmul && op != nir_op_fmin && op != nir_op_fmax &&
          op != nir_op_fneg)
         return false;
      for (unsigned i = 0; i < nir_op_infos[op].num_inputs; i++)
         if (!f16_coord_inputs(c, nir_scalar_chase_alu_src(s, i), depth + 1))
            return false;
      return true;
   }
   if (nir_scalar_is_intrinsic(s)) {
      nir_intrinsic_instr *in = nir_def_as_intrinsic(s.def);

      if (in->intrinsic == nir_intrinsic_load_input) {
         int slot = input_slot(in);

         if (slot < 0 || c->input_of_slot[slot] < 0)
            return false;
         c->in_f32 |= 1u << c->input_of_slot[slot];
         return true;
      }
      return in->intrinsic == nir_intrinsic_load_uniform && nir_src_is_const(in->src[0]);
   }
   return false;
}

/* an F32 temporary: the halves of the pairs f16_temp() hands out */
static struct usse_reg
f16_f32_temp(struct f16g *g)
{
   unsigned p;

   if (g->f32_spare >= 0) {
      struct usse_reg r = treg(g->c, g->f32_spare);

      g->f32_spare = -1;
      return r;
   }
   p = f16_temp(g);
   g->f32_spare = 2 * p + 1;
   return treg(g->c, 2 * p);
}

/* (M50) an F32 constant in a pair of the pool, in the lane asked for (x the
 * pair's first word, y its second): the other operand's of a VTSTMSK */
static bool
f16_f32_const(struct comp *c, uint32_t bits, unsigned lane, struct usse_reg *out)
{
   uint16_t h[4] = { 0 };
   int w;

   h[2 * lane] = bits & 0xffff;
   h[2 * lane + 1] = bits >> 16;
   if ((w = f16_pool(c, h)) < 0)
      return false;
   *out = usse_reg(USSE_SA, w + lane);
   return true;
}

/* (M50) whether F32 can make s alone: constants, uniforms, varyings marked
 * F32 and fadd, fmul, ffma, fmin, fmax, fneg of them */
static bool
f16_f32_able(struct comp *c, nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (depth > 8)
      return false;
   if (nir_scalar_is_const(s))
      return true;
   if (nir_scalar_is_alu(s)) {
      nir_op op = nir_scalar_alu_op(s);

      if (op != nir_op_fadd && op != nir_op_fmul && op != nir_op_ffma && op != nir_op_fmin &&
          op != nir_op_fmax && op != nir_op_fneg)
         return false;
      for (unsigned i = 0; i < nir_op_infos[op].num_inputs; i++)
         if (!f16_f32_able(c, nir_scalar_chase_alu_src(s, i), depth + 1))
            return false;
      return true;
   }
   if (nir_scalar_is_intrinsic(s)) {
      nir_intrinsic_instr *in = nir_def_as_intrinsic(s.def);

      if (in->intrinsic == nir_intrinsic_load_input) {
         int slot = input_slot(in);

         return slot >= 0 && c->input_of_slot[slot] >= 0 &&
                (c->in_f32 >> c->input_of_slot[slot] & 1);
      }
      return in->intrinsic == nir_intrinsic_load_uniform && nir_src_is_const(in->src[0]);
   }
   return false;
}

/* (M50) the varyings (a mask of input indices) s reads, a lookup's
 * coordinates not looked into (the lookup a value of its own) */
static unsigned
f16_tree_inputs(const struct comp *c, nir_scalar s, unsigned depth)
{
   unsigned m = 0;

   s = nir_scalar_chase_movs(s);
   /* (v2) 40: refract's colour (iOS's corpus r01) is deeper */
   if (depth > (c->f16_v2 ? 40u : 12u))
      return ~0u;
   if (nir_scalar_is_alu(s)) {
      nir_op op = nir_scalar_alu_op(s);

      for (unsigned i = 0; i < nir_op_infos[op].num_inputs; i++)
         m |= f16_tree_inputs(c, nir_scalar_chase_alu_src(s, i), depth + 1);
   } else if (nir_scalar_is_intrinsic(s)) {
      nir_intrinsic_instr *in = nir_def_as_intrinsic(s.def);
      int slot;

      if (in->intrinsic == nir_intrinsic_load_input &&
          (slot = input_slot(in)) >= 0 && c->input_of_slot[slot] >= 0)
         m |= 1u << c->input_of_slot[slot];
   }
   return m;
}

/* (M50) whether s reads a texel (a lookup's, the PDS's or the program's):
 * a value only such may come to F32 from F16 */
static bool
f16_has_texel(const struct comp *c, nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (depth > 8)
      return false;
   if (nir_def_instr(s.def)->type == nir_instr_type_tex)
      return true;
   if (nir_scalar_is_alu(s)) {
      nir_op op = nir_scalar_alu_op(s);

      for (unsigned i = 0; i < nir_op_infos[op].num_inputs; i++)
         if (f16_has_texel(c, nir_scalar_chase_alu_src(s, i), depth + 1))
            return true;
   }
   return false;
}

/* (M50) s made by the colour's tree in F16 (where it is already, or worked
 * out into a pair's lane), unpacked to F32 into a pair of its own: *out
 * the half that holds it */
static bool
f16_to_f32(struct f16g *g, nir_scalar s, struct usse_reg *out)
{
   nir_scalar v[4] = { s, s, s, s };
   struct f16o o;
   unsigned lane, p;

   if (!f16_operand(g, v, NULL, 0x1, &o) || o.neg || o.sw[0] > 3 || o.reg.bank == USSE_SA ||
       (o.reg.num & 1))
      return false;
   lane = o.sw[0];
   p = f16_temp(g);
   emit(g->c, usse_unpack_f16(f16_reg(g, p), o.reg, lane & 2));
   *out = treg(g->c, 2 * p + (lane & 1));
   return true;
}

/* whether f16_coord() can make s for a chained lookup in F32: what
 * F32 makes alone, an operation F32 does with such an operand (the rest of
 * it the same way), or a value of texels the colour's tree makes and
 * unpacks -- else the lookup's coordinates are made in F16 (iOS's way for
 * refract's, `smp2d.f16.f16`) */
static bool
f16_chain_f32_ok(struct f16g *g, nir_scalar s, unsigned depth)
{
   struct comp *c = g->c;

   s = nir_scalar_chase_movs(s);
   if (depth > 16)
      return false;
   if (nir_scalar_is_const(s) || f16_f32_able(c, s, 0))
      return true;
   if (nir_scalar_is_alu(s)) {
      nir_op op = nir_scalar_alu_op(s);
      bool f32op = false;

      if (op == nir_op_fadd || op == nir_op_fmul || op == nir_op_ffma || op == nir_op_fmin ||
          op == nir_op_fmax || op == nir_op_fneg)
         for (unsigned i = 0; i < nir_op_infos[op].num_inputs; i++)
            f32op |= f16_f32_able(c, nir_scalar_chase_alu_src(s, i), 0);
      if (f32op) {
         for (unsigned i = 0; i < nir_op_infos[op].num_inputs; i++)
            if (!f16_chain_f32_ok(g, nir_scalar_chase_alu_src(s, i), depth + 1))
               return false;
         return true;
      }
   }
   return f16_has_texel(c, s, 0) && !(f16_tree_inputs(c, s, 0) & ~g->colour_inputs);
}

/* s's F32 value, part of a lookup's coordinates, in *out: a varying
 * f16_coord_inputs() marked (its four F32 in pa), a uniform (sa), or
 * fadd, fmul, fmin, fmax of such values -- an fneg the operand's
 * negation -- each operation worked out once, into a temporary of its own
 * or, at the root, into *dest (the lookup's coordinate registers: no move
 * after).  False on anything else. */
static bool
f16_coord(struct f16g *g, nir_scalar s, const struct usse_reg *dest, struct usse_reg *out)
{
   struct comp *c = g->c;
   struct usse_reg r;

   s = nir_scalar_chase_movs(s);
   /* (M50) a constant: the pool's */
   if (nir_scalar_is_const(s)) {
      if (!f16_f32_const(c, (uint32_t)nir_scalar_as_uint(s), 0, &r))
         return false;
      goto have;
   }
   /* (M50) in a chain: what F32 cannot make, F16's -- an operation
    * F32 can do with a constant or uniform among its operands stays F32
    * (the coordinate's precision), the rest unpacked */
   if (g->chain && !f16_f32_able(c, s, 0)) {
      bool f32op = false;

      if (nir_scalar_is_alu(s)) {
         nir_op op = nir_scalar_alu_op(s);

         if (op == nir_op_fadd || op == nir_op_fmul || op == nir_op_ffma ||
             op == nir_op_fmin || op == nir_op_fmax || op == nir_op_fneg)
            for (unsigned i = 0; i < nir_op_infos[op].num_inputs; i++)
               f32op |= f16_f32_able(c, nir_scalar_chase_alu_src(s, i), 0);
      }
      if (!f32op) {
         if (!f16_has_texel(c, s, 0) || (f16_tree_inputs(c, s, 0) & ~g->colour_inputs))
            return false;
         for (unsigned k = 0; k < g->nf32made; k++)
            if (g->f32made[k].def == s.def && g->f32made[k].comp == s.comp) {
               r = g->f32made[k].reg;
               goto have;
            }
         if (!f16_to_f32(g, s, &r))
            return false;
         if (g->nf32made < ARRAY_SIZE(g->f32made)) {
            g->f32made[g->nf32made].def = s.def;
            g->f32made[g->nf32made].comp = s.comp;
            g->f32made[g->nf32made++].reg = r;
         }
         goto have;
      }
   }
   if (nir_scalar_is_alu(s)) {
      nir_op op = nir_scalar_alu_op(s);
      enum usse_nmad_op nop;
      struct usse_reg a, b, t, d;

      if (op == nir_op_ffma) {
         struct usse_reg m;

         for (unsigned k = 0; k < g->nf32made; k++)
            if (g->f32made[k].def == s.def && g->f32made[k].comp == s.comp) {
               r = g->f32made[k].reg;
               goto have;
            }
         if (!f16_coord(g, nir_scalar_chase_alu_src(s, 0), NULL, &a) ||
             !f16_coord(g, nir_scalar_chase_alu_src(s, 1), NULL, &b) ||
             !f16_coord(g, nir_scalar_chase_alu_src(s, 2), NULL, &m) || a.neg || b.neg || m.neg)
            return false;
         /* (src0 a temporary or primary attribute, absolute only) */
         if (a.bank != USSE_TEMP && a.bank != USSE_PA) {
            t = a;
            a = b;
            b = t;
         }
         if (a.bank != USSE_TEMP && a.bank != USSE_PA) {
            t = f16_f32_temp(g);
            emit(c, usse_fop(USSE_NMAD_MUL, t, a, b));
            d = dest ? *dest : f16_f32_temp(g);
            emit(c, usse_fop(USSE_NMAD_ADD, d, t, m));
         } else {
            d = dest ? *dest : f16_f32_temp(g);
            emit(c, usse_fmad(d, a, b, m));
         }
         if (g->nf32made < ARRAY_SIZE(g->f32made)) {
            g->f32made[g->nf32made].def = s.def;
            g->f32made[g->nf32made].comp = s.comp;
            g->f32made[g->nf32made++].reg = d;
         }
         *out = d;
         return true;
      }
      if (op == nir_op_fneg) {
         if (dest || !f16_coord(g, nir_scalar_chase_alu_src(s, 0), NULL, out))
            return false;
         out->neg = !out->neg;
         return true;
      }
      for (unsigned k = 0; k < g->nf32made; k++)
         if (g->f32made[k].def == s.def && g->f32made[k].comp == s.comp) {
            r = g->f32made[k].reg;
            goto have;
         }
      switch (op) {
      case nir_op_fadd: nop = USSE_NMAD_ADD; break;
      case nir_op_fmul: nop = USSE_NMAD_MUL; break;
      case nir_op_fmin: nop = USSE_NMAD_MIN; break;
      case nir_op_fmax: nop = USSE_NMAD_MAX; break;
      default: return false;
      }
      if (!f16_coord(g, nir_scalar_chase_alu_src(s, 0), NULL, &a) ||
          !f16_coord(g, nir_scalar_chase_alu_src(s, 1), NULL, &b))
         return false;
      /* the second source takes no negation: swap (all four commute), and
       * a product of two negations is the product (binary()'s) */
      if (b.neg && !a.neg) {
         t = a;
         a = b;
         b = t;
      }
      if (nop == USSE_NMAD_MUL && a.neg && b.neg)
         a.neg = b.neg = false;
      /* (the same for every pixel -- of uniforms, PPSSPP's size less half
       * a texel: a pair the draw works out) */
      if (f16_derivable(c, a) && f16_derivable(c, b)) {
         static const uint8_t kinds[] = {
            [USSE_NMAD_ADD] = SGX_DERIVED_ADD, [USSE_NMAD_MUL] = SGX_DERIVED_MUL,
            [USSE_NMAD_MIN] = SGX_DERIVED_MIN, [USSE_NMAD_MAX] = SGX_DERIVED_MAX,
         };
         int w = f16_derived(c, kinds[nop], a.num, a.neg, b.num, b.neg);

         if (w >= 0) {
            r = usse_reg(USSE_SA, w);
            if (g->nf32made < ARRAY_SIZE(g->f32made)) {
               g->f32made[g->nf32made].def = s.def;
               g->f32made[g->nf32made].comp = s.comp;
               g->f32made[g->nf32made++].reg = r;
            }
            goto have;
         }
      }
      if (b.neg)
         return false;
      d = dest ? *dest : f16_f32_temp(g);
      emit(c, usse_fop(nop, d, a, b));
      if (g->nf32made < ARRAY_SIZE(g->f32made)) {
         g->f32made[g->nf32made].def = s.def;
         g->f32made[g->nf32made].comp = s.comp;
         g->f32made[g->nf32made++].reg = d;
      }
      *out = d;
      return true;
   }
   if (!nir_scalar_is_intrinsic(s))
      return false;
   {
      nir_intrinsic_instr *in = nir_def_as_intrinsic(s.def);

      if (in->intrinsic == nir_intrinsic_load_input) {
         int slot = input_slot(in);
         unsigned comp = nir_intrinsic_component(in) + s.comp;

         if (slot < 0 || c->input_of_slot[slot] < 0 || comp >= 4 ||
             !(c->in_f32 >> c->input_of_slot[slot] & 1))
            return false;
         r = usse_reg(USSE_PA, c->in_pa[c->input_of_slot[slot]] + comp);
      } else if (in->intrinsic == nir_intrinsic_load_uniform && nir_src_is_const(in->src[0])) {
         unsigned at = (nir_intrinsic_base(in) + nir_src_as_uint(in->src[0])) * 4 + s.comp;

         if (at >= c->sa_uniforms)
            return false;
         r = usse_reg(USSE_SA, at);
      } else {
         return false;
      }
   }
have:
   if (dest) {
      emit(c, usse_fmov(*dest, r));
      r = *dest;
   }
   *out = r;
   return true;
}

/* (M50) a kill's condition -- lower_discard_to_zero's: flt, fge, feq, fneu
 * of F32 values (f16_coord's, in a chain), ior, iand and inot of such -- as
 * VTSTMSK's mask, ~0 where it holds: *out, a register of a pair of its own */
static bool
f16_cond(struct f16g *g, nir_scalar s, struct usse_reg *out, unsigned depth)
{
   static const enum usse_cmp swapped[] = { USSE_CMP_GT, USSE_CMP_GE, USSE_CMP_EQ, USSE_CMP_NE,
                                            USSE_CMP_LE, USSE_CMP_LT };
   struct comp *c = g->c;
   struct usse_reg a, b;
   nir_scalar sa, sb, t;
   enum usse_cmp cmp;
   bool ok, chain = g->chain;
   unsigned p;
   nir_op op;

   s = nir_scalar_chase_movs(s);
   if (depth > 4 || !nir_scalar_is_alu(s))
      return false;
   op = nir_scalar_alu_op(s);
   if (op == nir_op_ior || op == nir_op_iand) {
      if (!f16_cond(g, nir_scalar_chase_alu_src(s, 0), &a, depth + 1) ||
          !f16_cond(g, nir_scalar_chase_alu_src(s, 1), &b, depth + 1))
         return false;
      p = f16_temp(g);
      *out = f16_reg(g, p);
      emit(c, usse_vbw(op == nir_op_ior ? USSE_VBW_OR : USSE_VBW_AND, *out, a, b, false));
      return true;
   }
   if (op == nir_op_inot) {
      if (!f16_cond(g, nir_scalar_chase_alu_src(s, 0), &a, depth + 1))
         return false;
      p = f16_temp(g);
      *out = f16_reg(g, p);
      emit(c, usse_vbw(USSE_VBW_XOR, *out, a, USSE_ALL_ONES, false));
      return true;
   }
   switch (op) {
   case nir_op_flt32: cmp = USSE_CMP_LT; break;
   case nir_op_fge32: cmp = USSE_CMP_GE; break;
   case nir_op_feq32: cmp = USSE_CMP_EQ; break;
   case nir_op_fneu32: cmp = USSE_CMP_NE; break;
   default: return false;
   }
   sa = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   sb = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
   /* (a constant as src2, in src1's lane; 0 the hardware's c0) */
   if (nir_scalar_is_const(sa)) {
      if (nir_scalar_is_const(sb))
         return false;
      t = sa;
      sa = sb;
      sb = t;
      cmp = swapped[cmp];
   }
   g->chain = true;
   ok = f16_coord(g, sa, NULL, &a);
   g->chain = chain;
   if (!ok)
      return false;
   if (nir_scalar_is_const(sb)) {
      uint32_t bits = (uint32_t)nir_scalar_as_uint(sb);

      if (!(bits & 0x7fffffffu))
         b = USSE_ZERO;
      else if (!f16_f32_const(c, bits, a.num & 1, &b))
         return false;
   } else {
      g->chain = true;
      ok = f16_coord(g, sb, NULL, &b);
      g->chain = chain;
      if (!ok || b.neg)
         return false;
      if ((b.num & 1) != (a.num & 1)) {
         struct usse_reg m = treg(c, 2 * f16_temp(g) + (a.num & 1));

         emit(c, usse_fmov(m, b));
         b = m;
      }
   }
   p = f16_temp(g);
   emit(c, usse_vtstmsk_f32(f16_reg(g, p), a, b, cmp));
   *out = treg(c, 2 * p + (a.num & 1));
   return true;
}

/* SGX_DEBUG=f16: where f16_colour() gave a program up (the line of
 * sgx_compiler.c), so a program that stays on the F32 way says why */
static bool
f16_no(int line)
{
   static int on = -1;

   if (on < 0)
      on = sgx_debug("f16");
   if (on)
      mesa_logi("sgx: not F16: sgx_compiler.c:%d", line);
   return false;
}

/* which of the lookups (bits, their index) s's value reads: ~0u
 * when it cannot be told (an operation the F16 tree does not take, too
 * deep, too many nodes) */
static unsigned
f16_lookup_deps(nir_scalar s, nir_tex_instr *const *lookups, unsigned n, unsigned depth,
                unsigned *budget, bool v2)
{
   nir_instr *in;
   unsigned m = 0;
   nir_op op;

   s = nir_scalar_chase_movs(s);
   if (depth > 48 || !*budget)
      return ~0u;
   --*budget;
   in = nir_def_instr(s.def);
   if (in->type == nir_instr_type_tex) {
      for (unsigned k = 0; k < n; k++)
         if (&lookups[k]->instr == in)
            return 1u << k;
      return 0;
   }
   if (!nir_scalar_is_alu(s))
      return 0;
   op = nir_scalar_alu_op(s);
   if (!f16_alu_ok(op, v2) &&
       !(v2 && (op == nir_op_flt || op == nir_op_fge || op == nir_op_feq || op == nir_op_fneu ||
                op == nir_op_flt32 || op == nir_op_fge32 || op == nir_op_feq32 ||
                op == nir_op_fneu32)))
      return ~0u;
   for (unsigned i = 0; i < nir_op_infos[op].num_inputs; i++) {
      unsigned d = f16_lookup_deps(nir_scalar_chase_alu_src(s, i), lookups, n, depth + 1, budget,
                                   v2);

      if (d == ~0u)
         return ~0u;
      m |= d;
   }
   return m;
}

/* the one value under s that reads the lookups in first and no
 * other (glmark2's blur: the sum of its first taps), into *found (*nfound
 * 1) -- false when there are two, or it cannot be told */
static bool
f16_split_find(nir_scalar s, unsigned first, nir_tex_instr *const *lookups, unsigned n,
               nir_scalar *found, unsigned *nfound, unsigned depth)
{
   unsigned budget = 4096, d;
   nir_op op;

   s = nir_scalar_chase_movs(s);
   d = f16_lookup_deps(s, lookups, n, 0, &budget, false);
   if (d == ~0u || depth > 48)
      return false;
   if (!(d & first))
      return true;
   if (!(d & ~first)) {
      if (*nfound)
         return false;
      *found = s;
      *nfound = 1;
      return true;
   }
   if (!nir_scalar_is_alu(s))
      return false;
   op = nir_scalar_alu_op(s);
   for (unsigned i = 0; i < nir_op_infos[op].num_inputs; i++)
      if (!f16_split_find(nir_scalar_chase_alu_src(s, i), first, lookups, n, found, nfound,
                          depth + 1))
         return false;
   return true;
}

/* (v2) s and what it reads counted: a use of each ALU value, the
 * values in post-order (an fneg no value of its own: free as a source's
 * modifier) */
static void
f16_scan(struct f16g *g, nir_scalar s, unsigned depth)
{
   unsigned k;

   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s) || depth > 64 || g->nodes_full)
      return;
   if (nir_scalar_alu_op(s) == nir_op_fneg) {
      f16_scan(g, nir_scalar_chase_alu_src(s, 0), depth + 1);
      return;
   }
   for (k = 0; k < g->nnodes; k++)
      if (g->nodes[k].def == s.def && g->nodes[k].comp == s.comp)
         break;
   if (k < g->nnodes) {
      if (g->nodes[k].uses < 255)
         g->nodes[k].uses++;
      return;
   }
   if (g->nnodes == ARRAY_SIZE(g->nodes)) {
      g->nodes_full = true;
      return;
   }
   g->nodes[k].def = s.def;
   g->nodes[k].comp = s.comp;
   g->nodes[k].uses = 1;
   g->nnodes++;
   for (unsigned i = 0; i < nir_op_infos[nir_scalar_alu_op(s)].num_inputs; i++)
      f16_scan(g, nir_scalar_chase_alu_src(s, i), depth + 1);
   g->order[g->norder++] = k;
}

/* (v2) whether s reads t (within a bound) */
static bool
f16_reads(nir_scalar s, nir_scalar t, unsigned depth, unsigned *budget)
{
   s = nir_scalar_chase_movs(s);
   if (s.def == t.def && s.comp == t.comp)
      return true;
   if (!nir_scalar_is_alu(s) || depth > 64 || !*budget)
      return depth > 64 || !*budget;   /* (cannot tell: as if it did) */
   --*budget;
   for (unsigned i = 0; i < nir_op_infos[nir_scalar_alu_op(s)].num_inputs; i++)
      if (f16_reads(nir_scalar_chase_alu_src(s, i), t, depth + 1, budget))
         return true;
   return false;
}

/* (v2) s and what it reads marked as read by root bit (a lookup's
 * coordinates, or the colour).  Unbounded where f16_scan() stops at a
 * depth: a node missed would be thought dead while still read, so a walk
 * that runs out marks the roots unknown (no pair reused) */
#define F16_ROOT_COLOUR (1u << 15)
static void
f16_root(struct f16g *g, nir_scalar s, uint16_t bit, unsigned depth, unsigned *budget)
{
   unsigned k;

   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s)) {
      /* (a lookup's texel: read by this root) */
      for (unsigned t = 0; t < g->ntex; t++)
         if (g->texdef[t] == s.def)
            g->texroots[t] |= bit;
      return;
   }
   if (depth > 200 || !*budget) {
      g->roots_ok = false;
      return;
   }
   --*budget;
   for (k = 0; k < g->nnodes; k++)
      if (g->nodes[k].def == s.def && g->nodes[k].comp == s.comp)
         break;
   if (k < g->nnodes) {
      if (g->nodes[k].roots & bit)
         return;
      g->nodes[k].roots |= bit;
   }
   for (unsigned i = 0; i < nir_op_infos[nir_scalar_alu_op(s)].num_inputs; i++)
      f16_root(g, nir_scalar_chase_alu_src(s, i), bit, depth + 1, budget);
}

/* (v2) whether the value made of (def, comp) is dead once the
 * lookups in done are: every root that reads it done (the colour never
 * is, before the end); a value not a node, or roots unknown: alive */
static bool
f16_dead(struct f16g *g, nir_def *def, unsigned comp, unsigned done)
{
   if (!g->roots_ok)
      return false;
   /* a texel: dead once every root that reads it is done */
   for (unsigned t = 0; t < g->ntex; t++)
      if (g->texdef[t] == def)
         return g->texroots[t] && !(g->texroots[t] & ~done);
   for (unsigned k = 0; k < g->nnodes; k++)
      if (g->nodes[k].def == def && g->nodes[k].comp == comp)
         return g->nodes[k].roots && !(g->nodes[k].roots & ~done);
   return false;
}

/* (v2) a pair under the floor with room for n more lanes: lanes
 * that hold no value still read (none made there, or values dead once the
 * lookups in done are) -- the fullest that fits, so shared values share
 * pairs across f16_share()'s rounds and a pair of dead values is made
 * again.  A pair something else is known to use (an F32 coordinate, a
 * packed value) or nothing was made in is left alone.  -1: none. */
static int
f16_room(struct f16g *g, unsigned done, unsigned n, unsigned *free_lanes)
{
   int best = -1;
   unsigned best_free = 0;

   if (!g->roots_ok)
      return -1;
   for (unsigned q = 0; q < g->floor; q++) {
      struct usse_reg r = f16_reg(g, q);
      unsigned held = 0, alive = 0, free;
      bool ok = g->f32_spare != (int)r.num && g->f32_spare != (int)r.num + 1;

      for (unsigned k = 0; k < g->nmade; k++)
         if (g->made[k].pair == q) {
            held++;
            if (!f16_dead(g, g->made[k].def, g->made[k].comp, done))
               alive |= 1u << g->made[k].lane;
         }
      for (unsigned k = 0; k < g->nf32made && ok; k++)
         ok = !(g->f32made[k].reg.bank == r.bank && (g->f32made[k].reg.num & ~1u) == r.num);
      for (unsigned k = 0; k < g->npacked && ok; k++)
         ok = !(g->packed[k].reg.bank == r.bank && (g->packed[k].reg.num & ~1u) == r.num);
      free = ~alive & 0xf;
      if (!ok || !held || util_bitcount(free) < n)
         continue;
      if (best < 0 || util_bitcount(free) < util_bitcount(best_free)) {
         best = q;
         best_free = free;
      }
   }
   *free_lanes = best_free;
   return best;
}

/* (v2) the values used more than once that can be made now (the
 * lookups they read, done: a mask of lookups' indices), made once and kept:
 * floor raised over them.  Four to a pair, in the program's order, values
 * of the same operation and not reading each other together -- a vector's
 * components (scalars by now) the lanes of one pair, made by one
 * instruction: iOS's code makes refract's normals, its vectors and their
 * dot products once, in a register each (corpus r01) */
static bool
f16_share(struct f16g *g, nir_tex_instr *const *lookups, unsigned nlookups, unsigned done,
          unsigned want)
{
   for (;;) {
      nir_scalar cand[256], v[4];
      unsigned ncand = 0, mask = 0, n = 0;
      struct f16o op;

      for (unsigned o = 0; o < g->norder; o++) {
         unsigned k = g->order[o], budget = 4096;
         nir_scalar x = { .def = g->nodes[k].def, .comp = g->nodes[k].comp };

         if (g->nodes[k].uses < 2 || f16_leaf(g, x).kind != F16K_ALU ||
             (g->roots_ok && g->nodes[k].roots && !(g->nodes[k].roots & ~done)) ||
             (g->roots_ok && !(g->nodes[k].roots & want)) ||
             !f16_alu_ok(nir_scalar_alu_op(x), true) ||
             (f16_lookup_deps(x, lookups, nlookups, 0, &budget, true) & ~done))
            continue;
         cand[ncand++] = x;
      }
      if (!ncand)
         return !g->failed;
      /* the first in the program's order, then up to three more of its
       * operation that neither it nor each other reads, in that order */
      for (unsigned i = 1; i < ncand; i++)
         for (unsigned j = i; j > 0 && nir_def_instr(cand[j].def)->index <
                                       nir_def_instr(cand[j - 1].def)->index; j--) {
            nir_scalar t = cand[j];

            cand[j] = cand[j - 1];
            cand[j - 1] = t;
         }
      v[n++] = cand[0];
      /* (its operation's first: one instruction for them; then any other,
       * the pair's lanes otherwise empty.  Of its operation, those
       * reading a value cand[0] reads first: a vector's components --
       * refract's normal, normalised -- together in one pair, not spread
       * over pairs that each later reader gathers by moves) */
      for (unsigned pass = 0; pass < 3; pass++)
      for (unsigned i = 1; i < ncand && n < 4; i++) {
         bool same = nir_scalar_alu_op(cand[i]) == nir_scalar_alu_op(cand[0]);
         bool shares = false, ok;

         for (unsigned a = 0; same && a < nir_op_infos[nir_scalar_alu_op(cand[i])].num_inputs; a++)
            for (unsigned b = 0; b < nir_op_infos[nir_scalar_alu_op(cand[0])].num_inputs; b++)
               shares |= nir_scalar_chase_alu_src(cand[i], a).def ==
                         nir_scalar_chase_alu_src(cand[0], b).def;
         ok = pass == 0 ? same && shares : pass == 1 ? same && !shares : !same;
         /* (a round that found related values is not filled with others:
          * those form their own) */
         if (pass > 0 && n > 1)
            ok = false;

         for (unsigned j = 0; j < n && ok; j++) {
            unsigned b1 = 4096, b2 = 4096;

            ok = (cand[i].def != v[j].def || cand[i].comp != v[j].comp) &&
                 !f16_reads(cand[i], v[j], 0, &b1) && !f16_reads(v[j], cand[i], 0, &b2);
         }
         if (ok)
            v[n++] = cand[i];
      }
      mask = BITFIELD_MASK(n);
      {
         unsigned free = 0;
         int q = f16_room(g, done, n, &free);

         if (q >= 0) {
            /* the lanes free there, in order: v's values in them */
            nir_scalar w[4];
            unsigned lanes = 0, j = 0;

            u_foreach_bit(i, free) {
               if (j == n)
                  break;
               w[i] = v[j++];
               lanes |= 1u << i;
            }
            /* (dead values there forgotten: written over) */
            f16_forget_lanes(g, q, free);
            g->spare_pair = q;
            g->spare_lanes = free & ~lanes;
            if (!f16_into(g, w, NULL, lanes, q))
               return false;
            f16_pop(g, g->floor);
         } else {
            if (!f16_operand(g, v, NULL, mask, &op))
               return false;
            g->floor = MAX2(g->floor, g->ntemp);
         }
      }
      if (g->failed)
         return false;
   }
}

static bool
f16_colour_try(struct comp *c, nir_function_impl *impl, bool no_mad, bool split, bool v2,
               unsigned *nmad, unsigned *nregs)
{
   nir_intrinsic_instr *out = NULL;
   struct usse_reg o0 = usse_reg(USSE_OUTPUT, 0), colour;
   struct f16g g = { .c = c, .f32_spare = -1, .spare_pair = -1, .no_mad = no_mad, .v2 = v2 };
   unsigned done = 0;   /* (v2) the lookups made so far */
   nir_tex_instr *lookups[12];   /* 12: glmark2's blur takes 11 */
   bool chained[12] = { false };
   unsigned nlookups = 0, nplain = 0, pa = 0, high = 0;
   nir_scalar s[4], kill = { 0 };
   uint8_t kill_one[4];
   bool has_kill = false;
   struct f16o col;
   struct f16g *undo = NULL;   /* a chained lookup's F32 try */
   unsigned undo_code = 0;

   c->f16_v2 = v2;
   if (c->vs || c->kills || c->ncolours || c->logicop >= 0 ||
       c->fs->blend.rt_kind != SGX_RT_UNORM8 || c->fs->blend.rt_srgb ||
       c->fs->blend.rt_intensity || c->ubuf || exec_list_length(&impl->body) != 1)
      return f16_no(__LINE__);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);

            if (in->intrinsic == nir_intrinsic_store_output) {
               if (out || nir_intrinsic_component(in) || nir_intrinsic_write_mask(in) != 0xf ||
                   in->src[0].ssa->num_components != 4)
                  return f16_no(__LINE__);
               out = in;
            } else if (in->intrinsic != nir_intrinsic_load_input &&
                       in->intrinsic != nir_intrinsic_load_uniform) {
               return f16_no(__LINE__);
            }
         } else if (instr->type == nir_instr_type_tex) {
            /* (M46) or a lookup at coordinates the program works out */
            if (!is_fetch(c, instr) &&
                (nlookups == ARRAY_SIZE(lookups) || !f16_lookup_ok(c, nir_instr_as_tex(instr))))
               return f16_no(__LINE__);
            if (!is_fetch(c, instr))
               lookups[nlookups++] = nir_instr_as_tex(instr);
         } else if (instr->type != nir_instr_type_alu &&
                    instr->type != nir_instr_type_load_const) {
            return f16_no(__LINE__);
         }
      }
   }
   if (!out)
      return f16_no(__LINE__);
   for (unsigned i = 0; i < c->ninputs; i++)
      if (c->fs->input_slot[i] == VARYING_SLOT_POS)
         return f16_no(__LINE__);
   /* (M46) the varyings the lookups' coordinates read iterated as F32 --
    * those only: the colour's leaves refuse them (f16_leaf()).  (M50) A
    * lookup at coordinates worked out from a texel (PPSSPP's alpha test's
    * table, at the colour's alpha) is chained: made after the others, its
    * coordinates in F32 from the colour's tree */
   c->in_f32 = 0;
   for (unsigned k = 0; k < nlookups; k++) {
      int ci = nir_tex_instr_src_index(lookups[k], nir_tex_src_coord);
      unsigned before = c->in_f32;

      for (unsigned i = 0; i < 2 && !chained[k]; i++)
         if (!f16_coord_inputs(c, nir_get_scalar(lookups[k]->src[ci].src.ssa, i), 0)) {
            c->in_f32 = before;
            chained[k] = true;
         }
      nplain += !chained[k];
   }
   /* (M50) the colour stored 0 where a discard would take the pixel
    * (lower_discard_to_zero's bcsel, each channel the same condition; a
    * channel of 1, b2f(inot(the condition)) by then, the constant 1 of
    * src1's swizzle): the colour, then VTSTMSK's mask of the condition
    * taken out of it */
   memset(kill_one, F16_NO_SEL, sizeof(kill_one));
   for (unsigned i = 0; i < 4; i++) {
      nir_scalar v = nir_scalar_chase_movs(nir_get_scalar(out->src[0].ssa, i));
      nir_scalar k, z;

      s[i] = v;
      has_kill = false;
      if (!nir_scalar_is_alu(v))
         break;
      if (nir_scalar_alu_op(v) == nir_op_b2f32) {
         k = nir_scalar_chase_movs(nir_scalar_chase_alu_src(v, 0));
         if (!nir_scalar_is_alu(k) || nir_scalar_alu_op(k) != nir_op_inot)
            break;
         k = nir_scalar_chase_movs(nir_scalar_chase_alu_src(k, 0));
         kill_one[i] = F16_SEL_1;
      } else if (nir_scalar_alu_op(v) == nir_op_bcsel ||
                 nir_scalar_alu_op(v) == nir_op_b32csel) {
         k = nir_scalar_chase_movs(nir_scalar_chase_alu_src(v, 0));
         z = nir_scalar_chase_movs(nir_scalar_chase_alu_src(v, 1));
         if (!nir_scalar_is_const(z) || nir_scalar_as_uint(z))
            break;
      } else {
         break;
      }
      if (i && (k.def != kill.def || k.comp != kill.comp))
         break;
      kill = k;
      has_kill = true;
   }
   if (!has_kill)
      memset(kill_one, F16_NO_SEL, sizeof(kill_one));
   else if (kill_one[0] == F16_SEL_1 && kill_one[1] == F16_SEL_1 && kill_one[2] == F16_SEL_1 &&
            kill_one[3] == F16_SEL_1)
      return f16_no(__LINE__);
   /* (the varyings the colour reads: those a chain may take in F16 -- none
    * when the colour's tree is too deep to tell) */
   for (unsigned i = 0; i < 4; i++) {
      unsigned m = 0;

      if (!has_kill)
         m = f16_tree_inputs(c, nir_get_scalar(out->src[0].ssa, i), 0);
      else if (kill_one[i] != F16_SEL_1)
         m = f16_tree_inputs(c, nir_scalar_chase_alu_src(s[i], 2), 0);
      g.colour_inputs |= m == ~0u ? 0 : m;
   }

   /* (v2) the values the colour and the chained lookups'
    * coordinates read, their uses counted (f16_share()) */
   if (v2) {
      nir_index_instrs(impl);
      for (unsigned i = 0; i < 4; i++)
         f16_scan(&g, nir_get_scalar(out->src[0].ssa, i), 0);
      for (unsigned k = 0; k < nlookups; k++) {
         int ci = nir_tex_instr_src_index(lookups[k], nir_tex_src_coord);

         for (unsigned i = 0; i < 2 && chained[k]; i++)
            f16_scan(&g, nir_get_scalar(lookups[k]->src[ci].src.ssa, i), 0);
      }
      if (g.nodes_full)
         { f16_no(__LINE__); goto fail; }
      /* (v2) what reads each value: a value only lookups done read
       * is dead (f16_hole()); the kill's comparison counts as the colour */
      {
         unsigned budget = 1u << 16;

         g.ntex = 0;
         for (unsigned k = 0; k < nlookups && k < ARRAY_SIZE(g.texdef); k++) {
            g.texdef[g.ntex] = &lookups[k]->def;
            g.texroots[g.ntex++] = 0;
         }
         g.roots_ok = nlookups <= 15 && nlookups <= ARRAY_SIZE(g.texdef);
         for (unsigned i = 0; i < 4 && g.roots_ok; i++)
            f16_root(&g, nir_get_scalar(out->src[0].ssa, i), F16_ROOT_COLOUR, 0, &budget);
         if (has_kill)
            f16_root(&g, kill, F16_ROOT_COLOUR, 0, &budget);
         for (unsigned k = 0; k < nlookups && g.roots_ok; k++) {
            int ci = nir_tex_instr_src_index(lookups[k], nir_tex_src_coord);

            for (unsigned i = 0; i < 2 && chained[k]; i++)
               f16_root(&g, nir_get_scalar(lookups[k]->src[ci].src.ssa, i), 1u << k, 0, &budget);
         }
      }
   }
   /* the code: the inputs in pa, two registers each (four an F32 one), the
    * texels after them, two each; the pool's pairs after the program's
    * other sa words */
   for (unsigned i = 0; i < c->ninputs; i++) {
      c->in_pa[i] = pa;
      pa += c->in_f32 >> i & 1 ? 4 : 2;
   }
   c->fetch_pa = pa;
   c->nkconst = 0;
   c->kconst_sa = align(fs_sa_end(c), 2);
   util_dynarray_init(&c->code, NULL);
   emit(c, USSE_PHAS);
   /* (M46) the program's own lookups first: each coordinate worked out
    * into its register of a pair, then SMP's texel four F16 into another
    * pair -- a value of the colour's tree as the PDS's texels are.  The
    * texels' pairs first: what the coordinates took is the tree's again
    * after the last SMP (it has the coordinates by then, as the F32 way's
    * scratch registers) -- 18 temporaries a pixel were 10 */
   /* split: the plain lookups in two halves, iOS's way for its
    * blur of 11 taps (corpus b03: SMPs on drc0 and drc1, the first ones'
    * texels taken into the sum before the last ones reuse their
    * registers).  The first half's texels in the first pairs, then a wait,
    * then what the colour reads of them alone (the sum of the first taps)
    * worked out into a pair of its own, then the second half into the
    * first half's pairs: 5 texels' pairs and the sum's for glmark2's blur
    * of 10 lookups, where 10 pairs took it over 28 registers a pixel, and
    * its chain of VMAD2s to 11.4 ms at 640x1136 (f16_colour()).  Only for
    * plain lookups and no kill; anything still reading a first-half texel
    * after that fails the program (made again the other ways). */
   unsigned nb = nlookups, base, smask = 0;
   nir_scalar cand[4];

   if (split) {
      if (has_kill || nplain != nlookups || nplain < 4)
         { f16_no(__LINE__); goto fail; }
      nb = (nplain + 1) / 2;
      for (unsigned i = 0; i < 4; i++) {
         unsigned nf = 0;

         if (!f16_split_find(nir_get_scalar(out->src[0].ssa, i), BITFIELD_MASK(nb), lookups,
                             nlookups, &cand[i], &nf, 0))
            { f16_no(__LINE__); goto fail; }
         if (nf)
            smask |= 1u << i;
      }
      if (!smask)
         { f16_no(__LINE__); goto fail; }
   }
   for (unsigned k = 0; k < nb; k++)
      f16_temp(&g);
   base = nb;
   /* the plain lookups (pass 0), their texels in the first pairs; then
    * (M50) the chained ones, their texels in the pairs after those, once
    * the plain ones' coordinates' pairs are the tree's again -- in the
    * order the program has them (a chained one's coordinates may read one
    * before it) */
   /* the plain lookups issued back to back, one wait for them all
    * before anything reads a texel, and the coordinates' registers free
    * again as soon as an SMP has taken them -- iOS's way (its blur of 11
    * taps, corpus b03: the SMPs one after another into r0's coordinates,
    * a WDF before the MADs).  Waiting after each SMP left the USSE idle for
    * every texel's round trip: the 11 taps of glmark2's blur took 20 times
    * one tap's time.  The chained ones (pass 1) read texels: a wait before
    * them, and after each. */
   unsigned outstanding = 0;
   /* what the batched lookups' coordinate pair holds: a lookup
    * whose coordinate is the same leaves it there -- glmark2's blur moves
    * the varying's y in for each tap, where iOS keeps r0's (corpus b03).
    * Nothing else writes the pair between two plain lookups. */
   nir_def *held_def[2] = { NULL, NULL };
   unsigned held_comp[2] = { 0, 0 };
   int held_cp = -1;
   bool f16co = false;

   for (unsigned pass = 0, n = 0, m = nplain; pass < 2; pass++)
   for (unsigned k = 0; k < nlookups; k++) {
      nir_tex_instr *tex = lookups[k];
      int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      unsigned cp, tp;
      struct usse_reg r;

      if (chained[k] != (pass == 1))
         continue;
      if (pass == 1 && outstanding) {
         emit(c, USSE_WDF0);
         outstanding = 0;
      }
      if (pass == 1 && m == nplain && nplain) {
         high = MAX2(high, g.ntemp);
         g.ntemp = base;
         g.f32_spare = -1;
         g.nf32made = 0;
         g.npacked = 0;
      }
      /* (split) the second half: the first half's texels waited
       * for, what the colour reads of them alone worked out, their pairs
       * the second half's */
      if (pass == 0 && nb < nlookups && n == nb) {
         unsigned sp;

         if (outstanding)
            emit(c, USSE_WDF0);
         outstanding = 0;
         high = MAX2(high, g.ntemp);
         g.ntemp = base;
         g.f32_spare = -1;
         g.nf32made = 0;
         g.npacked = 0;
         sp = f16_temp(&g);
         g.spare_pair = sp;
         g.spare_lanes = ~smask & 0xf;
         if (!f16_into(&g, cand, NULL, smask, sp))
            { f16_no(__LINE__); goto fail; }
         f16_pop(&g, sp + 1);
         u_foreach_bit(i, smask) {
            struct f16leaf l = f16_leaf(&g, cand[i]);

            if (l.kind != F16K_REG || l.reg.bank != USSE_TEMP || l.reg.num != 2 * sp)
               { f16_no(__LINE__); goto fail; }
         }
         /* the first half's texels: gone (their pairs written again) */
         for (unsigned j = 0; j < g.nmade;) {
            if (g.made[j].pair < nb)
               g.made[j] = g.made[--g.nmade];
            else
               j++;
         }
         base = sp + 1;
         high = MAX2(high, g.ntemp);
         g.ntemp = base;
         held_cp = -1;
      }
      tp = pass ? m++ : n < nb ? n++ : n++ - nb;
      /* (v2) the shared values that can be made by now, below the
       * coordinates' pair */
      if (v2 && pass == 1) {
         if (!f16_share(&g, lookups, nlookups, done, 1u << k))
            { f16_no(__LINE__); goto fail; }
      }
      cp = f16_temp(&g);
      /* a chained lookup whose coordinates F32 cannot make: made
       * in F16 by the colour's tree into the pair's x and y, SMP with F16
       * coordinates (iOS's refract, corpus r01: `smp2d.f16.f16 pa2, pa2`).
       * What they took stays the tree's (the colour reads the same
       * normals and vectors). */
      if (v2 && pass == 1) {
f16_coords:
         nir_scalar v[4] = { nir_get_scalar(tex->src[ci].src.ssa, 0),
                             nir_get_scalar(tex->src[ci].src.ssa, 1),
                             nir_get_scalar(tex->src[ci].src.ssa, 0),
                             nir_get_scalar(tex->src[ci].src.ssa, 1) };

         g.spare_pair = cp;
         g.spare_lanes = 0xc;
         if (!f16_into(&g, v, NULL, 0x3, cp)) {
            if (sgx_debug("f16"))
               mesa_logi("sgx: F16: lookup %u's F16 coordinates not made (failed %d, %u pairs, "
                         "floor %u)", k, g.failed, g.ntemp, g.floor);
            f16_no(__LINE__);
            goto fail;
         }
         {
            bool waited;

            if (!f16_smp(&g, tex, tp, f16_reg(&g, cp), USSE_SMP_COORD_F16, &waited))
               { f16_no(__LINE__); goto fail; }
            if (!waited)
               emit(c, USSE_WDF0);
         }
         f16co = true;
         /* (v2) the coordinates' pair dead once SMP has them, and what was
          * made above the floor for them */
         f16_pop(&g, cp);
         goto texel;
      }
      g.chain = pass == 1;
      if (pass == 1 || (int)cp != held_cp)
         held_def[0] = held_def[1] = NULL;
      /* a chained lookup's F32 coordinates tried undoably: the
       * tree's state and the code as they were, and F16 coordinates when
       * F32 cannot make them after all */
      if (v2 && pass == 1) {
         if (!undo)
            undo = malloc(sizeof(*undo));
         if (!undo)
            { f16_no(__LINE__); goto fail; }
         *undo = g;
         undo_code = util_dynarray_num_elements(&c->code, uint64_t);
      }
      for (unsigned i = 0; i < 2; i++) {
         struct usse_reg d = treg(c, 2 * cp + i);
         nir_scalar cs = nir_scalar_chase_movs(nir_get_scalar(tex->src[ci].src.ssa, i));

         if (pass == 0 && held_def[i] == cs.def && held_comp[i] == cs.comp)
            continue;
         if (!f16_coord(&g, nir_get_scalar(tex->src[ci].src.ssa, i), &d, &r)) {
            g.chain = false;
            if (v2 && pass == 1 && !g.failed) {
               g = *undo;
               if (!util_dynarray_resize(&c->code, uint64_t, undo_code))
                  { f16_no(__LINE__); goto fail; }
               goto f16_coords;
            }
            if (sgx_debug("f16"))
               mesa_logi("sgx: F16: lookup %u's coordinate %u not made (pass %u, failed %d, "
                         "%u pairs)", k, i, pass, g.failed, g.ntemp);
            { f16_no(__LINE__); goto fail; }
         }
         held_def[i] = cs.def;
         held_comp[i] = cs.comp;
      }
      held_cp = cp;
      g.chain = false;
      {
         bool waited;

         if (!f16_smp(&g, tex, tp, treg(c, 2 * cp), USSE_SMP_COORD_F32, &waited))
            { f16_no(__LINE__); goto fail; }
         if (waited)
            outstanding = 0;
         else if (pass == 0)
            outstanding++;
         else
            emit(c, USSE_WDF0);
      }
texel:
      /* (0..1: the texture's state word 3 bit 31, as the PDS's F16 lookups
       * have it (smp_norm, the draw's) -- without it the sampler hands an
       * 8-bit channel back as its integer value, as for F32 (texture());
       * (v2) a depth texture's F32 word has no 8-bit channels) */
      if (!(c->fs->blend.tex_depth >> tex->texture_index & 1))
         c->smp_norm |= 1u << c->slot_of_unit[tex->texture_index];
      for (unsigned i = 0; i < 4; i++) {
         if (g.nmade == F16_MAX_MADE)
            { f16_no(__LINE__); goto fail; }
         g.made[g.nmade].def = &tex->def;
         g.made[g.nmade].comp = i;
         g.made[g.nmade].pair = tp;
         g.made[g.nmade++].lane = i;
      }
      c->smp = true;
      done |= 1u << k;
      /* (batched) the SMP has its coordinates: the pairs after the texels'
       * are scratch again for the next lookup's */
      if (pass == 0) {
         high = MAX2(high, g.ntemp);
         g.ntemp = base;
         g.f32_spare = -1;
         g.nf32made = 0;
         g.npacked = 0;
         for (unsigned j = 0; j < g.nmade;) {
            if (g.made[j].pair >= base)
               g.made[j] = g.made[--g.nmade];
            else
               j++;
         }
      }
   }
   if (outstanding)
      emit(c, USSE_WDF0);
   /* the coordinates' pairs the colour's tree's: what a chain made in them
    * forgotten (made again where the colour needs it) -- not after
    * F16 coordinates: what they took (refract's normals, its refracted
    * vector) the colour reads again */
   if (nlookups && !f16co) {
      unsigned lv = v2 ? MAX2(base, g.floor) : base;

      high = MAX2(high, g.ntemp);
      g.ntemp = lv;
      g.f32_spare = -1;
      g.nf32made = 0;
      g.npacked = 0;
      for (unsigned k = 0; k < g.nmade;) {
         if (g.made[k].pair >= lv)
            g.made[k] = g.made[--g.nmade];
         else
            k++;
      }
   }
   /* (v2) the shared values not made yet, now every lookup is */
   if (v2 && !f16_share(&g, lookups, nlookups, done, ~0u))
      { f16_no(__LINE__); goto fail; }
   /* the colour: the kill's bcsel's third operand (or 1), or the store's
    * value */
   for (unsigned i = 0; i < 4; i++)
      s[i] = !has_kill ? nir_get_scalar(out->src[0].ssa, i) :
             kill_one[i] == F16_SEL_1 ? s[i] : nir_scalar_chase_alu_src(s[i], 2);
   if (!f16_operand(&g, s, has_kill ? kill_one : NULL, 0xf, &col))
      { f16_no(__LINE__); goto fail; }
   if (col.neg || memcmp(col.sw, f16_xyzw, 4) || col.reg.bank == USSE_SA ||
       (has_kill && col.reg.bank != USSE_TEMP)) {
      unsigned p = f16_temp(&g);

      if (!f16_move(&g, &col, 0xf, p))
         { f16_no(__LINE__); goto fail; }
      col.reg = f16_reg(&g, p);
   }
   /* (M50) 0 where the kill holds: the colour's two words and not its mask,
    * in place (a temporary of its own by now, read by the pack alone) */
   if (has_kill) {
      struct usse_reg m, lo = col.reg, hi = col.reg;

      if (!f16_cond(&g, kill, &m, 0))
         { f16_no(__LINE__); goto fail; }
      hi.num++;
      emit(c, usse_vbw(USSE_VBW_AND, lo, lo, m, true));
      emit(c, usse_vbw(USSE_VBW_AND, hi, hi, m, true));
   }
   /* (v2: 160, refract's shader the F32 way is 148) */
   if (g.failed || util_dynarray_num_elements(&c->code, uint64_t) > (v2 ? 160u : F16_MAX_CODE)) {
      if (sgx_debug("f16"))
         mesa_logi("sgx: not F16: failed %d, %u instructions, %u temporary pairs, %u made, "
                   "%u pool pairs", g.failed,
                   (unsigned)util_dynarray_num_elements(&c->code, uint64_t), g.ntemp, g.nmade,
                   c->nkconst);
      f16_no(__LINE__);
      goto fail;
   }
   colour = col.reg;
   if (c->sop2) {
      struct usse_reg packed = f16_reg(&g, f16_temp(&g));
      struct usse_reg t1 = c->sop2_pre_dst ? f16_reg(&g, f16_temp(&g)) : packed;
      struct usse_reg t2 = c->sop2_post ? f16_reg(&g, f16_temp(&g)) : packed;

      emit(c, usse_pack_unorm8_f16(packed, colour));
      c->f16_out_at = util_dynarray_num_elements(&c->code, uint64_t);
      emit_sop2(c, packed, t1, t2);
   } else {
      c->f16_out_at = util_dynarray_num_elements(&c->code, uint64_t);
      emit(c, usse_pack_unorm8_f16(o0, colour) | USSE_END);
   }
   if (g.failed)
      { f16_no(__LINE__); goto fail; }
   /* a pixel's registers as compile_fs() counts them, checked
    * here: over 64 there the whole program failed and was drawn without
    * (a flat colour) -- glmark2's blur of 11 lookups, its texels' pairs
    * and the tree's, did; the F32 way then takes it */
   {
      unsigned top = MAX2(c->top, 2 * MAX3(g.ntemp, g.hw, high));
      /* Match pixel_pa(): the mixed F16/F32 iterators end at fetch_pa,
       * and the PDS delivers each F16 texel in two words. */
      unsigned regs = align(c->fetch_pa + 2 * c->nfetch, 4) + top;

      if (sgx_debug("f16"))
         mesa_logi("sgx: F16: %u lookups, %u instructions, %u temporary pairs (high %u), "
                   "%u registers a pixel, %u pool pairs", nlookups,
                   (unsigned)util_dynarray_num_elements(&c->code, uint64_t), g.ntemp, high,
                   regs, c->nkconst);
      if (regs > 64)
         { f16_no(__LINE__); goto fail; }
      c->top = top;
      *nregs = regs;
      *nmad = g.nmad;
   }
   free(undo);
   c->f16 = true;
   return true;
fail:
   free(undo);
   util_dynarray_fini(&c->code);
   c->nkconst = 0;
   c->nderived = 0;
   c->kconst_derived = 0;
   c->in_f32 = 0;
   c->smp_norm = 0;
   c->smp = false;
   return false;
}

/* VMAD2's chain of taps, each on the one before, and many
 * registers a pixel do not go together: glmark2's blur of 10 lookups
 * took 30 registers and 11.4 ms at 640x1136 with VMAD2s against 10.2
 * without (a product and a sum, the product independent of the chain),
 * where 8 lookups at 26 took 0.62 ms a tap with them against 0.90 --
 * fewer pixels in flight to cover each MAD's wait on the last.  A program
 * whose VMAD2 way comes to more than F16_MAD_MAX_REGS registers a pixel
 * is made again: its lookups in two halves (VMAD2s kept, fewer pairs),
 * else without VMAD2.  (9 lookups at 28 took 0.71 ms a tap more than 8.) */
#define F16_MAD_MAX_REGS 28

static void
f16_undo(struct comp *c, unsigned top)
{
   util_dynarray_fini(&c->code);
   c->nkconst = 0;
   c->nderived = 0;
   c->kconst_derived = 0;
   c->in_f32 = 0;
   c->smp_norm = 0;
   c->smp = false;
   c->f16 = false;
   c->top = top;
}

static bool
f16_colour(struct comp *c, nir_function_impl *impl)
{
   unsigned top = c->top, nmad = 0, regs = 0;
   bool debug = sgx_debug("f16");

   if (!f16_colour_try(c, impl, false, false, false, &nmad, &regs)) {
      /* the second way (v2: shared values made once, VCOMPs, selects, F16
       * coordinates) for what the first refuses */
      c->top = top;
      if (f16_colour_try(c, impl, false, false, true, &nmad, &regs)) {
         if (debug)
            mesa_logi("sgx: F16: the second way: %u registers a pixel", regs);
         return true;
      }
      c->top = top;
      return false;
   }
   if (!nmad || regs <= F16_MAD_MAX_REGS)
      return true;
   f16_undo(c, top);
   if (debug)
      mesa_logi("sgx: F16: %u VMAD2s at %u registers a pixel (over %u): made again", nmad,
                regs, F16_MAD_MAX_REGS);
   /* the lookups in two halves (f16_colour_try()), VMAD2s kept */
   if (f16_colour_try(c, impl, false, true, false, &nmad, &regs)) {
      if (!nmad || regs <= F16_MAD_MAX_REGS) {
         if (debug)
            mesa_logi("sgx: F16: lookups in two halves: %u VMAD2s, %u registers a pixel",
                      nmad, regs);
         return true;
      }
      f16_undo(c, top);
   }
   c->top = top;
   if (f16_colour_try(c, impl, true, false, false, &nmad, &regs))
      return true;
   c->top = top;
   return f16_colour_try(c, impl, false, false, false, &nmad, &regs);
}

/* where a fragment program's sa words end: the uniforms, the textures'
 * state words, their scales and sizes, the blend colour */
static unsigned
fs_sa_end(const struct comp *c)
{
   return c->blend_sa >= 0 ? c->blend_sa + 4 :
          c->sizes ? c->size_sa + SGX_FS_SIZE_WORDS * c->nsamplers :
          c->scales ? c->scale_sa + 2 * c->nsamplers :
          c->nsamplers ? c->sampler_sa + 4 * c->nsamplers : c->nuniforms;
}

/* (M46) the constants a fragment program's ALU operations read, into sa
 * after its other words (SGX_FS_MAX_KCONST at most, while sa has room): a
 * LIMM before each use took a third of PPSSPP's programs (God of War's
 * `2.0`, a saturate's 0 and 1) */
static void
plan_constants(struct comp *c, nir_function_impl *impl)
{
   unsigned end = align(fs_sa_end(c), 2);

   c->nkconst = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_alu_instr *alu;
         uint32_t want[4];
         unsigned n = 0;

         if (instr->type != nir_instr_type_alu)
            continue;
         alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_fsat) {
            want[n++] = f32_bits(0.0f);
            want[n++] = f32_bits(1.0f);
         }
         for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs && n < 4; i++) {
            struct operand o;

            if (alu->src[i].src.ssa->bit_size != 32)
               continue;
            o = alu_operand(alu, i);
            if (o.is_const)
               want[n++] = o.u;
         }
         for (unsigned j = 0; j < n; j++) {
            unsigned k = 0;

            while (k < c->nkconst && (c->kconst[2 * k] != want[j] || c->kconst[2 * k + 1]))
               k++;
            if (k == c->nkconst && k < SGX_FS_MAX_KCONST && end + 2 * (k + 1) <= 128) {
               c->kconst[2 * k] = want[j];
               c->kconst[2 * k + 1] = 0;
               c->nkconst++;
            }
         }
      }
   }
   c->kconst_sa = end;
}

/* (M46) a colour channel saturated just before it is stored into a target
 * of bytes: the pack to them clamps (pck.u8.f32, pck.u8.f16) -- the max and
 * min, and their constants, for nothing */
static void
drop_output_sat(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_intrinsic_instr *st;
         nir_alu_instr *vec;
         unsigned loc;

         if (instr->type != nir_instr_type_intrinsic)
            continue;
         st = nir_instr_as_intrinsic(instr);
         if (st->intrinsic != nir_intrinsic_store_output)
            continue;
         loc = nir_intrinsic_io_semantics(st).location;
         if ((loc != FRAG_RESULT_COLOR && loc != FRAG_RESULT_DATA0) ||
             nir_def_instr(st->src[0].ssa)->type != nir_instr_type_alu)
            continue;
         vec = nir_instr_as_alu(nir_def_instr(st->src[0].ssa));
         if (!nir_op_is_vec(vec->op) || !list_is_singular(&vec->def.uses))
            continue;
         for (unsigned i = 0; i < nir_op_infos[vec->op].num_inputs; i++) {
            nir_def *d = vec->src[i].src.ssa;
            nir_alu_instr *sat;

            if (nir_def_instr(d)->type != nir_instr_type_alu)
               continue;
            sat = nir_instr_as_alu(nir_def_instr(d));
            if (sat->op != nir_op_fsat || sat->def.num_components != 1 ||
                !list_is_singular(&d->uses))
               continue;
            vec->src[i].swizzle[0] = sat->src[0].swizzle[0];
            nir_src_rewrite(&vec->src[i].src, sat->src[0].src.ssa);
         }
      }
   }
}

/* s a varying's component made an integer -- f2i32 of it (or of its
 * ftrunc, the same): which varying (its slot) and component */
static bool
int_of_varying(nir_scalar s, int *slot, unsigned *comp)
{
   nir_intrinsic_instr *in;

   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_f2i32)
      return false;
   s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_ftrunc)
      s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   if (!nir_scalar_is_intrinsic(s) ||
       (in = nir_def_as_intrinsic(s.def))->intrinsic != nir_intrinsic_load_input ||
       (*slot = input_slot(in)) < 0)
      return false;
   *comp = nir_intrinsic_component(in) + s.comp;
   return true;
}

/* (M46) u_blitter's copies are texelFetch at a varying made an integer:
 * the source's texel coordinates, x + 0.5 at pixel centres -- and a
 * nearest lookup at the varying itself is the same texel (u_blitter only
 * fetches so with a nearest sampler, of a view of one level; the level,
 * the varying's w, is 0 for a 2D texture: get_texcoords).  So a
 * rectangle lookup at the varying times the texture's scale, which
 * lower_fetch_coords() gives the PDS (M39): the copy's program 95
 * instructions -> 2.  Internal shaders only (gallium's TGSI ones, marked
 * so by sgx_create_shader_state). */
static bool
txf_as_lookup(nir_builder *b, nir_instr *instr, void *data)
{
   nir_scalar xy[2];
   nir_tex_instr *tex;
   int coord, lod, slot[3];
   unsigned comp[3];
   nir_def *at;

   if (instr->type != nir_instr_type_tex)
      return false;
   tex = nir_instr_as_tex(instr);
   coord = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   lod = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   if (tex->op != nir_texop_txf || tex->sampler_dim != GLSL_SAMPLER_DIM_2D || tex->is_array ||
       tex->is_shadow || coord < 0 || tex->coord_components != 2 ||
       nir_alu_type_get_base_type(tex->dest_type) != nir_type_float ||
       tex->num_srcs != (lod >= 0 ? 2u : 1u))
      return false;
   for (unsigned i = 0; i < 2; i++)
      if (!int_of_varying(nir_get_scalar(tex->src[coord].src.ssa, i), &slot[i], &comp[i]) ||
          slot[i] != slot[0] || comp[i] != i)
         return false;
   /* (level 0: a constant, or the same varying's w as u_blitter has it) */
   if (lod >= 0 && !(nir_src_is_const(tex->src[lod].src) && !nir_src_as_uint(tex->src[lod].src)) &&
       !(int_of_varying(nir_get_scalar(tex->src[lod].src.ssa, 0), &slot[2], &comp[2]) &&
         slot[2] == slot[0] && comp[2] == 3))
      return false;
   /* (the varying's x and y themselves) */
   for (unsigned i = 0; i < 2; i++) {
      nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(tex->src[coord].src.ssa, i));

      s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_ftrunc)
         s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      xy[i] = s;
   }
   b->cursor = nir_before_instr(instr);
   at = nir_vec2(b, nir_channel(b, xy[0].def, xy[0].comp), nir_channel(b, xy[1].def, xy[1].comp));
   at = nir_fmul(b, at, nir_load_texture_scale(b, 32, nir_imm_int(b, tex->texture_index)));
   if (lod >= 0)
      nir_tex_instr_remove_src(tex, lod);
   coord = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   nir_src_rewrite(&tex->src[coord].src, at);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_RECT;
   tex->sampler_index = tex->texture_index;
   return true;
}

/* nir_opt_move leaves sums of two varying values in place. On a pressure
 * failure, sink such trees towards their sole consumer too. Only pure ALU
 * within a block, before phi conversion. No duplicated work or speculation. */
static void
sink_alu_trees(nir_function_impl *impl)
{
   bool progress = false;

   nir_foreach_block(b, impl) {
      nir_foreach_instr_reverse_safe(instr, b) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_def *def = nir_instr_def(instr);
         nir_instr *user = NULL;

         nir_foreach_use_including_if(src, def) {
            if (user || nir_src_is_if(src)) {
               user = NULL;
               break;
            }
            user = nir_src_use_instr(src);
         }
         if (!user || user->block != b || user->type != nir_instr_type_alu)
            continue;
         /* Leave the accumulator of a reduction in place: sinking the
          * chain itself makes every term live at the same time. Only
          * move users of cheap inputs or ALU that nir_opt_move can
          * sink in turn. */
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         bool cheap = true;
         for (unsigned i = 0; cheap && i < nir_op_infos[alu->op].num_inputs; i++) {
            nir_src src = alu->src[i].src;
            nir_intrinsic_instr *in = nir_src_as_intrinsic(src);

            cheap = nir_src_is_const(src) || nir_can_move_instr(nir_def_instr(src.ssa), nir_move_alu) ||
                    (in && (in->intrinsic == nir_intrinsic_load_input ||
                            in->intrinsic == nir_intrinsic_load_uniform));
         }
         if (cheap)
            progress |= nir_instr_move(nir_before_instr(user), instr);
      }
   }
   nir_progress(progress, impl, nir_metadata_control_flow);
}

static bool
translate(struct comp *c, nir_shader *s)
{
   nir_function_impl *impl;
   unsigned n;
   int index;
   bool progress;

   optimize(s);
   if (c->fs && s->info.internal) {
      bool done = false;

      NIR_PASS(done, s, nir_shader_instructions_pass, txf_as_lookup, nir_metadata_control_flow,
               NULL);
      if (done)
         optimize(s);
   }
   NIR_PASS(_, s, nir_shader_intrinsics_pass, fold_uniform_offset, nir_metadata_control_flow,
            NULL);
   NIR_PASS(_, s, nir_shader_alu_pass, lower_sqrt_tests, nir_metadata_control_flow, NULL);
   /* (M44) the integers the hardware's: divisions exact (nir_lower_idiv,
    * the high halves of its products from 16-bit ones: nir_lower_alu),
    * booleans 0 and ~0 */
   NIR_PASS(_, s, nir_lower_idiv, &(nir_lower_idiv_options){ .allow_fp16 = false });
   NIR_PASS(_, s, nir_lower_alu);
   NIR_PASS(_, s, nir_shader_alu_pass, lower_ftrunc, nir_metadata_control_flow, NULL);
   NIR_PASS(_, s, nir_opt_algebraic);
   /* (late's lowerings before the booleans are words: roundEven's bcsel of
    * an feq, its ffloor for the rules above) */
   NIR_PASS(_, s, nir_opt_algebraic_late);
   do {
      progress = false;
      NIR_PASS(progress, s, nir_opt_algebraic);      /* (ffloor, then its fsub) */
   } while (progress);
   NIR_PASS(_, s, nir_opt_constant_folding);
   NIR_PASS(_, s, nir_lower_bool_to_int32);
   NIR_PASS(_, s, nir_opt_algebraic_late);
   NIR_PASS(_, s, nir_shader_alu_pass, fmad_to_ffma, nir_metadata_all, NULL);
   NIR_PASS(_, s, nir_lower_alu_to_scalar, scalar_filter(s), NULL);
   NIR_PASS(_, s, nir_opt_copy_prop);
   /* (M46) a vertex shader's products and sums fused (the dot products'
    * too, which the scalar lowering just made): FMAD (fma_), its options'
    * float_mul_add32 fuse bit */
   if (c->vs && (s->options->float_mul_add32 & nir_float_muladd_support_fuse)) {
      NIR_PASS(_, s, nir_opt_algebraic_late);
      NIR_PASS(_, s, nir_shader_alu_pass, fmad_to_ffma, nir_metadata_all, NULL);
      NIR_PASS(_, s, nir_opt_copy_prop);
      NIR_PASS(_, s, nir_opt_dce);
   }
   /* (M46) saturates the target's pack does anyway */
   if (c->fs && c->fs->blend.rt_kind == SGX_RT_UNORM8 && !c->fs->blend.rt_srgb &&
       !c->fs->blend.rt_intensity)
      drop_output_sat(nir_shader_get_entrypoint(s));
   NIR_PASS(_, s, nir_shader_alu_pass, lower_fsqrt, nir_metadata_control_flow, NULL);
   NIR_PASS(_, s, nir_opt_cse);
   NIR_PASS(_, s, nir_opt_dce);
   if (c->vs)
      store_outputs_early(s);
   /* values made just before their first use, in their block (M35): a
    * value takes a register pair here, 32 of them, and the GLSL compiler's
    * order had piglit's varying-packing vertex shaders make all 32 sums of
    * a uniform first and use them after -- more than the temporaries hold.
    * (nir_schedule's least-pressure order made its fragment shader worse:
    * 32 comparisons first, then the chain that reads them.)  NIR moves ALU
    * operations with one source that is not a constant. */
   if (!c->keep_order) {
      nir_move_options move = nir_move_const_undef | nir_move_load_uniform |
                              nir_move_load_input | nir_move_comparisons | nir_move_alu;

      /* Only within a block. A four-word SMP result live across the
       * remaining taps can cost more than keeping its coordinates. */
      if (c->move_fetches)
         move |= nir_move_tex_sample | nir_move_tex_load | nir_move_load_ubo | nir_move_copies;
      if (c->sink_alu)
         sink_alu_trees(nir_shader_get_entrypoint(s));
      NIR_PASS(_, s, nir_opt_move, move);
   }

   impl = nir_shader_get_entrypoint(s);
   if (!c->vs && exec_list_length(&impl->body) != 1) {
      /* what a loop does not change, out of it -- then whether any if
       * (a loop's breaks among them) differs between pixels (M33) */
      NIR_PASS(_, s, nir_opt_licm, NULL);
      nir_divergence_analysis(s);
      nir_foreach_block(block, impl) {
         nir_if *nif = nir_block_get_following_if(block);

         c->divergent |= nif && nir_src_is_divergent(&nif->condition);
      }
      /* the A6's rev 2.1.3: a loop whose branches go alike for all pixels,
       * run the pixels-together way (PHAS mode 0, BR's all_inst), left its
       * body out (glfs loop_uniform and array_loop: 0 where the loop
       * should add, flight mesa1); each pixel on its own (mode 1) is
       * right there, as the divergent loops showed */
      if (sgx_compiler_pixels_apart)
         c->divergent = true;
   }
   if (c->fs)
      lower_fetch_coords(c, s, impl);
   /* control flow left: the phis' webs registers */
   if (exec_list_length(&impl->body) != 1)
      NIR_PASS(_, s, nir_convert_from_ssa, true, false);
   nir_index_ssa_defs(impl);
   /* (one more: c->spare, M47) */
   c->nvalues = n = impl->ssa_alloc * 4 + 1;
   c->spare = n - 1;
   c->loc = calloc(n, sizeof(*c->loc));
   c->owned = calloc(n, sizeof(*c->owned));
   c->last_use = malloc(n * sizeof(*c->last_use));
   c->def_at = calloc(impl->ssa_alloc, sizeof(*c->def_at));
   if (!c->loc || !c->owned || !c->last_use || !c->def_at) {
      fail(c, "out of memory");
      return false;
   }
   for (unsigned i = 0; i < n; i++)
      c->last_use[i] = -1;
   util_dynarray_init(&c->loops, NULL);
   c->nir = s;
   c->range = _mesa_pointer_hash_table_create(NULL);

   /* SGX_DEBUG=nir: the shader as the compiler takes it */
   if (sgx_debug("nir"))
      nir_print_shader(s, stderr);
   if (c->fs)
      plan_inputs(c, impl);
   scan(c, impl);
   if (c->failed)
      return false;
   /* M38: a colour of four F16 at once -- the whole program */
   if (c->fs && f16_colour(c, impl))
      return true;
   if (c->fs)
      plan_constants(c, impl);

   /* the numbering, the liveness, then the code, in the same order */
   index = 0;
   c->nloops = 0;
   walk(c, &impl->body, WALK_NUMBER, &index, NULL, 0);
   index = 0;
   c->nloops = 0;
   walk(c, &impl->body, WALK_USES, &index, NULL, 0);

   util_dynarray_init(&c->code, NULL);
   emit(c, USSE_PHAS);
   /* the colour's registers first, and which values go into them: those
    * an ALU instruction makes, each into one place (M34) */
   c->out_base = -1;
   for (unsigned i = 0; i < 4; i++)
      c->colour_id[i] = -1;
   if (!c->vs) {
      nir_foreach_block(block, impl)
         nir_foreach_instr(instr, block) {
            nir_intrinsic_instr *in;

            if (instr->type != nir_instr_type_intrinsic)
               continue;
            in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic != nir_intrinsic_store_output || block->cf_node.parent != &impl->cf_node)
               continue;
            for (unsigned i = 0; i < in->src[0].ssa->num_components; i++) {
               unsigned comp = nir_intrinsic_component(in) + i;
               struct operand o = resolve(nir_get_scalar(in->src[0].ssa, i));
               bool taken = false;

               nir_scalar sc = nir_scalar_chase_movs(nir_get_scalar(in->src[0].ssa, i));

               /* (the value an ALU instruction makes, define()'s) */
               /* (V32NMAD's: the others' encodings take an even
                * destination -- compares, selects, RCP -- and two of the
                * four are odd) */
               if (comp >= 4 || !(nir_intrinsic_write_mask(in) & 1 << i) || o.is_const || o.neg ||
                   o.abs || !nir_scalar_is_alu(sc) ||
                   (nir_scalar_alu_op(sc) != nir_op_fmul && nir_scalar_alu_op(sc) != nir_op_fadd &&
                    nir_scalar_alu_op(sc) != nir_op_fmin && nir_scalar_alu_op(sc) != nir_op_fmax) ||
                   (unsigned)o.id != sc.def->index * 4 + sc.comp || sc.def->num_components != 1)
                  continue;
               for (unsigned k = 0; k < 4; k++)
                  taken |= c->colour_id[k] == (int)o.id;
               if (!taken)
                  c->colour_id[comp] = o.id;
            }
         }
   }
   if (c->kills) {
      c->kill = block(c, 2, 2);
      emit(c, usse_limm(treg(c, c->kill), 0));
   }
   if (c->vs) {
      plan_vs_outputs(c, impl);
      vs_prologue(c);
   }
   /* (M47) the internal registers in a program of one block (the spans'
    * code runs in order) */
   c->vec = c->vs && scalar_filter(s) && exec_list_length(&impl->body) == 1;
   util_dynarray_init(&c->ispans, NULL);
   plan_groups(c, impl);
   /* (comparisons of two lanes in one: a program of one block) */
   if (exec_list_length(&impl->body) == 1)
      c->premade = calloc(impl->ssa_alloc, sizeof(*c->premade));
   index = 0;
   c->nloops = 0;
   walk(c, &impl->body, WALK_CODE, &index, NULL, 0);
   if (c->vec)
      ireg_nosched(c);
   /* a program that branches: PHAS mode 1, as iOS's c04_loop_break has,
    * its pixels each on its own -- mode 0, the pixels together, when its
    * branches go alike for all of them (M33) */
   if (c->branches)
      *util_dynarray_element(&c->code, uint64_t, 0) =
         !c->vs && !c->divergent ? USSE_PHAS : USSE_PHAS_BRANCHES;
   return !c->failed;
}

enum fs_order { MOVE_ALU, ORIGINAL, MOVE_FETCHES, SINK_TREES };

static struct sgx_fs *
compile_fs(const nir_shader *fs, const struct sgx_blend_key *blend, char *why,
           unsigned why_size, enum fs_order order, bool pack)
{
   struct comp c = {
      .keep_order = order == ORIGINAL,
      .move_fetches = order == MOVE_FETCHES || order == SINK_TREES,
      .pack_lanes = pack,
      .sink_alu = order == SINK_TREES,
   };
   bool blending = blend && (blend->enable || blend->colormask != 0xf || blend->rt_srgb ||
                             blend->rt_intensity);
   nir_shader *s;
   unsigned out_at;
   bool discard_zero;

   c.why = why;
   c.kill = -1;
   c.logicop = -1;
   c.why_size = why_size;
   why[0] = 0;
   if (!(c.fs = CALLOC_STRUCT(sgx_fs)))
      return NULL;
   for (unsigned i = 0; i < ARRAY_SIZE(c.input_of_slot); i++)
      c.input_of_slot[i] = c.colour_of_slot[i] = -1;

   for (unsigned i = 0; i < ARRAY_SIZE(c.slot_of_unit); i++)
      c.slot_of_unit[i] = -1;
   c.blend_sa = -1;
   c.scale_sa = -1;
   c.size_sa = -1;
   if (blend)
      c.fs->blend = *blend;
   else
      c.fs->blend.colormask = 0xf;
   /* (discard keeps the tile's colour as the colour: blended again, not
    * kept, M19 -- unless it can be a source of 0 for this blending, M46:
    * lower_discard_to_zero) */
   discard_zero = blending && fs->info.fs.uses_discard && blend_keeps_dst_for_zero(blend) &&
                  discard_shape_ok(fs);
   if (blending && (!fs->info.fs.uses_discard || discard_zero) && !blend->logicop &&
       blend->rt_kind == SGX_RT_UNORM8 && !blend->rt_srgb && !blend->rt_intensity) {
      struct sgx_blend_key folded;

      /* (M46: the colour mask too) */
      if (fold_colormask(blend, &folded) && sop2_plan(&c, &folded)) {
         c.sop2 = true;
         c.fs->sop2 = true;
         blending = false;
         /* (the blend colour packed: placed with the textures' words) */
         if (c.sop2_pre_src || c.sop2_pre_dst || c.sop2_post) {
            c.blend_sa = 0;
            c.fs->blend_packed = true;
         }
      }
   }
   /* a logic op instead of the blending, and the colour mask with it: on
    * the bytes, in output() (nir_lower_blend's are integer operations,
    * which the compiler has not) */
   if (blend && blend->logicop && blend->rt_kind == SGX_RT_UNORM8) {
      c.logicop = blend->logicop - 1;
      blending = false;
   }

   s = nir_shader_clone(NULL, fs);
   /* (M47) the uniforms that only choose, as the draw has them: the choice
    * folded away (translate()'s optimize()) */
   if (blend && blend->nsel)
      NIR_PASS(_, s, nir_shader_intrinsics_pass, inline_selectors, nir_metadata_control_flow,
               (void *)blend);
   /* (M46) a clamp the draw found does nothing: the lookup at the varying,
    * the PDS's (the clamp's arithmetic dead after) */
   if (blend && blend->texclamp_free && lower_texclamp_free(s, blend->texclamp_free)) {
      NIR_PASS(_, s, nir_opt_copy_prop);
      NIR_PASS(_, s, nir_opt_dce);
   }
   /* the flat-shaded colours: the TA's (M37) -- GL's flat shading.  Not
    * other varyings: the linker makes one flat whose value is the same at
    * every vertex (piglit's glsl-sin: a uniform's sine), and the TA's
    * colours are bytes; a varying the same everywhere comes out so smooth */
   nir_foreach_shader_in_variable(var, s) {
      if (var->data.interpolation != INTERP_MODE_FLAT ||
          (var->data.location != VARYING_SLOT_COL0 && var->data.location != VARYING_SLOT_COL1 &&
           var->data.location != VARYING_SLOT_BFC0 && var->data.location != VARYING_SLOT_BFC1))
         continue;
      for (unsigned i = 0; i < glsl_count_attribute_slots(var->type, false); i++)
         if (var->data.location + i < VARYING_SLOT_MAX)
            c.flat[var->data.location + i] = true;
   }
   if (blending)
      NIR_PASS(_, s, nir_lower_fragcolor, 1);
   NIR_PASS(_, s, nir_lower_io, nir_var_shader_in | nir_var_shader_out | nir_var_uniform,
            type_size_vec4, 0);
   if (discard_zero && !lower_discard_to_zero(s)) {
      fail(&c, "a discard as a source of 0 did not take");
      goto out;
   }
   if (blending)
      lower_blend(s, blend);
   /* (M43) an sRGB target: the colour encoded as it goes out, the tile's
    * decoded as blending reads it (nir_lower_blend leaves both to us) */
   if (blend && blend->rt_srgb)
      NIR_PASS(_, s, nir_shader_intrinsics_pass, lower_srgb_target, nir_metadata_control_flow,
               NULL);
   /* (M43) an intensity target keeps R in all four: blending later in the
    * same render reads its alpha as the intensity, as GL has it (the
    * background loads it R R R R too) */
   if (blend && blend->rt_intensity)
      NIR_PASS(_, s, nir_shader_intrinsics_pass, lower_intensity_target,
               nir_metadata_control_flow, NULL);
   {
      /* (rectangle textures: the state tracker scales their coordinates
       * already -- caps.texrect off -- and leaves the dimension Rect) */
      /* (M44) textureGrad as textureLod, offsets as coordinates, sizes at
       * level 0 shifted: all built on textureSize (texture_size()) */
      nir_lower_tex_options tex = {
         .lower_txp = ~0u, .lower_1d = true, .lower_txd = true, .lower_txs_lod = true,
         .lower_txf_offset = true, .lower_offset_filter = lower_every_offset,
      };

      /* the linear sampler reads B G R A: other orders swizzled back --
       * and a view's swizzle on what that gives (M43) */
      for (unsigned u = 0; blend && u < 8; u++) {
         uint8_t base[4];

         if (!((blend->tex_swap | blend->tex_x8 | blend->tex_swz) >> u & 1))
            continue;
         base[0] = blend->tex_swap >> u & 1 ? 2 : 0;
         base[1] = 1;
         base[2] = blend->tex_swap >> u & 1 ? 0 : 2;
         base[3] = blend->tex_x8 >> u & 1 ? PIPE_SWIZZLE_1 : 3;
         tex.swizzle_result |= 1u << u;
         for (unsigned c = 0; c < 4; c++) {
            unsigned v = blend->tex_swz >> u & 1 ? blend->tex_swizzle[u][c] : c;

            tex.swizzles[u][c] = v <= PIPE_SWIZZLE_W ? base[v] : v;
         }
      }
      if (blend)
         tex.lower_srgb = blend->tex_srgb;
      /* shadow samplers: the depth compared in the program (M37: iOS's
       * m07 -- the reference clamped, `tex - ref >= 0`); one not compared
       * by its sampler state (or before a variant says) passes */
      {
         enum compare_func func[8];
         nir_lower_tex_shadow_swizzle swz[8];

         for (unsigned u = 0; u < 8; u++) {
            bool on = blend && (blend->tex_shadow >> u & 1);

            func[u] = on ? blend->shadow_func[u] : COMPARE_FUNC_ALWAYS;
            swz[u] = on ? (nir_lower_tex_shadow_swizzle){
                             blend->depth_swizzle[u][0], blend->depth_swizzle[u][1],
                             blend->depth_swizzle[u][2], blend->depth_swizzle[u][3] } :
                          (nir_lower_tex_shadow_swizzle){
                             PIPE_SWIZZLE_X, PIPE_SWIZZLE_X, PIPE_SWIZZLE_X, PIPE_SWIZZLE_1 };
         }
         NIR_PASS(_, s, nir_lower_tex_shadow, 8, func, swz, true);
      }
      NIR_PASS(_, s, nir_lower_tex, &tex);
   }
   /* the facing bit is set for triangles anticlockwise in the target, row
    * 0 at the top -- gallium's sense (glcull, M19) */
   c.front_when_set = blend && blend->front_ccw;
   NIR_PASS(_, s, nir_shader_intrinsics_pass, lower_front_face, nir_metadata_control_flow, NULL);
   if (!translate(&c, s))
      goto out;
   /* (an F16 program's output is written by now: M46, f16_out_at) */
   out_at = c.f16 ? c.f16_out_at : util_dynarray_num_elements(&c.code, uint64_t);
   if (!c.f16)
      output(&c);
   if (c.failed)
      goto out;
   /* a pixel's registers, primary attributes and temporaries: 65 (an
    * unrolled loop's) hung the GPU; 64 is what the temporaries alone may
    * take */
   unsigned pa = c.f16 ? c.fetch_pa + 2 * c.nfetch : 4 * c.ninputs + c.ncolours + c.nfetch;
   if (align(pa, 4) + c.top > MAX_TEMPS) {
      fail(&c, "%u registers a pixel", align(pa, 4) + c.top);
      goto out;
   }
   c.fs->prog.f16 = c.f16;
   c.fs->prog.in_f32 = c.f16 ? c.in_f32 : 0;
   c.fs->smp_norm = c.f16 ? c.smp_norm : 0;

   c.fs->prog.ncode = util_dynarray_num_elements(&c.code, uint64_t);
   c.fs->prog.code = MALLOC(c.fs->prog.ncode * sizeof(uint64_t));
   if (!c.fs->prog.code) {
      fail(&c, "out of memory");
      goto out;
   }
   memcpy(c.fs->prog.code, util_dynarray_begin(&c.code), c.fs->prog.ncode * sizeof(uint64_t));
   /* A program that samples runs every instruction for the pixels around
    * the triangle too (skipinv, bit 55, clear -- as iOS's dependent reads
    * have it, corpus t01 and t07): the sampler takes its level of detail
    * from the coordinates of the 2x2 block, and a neighbour that skipped
    * the moves into them handed it garbage (gltex linear: point sampling
    * along the diagonal seam).  But not the writes of the output: those
    * pixels' tiles would take them too -- blended twice along each shared
    * edge, in 2x2 blocks (weston's panel, M16). */
   /* And a program that branches the same (iOS's c04_loop_break): the
    * pixels around the triangle skipped the tests of a loop's condition and
    * took its branches on a predicate left from before -- round the loop
    * for ever, now and then (M20). */
   /* (and a program with derivatives: the pixels around the triangle in
    * its 2x2 blocks are what DSX and DSY read, glflow -- M33) */
   /* (the PDS's lookups take theirs from the iterated coordinates: as
    * iOS's t00, the program keeps skipinv) */
   if (c.smp || c.branches || c.derivatives)
      for (unsigned i = 0; i < out_at; i++)
         c.fs->prog.code[i] &= ~(1ull << 55);
   c.fs->prog.ntemps = c.top;
   c.fs->prog.branches = c.branches && c.divergent;
   c.fs->prog.ninputs = c.ninputs + c.ncolours;
   c.fs->prog.ncolours = c.ncolours;
   c.fs->prog.nvaryings = c.ncolours;
   for (unsigned j = 0; j < c.ncolours; j++) {
      c.fs->input_slot[c.ninputs + j] = c.colour_slot[j];
      c.fs->varying_slot[j] = c.colour_slot[j];
      c.fs->prog.iter_src[c.ninputs + j] = j;
   }
   for (unsigned i = 0; i < c.ninputs; i++) {
      if (c.fs->input_slot[i] == VARYING_SLOT_POS) {
         c.fs->prog.iter_src[i] = SGX_ITERATE_POSITION;
         continue;
      }
      c.fs->varying_slot[c.fs->prog.nvaryings] = c.fs->input_slot[i];
      c.fs->prog.iter_src[i] = c.fs->prog.nvaryings++;
   }
   /* the lookups' varyings, those not iterated after the rest */
   for (unsigned k = 0; k < c.nfetch; k++) {
      unsigned v = 0;

      /* (a shifted lookup's a varying of its own, M46) */
      while (v < c.fs->prog.nvaryings &&
             (c.fs->varying_slot[v] != c.fetch_slot[k] ||
              SGX_FIX_SHIFT_OF(c.fs->vary_fix[v]) != SGX_FIX_SHIFT_OF(c.fetch_fix[k])))
         v++;
      if (v == SGX_FRAME_MAX_VARYINGS) {
         fail(&c, "more than %u varyings", SGX_FRAME_MAX_VARYINGS);
         goto out;
      }
      if (v == c.fs->prog.nvaryings)
         c.fs->varying_slot[c.fs->prog.nvaryings++] = c.fetch_slot[k];
      c.fs->prog.fetch_src[k] = v;
      c.fs->prog.fetch_sa[k] = c.sampler_sa + 4 * c.slot_of_unit[c.fetch[k]->texture_index];
      /* (M39) what the vertex side does to the varying, the PDS's kind */
      if (SGX_FIX_DIV(c.fetch_fix[k]))
         c.fs->prog.fetch_proj |= 1u << k;
      if (c.fetch_fix[k]) {
         c.fs->vary_fix[v] = c.fetch_fix[k];
         c.fs->vary_unit[v] = c.fetch[k]->texture_index;
      }
   }
   c.fs->prog.nfetch = c.nfetch;
   c.fs->nuniforms = c.sa_uniforms;
   c.fs->prog.nubuf = c.ubuf ? c.uwords : 0;
   c.fs->prog.ubuf_sa = c.ubuf_sa;
   c.fs->prog.ubo_mask = c.ubo_mask;
   for (unsigned k = 0; k < SGX_FRAME_MAX_UBOS; k++)
      c.fs->prog.ubo_sa[k] = c.ubo_mask >> k & 1 ? c.ubo_sa[k] : 0;
   c.fs->nsamplers = c.nsamplers;
   c.fs->sampler_sa = c.sampler_sa;
   c.fs->prog.nsa = fs_sa_end(&c);
   /* (M46) the constant pool after them */
   if (c.nkconst) {
      c.fs->prog.nsa = c.kconst_sa + 2 * c.nkconst;
      c.fs->kconst_sa = c.kconst_sa;
      c.fs->nkconst = c.nkconst;
      memcpy(c.fs->kconst, c.kconst, 2 * c.nkconst * sizeof(uint32_t));
      c.fs->nderived = c.nderived;
      memcpy(c.fs->derived, c.derived, c.nderived * sizeof(c.derived[0]));
   }
   c.fs->blend_sa = c.blend_sa;
   c.fs->scale_sa = c.scale_sa;
   c.fs->size_sa = c.size_sa;

out:
   util_dynarray_fini(&c.code);
   free(c.loc);
   free(c.owned);
   free(c.last_use);
   free(c.def_at);
   free(c.vs_out);
   util_dynarray_fini(&c.loops);
   util_dynarray_fini(&c.ispans);
   free(c.vgroups);
   free(c.group_of);
   free(c.premade);
   if (c.range)
      _mesa_hash_table_destroy(c.range, NULL);
   ralloc_free(s);
   if (c.failed) {
      sgx_fs_destroy(c.fs);
      return NULL;
   }
   return c.fs;
}

unsigned
sgx_vs_attr_count(const nir_shader *vs, bool *instance_id)
{
   unsigned n = 0;

   *instance_id = BITSET_TEST(vs->info.system_values_read, SYSTEM_VALUE_INSTANCE_ID);

   nir_foreach_shader_in_variable(var, vs)
      n = MAX2(n, var->data.driver_location + glsl_count_attribute_slots(var->type, true));
   return MIN2(n, SGX_VS_MAX_ATTRIBS);
}

static struct sgx_vs *
compile_vs(const nir_shader *vs, const unsigned *varying_slot, unsigned nvaryings,
           const uint8_t *attr, const uint8_t *fix, char *why, unsigned why_size,
           bool keep_order)
{
   struct comp c = { .keep_order = keep_order };
   bool instance_id;
   unsigned out_at, nattr = sgx_vs_attr_count(vs, &instance_id);
   nir_shader *s;

   c.why = why;
   c.kill = -1;
   c.logicop = -1;
   c.why_size = why_size;
   why[0] = 0;
   if (nvaryings > SGX_FRAME_MAX_VARYINGS || !(c.vs = CALLOC_STRUCT(sgx_vs)))
      return NULL;
   for (unsigned i = 0; i < ARRAY_SIZE(c.slot_of_unit); i++)
      c.slot_of_unit[i] = -1;
   c.blend_sa = -1;
   c.scale_sa = -1;
   c.size_sa = -1;
   c.varying_slot = varying_slot;
   c.nvaryings = nvaryings;
   memcpy(c.vs->varying_slot, varying_slot, nvaryings * sizeof(*varying_slot));
   c.vs->nvaryings = nvaryings;
   if (fix)
      memcpy(c.vs->vary_fix, fix, nvaryings);
   c.vary_fix = c.vs->vary_fix;
   c.instance_attr = instance_id ? nattr : SGX_VS_MAX_ATTRIBS;
   if (instance_id && nattr < SGX_VS_MAX_ATTRIBS)
      nattr++;
   /* (past what the shader declares: constants, never read) */
   for (unsigned a = 0; a < SGX_VS_MAX_ATTRIBS; a++)
      c.vs->attr[a] = a < nattr ? attr[a] : SGX_ATTR(SGX_ATTR_CONST, 4);
   memset(c.vs->attr_sa, 0xff, sizeof(c.vs->attr_sa));
   c.attr = c.vs->attr;

   s = nir_shader_clone(NULL, vs);
   NIR_PASS(_, s, nir_lower_io, nir_var_shader_in | nir_var_shader_out | nir_var_uniform,
            type_size_vec4, 0);
   if (sgx_debug("vsnir"))
      nir_print_shader(s, stderr);
   if (!translate(&c, s))
      goto out;
   /* the draw's four words for the position, after the uniforms, then two
    * for each varying it scales (M39) */
   c.nuniforms = align(c.nuniforms, 2);
   c.vs->clip_sa = c.nuniforms;
   c.nuniforms += 4;
   c.vs->fix_sa = c.nuniforms;
   for (unsigned k = 0; k < nvaryings; k++)
      c.nuniforms += c.vary_fix[k] & SGX_FIX_SCALE ? 2 : 0;
   if (c.nuniforms > 128) {
      fail(&c, "uniforms past word 128");
      goto out;
   }
   out_at = util_dynarray_num_elements(&c.code, uint64_t);
   vertex_output(&c);
   if (c.failed)
      goto out;
   /* branches: skipinv clear but on the vertex's output, as a pixel
    * program's (M20, M22) */
   if (c.branches)
      for (unsigned i = 0; i < out_at; i++)
         *util_dynarray_element(&c.code, uint64_t, i) &= ~(1ull << 55);

   c.vs->ncode = util_dynarray_num_elements(&c.code, uint64_t);
   c.vs->code = MALLOC(c.vs->ncode * sizeof(uint64_t));
   if (!c.vs->code) {
      fail(&c, "out of memory");
      goto out;
   }
   memcpy(c.vs->code, util_dynarray_begin(&c.code), c.vs->ncode * sizeof(uint64_t));
   /* a vertex's registers, attributes and temporaries (pa): a pixel's
    * bound (M20) */
   if (4 * MAX2(c.nattrs, 1) + c.top > 64) {
      fail(&c, "%u registers a vertex", 4 * MAX2(c.nattrs, 1) + c.top);
      goto out;
   }
   c.vs->ntemps = c.top;
   c.vs->branches = c.branches;
   c.vs->nattrs = MAX2(c.nattrs, 1);
   c.vs->nuniforms = c.nuniforms;
   c.vs->nubuf = c.ubuf ? c.uwords : 0;
   c.vs->ubuf_sa = c.ubuf_sa;
   c.vs->ubo_mask = c.ubo_mask;
   for (unsigned k = 0; k < SGX_FRAME_MAX_UBOS; k++)
      c.vs->ubo_sa[k] = c.ubo_mask >> k & 1 ? c.ubo_sa[k] : 0;

out:
   util_dynarray_fini(&c.code);
   free(c.loc);
   free(c.owned);
   free(c.last_use);
   free(c.def_at);
   free(c.vs_out);
   util_dynarray_fini(&c.loops);
   util_dynarray_fini(&c.ispans);
   free(c.vgroups);
   free(c.group_of);
   free(c.premade);
   if (c.range)
      _mesa_hash_table_destroy(c.range, NULL);
   ralloc_free(s);
   if (c.failed) {
      sgx_vs_destroy(c.vs);
      return NULL;
   }
   return c.vs;
}

void
sgx_vs_destroy(struct sgx_vs *vs)
{
   if (!vs)
      return;
   FREE(vs->code);
   FREE(vs);
}

void
sgx_fs_destroy(struct sgx_fs *fs)
{
   if (!fs)
      return;
   FREE(fs->prog.code);
   FREE(fs);
}

/* Short of registers, the shader compiled again in NIR's own order: values
 * made just before their use keep fewer alive as a rule, not always
 * (dEQP's tmp_array.vec3_dynamic_write_dynamic_read_fragment came to 67
 * registers a pixel with them, 64 without -- M36) */
static bool
short_of_registers(const char *why)
{
   return strstr(why, "registers a pixel") || strstr(why, "temporaries hold");
}

struct sgx_fs *
sgx_compile_fs(const nir_shader *fs, const struct sgx_blend_key *blend, char *why,
               unsigned why_size)
{
   struct sgx_fs *f = compile_fs(fs, blend, why, why_size, MOVE_ALU, true);

   if (!f && short_of_registers(why))
      f = compile_fs(fs, blend, why, why_size, MOVE_FETCHES, true);
   if (!f && short_of_registers(why))
      f = compile_fs(fs, blend, why, why_size, ORIGINAL, true);
   if (!f && short_of_registers(why))
      f = compile_fs(fs, blend, why, why_size, SINK_TREES, true);
   /* Lane copies or fragmentation can still favour the old allocation. */
   if (!f && short_of_registers(why))
      f = compile_fs(fs, blend, why, why_size, MOVE_ALU, false);
   if (!f && short_of_registers(why))
      f = compile_fs(fs, blend, why, why_size, ORIGINAL, false);
   return f;
}

struct sgx_vs *
sgx_compile_vs(const nir_shader *vs, const unsigned *varying_slot, unsigned nvaryings,
               const uint8_t *attr, const uint8_t *fix, char *why, unsigned why_size)
{
   struct sgx_vs *v = compile_vs(vs, varying_slot, nvaryings, attr, fix, why, why_size, false);

   if (!v && short_of_registers(why))
      v = compile_vs(vs, varying_slot, nvaryings, attr, fix, why, why_size, true);
   return v;
}
