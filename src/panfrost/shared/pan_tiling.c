/*
 * Copyright (c) 2011-2013 Luc Verhaegen <libv@skynet.be>
 * Copyright (c) 2018 Alyssa Rosenzweig
 * Copyright (c) 2018 Vasily Khoruzhick <anarsoul@gmail.com>
 * Copyright (c) 2019 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 */

#include "pan_tiling.h"
#include <math.h>
#include <stdbool.h>
#include <string.h>
#include "util/detect_arch.h"
#include "util/macros.h"
#include "util/ralloc.h"

#if DETECT_ARCH_AARCH64
#include <arm_neon.h>
#endif

/*
 * This file implements software encode/decode of u-interleaved textures.
 * See docs/drivers/panfrost.rst for details on the format.
 *
 * The tricky bit is ordering along the space-filling curve:
 *
 *    | y3 | (x3 ^ y3) | y2 | (y2 ^ x2) | y1 | (y1 ^ x1) | y0 | (y0 ^ x0) |
 *
 * While interleaving bits is trivial in hardware, it is nontrivial in software.
 * The trick is to divide the pattern up:
 *
 *    | y3 | y3 | y2 | y2 | y1 | y1 | y0 | y0 |
 *  ^ |  0 | x3 |  0 | x2 |  0 | x1 |  0 | x0 |
 *
 * That is, duplicate the bits of the Y and space out the bits of the X. The top
 * line is a function only of Y, so it can be calculated once per row and stored
 * in a register. The bottom line is simply X with the bits spaced out. Spacing
 * out the X is easy enough with a LUT, or by subtracting+ANDing the mask
 * pattern (abusing carry bits).
 *
 */

/*
 * Given the lower 4-bits of the Y coordinate, we would like to
 * duplicate every bit over. So instead of 0b1010, we would like
 * 0b11001100. The idea is that for the bits in the solely Y place, we
 * get a Y place, and the bits in the XOR place *also* get a Y.
 */
/* clang-format off */
const uint32_t bit_duplication[16] = {
   0b00000000,
   0b00000011,
   0b00001100,
   0b00001111,
   0b00110000,
   0b00110011,
   0b00111100,
   0b00111111,
   0b11000000,
   0b11000011,
   0b11001100,
   0b11001111,
   0b11110000,
   0b11110011,
   0b11111100,
   0b11111111,
};
/* clang-format on */

/*
 * Space the bits out of a 4-bit nibble
 */
/* clang-format off */
const unsigned space_4[16] = {
   0b0000000,
   0b0000001,
   0b0000100,
   0b0000101,
   0b0010000,
   0b0010001,
   0b0010100,
   0b0010101,
   0b1000000,
   0b1000001,
   0b1000100,
   0b1000101,
   0b1010000,
   0b1010001,
   0b1010100,
   0b1010101
};
/* clang-format on */

/* The scheme uses 16x16 tiles */

#define TILE_WIDTH      16
#define TILE_HEIGHT     16
#define PIXELS_PER_TILE (TILE_WIDTH * TILE_HEIGHT)

enum pan_interleave_zs
pan_get_interleave_zs(enum pipe_format format, bool depth, bool stencil)
{
   if (format == PIPE_FORMAT_Z24_UNORM_S8_UINT) {
      if (depth && stencil) {
         return PAN_INTERLEAVE_NONE;
      } else if (depth && !stencil) {
         return PAN_INTERLEAVE_DEPTH;
      } else if (!depth && stencil) {
         return PAN_INTERLEAVE_STENCIL;
      } else if (!depth && !stencil) {
         UNREACHABLE("at least one aspect must be specified");
      }
   }
   return PAN_INTERLEAVE_NONE;
}

/* Optimized routine to tile an aligned (w & 0xF == 0) texture. Explanation:
 *
 * dest_start precomputes the offset to the beginning of the first horizontal
 * tile we're writing to, knowing that x is 16-aligned. Tiles themselves are
 * stored linearly, so we get the X tile number by shifting and then multiply
 * by the bytes per tile .
 *
 * We iterate across the pixels we're trying to store in source-order. For each
 * row in the destination image, we figure out which row of 16x16 block we're
 * in, by slicing off the lower 4-bits (block_y).
 *
 * dest then precomputes the location of the top-left corner of the block the
 * row starts in. In pixel coordinates (where the origin is the top-left),
 * (block_y, 0) is the top-left corner of the leftmost tile in this row.  While
 * pixels are reordered within a block, the blocks themselves are stored
 * linearly, so multiplying block_y by the pixel stride of the destination
 * image equals the byte offset of that top-left corner of the block this row
 * is in.
 *
 * On the other hand, the source is linear so we compute the locations of the
 * start and end of the row in the source by a simple linear addressing.
 *
 * For indexing within the tile, we need to XOR with the [y3 y3 y2 y2 y1 y1 y0
 * y0] value. Since this is constant across a row, we look it up per-row and
 * store in expanded_y.
 *
 * Finally, we iterate each row in source order. In the outer loop, we iterate
 * each 16 pixel tile. Within each tile, we iterate the 16 pixels (this should
 * be unrolled), calculating the index within the tile and writing.
 */

#if DETECT_ARCH_AARCH64
/*
 * AArch64 NEON fast paths for aligned 16x16 U-interleaved tiles.
 * Each 4x4 subtile at (tx*4, ty*4) maps to 16 contiguous elements at offset
 * (bit_duplication[ty << 2] ^ space_4[tx << 2]) within the 16x16 tile, turning
 * scalar pixel-by-pixel scatter/gather into sequential cacheline bursts.
 */
static const uint8_t subtile_off_4x4[4][4] = {
   {0, 16, 64, 80},
   {48, 32, 112, 96},
   {192, 208, 128, 144},
   {240, 224, 176, 160},
};

static void
pan_neon_tile_32bpp(uint8_t *dst, uint8_t *src, uint16_t sx, uint16_t sy,
                    uint16_t w, uint16_t h, uint32_t dst_stride,
                    uint32_t src_stride, bool is_store)
{
   uint8_t *tile_row = dst + ((sy >> 4) * dst_stride) + ((sx >> 4) * 1024u);

   for (unsigned y = 0; y < h; y += 16, tile_row += dst_stride) {
      uint8_t *tile = tile_row;
      for (unsigned x = 0; x < w; x += 16, tile += 1024u) {
         for (unsigned ty = 0; ty < 4; ty++) {
            uint8_t *l0 = src + (y + ty * 4 + 0) * src_stride + x * 4;
            uint8_t *l1 = l0 + src_stride;
            uint8_t *l2 = l1 + src_stride;
            uint8_t *l3 = l2 + src_stride;

            for (unsigned tx = 0; tx < 4; tx++) {
               uint32_t *t = (uint32_t *)(tile + (unsigned)subtile_off_4x4[ty][tx] * 4u);
               uint32_t *p0 = (uint32_t *)(l0 + tx * 16u);
               uint32_t *p1 = (uint32_t *)(l1 + tx * 16u);
               uint32_t *p2 = (uint32_t *)(l2 + tx * 16u);
               uint32_t *p3 = (uint32_t *)(l3 + tx * 16u);

               if (is_store) {
                  uint32x4_t r0 = vld1q_u32(p0);
                  uint32x4_t r1 = vrev64q_u32(vld1q_u32(p1));
                  uint32x4_t r2 = vld1q_u32(p2);
                  uint32x4_t r3 = vrev64q_u32(vld1q_u32(p3));
                  vst1q_u32(t + 0, vcombine_u32(vget_low_u32(r0), vget_low_u32(r1)));
                  vst1q_u32(t + 4, vcombine_u32(vget_high_u32(r0), vget_high_u32(r1)));
                  vst1q_u32(t + 8, vcombine_u32(vget_high_u32(r2), vget_high_u32(r3)));
                  vst1q_u32(t + 12, vcombine_u32(vget_low_u32(r2), vget_low_u32(r3)));
               } else {
                  uint32x4_t q0 = vld1q_u32(t + 0);
                  uint32x4_t q1 = vld1q_u32(t + 4);
                  uint32x4_t q2 = vld1q_u32(t + 8);
                  uint32x4_t q3 = vld1q_u32(t + 12);
                  vst1q_u32(p0, vcombine_u32(vget_low_u32(q0), vget_low_u32(q1)));
                  vst1q_u32(p1, vrev64q_u32(vcombine_u32(vget_high_u32(q0), vget_high_u32(q1))));
                  vst1q_u32(p2, vcombine_u32(vget_low_u32(q3), vget_low_u32(q2)));
                  vst1q_u32(p3, vrev64q_u32(vcombine_u32(vget_high_u32(q3), vget_high_u32(q2))));
               }
            }
         }
      }
   }
}

static void
pan_neon_tile_16bpp(uint8_t *dst, uint8_t *src, uint16_t sx, uint16_t sy,
                    uint16_t w, uint16_t h, uint32_t dst_stride,
                    uint32_t src_stride, bool is_store)
{
   uint8_t *tile_row = dst + ((sy >> 4) * dst_stride) + ((sx >> 4) * 512u);

   for (unsigned y = 0; y < h; y += 16, tile_row += dst_stride) {
      uint8_t *tile = tile_row;
      for (unsigned x = 0; x < w; x += 16, tile += 512u) {
         for (unsigned ty = 0; ty < 4; ty++) {
            uint8_t *l0 = src + (y + ty * 4 + 0) * src_stride + x * 2;
            uint8_t *l1 = l0 + src_stride;
            uint8_t *l2 = l1 + src_stride;
            uint8_t *l3 = l2 + src_stride;

            for (unsigned tx = 0; tx < 4; tx++) {
               uint32_t *t = (uint32_t *)(tile + (unsigned)subtile_off_4x4[ty][tx] * 2u);
               uint16_t *p0 = (uint16_t *)(l0 + tx * 8u);
               uint16_t *p1 = (uint16_t *)(l1 + tx * 8u);
               uint16_t *p2 = (uint16_t *)(l2 + tx * 8u);
               uint16_t *p3 = (uint16_t *)(l3 + tx * 8u);

               if (is_store) {
                  uint32x2_t r0 = vreinterpret_u32_u16(vld1_u16(p0));
                  uint32x2_t r1 = vreinterpret_u32_u16(vrev32_u16(vld1_u16(p1)));
                  uint32x2_t r2 = vreinterpret_u32_u16(vld1_u16(p2));
                  uint32x2_t r3 = vreinterpret_u32_u16(vrev32_u16(vld1_u16(p3)));
                  uint32x2x2_t z01 = vzip_u32(r0, r1);
                  uint32x2x2_t z23 = vzip_u32(r2, r3);
                  vst1q_u32(t + 0, vcombine_u32(z01.val[0], z01.val[1]));
                  vst1q_u32(t + 4, vcombine_u32(z23.val[1], z23.val[0]));
               } else {
                  uint32x4_t q01 = vld1q_u32(t + 0);
                  uint32x4_t q23 = vld1q_u32(t + 4);
                  uint32x2x2_t u01 = vuzp_u32(vget_low_u32(q01), vget_high_u32(q01));
                  uint32x2x2_t u23 = vuzp_u32(vget_high_u32(q23), vget_low_u32(q23));
                  vst1_u16(p0, vreinterpret_u16_u32(u01.val[0]));
                  vst1_u16(p1, vrev32_u16(vreinterpret_u16_u32(u01.val[1])));
                  vst1_u16(p2, vreinterpret_u16_u32(u23.val[0]));
                  vst1_u16(p3, vrev32_u16(vreinterpret_u16_u32(u23.val[1])));
               }
            }
         }
      }
   }
}

static void
pan_neon_tile_8bpp(uint8_t *dst, uint8_t *src, uint16_t sx, uint16_t sy,
                   uint16_t w, uint16_t h, uint32_t dst_stride,
                   uint32_t src_stride, bool is_store)
{
   static const uint8_t idx_store_arr[16] = {
      0, 1, 5, 4, 2, 3, 7, 6, 10, 11, 15, 14, 8, 9, 13, 12,
   };
   static const uint8_t idx_load_arr[16] = {
      0, 1, 4, 5, 3, 2, 7, 6, 12, 13, 8, 9, 15, 14, 11, 10,
   };
   const uint8x16_t idx = vld1q_u8(is_store ? idx_store_arr : idx_load_arr);
   uint8_t *tile_row = dst + ((sy >> 4) * dst_stride) + ((sx >> 4) * 256u);

   for (unsigned y = 0; y < h; y += 16, tile_row += dst_stride) {
      uint8_t *tile = tile_row;
      for (unsigned x = 0; x < w; x += 16, tile += 256u) {
         for (unsigned ty = 0; ty < 4; ty++) {
            uint8_t *l0 = src + (y + ty * 4 + 0) * src_stride + x;
            uint8_t *l1 = l0 + src_stride;
            uint8_t *l2 = l1 + src_stride;
            uint8_t *l3 = l2 + src_stride;

            for (unsigned tx = 0; tx < 4; tx++) {
               uint8_t *t = tile + subtile_off_4x4[ty][tx];
               uint8_t *p0 = l0 + tx * 4u;
               uint8_t *p1 = l1 + tx * 4u;
               uint8_t *p2 = l2 + tx * 4u;
               uint8_t *p3 = l3 + tx * 4u;

               if (is_store) {
                  uint32_t w0, w1, w2, w3;
                  memcpy(&w0, p0, 4);
                  memcpy(&w1, p1, 4);
                  memcpy(&w2, p2, 4);
                  memcpy(&w3, p3, 4);
                  uint32x4_t v = {w0, w1, w2, w3};
                  vst1q_u8(t, vqtbl1q_u8(vreinterpretq_u8_u32(v), idx));
               } else {
                  uint32x4_t v = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(t), idx));
                  uint32_t w0 = vgetq_lane_u32(v, 0);
                  uint32_t w1 = vgetq_lane_u32(v, 1);
                  uint32_t w2 = vgetq_lane_u32(v, 2);
                  uint32_t w3 = vgetq_lane_u32(v, 3);
                  memcpy(p0, &w0, 4);
                  memcpy(p1, &w1, 4);
                  memcpy(p2, &w2, 4);
                  memcpy(p3, &w3, 4);
               }
            }
         }
      }
   }
}

static void
pan_neon_tile_64bpp(uint8_t *dst, uint8_t *src, uint16_t sx, uint16_t sy,
                    uint16_t w, uint16_t h, uint32_t dst_stride,
                    uint32_t src_stride, bool is_store)
{
   uint8_t *tile_row = dst + ((sy >> 4) * dst_stride) + ((sx >> 4) * 2048u);

   for (unsigned y = 0; y < h; y += 16, tile_row += dst_stride) {
      uint8_t *tile = tile_row;
      for (unsigned x = 0; x < w; x += 16, tile += 2048u) {
         for (unsigned ty = 0; ty < 4; ty++) {
            uint8_t *l0 = src + (y + ty * 4 + 0) * src_stride + x * 8;
            uint8_t *l1 = l0 + src_stride;
            uint8_t *l2 = l1 + src_stride;
            uint8_t *l3 = l2 + src_stride;

            for (unsigned tx = 0; tx < 4; tx++) {
               uint64_t *t = (uint64_t *)(tile + (unsigned)subtile_off_4x4[ty][tx] * 8u);
               uint64_t *p0 = (uint64_t *)(l0 + tx * 32u);
               uint64_t *p1 = (uint64_t *)(l1 + tx * 32u);
               uint64_t *p2 = (uint64_t *)(l2 + tx * 32u);
               uint64_t *p3 = (uint64_t *)(l3 + tx * 32u);

               if (is_store) {
                  uint64x2_t a0 = vld1q_u64(p0 + 0), b0 = vld1q_u64(p0 + 2);
                  uint64x2_t a1 = vld1q_u64(p1 + 0), b1 = vld1q_u64(p1 + 2);
                  uint64x2_t a2 = vld1q_u64(p2 + 0), b2 = vld1q_u64(p2 + 2);
                  uint64x2_t a3 = vld1q_u64(p3 + 0), b3 = vld1q_u64(p3 + 2);
                  vst1q_u64(t + 0, a0);
                  vst1q_u64(t + 2, vextq_u64(a1, a1, 1));
                  vst1q_u64(t + 4, b0);
                  vst1q_u64(t + 6, vextq_u64(b1, b1, 1));
                  vst1q_u64(t + 8, b2);
                  vst1q_u64(t + 10, vextq_u64(b3, b3, 1));
                  vst1q_u64(t + 12, a2);
                  vst1q_u64(t + 14, vextq_u64(a3, a3, 1));
               } else {
                  uint64x2_t q0 = vld1q_u64(t + 0), q1 = vld1q_u64(t + 2);
                  uint64x2_t q2 = vld1q_u64(t + 4), q3 = vld1q_u64(t + 6);
                  uint64x2_t q4 = vld1q_u64(t + 8), q5 = vld1q_u64(t + 10);
                  uint64x2_t q6 = vld1q_u64(t + 12), q7 = vld1q_u64(t + 14);
                  vst1q_u64(p0 + 0, q0);
                  vst1q_u64(p0 + 2, q2);
                  vst1q_u64(p1 + 0, vextq_u64(q1, q1, 1));
                  vst1q_u64(p1 + 2, vextq_u64(q3, q3, 1));
                  vst1q_u64(p2 + 0, q6);
                  vst1q_u64(p2 + 2, q4);
                  vst1q_u64(p3 + 0, vextq_u64(q7, q7, 1));
                  vst1q_u64(p3 + 2, vextq_u64(q5, q5, 1));
               }
            }
         }
      }
   }
}
#endif /* DETECT_ARCH_AARCH64 */

static ALWAYS_INLINE void
pan_access_tiled_image_aligned(
   void *dst, void *src,
   unsigned dst_pixel_size, unsigned src_pixel_size,
   unsigned shift,
   uint16_t sx, uint16_t sy,
   uint16_t w, uint16_t h,
   uint32_t dst_stride, uint32_t src_stride,
   enum pan_interleave_zs interleave,
   bool is_store)
{
#if DETECT_ARCH_AARCH64
   if (interleave == PAN_INTERLEAVE_NONE && dst_pixel_size == src_pixel_size) {
      if (dst_pixel_size == 4) {
         pan_neon_tile_32bpp(dst, src, sx, sy, w, h, dst_stride, src_stride, is_store);
         return;
      } else if (dst_pixel_size == 2) {
         pan_neon_tile_16bpp(dst, src, sx, sy, w, h, dst_stride, src_stride, is_store);
         return;
      } else if (dst_pixel_size == 1) {
         pan_neon_tile_8bpp(dst, src, sx, sy, w, h, dst_stride, src_stride, is_store);
         return;
      } else if (dst_pixel_size == 8) {
         pan_neon_tile_64bpp(dst, src, sx, sy, w, h, dst_stride, src_stride, is_store);
         return;
      }
   }
#endif
   uint8_t *dest_start = dst + ((sx >> 4) * PIXELS_PER_TILE * dst_pixel_size);
   for (int y = sy, src_y = 0; src_y < h; ++y, ++src_y) {
      uint8_t *dest = (uint8_t *)(dest_start + ((y >> 4) * dst_stride));
      void *source = src + (src_y * src_stride);
      void *source_end = source + w * src_pixel_size;
      unsigned expanded_y = bit_duplication[y & 0xF] << shift;
      for (; source < source_end; dest += (PIXELS_PER_TILE << shift)) {
         for (uint8_t i = 0; i < 16; ++i) {
            unsigned index = expanded_y ^ (space_4[i] << shift);
            pan_access_image_pixel(dest + index, source, dst_pixel_size,
                                   interleave, is_store);
            source += src_pixel_size;
         }
      }
   }
}

static ALWAYS_INLINE void
pan_access_tiled_image_unaligned(
   void *dst, void *src,
   unsigned dst_pixel_size, unsigned src_pixel_size,
   unsigned tile_shift,
   uint16_t sx, uint16_t sy,
   uint16_t w, uint16_t h,
   uint32_t dst_stride, uint32_t src_stride,
   enum pan_interleave_zs interleave,
   bool is_store)
{
   const unsigned mask = (1 << tile_shift) - 1;
   for (int y = sy, src_y = 0; src_y < h; ++y, ++src_y) {
      unsigned block_start_s = (y >> tile_shift) * dst_stride;
      unsigned source_start = src_y * src_stride;
      unsigned expanded_y = bit_duplication[y & mask];

      for (int x = sx, src_x = 0; src_x < w; ++x, ++src_x) {
         unsigned block_x_s = (x >> tile_shift) * (1 << (tile_shift * 2));
         unsigned index = expanded_y ^ space_4[x & mask];
         uint8_t *source = src + source_start + src_pixel_size * src_x;
         uint8_t *dest =
            dst + block_start_s + dst_pixel_size * (block_x_s + index);
         pan_access_image_pixel(dest, source, dst_pixel_size, interleave,
                                is_store);
      }
   }
}

#define TILED_UNALIGNED_VARIANT(dst_bpp, src_bpp, interleave, store, shift)    \
   pan_access_tiled_image_unaligned(dst, src, (dst_bpp) / 8, (src_bpp) / 8,    \
                                    shift, sx, sy, w, h,                       \
                                    dst_stride, src_stride, interleave, store)

/* We have a separate call for each configuration, to ensure that the inlined
 * function is specialized */
#define TILED_UNALIGNED_VARIANTS(store, shift)                                 \
   {                                                                           \
      if (bpp == 8)                                                            \
         TILED_UNALIGNED_VARIANT(8, 8, PAN_INTERLEAVE_NONE, store, shift);     \
      else if (bpp == 16)                                                      \
         TILED_UNALIGNED_VARIANT(16, 16, PAN_INTERLEAVE_NONE, store, shift);   \
      else if (bpp == 24)                                                      \
         TILED_UNALIGNED_VARIANT(24, 24, PAN_INTERLEAVE_NONE, store, shift);   \
      else if (bpp == 32 && interleave == PAN_INTERLEAVE_NONE)                 \
         TILED_UNALIGNED_VARIANT(32, 32, PAN_INTERLEAVE_NONE, store, shift);   \
      else if (bpp == 32 && interleave == PAN_INTERLEAVE_DEPTH)                \
         TILED_UNALIGNED_VARIANT(32, 32, PAN_INTERLEAVE_DEPTH, store, shift);  \
      else if (bpp == 32 && interleave == PAN_INTERLEAVE_STENCIL)              \
         TILED_UNALIGNED_VARIANT(32, 8, PAN_INTERLEAVE_STENCIL, store, shift); \
      else if (bpp == 48)                                                      \
         TILED_UNALIGNED_VARIANT(48, 48, PAN_INTERLEAVE_NONE, store, shift);   \
      else if (bpp == 64)                                                      \
         TILED_UNALIGNED_VARIANT(64, 64, PAN_INTERLEAVE_NONE, store, shift);   \
      else if (bpp == 96)                                                      \
         TILED_UNALIGNED_VARIANT(96, 96, PAN_INTERLEAVE_NONE, store, shift);   \
      else if (bpp == 128)                                                     \
         TILED_UNALIGNED_VARIANT(128, 128, PAN_INTERLEAVE_NONE, store, shift); \
   }

/*
 * Perform a generic access to a tiled image with a given format. This works
 * even for block-compressed images on entire blocks at a time. sx/sy/w/h are
 * specified in pixels, not blocks, but our internal routines work in blocks,
 * so we divide here. Alignment is assumed.
 */
static void
pan_access_tiled_image_generic(void *dst, void *src, unsigned sx, unsigned sy,
                               unsigned w, unsigned h, uint32_t dst_stride,
                               uint32_t src_stride,
                               const struct util_format_description *desc,
                               enum pan_interleave_zs interleave,
                               bool _is_store)
{
   unsigned bpp = desc->block.bits;

   /* Convert units */
   sx /= desc->block.width;
   sy /= desc->block.height;
   w = DIV_ROUND_UP(w, desc->block.width);
   h = DIV_ROUND_UP(h, desc->block.height);

   if (desc->block.width > 1) {
      if (_is_store)
         TILED_UNALIGNED_VARIANTS(true, 2)
      else
         TILED_UNALIGNED_VARIANTS(false, 2)
   } else {
      if (_is_store)
         TILED_UNALIGNED_VARIANTS(true, 4)
      else
         TILED_UNALIGNED_VARIANTS(false, 4)
   }
}

#define TILED_ALIGNED_VARIANT(interleave, store, dst_bpp, src_bpp, shift)      \
   pan_access_tiled_image_aligned(dst, src, (dst_bpp) / 8, (src_bpp) / 8,      \
                                  shift, sx, sy, w, h,                         \
                                  dst_stride, src_stride, interleave, store)

#define TILED_ALIGNED_VARIANTS(store)                                          \
   {                                                                           \
      if (bpp == 8)                                                            \
         TILED_ALIGNED_VARIANT(PAN_INTERLEAVE_NONE, store, 8, 8, 0);           \
      else if (bpp == 16)                                                      \
         TILED_ALIGNED_VARIANT(PAN_INTERLEAVE_NONE, store, 16, 16, 1);         \
      else if (bpp == 32 && interleave == PAN_INTERLEAVE_NONE)                 \
         TILED_ALIGNED_VARIANT(PAN_INTERLEAVE_NONE, store, 32, 32, 2);         \
      else if (bpp == 32 && interleave == PAN_INTERLEAVE_DEPTH)                \
         TILED_ALIGNED_VARIANT(PAN_INTERLEAVE_DEPTH, store, 32, 32, 2);        \
      else if (bpp == 32 && interleave == PAN_INTERLEAVE_STENCIL)              \
         TILED_ALIGNED_VARIANT(PAN_INTERLEAVE_STENCIL, store, 32, 8, 2);       \
      else if (bpp == 64)                                                      \
         TILED_ALIGNED_VARIANT(PAN_INTERLEAVE_NONE, store, 64, 64, 3);         \
      else if (bpp == 128)                                                     \
         TILED_ALIGNED_VARIANT(PAN_INTERLEAVE_NONE, store, 128, 128, 4);       \
   }

/* Optimized variant of pan_access_tiled_image_generic except that requires
 * sx/sy/w/h to be tile-aligned, and bpp to be a power of two */
static void
pan_access_tiled_image_generic_aligned(
   void *dst, void *src, unsigned sx, unsigned sy, unsigned w, unsigned h,
   uint32_t dst_stride, uint32_t src_stride,
   const struct util_format_description *desc,
   enum pan_interleave_zs interleave, bool is_store)
{
   unsigned bpp = desc->block.bits;

   assert(sx % TILE_WIDTH == 0);
   assert(sy % TILE_HEIGHT == 0);
   assert(w % TILE_WIDTH == 0);
   assert(h % TILE_HEIGHT == 0);
   assert(util_is_power_of_two_nonzero(bpp));

   if (is_store)
      TILED_ALIGNED_VARIANTS(true)
   else
      TILED_ALIGNED_VARIANTS(false)
}


#define OFFSET(src, _x, _y)                                                    \
   (void *)((uint8_t *)src + ((_y)-orig_y) * src_stride +                      \
            (((_x)-orig_x) * (bpp / 8)))

static ALWAYS_INLINE void
pan_access_tiled_image(void *dst, void *src, unsigned x, unsigned y, unsigned w,
                       unsigned h, uint32_t dst_stride, uint32_t src_stride,
                       enum pipe_format format,
                       enum pan_interleave_zs interleave, bool is_store)
{
   if (interleave != PAN_INTERLEAVE_NONE)
      assert(format == PIPE_FORMAT_Z24_UNORM_S8_UINT);

   const struct util_format_description *desc = util_format_description(format);
   unsigned bpp = desc->block.bits;

   /* Our optimized routines cannot handle unaligned blocks (without depending
    * on platform-specific behaviour), and there is no good reason to do so. If
    * these assertions fail, there is either a driver bug or a non-portable unit
    * test.
    */
   assert((dst_stride % (bpp / 8)) == 0 && "unaligned destination stride");
   assert((src_stride % (bpp / 8)) == 0 && "unaligned source stride");

   if (desc->block.width > 1 ||
       !util_is_power_of_two_nonzero(desc->block.bits)) {
      pan_access_tiled_image_generic(dst, (void *)src, x, y, w, h, dst_stride,
                                     src_stride, desc, interleave, is_store);

      return;
   }

   unsigned first_full_tile_x = DIV_ROUND_UP(x, TILE_WIDTH) * TILE_WIDTH;
   unsigned first_full_tile_y = DIV_ROUND_UP(y, TILE_HEIGHT) * TILE_HEIGHT;
   unsigned last_full_tile_x = ((x + w) / TILE_WIDTH) * TILE_WIDTH;
   unsigned last_full_tile_y = ((y + h) / TILE_HEIGHT) * TILE_HEIGHT;

   /* First, tile the top portion */

   unsigned orig_x = x, orig_y = y;

   if (first_full_tile_y != y) {
      unsigned dist = MIN2(first_full_tile_y - y, h);

      pan_access_tiled_image_generic(dst, OFFSET(src, x, y), x, y, w, dist,
                                     dst_stride, src_stride, desc, interleave,
                                     is_store);

      if (dist == h)
         return;

      y += dist;
      h -= dist;
   }

   /* Next, the bottom portion */
   if (last_full_tile_y != (y + h)) {
      unsigned dist = (y + h) - last_full_tile_y;

      pan_access_tiled_image_generic(dst, OFFSET(src, x, last_full_tile_y), x,
                                     last_full_tile_y, w, dist, dst_stride,
                                     src_stride, desc, interleave, is_store);

      h -= dist;
   }

   /* The left portion */
   if (first_full_tile_x != x) {
      unsigned dist = MIN2(first_full_tile_x - x, w);

      pan_access_tiled_image_generic(dst, OFFSET(src, x, y), x, y, dist, h,
                                     dst_stride, src_stride, desc, interleave,
                                     is_store);

      if (dist == w)
         return;

      x += dist;
      w -= dist;
   }

   /* Finally, the right portion */
   if (last_full_tile_x != (x + w)) {
      unsigned dist = (x + w) - last_full_tile_x;

      pan_access_tiled_image_generic(dst, OFFSET(src, last_full_tile_x, y),
                                     last_full_tile_x, y, dist, h, dst_stride,
                                     src_stride, desc, interleave, is_store);

      w -= dist;
   }

   pan_access_tiled_image_generic_aligned(dst, OFFSET(src, x, y), x, y, w,
                                          h, dst_stride, src_stride, desc,
                                          interleave, is_store);
}

/**
 * Access a tiled image (load or store). Note: the region of interest (x, y, w,
 * h) is specified in pixels, not blocks. It is expected that these quantities
 * are aligned to the block size.
 */
void
pan_store_tiled_image(void *dst, const void *src, unsigned x, unsigned y,
                      unsigned w, unsigned h, uint32_t dst_stride,
                      uint32_t src_stride, enum pipe_format format,
                      enum pan_interleave_zs interleave)
{
   pan_access_tiled_image(dst, (void *)src, x, y, w, h, dst_stride, src_stride,
                          format, interleave, true);
}

void
pan_load_tiled_image(void *dst, const void *src, unsigned x, unsigned y,
                     unsigned w, unsigned h, uint32_t dst_stride,
                     uint32_t src_stride, enum pipe_format format,
                     enum pan_interleave_zs interleave)
{
   pan_access_tiled_image((void *)src, dst, x, y, w, h, src_stride, dst_stride,
                          format, interleave, false);
}

void
pan_copy_tiled_image(void *dst, const void *src, unsigned dst_x, unsigned dst_y,
                     unsigned src_x, unsigned src_y, unsigned w, unsigned h,
                     uint32_t dst_stride, uint32_t src_stride,
                     enum pipe_format format)
{
   const struct util_format_description *desc = util_format_description(format);
   unsigned block_size_B = desc->block.bits / 8;

   /* If both the src and dst region are tile-aligned, we can just memcpy
    * whole tiles without any (de)tiling */
   if (src_x % TILE_WIDTH == 0 && src_y % TILE_HEIGHT == 0 &&
       dst_x % TILE_WIDTH == 0 && dst_y % TILE_HEIGHT == 0 &&
       w % TILE_WIDTH == 0 && h % TILE_HEIGHT == 0) {

      unsigned tile_size_B = block_size_B * PIXELS_PER_TILE;

      unsigned w_t = w / TILE_WIDTH;
      unsigned h_t = h / TILE_HEIGHT;
      unsigned src_x_t = src_x / TILE_WIDTH;
      unsigned src_y_t = src_y / TILE_HEIGHT;
      unsigned dst_x_t = dst_x / TILE_WIDTH;
      unsigned dst_y_t = dst_y / TILE_HEIGHT;

      for (unsigned y_t = 0; y_t < h_t; y_t++) {
         void *dst_tile_row = dst +
            (y_t + dst_y_t) * dst_stride +
            dst_x_t * tile_size_B;
         const void *src_tile_row = src +
            (y_t + src_y_t) * src_stride +
            src_x_t * tile_size_B;
         memcpy(dst_tile_row, src_tile_row, tile_size_B * w_t);
      }

      return;
   }

   /* Otherwise, we copy by working across the copy region in 64KiB chunks.
    * For each chunk, we detile part of the src into a linear tempoaray
    * buffer, then tile to the dst */

   /* This could fit on the stack easily on glibc, but it's dicier on musl,
    * which has a 128KiB stack size */
   const size_t chunk_size_B = 65536;
   void *chunk = ralloc_size(NULL, chunk_size_B);

   /* Choose pixel dimensions of the chunk. These should be tile aligned,
    * maximize used space in the buffer, and be close to a square. */
   unsigned chunk_size_bl = chunk_size_B / block_size_B;
   unsigned chunk_width_bl = (unsigned) sqrtf((float) (chunk_size_bl));
   chunk_width_bl = (chunk_width_bl / TILE_WIDTH) * TILE_WIDTH;
   unsigned chunk_height_bl = chunk_size_bl / chunk_width_bl;
   chunk_height_bl = (chunk_height_bl / TILE_HEIGHT) * TILE_HEIGHT;

   unsigned chunk_width_px = chunk_width_bl * desc->block.width;
   unsigned chunk_height_px = chunk_height_bl * desc->block.height;

   unsigned chunk_row_stride_B = chunk_width_bl * block_size_B;

   /* Align chunk copy regions to src tiles, to optimize detiling. We can't
    * get tile alignment on both src and dst, but one is better than nothing. */
   unsigned src_first_tile_x = (src_x / TILE_WIDTH) * TILE_WIDTH;
   unsigned src_first_tile_y = (src_y / TILE_HEIGHT) * TILE_HEIGHT;

   for (unsigned x = src_first_tile_x; x < src_x + w; x += chunk_width_px) {
      for (unsigned y = src_first_tile_y; y < src_y + h; y += chunk_height_px) {
         /* x/y are tile-aligned, but because the actual copy region is not,
          * we may need to start at an offset position on the left/top edges */
         unsigned src_chunk_x = MAX2(src_x, x);
         unsigned src_chunk_y = MAX2(src_y, y);
         unsigned dst_chunk_x = dst_x + (src_chunk_x - src_x);
         unsigned dst_chunk_y = dst_y + (src_chunk_y - src_y);

         /* Similarly, right/bottom edges may not need a whole chunk */
         unsigned src_chunk_right = MIN2(src_chunk_x + chunk_width_px,
                                         src_x + w);
         unsigned src_chunk_bottom = MIN2(src_chunk_y + chunk_height_px,
                                          src_y + h);
         unsigned width = src_chunk_right - src_chunk_x;
         unsigned height = src_chunk_bottom - src_chunk_y;

         pan_load_tiled_image(
            chunk, src, src_chunk_x, src_chunk_y, width, height,
            chunk_row_stride_B, src_stride, format, PAN_INTERLEAVE_NONE);
         pan_store_tiled_image(
            dst, chunk, dst_chunk_x, dst_chunk_y, width, height, dst_stride,
            chunk_row_stride_B, format, PAN_INTERLEAVE_NONE);
      }
   }

   ralloc_free(chunk);
}
