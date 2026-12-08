/*
 * Copyright © 2021 Collabora Ltd.
 *
 * Derived from tu_cmd_buffer.c which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#include "panvk_cmd_pool.h"
#include "panvk_device.h"
#include "panvk_entrypoints.h"
#include "panvk_physical_device.h"
#include "vk_common_entrypoints.h"

#include "util/u_debug.h"
#include "vk_alloc.h"
#include "vk_log.h"

VKAPI_ATTR VkResult VKAPI_CALL
panvk_CreateCommandPool(VkDevice _device,
                        const VkCommandPoolCreateInfo *pCreateInfo,
                        const VkAllocationCallbacks *pAllocator,
                        VkCommandPool *pCmdPool)
{
   VK_FROM_HANDLE(panvk_device, device, _device);
   struct panvk_cmd_pool *pool;

   pool = vk_zalloc2(&device->vk.alloc, pAllocator, sizeof(*pool), 8,
                     VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (pool == NULL)
      return panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result =
      vk_command_pool_init(&device->vk, &pool->vk, pCreateInfo, pAllocator);
   if (result != VK_SUCCESS) {
      vk_free2(&device->vk.alloc, pAllocator, pool);
      return result;
   }

   panvk_bo_pool_init(&pool->cs_bo_pool);
   panvk_bo_pool_init(&pool->desc_bo_pool);
   panvk_bo_pool_init(&pool->desc_big_bo_pool);
   panvk_bo_pool_init(&pool->varying_bo_pool);
   panvk_bo_pool_init(&pool->varying_big_bo_pool);
   panvk_bo_pool_init(&pool->tls_bo_pool);
   panvk_bo_pool_init(&pool->tls_big_bo_pool);
   list_inithead(&pool->push_sets);
   *pCmdPool = panvk_cmd_pool_to_handle(pool);
   return VK_SUCCESS;
}

static void
panvk_cmd_pool_release_free_bos(struct panvk_cmd_pool *pool)
{
   panvk_bo_pool_cleanup(&pool->cs_bo_pool);
   panvk_bo_pool_cleanup(&pool->desc_bo_pool);
   panvk_bo_pool_cleanup(&pool->desc_big_bo_pool);
   panvk_bo_pool_cleanup(&pool->varying_bo_pool);
   panvk_bo_pool_cleanup(&pool->varying_big_bo_pool);
   panvk_bo_pool_cleanup(&pool->tls_bo_pool);
   panvk_bo_pool_cleanup(&pool->tls_big_bo_pool);

   list_for_each_entry_safe(struct panvk_cmd_pool_obj, obj, &pool->push_sets,
                            node) {
      list_del(&obj->node);
      vk_free(&pool->vk.alloc, obj);
   }
}

VKAPI_ATTR void VKAPI_CALL
panvk_DestroyCommandPool(VkDevice _device, VkCommandPool commandPool,
                         const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(panvk_device, device, _device);
   VK_FROM_HANDLE(panvk_cmd_pool, pool, commandPool);

   if (!pool)
      return;

   vk_command_pool_finish(&pool->vk);
   panvk_cmd_pool_release_free_bos(pool);
   vk_free2(&device->vk.alloc, pAllocator, pool);
}

#define PANVK_CMD_POOL_BO_POOLS 7

static void
panvk_cmd_pool_bo_pools(struct panvk_cmd_pool *pool,
                        struct panvk_bo_pool *out[PANVK_CMD_POOL_BO_POOLS])
{
   out[0] = &pool->cs_bo_pool;
   out[1] = &pool->desc_bo_pool;
   out[2] = &pool->desc_big_bo_pool;
   out[3] = &pool->varying_bo_pool;
   out[4] = &pool->varying_big_bo_pool;
   out[5] = &pool->tls_bo_pool;
   out[6] = &pool->tls_big_bo_pool;
}

static void
panvk_bo_pool_trim_to(struct panvk_bo_pool *bo_pool, unsigned have,
                      unsigned keep)
{
   while (have > keep && !list_is_empty(&bo_pool->free_bos)) {
      struct panvk_priv_bo *bo =
         list_last_entry(&bo_pool->free_bos, struct panvk_priv_bo, node);
      list_del(&bo->node);
      panvk_priv_bo_unref(bo);
      have--;
   }
}

DEBUG_GET_ONCE_BOOL_OPTION(cmd_pool_autotrim, "PANVK_CMD_POOL_AUTOTRIM", true)

VKAPI_ATTR VkResult VKAPI_CALL
panvk_ResetCommandPool(VkDevice _device, VkCommandPool commandPool,
                       VkCommandPoolResetFlags flags)
{
   VK_FROM_HANDLE(panvk_cmd_pool, pool, commandPool);
   VK_FROM_HANDLE(panvk_device, device, _device);
   const struct panvk_physical_device *pdev =
      to_panvk_physical_device(device->vk.physical);

   const bool release_resources =
      (flags & VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT) != 0;
   const bool autotrim = !release_resources &&
                         pan_arch(pdev->kmod.dev->props.gpu_id) >= 10 &&
                         debug_get_option_cmd_pool_autotrim();

   struct panvk_bo_pool *bo_pools[PANVK_CMD_POOL_BO_POOLS];
   unsigned before[PANVK_CMD_POOL_BO_POOLS] = {0};
   if (autotrim) {
      panvk_cmd_pool_bo_pools(pool, bo_pools);
      for (unsigned i = 0; i < PANVK_CMD_POOL_BO_POOLS; i++)
         before[i] = list_length(&bo_pools[i]->free_bos);
   }

   VkResult result = vk_common_ResetCommandPool(_device, commandPool, flags);
   if (result != VK_SUCCESS)
      return result;

   /* Command buffer resets spliced their BOs back into the pool free lists;
    * now release them on RELEASE_RESOURCES or auto-trim above the recent
    * 64-reset high-water mark (+25%, min 2 slabs). */
   if (release_resources) {
      panvk_cmd_pool_release_free_bos(pool);
      memset(&pool->autotrim, 0, sizeof(pool->autotrim));
   } else if (autotrim) {
      for (unsigned i = 0; i < PANVK_CMD_POOL_BO_POOLS; i++) {
         const unsigned after = list_length(&bo_pools[i]->free_bos);
         const unsigned used = after > before[i] ? after - before[i] : 0;
         pool->autotrim.cur[i] = MAX2(pool->autotrim.cur[i], used);
         const unsigned base =
            MAX2(pool->autotrim.cur[i], pool->autotrim.prev[i]);
         panvk_bo_pool_trim_to(bo_pools[i], after, base + MAX2(base / 4, 2));
      }
      if (++pool->autotrim.resets >= 64) {
         pool->autotrim.resets = 0;
         for (unsigned i = 0; i < PANVK_CMD_POOL_BO_POOLS; i++) {
            pool->autotrim.prev[i] = pool->autotrim.cur[i];
            pool->autotrim.cur[i] = 0;
         }
      }
   }

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
panvk_TrimCommandPool(VkDevice _device, VkCommandPool commandPool,
                      VkCommandPoolTrimFlags flags)
{
   VK_FROM_HANDLE(panvk_cmd_pool, pool, commandPool);

   vk_common_TrimCommandPool(_device, commandPool, flags);
   panvk_cmd_pool_release_free_bos(pool);
   memset(&pool->autotrim, 0, sizeof(pool->autotrim));
}
