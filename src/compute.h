#pragma once
#include <vulkan/vulkan.h>

typedef struct Compute Compute;
typedef struct CitriRegion CitriRegion;
int citri_vram_available(int gpu_index, uint64_t *bytes, char error[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128]);
int citri_region_create(Compute *c, uint64_t bytes, CitriRegion **out);
void citri_region_free(CitriRegion *r);
int citri_region_release(CitriRegion *r);
int citri_region_acquire(CitriRegion *r);
int citri_pci_address(Compute *c, char out[16]);
uint64_t citri_region_alignment(Compute *c);
int citri_place_in_region(Compute *c, CitriRegion *r, uint64_t offset, const uint64_t *ranges, uint32_t count);
int citri_side_create(Compute *c, uint64_t bytes);
int citri_side_copy(Compute *c, const uint64_t *triples, uint32_t count, int to_side);
int citri_keep_image(Compute *c, const uint64_t *ranges, uint32_t count);
int citri_restore_image(Compute *c);

/* A mode names one recorded schedule: its kind in the top 8 bits and a
 * subtype in the low 24. */
typedef uint32_t CitriMode;
enum {
    CITRI_PREFILL = 0,   /* 2^subtype rows (0 to 12); subtype 0 is decode */
    CITRI_VERIFY = 1,    /* verification of subtype rows (2 to 8) */
    CITRI_COMMIT = 2,    /* commit after subtype accepted rows (1 to 8) */
    CITRI_SAVE = 3,      /* verification's state snapshot */
    CITRI_RESTORE = 4,
    CITRI_FEATURES = 5,  /* prompt-feature readback */
    CITRI_STATE_OUT = 6, /* prompt-cache state transfers */
    CITRI_STATE_IN = 7,
    CITRI_INJECT = 8,    /* drafter feature injection of 2^subtype rows */
    CITRI_KINDS,
    CITRI_NONE = 0xff    /* no schedule (an optional restore) */
};
#define CITRI_SUBTYPES 13
#define CITRI_MODE(kind, subtype) (((CitriMode)(kind) << 24) | (CitriMode)(subtype))
#define CITRI_MODE_KIND(mode) ((mode) >> 24)
#define CITRI_MODE_SUBTYPE(mode) ((mode) & 0xffffff)
void citri_free(Compute *c);
void citri_workspace_masks(Compute *c, uint32_t private_mask, uint32_t shared_mask);
int citri_add_variant(Compute *c, const uint32_t *code, size_t length, uint32_t count, const uint32_t *values);
int citri_add_wave32_variant(Compute *c, const uint32_t *code, size_t length, uint32_t count, const uint32_t *values);
int citri_add_matrix_kernel(Compute *c, const uint32_t *code, size_t length, int single_wave);
int citri_add_kernel(Compute *c, const uint32_t *code, size_t length);
int citri_create(Compute **out, uint32_t bytes, const uint32_t *code, size_t length, Compute *parent, int gpu_index, char device_error[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128], int profile_decode, uint32_t host_table_bytes, uint32_t shared_buffers, uint32_t workspace_bytes);
uint32_t citri_mapped_bytes(Compute *c);
void *citri_mapped(Compute *c);
const char *citri_device_name(Compute *c);
void citri_dispatch(Compute *c, const uint32_t params[4], uint32_t groups);
void citri_record_grid(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups, uint32_t batch, uint32_t depth);
void citri_record_grid_unjoined(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups, uint32_t batch, uint32_t depth);
void citri_record(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups);
int citri_upload(Compute *c);
int citri_upload_region(Compute *c, Compute *owner, uint32_t offset);
int citri_transfer_kv(Compute *c, uint32_t offset, uint32_t scratch, uint32_t bytes, int upload);
int citri_compact_staging(Compute *c,const uint64_t *ranges,uint32_t count);
uint32_t citri_host_table_offset(Compute *c);
void *citri_transfer_address(Compute *c,uint64_t offset,uint32_t bytes);
void citri_input(Compute *c, uint64_t offset, uint32_t bytes);
void citri_inputs(Compute *c, const uint64_t *offsets, const uint32_t *bytes, unsigned n);
void citri_output(Compute *c, uint64_t offset, uint32_t bytes);
int citri_finish(Compute *c);
int citri_run(Compute *c);
int citri_last_times(Compute *c, double *ms, uint32_t capacity);
int citri_last_ticks(Compute *c, double *ns, uint32_t capacity);
int citri_bind_shared_buffer(Compute *dst, uint32_t binding, Compute *src);
void citri_link(Compute *dst, Compute *src, uint64_t input, uint64_t output, uint32_t bytes);
int citri_begin_prompt(Compute *c, CitriMode mode);
int citri_begin_extra(Compute *c, CitriMode mode);
void citri_local_copies(Compute *c, const VkBufferCopy *copies, uint32_t count);
int citri_run_chain(Compute **groups, uint32_t count, CitriMode mode);
int citri_run_draft(Compute *c, CitriMode inject);
int citri_run_target(Compute **groups, uint32_t count, int head, CitriMode mode, CitriMode restore, int checkpoint);
