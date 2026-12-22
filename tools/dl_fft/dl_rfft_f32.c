#include "dl_rfft.h"
#include "esp_attr.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include <math.h>
#include <string.h>

static const char *TAG = "dl rfft";

dl_fft_f32_t *dl_rfft_f32_init(int fft_point, uint32_t caps)
{
    if (!dl_is_power_of_two(fft_point)) {
        ESP_LOGE(TAG, "FFT point must be power of two");
        return NULL;
    }

    dl_fft_f32_t *handle = (dl_fft_f32_t *)heap_caps_malloc(sizeof(dl_fft_f32_t), caps);
    if (!handle) {
        ESP_LOGE(TAG, "Failed to allocate FFT handle");
        return NULL;
    }
    handle->fft_table = NULL;
    handle->rfft_table = NULL;
    handle->bitrev_table = NULL;
    handle->fft_point = fft_point;
    handle->log2n = dl_power_of_two(fft_point);

    handle->rfft_table = dl_fft_table_acquire(DL_FFT_TBL_F32_RFFT, fft_point, caps, NULL);
    if (!handle->rfft_table) {
        ESP_LOGE(TAG, "Failed to generate FFT table");
        dl_rfft_f32_deinit(handle);
        return NULL;
    }

    if (handle->log2n % 2 == 1) {
        handle->bitrev_table = dl_fft_table_acquire(DL_FFT_TBL_F32_BITREV4R, fft_point, caps, &handle->bitrev_size);
        handle->fft_table = dl_fft_table_acquire(DL_FFT_TBL_F32_FFT4R, fft_point, caps, NULL);
        if (!handle->fft_table) {
            ESP_LOGE(TAG, "Failed to generate FFT table");
            dl_rfft_f32_deinit(handle);
            return NULL;
        }
    } else {
        handle->bitrev_table =
            dl_fft_table_acquire(DL_FFT_TBL_F32_BITREV2R, fft_point >> 1, caps, &handle->bitrev_size);
        handle->fft_table = dl_fft_table_acquire(DL_FFT_TBL_F32_FFT2R, fft_point >> 1, caps, NULL);
        if (!handle->fft_table) {
            ESP_LOGE(TAG, "Failed to generate FFT table");
            dl_rfft_f32_deinit(handle);
            return NULL;
        }
    }

    return handle;
}

void dl_rfft_f32_deinit(dl_fft_f32_t *handle)
{
    if (handle) {
        dl_fft_table_release(handle->fft_table);
        dl_fft_table_release(handle->rfft_table);
        dl_fft_table_release(handle->bitrev_table);
        heap_caps_free(handle);
    }
}
esp_err_t dl_rfft_f32_run(dl_fft_f32_t *handle, float *data)
{
    if (!handle || !data) {
        return ESP_FAIL;
    }
    int fft_point = handle->fft_point;
    float *fft_table = handle->fft_table;
    float *rfft_table = handle->rfft_table;

    if (handle->log2n % 2 == 1) {
        dl_fft4r_fc32(data, fft_point >> 1, fft_table, fft_point);
        dl_bitrev4r_fc32_ansi(data, fft_point >> 1, handle->bitrev_table, handle->bitrev_size);
    } else {
        dl_fft2r_fc32(data, fft_point >> 1, fft_table);
        dl_bitrev2r_fc32_ansi(data, fft_point >> 1, handle->bitrev_table, handle->bitrev_size);
    }

    // Convert one complex vector with length N/2 to one real spectrum vector with length N/2
    dl_rfft_post_proc_fc32_ansi(data, fft_point >> 1, rfft_table);

    return ESP_OK;
}

esp_err_t dl_irfft_f32_run(dl_fft_f32_t *handle, float *data)
{
    if (!handle || !data) {
        return ESP_FAIL;
    }
    int fft_point = handle->fft_point;
    float *fft_table = handle->fft_table;
    float *rfft_table = handle->rfft_table;
    // Fold 1/N (i.e. 0.5 * (2/N)) into pre-proc: exact power-of-2 scaling avoids a separate post-IFFT pass.
    dl_rfft_pre_proc_scaled_fc32_ansi(data, fft_point >> 1, rfft_table, 1.0f / (float)fft_point);

    if (handle->log2n % 2 == 1) {
        dl_ifft4r_fc32(data, fft_point >> 1, fft_table, fft_point);
        dl_bitrev4r_fc32_ansi(data, fft_point >> 1, handle->bitrev_table, handle->bitrev_size);
    } else {
        dl_ifft2r_fc32(data, fft_point >> 1, fft_table);
        dl_bitrev2r_fc32_ansi(data, fft_point >> 1, handle->bitrev_table, handle->bitrev_size);
    }

    return ESP_OK;
}
