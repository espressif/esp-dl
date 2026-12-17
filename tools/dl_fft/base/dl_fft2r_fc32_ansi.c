// Copyright 2018-2019 Espressif Systems (Shanghai) PTE LTD
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "dl_fft_base.h"

// unsigned short reverse(unsigned short x, unsigned short N, int order);

esp_err_t dl_fft2r_fc32_ansi(float *data, int N, float *w)
{
    esp_err_t result = ESP_OK;

    int ie, ia, m;
    float re_temp, im_temp;
    float c, s;
    ie = 1;
    for (int N2 = N / 2; N2 > 0; N2 >>= 1) {
        ia = 0;
        for (int j = 0; j < ie; j++) {
            c = w[2 * j];
            s = w[2 * j + 1];
            for (int i = 0; i < N2; i++) {
                m = ia + N2;
                re_temp = c * data[2 * m] + s * data[2 * m + 1];
                im_temp = c * data[2 * m + 1] - s * data[2 * m];
                data[2 * m] = data[2 * ia] - re_temp;
                data[2 * m + 1] = data[2 * ia + 1] - im_temp;
                data[2 * ia] = data[2 * ia] + re_temp;
                data[2 * ia + 1] = data[2 * ia + 1] + im_temp;
                ia++;
            }
            ia += N2;
        }
        ie <<= 1;
    }
    return result;
}

esp_err_t dl_ifft2r_fc32_ansi(float *data, int N, float *w)
{
    esp_err_t result = ESP_OK;

    int ie, ia, m;
    float re_temp, im_temp;
    float c, s;
    ie = 1;
    for (int N2 = N / 2; N2 > 0; N2 >>= 1) {
        ia = 0;
        for (int j = 0; j < ie; j++) {
            c = w[2 * j];
            s = -w[2 * j + 1];
            for (int i = 0; i < N2; i++) {
                m = ia + N2;
                re_temp = c * data[2 * m] + s * data[2 * m + 1];
                im_temp = c * data[2 * m + 1] - s * data[2 * m];
                data[2 * m] = data[2 * ia] - re_temp;
                data[2 * m + 1] = data[2 * ia + 1] - im_temp;
                data[2 * ia] = data[2 * ia] + re_temp;
                data[2 * ia + 1] = data[2 * ia + 1] + im_temp;
                ia++;
            }
            ia += N2;
        }
        ie <<= 1;
    }
    return result;
}

esp_err_t dl_bitrev2r_fc32_ansi(float *data, int N, uint16_t *bitrev_table, int bitrev_size)
{
    esp_err_t result = ESP_OK;

    if (bitrev_table) {
        float *__restrict d = data;
        const uint16_t *__restrict tab = bitrev_table;
        for (int n = 0; n < bitrev_size; n++, tab += 2) {
            const uint32_t i = tab[0];
            const uint32_t j = tab[1];
            const float ri = d[i];
            const float ii = d[i + 1];
            const float rj = d[j];
            const float ij = d[j + 1];
            d[j] = ri;
            d[j + 1] = ii;
            d[i] = rj;
            d[i + 1] = ij;
        }
    } else {
        int j, k;
        float r_temp, i_temp;
        j = 0;
        for (int i = 1; i < (N - 1); i++) {
            k = N >> 1;
            while (k <= j) {
                j -= k;
                k >>= 1;
            }
            j += k;
            if (i < j) {
                r_temp = data[j * 2];
                data[j * 2] = data[i * 2];
                data[i * 2] = r_temp;
                i_temp = data[j * 2 + 1];
                data[j * 2 + 1] = data[i * 2 + 1];
                data[i * 2 + 1] = i_temp;
            }
        }
    }

    return result;
}

esp_err_t dl_rfft_post_proc_fc32_ansi(float *data, int N, float *table)
{
    dl_fc32_t *__restrict result = (dl_fc32_t *)data;
    const float *__restrict tab = table;
    // Original formula...
    // result[0].re = result[0].re + result[0].im;
    // result[N].re = result[0].re - result[0].im;
    // result[0].im = 0;
    // result[N].im = 0;
    // Optimized one:
    const float tmp_re = result[0].re;
    const float tmp_im = result[0].im;
    result[0].re = tmp_re + tmp_im;
    result[0].im = tmp_re - tmp_im;

    const int half_n = N >> 1;
    dl_fc32_t *lo = result + 1;
    dl_fc32_t *hi = result + (N - 1);
    for (int k = 1; k < half_n; k++, lo++, hi--, tab += 2) {
        const float pr = lo->re;
        const float pi = lo->im;
        const float nr = hi->re;
        const float ni = hi->im;
        const float f1r = pr + nr;
        const float f1i = pi - ni;
        const float f2r = pr - nr;
        const float f2i = pi + ni;

        const float s = -tab[0];
        const float c = -tab[1];
        const float twr = c * f2r - s * f2i;
        const float twi = s * f2r + c * f2i;

        lo->re = 0.5f * (f1r + twr);
        lo->im = 0.5f * (f1i + twi);
        hi->re = 0.5f * (f1r - twr);
        hi->im = 0.5f * (twi - f1i);
    }
    if (half_n > 0) {
        result[half_n].im = -result[half_n].im;
    }
    return ESP_OK;
}

esp_err_t dl_rfft_pre_proc_scaled_fc32_ansi(float *data, int N, float *table, float half_scale)
{
    dl_fc32_t *__restrict result = (dl_fc32_t *)data;
    const float *__restrict tab = table;
    const float tmp_re = result[0].re;
    const float tmp_im = result[0].im;
    result[0].re = (tmp_re + tmp_im) * half_scale;
    result[0].im = (tmp_re - tmp_im) * half_scale;

    const int half_n = N >> 1;
    dl_fc32_t *lo = result + 1;
    dl_fc32_t *hi = result + (N - 1);
    for (int k = 1; k < half_n; k++, lo++, hi--, tab += 2) {
        const float pr = lo->re;
        const float pi = lo->im;
        const float nr = hi->re;
        const float ni = hi->im;
        const float f1r = pr + nr;
        const float f1i = pi - ni;
        const float f2r = pr - nr;
        const float f2i = pi + ni;

        const float s = tab[0];
        const float c = -tab[1];
        const float twr = c * f2r - s * f2i;
        const float twi = s * f2r + c * f2i;

        lo->re = half_scale * (f1r + twr);
        lo->im = half_scale * (f1i + twi);
        hi->re = half_scale * (f1r - twr);
        hi->im = half_scale * (twi - f1i);
    }
    if (half_n > 0) {
        const float full_scale = 2.0f * half_scale;
        result[half_n].re *= full_scale;
        result[half_n].im = -result[half_n].im * full_scale;
    }
    return ESP_OK;
}

esp_err_t dl_rfft_pre_proc_fc32_ansi(float *data, int N, float *table)
{
    return dl_rfft_pre_proc_scaled_fc32_ansi(data, N, table, 0.5f);
}

float *dl_gen_rfft_table_f32(int fft_point, uint32_t caps)
{
    float *fft_table = (float *)heap_caps_aligned_alloc(16, fft_point * sizeof(float), caps);

    if (fft_table) {
        for (int i = 1; i <= fft_point >> 1; i++) {
            float angle = 2 * M_PI * i * 1.0 / fft_point;
            fft_table[2 * i - 2] = cosf(angle);
            fft_table[2 * i - 1] = sinf(angle);
        }
    }

    return fft_table;
}

uint16_t *dl_gen_bitrev2r_table(int N, uint32_t caps, int *bitrev_size)
{
    int count = 0, idx = 0;
    int j = 0, k;
    for (int i = 1; i < (N - 1); i++) {
        k = N >> 1;
        while (k <= j) {
            j -= k;
            k >>= 1;
        }
        j += k;
        if (i < j) {
            count++;
        }
    }
    if (count * 2 > UINT16_MAX) {
        return NULL;
    }
    bitrev_size[0] = count;
    uint16_t *bitrev_table = (uint16_t *)heap_caps_malloc(2 * count * sizeof(uint16_t), caps);

    if (bitrev_table) {
        j = 0;
        for (int i = 1; i < (N - 1); i++) {
            k = N >> 1;
            while (k <= j) {
                j -= k;
                k >>= 1;
            }
            j += k;
            if (i < j) {
                bitrev_table[idx * 2] = j * 2;
                bitrev_table[idx * 2 + 1] = i * 2;
                idx++;
            }
        }
    }

    return bitrev_table;
}

float *dl_gen_fft2r_table_f32(int fft_point, uint32_t caps)
{
    float *fft_table = (float *)heap_caps_aligned_alloc(16, fft_point * sizeof(float), caps);

    if (fft_table) {
        float e = M_PI * 2.0 / fft_point;

        for (int i = 0; i < (fft_point >> 1); i++) {
            fft_table[2 * i] = cosf(i * e);
            fft_table[2 * i + 1] = sinf(i * e);
        }

        dl_bitrev2r_fc32_ansi(fft_table, fft_point >> 1, NULL, 0);
    }

    return fft_table;
}
