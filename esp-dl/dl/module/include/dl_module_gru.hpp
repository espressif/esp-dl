#pragma once

#include "dl_base_dotprod.hpp"
#include "dl_base_matmul.hpp"
#include "dl_base_shape.hpp"
#include "dl_math.hpp"
#include "dl_module_base.hpp"
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <tuple>
#include <type_traits>

namespace dl {
namespace module {

class GRU : public Module {
public:
    int m_hidden_size;          ///< Number of neurons in the hidden layer
    int m_direction_num;        ///< Number of directions: forward (1) or bidirectional (2)
    int m_layout;               ///< The shape format of inputs X, initial_h and outputs Y, Y_h
    bool m_initialized;         ///< Internal buffers have been allocated
    bool m_reset_state;         ///< Hidden state must be seeded on the next forward call
    int m_gate_exponent;        ///< Exponent for gate calculations
    TensorBase *m_input_cache;  ///< Input cache tensor
    TensorBase *m_hidden_cache; ///< Hidden cache tensor
    TensorBase *m_h_prev;       ///< Previous hidden state tensor
    int m_h_prev_batch;         ///< Batch size allocated in m_h_prev
    int16_t *m_wx_all;          ///< Precomputed W * x for all steps in the current call, [seq][3 * hidden]
    int m_wx_all_steps;         ///< Number of sequence steps allocated in m_wx_all
    int16_t *m_batch_xt;        ///< Lazy transposed input tile [input_size][kBatchTile] for int16 batch_size > 1
    int16_t *m_batch_ht;        ///< Lazy transposed hidden tile [hidden_size][kBatchTile] for int16 batch_size > 1
    int16_t *m_batch_wx;        ///< Lazy W * x tile [3 * hidden_size * kBatchTile] for quantized batch_size > 1
    int16_t *m_batch_rh;        ///< Lazy R * h tile [3 * hidden_size * kBatchTile] for quantized batch_size > 1
    int m_batch_input_size;     ///< Input size capacity allocated in m_batch_xt
    float m_sigmoid_lut_min;
    float m_sigmoid_lut_max;
    float m_tanh_lut_min;
    float m_tanh_lut_max;
    std::shared_ptr<math::SigmoidLUT> m_sigmoid_lut; ///< Sigmoid lookup table for quantized operations
    std::shared_ptr<math::TanhLUT> m_tanh_lut;       ///< Tanh lookup table for quantized operations

    static constexpr int kBatchTile = 8;
    static constexpr float DEFAULT_SIGMOID_LUT_MIN = -6.3f;
    static constexpr float DEFAULT_SIGMOID_LUT_MAX = 6.3f;
    static constexpr float DEFAULT_TANH_LUT_MIN = -3.5f;
    static constexpr float DEFAULT_TANH_LUT_MAX = 3.5f;

    // Share tables only when both their exponent and range match.
    template <typename LUT>
    static std::shared_ptr<LUT> shared_lut(int exponent, float lo, float hi)
    {
        using key_t = std::tuple<int, float, float>;
        static std::map<key_t, std::weak_ptr<LUT>> cache;
        std::weak_ptr<LUT> &slot = cache[key_t(exponent, lo, hi)];
        std::shared_ptr<LUT> lut = slot.lock();
        if (!lut) {
            lut = std::make_shared<LUT>(exponent, lo, hi, MALLOC_CAP_DEFAULT);
            slot = lut;
        }
        return lut;
    }

    bool initialize_hidden_state(TensorBase *initial_h, int direction)
    {
        if (!initial_h) {
            m_h_prev->memset(0);
            return true;
        }
        if (direction < 0 || direction >= m_direction_num || m_hidden_size <= 0) {
            ESP_LOGE("GRU", "Invalid direction %d or hidden size %d", direction, m_hidden_size);
            return false;
        }
        const size_t offset = (size_t)direction * (size_t)m_hidden_size;
        if ((size_t)initial_h->get_size() < offset + (size_t)m_hidden_size) {
            ESP_LOGE("GRU",
                     "Invalid initial_h size %d for direction %d and hidden size %d",
                     initial_h->get_size(),
                     direction,
                     m_hidden_size);
            return false;
        }
        const uint8_t *src = (const uint8_t *)initial_h->data + offset * initial_h->get_dtype_bytes();
        TensorBase state({m_hidden_size}, src, initial_h->get_exponent(), initial_h->get_dtype(), false);
        if (!m_h_prev->assign(&state)) {
            ESP_LOGE("GRU", "Failed to convert initial_h for direction %d", direction);
            return false;
        }
        return true;
    }

    bool initialize_batched_hidden_state(TensorBase *initial_h, int direction, int batch_size)
    {
        if (!m_h_prev) {
            ESP_LOGE("GRU", "Hidden state buffer is not initialized");
            return false;
        }
        if (!initial_h) {
            m_h_prev->memset(0);
            return true;
        }
        if (direction < 0 || direction >= m_direction_num || batch_size <= 0 || m_hidden_size <= 0) {
            ESP_LOGE(
                "GRU", "Invalid direction %d, batch size %d, or hidden size %d", direction, batch_size, m_hidden_size);
            return false;
        }
        const size_t state_elements = static_cast<size_t>(batch_size) * static_cast<size_t>(m_hidden_size);
        const size_t offset = static_cast<size_t>(direction) * state_elements;
        const size_t init_size = static_cast<size_t>(initial_h->get_size());
        if (init_size < offset || init_size - offset < state_elements) {
            ESP_LOGE("GRU",
                     "Invalid initial_h size %d for direction %d, batch size %d, and hidden size %d",
                     initial_h->get_size(),
                     direction,
                     batch_size,
                     m_hidden_size);
            return false;
        }
        const uint8_t *src = static_cast<const uint8_t *>(initial_h->data) + offset * initial_h->get_dtype_bytes();
        TensorBase state({batch_size, m_hidden_size}, src, initial_h->get_exponent(), initial_h->get_dtype(), false);
        if (!m_h_prev->assign(&state)) {
            ESP_LOGE("GRU", "Failed to convert initial_h for direction %d", direction);
            return false;
        }
        return true;
    }

    bool ensure_h_prev(int batch_size, int exponent, dtype_t dtype)
    {
        if (m_h_prev != nullptr && m_h_prev_batch == batch_size && m_h_prev->get_exponent() == exponent &&
            m_h_prev->get_dtype() == dtype) {
            return true;
        }
        if (batch_size <= 0 || m_hidden_size <= 0) {
            ESP_LOGE("GRU", "Invalid hidden state shape: batch=%d hidden=%d", batch_size, m_hidden_size);
            return false;
        }
        const size_t max_elements = static_cast<size_t>(std::numeric_limits<int>::max());
        if (static_cast<size_t>(batch_size) > max_elements / static_cast<size_t>(m_hidden_size)) {
            ESP_LOGE("GRU", "Hidden state size overflow: batch=%d hidden=%d", batch_size, m_hidden_size);
            return false;
        }
        TensorBase *new_h_prev = new TensorBase({batch_size, m_hidden_size}, nullptr, exponent, dtype);
        if (!new_h_prev || !new_h_prev->data) {
            delete new_h_prev;
            ESP_LOGE("GRU", "Failed to allocate hidden state buffer for batch=%d hidden=%d", batch_size, m_hidden_size);
            return false;
        }
        delete m_h_prev;
        m_h_prev = new_h_prev;
        m_h_prev_batch = batch_size;
        m_initialized = false;
        m_reset_state = true;
        return true;
    }

    bool ensure_float_caches()
    {
        if (m_input_cache == nullptr) {
            m_input_cache = new TensorBase({3 * m_hidden_size}, nullptr);
            if (!m_input_cache || !m_input_cache->data) {
                delete m_input_cache;
                m_input_cache = nullptr;
                ESP_LOGE("GRU", "Failed to allocate input cache buffer");
                return false;
            }
        }
        if (m_hidden_cache == nullptr) {
            m_hidden_cache = new TensorBase({3 * m_hidden_size}, nullptr);
            if (!m_hidden_cache || !m_hidden_cache->data) {
                delete m_hidden_cache;
                m_hidden_cache = nullptr;
                ESP_LOGE("GRU", "Failed to allocate hidden cache buffer");
                return false;
            }
        }
        return true;
    }

    bool ensure_batch_buffers(int input_size, bool need_transpose_tiles)
    {
        if (m_hidden_size <= 0 || input_size <= 0) {
            ESP_LOGE("GRU", "Invalid GRU batch buffer shape: input=%d hidden=%d", input_size, m_hidden_size);
            return false;
        }
        const size_t max_elems = std::numeric_limits<size_t>::max() / sizeof(int16_t);
        const size_t tile_n = static_cast<size_t>(kBatchTile);
        const size_t hidden = static_cast<size_t>(m_hidden_size);
        if (hidden > max_elems / (3u * tile_n)) {
            ESP_LOGE("GRU", "GRU batch gate tile size overflow: hidden=%d", m_hidden_size);
            return false;
        }
        const size_t gate_bytes = 3u * hidden * tile_n * sizeof(int16_t);
        if (!m_batch_wx) {
            m_batch_wx = static_cast<int16_t *>(tool::malloc_aligned(gate_bytes, MALLOC_CAP_DEFAULT));
            if (!m_batch_wx) {
                ESP_LOGE("GRU", "Failed to allocate %zu bytes for GRU W*x tile buffer", gate_bytes);
                return false;
            }
        }
        if (!m_batch_rh) {
            m_batch_rh = static_cast<int16_t *>(tool::malloc_aligned(gate_bytes, MALLOC_CAP_DEFAULT));
            if (!m_batch_rh) {
                ESP_LOGE("GRU", "Failed to allocate %zu bytes for GRU R*h tile buffer", gate_bytes);
                return false;
            }
        }
        if (need_transpose_tiles) {
            const size_t ht_bytes = hidden * tile_n * sizeof(int16_t);
            if (!m_batch_ht) {
                m_batch_ht = static_cast<int16_t *>(tool::malloc_aligned(ht_bytes, MALLOC_CAP_DEFAULT));
                if (!m_batch_ht) {
                    ESP_LOGE("GRU", "Failed to allocate %zu bytes for GRU hidden tile buffer", ht_bytes);
                    return false;
                }
            }
            if (!m_batch_xt || input_size > m_batch_input_size) {
                const size_t in_sz = static_cast<size_t>(input_size);
                if (in_sz > max_elems / tile_n) {
                    ESP_LOGE("GRU", "GRU input tile size overflow: input=%d", input_size);
                    return false;
                }
                const size_t xt_bytes = in_sz * tile_n * sizeof(int16_t);
                int16_t *new_xt = static_cast<int16_t *>(tool::malloc_aligned(xt_bytes, MALLOC_CAP_DEFAULT));
                if (!new_xt) {
                    ESP_LOGE("GRU", "Failed to allocate %zu bytes for GRU input tile buffer", xt_bytes);
                    return false;
                }
                free(m_batch_xt);
                m_batch_xt = new_xt;
                m_batch_input_size = input_size;
            }
        }
        return true;
    }

    bool validate_tensors(TensorBase *input_x,
                          TensorBase *input_w,
                          TensorBase *input_r,
                          TensorBase *input_b,
                          TensorBase *output_y,
                          TensorBase *output_h,
                          dtype_t expected_dtype,
                          dtype_t expected_bias_dtype,
                          int &seq_length,
                          int &batch_size,
                          int &input_size) const
    {
        if (!input_x || !input_w || !input_r || !output_y || !output_h) {
            ESP_LOGE("GRU", "Missing required input or output tensor");
            return false;
        }
        if (input_x->get_dtype() != expected_dtype || input_w->get_dtype() != expected_dtype ||
            input_r->get_dtype() != expected_dtype || output_y->get_dtype() != expected_dtype ||
            output_h->get_dtype() != expected_dtype) {
            ESP_LOGE("GRU", "Mismatched tensor dtype for GRU quant_type");
            return false;
        }
        if (input_b && input_b->get_dtype() != expected_bias_dtype) {
            ESP_LOGE("GRU", "Mismatched bias tensor dtype");
            return false;
        }

        const std::vector<int> &x_shape = input_x->get_shape();
        if (x_shape.size() != 3 || m_layout != 0 || (m_direction_num != 1 && m_direction_num != 2)) {
            ESP_LOGE("GRU", "Only rank-3 X and layout=0 with forward or bidirectional GRU are supported");
            return false;
        }
        seq_length = x_shape[0];
        batch_size = x_shape[1];
        input_size = x_shape[2];
        if (seq_length <= 0 || batch_size <= 0 || input_size <= 0 || m_hidden_size <= 0) {
            ESP_LOGE("GRU",
                     "Invalid GRU dimensions: seq=%d batch=%d input=%d hidden=%d",
                     seq_length,
                     batch_size,
                     input_size,
                     m_hidden_size);
            return false;
        }

        const std::vector<int> &w_shape = input_w->get_shape();
        if (w_shape.size() != 3 || w_shape[0] != m_direction_num || w_shape[1] != 3 * m_hidden_size ||
            w_shape[2] != input_size) {
            ESP_LOGE("GRU", "Invalid W tensor shape");
            return false;
        }

        const std::vector<int> &r_shape = input_r->get_shape();
        if (r_shape.size() != 3 || r_shape[0] != m_direction_num || r_shape[1] != 3 * m_hidden_size ||
            r_shape[2] != m_hidden_size) {
            ESP_LOGE("GRU", "Invalid R tensor shape");
            return false;
        }

        if (input_b &&
            static_cast<size_t>(input_b->get_size()) <
                static_cast<size_t>(m_direction_num) * 6u * static_cast<size_t>(m_hidden_size)) {
            ESP_LOGE("GRU", "Invalid B tensor size %d", input_b->get_size());
            return false;
        }

        const size_t max_size = std::numeric_limits<size_t>::max();
        const size_t dirs = static_cast<size_t>(m_direction_num);
        const size_t batch = static_cast<size_t>(batch_size);
        const size_t hidden = static_cast<size_t>(m_hidden_size);
        const size_t seq = static_cast<size_t>(seq_length);
        if (batch > max_size / hidden || dirs > max_size / (batch * hidden)) {
            ESP_LOGE("GRU", "GRU hidden output size overflow");
            return false;
        }
        const size_t h_required = dirs * batch * hidden;
        if (seq > max_size / h_required) {
            ESP_LOGE("GRU", "GRU sequence output size overflow");
            return false;
        }
        const size_t y_required = seq * h_required;
        if (static_cast<size_t>(output_y->get_size()) < y_required ||
            static_cast<size_t>(output_h->get_size()) < h_required) {
            ESP_LOGE("GRU", "Output tensor size is too small for GRU dimensions");
            return false;
        }
        return true;
    }

    GRU(const char *name = NULL,
        int hidden_size = 0,
        int direction_num = 1,
        int layout = 0,
        int gate_exponent = -8,
        module_inplace_t inplace = MODULE_NON_INPLACE,
        quant_type_t quant_type = QUANT_TYPE_NONE,
        float sigmoid_lut_min = DEFAULT_SIGMOID_LUT_MIN,
        float sigmoid_lut_max = DEFAULT_SIGMOID_LUT_MAX,
        float tanh_lut_min = DEFAULT_TANH_LUT_MIN,
        float tanh_lut_max = DEFAULT_TANH_LUT_MAX) :
        Module(name, inplace, quant_type),
        m_hidden_size(hidden_size),
        m_direction_num(direction_num),
        m_layout(layout),
        m_gate_exponent(gate_exponent),
        m_sigmoid_lut_min(sigmoid_lut_min),
        m_sigmoid_lut_max(sigmoid_lut_max),
        m_tanh_lut_min(tanh_lut_min),
        m_tanh_lut_max(tanh_lut_max)
    {
        m_initialized = false;
        m_reset_state = true;
        m_input_cache = nullptr;
        m_hidden_cache = nullptr;
        m_h_prev = nullptr;
        m_h_prev_batch = 0;
        m_wx_all = nullptr;
        m_wx_all_steps = 0;
        m_batch_xt = nullptr;
        m_batch_ht = nullptr;
        m_batch_wx = nullptr;
        m_batch_rh = nullptr;
        m_batch_input_size = 0;

        if ((quant_type == QUANT_TYPE_SYMM_8BIT || quant_type == QUANT_TYPE_SYMM_16BIT) && hidden_size > 0) {
            m_sigmoid_lut = shared_lut<math::SigmoidLUT>(m_gate_exponent, m_sigmoid_lut_min, m_sigmoid_lut_max);
            m_tanh_lut = shared_lut<math::TanhLUT>(m_gate_exponent, m_tanh_lut_min, m_tanh_lut_max);
        } else if (quant_type == QUANT_TYPE_SYMM_8BIT || quant_type == QUANT_TYPE_SYMM_16BIT) {
            ESP_LOGE("GRU", "hidden_size must be positive, got %d", hidden_size);
        }
    }

    ~GRU()
    {
        if (m_input_cache != nullptr) {
            delete m_input_cache;
            m_input_cache = nullptr;
        }
        if (m_hidden_cache != nullptr) {
            delete m_hidden_cache;
            m_hidden_cache = nullptr;
        }
        if (m_h_prev != nullptr) {
            delete m_h_prev;
            m_h_prev = nullptr;
        }
        if (m_wx_all) {
            free(m_wx_all);
            m_wx_all = nullptr;
        }
        if (m_batch_xt) {
            free(m_batch_xt);
            m_batch_xt = nullptr;
        }
        if (m_batch_ht) {
            free(m_batch_ht);
            m_batch_ht = nullptr;
        }
        if (m_batch_wx) {
            free(m_batch_wx);
            m_batch_wx = nullptr;
        }
        if (m_batch_rh) {
            free(m_batch_rh);
            m_batch_rh = nullptr;
        }
    }

    std::vector<std::vector<int>> get_output_shape(std::vector<std::vector<int>> &input_shapes) override
    {
        std::vector<std::vector<int>> output_shapes;

        if (input_shapes.size() < 3) {
            ESP_LOGE("GRU", "GRU requires at least 3 inputs: X, W, R");
            return output_shapes;
        }

        std::vector<int> x_shape = input_shapes[0];
        if (x_shape.size() != 3) {
            ESP_LOGE("GRU", "X must have rank 3");
            return output_shapes;
        }
        if (m_layout != 0 || (m_direction_num != 1 && m_direction_num != 2)) {
            ESP_LOGE("GRU", "Only layout=0 with forward or bidirectional GRU is supported");
            return output_shapes;
        }
        int seq_length = x_shape[0];
        int batch_size = x_shape[1];
        int input_size = x_shape[2];
        if (seq_length <= 0 || batch_size <= 0 || input_size <= 0 || m_hidden_size <= 0) {
            ESP_LOGE("GRU",
                     "Invalid GRU dimensions: seq=%d batch=%d input=%d hidden=%d",
                     seq_length,
                     batch_size,
                     input_size,
                     m_hidden_size);
            return output_shapes;
        }

        std::vector<int> y_shape;
        y_shape = {seq_length, m_direction_num, batch_size, m_hidden_size};
        output_shapes.push_back(y_shape);

        std::vector<int> y_h_shape;
        y_h_shape = {m_direction_num, batch_size, m_hidden_size};
        output_shapes.push_back(y_h_shape);
        return output_shapes;
    }

    void forward(ModelContext *context, runtime_mode_t mode) override
    {
        if (quant_type == QUANT_TYPE_SYMM_8BIT) {
            forward_template<int8_t>(context, mode);
        } else if (quant_type == QUANT_TYPE_SYMM_16BIT) {
            forward_template<int16_t>(context, mode);
        } else {
            forward_float(context, mode);
        }
    }

    template <typename T>
    __attribute__((noinline)) void forward_batched_template(ModelContext *context, runtime_mode_t mode)
    {
        (void)mode;
        if (m_inputs_index.size() < 3 || m_outputs_index.size() < 2) {
            ESP_LOGE("GRU", "GRU requires at least 3 inputs (X, W, R) and 2 outputs (Y, Y_h)");
            return;
        }
        TensorBase *input_x = context->get_tensor(m_inputs_index[0]); // X
        TensorBase *input_w = context->get_tensor(m_inputs_index[1]); // W
        TensorBase *input_r = context->get_tensor(m_inputs_index[2]); // R
        TensorBase *input_b = nullptr;                                // B
        TensorBase *initial_h = nullptr;                              // initial_h
        if (m_inputs_index.size() > 3) {
            input_b = context->get_tensor(m_inputs_index[3]);
        }
        if (m_inputs_index.size() > 5) {
            initial_h = context->get_tensor(m_inputs_index[5]);
        }
        TensorBase *output_y = context->get_tensor(m_outputs_index[0]); // Y
        TensorBase *output_h = context->get_tensor(m_outputs_index[1]); // Y_h

        if (!m_sigmoid_lut || !m_tanh_lut) {
            ESP_LOGE("GRU", "Quantized GRU activation buffers are not initialized");
            return;
        }

        constexpr dtype_t expected_dtype = std::is_same_v<T, int8_t> ? DATA_TYPE_INT8 : DATA_TYPE_INT16;
        int seq_length = 0;
        int batch_size = 0;
        int input_size = 0;
        if (!validate_tensors(input_x,
                              input_w,
                              input_r,
                              input_b,
                              output_y,
                              output_h,
                              expected_dtype,
                              DATA_TYPE_INT16,
                              seq_length,
                              batch_size,
                              input_size)) {
            return;
        }

        if (!ensure_h_prev(batch_size, output_h->get_exponent(), output_h->get_dtype()) ||
            !ensure_batch_buffers(input_size, std::is_same_v<T, int16_t>)) {
            return;
        }

        const bool reset_hidden_state = m_reset_state || m_direction_num == 2;
        T *x_base = input_x->get_element_ptr<T>();
        T *w_base = input_w->get_element_ptr<T>();
        T *r_base = input_r->get_element_ptr<T>();
        const int16_t *b_base = input_b ? input_b->get_element_ptr<int16_t>() : nullptr;
        T *y_base = output_y->get_element_ptr<T>();
        T *h_base = output_h->get_element_ptr<T>();
        T *h_prev_items = m_h_prev->get_element_ptr<T>();

        const float *__restrict sig_tbl = m_sigmoid_lut->table();
        const int sig_max = m_sigmoid_lut->quant_max();
        const float *__restrict tanh_tbl = m_tanh_lut->table();
        const int tanh_max = m_tanh_lut->quant_max();
        const int H = m_hidden_size;
        const int H2 = 2 * H;
        const int rows = 3 * H;
        const float rescale = DL_RESCALE(output_y->get_exponent());
        const int w_shift = m_gate_exponent - (input_x->exponent + input_w->exponent);
        const int r_shift = m_gate_exponent - (m_h_prev->exponent + input_r->exponent);

        auto lut_sig = [sig_tbl, sig_max](int idx) -> float {
            const int mag = idx >= 0 ? idx : -idx;
            const float v = sig_tbl[mag < sig_max ? mag : sig_max];
            return idx >= 0 ? v : (1.0f - v);
        };
        auto lut_tanh = [tanh_tbl, tanh_max](int idx) -> float {
            const int mag = idx >= 0 ? idx : -idx;
            const float v = tanh_tbl[mag < tanh_max ? mag : tanh_max];
            return idx >= 0 ? v : -v;
        };

        for (int di = 0; di < m_direction_num; ++di) {
            if (reset_hidden_state) {
                if (!initialize_batched_hidden_state(initial_h, di, batch_size)) {
                    return;
                }
            }

            T *w_dir = w_base + static_cast<size_t>(di) * static_cast<size_t>(rows) * static_cast<size_t>(input_size);
            T *r_dir = r_base + static_cast<size_t>(di) * static_cast<size_t>(rows) * static_cast<size_t>(H);
            const int16_t *wb_dir = b_base ? (b_base + static_cast<size_t>(di) * 6u * static_cast<size_t>(H)) : nullptr;
            const int16_t *rb_dir = wb_dir ? (wb_dir + rows) : nullptr;
            T *h_out_dir = h_base + static_cast<size_t>(di) * static_cast<size_t>(batch_size) * static_cast<size_t>(H);

            for (int b0 = 0; b0 < batch_size; b0 += kBatchTile) {
                const int nb = (batch_size - b0) < kBatchTile ? (batch_size - b0) : kBatchTile;

                if constexpr (std::is_same_v<T, int16_t>) {
                    // Pack initial hidden state tile [H][kBatchTile] once for the sequence.
                    for (int j = 0; j < nb; ++j) {
                        const int16_t *bh = h_prev_items + static_cast<size_t>(b0 + j) * static_cast<size_t>(H);
                        for (int k = 0; k < H; ++k) {
                            m_batch_ht[k * kBatchTile + j] = bh[k];
                        }
                    }
                    if (nb < kBatchTile) {
                        for (int k = 0; k < H; ++k) {
                            for (int j = nb; j < kBatchTile; ++j) {
                                m_batch_ht[k * kBatchTile + j] = 0;
                            }
                        }
                    }

                    for (int seq = 0; seq < seq_length; ++seq) {
                        const int t = (di == 0) ? seq : (seq_length - 1 - seq);
                        const int16_t *x_step = x_base +
                            (static_cast<size_t>(t) * static_cast<size_t>(batch_size) + static_cast<size_t>(b0)) *
                                static_cast<size_t>(input_size);
                        int16_t *y_step = y_base +
                            ((static_cast<size_t>(t) * static_cast<size_t>(m_direction_num) + static_cast<size_t>(di)) *
                                 static_cast<size_t>(batch_size) +
                             static_cast<size_t>(b0)) *
                                static_cast<size_t>(H);

                        for (int j = 0; j < nb; ++j) {
                            const int16_t *bx = x_step + static_cast<size_t>(j) * static_cast<size_t>(input_size);
                            for (int k = 0; k < input_size; ++k) {
                                m_batch_xt[k * kBatchTile + j] = bx[k];
                            }
                        }
                        if (nb < kBatchTile) {
                            for (int k = 0; k < input_size; ++k) {
                                for (int j = nb; j < kBatchTile; ++j) {
                                    m_batch_xt[k * kBatchTile + j] = 0;
                                }
                            }
                        }

                        base::MatMulArgs<int16_t> aw;
                        aw.a = w_dir;
                        aw.b = m_batch_xt;
                        aw.c = m_batch_wx;
                        aw.m = rows;
                        aw.n = kBatchTile;
                        aw.k = input_size;
                        aw.a_stride = input_size;
                        aw.b_stride = kBatchTile;
                        aw.c_stride = kBatchTile;
                        aw.row_start = 0;
                        aw.row_end = rows;
                        aw.mac_shift = w_shift;
                        aw.activation = Linear;
                        base::matmul<int16_t>(aw);

                        base::MatMulArgs<int16_t> ar;
                        ar.a = r_dir;
                        ar.b = m_batch_ht;
                        ar.c = m_batch_rh;
                        ar.m = rows;
                        ar.n = kBatchTile;
                        ar.k = H;
                        ar.a_stride = H;
                        ar.b_stride = kBatchTile;
                        ar.c_stride = kBatchTile;
                        ar.row_start = 0;
                        ar.row_end = rows;
                        ar.mac_shift = r_shift;
                        ar.activation = Linear;
                        base::matmul<int16_t>(ar);

                        if (wb_dir) {
                            const int16_t *__restrict wx = m_batch_wx;
                            const int16_t *__restrict rh = m_batch_rh;
                            const int16_t *__restrict wb = wb_dir;
                            const int16_t *__restrict rb = rb_dir;
                            for (int j = 0; j < nb; ++j) {
                                int16_t *__restrict y_j = y_step + static_cast<size_t>(j) * static_cast<size_t>(H);
                                for (int i = 0; i < H; ++i) {
                                    const int iz =
                                        DL_CLIP((int)wx[i * kBatchTile + j] + (int)wb[i], INT16_MIN, INT16_MAX);
                                    const int hz =
                                        DL_CLIP((int)rh[i * kBatchTile + j] + (int)rb[i], INT16_MIN, INT16_MAX);
                                    const float z = lut_sig(iz + hz);

                                    const int ir = DL_CLIP(
                                        (int)wx[(i + H) * kBatchTile + j] + (int)wb[i + H], INT16_MIN, INT16_MAX);
                                    const int hr = DL_CLIP(
                                        (int)rh[(i + H) * kBatchTile + j] + (int)rb[i + H], INT16_MIN, INT16_MAX);
                                    const float r = lut_sig(ir + hr);

                                    const int in_v = DL_CLIP(
                                        (int)wx[(i + H2) * kBatchTile + j] + (int)wb[i + H2], INT16_MIN, INT16_MAX);
                                    const int hn_v = DL_CLIP(
                                        (int)rh[(i + H2) * kBatchTile + j] + (int)rb[i + H2], INT16_MIN, INT16_MAX);
                                    const float n = lut_tanh(tool::round((float)in_v + r * (float)hn_v));

                                    int16_t &h_cur = m_batch_ht[i * kBatchTile + j];
                                    const float temp = (1.0f - z) * n * rescale + z * (float)h_cur;
                                    tool::truncate(h_cur, tool::round(temp));
                                    y_j[i] = h_cur;
                                }
                            }
                        } else {
                            const int16_t *__restrict wx = m_batch_wx;
                            const int16_t *__restrict rh = m_batch_rh;
                            for (int j = 0; j < nb; ++j) {
                                int16_t *__restrict y_j = y_step + static_cast<size_t>(j) * static_cast<size_t>(H);
                                for (int i = 0; i < H; ++i) {
                                    const float z = lut_sig((int)wx[i * kBatchTile + j] + (int)rh[i * kBatchTile + j]);
                                    const float r =
                                        lut_sig((int)wx[(i + H) * kBatchTile + j] + (int)rh[(i + H) * kBatchTile + j]);
                                    const float n = lut_tanh(tool::round((float)wx[(i + H2) * kBatchTile + j] +
                                                                         r * (float)rh[(i + H2) * kBatchTile + j]));

                                    int16_t &h_cur = m_batch_ht[i * kBatchTile + j];
                                    const float temp = (1.0f - z) * n * rescale + z * (float)h_cur;
                                    tool::truncate(h_cur, tool::round(temp));
                                    y_j[i] = h_cur;
                                }
                            }
                        }
                    }

                    // Unpack final hidden state tile back into m_h_prev and Y_h.
                    for (int j = 0; j < nb; ++j) {
                        int16_t *h_prev_j = h_prev_items + static_cast<size_t>(b0 + j) * static_cast<size_t>(H);
                        int16_t *h_out_j = h_out_dir + static_cast<size_t>(b0 + j) * static_cast<size_t>(H);
                        for (int k = 0; k < H; ++k) {
                            const int16_t v = m_batch_ht[k * kBatchTile + j];
                            h_prev_j[k] = v;
                            h_out_j[k] = v;
                        }
                    }
                } else {
                    // int8_t: gate caches need int16 precision, so reuse PIE-accelerated
                    // mat_vecs_dotprod directly on contiguous [nb, K] batch slices (zero transpose).
                    int8_t *h_prev_tile = h_prev_items + static_cast<size_t>(b0) * static_cast<size_t>(H);
                    for (int seq = 0; seq < seq_length; ++seq) {
                        const int t = (di == 0) ? seq : (seq_length - 1 - seq);
                        int8_t *x_step = x_base +
                            (static_cast<size_t>(t) * static_cast<size_t>(batch_size) + static_cast<size_t>(b0)) *
                                static_cast<size_t>(input_size);
                        int8_t *y_step = y_base +
                            ((static_cast<size_t>(t) * static_cast<size_t>(m_direction_num) + static_cast<size_t>(di)) *
                                 static_cast<size_t>(batch_size) +
                             static_cast<size_t>(b0)) *
                                static_cast<size_t>(H);

                        base::mat_vecs_dotprod(w_dir, x_step, m_batch_wx, rows, input_size, nb, w_shift);
                        base::mat_vecs_dotprod(r_dir, h_prev_tile, m_batch_rh, rows, H, nb, r_shift);

                        if (wb_dir) {
                            const int16_t *__restrict wb = wb_dir;
                            const int16_t *__restrict rb = rb_dir;
                            for (int j = 0; j < nb; ++j) {
                                const int16_t *__restrict ic =
                                    m_batch_wx + static_cast<size_t>(j) * static_cast<size_t>(rows);
                                const int16_t *__restrict hc =
                                    m_batch_rh + static_cast<size_t>(j) * static_cast<size_t>(rows);
                                int8_t *__restrict h_j = h_prev_tile + static_cast<size_t>(j) * static_cast<size_t>(H);
                                int8_t *__restrict y_j = y_step + static_cast<size_t>(j) * static_cast<size_t>(H);
                                for (int i = 0; i < H; ++i) {
                                    const int iz = DL_CLIP((int)ic[i] + (int)wb[i], INT16_MIN, INT16_MAX);
                                    const int hz = DL_CLIP((int)hc[i] + (int)rb[i], INT16_MIN, INT16_MAX);
                                    const float z = lut_sig(iz + hz);

                                    const int ir = DL_CLIP((int)ic[i + H] + (int)wb[i + H], INT16_MIN, INT16_MAX);
                                    const int hr = DL_CLIP((int)hc[i + H] + (int)rb[i + H], INT16_MIN, INT16_MAX);
                                    const float r = lut_sig(ir + hr);

                                    const int in_v = DL_CLIP((int)ic[i + H2] + (int)wb[i + H2], INT16_MIN, INT16_MAX);
                                    const int hn_v = DL_CLIP((int)hc[i + H2] + (int)rb[i + H2], INT16_MIN, INT16_MAX);
                                    const float n = lut_tanh(tool::round((float)in_v + r * (float)hn_v));

                                    const float temp = (1.0f - z) * n * rescale + z * (float)h_j[i];
                                    tool::truncate(h_j[i], tool::round(temp));
                                    y_j[i] = h_j[i];
                                }
                            }
                        } else {
                            for (int j = 0; j < nb; ++j) {
                                const int16_t *__restrict ic =
                                    m_batch_wx + static_cast<size_t>(j) * static_cast<size_t>(rows);
                                const int16_t *__restrict hc =
                                    m_batch_rh + static_cast<size_t>(j) * static_cast<size_t>(rows);
                                int8_t *__restrict h_j = h_prev_tile + static_cast<size_t>(j) * static_cast<size_t>(H);
                                int8_t *__restrict y_j = y_step + static_cast<size_t>(j) * static_cast<size_t>(H);
                                for (int i = 0; i < H; ++i) {
                                    const float z = lut_sig((int)ic[i] + (int)hc[i]);
                                    const float r = lut_sig((int)ic[i + H] + (int)hc[i + H]);
                                    const float n = lut_tanh(tool::round((float)ic[i + H2] + r * (float)hc[i + H2]));

                                    const float temp = (1.0f - z) * n * rescale + z * (float)h_j[i];
                                    tool::truncate(h_j[i], tool::round(temp));
                                    y_j[i] = h_j[i];
                                }
                            }
                        }
                    }
                    memcpy(h_out_dir + static_cast<size_t>(b0) * static_cast<size_t>(H),
                           h_prev_tile,
                           static_cast<size_t>(nb) * static_cast<size_t>(H) * sizeof(int8_t));
                }
            }
        }
        m_reset_state = false;
    }

    template <typename T>
    void forward_template(ModelContext *context, runtime_mode_t mode)
    {
        // Get input tensors
        TensorBase *input_x = context->get_tensor(m_inputs_index[0]); // X
        TensorBase *input_w = context->get_tensor(m_inputs_index[1]); // W
        TensorBase *input_r = context->get_tensor(m_inputs_index[2]); // R
        TensorBase *input_b = nullptr;                                // B
        TensorBase *initial_h = nullptr;                              // initial_h
        if (m_inputs_index.size() > 3) {
            input_b = context->get_tensor(m_inputs_index[3]);
        }
        if (m_inputs_index.size() > 5) {
            initial_h = context->get_tensor(m_inputs_index[5]);
        }

        // Get output tensors
        TensorBase *output_y = context->get_tensor(m_outputs_index[0]); // Y
        TensorBase *output_h = context->get_tensor(m_outputs_index[1]); // Y_h

        // Extract dimensions
        std::vector<int> x_shape = input_x->get_shape();
        if (x_shape.size() != 3 || m_layout != 0 || (m_direction_num != 1 && m_direction_num != 2)) {
            ESP_LOGE("GRU", "Only rank-3 X and layout=0 with forward or bidirectional GRU are supported");
            return;
        }
        if (x_shape[1] != 1) {
            if (x_shape[1] > 1) {
                forward_batched_template<T>(context, mode);
            } else {
                ESP_LOGE("GRU", "Invalid batch_size %d", x_shape[1]);
            }
            return;
        }
        if (!m_sigmoid_lut || !m_tanh_lut) {
            ESP_LOGE("GRU", "Quantized GRU activation buffers are not initialized");
            return;
        }
        int seq_length = x_shape[0];
        int input_size = x_shape[2];

        if (!m_initialized) {
            // Validate input dimensions
            std::vector<int> w_shape = input_w->get_shape();
            std::vector<int> r_shape = input_r->get_shape();

            if (w_shape.size() != 3 || w_shape[0] != m_direction_num || w_shape[1] != 3 * m_hidden_size ||
                w_shape[2] != input_size) {
                ESP_LOGE("GRU", "Invalid W tensor shape");
                return;
            }

            if (r_shape.size() != 3 || r_shape[0] != m_direction_num || r_shape[1] != 3 * m_hidden_size ||
                r_shape[2] != m_hidden_size) {
                ESP_LOGE("GRU", "Invalid R tensor shape");
                return;
            }

            if (!m_input_cache) {
                m_input_cache = new TensorBase({3 * m_hidden_size}, nullptr, m_gate_exponent, DATA_TYPE_INT16);
            }
            if (!m_hidden_cache) {
                m_hidden_cache = new TensorBase({3 * m_hidden_size}, nullptr, m_gate_exponent, DATA_TYPE_INT16);
            }
            if (!m_h_prev || m_h_prev_batch != 1) {
                delete m_h_prev;
                m_h_prev = new TensorBase({m_hidden_size}, nullptr, output_h->get_exponent(), output_h->get_dtype());
                m_h_prev_batch = 1;
                m_reset_state = true;
            }
            m_initialized = true;
        }

        // For a forward streaming GRU, initial_h seeds the internal state only
        // on the first call or after Model::reset(). Streaming graphs keep an
        // initial_h tensor connected on every chunk, so consuming it on every
        // call would erase the state carried from the preceding chunk.
        // Bidirectional GRU is offline and starts from initial_h on every call.
        bool reset_hidden_state = m_reset_state || m_direction_num == 2;

        // Process the sequence. batch_size=1 and layout=0 were validated above.
        T *x_items = input_x->get_element_ptr<T>();
        T *w_items = input_w->get_element_ptr<T>();
        T *r_items = input_r->get_element_ptr<T>();
        T *h_prev_items = m_h_prev->get_element_ptr<T>();
        int16_t *wb_items = nullptr;
        int16_t *rb_items = nullptr;
        if (input_b) {
            wb_items = input_b->get_element_ptr<int16_t>();
            rb_items = wb_items + 3 * m_hidden_size;
        }
        // Preserve m_h_prev across chunks. After reset(), seed it from the
        // initial_h supplied to this call, or from zero when initial_h is absent.
        if (reset_hidden_state) {
            if (!initialize_hidden_state(initial_h, 0)) {
                return;
            }
        }

        T *y_items = output_y->get_element_ptr<T>();
        T *h_items = output_h->get_element_ptr<T>();
        int16_t *input_cache_items = m_input_cache->get_element_ptr<int16_t>();
        int16_t *hidden_cache_items = m_hidden_cache->get_element_ptr<int16_t>();
        T *x_base = x_items;
        // Batch input projections for unidirectional GRUs.
        // For bidirectional GRUs, enable batching only for int8 on PIE v2,
        // where the optimized multi-vector kernel is available.
        bool batch_input_projection = m_direction_num == 1;
#if CONFIG_PIE_V2_BOOST
        if constexpr (std::is_same_v<T, int8_t>) {
            batch_input_projection = true;
        }
#endif
        if (batch_input_projection && seq_length > m_wx_all_steps) {
            if (seq_length < 0 || m_hidden_size <= 0) {
                ESP_LOGE("GRU", "Invalid GRU cache shape: seq=%d hidden=%d", seq_length, m_hidden_size);
                return;
            }
            const size_t row_elements = 3u * static_cast<size_t>(m_hidden_size);
            const size_t max_elements = std::numeric_limits<size_t>::max() / sizeof(int16_t);
            if (static_cast<size_t>(seq_length) > max_elements / row_elements) {
                ESP_LOGE("GRU", "GRU W*x cache size overflow: seq=%d hidden=%d", seq_length, m_hidden_size);
                return;
            }
            const size_t bytes = static_cast<size_t>(seq_length) * row_elements * sizeof(int16_t);
            int16_t *new_wx_all = (int16_t *)tool::malloc_aligned(bytes, MALLOC_CAP_DEFAULT);
            if (!new_wx_all) {
                ESP_LOGE("GRU", "Failed to allocate %zu bytes for W*x cache", bytes);
                return;
            }
            free(m_wx_all);
            m_wx_all = new_wx_all;
            m_wx_all_steps = seq_length;
        }
        m_reset_state = false;

        const float *__restrict sig_tbl = m_sigmoid_lut->table();
        const int sig_max = m_sigmoid_lut->quant_max();
        const float *__restrict tanh_tbl = m_tanh_lut->table();
        const int tanh_max = m_tanh_lut->quant_max();
        const int H = m_hidden_size;
        const int H2 = 2 * H;
        float rescale = DL_RESCALE(output_y->get_exponent());
        int w_shift = m_gate_exponent - (input_x->exponent + input_w->exponent);
        int r_shift = m_gate_exponent - (m_h_prev->exponent + input_r->exponent);

        auto lut_sig = [sig_tbl, sig_max](int idx) -> float {
            const int mag = idx >= 0 ? idx : -idx;
            const float v = sig_tbl[mag < sig_max ? mag : sig_max];
            return idx >= 0 ? v : (1.0f - v);
        };
        auto lut_tanh = [tanh_tbl, tanh_max](int idx) -> float {
            const int mag = idx >= 0 ? idx : -idx;
            const float v = tanh_tbl[mag < tanh_max ? mag : tanh_max];
            return idx >= 0 ? v : -v;
        };

        for (int di = 0; di < m_direction_num; di++) {
            if (di == 1) {
                x_items = x_items - input_size;
                y_items = y_items - m_hidden_size;
                w_items += 3 * m_hidden_size * input_size;
                r_items += 3 * m_hidden_size * m_hidden_size;
                if (input_b) {
                    wb_items = wb_items + 6 * m_hidden_size;
                    rb_items = wb_items + 3 * m_hidden_size;
                }
                if (reset_hidden_state) {
                    if (!initialize_hidden_state(initial_h, 1)) {
                        return;
                    }
                }
            }

            if (batch_input_projection) {
                // Precompute input projections for all time steps.
                if constexpr (std::is_same_v<T, int8_t>) {
                    base::mat_vecs_dotprod(
                        w_items, x_base, m_wx_all, 3 * m_hidden_size, input_size, seq_length, w_shift);
                } else {
                    base::mat_vecs_dotprod(w_items,
                                           x_base,
                                           m_wx_all,
                                           3 * m_hidden_size,
                                           input_size,
                                           seq_length,
                                           input_size,
                                           3 * m_hidden_size,
                                           w_shift);
                }
            }

            for (int seq = 0; seq < seq_length; seq++) {
                int t = (di == 0) ? seq : seq_length - 1 - seq;
                if (batch_input_projection) {
                    input_cache_items = m_wx_all + t * 3 * m_hidden_size;
                } else {
                    input_cache_items = m_input_cache->get_element_ptr<int16_t>();
                    base::mat_vec_dotprod(w_items, x_items, input_cache_items, 3 * m_hidden_size, input_size, w_shift);
                }
                // R * h_prev
                if constexpr (std::is_same_v<T, int8_t>) {
                    base::mat_vecs_dotprod(
                        r_items, h_prev_items, hidden_cache_items, 3 * m_hidden_size, m_hidden_size, 1, r_shift);
                } else {
                    base::mat_vec_dotprod(
                        r_items, h_prev_items, hidden_cache_items, 3 * m_hidden_size, m_hidden_size, r_shift);
                }

                // Fused bias add + gate activations + hidden state update
                if (input_b) {
                    const int16_t *__restrict ic = input_cache_items;
                    const int16_t *__restrict hc = hidden_cache_items;
                    const int16_t *__restrict wb = wb_items;
                    const int16_t *__restrict rb = rb_items;
                    for (int i = 0; i < H; i++) {
                        const int iz = DL_CLIP((int)ic[i] + (int)wb[i], INT16_MIN, INT16_MAX);
                        const int hz = DL_CLIP((int)hc[i] + (int)rb[i], INT16_MIN, INT16_MAX);
                        const float z = lut_sig(iz + hz);

                        const int ir = DL_CLIP((int)ic[i + H] + (int)wb[i + H], INT16_MIN, INT16_MAX);
                        const int hr = DL_CLIP((int)hc[i + H] + (int)rb[i + H], INT16_MIN, INT16_MAX);
                        const float r = lut_sig(ir + hr);

                        const int in_v = DL_CLIP((int)ic[i + H2] + (int)wb[i + H2], INT16_MIN, INT16_MAX);
                        const int hn_v = DL_CLIP((int)hc[i + H2] + (int)rb[i + H2], INT16_MIN, INT16_MAX);
                        const float n = lut_tanh(tool::round((float)in_v + r * (float)hn_v));

                        const float temp = (1.0f - z) * n * rescale + z * (float)h_prev_items[i];
                        tool::truncate(h_prev_items[i], tool::round(temp));
                        y_items[i] = h_prev_items[i];
                    }
                } else {
                    const int16_t *__restrict ic = input_cache_items;
                    const int16_t *__restrict hc = hidden_cache_items;
                    for (int i = 0; i < H; i++) {
                        const float z = lut_sig((int)ic[i] + (int)hc[i]);
                        const float r = lut_sig((int)ic[i + H] + (int)hc[i + H]);
                        const float n = lut_tanh(tool::round((float)ic[i + H2] + r * (float)hc[i + H2]));
                        const float temp = (1.0f - z) * n * rescale + z * (float)h_prev_items[i];
                        tool::truncate(h_prev_items[i], tool::round(temp));
                        y_items[i] = h_prev_items[i];
                    }
                }

                // Get input and output pointer for next time step
                if (di == 0) {
                    x_items += input_size;
                    y_items += m_hidden_size * m_direction_num;
                } else {
                    x_items -= input_size;
                    y_items -= m_hidden_size * m_direction_num;
                }
            }
            memcpy(h_items, h_prev_items, m_hidden_size * sizeof(T));
            h_items += m_hidden_size;
        }
    }

    __attribute__((noinline)) void forward_batched_float(ModelContext *context, runtime_mode_t mode)
    {
        (void)mode;
        if (m_inputs_index.size() < 3 || m_outputs_index.size() < 2) {
            ESP_LOGE("GRU", "GRU requires at least 3 inputs (X, W, R) and 2 outputs (Y, Y_h)");
            return;
        }
        TensorBase *input_x = context->get_tensor(m_inputs_index[0]); // X
        TensorBase *input_w = context->get_tensor(m_inputs_index[1]); // W
        TensorBase *input_r = context->get_tensor(m_inputs_index[2]); // R
        TensorBase *input_b = nullptr;                                // B
        TensorBase *initial_h = nullptr;                              // initial_h
        if (m_inputs_index.size() > 3) {
            input_b = context->get_tensor(m_inputs_index[3]);
        }
        if (m_inputs_index.size() > 5) {
            initial_h = context->get_tensor(m_inputs_index[5]);
        }
        TensorBase *output_y = context->get_tensor(m_outputs_index[0]); // Y
        TensorBase *output_h = context->get_tensor(m_outputs_index[1]); // Y_h

        int seq_length = 0;
        int batch_size = 0;
        int input_size = 0;
        if (!validate_tensors(input_x,
                              input_w,
                              input_r,
                              input_b,
                              output_y,
                              output_h,
                              DATA_TYPE_FLOAT,
                              DATA_TYPE_FLOAT,
                              seq_length,
                              batch_size,
                              input_size)) {
            return;
        }

        if (!ensure_h_prev(batch_size, 0, DATA_TYPE_FLOAT) || !ensure_float_caches()) {
            return;
        }

        const bool reset_hidden_state = m_reset_state || m_direction_num == 2;

        float *x_items = input_x->get_element_ptr<float>();
        float *w_items = input_w->get_element_ptr<float>();
        float *r_items = input_r->get_element_ptr<float>();
        float *wb_items = input_b ? input_b->get_element_ptr<float>() : nullptr;
        float *h_prev_items = m_h_prev->get_element_ptr<float>();
        float *y_items = output_y->get_element_ptr<float>();
        float *h_items = output_h->get_element_ptr<float>();
        float *input_cache_items = m_input_cache->get_element_ptr<float>();
        float *hidden_cache_items = m_hidden_cache->get_element_ptr<float>();

        float *z_gate = input_cache_items;
        float *r_gate = input_cache_items + m_hidden_size;
        float *n_gate = input_cache_items + 2 * m_hidden_size;

        const int H = m_hidden_size;
        const int rows = 3 * H;
        const int offset = 2 * H;
        for (int di = 0; di < m_direction_num; ++di) {
            if (reset_hidden_state) {
                if (!initialize_batched_hidden_state(initial_h, di, batch_size)) {
                    return;
                }
            }
            float *w_dir =
                w_items + static_cast<size_t>(di) * static_cast<size_t>(rows) * static_cast<size_t>(input_size);
            float *r_dir = r_items + static_cast<size_t>(di) * static_cast<size_t>(rows) * static_cast<size_t>(H);
            float *wb_dir = wb_items ? (wb_items + static_cast<size_t>(di) * 6u * static_cast<size_t>(H)) : nullptr;
            float *rb_dir = wb_dir ? (wb_dir + rows) : nullptr;
            float *h_out_dir =
                h_items + static_cast<size_t>(di) * static_cast<size_t>(batch_size) * static_cast<size_t>(H);

            for (int b = 0; b < batch_size; ++b) {
                float *h_prev_b = h_prev_items + static_cast<size_t>(b) * static_cast<size_t>(H);
                for (int seq = 0; seq < seq_length; ++seq) {
                    const int t = (di == 0) ? seq : (seq_length - 1 - seq);
                    float *x_tb = x_items +
                        (static_cast<size_t>(t) * static_cast<size_t>(batch_size) + static_cast<size_t>(b)) *
                            static_cast<size_t>(input_size);
                    float *y_tdb = y_items +
                        ((static_cast<size_t>(t) * static_cast<size_t>(m_direction_num) + static_cast<size_t>(di)) *
                             static_cast<size_t>(batch_size) +
                         static_cast<size_t>(b)) *
                            static_cast<size_t>(H);

                    base::mat_vec_dotprod(w_dir, x_tb, input_cache_items, rows, input_size, 0);
                    base::mat_vec_dotprod(r_dir, h_prev_b, hidden_cache_items, rows, H, 0);

                    if (wb_dir) {
                        for (int i = 0; i < rows; ++i) {
                            input_cache_items[i] += wb_dir[i];
                            hidden_cache_items[i] += rb_dir[i];
                        }
                    }

                    for (int i = 0; i < offset; ++i) {
                        input_cache_items[i] = math::sigmoid(input_cache_items[i] + hidden_cache_items[i]);
                    }
                    for (int i = 0; i < H; ++i) {
                        n_gate[i] = math::tanh(n_gate[i] + r_gate[i] * hidden_cache_items[i + offset]);
                    }
                    for (int i = 0; i < H; ++i) {
                        h_prev_b[i] = (1.0f - z_gate[i]) * n_gate[i] + z_gate[i] * h_prev_b[i];
                        y_tdb[i] = h_prev_b[i];
                    }
                }
                memcpy(h_out_dir + static_cast<size_t>(b) * static_cast<size_t>(H),
                       h_prev_b,
                       static_cast<size_t>(H) * sizeof(float));
            }
        }
        m_reset_state = false;
    }

    void forward_float(ModelContext *context, runtime_mode_t mode)
    {
        // Get input tensors
        TensorBase *input_x = context->get_tensor(m_inputs_index[0]); // X
        TensorBase *input_w = context->get_tensor(m_inputs_index[1]); // W
        TensorBase *input_r = context->get_tensor(m_inputs_index[2]); // R
        TensorBase *input_b = nullptr;                                // B
        TensorBase *initial_h = nullptr;                              // initial_h
        if (m_inputs_index.size() > 3) {
            input_b = context->get_tensor(m_inputs_index[3]);
        }
        if (m_inputs_index.size() > 5) {
            initial_h = context->get_tensor(m_inputs_index[5]);
        }

        // Get output tensors
        TensorBase *output_y = context->get_tensor(m_outputs_index[0]); // Y
        TensorBase *output_h = context->get_tensor(m_outputs_index[1]); // Y_h

        // Extract dimensions and New variables
        std::vector<int> x_shape = input_x->get_shape();
        if (x_shape.size() != 3 || m_layout != 0 || (m_direction_num != 1 && m_direction_num != 2)) {
            ESP_LOGE("GRU", "Only rank-3 X and layout=0 with forward or bidirectional GRU are supported");
            return;
        }
        if (x_shape[1] != 1) {
            if (x_shape[1] > 1) {
                forward_batched_float(context, mode);
            } else {
                ESP_LOGE("GRU", "Invalid batch_size %d", x_shape[1]);
            }
            return;
        }
        int seq_length = x_shape[0];
        int input_size = x_shape[2];
        if (!m_initialized) {
            // Validate input dimensions
            std::vector<int> w_shape = input_w->get_shape();
            std::vector<int> r_shape = input_r->get_shape();

            if (w_shape.size() != 3 || w_shape[0] != m_direction_num || w_shape[1] != 3 * m_hidden_size ||
                w_shape[2] != input_size) {
                ESP_LOGE("GRU", "Invalid W tensor shape");
                return;
            }

            if (r_shape.size() != 3 || r_shape[0] != m_direction_num || r_shape[1] != 3 * m_hidden_size ||
                r_shape[2] != m_hidden_size) {
                ESP_LOGE("GRU", "Invalid R tensor shape");
                return;
            }

            if (!m_input_cache) {
                m_input_cache = new TensorBase({3 * m_hidden_size}, nullptr);
            }
            if (!m_hidden_cache) {
                m_hidden_cache = new TensorBase({3 * m_hidden_size}, nullptr);
            }
            if (!m_h_prev || m_h_prev_batch != 1) {
                delete m_h_prev;
                m_h_prev = new TensorBase({m_hidden_size}, nullptr);
                m_h_prev_batch = 1;
                m_reset_state = true;
            }
            m_initialized = true;
        }

        // Preserve streaming state across run() calls for the forward direction.
        // Reset the hidden state for bidirectional processing or when requested.
        bool reset_hidden_state = m_reset_state || m_direction_num == 2;

        // Process the sequence. batch_size=1 and layout=0 were validated above.
        float *x_items = input_x->get_element_ptr<float>();
        float *w_items = input_w->get_element_ptr<float>();
        float *r_items = input_r->get_element_ptr<float>();
        float *wb_items = nullptr;
        float *rb_items = nullptr;
        float *h_prev_items = m_h_prev->get_element_ptr<float>();
        if (input_b) {
            wb_items = input_b->get_element_ptr<float>();
            rb_items = wb_items + 3 * m_hidden_size;
        }
        if (reset_hidden_state) {
            if (!initialize_hidden_state(initial_h, 0)) {
                return;
            }
        }
        m_reset_state = false;

        float *y_items = output_y->get_element_ptr<float>();
        float *h_items = output_h->get_element_ptr<float>();

        float *input_cache_items = m_input_cache->get_element_ptr<float>();
        float *hidden_cache_items = m_hidden_cache->get_element_ptr<float>();

        float *z_gate = input_cache_items;
        float *r_gate = input_cache_items + m_hidden_size;
        float *n_gate = input_cache_items + 2 * m_hidden_size;

        for (int di = 0; di < m_direction_num; di++) {
            if (di == 1) {
                x_items = x_items - input_size;
                y_items = y_items - m_hidden_size;
                w_items += 3 * m_hidden_size * input_size;
                r_items += 3 * m_hidden_size * m_hidden_size;
                if (input_b) {
                    wb_items = input_b->get_element_ptr<float>() + 6 * m_hidden_size;
                    rb_items = wb_items + 3 * m_hidden_size;
                }
                if (reset_hidden_state) {
                    if (!initialize_hidden_state(initial_h, 1)) {
                        return;
                    }
                }
            }
            for (int seq = 0; seq < seq_length; seq++) {
                // W * x_t + bias
                // R * h_t + bias
                base::mat_vec_dotprod(w_items, x_items, input_cache_items, 3 * m_hidden_size, input_size, 0);
                base::mat_vec_dotprod(r_items, h_prev_items, hidden_cache_items, 3 * m_hidden_size, m_hidden_size, 0);

                if (input_b) {
                    for (int i = 0; i < 3 * m_hidden_size; i++) {
                        input_cache_items[i] += wb_items[i];
                        hidden_cache_items[i] += rb_items[i];
                    }
                }

                // Compute gates
                for (int i = 0; i < m_hidden_size * 2; i++) {
                    input_cache_items[i] = math::sigmoid(input_cache_items[i] + hidden_cache_items[i]);
                }

                int offset = 2 * m_hidden_size;
                for (int i = 0; i < m_hidden_size; i++) {
                    n_gate[i] = math::tanh(n_gate[i] + r_gate[i] * hidden_cache_items[i + offset]);
                }

                for (int i = 0; i < m_hidden_size; i++) {
                    h_prev_items[i] = (1 - z_gate[i]) * n_gate[i] + z_gate[i] * h_prev_items[i];
                    y_items[i] = h_prev_items[i];
                }

                // Get input and output pointer for next time step
                if (di == 0) {
                    x_items += input_size;
                    y_items += m_hidden_size * m_direction_num;
                } else {
                    x_items -= input_size;
                    y_items -= m_hidden_size * m_direction_num;
                }
            }
            memcpy(h_items, h_prev_items, m_hidden_size * sizeof(float));
            h_items += m_hidden_size;
        }
    }

    static Module *deserialize(fbs::FbsModel *fbs_model, std::string node_name)
    {
        Module *op = nullptr;
        quant_type_t quant_type;
        fbs_model->get_operation_attribute(node_name, "quant_type", quant_type);

        int hidden_size = 0;
        std::string direction = "forward";
        int layout = 0;
        int linear_before_reset = 0;
        int gate_exponent = -8;
        float sigmoid_lut_min = DEFAULT_SIGMOID_LUT_MIN;
        float sigmoid_lut_max = DEFAULT_SIGMOID_LUT_MAX;
        float tanh_lut_min = DEFAULT_TANH_LUT_MIN;
        float tanh_lut_max = DEFAULT_TANH_LUT_MAX;

        fbs_model->get_operation_attribute(node_name, "hidden_size", hidden_size);
        fbs_model->get_operation_attribute(node_name, "direction", direction);
        fbs_model->get_operation_attribute(node_name, "layout", layout);
        fbs_model->get_operation_attribute(node_name, "linear_before_reset", linear_before_reset);
        fbs_model->get_operation_attribute(node_name, "gate_exponent", gate_exponent);
        fbs_model->get_operation_attribute(node_name, "sigmoid_lut_min", sigmoid_lut_min);
        fbs_model->get_operation_attribute(node_name, "sigmoid_lut_max", sigmoid_lut_max);
        fbs_model->get_operation_attribute(node_name, "tanh_lut_min", tanh_lut_min);
        fbs_model->get_operation_attribute(node_name, "tanh_lut_max", tanh_lut_max);

        if (linear_before_reset == 0) {
            ESP_LOGE("GRU", "linear_before_reset must be 1. The GRU implementation is allgned with PyTorch.");
            return op;
        }
        if (direction != "forward" && direction != "bidirectional") {
            ESP_LOGE("GRU", "Only direction=forward or bidirectional is supported, got %s", direction.c_str());
            return op;
        }
        if (layout != 0) {
            ESP_LOGE("GRU", "Only layout=0 is supported, got %d", layout);
            return op;
        }

        if (quant_type == QUANT_TYPE_SYMM_8BIT || quant_type == QUANT_TYPE_SYMM_16BIT ||
            quant_type == QUANT_TYPE_FLOAT32) {
            int direction_num = direction == "bidirectional" ? 2 : 1;
            op = new GRU(node_name.c_str(),
                         hidden_size,
                         direction_num,
                         layout,
                         gate_exponent,
                         MODULE_NON_INPLACE,
                         quant_type,
                         sigmoid_lut_min,
                         sigmoid_lut_max,
                         tanh_lut_min,
                         tanh_lut_max);
        }
        return op;
    }

    void reset() override
    {
        if (m_input_cache != nullptr) {
            m_input_cache->memset(0);
        }
        if (m_hidden_cache != nullptr) {
            m_hidden_cache->memset(0);
        }
        // Buffers stay allocated. The next forward call reseeds m_h_prev from
        // that call's initial_h (or zero), while calls between resets preserve it.
        m_reset_state = true;
    }

    void print() override
    {
        ESP_LOGI("GRU",
                 "hidden_size: %d, direction: %s, layout: %d, gate exponent:%d, quant_type: %s, "
                 "sigmoid_lut:[%.3f, %.3f], tanh_lut:[%.3f, %.3f]",
                 m_hidden_size,
                 (m_direction_num == 2) ? "bidirectional" : "forward",
                 m_layout,
                 m_gate_exponent,
                 quant_type_to_string(quant_type),
                 m_sigmoid_lut_min,
                 m_sigmoid_lut_max,
                 m_tanh_lut_min,
                 m_tanh_lut_max);
    }
};

} // namespace module
} // namespace dl
