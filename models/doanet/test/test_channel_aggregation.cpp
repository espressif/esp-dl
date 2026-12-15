#include "dl_module_channel_aggregation.hpp"
#include "unity.h"

#include <algorithm>
#include <cmath>
#include <cstring>

TEST_CASE("Test dl module API: ChannelAggregation", "[api]")
{
    dl::TensorBase *input = new dl::TensorBase({1, 4, 2, 2}, nullptr, 0, dl::DATA_TYPE_FLOAT);
    dl::TensorBase *output = new dl::TensorBase({1, 4, 2}, nullptr, 0, dl::DATA_TYPE_FLOAT);
    const float values[] = {1, 2, 3, 4, 2, 2, 2, 2, -1, 0, 1, 2, 4, -2, 1, 0};
    memcpy(input->get_element_ptr<float>(), values, sizeof(values));
    dl::module::ChannelAggregation aggregation("aggregation");
    aggregation.run(input, output);
    const float *actual = output->get_element_ptr<float>();
    for (int feature = 0; feature < 2; ++feature) {
        for (int frame = 0; frame < 2; ++frame) {
            float maximum = -INFINITY;
            for (int channel = 0; channel < 4; ++channel) {
                maximum = std::max(maximum, values[channel * 4 + feature * 2 + frame]);
            }
            float exp_sum = 0;
            float weighted_sum = 0;
            float weighted_values[4];
            for (int channel = 0; channel < 4; ++channel) {
                exp_sum += std::exp(values[channel * 4 + feature * 2 + frame] - maximum);
            }
            for (int channel = 0; channel < 4; ++channel) {
                const float value = values[channel * 4 + feature * 2 + frame];
                const float weight = std::exp(value - maximum) / exp_sum;
                weighted_values[channel] = value * weight;
                weighted_sum += weighted_values[channel];
            }
            const float mean = weighted_sum / 4;
            float variance = 0;
            for (float weighted : weighted_values) {
                variance += (weighted - mean) * (weighted - mean);
            }
            variance /= 3;
            TEST_ASSERT_FLOAT_WITHIN(1e-4, weighted_sum, actual[feature * 2 + frame]);
            TEST_ASSERT_FLOAT_WITHIN(1e-4, std::sqrt(variance), actual[(2 + feature) * 2 + frame]);
        }
    }
    delete input;
    delete output;
}
