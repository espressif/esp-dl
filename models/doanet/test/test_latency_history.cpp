#include <memory>

#include "unity.h"

#define private public
#include "gi_doa_stream.hpp"
#undef private

TEST_CASE("Test GiDoaStream bounded latency history", "[op][doanet]")
{
    dl::Model model;
    dl::TensorBase audio({1, 4, 514, 9}, nullptr, -11, dl::DATA_TYPE_INT16);
    dl::TensorBase mpe({1, 4, 128}, nullptr, -17, dl::DATA_TYPE_INT16);
    dl::TensorBase output({1, 360, 9}, nullptr, -15, dl::DATA_TYPE_INT16);
    model.get_inputs()["audio"] = &audio;
    model.get_inputs()["mpe"] = &mpe;
    model.get_outputs()["out"] = &output;
    auto stream = std::make_unique<doanet::GiDoaStream>(&model);

    int64_t expected_total = 0;
    for (int64_t index = 0; index < 5000; ++index) {
        stream->record_latency(index, index * 2);
        expected_total += index * 3;
    }
    TEST_ASSERT_EQUAL_UINT32(doanet::GiDoaStream::kMaxLatencySamples, stream->latencies_.size());
    TEST_ASSERT_EQUAL_UINT32(doanet::GiDoaStream::kMaxLatencySamples, stream->frontend_latencies_.size());
    TEST_ASSERT_EQUAL_UINT32(3976, stream->frontend_latencies_.front());
    TEST_ASSERT_EQUAL_UINT32(7952, stream->latencies_.front());
    TEST_ASSERT_EQUAL_UINT32(4999, stream->frontend_latencies_.back());
    TEST_ASSERT_EQUAL_UINT32(9998, stream->latencies_.back());
    TEST_ASSERT_EQUAL_UINT32(expected_total, stream->total_latency_us());

    stream->print_latency_report();
    stream->reset();
    TEST_ASSERT_TRUE(stream->latencies_.empty());
    TEST_ASSERT_TRUE(stream->frontend_latencies_.empty());
    TEST_ASSERT_EQUAL_UINT32(0, stream->total_latency_us());
}
