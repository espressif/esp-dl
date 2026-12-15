#include "register.hpp"

#include "dl_module_channel_aggregation.hpp"
#include "dl_module_creator.hpp"

namespace doanet {

void register_private_ops()
{
    auto *creator = dl::module::ModuleCreator::get_instance();
    creator->register_dl_modules();
    creator->register_module("ChannelAggregation", dl::module::ChannelAggregation::deserialize);
}

} // namespace doanet
