#include <cassert>
#include <cmath>
#include <exception>
#include <vector>
#include "hpp/controllers_host.hpp"
#include "probe_control.hpp"

namespace
{
    IoLayout base_layout(const GlobalConfiguration &configuration)
    {
        IoLayout layout;
        layout.set_joint_order(configuration.main_robot_module->ref_joint_order());
        return layout;
    }

    void seed(std::vector<double> &inputs, const IoLayout &layout)
    {
        inputs[layout.input.root_offset() + 2] = 0.8;
        inputs[layout.input.root_offset() + 6] = 1.0;
    }

    bool initialization_throws(const char *path, const IoLayout &layout)
    {
        std::vector<double> inputs(layout.input_size(), 0.0);
        std::vector<double> outputs(layout.output_size(), 0.0);
        seed(inputs, layout);
        try
        {
            ControllersHost host(path, 1, layout);
            host.initialize(inputs, outputs);
        }
        catch (const std::exception &)
        {
            return true;
        }
        return false;
    }
} // namespace

int main(int argc, char **argv)
{
    assert(argc == 2);
    const GlobalConfiguration configuration(argv[1]);

    auto layout                     = base_layout(configuration);
    layout.input.datastore_scalar   = {"set_support_foot"};
    layout.output.datastore_scalar  = {"mc_mjlab::support_foot", "pd_gains_checksum"};
    layout.output.datastore_vector3 = {"mc_mjlab::planned_zmp", "mc_mjlab::control_com", "mc_mjlab::control_com_vel"};

    std::vector<double> inputs(layout.input_size(), 0.0);
    std::vector<double> outputs(layout.output_size(), 0.0);
    seed(inputs, layout);

    const auto vectors      = layout.output.datastore_vector3_offset();
    const auto support_foot = layout.output.datastore_scalar_offset();
    const auto command      = layout.input.datastore_scalar_offset();

    ControllersHost host(argv[1], 1, layout);
    host.initialize(inputs, outputs);

    assert(outputs[vectors + 5] > 0.1);
    assert(outputs[vectors + 2] == 0.0);
    for (std::size_t axis = 0; axis < 2; ++axis)
        assert(std::abs(outputs[vectors + axis] - outputs[vectors + 3 + axis]) < 1e-12);
    for (std::size_t axis = 0; axis < 3; ++axis) assert(std::abs(outputs[vectors + 6 + axis]) < 1e-9);
    assert(outputs[support_foot] == 1.0);
    assert(outputs[support_foot + 1] == -1.0);

    inputs[command] = 0.0;
    host.step();
    assert(outputs[support_foot] == 0.0);
    inputs[command] = 1.0;
    host.step();
    assert(outputs[support_foot] == 1.0);

    // The controller is rebuilt on reset, so the entries have to be registered again.
    host.reset();
    inputs[command] = 0.0;
    host.step();
    assert(outputs[support_foot] == 0.0);
    assert(outputs[layout.output.status_offset()] == static_cast<double>(OutputLayout::OK));

    inputs[command] = -1.0;
    host.step();
    assert(outputs[layout.output.status_offset()] == static_cast<double>(OutputLayout::WORKER_FAILED));

    // mc_mujoco's gains calls, registered again on every controller build.
    auto gains                    = base_layout(configuration);
    gains.output.datastore_scalar = {"pd_gains_checksum"};
    gains.pd_kp.assign(gains.input.joint_order.size(), 0.0);
    gains.pd_kd.assign(gains.input.joint_order.size(), 0.0);
    gains.pd_kp.front() = 300.0;
    gains.pd_kd.back()  = 3.0;
    {
        std::vector<double> gain_inputs(gains.input_size(), 0.0);
        std::vector<double> gain_outputs(gains.output_size(), 0.0);
        seed(gain_inputs, gains);
        ControllersHost gain_host(argv[1], 1, gains);
        gain_host.initialize(gain_inputs, gain_outputs);
        const auto checksum = gains.output.datastore_scalar_offset();
        assert(gain_outputs[checksum] == 306.0);
        gain_host.reset();
        gain_host.step();
        assert(gain_outputs[checksum] == 306.0);
    }
    gains.pd_kd.pop_back();
    assert(initialization_throws(argv[1], gains));

    auto unknown                     = base_layout(configuration);
    unknown.output.datastore_vector3 = {"mc_mjlab::not_a_function"};
    assert(initialization_throws(argv[1], unknown));

    auto conflict                            = base_layout(configuration);
    conflict.output.datastore_vector3        = {"mc_mjlab::control_com"};
    ProbeControl::instance().decoy_datastore = true;
    assert(initialization_throws(argv[1], conflict));
    ProbeControl::instance().decoy_datastore = false;
}
