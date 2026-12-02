#include "device.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <chrono>
#include <cstring>
#include <map>

namespace py = pybind11;
using TangoUcx::Element;

namespace
{
const std::map<std::string, Element> elements = {
    {"|u1", Element::U8},  {"<u2", Element::U16}, {"<u4", Element::U32}, {"<u8", Element::U64},
    {"|i1", Element::I8},  {"<i2", Element::I16}, {"<i4", Element::I32}, {"<i8", Element::I64},
    {"<f4", Element::F32}, {"<f8", Element::F64}};

void begin(Pipe &pipe, const std::string &dtype, std::vector<std::uint64_t> shape, std::uint32_t field_bytes,
           const std::string &field_dtype)
{
    pipe.begin({elements.at(dtype), std::move(shape), field_bytes, field_dtype});
}

bool publish(Pipe &pipe, py::buffer image, const std::string &fields)
{
    const auto info = image.request();
    py::gil_scoped_release release;
    auto slot = pipe.slot();
    if(!slot)
        return false;
    std::memcpy(slot->payload().data(), info.ptr, slot->payload().size());
    std::memcpy(slot->fields().data(), fields.data(), slot->fields().size());
    std::move(*slot).publish();
    return true;
}

class Subscription
{
  public:
    Subscription(const std::string &upstream, std::uint64_t budget)
    try
    {
        Tango::DeviceProxy proxy(upstream);
        TangoUcx::SubscriptionOptions options;
        options.budget = budget;
        subscription_.emplace(TangoUcx::every(proxy, options));
    }
    catch(const Tango::DevFailed &e)
    {
        throw std::runtime_error(e.errors[0].desc.in());
    }
    // The dtype and shape of the images, and the size and dtype of the fields.
    py::tuple description() const
    {
        const auto &d = subscription_->description();
        for(const auto &[name, element] : elements)
            if(element == d.element && !d.shape.empty())
                return py::make_tuple(name, d.shape, d.field_bytes, d.field_dtype);
        throw py::type_error("the upstream device does not publish images");
    }
    // The next frame's memory and record. The memory stays valid as long as Python refers to it.
    py::object read(double timeout)
    {
        std::optional<TangoUcx::Batch> next;
        {
            py::gil_scoped_release release;
            next = subscription_->read(std::chrono::steady_clock::now() +
                                      std::chrono::microseconds(std::int64_t(timeout * 1e6)));
        }
        if(!next)
            return py::none();
        auto *batch = new TangoUcx::Batch(std::move(*next));
        py::capsule owner(batch, [](void *p) { delete static_cast<TangoUcx::Batch *>(p); });
        const auto pixels = batch->payload(0);
        py::array_t<std::uint8_t> memory({py::ssize_t(pixels.size())}, {py::ssize_t(1)},
                                         reinterpret_cast<const std::uint8_t *>(pixels.data()), owner);
        memory.attr("setflags")(py::arg("write") = false);
        const auto record_bytes = 16 + subscription_->description().field_bytes;
        return py::make_tuple(memory, py::bytes(static_cast<const char *>(batch->records()), record_bytes));
    }
    bool ended() const
    {
        return subscription_->outcome().has_value();
    }
    void close()
    {
        py::gil_scoped_release release;
        subscription_->close(std::chrono::steady_clock::now() + std::chrono::seconds(2));
    }

  private:
    std::optional<TangoUcx::Subscription> subscription_;
};

int serve_python(std::vector<std::string> args, const std::string &class_name, py::function series)
{
    std::vector<char *> argv;
    for(auto &a : args)
        argv.push_back(a.data());
    argv.push_back(nullptr);
    // serve() and its worker threads take the GIL only to call series.
    py::gil_scoped_release release;
    return serve(int(args.size()), argv.data(), class_name.c_str(),
                 [call = series.ptr()](Pipe &pipe)
                 {
                     std::string waiting;
                     {
                         py::gil_scoped_acquire acquire;
                         waiting = py::reinterpret_borrow<py::function>(call)(py::cast(&pipe, py::return_value_policy::reference)).cast<std::string>();
                     }
                     if(!waiting.empty())
                         throw std::runtime_error(waiting);
                 });
}
} // namespace

PYBIND11_MODULE(_device, module)
{
    py::class_<Pipe>(module, "Pipe")
        .def_readonly("budget", &Pipe::budget)
        .def("property", &Pipe::property, py::call_guard<py::gil_scoped_release>())
        .def("begin", &begin, py::call_guard<py::gil_scoped_release>())
        .def("publish", &publish)
        .def("stopping", [](const Pipe &pipe) { return pipe.stop.stop_requested(); });
    py::class_<Subscription>(module, "Subscription")
        .def(py::init<const std::string &, std::uint64_t>(), py::call_guard<py::gil_scoped_release>())
        .def("description", &Subscription::description)
        .def("read", &Subscription::read)
        .def("ended", &Subscription::ended)
        .def("close", &Subscription::close);
    module.def("serve", &serve_python);
}
