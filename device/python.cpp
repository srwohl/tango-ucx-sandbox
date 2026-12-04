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

// dtype "bytes" begins an opaque series: frames of 1 to max_payload_bytes bytes, and no shape.
void begin(Pipe &pipe, const std::string &dtype, std::vector<std::uint64_t> shape, std::uint32_t field_bytes,
           const std::string &field_dtype, std::uint64_t max_payload_bytes)
{
    if(dtype == "bytes")
        pipe.begin({Element::Bytes, {}, field_bytes, field_dtype, max_payload_bytes});
    else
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

// A source slot in GPU memory. Python copies the frame to `pointer` on the default CUDA stream, then
// publishes it. An opaque frame's slot is of its length.
struct GpuSlot
{
    TangoUcx::Slot slot;
    std::uintptr_t pointer = 0;
    std::size_t bytes = 0;
    bool opaque = false;

    void publish(const std::string &fields)
    {
        std::memcpy(slot.fields().data(), fields.data(), slot.fields().size());
        py::gil_scoped_release release;
        if(opaque)
            std::move(slot).publish_bytes(bytes);
        else
            std::move(slot).publish();
    }
};

// `bytes` 0 for an array frame, else the length of an opaque one.
py::object gpu_slot(Pipe &pipe, std::size_t bytes)
{
    std::optional<TangoUcx::Slot> slot;
    {
        py::gil_scoped_release release;
        slot = bytes ? pipe.slot(bytes) : pipe.slot();
    }
    if(!slot)
        return py::none();
    auto pointer = reinterpret_cast<std::uintptr_t>(slot->gpu_payload(TangoUcx::GpuStream{}));
    const auto size = bytes ? bytes : slot->payload_bytes();
    return py::cast(GpuSlot{std::move(*slot), pointer, size, bytes != 0});
}

bool publish_bytes(Pipe &pipe, py::buffer data, const std::string &fields)
{
    const auto info = data.request();
    const auto bytes = std::size_t(info.size * info.itemsize);
    py::gil_scoped_release release;
    auto slot = pipe.slot(bytes);
    if(!slot)
        return false;
    std::memcpy(slot->payload().data(), info.ptr, bytes);
    std::memcpy(slot->fields().data(), fields.data(), slot->fields().size());
    std::move(*slot).publish_bytes(bytes);
    return true;
}

// The bslz4 image `data`, then zero to three zero bytes so that the table after it starts at a multiple of 4,
// then the table: where each block's length is, a little-endian uint32 each (bslz4_table). The image is
// walked in the slot, where it was just copied. A malformed image, or a frame longer than the series',
// throws ValueError, and nothing is published.
bool publish_bslz4_indexed(Pipe &pipe, py::buffer data, const std::string &fields, std::size_t itemsize)
{
    const auto info = data.request();
    const auto bytes = std::size_t(info.size * info.itemsize);
    py::gil_scoped_release release;
    const auto table_at = (bytes + 3) / 4 * 4;
    const auto frame = table_at + 4 * bslz4_blocks({static_cast<const std::byte *>(info.ptr), bytes}, itemsize);
    auto slot = pipe.slot(frame);
    if(!slot)
        return false;
    const auto payload = slot->payload();
    if(payload.size() < frame)
        throw std::invalid_argument("a slot of " + std::to_string(payload.size()) + " bytes for a frame of " +
                                    std::to_string(frame));
    std::memcpy(payload.data(), info.ptr, bytes);
    std::memset(payload.data() + bytes, 0, table_at - bytes);
    bslz4_table(payload.first(bytes), itemsize, payload.subspan(table_at, frame - table_at));
    std::memcpy(slot->fields().data(), fields.data(), slot->fields().size());
    std::move(*slot).publish_bytes(frame);
    return true;
}

// The table of publish_bslz4_indexed alone, as a uint32 array.
py::array_t<std::uint32_t> bslz4_table_of(py::buffer data, std::size_t itemsize)
{
    const auto info = data.request();
    const std::span image(static_cast<const std::byte *>(info.ptr), std::size_t(info.size * info.itemsize));
    py::array_t<std::uint32_t> table(py::ssize_t(bslz4_blocks(image, itemsize)));
    bslz4_table(image, itemsize, {reinterpret_cast<std::byte *>(table.mutable_data()), std::size_t(table.nbytes())});
    return table;
}

// One series of an upstream device, joined by the pipe's follower of that device.
class Subscription
{
  public:
    // delivery: every, latest, or pull with `range` frames at each turn. The pipe's gpu: -1 receives
    // into host memory, N into the memory of GPU N. Throws when no series is joined within `timeout`.
    Subscription(Pipe &pipe, const std::string &upstream, const std::string &delivery, std::uint32_t range,
                 double timeout)
    try
    {
        TangoUcx::FollowerOptions options;
        if(delivery == "every")
            options.delivery = TangoUcx::FollowerOptions::Delivery::Every;
        else if(delivery == "latest")
            options.delivery = TangoUcx::FollowerOptions::Delivery::Latest;
        else if(delivery == "pull")
            options.delivery = TangoUcx::FollowerOptions::Delivery::Pull, options.range = range;
        else
            throw std::invalid_argument("delivery is every, latest or pull, not " + delivery);
        options.subscription.budget = pipe.budget;
        options.subscription.gpu = pipe.gpu;
        options.subscription.label = pipe.tango.get_name();
        run_ = pipe.next_run(upstream, options, deadline(timeout));
        if(!run_)
            throw std::runtime_error("no new series of " + upstream);
        subscription_ = run_->subscription();
        number_ = run_->instance_number();
    }
    catch(const Tango::DevFailed &e)
    {
        throw std::runtime_error(e.errors[0].desc.in());
    }
    static std::chrono::steady_clock::time_point deadline(double timeout)
    {
        return std::chrono::steady_clock::now() + std::chrono::microseconds(std::int64_t(timeout * 1e6));
    }
    // Once the last frame has been read: "end" when this session received every frame and the upstream
    // device ended the series after its last; "cancelled" when the device stopped early; "failed".
    // None before.
    py::object outcome() const
    {
        if(!subscription_)
            throw std::logic_error("the subscription is closed");
        auto outcome = subscription_->outcome();
        if(!outcome)
            return py::none();
        return py::str(*outcome == TangoUcx::Outcome::End         ? "end"
                       : *outcome == TangoUcx::Outcome::Cancelled ? "cancelled"
                                                                  : "failed");
    }
    std::uint64_t number() const
    {
        return number_;
    }
    // The dtype and shape of the images, and the size and dtype of the fields.
    py::tuple description() const
    {
        const auto &d = subscription_->description();
        if(d.shape.empty() && d.max_payload_bytes)
            return py::make_tuple("bytes", d.shape, d.field_bytes, d.field_dtype);
        for(const auto &[name, element] : elements)
            if(element == d.element && !d.shape.empty())
                return py::make_tuple(name, d.shape, d.field_bytes, d.field_dtype);
        throw py::type_error("the upstream device does not publish images");
    }
    // The next frame's memory and record. The memory stays valid as long as Python refers to it.
    // In GPU memory: (pointer, bytes, record, owner), the memory staying valid as long as the owner.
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
        if(next->gpu())
        {
            const auto record_bytes = 16 + subscription_->description().field_bytes;
            py::bytes record(static_cast<const char *>(next->records()), record_bytes);
            // Work on the frame is queued on the default CUDA stream; the view ends after it.
            auto *view = new TangoUcx::GpuView(std::move(*next).gpu_view(TangoUcx::GpuStream{}));
            py::capsule owner(view, [](void *p) { delete static_cast<TangoUcx::GpuView *>(p); });
            return py::make_tuple(reinterpret_cast<std::uintptr_t>(view->payload(0)), view->payload_bytes(0),
                                  record, owner);
        }
        auto *batch = new TangoUcx::Batch(std::move(*next));
        py::capsule owner(batch, [](void *p) { delete static_cast<TangoUcx::Batch *>(p); });
        // An opaque frame's payload is as long as the frame.
        const auto pixels = batch->payload(0).first(batch->payload_bytes(0));
        py::array_t<std::uint8_t> memory({py::ssize_t(pixels.size())}, {py::ssize_t(1)},
                                         reinterpret_cast<const std::uint8_t *>(pixels.data()), owner);
        memory.attr("setflags")(py::arg("write") = false);
        const auto record_bytes = 16 + subscription_->description().field_bytes;
        return py::make_tuple(memory, py::bytes(static_cast<const char *>(batch->records()), record_bytes));
    }
    bool ended() const
    {
        return !subscription_ || subscription_->outcome().has_value();
    }
    // Also lets the follower join another series: it holds a few at a time.
    void close()
    {
        if(!run_)
            return;
        py::gil_scoped_release release;
        subscription_->close(std::chrono::steady_clock::now() + std::chrono::seconds(2));
        subscription_ = nullptr;
        run_.reset();
    }

  private:
    std::optional<TangoUcx::Run> run_;
    TangoUcx::Subscription *subscription_ = nullptr;
    std::uint64_t number_ = 0;
};

// settings: (name, first value, low, high, description) each.
int serve_python(std::vector<std::string> args, const std::string &class_name, py::function series,
                 std::vector<std::tuple<std::string, double, double, double, std::string>> settings)
{
    std::vector<Setting> declared;
    for(auto &[name, value, low, high, description] : settings)
        declared.push_back({name, value, low, high, description});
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
                 },
                 std::move(declared));
}
} // namespace

PYBIND11_MODULE(_device, module)
{
    py::class_<Pipe>(module, "Pipe")
        .def_readonly("budget", &Pipe::budget)
        .def_property_readonly("name", [](const Pipe &pipe) { return pipe.tango.get_name(); })
        .def_readonly("gpu", &Pipe::gpu)
        .def("gpu_slot", &gpu_slot, py::arg("bytes") = 0)
        .def("setting", &Pipe::setting)
        .def("property", &Pipe::property, py::call_guard<py::gil_scoped_release>())
        .def("begin", &begin, py::call_guard<py::gil_scoped_release>())
        .def("publish", &publish)
        .def("publish_bytes", &publish_bytes)
        .def("publish_bslz4_indexed", &publish_bslz4_indexed)
        .def("stopping", [](const Pipe &pipe) { return pipe.stop.stop_requested(); });
    py::class_<Subscription>(module, "Subscription")
        .def(py::init<Pipe &, const std::string &, const std::string &, std::uint32_t, double>(),
             py::call_guard<py::gil_scoped_release>())
        .def("description", &Subscription::description)
        .def("outcome", &Subscription::outcome)
        .def_property_readonly("number", &Subscription::number)
        .def("read", &Subscription::read)
        .def("ended", &Subscription::ended)
        .def("close", &Subscription::close);
    py::class_<GpuSlot>(module, "GpuSlot")
        .def_readonly("pointer", &GpuSlot::pointer)
        .def_readonly("bytes", &GpuSlot::bytes)
        .def("publish", &GpuSlot::publish);
    module.def("serve", &serve_python);
    module.def("bslz4_table", &bslz4_table_of);
}
