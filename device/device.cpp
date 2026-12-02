#include "device.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <thread>

using namespace std::chrono_literals;

namespace
{
auto in(std::chrono::milliseconds d)
{
    return std::chrono::steady_clock::now() + d;
}

const char *server_class;
std::function<void(Pipe &)> server_series;

class TangoDevice : public TANGO_BASE_CLASS
{
  public:
    TangoDevice(Tango::DeviceClass *c, const char *name) : TANGO_BASE_CLASS(c, name)
    {
        TangoDevice::init_device();
    }
    ~TangoDevice() override
    {
        TangoDevice::delete_device();
    }
    void init_device() override
    {
        TangoUcx::PublisherLimits limits;
        limits.budget = std::uint64_t(number("budget_mib", 64)) << 20;
        limits.allow_every = true;
        gpu = memory(text("memory", "host"));
        limits.gpu = gpu;
        publisher.emplace(limits);
        TangoUcx::attach_publisher(*this, *publisher);
        set_state(Tango::ON);
        worker = std::jthread([this](std::stop_token stop) { work(stop); });
    }
    std::string text(const char *name, const std::string &otherwise)
    {
        Tango::DbData data{Tango::DbDatum(name)};
        get_db_device()->get_property(data);
        std::string value = otherwise;
        if(!data[0].is_empty())
            data[0] >> value;
        return value;
    }
    // "host" is -1, "cuda:N" is N.
    static int memory(const std::string &value)
    {
        if(value == "host")
            return -1;
        if(value.starts_with("cuda:") && value.size() > 5 &&
           value.find_first_not_of("0123456789", 5) == std::string::npos)
            return std::stoi(value.substr(5));
        throw std::invalid_argument("the property memory is host or cuda:N, not " + value);
    }
    long number(const char *name, long otherwise)
    {
        Tango::DbData data{Tango::DbDatum(name)};
        get_db_device()->get_property(data);
        Tango::DevLong value = Tango::DevLong(otherwise);
        if(!data[0].is_empty())
            data[0] >> value;
        return value;
    }
    void delete_device() override
    {
        worker = {};
        if(publisher)
            TangoUcx::detach_publisher(*this);
        publisher.reset();
    }

    std::atomic<double> delay_ms{0};
    double delay_read = 0;
    int gpu = -1;

  private:
    void work(std::stop_token stop)
    {
        Pipe pipe{*this, *publisher, stop, std::uint64_t(number("budget_mib", 64)) << 20, delay_ms, gpu};
        std::string last;
        auto waiting = [&](const std::string &why)
        {
            if(why != last)
                std::cerr << get_name() << ": waiting. " << why << std::endl;
            last = why;
        };
        while(!stop.stop_requested())
        {
            try
            {
                server_series(pipe);
                last.clear();
            }
            catch(const Tango::DevFailed &e)
            {
                waiting(e.errors[0].desc.in());
            }
            catch(const std::exception &e)
            {
                waiting(e.what());
            }
            publisher->finish();
            std::this_thread::sleep_for(100ms);
        }
    }

    std::optional<TangoUcx::Publisher> publisher;
    std::jthread worker;
};

class DelayAttribute : public Tango::Attr
{
  public:
    DelayAttribute() : Tango::Attr("delay_ms", Tango::DEV_DOUBLE, Tango::READ_WRITE) {}
    void read(Tango::DeviceImpl *d, Tango::Attribute &attribute) override
    {
        auto &device = static_cast<TangoDevice &>(*d);
        device.delay_read = device.delay_ms;
        attribute.set_value(&device.delay_read);
    }
    void write(Tango::DeviceImpl *d, Tango::WAttribute &attribute) override
    {
        Tango::DevDouble value = 0;
        attribute.get_write_value(value);
        static_cast<TangoDevice &>(*d).delay_ms = std::clamp(value, 0., 10000.);
    }
};

class TangoClass : public Tango::DeviceClass
{
  public:
    TangoClass() : Tango::DeviceClass(std::string(server_class)) {}
    void command_factory() override
    {
        TangoUcx::install_ucx_commands(command_list);
    }
    void attribute_factory(std::vector<Tango::Attr *> &attributes) override
    {
        TangoUcx::install_ucx_attributes(attributes);
        attributes.push_back(new DelayAttribute);
    }
    void device_factory(const Tango::DevVarStringArray *names) override
    {
        for(CORBA::ULong i = 0; i < names->length(); ++i)
        {
            device_list.push_back(new TangoDevice(this, (*names)[i]));
            export_device(device_list.back());
        }
    }
};

struct Server : Tango::DServer
{
    using Tango::DServer::DServer;
    void class_factory() override
    {
        add_class(new TangoClass);
    }
};
} // namespace

std::string Pipe::property(const std::string &name)
{
    Tango::DbData data{Tango::DbDatum(name)};
    tango.get_db_device()->get_property(data);
    if(data[0].is_empty())
        throw std::runtime_error("device property '" + name + "' is not set");
    std::string value;
    data[0] >> value;
    return value;
}

void Pipe::begin(const TangoUcx::Description &description)
{
    Tango::DbData data{Tango::DbDatum("start_every")};
    tango.get_db_device()->get_property(data);
    Tango::DevLong subscribers = 1;
    if(!data[0].is_empty())
        data[0] >> subscribers;
    publisher.begin(description);
    for(auto until = in(5s); !stop.stop_requested() && std::chrono::steady_clock::now() < until;)
        if(publisher.ucx_start(std::uint32_t(subscribers), in(200ms)))
            return;
    throw std::runtime_error("nobody subscribed");
}

namespace
{
// The extra time per frame of the delay_ms attribute.
void delay(const Pipe &pipe)
{
    const std::chrono::duration<double, std::milli> extra(pipe.delay_ms.load());
    for(auto until = std::chrono::steady_clock::now() + extra;
        !pipe.stop.stop_requested() && std::chrono::steady_clock::now() < until;)
        std::this_thread::sleep_for(std::min<std::chrono::duration<double, std::milli>>(
            until - std::chrono::steady_clock::now(), std::chrono::milliseconds(50)));
}
} // namespace

std::optional<TangoUcx::Slot> Pipe::slot()
{
    delay(*this);
    while(!stop.stop_requested())
        if(auto slot = publisher.acquire(in(100ms)))
            return slot;
    return {};
}

std::optional<TangoUcx::Slot> Pipe::slot(std::size_t bytes)
{
    delay(*this);
    while(!stop.stop_requested())
        if(auto slot = publisher.acquire(in(100ms), bytes))
            return slot;
    return {};
}

std::optional<TangoUcx::Batch> Pipe::read(TangoUcx::Subscription &subscription)
{
    while(!stop.stop_requested())
    {
        if(auto batch = subscription.read(in(100ms)))
            return batch;
        if(subscription.outcome())
            return {};
    }
    return {};
}

std::span<const Pixel> pixels(const TangoUcx::Batch &batch)
{
    auto bytes = batch.payload(0);
    return {reinterpret_cast<const Pixel *>(bytes.data()), bytes.size() / sizeof(Pixel)};
}

std::span<Pixel> pixels(TangoUcx::Slot &slot)
{
    auto bytes = slot.payload();
    return {reinterpret_cast<Pixel *>(bytes.data()), bytes.size() / sizeof(Pixel)};
}

void copy_fields(const TangoUcx::Batch &from, TangoUcx::Slot &to)
{
    // A record is the frame index and the timestamp, 8 bytes each, then the fields.
    std::memcpy(to.fields().data(), static_cast<const std::byte *>(from.records()) + 16, to.fields().size());
}

int serve(int argc, char *argv[], const char *class_name, std::function<void(Pipe &)> series)
try
{
    server_class = class_name;
    server_series = std::move(series);
    auto *util = Tango::Util::init(argc, argv);
    util->register_dserver_constructor(
        [](Tango::DeviceClass *c, const std::string &name, const std::string &description, Tango::DevState state,
           const std::string &status) -> Tango::DServer *
        { return new Server(c, name.c_str(), description.c_str(), state, status.c_str()); });
    util->set_serial_model(Tango::NO_SYNC);
    util->server_init();
    util->server_run();
    util->server_cleanup();
    return 0;
}
catch(const Tango::DevFailed &e)
{
    Tango::Except::print_exception(e);
    return 1;
}
