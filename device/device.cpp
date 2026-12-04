#include "device.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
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
std::vector<Setting> server_settings;

std::string quoted(const std::string &text)
{
    std::string out = "\"";
    for(char c : text)
        out += c == '"' || c == '\\' ? std::string("\\") + c : std::string(1, c);
    return out + "\"";
}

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
        for(const auto &s : server_settings)
        {
            const auto first = text(s.name.c_str(), "");
            values[s.name] = std::clamp(first.empty() ? s.value : std::stod(first), s.low, s.high);
        }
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

    double get(const std::string &name)
    {
        std::lock_guard hold(lock);
        return values.at(name);
    }
    void set(const std::string &name, double value)
    {
        std::lock_guard hold(lock);
        values.at(name) = value;
    }
    // The settings with their values and ranges, as JSON for the live view.
    std::string settings()
    {
        std::ostringstream out;
        out << "[";
        for(std::size_t i = 0; i < server_settings.size(); ++i)
        {
            const auto &s = server_settings[i];
            out << (i ? "," : "") << "{\"name\":" << quoted(s.name) << ",\"value\":" << get(s.name)
                << ",\"low\":" << s.low << ",\"high\":" << s.high << ",\"description\":" << quoted(s.description)
                << "}";
        }
        out << "]";
        return out.str();
    }

    std::map<std::string, double> reads; // what a read of each setting attribute returns
    std::string settings_read;
    char *settings_pointer = nullptr;
    int gpu = -1;

  private:
    void work(std::stop_token stop)
    {
        Pipe pipe{*this, *publisher, stop, std::uint64_t(number("budget_mib", 64)) << 20, gpu};
        std::string last;
        auto waiting = [&](const std::string &why)
        {
            if(why != last)
                std::cerr << get_name() << ": waiting. " << why << std::endl;
            last = why;
        };
        while(!stop.stop_requested())
        {
            bool completed = false;
            try
            {
                server_series(pipe);
                completed = !stop.stop_requested();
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
            // Its followers' sessions end with this: whether the series ran to its end.
            publisher->finish(completed ? TangoUcx::Outcome::End : TangoUcx::Outcome::Cancelled);
            if(!completed) // tried again after a pause; a completed series is followed by the next at once
                std::this_thread::sleep_for(100ms);
        }
    }

    std::optional<TangoUcx::Publisher> publisher;
    std::jthread worker;
    std::mutex lock;
    std::map<std::string, double> values; // of the settings
};

class SettingAttribute : public Tango::Attr
{
  public:
    explicit SettingAttribute(const Setting &s) : Tango::Attr(s.name.c_str(), Tango::DEV_DOUBLE, Tango::READ_WRITE), s(s)
    {
        Tango::UserDefaultAttrProp properties;
        properties.set_min_value(std::to_string(s.low).c_str());
        properties.set_max_value(std::to_string(s.high).c_str());
        properties.set_description(s.description.c_str());
        set_default_properties(properties);
    }
    void read(Tango::DeviceImpl *d, Tango::Attribute &attribute) override
    {
        auto &device = static_cast<TangoDevice &>(*d);
        auto &value = device.reads[s.name];
        value = device.get(s.name);
        attribute.set_value(&value);
    }
    void write(Tango::DeviceImpl *d, Tango::WAttribute &attribute) override
    {
        Tango::DevDouble value = 0;
        attribute.get_write_value(value);
        static_cast<TangoDevice &>(*d).set(s.name, std::clamp(value, s.low, s.high));
    }

  private:
    Setting s;
};

class SettingsAttribute : public Tango::Attr
{
  public:
    SettingsAttribute() : Tango::Attr("Settings", Tango::DEV_STRING, Tango::READ) {}
    void read(Tango::DeviceImpl *d, Tango::Attribute &attribute) override
    {
        auto &device = static_cast<TangoDevice &>(*d);
        device.settings_read = device.settings();
        device.settings_pointer = device.settings_read.data();
        attribute.set_value(&device.settings_pointer);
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
        for(const auto &s : server_settings)
            attributes.push_back(new SettingAttribute(s));
        attributes.push_back(new SettingsAttribute);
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

double Pipe::setting(const std::string &name) const
{
    return static_cast<TangoDevice &>(tango).get(name);
}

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
    const std::chrono::duration<double, std::milli> extra(pipe.setting("delay_ms"));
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

std::optional<TangoUcx::Run> Pipe::next_run(const std::string &upstream, const TangoUcx::FollowerOptions &options,
                                            std::chrono::steady_clock::time_point deadline)
{
    auto follower = followers.map.find(upstream);
    if(follower == followers.map.end())
    {
        Tango::DeviceProxy proxy(upstream);
        follower = followers.map.try_emplace(upstream, proxy, options).first;
    }
    while(!stop.stop_requested())
    {
        auto run = follower->second.next(std::min(deadline, std::chrono::steady_clock::now() + 100ms));
        if(run && run->subscription())
            return run;
        if(run)
            std::cerr << tango.get_name() << ": missed series " << run->instance_number() << " of " << upstream
                      << ": " << run->missed() << std::endl;
        else if(std::chrono::steady_clock::now() >= deadline)
            break;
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

namespace
{
std::uint64_t big_endian(const std::byte *p, int bytes)
{
    std::uint64_t value = 0;
    for(int i = 0; i < bytes; ++i)
        value = value << 8 | std::uint64_t(p[i]);
    return value;
}
} // namespace

std::size_t bslz4_blocks(std::span<const std::byte> data, std::size_t itemsize)
{
    if(data.size() < 12)
        throw std::invalid_argument("a bslz4 image of " + std::to_string(data.size()) + " bytes has no header");
    const auto decoded = big_endian(data.data(), 8), block_bytes = big_endian(data.data() + 8, 4);
    if(!itemsize || !block_bytes || block_bytes % itemsize || decoded % itemsize)
        throw std::invalid_argument("a bslz4 image of " + std::to_string(decoded) + " bytes in blocks of " +
                                    std::to_string(block_bytes) + " is not made of " + std::to_string(itemsize) +
                                    "-byte elements");
    const auto elements = decoded / itemsize, block = block_bytes / itemsize;
    const auto remainder = elements % block;
    return elements / block + (remainder - remainder % 8 > 0);
}

void bslz4_table(std::span<const std::byte> data, std::size_t itemsize, std::span<std::byte> table)
{
    const auto blocks = bslz4_blocks(data, itemsize);
    if(table.size() != 4 * blocks)
        throw std::invalid_argument("a table of " + std::to_string(table.size()) + " bytes for " +
                                    std::to_string(blocks) + " blocks");
    if(data.size() > UINT32_MAX)
        throw std::invalid_argument("a bslz4 image of more than 4 GiB");
    std::uint64_t at = 12;
    for(std::size_t b = 0; b < blocks; ++b)
    {
        if(at + 4 > data.size() || at + 4 + big_endian(data.data() + at, 4) > data.size())
            throw std::invalid_argument("block " + std::to_string(b) + " of a bslz4 image runs past its end");
        for(int i = 0; i < 4; ++i)
            table[4 * b + i] = std::byte(at >> 8 * i & 0xff);
        at += 4 + big_endian(data.data() + at, 4);
    }
    // What the blocks do not hold, fewer than 8 elements, follows raw.
    const auto elements = big_endian(data.data(), 8) / itemsize, block = big_endian(data.data() + 8, 4) / itemsize;
    if(at + elements % block % 8 * itemsize > data.size())
        throw std::invalid_argument("the last elements of a bslz4 image run past its end");
}

int serve(int argc, char *argv[], const char *class_name, std::function<void(Pipe &)> series,
          std::vector<Setting> settings)
try
{
    server_class = class_name;
    server_series = std::move(series);
    server_settings = {{"delay_ms", 0, 0, 1000, "extra time per frame, in milliseconds"}};
    server_settings.insert(server_settings.end(), settings.begin(), settings.end());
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
