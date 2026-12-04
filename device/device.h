#pragma once

#include <tango-ucx/tango.h>

#include <tango/tango.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <vector>

// A number that can be changed while the device runs, from the live view or any Tango client: a
// writable attribute of that name. A device property of that name sets its first value.
struct Setting
{
    std::string name;
    double value, low, high;
    std::string description;
};

// The followers of a pipe's upstream devices, by name, with the options of the first call. Not
// copyable, which std::map does not admit: pybind11 would otherwise try to copy a Pipe.
struct Followers
{
    Followers() = default;
    Followers(const Followers &) = delete;
    Followers &operator=(const Followers &) = delete;
    std::map<std::string, TangoUcx::Follower> map;
};

struct Pipe
{
    Tango::DeviceImpl &tango;
    TangoUcx::Publisher &publisher;
    std::stop_token stop;
    std::uint64_t budget; // bytes of source slots, and of each receive ring
    int gpu; // the device property memory: -1 for host, N for cuda:N. Source slots and receive rings are there.

    std::string property(const std::string &name);
    // The current value of a setting, such as delay_ms, the extra time per frame that every device has.
    double setting(const std::string &name) const;
    // Starts a new series once `start_every` (a device property, 1 by default) every subscribers
    // have joined. Throws if they do not.
    void begin(const TangoUcx::Description &description);
    // Waits for a free slot. Empty only when the device is stopping.
    std::optional<TangoUcx::Slot> slot();
    // The same for an opaque series: a slot of `bytes`, at most the series' max_payload_bytes.
    std::optional<TangoUcx::Slot> slot(std::size_t bytes);
    // Waits for the next batch. Empty at the end of the series or when the device is stopping.
    std::optional<TangoUcx::Batch> read(TangoUcx::Subscription &subscription);
    // The next series of `upstream` that this device joined. A follower joins each one as it begins,
    // while this device may still work on the last, so the upstream device need not wait for it. A
    // series it could not join is logged and skipped. Empty at the deadline or when stopping.
    std::optional<TangoUcx::Run> next_run(const std::string &upstream, const TangoUcx::FollowerOptions &options,
                                          std::chrono::steady_clock::time_point deadline);
    Followers followers;
};

using Pixel = std::uint16_t;
std::span<const Pixel> pixels(const TangoUcx::Batch &batch);
std::span<Pixel> pixels(TangoUcx::Slot &slot);
void copy_fields(const TangoUcx::Batch &from, TangoUcx::Slot &to);

// bslz4, as an EIGER sends each image: the decoded size (8 bytes) and the block size in bytes (4),
// big-endian; then each block as a 4-byte big-endian length and its LZ4 data. A block holds block size /
// itemsize elements, the last one what remains rounded down to a multiple of 8 elements, if that is not
// nothing; the last few elements follow raw.
// The blocks of the bslz4 image `data`. Throws std::invalid_argument when its header is short, or its
// sizes are not whole elements of `itemsize` bytes.
std::size_t bslz4_blocks(std::span<const std::byte> data, std::size_t itemsize);
// Writes to `table`, 4 bytes a block, where each block's length is, counted from the start of `data`, as
// a little-endian uint32. Throws std::invalid_argument when a block, or the raw elements after the
// blocks, run past the end of `data`, or `table` has not 4 bytes a block.
void bslz4_table(std::span<const std::byte> data, std::size_t itemsize, std::span<std::byte> table);

// Runs a Tango server whose devices call series() again and again, once per series. Its devices have
// the settings, after delay_ms.
int serve(int argc, char *argv[], const char *class_name, std::function<void(Pipe &)> series,
          std::vector<Setting> settings = {});
