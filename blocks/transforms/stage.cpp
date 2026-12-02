// The same stage as stage.py, for frame rates that NumPy cannot keep up with.
#include "device/device.h"

#include <algorithm>
#include <array>
#include <map>
#include <vector>

struct Image
{
    std::span<const Pixel> in;
    std::span<Pixel> out;
    std::size_t height, width; // of in
};

// Subtracts each column's dark level, the median of the top 32 rows, and replaces hot pixels, which
// stand 400 counts above all four of their neighbours.
void correct(Image image)
{
    const auto w = image.width, h = image.height;
    std::vector<float> signal(image.in.size());
    for(std::size_t x = 0; x < w; ++x)
    {
        std::array<Pixel, 32> top;
        for(std::size_t y = 0; y < top.size(); ++y)
            top[y] = image.in[y * w + x];
        std::sort(top.begin(), top.end());
        const float dark = (top[15] + top[16]) / 2.f;
        for(std::size_t i = x; i < signal.size(); i += w)
            signal[i] = image.in[i] - dark;
    }
    for(std::size_t y = 0; y < h; ++y)
        for(std::size_t x = 0; x < w; ++x)
        {
            // A pixel at the edge has its one neighbour twice.
            const float above = signal[(y ? y - 1 : 1) * w + x], below = signal[(y + 1 < h ? y + 1 : h - 2) * w + x];
            const float left = signal[y * w + (x ? x - 1 : 1)], right = signal[y * w + (x + 1 < w ? x + 1 : w - 2)];
            float value = signal[y * w + x];
            if(value > std::max({above, below, left, right}) + 400)
                value = (above + below + left + right) / 4;
            image.out[y * w + x] = Pixel(std::clamp(value, 0.f, 65535.f));
        }
}

// Sums 2 x 2 blocks.
void bin(Image image)
{
    const auto w = image.width;
    for(std::size_t y = 0; y < image.height / 2; ++y)
        for(std::size_t x = 0; x < w / 2; ++x)
        {
            const auto *p = &image.in[2 * y * w + 2 * x];
            image.out[y * (w / 2) + x] = Pixel(std::min(p[0] + p[1] + p[w] + p[w + 1], 65535));
        }
}

struct Transform
{
    void (*run)(Image);
    std::size_t shrink; // the output is this many times smaller in each direction
};
const std::map<std::string, Transform> transforms = {
    {"correct", {correct, 1}},
    {"bin", {bin, 2}},
};

void series(Pipe &pipe)
{
    const auto name = pipe.property("transform");
    const auto transform = transforms.find(name);
    if(transform == transforms.end())
        throw std::runtime_error("there is no transform '" + name + "'");
    const auto [run, shrink] = transform->second;

    Tango::DeviceProxy upstream(pipe.property("upstream"));
    TangoUcx::SubscriptionOptions options;
    options.budget = pipe.budget;
    auto subscription = TangoUcx::every(upstream, options);

    auto description = subscription.description();
    if(description.element != TangoUcx::Element::U16 || description.shape.size() != 2 || description.shape[0] < 32)
        throw std::runtime_error("the upstream frames must be 16-bit images of at least 32 rows");
    const auto height = description.shape[0], width = description.shape[1];
    description.shape = {height / shrink, width / shrink};
    pipe.begin(description);

    while(auto batch = pipe.read(subscription))
    {
        auto slot = pipe.slot();
        if(!slot)
            return;
        run({pixels(*batch), pixels(*slot), height, width});
        copy_fields(*batch, *slot);
        std::move(*slot).publish();
    }
}

int main(int argc, char *argv[])
{
    return serve(argc, argv, "Stage", series);
}
