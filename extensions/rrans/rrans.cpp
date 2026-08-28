#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {
constexpr uint32_t kScaleBits = 16;
constexpr uint32_t kScale = 1u << kScaleBits;
constexpr uint32_t kRansL = 1u << 23;

void validate_cdf(const torch::Tensor& cdf) {
    TORCH_CHECK(cdf.device().is_cpu(), "CDF must be on CPU");
    TORCH_CHECK(cdf.scalar_type() == torch::kInt32, "CDF must be int32");
    TORCH_CHECK(cdf.dim() == 1 && cdf.numel() >= 2, "CDF must be one-dimensional");
    auto data = cdf.contiguous().data_ptr<int32_t>();
    TORCH_CHECK(data[0] == 0 && data[cdf.numel() - 1] == static_cast<int32_t>(kScale),
                "CDF endpoints must be 0 and 65536");
    for (int64_t i = 1; i < cdf.numel(); ++i) {
        TORCH_CHECK(data[i] > data[i - 1], "CDF frequencies must be positive");
    }
}
}  // namespace

torch::Tensor encode_static(torch::Tensor symbols, torch::Tensor cdf) {
    validate_cdf(cdf);
    TORCH_CHECK(symbols.device().is_cpu(), "symbols must be on CPU");
    TORCH_CHECK(symbols.scalar_type() == torch::kInt32, "symbols must be int32");
    symbols = symbols.contiguous().view(-1);
    cdf = cdf.contiguous();
    const auto* symbol_data = symbols.data_ptr<int32_t>();
    const auto* cdf_data = cdf.data_ptr<int32_t>();
    const int32_t alphabet = static_cast<int32_t>(cdf.numel() - 1);
    uint32_t state = kRansL;
    std::vector<uint8_t> renorm;
    renorm.reserve(static_cast<size_t>(symbols.numel()));
    for (int64_t i = symbols.numel(); i-- > 0;) {
        const int32_t symbol = symbol_data[i];
        TORCH_CHECK(symbol >= 0 && symbol < alphabet, "symbol outside CDF alphabet");
        const uint32_t start = static_cast<uint32_t>(cdf_data[symbol]);
        const uint32_t freq = static_cast<uint32_t>(cdf_data[symbol + 1] - cdf_data[symbol]);
        const uint32_t x_max = ((kRansL >> kScaleBits) << 8) * freq;
        while (state >= x_max) {
            renorm.push_back(static_cast<uint8_t>(state & 0xffu));
            state >>= 8;
        }
        state = ((state / freq) << kScaleBits) + (state % freq) + start;
    }
    std::vector<uint8_t> output;
    output.reserve(4 + renorm.size());
    for (int shift = 0; shift < 32; shift += 8) {
        output.push_back(static_cast<uint8_t>((state >> shift) & 0xffu));
    }
    output.insert(output.end(), renorm.rbegin(), renorm.rend());
    auto result = torch::empty({static_cast<int64_t>(output.size())}, torch::dtype(torch::kUInt8));
    std::copy(output.begin(), output.end(), result.data_ptr<uint8_t>());
    return result;
}

torch::Tensor decode_static(torch::Tensor payload, torch::Tensor cdf, int64_t n_symbols) {
    validate_cdf(cdf);
    TORCH_CHECK(payload.device().is_cpu(), "payload must be on CPU");
    TORCH_CHECK(payload.scalar_type() == torch::kUInt8, "payload must be uint8");
    TORCH_CHECK(n_symbols >= 0, "negative symbol count");
    payload = payload.contiguous().view(-1);
    cdf = cdf.contiguous();
    TORCH_CHECK(payload.numel() >= 4, "truncated rANS state");
    const auto* bytes = payload.data_ptr<uint8_t>();
    const auto* cdf_data = cdf.data_ptr<int32_t>();
    const int64_t alphabet = cdf.numel() - 1;
    uint32_t state = 0;
    for (int shift = 0; shift < 32; shift += 8) {
        state |= static_cast<uint32_t>(bytes[shift / 8]) << shift;
    }
    int64_t offset = 4;
    auto result = torch::empty({n_symbols}, torch::dtype(torch::kInt32));
    auto* output = result.data_ptr<int32_t>();
    for (int64_t i = 0; i < n_symbols; ++i) {
        const uint32_t cumulative = state & (kScale - 1u);
        const int32_t* upper = std::upper_bound(cdf_data, cdf_data + alphabet + 1,
                                                static_cast<int32_t>(cumulative));
        const int64_t symbol = static_cast<int64_t>(upper - cdf_data) - 1;
        TORCH_CHECK(symbol >= 0 && symbol < alphabet, "invalid rANS cumulative frequency");
        output[i] = static_cast<int32_t>(symbol);
        const uint32_t start = static_cast<uint32_t>(cdf_data[symbol]);
        const uint32_t freq = static_cast<uint32_t>(cdf_data[symbol + 1] - cdf_data[symbol]);
        state = freq * (state >> kScaleBits) + cumulative - start;
        while (state < kRansL) {
            TORCH_CHECK(offset < payload.numel(), "truncated rANS renormalization bytes");
            state = (state << 8) | static_cast<uint32_t>(bytes[offset++]);
        }
    }
    TORCH_CHECK(offset == payload.numel(), "trailing bytes in rANS payload");
    return result;
}

torch::Tensor encode_dynamic(torch::Tensor symbols, torch::Tensor cdfs) {
    TORCH_CHECK(cdfs.device().is_cpu() && cdfs.scalar_type() == torch::kInt32,
                "CDFs must be CPU int32");
    TORCH_CHECK(cdfs.dim() == 2, "dynamic CDFs must be [N, A+1]");
    symbols = symbols.contiguous().view(-1);
    cdfs = cdfs.contiguous();
    TORCH_CHECK(symbols.device().is_cpu() && symbols.scalar_type() == torch::kInt32,
                "symbols must be CPU int32");
    TORCH_CHECK(symbols.numel() == cdfs.size(0), "one CDF row is required per symbol");
    const auto* symbol_data = symbols.data_ptr<int32_t>();
    const auto* cdf_data = cdfs.data_ptr<int32_t>();
    const int64_t stride = cdfs.size(1);
    uint32_t state = kRansL;
    std::vector<uint8_t> renorm;
    for (int64_t i = symbols.numel(); i-- > 0;) {
        const int32_t symbol = symbol_data[i];
        TORCH_CHECK(symbol >= 0 && symbol + 1 < stride, "dynamic symbol outside alphabet");
        const int32_t* row = cdf_data + i * stride;
        const uint32_t start = static_cast<uint32_t>(row[symbol]);
        const uint32_t freq = static_cast<uint32_t>(row[symbol + 1] - row[symbol]);
        TORCH_CHECK(row[0] == 0 && row[stride - 1] == static_cast<int32_t>(kScale) && freq > 0,
                    "invalid dynamic CDF row");
        const uint32_t x_max = ((kRansL >> kScaleBits) << 8) * freq;
        while (state >= x_max) { renorm.push_back(state & 0xffu); state >>= 8; }
        state = ((state / freq) << kScaleBits) + (state % freq) + start;
    }
    std::vector<uint8_t> output;
    for (int shift = 0; shift < 32; shift += 8) output.push_back((state >> shift) & 0xffu);
    output.insert(output.end(), renorm.rbegin(), renorm.rend());
    auto result = torch::empty({static_cast<int64_t>(output.size())}, torch::dtype(torch::kUInt8));
    std::copy(output.begin(), output.end(), result.data_ptr<uint8_t>());
    return result;
}

torch::Tensor decode_dynamic(torch::Tensor payload, torch::Tensor cdfs) {
    TORCH_CHECK(cdfs.device().is_cpu() && cdfs.scalar_type() == torch::kInt32 && cdfs.dim() == 2,
                "CDFs must be CPU int32 [N, A+1]");
    payload = payload.contiguous().view(-1); cdfs = cdfs.contiguous();
    TORCH_CHECK(payload.device().is_cpu() && payload.scalar_type() == torch::kUInt8 && payload.numel() >= 4,
                "invalid dynamic rANS payload");
    const auto* bytes = payload.data_ptr<uint8_t>();
    const auto* cdf_data = cdfs.data_ptr<int32_t>();
    const int64_t stride = cdfs.size(1);
    uint32_t state = 0;
    for (int shift = 0; shift < 32; shift += 8) state |= static_cast<uint32_t>(bytes[shift / 8]) << shift;
    int64_t offset = 4;
    auto result = torch::empty({cdfs.size(0)}, torch::dtype(torch::kInt32));
    auto* output = result.data_ptr<int32_t>();
    for (int64_t i = 0; i < cdfs.size(0); ++i) {
        const int32_t* row = cdf_data + i * stride;
        TORCH_CHECK(row[0] == 0 && row[stride - 1] == static_cast<int32_t>(kScale), "invalid dynamic CDF row");
        const uint32_t cumulative = state & (kScale - 1u);
        const int32_t* upper = std::upper_bound(row, row + stride, static_cast<int32_t>(cumulative));
        const int64_t symbol = upper - row - 1;
        TORCH_CHECK(symbol >= 0 && symbol + 1 < stride, "invalid dynamic cumulative frequency");
        output[i] = symbol;
        const uint32_t start = row[symbol];
        const uint32_t freq = row[symbol + 1] - row[symbol];
        state = freq * (state >> kScaleBits) + cumulative - start;
        while (state < kRansL) {
            TORCH_CHECK(offset < payload.numel(), "truncated dynamic rANS payload");
            state = (state << 8) | bytes[offset++];
        }
    }
    TORCH_CHECK(offset == payload.numel(), "trailing dynamic rANS bytes");
    return result;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("encode_static", &encode_static, "Encode a static-CDF rANS stream");
    module.def("decode_static", &decode_static, "Decode a static-CDF rANS stream");
    module.def("encode_dynamic", &encode_dynamic, "Encode per-symbol CDF rANS");
    module.def("decode_dynamic", &decode_dynamic, "Decode per-symbol CDF rANS");
}
