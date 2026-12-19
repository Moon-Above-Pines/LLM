#include "kernels.cuh"

#include <hip/hip_runtime.h>

#include <cmath>
#include <vector>

namespace {
float *d_inv_freq = nullptr;
float *d_cos_table = nullptr;
float *d_sin_table = nullptr;
}

void init_rope_frequencies(int head_dim, int max_seq_len, float rope_theta,
                           float factor, float low_freq_factor,
                           float high_freq_factor, int original_max_len) {
    const int half_dim = head_dim / 2;
    std::vector<float> inv_freq(half_dim);
    for (int i = 0; i < half_dim; ++i)
        inv_freq[i] = 1.0f / std::pow(rope_theta, (2.0f * i) / head_dim);

    const float low_freq_wavelen = original_max_len / low_freq_factor;
    const float high_freq_wavelen = original_max_len / high_freq_factor;
    std::vector<float> scaled_inv_freq = inv_freq;
    for (int i = 0; i < half_dim; ++i) {
        const float wavelength = 2.0f * static_cast<float>(M_PI) / inv_freq[i];
        if (wavelength > low_freq_wavelen) {
            scaled_inv_freq[i] = inv_freq[i] / factor;
        } else if (wavelength >= high_freq_wavelen) {
            const float smooth =
                (original_max_len / wavelength - low_freq_factor) /
                (high_freq_factor - low_freq_factor);
            scaled_inv_freq[i] = (1.0f - smooth) * (inv_freq[i] / factor) +
                                 smooth * inv_freq[i];
        }
    }

    hipMalloc(&d_inv_freq, half_dim * sizeof(float));
    hipMemcpy(d_inv_freq, scaled_inv_freq.data(), half_dim * sizeof(float),
              hipMemcpyHostToDevice);

    std::vector<float> cos_table(static_cast<size_t>(max_seq_len) * head_dim);
    std::vector<float> sin_table(static_cast<size_t>(max_seq_len) * head_dim);
    for (int pos = 0; pos < max_seq_len; ++pos) {
        for (int i = 0; i < half_dim; ++i) {
            const float angle = pos * scaled_inv_freq[i];
            const float c = std::cos(angle);
            const float s = std::sin(angle);
            cos_table[pos * head_dim + 2 * i] = c;
            cos_table[pos * head_dim + 2 * i + 1] = c;
            sin_table[pos * head_dim + 2 * i] = s;
            sin_table[pos * head_dim + 2 * i + 1] = s;
        }
    }

    hipMalloc(&d_cos_table, static_cast<size_t>(max_seq_len) * head_dim * sizeof(float));
    hipMalloc(&d_sin_table, static_cast<size_t>(max_seq_len) * head_dim * sizeof(float));
    hipMemcpy(d_cos_table, cos_table.data(),
              static_cast<size_t>(max_seq_len) * head_dim * sizeof(float),
              hipMemcpyHostToDevice);
    hipMemcpy(d_sin_table, sin_table.data(),
              static_cast<size_t>(max_seq_len) * head_dim * sizeof(float),
              hipMemcpyHostToDevice);
}

void free_rope_frequencies(void) {
    if (d_inv_freq) {
        hipFree(d_inv_freq);
        d_inv_freq = nullptr;
    }
    if (d_cos_table) {
        hipFree(d_cos_table);
        d_cos_table = nullptr;
    }
    if (d_sin_table) {
        hipFree(d_sin_table);
        d_sin_table = nullptr;
    }
}
