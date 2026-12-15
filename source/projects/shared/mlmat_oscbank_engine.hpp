/// @file
/// @ingroup
/// @copyright Copyright 2026 Todd Ingalls. All rights reserved.
/// @license  Use of this source code is governed by the MIT License found in the License.md file.


#pragma once

#include "c74_min.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

namespace mlmat {

class oscbank_engine
{
public:
    static constexpr long VECTOR_TARGET_BLOCK = 32;

    struct Oscillator {
        double phase = 0.0;
        double phase_inc = 0.0;
        double amp = 0.0;
        double freq = 0.0;  // for the per-block target computation
    };

    struct BankData {
        size_t frames = 0;
        size_t columns = 0;
        std::vector<double> amps;   // [frame * columns + column]
        std::vector<double> freqs;
    };

    // trying to deal with issue when matrix might change in middle of read
    struct Snapshot {
        std::shared_ptr<const BankData> bank;
        std::vector<size_t> active_list;  // ascending: the @count-selected columns (all when 0)
        std::vector<Oscillator> osc;      // audio-thread state, carried across flips
    };

    oscbank_engine()
    {
        init_sine_table();
    }

    Snapshot& acquire()
    {
        const int si = m_active_snap.load(std::memory_order_acquire);
        m_in_use_snap.store(si, std::memory_order_release);
        return m_snap[si];
    }

    std::string matrix_input(const c74::max::t_symbol* name, size_t n_count)
    {
        using namespace c74::max;

        auto matrix = static_cast<t_object*>(jit_object_findregistered(const_cast<t_symbol*>(name)));
        if (!matrix)
            return "matrix " + std::string(name->s_name) + " not found.";

        t_jit_matrix_info minfo;
        object_method(matrix, _jit_sym_getinfo, &minfo);

        if (minfo.dimcount != 2)
            return "input matrix must be 2d (frames x columns), received "
                 + std::to_string(minfo.dimcount) + "d.";
        if (minfo.planecount != 2 && minfo.planecount != 3)
            return "input matrix must have 2 or 3 planes, received "
                 + std::to_string(minfo.planecount) + ".";
        if (minfo.type != _jit_sym_float32 && minfo.type != _jit_sym_float64)
            return "input matrix must be float32 or float64.";

        t_object* src = static_cast<t_object*>(matrix);
        if (minfo.type != _jit_sym_float64) {
            t_jit_matrix_info dest_info = minfo;
            dest_info.type = _jit_sym_float64;
            src = static_cast<t_object*>(jit_object_new(_jit_sym_jit_matrix, &dest_info));
            if (src)
                object_method(src, _jit_sym_frommatrix, matrix, nullptr);
        }

        object_method(src, _jit_sym_getinfo, &minfo);
        uchar* data = nullptr;
        object_method(src, _jit_sym_getdata, &data);
        if (!data) {
            if (src != static_cast<t_object*>(matrix))
                jit_object_free(src);
            return "matrix has no data.";
        }

        auto b = std::make_shared<BankData>();
        b->frames = static_cast<size_t>(minfo.dim[0]);
        b->columns = static_cast<size_t>(minfo.dim[1]);
        b->amps.resize(b->frames * b->columns);
        b->freqs.resize(b->frames * b->columns);
        const bool is64 = (minfo.type == _jit_sym_float64);

        // copy: plane 0 = amplitudes, plane 1 = frequencies (third ignored)
        for (size_t f = 0; f < b->frames; ++f) {
            uchar* row = data + f * minfo.dimstride[0];
            for (size_t k = 0; k < b->columns; ++k) {
                uchar* ip = row + k * minfo.dimstride[1];
                if (is64) {
                    b->amps[f * b->columns + k] = reinterpret_cast<const double*>(ip)[0];
                    b->freqs[f * b->columns + k] = reinterpret_cast<const double*>(ip)[1];
                } else {
                    b->amps[f * b->columns + k] = static_cast<double>(reinterpret_cast<const float*>(ip)[0]);
                    b->freqs[f * b->columns + k] = static_cast<double>(reinterpret_cast<const float*>(ip)[1]);
                }
            }
        }

        if (src != static_cast<t_object*>(matrix))
            jit_object_free(src);

        publish_bank(std::move(b), n_count);
        return {};
    }

    // re-rank the active columns of the active snapshot for a new
    // @count (main thread; the attribute setter calls this so live
    // @count changes take effect without a new jit_matrix)
    void republish_count(size_t n_count)
    {
        const int a = m_active_snap.load(std::memory_order_relaxed);
        publish_bank(m_snap[a].bank, n_count);
    }

    // copybuf: replace the wavetable from a buffer~, ioscbank~ style
    // (main thread). returns an empty string on success, or an error
    // message for the caller to post.
    std::string copybuf(const c74::min::atoms& args, void* maxobj)
    {
        using namespace c74::max;

        if (args.empty())
            return "copybuf needs a buffer name.";
        long offset = 0;
        if (args.size() > 1)
            offset = static_cast<long>(args[1]);

        auto ref = buffer_ref_new(static_cast<t_object*>(maxobj),
                                   static_cast<t_symbol*>(args[0]));
        if (!ref)
            return "buffer " + std::string(static_cast<t_symbol*>(args[0])->s_name) + " not found.";
        auto buf = buffer_ref_getobject(ref);
        if (!buf) {
            object_free(ref);
            return "buffer " + std::string(static_cast<t_symbol*>(args[0])->s_name) + " is not valid.";
        }

        float* tab = buffer_locksamples(buf);
        if (!tab) {
            object_free(ref);
            return "could not lock buffer " + std::string(static_cast<t_symbol*>(args[0])->s_name) + ".";
        }

        const long frame_count = buffer_getframecount(buf);
        const long chan_count = buffer_getchannelcount(buf);

        for (size_t i = 0; i < TABLE_SIZE; ++i) {
            const long src = offset + static_cast<long>(i);
            if (src < frame_count)
                m_table[i] = static_cast<double>(tab[src * chan_count]);
            else
                m_table[i] = 0.0;
        }

        buffer_unlocksamples(buf);
        object_free(ref);
        return {};
    }

    // upDATws after 32 samples. trying to keep cpu usage down while
    // avoiding stepped output
    void run_bank(const c74::min::sample* in, c74::min::sample* out, long vecsize,
                  const Snapshot& S, Oscillator* osc,
                  double freq_coef, double amp_coef, double sr, double gain,
                  double fadein = 0.0, double fadeout = 0.0)
    {
        const size_t frames = S.bank ? S.bank->frames : 0;
        const size_t columns = S.bank ? S.bank->columns : 0;
        const size_t active_count = S.active_list.size();
        const size_t* const active_list = S.active_list.data();
        const double* const amps = S.bank ? S.bank->amps.data() : nullptr;
        const double* const freqs = S.bank ? S.bank->freqs.data() : nullptr;

        for (long i = 0; i < vecsize; ++i) {
            if (i % VECTOR_TARGET_BLOCK == 0) {
                if (frames > 1 && active_count > 0) {
                    const double raw_pos = static_cast<double>(in[i]);
                    const double pos = clamp_position(raw_pos, frames);
                    const double edge = edge_gain(raw_pos, fadein, fadeout);
                    m_block_list.clear();
                    for (size_t j = 0; j < active_count; ++j)
                        update_targets(pos, edge, active_list[j], frames,
                                       columns, amps, freqs, osc,
                                       freq_coef, amp_coef, sr);
                }
            }

            out[i] = static_cast<c74::min::sample>(synth_block(osc) * gain);
        }
    }

    template <bool Filled>
    void run_generators(c74::min::audio_bundle& input, long n_chans,
                        c74::min::sample* out, long vecsize,
                        const Snapshot& S, Oscillator* osc,
                        double freq_coef, double amp_coef, double sr, double gain,
                        double fadein = 0.0, double fadeout = 0.0)
    {
        const size_t frames = S.bank ? S.bank->frames : 0;
        const size_t columns = S.bank ? S.bank->columns : 0;
        const size_t active_count = S.active_list.size();
        const size_t* const active_list = S.active_list.data();
        const double* const amps = S.bank ? S.bank->amps.data() : nullptr;
        const double* const freqs = S.bank ? S.bank->freqs.data() : nullptr;

        if (n_chans < 1 || frames < 2 || active_count == 0) {
            std::fill(out, out + vecsize, static_cast<c74::min::sample>(0.0));
            return;
        }
        const size_t n = static_cast<size_t>(n_chans);

        for (long i = 0; i < vecsize; ++i) {
            if (i % VECTOR_TARGET_BLOCK == 0) {
                m_block_list.clear();
                for (size_t j = 0; j < active_count; ++j) {
                    const size_t k = active_list[j];
                    const size_t src = Filled ? (k % n) : k;
                    if (src >= n)
                        continue;  // no channel for this generator: silent
                    const double raw_pos = static_cast<double>(
                        input.samples(static_cast<long>(src))[i]);
                    const double pos = clamp_position(raw_pos, frames);
                    const double edge = edge_gain(raw_pos, fadein, fadeout);
                    update_targets(pos, edge, k, frames, columns,
                                   amps, freqs, osc, freq_coef, amp_coef, sr);
                }
            }

            out[i] = static_cast<c74::min::sample>(synth_block(osc) * gain);
        }
    }

    // 4096-entry wavetable 
    static constexpr size_t TABLE_SIZE = 4096;
    static constexpr size_t TABLE_MASK = TABLE_SIZE - 1;

    // CLAMP the scan position into the frame range [0, frames-1].
    // the first cut WRAPPED (a modulo against frames-1), which
    // silently mapped position 1 to frame 0 -- the scan jumped
    // from the last frame to the FIRST at the boundary, and a
    // signal resting at 1 played the loud attack frame
    // continuously (the user's "humming at index 1" -- frame 0's
    // partials sustained as a drone). CLAMPING is the scanner
    // convention: position 0 reads the first frame, position 1
    // reads the LAST frame, and values beyond clamp to the
    // edges. the drive signal wraps on the Max side (phasor~
    // wraps itself) -- the object never silently wraps for you
    /// the EDGE FADE gain (the grain-envelope model): position-range
    /// units. position 0 and 1 are SILENT; the gain ramps linearly
    /// from 0 at the edges to 1 across the [fadein, 1-fadeout]
    /// band. scan-rate independent. 0 disables (the raw scan,
    /// no envelope). the gain multiplies the target amplitude, so
    /// the amplitude smoothing smooths the fade transitions
    static double edge_gain(double raw_pos, double fadein, double fadeout)
    {
        if (fadein <= 0.0 && fadeout <= 0.0)
            return 1.0;
        double g = 1.0;
        if (fadein > 0.0 && raw_pos < fadein)
            g = std::max(0.0, raw_pos / fadein);
        if (fadeout > 0.0 && raw_pos > 1.0 - fadeout)
            g = std::min(g, std::max(0.0, (1.0 - raw_pos) / fadeout));
        return g;
    }

    static double clamp_position(double v, size_t frames)
    {
        double pos = v * double(frames - 1);
        if (!(pos > 0.0))
            return 0.0;
        if (pos > double(frames - 1))
            return double(frames - 1);
        return pos;
    }

    // per-block target update for one generator 
    void update_targets(double pos, double edge, size_t k, size_t frames,
                        size_t columns,
                        const double* amps, const double* freqs,
                        Oscillator* osc, double freq_coef, double amp_coef, double sr)
    {
        const size_t f0 = static_cast<size_t>(pos);
        const size_t f1 = std::min(f0 + 1, frames - 1);
        const double frac = pos - double(f0);
        double t_amp = amps[f0 * columns + k] * (1.0 - frac)
                      + amps[f1 * columns + k] * frac;
        // the edge fade (the grain-envelope gain from the raw
        // position): silence at 0 and 1, full inside
        t_amp *= edge;
        const double t_freq = freqs[f0 * columns + k] * (1.0 - frac)
                             + freqs[f1 * columns + k] * frac;

        // THE ZERO-FREQUENCY HUM (the user's report): dead partials
        // in the tracked matrix carry a frequency of 0 (the
        // tracker's zero-fill) with a residual fade-out amplitude.
        // A frequency-0 oscillator freezes at whatever phase it was
        // at and outputs a CONSTANT DC value -- the hum. frequency
        // <= 0 is not a partial: it is silence, and the amplitude
        // is zeroed here so the smoothed fade cannot leak DC
        if (t_freq <= 0.0)
            t_amp = 0.0;

        auto& o = osc[k];
        o.freq = t_freq * (1.0 - freq_coef) + o.freq * freq_coef;
        o.amp = t_amp * (1.0 - amp_coef) + o.amp * amp_coef;
        o.phase_inc = o.freq * double(TABLE_SIZE) / sr;

        if (o.amp > 1e-10 || o.amp < -1e-10)
            m_block_list.push_back(k);
    }

    double synth_block(Oscillator* osc)
    {
        double result = 0.0;
        const size_t block_count = m_block_list.size();
        for (size_t j = 0; j < block_count; ++j) {
            auto& o = osc[m_block_list[j]];
            double phase = o.phase + o.phase_inc;
            if (phase >= double(TABLE_SIZE))
                phase -= double(TABLE_SIZE);
            o.phase = phase;
            const size_t i0 = static_cast<size_t>(phase);
            const double frac = phase - double(i0);
            const size_t i1 = (i0 + 1) & TABLE_MASK;
            result += o.amp * (m_table[i0] + (m_table[i1] - m_table[i0]) * frac);
        }
        return result;
    }

private:
    Snapshot m_snap[3];
    std::atomic<int> m_active_snap { 0 }; 
    std::atomic<int> m_in_use_snap { -1 }; 

    std::vector<size_t> m_block_list;

    std::vector<double> m_table;

    void init_sine_table()
    {
        m_table.resize(TABLE_SIZE);
        for (size_t i = 0; i < TABLE_SIZE; ++i)
            m_table[i] = std::sin(2.0 * M_PI * double(i) / double(TABLE_SIZE));
    }

    // the @count column selection: the N columns with the highest
    // mean amplitude (0 = all)
    static std::vector<size_t> rank_columns(const BankData& b, size_t n_want)
    {
        std::vector<size_t> active;
        if (b.columns == 0)
            return active;
        if (n_want == 0 || n_want >= b.columns) {
            active.resize(b.columns);
            for (size_t k = 0; k < b.columns; ++k)
                active[k] = k;
            return active;
        }
        std::vector<std::pair<double, size_t>> means;
        means.reserve(b.columns);
        for (size_t k = 0; k < b.columns; ++k) {
            double sum = 0.0;
            for (size_t f = 0; f < b.frames; ++f)
                sum += b.amps[f * b.columns + k];
            means.emplace_back(b.frames ? sum / double(b.frames) : 0.0, k);
        }
        std::sort(means.begin(), means.end(),
                  [](const auto& a, const auto& c) {
                      if (a.first != c.first) return a.first > c.first;
                      return a.second < c.second;
                  });
        active.reserve(n_want);
        for (size_t i = 0; i < n_want; ++i)
            active.push_back(means[i].second);
        std::sort(active.begin(), active.end());
        return active;
    }


    void publish_bank(std::shared_ptr<const BankData> b, size_t n_count)
    {
        const int active = m_active_snap.load(std::memory_order_relaxed);
        const int in_use = m_in_use_snap.load(std::memory_order_acquire);
        int target = -1;
        for (int t = 0; t < 3; ++t)
            if (t != active && t != in_use) { target = t; break; }
      

        Snapshot& s = m_snap[target];
        s.bank = b;
        s.active_list = b ? rank_columns(*b, n_count) : std::vector<size_t>{};

        const size_t columns = b ? b->columns : 0;
        s.osc.assign(columns, Oscillator{});
        const std::vector<Oscillator>& old = m_snap[active].osc;
        const size_t n = std::min(old.size(), s.osc.size());
        for (size_t k = 0; k < n; ++k)
            s.osc[k] = old[k];

        m_active_snap.store(target, std::memory_order_release);
    }
};

} // namespace mlmat
