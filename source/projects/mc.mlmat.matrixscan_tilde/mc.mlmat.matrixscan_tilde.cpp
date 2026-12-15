/// @file
/// @ingroup
/// @copyright Copyright 2026 Todd Ingalls. All rights reserved.
/// @license  Use of this source code is governed by the MIT License found in the License.md file.

#include "c74_min.h"
#include <vector>
#include <cmath>
#include <memory>
#include <atomic>

#ifndef MIN_DISCUSSION
#define MIN_DISCUSSION static constexpr const char* class_discussion
#endif

using namespace c74;

// forward declaration for the multichanneloutputs method
long mc_mlmat_matrixscan_multichanneloutputs(max::t_object* x, long index, long count);
using namespace c74::min;

class mc_mlmat_matrixscan : public object<mc_mlmat_matrixscan>, public mc_operator<>
{

    bool m_ready = false;

public:
    MIN_DESCRIPTION    { "Multichannel matrix scanner: reads a matrix's planes at a phasor~ position, mapping rows to MC channels. The argument sets the number of MC outlets (one per plane)." };
    MIN_TAGS        { "audio, analysis" };
    MIN_AUTHOR        { "Todd Ingalls" };
    MIN_RELATED        { "mlmat.oscbank~, mlmat.spectral_reassign, mc.ioscbank~, peek~" };
    // the instantiation arguments, declared for the reference
    // page's ARGUMENTS section (passive documentation: this class
    // defines a custom constructor that parses the box arguments
    // itself -- the outlet count and the plane offset)
    argument<long> arg_outlets { this, "outlets",
        description {
            "The number of MC outlets, each exposing one plane of the matrix. An optional second argument is a plane offset: argument 2 1 creates two outlets reading planes 1 and 2."
        }
    };
    argument<long> arg_planeoffset { this, "planeoffset",
        description {
            "The plane offset: the first plane each outlet reads."
        }
    };

    /// the edge fade gain (same model as the oscbank engine's):
    /// silence at positions 0 and 1, full inside the band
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

    MIN_DISCUSSION  {"The left (signal) inlet receives scan positions: 0 to 1 maps to analysis frames 0 to (frames-1). The right (message) inlet receives the matrix as a jit_matrix message. The first argument is the number of MC outlets (each exposing one plane of the matrix); an optional second argument is a plane offset (so argument 2 1 creates two outlets reading planes 1 and 2). Matrix row r maps to output channel r on each outlet: rows above <at>chans</at> are truncated, rows below are zero-padded. Matrices may be char, long, float32 or float64; values are scanned in their native format, so char matrices arrive as 0 to 255 and long matrices as their full integer values. The signal input accepts multichannel signals: each input channel provides the scan position for its corresponding ROW, so every row can scan through the frames at its own rate -- with more than one input channel the positions are sampled at 32-sample block boundaries and held across each block, while a single-channel input is read per-sample. With <at>replicate</at> set (the default), fewer input channels than rows are repeated cyclically, so a single-channel input drives all rows at the same position (the common case). With <at>replicate</at> off, only the rows with a corresponding input channel scan; the remaining rows output zero. <at>interp</at> selects cross-frame interpolation."};

    // --- attributes (XML-safe descriptions) ---
    attribute<int, threadsafe::no, limit::clamp> chans { this, "chans", 16,
        description {
            "Number of output channels per MC outlet. Matrix rows map to channels: rows above chans are truncated, rows below are zero-padded."
        },
        range {1, 512},
        setter { MIN_FUNCTION {
            if (m_ready) {
                const int a = m_active_snap.load(std::memory_order_relaxed);
                publish_snapshot(m_snap[a].matrix, static_cast<size_t>(static_cast<int>(args[0])));
            }
            return {args};
        }}
    };

    attribute<double> fadein { this, "fadein", 0.005,
        description {
            "Edge fade at the scan start, in position units (the 0-to-1 range): the output gain ramps from silence at position 0 to full at fadein. The grain-envelope model -- scan-rate independent. 0 disables. At a 1 Hz scan rate, 0.005 is about 5 ms."
        },
        range {0.0, 0.5}
    };
    attribute<double> fadeout { this, "fadeout", 0.005,
        description {
            "Edge fade at the scan end, in position units (the 0-to-1 range): the output gain ramps from full at 1 minus fadeout to silence at position 1. 0 disables."
        },
        range {0.0, 0.5}
    };
    attribute<min::symbol> interp { this, "interp", "linear",
        description {
            "Cross-frame interpolation: linear (the default) interpolates between adjacent frames at the fractional position; none steps between frames, holding the frame at or below the scan position."
        },
        range {"linear", "none"}
    };

    attribute<bool> replicate { this, "replicate", true,
        description {
            "If set (the default), input channels are repeated cyclically to fill all rows, so a single-channel input drives every row at the same position. Row k reads channel k modulo the input channel count. If 0, each row uses its corresponding input channel; rows beyond the input channels output zero."
        }
    };

    // --- inlets: signal (left) then matrix (right) ---
    inlet<> m_signal_inlet { this, "(signal) scan positions (0 to 1, multichannel: one per row)", "signal" };
    inlet<> m_matrix_inlet { this, "(matrix) the matrix to scan" };

    mc_mlmat_matrixscan(const atoms& args = {})
        : object<mc_mlmat_matrixscan>{}
        , m_num_outlets(1)
        , m_plane_offset(0)
    {
        // first argument: number of MC outlets (one per plane)
        if (!args.empty()) {
            m_num_outlets = static_cast<size_t>(std::max(1, static_cast<int>(args[0])));
        }
        // optional second argument: plane offset
        if (args.size() > 1) {
            m_plane_offset = static_cast<size_t>(std::max(0, static_cast<int>(args[1])));
        }

        // create the MC outlets dynamically (one per requested plane)
        for (size_t p = 0; p < m_num_outlets; ++p) {
            m_outlets.push_back(std::make_unique<outlet<>>(
                this, "(multichannelsignal) plane " + std::to_string(p) + " values", "multichannelsignal"));
        }

        m_ready = true;
    }

    // tell Max how many channels each outlet carries
    message<> maxclass_setup { this, "maxclass_setup",
        MIN_FUNCTION {
            max::t_class* c = args[0];
            max::class_addmethod(c, (max::method)mc_mlmat_matrixscan_multichanneloutputs,
                                 "multichanneloutputs", max::A_CANT, 0);
            return {};
        }
    };

    message<> jit_matrix { this, "jit_matrix",
        MIN_FUNCTION {
            if (args.empty())
                return {};

            auto name = static_cast<max::t_symbol*>(args[0]);
            auto matrix = static_cast<max::t_object*>(max::jit_object_findregistered(name));

            if (!matrix) {
                cerr << "mc.mlmat.matrixscan~: matrix " << name << " not found." << endl;
                return {};
            }

            max::t_jit_matrix_info minfo;
            max::object_method(matrix, max::_jit_sym_getinfo, &minfo);

            if (minfo.dimcount != 2) {
                cerr << "mc.mlmat.matrixscan~: input matrix must be 2d (frames x rows), received " << minfo.dimcount << "d." << endl;
                return {};
            }
            const bool is64 = (minfo.type == max::_jit_sym_float64);
            const bool is32 = (minfo.type == max::_jit_sym_float32);
            const bool islong = (minfo.type == max::_jit_sym_long);
            const bool ischar = (minfo.type == max::_jit_sym_char);
            if (!(is64 || is32 || islong || ischar)) {
                cerr << "mc.mlmat.matrixscan~: input matrix must be char, long, float32 or float64." << endl;
                return {};
            }

            max::uchar* data = nullptr;
            max::object_method(matrix, max::_jit_sym_getdata, &data);
            if (!data) {
                cerr << "mc.mlmat.matrixscan~: matrix has no data." << endl;
                return {};
            }


            auto md = std::make_shared<MatrixData>();
            md->frames = static_cast<size_t>(minfo.dim[0]);
            md->rows = static_cast<size_t>(minfo.dim[1]);
            md->type = is64 ? elem_type::f64
                    : is32 ? elem_type::f32
                    : islong ? elem_type::i32
                    : elem_type::u8;

            const size_t max_plane = std::min(static_cast<size_t>(minfo.planecount),
                                               m_plane_offset + m_num_outlets);
            md->planes.resize(max_plane);
            for (size_t p = 0; p < max_plane; ++p) {
                if (is64)
                    copy_plane<double>(md->planes[p], data, md->frames, md->rows, p,
                                       minfo.dimstride[0], minfo.dimstride[1]);
                else if (is32)
                    copy_plane<float>(md->planes[p], data, md->frames, md->rows, p,
                                      minfo.dimstride[0], minfo.dimstride[1]);
                else if (islong)
                    copy_plane<int32_t>(md->planes[p], data, md->frames, md->rows, p,
                                        minfo.dimstride[0], minfo.dimstride[1]);
                else
                    copy_plane<uint8_t>(md->planes[p], data, md->frames, md->rows, p,
                                        minfo.dimstride[0], minfo.dimstride[1]);
            }

            publish_snapshot(std::move(md), static_cast<size_t>(static_cast<int>(chans)));
            return {};
        }
    };

    template <typename T>
    static void copy_plane(std::vector<unsigned char>& dest, const max::uchar* data,
                           size_t frames, size_t rows, size_t plane,
                           size_t dimstride0, size_t dimstride1)
    {
        dest.resize(frames * rows * sizeof(T));
        auto* out = reinterpret_cast<T*>(dest.data());
        for (size_t f = 0; f < frames; ++f) {
            const max::uchar* row = data + f * dimstride0;
            for (size_t r = 0; r < rows; ++r) {
                const T* cell = reinterpret_cast<const T*>(row + r * dimstride1);
                out[f * rows + r] = cell[plane];
            }
        }
    }

    struct ChannelRoute {
        const void* data;       // pointer into the snapshot's typed plane data
        size_t row;             // matrix row for this channel
        bool valid;             // false = zero-pad (row >= chans or plane missing)
    };


    enum class elem_type : uint8_t { f32, f64, i32, u8 };

    struct MatrixData {
        size_t frames = 0;
        size_t rows = 0;
        elem_type type = elem_type::f64;
        std::vector<std::vector<unsigned char>> planes; // native elements, [plane][frame*rows + elem]
    };

    struct Snapshot {
        std::shared_ptr<const MatrixData> matrix; // shared: a @chans change republishes the same data without copying
        std::vector<ChannelRoute> routes;
    };
    Snapshot m_snap[3];
    std::atomic<int> m_active_snap { 0 };  // main writes (release) / audio reads (acquire)
    std::atomic<int> m_in_use_snap { -1 }; // audio writes (release) / main reads (acquire)

    void build_routes(Snapshot& s, size_t ch) {
        s.routes.clear();
        if (!s.matrix)
            return;
        const MatrixData& md = *s.matrix;
        for (size_t p = 0; p < m_num_outlets; ++p) {
            const size_t plane = m_plane_offset + p;
            const bool plane_ok = plane < md.planes.size();
            for (size_t r = 0; r < ch; ++r) {
                ChannelRoute route;
                route.row = r;
                route.valid = plane_ok && r < md.rows;
                route.data = plane_ok ? md.planes[plane].data() : nullptr;
                s.routes.push_back(route);
            }
        }
    }


    void publish_snapshot(std::shared_ptr<const MatrixData> m, size_t ch) {
        const int active = m_active_snap.load(std::memory_order_relaxed);
        const int in_use = m_in_use_snap.load(std::memory_order_acquire);
        int target = -1;
        for (int t = 0; t < 3; ++t)
            if (t != active && t != in_use) { target = t; break; }
        // three snapshots, at most two forbidden indices: a target always exists

        Snapshot& s = m_snap[target];
        s.matrix = std::move(m);
        build_routes(s, ch);

        m_active_snap.store(target, std::memory_order_release);
    }

    void operator()(audio_bundle input, audio_bundle output)
    {
        const long vecsize = input.frame_count();
        const long in_chans = input.channel_count();

        // grab the published snapshot once and mark it in use for the
        // vector: the main thread will not write this snapshot again
        // until a later vector has moved on
        const int si = m_active_snap.load(std::memory_order_acquire);
        m_in_use_snap.store(si, std::memory_order_release);
        Snapshot& S = m_snap[si];

        const size_t frames = S.matrix ? S.matrix->frames : 0;
        const size_t rows = S.matrix ? S.matrix->rows : 0;
        const size_t last_frame = frames ? frames - 1 : 0;

        const bool do_interp = (interp == min::symbol("linear"));

        const long total_out = output.channel_count();
        const size_t n_routes = std::min(static_cast<size_t>(total_out), S.routes.size());


        const long n_real = std::max(0L, in_chans - 1);


        const bool single_input = (n_real <= 1) && static_cast<bool>(replicate);


        for (long c = static_cast<long>(n_routes); c < total_out; ++c) {
            auto out = output.samples(c);
            std::fill(out, out + vecsize, static_cast<sample>(0.0));
        }


        if (single_input) {

            auto in = input.samples(0);

            if (m_base0.size() < static_cast<size_t>(vecsize)) {
                m_base0.resize(vecsize);
                m_base1.resize(vecsize);
                m_frac_table.resize(vecsize);
                m_inv_frac_table.resize(vecsize);
            }
            size_t* const base0 = m_base0.data();
            size_t* const base1 = m_base1.data();
            double* const frac = m_frac_table.data();
            double* const inv_frac = m_inv_frac_table.data();

            for (long i = 0; i < vecsize; ++i) {
                double pos = 0.0;
                if (frames > 1) {
                    // CLAMP, not WRAP (see the oscbank engine's
                    // clamp_position -- position 1 reads the LAST
                    // frame, never wraps to frame 0)
                    pos = in[i] * double(frames - 1);
                    if (pos < 0.0) pos = 0.0;
                    if (pos > double(frames - 1)) pos = double(frames - 1);
                }
                const size_t f0 = static_cast<size_t>(pos);
                const size_t f1 = std::min(f0 + 1, last_frame);
                frac[i] = pos - double(f0);
                inv_frac[i] = 1.0 - frac[i];
                base0[i] = f0 * rows;
                base1[i] = f1 * rows;
            }

            const bool frames_ok = (frames > 0);
            const bool interp_ok = do_interp && (frames > 1);

            switch (S.matrix ? S.matrix->type : elem_type::f64) {
                case elem_type::f64: scan_single<double>(S, output, n_routes, vecsize, frames_ok, interp_ok, base0, base1, frac, inv_frac); break;
                case elem_type::f32: scan_single<float>(S, output, n_routes, vecsize, frames_ok, interp_ok, base0, base1, frac, inv_frac); break;
                case elem_type::i32: scan_single<int32_t>(S, output, n_routes, vecsize, frames_ok, interp_ok, base0, base1, frac, inv_frac); break;
                case elem_type::u8:  scan_single<uint8_t>(S, output, n_routes, vecsize, frames_ok, interp_ok, base0, base1, frac, inv_frac); break;
            }
        } else {
            const size_t ch = static_cast<size_t>(chans);
            const bool replicate_on = static_cast<bool>(replicate);
            if (m_f0s.size() != ch) {
                m_f0s.assign(ch, 0);
                m_f1s.assign(ch, 0);
                m_fracs.assign(ch, 0.0);
                m_row_pos.assign(ch, 1);
            }

            switch (S.matrix ? S.matrix->type : elem_type::f64) {
                case elem_type::f64: scan_rows<double>(S, input, output, n_routes, n_real, replicate_on, vecsize, do_interp, frames, rows, last_frame, ch); break;
                case elem_type::f32: scan_rows<float>(S, input, output, n_routes, n_real, replicate_on, vecsize, do_interp, frames, rows, last_frame, ch); break;
                case elem_type::i32: scan_rows<int32_t>(S, input, output, n_routes, n_real, replicate_on, vecsize, do_interp, frames, rows, last_frame, ch); break;
                case elem_type::u8:  scan_rows<uint8_t>(S, input, output, n_routes, n_real, replicate_on, vecsize, do_interp, frames, rows, last_frame, ch); break;
            }
        }

        // THE EDGE FADE: post-multiply every output channel by the
        // per-sample gain from the FIRST input channel's position
        // (with replicate on, the common case, every row shares
        // this position, so the fade is exact; with per-row
        // positions, the fade follows channel 0 as an
        // approximation). computed AFTER the scan so both the
        // single-input and multichannel paths get it
        if ((static_cast<double>(fadein) > 0.0
             || static_cast<double>(fadeout) > 0.0)
            && input.channel_count() > 0) {
            auto in0 = input.samples(0);
            for (long c = 0; c < output.channel_count(); ++c) {
                auto out = output.samples(c);
                for (long i = 0; i < vecsize; ++i)
                    out[i] = static_cast<sample>(
                        static_cast<double>(out[i])
                        * edge_gain(static_cast<double>(in0[i]),
                                    static_cast<double>(fadein),
                                    static_cast<double>(fadeout)));
            }
        }
    }


    template <typename T>
    void scan_single(const Snapshot& S, audio_bundle& output, size_t n_routes, long vecsize,
                     bool frames_ok, bool interp_ok,
                     const size_t* base0, const size_t* base1,
                     const double* frac, const double* inv_frac)
    {
        for (size_t c = 0; c < n_routes; ++c) {
            const auto& route = S.routes[c];
            sample* out = output.samples(static_cast<long>(c));

            if (!route.valid || !frames_ok) {
                // no data for this channel: zero the whole vector
                // at once (branch checked once, not per sample)
                std::fill(out, out + vecsize, static_cast<sample>(0.0));
                continue;
            }

            const T* d = static_cast<const T*>(route.data);
            const size_t r = route.row;

            if (interp_ok) {
                for (long i = 0; i < vecsize; ++i)
                    out[i] = static_cast<sample>(
                        double(d[base0[i] + r]) * inv_frac[i]
                      + double(d[base1[i] + r]) * frac[i]);
            } else {
                for (long i = 0; i < vecsize; ++i)
                    out[i] = static_cast<sample>(d[base0[i] + r]);
            }
        }
    }


    template <typename T>
    void scan_rows(const Snapshot& S, audio_bundle& input, audio_bundle& output,
                   size_t n_routes, long n_real, bool replicate_on, long vecsize,
                   bool do_interp, size_t frames, size_t rows, size_t last_frame,
                   size_t chans)
    {
        size_t* const f0s = m_f0s.data();
        size_t* const f1s = m_f1s.data();
        double* const fracs = m_fracs.data();
        unsigned char* const row_pos = m_row_pos.data();
        const size_t n = static_cast<size_t>(std::max(1L, n_real));

        constexpr long BLOCK = 32;
        for (long i0 = 0; i0 < vecsize; i0 += BLOCK) {
            const long i1 = std::min(i0 + BLOCK, vecsize);
            const long span = i1 - i0;

            // per-row positions at the block boundary
            for (size_t r = 0; r < chans; ++r) {
                const size_t src = replicate_on ? (r % n) : r;
                if (src < static_cast<size_t>(n_real)) {
                    double pos = 0.0;
                    if (frames > 1) {
                        // CLAMP, not WRAP (same as the single-input path)
                        pos = input.samples(static_cast<long>(src))[i0] * double(frames - 1);
                        if (pos < 0.0) pos = 0.0;
                        if (pos > double(frames - 1)) pos = double(frames - 1);
                    }
                    f0s[r] = static_cast<size_t>(pos);
                    f1s[r] = std::min(f0s[r] + 1, last_frame);
                    fracs[r] = pos - double(f0s[r]);
                    row_pos[r] = 1;
                } else {
                    row_pos[r] = 0;
                }
            }

            // per route: the value is constant across the block
            for (size_t c = 0; c < n_routes; ++c) {
                const auto& route = S.routes[c];
                sample* out = output.samples(static_cast<long>(c)) + i0;
                const size_t r = route.row;

                if (!route.valid || frames == 0 || !row_pos[r]) {
                    std::fill(out, out + span, static_cast<sample>(0.0));
                    continue;
                }

                const T* d = static_cast<const T*>(route.data);
                double val;
                if (do_interp && frames > 1)
                    val = double(d[f0s[r] * rows + r]) * (1.0 - fracs[r])
                        + double(d[f1s[r] * rows + r]) * fracs[r];
                else
                    val = double(d[f0s[r] * rows + r]);
                std::fill(out, out + span, static_cast<sample>(val));
            }
        }
    }

private:
    size_t m_num_outlets;
    size_t m_plane_offset;
    std::vector<std::unique_ptr<outlet<>>> m_outlets;
    std::vector<size_t> m_f0s;
    std::vector<size_t> m_f1s;
    std::vector<double> m_fracs;
    std::vector<unsigned char> m_row_pos;

    std::vector<size_t> m_base0;
    std::vector<size_t> m_base1;
    std::vector<double> m_frac_table;
    std::vector<double> m_inv_frac_table;

};

long mc_mlmat_matrixscan_multichanneloutputs(max::t_object* x, long index, long count) {
    minwrap<mc_mlmat_matrixscan>* ob = (minwrap<mc_mlmat_matrixscan>*)(x);
    return ob->m_min_object.chans;
}

MIN_EXTERNAL(mc_mlmat_matrixscan);
