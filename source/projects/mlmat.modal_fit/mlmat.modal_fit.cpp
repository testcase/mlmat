/// @file
/// mlmat.modal_fit: fit a bank of decaying sinusoids -- a modal
/// model -- to the PARTIAL TRACKS mlmat.spectral_peaks extracts,
/// and emit mlmat.modal~'s matrices directly. The recorded
/// object becomes a playable instrument: a struck bar, a plucked
/// string, a bell -- analysis to model, one matrix hop.
///
/// The chain: buffer~ holds one isolated struck or plucked note;
/// mlmat.buffer_stft analyzes it; mlmat.spectral_peaks @track 1
/// tracks the partials (column k = one partial's trajectory,
/// amplitude / frequency / phase); THIS object fits each
/// trajectory's ring-down (the negative slope of
/// ln-amplitude) and emits:
///   outlet 0 (matrix) -- the modal parameters, jit dim (modes, 1),
///     float64: plane 0 = frequency (Hz), plane 1 = the envelope
///     decay rate (1/s) -- exactly mlmat.modal~'s parameter
///     input, so the outlets connect directly
///   outlet 1 (matrix) -- a CONSTANT mode-shape matrix (all
///     ones): with no spatial information in a recording, every
///     pickup and input position reads the same gain -- the
///     model is an honest bank of resonators (structure matching
///     replaces these with REAL shapes from the matched solve)
///   outlet 2 (matrix) -- the fit report, jit dim (tracks, 1),
///     float64, one row per input track: plane 0 the measured
///     frequency (Hz), plane 1 the measured decay rate, plane 2
///     the peak amplitude, plane 3 the mode index in outlet 0
///     (-1 if the track was not emitted), plane 4 the lifetime in
///     frames, plane 5 the fit points, plane 6 the frequency
///     drift fraction -- plottable (jit.cellblock, jit.plot):
///     the fit quality is visible track by track
/// The estimation core lives in shared/mlmat_modal_fit.hpp (pure
/// C++, shared with the regression tests).
///
/// @license    Use of this source code is governed by the MIT License found in the License.md file.

#include "c74_min.h"

#ifdef _WIN32
#undef hypot
#endif
#include "../shared/mlmat_jit_symbols.hpp"
#include "../shared/mlmat_modal_fit.hpp"

#include <string>
#include <vector>

#ifndef MIN_DISCUSSION
#define MIN_DISCUSSION static constexpr const char* class_discussion
#endif

using namespace c74;
using namespace c74::min;

// trampolines into the class (defined after MIN_EXTERNAL)
max::t_jit_err mlmat_modal_fit_matrix_calc(max::t_object* x, max::t_object* inputs, max::t_object* outputs);
void mlmat_modal_fit_assist(void* x, void* b, long io, long index, char* s);

class mlmat_modal_fit : public object<mlmat_modal_fit>, public matrix_operator<>
{
public:
    MIN_DESCRIPTION    { "Fit a modal model (frequencies and decay rates) to the tracked partials mlmat.spectral_peaks extracts from a recording." };
    MIN_TAGS          { "jitter, mlmat, analysis" };
    MIN_AUTHOR        { "Todd Ingalls" };
    MIN_RELATED       { "mlmat.spectral_peaks, mlmat.buffer_stft, mlmat.modal~, mlmat.modal_decompose" };

    MIN_DISCUSSION  {"The chain: a buffer~ holds one isolated struck or plucked note; mlmat.buffer_stft analyzes it; mlmat.spectral_peaks tracks the partials (turn its track attribute on -- the columns must be stable trajectories, one partial each, or the fits mix partials). This object fits each trajectory's ring-down and speaks mlmat.modal~'s matrix format directly: connect the two leftmost outlets to mlmat.modal~'s matrix inlets and the recording becomes a playable model. The fit per partial is the classic decaying-sinusoid identification: the decay rate is the negative slope of the natural log of the amplitude against time over the ring-down, starting after the partial's peak frame (the excitation bleed of the attack would corrupt the slope) and stopping at the fit floor (a noise plateau would flatten it) -- the same envelope convention mlmat.modal~ consumes, so the slope is the parameter. Set fftsize and overlap to match the analysis: the frame spacing is fftsize divided by overlap, and it converts slopes to rates per second. The gates: min_lifetime rejects window sidelobes and tracking glitches, max_freq_drift rejects wandering tracks (beating pairs -- two unresolved close modes amplitude-modulating as one -- and smeared noise peaks), merge_hz collapses track re-births (a partial that vanished and was re-born lands in a new column; the louder survivor wins), and max_modes keeps the loudest survivors. Outlet 2 is the fit report, one row per input track: the measured frequency, the measured decay rate, the peak amplitude, the mode index in outlet 0 (-1 if the track was not emitted), the lifetime, the fit points and the frequency drift -- plottable with jit.cellblock or jit.plot, so the fit quality is visible track by track. The honest limits: a recording carries no mode shapes and no modal masses, so outlet 1 emits a CONSTANT shape matrix -- every pickup and input position reads the same gain, the model is a bank of resonators (the wind exciters run at nominal calibration on the 2-plane parameters) -- and the decay fit needs a ring-down, so the source must be an impulsive strike or pluck, not a sustained bow or breath. Structure matching is the next version: the structure attribute will fit a parameterized solve (a bar, a string, a membrane) against the measured partials and emit its real mode shapes and masses, with the hybrid attribute appending the unmatched measured partials as raw modes."};

    // the STFT analysis parameters, so the frame times are right
    // (frame f sits at f * fftsize / overlap / samplerate -- set
    // these to match the mlmat.buffer_stft that made the input)
    attribute<number> fftsize { this, "fftsize", 4096,
        description {
            "The analysis fftsize of the mlmat.buffer_stft that produced the input (with overlap it sets the frame spacing, so the decay-rate slopes land in seconds)."
        },
        range {64, 65536}
    };
    attribute<number> overlap { this, "overlap", 4,
        description {
            "The analysis overlap factor (match mlmat.buffer_stft): the frame spacing is fftsize divided by overlap."
        },
        range {1, 32}
    };
    attribute<number> samplerate { this, "samplerate", 44100,
        description {
            "The analysis sample rate (match mlmat.buffer_stft's output rate, which is the MSP rate unless it resampled)."
        },
        range {1.0, 192000.0}
    };

    // the fit gates
    attribute<number> min_lifetime { this, "min_lifetime", 5,
        description {
            "Minimum frames a partial track must exist to become a mode (shorter tracks are window sidelobes and tracking glitches)."
        },
        range {1, 10000}
    };
    attribute<number> fit_floor_db { this, "fit_floor_db", 60,
        description {
            "The fit region's amplitude floor in dB below the track's peak: the regression stops where the ring-down meets the noise floor (the plateau would flatten the slope)."
        },
        range {6.0, 200.0}
    };
    attribute<number> max_freq_drift { this, "max_freq_drift", 0.05,
        description {
            "The frequency stability gate: the standard deviation over the fit region divided by the median frequency. Beating pairs (two unresolved close modes amplitude-modulating as one track) and smeared noise peaks wander and fail the gate."
        },
        range {0.0, 10.0}
    };
    attribute<number> merge_hz { this, "merge_hz", 0.0,
        description {
            "Merge fitted tracks closer than this many Hz (0 is off): a partial that vanished and was re-born by the tracker lands in a new column -- the louder survivor wins."
        },
        range {0.0, 10000.0}
    };
    attribute<number> max_modes { this, "max_modes", 32,
        description {
            "The mode count cap: the loudest surviving tracks become the model's modes, in ascending-frequency order."
        },
        range {1, 512}
    };

    // the v2 hooks (structure matching): declared now so patches
    // stay forward-compatible. partials (the default) is the
    // direct model; the structure families arrive with the
    // matching solve
    attribute<symbol> structure { this, "structure", "partials",
        description {
            "The model family: partials (the default) fits the measured partials directly. The structure families (bar, string, membrane and the rest) match a parameterized solve against the recording and emit its real mode shapes and masses -- structure matching is the next version."
        }
    };
    attribute<bool> hybrid { this, "hybrid", false,
        description {
            "In the structure-matching modes: append the unmatched measured partials as raw modes after the fitted structure's modes (off by default)."
        }
    };

    message<> jitclass_setup { this, "jitclass_setup",
        MIN_FUNCTION {
            max::t_class* c = args[0];
            auto* mop = static_cast<max::t_object*>(max::jit_object_new(max::_jit_sym_jit_mop, 1, 3));
            max::jit_mop_single_type(mop, max::_jit_sym_float64);
            max::jit_class_addadornment(c, mop);
            max::jit_class_addmethod(c, reinterpret_cast<max::method>(mlmat_modal_fit_matrix_calc),
                                     "matrix_calc", max::A_CANT, 0);
            return {};
        }
    };

    message<> maxclass_setup { this, "maxclass_setup",
        MIN_FUNCTION {
            max::t_class* c = args[0];
            max::max_jit_class_mop_wrap(c, this_jit_class, 0);
            max::max_jit_class_wrap_standard(c, this_jit_class, 0);
            max::class_addmethod(c, reinterpret_cast<max::method>(mlmat_modal_fit_assist),
                                 "assist", max::A_CANT, 0);
            return {};
        }
    };

    max::t_jit_err matrix_calc(max::t_object* x, max::t_object* in_matrix,
                               max::t_object* out_params, max::t_object* out_shapes,
                               max::t_object* out_report)
    {
        max::t_jit_err err = max::JIT_ERR_NONE;
        max::t_jit_matrix_info in_minfo;

        auto in_savelock = max::object_method(in_matrix, max::_jit_sym_lock, (void*)1);
        auto p_savelock = max::object_method(out_params, max::_jit_sym_lock, (void*)1);
        auto s_savelock = max::object_method(out_shapes, max::_jit_sym_lock, (void*)1);
        auto r_savelock = max::object_method(out_report, max::_jit_sym_lock, (void*)1);
        max::object_method(in_matrix, max::_jit_sym_getinfo, &in_minfo);

        const bool is64 = (in_minfo.type == max::_jit_sym_float64);
        if (!is64 && in_minfo.type != max::_jit_sym_float32) {
            cerr << "mlmat.modal_fit: input matrix must be float32 or float64 (feed it mlmat.spectral_peaks' output)." << endl;
            err = max::JIT_ERR_INVALID_INPUT;
            goto out;
        }
        if (in_minfo.dimcount != 2) {
            cerr << "mlmat.modal_fit: input matrix must be 2d (frames x tracks), received "
                 << in_minfo.dimcount << "d." << endl;
            err = max::JIT_ERR_INVALID_INPUT;
            goto out;
        }
        if (in_minfo.planecount != 3) {
            cerr << "mlmat.modal_fit: input matrix must be mlmat.spectral_peaks' 3-plane output "
                 << "(amplitude, frequency, phase), received " << in_minfo.planecount
                 << " planes." << endl;
            err = max::JIT_ERR_INVALID_INPUT;
            goto out;
        }
        if (in_minfo.dim[0] < 2 || in_minfo.dim[1] < 1) {
            cerr << "mlmat.modal_fit: at least 2 frames and 1 track are needed to fit a decay." << endl;
            err = max::JIT_ERR_INVALID_INPUT;
            goto out;
        }

        // all locals live in this block: no goto crosses an initialization
        {
            const long frames = in_minfo.dim[0];
            const long tracks = in_minfo.dim[1];

            if (structure != symbol("partials")) {
                cerr << "mlmat.modal_fit: structure matching (bar, string, membrane, ...) "
                        "arrives in the next version; @structure partials fits the measured "
                        "partials directly." << endl;
            }

            // read the trajectories: frame-major amp/freq arrays
            // (plane 2, the phases, is not used by the fit)
            max::uchar* in_data = nullptr;
            max::object_method(in_matrix, max::_jit_sym_getdata, &in_data);
            if (in_data == nullptr) {
                err = max::JIT_ERR_INVALID_INPUT;
                goto out;
            }
            std::vector<double> amps(static_cast<size_t>(frames * tracks));
            std::vector<double> freqs(static_cast<size_t>(frames * tracks));
            for (long f = 0; f < frames; ++f) {
                const max::uchar* row = in_data + static_cast<size_t>(f) * in_minfo.dimstride[0];
                for (long c = 0; c < tracks; ++c) {
                    const max::uchar* cell = row + static_cast<size_t>(c) * in_minfo.dimstride[1];
                    double a, fr;
                    if (is64) {
                        a = reinterpret_cast<const double*>(cell)[0];
                        fr = reinterpret_cast<const double*>(cell)[1];
                    } else {
                        a = static_cast<double>(reinterpret_cast<const float*>(cell)[0]);
                        fr = static_cast<double>(reinterpret_cast<const float*>(cell)[1]);
                    }
                    amps[static_cast<size_t>(f * tracks + c)] = (a > 0.0 && std::isfinite(a)) ? a : 0.0;
                    freqs[static_cast<size_t>(f * tracks + c)] = fr;
                }
            }

            // the fit (shared/mlmat_modal_fit.hpp, graded by the
            // regression tests headlessly)
            mlmat::modal::fit_config_t cfg;
            cfg.hop_samples = static_cast<double>(fftsize)
                / static_cast<double>(overlap);
            cfg.samplerate = static_cast<double>(samplerate);
            cfg.min_lifetime = static_cast<long>(min_lifetime);
            cfg.fit_floor_db = static_cast<double>(fit_floor_db);
            cfg.max_freq_drift = static_cast<double>(max_freq_drift);
            cfg.merge_hz = static_cast<double>(merge_hz);
            cfg.max_modes = static_cast<long>(max_modes);
            const std::vector<mlmat::modal::fit_track_t> rows =
                mlmat::modal::fit_partial_tracks(amps, freqs, frames, tracks, cfg);

            // the emitted modes (mode_index assigned, ascending
            // frequency)
            long n_modes = 0;
            for (const auto& r : rows)
                if (r.mode_index >= 0)
                    n_modes = std::max(n_modes, r.mode_index + 1);

            // outlet 0: the modal parameters, dim (modes, 1),
            // 2-plane -- mlmat.modal~'s parameter input directly
            max::t_jit_matrix_info pin{};
            pin.type = max::_jit_sym_float64;
            pin.planecount = 2;
            pin.dimcount = 2;
            pin.dim[0] = n_modes;
            pin.dim[1] = 1;
            max::object_method(out_params, max::_jit_sym_setinfo, &pin);
            max::t_jit_matrix_info pinfo;
            max::object_method(out_params, max::_jit_sym_getinfo, &pinfo);
            max::uchar* pdata = nullptr;
            max::object_method(out_params, max::_jit_sym_getdata, &pdata);
            if (pdata == nullptr) {
                cerr << "mlmat.modal_fit: the parameter matrix has no data." << endl;
                err = max::JIT_ERR_INVALID_OUTPUT;
                goto out;
            }
            for (const auto& r : rows) {
                if (r.mode_index < 0)
                    continue;
                max::uchar* cell = pdata + static_cast<size_t>(r.mode_index) * pinfo.dimstride[0];
                auto* v = reinterpret_cast<double*>(cell);
                v[0] = r.freq;
                v[1] = r.sigma;
            }

            // outlet 1: the CONSTANT shapes matrix, dim (modes,
            // positions) in the decompose's convention -- with no
            // spatial information in a recording every position
            // reads the same gain (structure matching replaces
            // these with real shapes)
            const long k_shape_positions = 8;
            max::t_jit_matrix_info sin{};
            sin.type = max::_jit_sym_float64;
            sin.planecount = 1;
            sin.dimcount = 2;
            sin.dim[0] = n_modes;
            sin.dim[1] = k_shape_positions;
            max::object_method(out_shapes, max::_jit_sym_setinfo, &sin);
            max::t_jit_matrix_info sinfo;
            max::object_method(out_shapes, max::_jit_sym_getinfo, &sinfo);
            max::uchar* sdata = nullptr;
            max::object_method(out_shapes, max::_jit_sym_getdata, &sdata);
            if (sdata == nullptr) {
                cerr << "mlmat.modal_fit: the shape matrix has no data." << endl;
                err = max::JIT_ERR_INVALID_OUTPUT;
                goto out;
            }
            for (long p = 0; p < k_shape_positions; ++p) {
                max::uchar* rowp = sdata + static_cast<size_t>(p) * sinfo.dimstride[1];
                for (long m = 0; m < n_modes; ++m) {
                    auto* v = reinterpret_cast<double*>(rowp + static_cast<size_t>(m) * sinfo.dimstride[0]);
                    *v = 1.0;
                }
            }

            // outlet 2: the report, dim (tracks, 1), 7-plane
            max::t_jit_matrix_info rin{};
            rin.type = max::_jit_sym_float64;
            rin.planecount = 7;
            rin.dimcount = 2;
            rin.dim[0] = tracks;
            rin.dim[1] = 1;
            max::object_method(out_report, max::_jit_sym_setinfo, &rin);
            max::t_jit_matrix_info rinfo;
            max::object_method(out_report, max::_jit_sym_getinfo, &rinfo);
            max::uchar* rdata = nullptr;
            max::object_method(out_report, max::_jit_sym_getdata, &rdata);
            if (rdata == nullptr) {
                cerr << "mlmat.modal_fit: the report matrix has no data." << endl;
                err = max::JIT_ERR_INVALID_OUTPUT;
                goto out;
            }
            for (long c = 0; c < tracks; ++c) {
                const mlmat::modal::fit_track_t& r = rows[static_cast<size_t>(c)];
                max::uchar* cell = rdata + static_cast<size_t>(c) * rinfo.dimstride[0];
                auto* v = reinterpret_cast<double*>(cell);
                v[0] = r.freq;
                v[1] = r.sigma;
                v[2] = r.peak_amp;
                v[3] = static_cast<double>(r.mode_index);
                v[4] = static_cast<double>(r.lifetime);
                v[5] = static_cast<double>(r.fit_points);
                v[6] = r.freq_drift;
            }

            // console summary: the fit at a glance
            long n_fitted = 0, n_rejected = 0;
            for (const auto& r : rows) {
                if (r.fitted)
                    ++n_fitted;
                else if (r.lifetime > 0)
                    ++n_rejected;
            }
            cout << "modal_fit: " << n_modes << " modes of " << tracks
                 << " tracks (" << n_fitted << " fitted, " << n_rejected
                 << " rejected)";
            if (n_modes > 0) {
                for (const auto& r : rows)
                    if (r.mode_index == 0) {
                        const double t60 = (r.sigma > 0.0)
                            ? std::log(1000.0) / r.sigma : 0.0;
                        cout << ", fundamental " << r.freq << " Hz, T60 "
                             << t60 << " s";
                        break;
                    }
            }
            cout << endl;
        }

    out:
        max::object_method(in_matrix, max::_jit_sym_lock, in_savelock);
        max::object_method(out_params, max::_jit_sym_lock, p_savelock);
        max::object_method(out_shapes, max::_jit_sym_lock, s_savelock);
        max::object_method(out_report, max::_jit_sym_lock, r_savelock);
        return err;
    }

    // required by the matrix_operator templates; this object
    // drives its output matrices itself (never per-cell)
    template<typename matrix_type>
    matrix_type calc_cell(matrix_type input, const min::matrix_info& info, min::matrix_coord& position)
    {
        matrix_type output;
        return output;
    }
};

MIN_EXTERNAL(mlmat_modal_fit);

max::t_jit_err mlmat_modal_fit_matrix_calc(max::t_object* x, max::t_object* inputs, max::t_object* outputs)
{
    if (!x || !inputs || !outputs)
        return max::JIT_ERR_INVALID_PTR;
    auto in_matrix = (max::t_object*)max::object_method(inputs, max::_jit_sym_getindex, 0);
    auto out_params = (max::t_object*)max::object_method(outputs, max::_jit_sym_getindex, 0);
    auto out_shapes = (max::t_object*)max::object_method(outputs, max::_jit_sym_getindex, 1);
    auto out_report = (max::t_object*)max::object_method(outputs, max::_jit_sym_getindex, 2);
    if (!in_matrix || !out_params || !out_shapes || !out_report)
        return max::JIT_ERR_INVALID_PTR;
    minwrap<mlmat_modal_fit>* job = (minwrap<mlmat_modal_fit>*)(x);
    return job->m_min_object.matrix_calc(x, in_matrix, out_params, out_shapes, out_report);
}

void mlmat_modal_fit_assist(void* x, void* b, long io, long index, char* s)
{
    switch (io) {
        case 1:
            switch (index) {
                case 0:
                    snprintf(s, 64, "(matrix) tracked partials (amplitude, frequency, phase)");
                    break;
                default:
                    break;
            }
            break;
        case 2:
            switch (index) {
                case 0:
                    snprintf(s, 64, "(matrix) modal parameters: frequency, decay rate");
                    break;
                case 1:
                    snprintf(s, 64, "(matrix) constant mode shapes (position-independent)");
                    break;
                case 2:
                    snprintf(s, 64, "(matrix) fit report (one row per track)");
                    break;
                default:
                    snprintf(s, 64, "dumpout");
                    break;
            }
    }
}
