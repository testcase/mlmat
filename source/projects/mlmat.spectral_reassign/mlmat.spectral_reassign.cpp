/// @file
/// mlmat.spectral_reassign: amplitude-corrected magnitudes and
/// per-bin reassigned (instantaneous) frequencies from the spectral
/// matrices produced by mlmat.buffer_stft.
///
/// @license    Use of this source code is governed by the MIT License found in the License.md file.

#include "c74_min.h"
#include "mlmat_stft.hpp"

#include <cmath>
#include <string>
#include <vector>

using namespace c74;
using namespace c74::min;

void mlmat_spectral_reassign_assist(void* x, void* b, long m, long a, char* s);
max::t_jit_err mlmat_spectral_reassign_matrix_calc(max::t_object* x, max::t_object* inputs, max::t_object* outputs);

class mlmat_spectral_reassign : public object<mlmat_spectral_reassign>, public matrix_operator<>
{
public:
    MIN_DESCRIPTION    { "Amplitude-corrected magnitudes and reassigned per-bin frequencies from the spectral matrices produced by mlmat.buffer_stft." };
    MIN_TAGS        { "audio, analysis" };
    MIN_AUTHOR        { "Todd Ingalls" };
    MIN_RELATED        { "mlmat.buffer_stft, mlmat.spectral_peaks, sigmund~, jit.fft" };
    MIN_DISCUSSION  {"The input is the 2-plane spectral matrix output by <o>mlmat.buffer_stft</o> (plane 0 and plane 1 hold either real and imaginary parts, or magnitudes and phases, according to the <at>input_polar</at> attribute). The output has the same dimensions, with plane 0 holding the amplitude, plane 1 the reassigned frequency in Hz, and plane 2 every bin's input phase in radians. By default (<at>output</at> amplitudes) plane 0 is corrected with the coherent gain of the <at>window</at>, so a sinusoid of amplitude A reads back as A regardless of the window or fftsize, set <at>window</at> to match the analysis window of mlmat.buffer_stft (raw windowed magnitudes would instead show, e.g., half amplitude for a hanning). <at>output</at> magnitudes returns the raw magnitudes instead. Frequencies are reassigned: computed from the STFT phase difference between consecutive frames (instantaneous frequency estimation), giving exact sub-bin precision for stable sinusoids. The first frame's frequencies are extrapolated backward from the trend of the next two frames (held at frame 1's values when the trend is a transient, bin centers when there is no trend to read). On transient-heavy material set <at>clamp</at> to bin or lobe: outside about half a bin of its bin center the phase-difference estimate is not trustworthy, and clamped modes keep the output inside the valid region (and non-negative). <at>minamp</at> gates the noise floor: bins quieter than the floor report their bin-center frequency instead of a pseudo-precise estimate. Set <at>overlap</at> to match the STFT analysis overlap. Frequencies are computed from <at>samplerate</at> if set, otherwise from the current MSP sample rate (which matches the buffer_stft chain, since its resampling converts its input to the MSP rate). For <at>full_spectrum</at> input only the first half of the bins is meaningful (mlmat.buffer_stft's full-spectrum output mirrors the half spectrum, so the mirrored bins repeat the first half's data with the wrong bin indices). Use <o>mlmat.spectral_peaks</o> instead when only the strongest peaks are wanted."};

    attribute<min::symbol> window { this, "window", "hanning",
        description {
            "The analysis window used by the STFT whose output is being corrected. Must match mlmat.buffer_stft's window: the window's coherent gain is what turns raw magnitudes into true amplitudes."
        },
        range{"square", "triangle", "hanning", "hamming", "blackman"}
    };

    attribute<min::symbol> output { this, "output", "amplitudes",
        description {
            "Plane 0 output scaling: amplitudes (the default) corrects the raw magnitudes with the coherent gain of the analysis window, so a sinusoid of amplitude A reads as A. magnitudes returns the raw windowed magnitudes of the analysis."
        },
        range {"magnitudes", "amplitudes"}
    };

    attribute<double> samplerate { this, "samplerate", 0.0,
        description {
            "Sample rate in Hz used to compute frequencies. If 0 (the default), the current MSP sample rate is used, which matches the mlmat.buffer_stft chain when its resampling is on."
        },
        range {0.0, 192000.0}
    };

    attribute<bool> input_polar { this, "input_polar", false,
        description {
            "If set, the input planes hold magnitudes and phases (as with mlmat.buffer_stft's output_polar); otherwise real and imaginary parts."
        }
    };

    attribute<bool> full_spectrum { this, "full_spectrum", false,
        description {
            "If set, the input is a full spectrum (fftsize bins) as output by mlmat.buffer_stft with full_spectrum; otherwise the half spectrum (fftsize/2 bins)."
        }
    };

    attribute<int, threadsafe::no, limit::clamp> overlap { this, "overlap", 4,
        description {
            "The STFT overlap factor used in the analysis. Must match mlmat.buffer_stft's overlap setting for correct frequency reassignment."
        },
        range {1, 65536}
    };

    attribute<min::symbol> clamp { this, "clamp", "off",
        description {
            "Restrict each bin's reassigned frequency to the validity corridor around its bin center -- outside about half a bin the phase-difference estimate is not trustworthy (on transients it is garbage). off (the default) keeps the raw estimate; bin clamps to +-1/2 bin (the textbook reassigned-spectrogram region); lobe clamps to +-1 bin. Clamped modes also floor at 0 Hz."
        },
        range {"off", "bin", "lobe"}
    };

    attribute<double> minamp { this, "minamp", -120.0,
        description {
            "Amplitude floor in dB: bins whose output amplitude is below this fall back to their bin-center frequency (their phase difference is noise dressed as precision). -120 (the default) effectively disables the gate. Amplitudes and phases are unaffected."
        },
        range {-120.0, 0.0}
    };

    message<> jitclass_setup {this, "jitclass_setup", MIN_FUNCTION {
        max::t_class* c = args[0];
        max::t_object* mop = static_cast<max::t_object*>(max::jit_object_new(max::_jit_sym_jit_mop, 1, 1));
        max::jit_mop_single_type(mop, max::_jit_sym_float64);
        max::jit_class_addadornment(c, mop);
        max::jit_class_addmethod(c, (max::method)mlmat_spectral_reassign_matrix_calc, "matrix_calc", max::A_CANT, 0);
        return {};
    }};

    message<> maxclass_setup {this, "maxclass_setup", MIN_FUNCTION {
        max::t_class* c = args[0];
        max::max_jit_class_mop_wrap(c, this_jit_class, 0);
        max::max_jit_class_wrap_standard(c, this_jit_class, 0);
        max::class_addmethod(c, (max::method)mlmat_spectral_reassign_assist, "assist", max::A_CANT, 0);
        return {};
    }};

    max::t_jit_err matrix_calc(max::t_object* x, max::t_object* in_matrix, max::t_object* out_matrix) {
        max::t_jit_err err = max::JIT_ERR_NONE;
        max::t_jit_matrix_info in_minfo;

        auto in_savelock = max::object_method(in_matrix, max::_jit_sym_lock, (void*)1);
        auto out_savelock = max::object_method(out_matrix, max::_jit_sym_lock, (void*)1);
        max::object_method(in_matrix, max::_jit_sym_getinfo, &in_minfo);

        const bool is64 = (in_minfo.type == max::_jit_sym_float64);
        if (!is64 && in_minfo.type != max::_jit_sym_float32) {
            cerr << "mlmat.spectral_reassign: input matrix must be float32 or float64 (use mlmat.convert or mlmat.buffer_stft output)." << endl;
            err = max::JIT_ERR_INVALID_INPUT;
            goto out;
        }
        if (in_minfo.dimcount != 2) {
            cerr << "mlmat.spectral_reassign: input matrix must be 2d (frames x bins), received " << in_minfo.dimcount << "d." << endl;
            err = max::JIT_ERR_INVALID_INPUT;
            goto out;
        }
        if (in_minfo.planecount != 2) {
            cerr << "mlmat.spectral_reassign: input matrix must have 2 planes, received " << in_minfo.planecount << "." << endl;
            err = max::JIT_ERR_INVALID_INPUT;
            goto out;
        }
        if (in_minfo.dim[0] <= 0 || in_minfo.dim[1] <= 0) {
            err = max::JIT_ERR_INVALID_INPUT;
            goto out;
        }

        // all locals live in this block: no goto crosses an initialization
        {
            const long frames = in_minfo.dim[0];
            const size_t bins = static_cast<size_t>(in_minfo.dim[1]);
            const int fftsize = full_spectrum ? static_cast<int>(bins)
                                              : static_cast<int>(bins) * 2;
            const double sr = (samplerate > 0.0) ? static_cast<double>(samplerate)
                                                 : static_cast<double>(max::sys_getsr());

            // coherent gain of the analysis window, cached per
            // (fftsize, window): the amplitude correction factor
            const string window_string = window.get().c_str();
            if (m_gain_fftsize != fftsize || m_gain_window != window_string) {
                m_gain = mlmat::window_coherent_gain(fftsize, window_string);
                m_gain_fftsize = fftsize;
                m_gain_window = window_string;
            }

            // each arriving matrix is a complete, self-contained
            // analysis: start the phase state fresh on every matrix,
            // so re-sending a matrix reproduces the same output
            // (state never carries across matrix_calc calls --
            // leftover end-state from a previous matrix would shift
            // frame 0's reassigned frequencies away from the
            // documented bin-center fallback)
            m_have_prev_frame = false;
            m_prev_phases.clear();

            max::uchar* in_data = nullptr;
            max::object_method(in_matrix, max::_jit_sym_getdata, &in_data);
            if (in_data == nullptr) {
                err = max::JIT_ERR_INVALID_INPUT;
                goto out;
            }

            // the output mirrors the input's dimensions, one bin per row
            // polar-input heuristic (one warning per object instance):
            // phases are bounded by pi by definition, so a
            // rect-configured object receiving a 2-plane matrix whose
            // plane-1 values all fit in [-pi, pi] while plane 0
            // carries meaningful magnitudes is almost certainly being
            // fed a magnitude/phase matrix -- the unpack then destroys
            // every phase
            if (!m_polar_warned && !static_cast<bool>(input_polar)) {
                double p0max = 0.0, p1max = 0.0;
                for (size_t k = 0; k < bins; ++k) {
                    const max::uchar* ip = in_data + static_cast<size_t>(k) * in_minfo.dimstride[1];
                    double a, b;
                    if (is64) {
                        a = reinterpret_cast<const double*>(ip)[0];
                        b = reinterpret_cast<const double*>(ip)[1];
                    } else {
                        a = static_cast<double>(reinterpret_cast<const float*>(ip)[0]);
                        b = static_cast<double>(reinterpret_cast<const float*>(ip)[1]);
                    }
                    p0max = std::max(p0max, std::fabs(a));
                    p1max = std::max(p1max, std::fabs(b));
                }
                if (p1max <= 3.15 && p0max > 1.0) {
                    m_polar_warned = true;
                    cerr << "mlmat.spectral_reassign: the input looks like a POLAR (magnitude/phase) matrix but the object expects rectangular -- every phase would be misread. Set @input_polar 1, or make the analysis output rectangular." << endl;
                }
            }
            max::t_jit_matrix_info out_minfo;
            out_minfo.type = max::_jit_sym_float64;
            out_minfo.planecount = 3;
            out_minfo.dimcount = 2;
            out_minfo.dim[0] = frames;
            out_minfo.dim[1] = static_cast<long>(bins);
            max::object_method(out_matrix, max::_jit_sym_setinfo, &out_minfo);
            max::t_jit_matrix_info dest_minfo;
            max::object_method(out_matrix, max::_jit_sym_getinfo, &dest_minfo);
            max::uchar* dataptr = nullptr;
            max::object_method(out_matrix, max::_jit_sym_getdata, &dataptr);
            if (dataptr == nullptr) {
                err = max::JIT_ERR_INVALID_OUTPUT;
                goto out;
            }

            mlmat::reassign_clamp clamp_mode = mlmat::reassign_clamp::off;
            if (clamp == min::symbol("bin"))
                clamp_mode = mlmat::reassign_clamp::bin;
            else if (clamp == min::symbol("lobe"))
                clamp_mode = mlmat::reassign_clamp::lobe;
            const double minamp_lin = mlmat::db_to_lin(static_cast<float>(minamp));

            // amplitude correction: the unscaled forward DFT puts a
            // bin-centered sinusoid of amplitude A at A * fftsize * cg / 2
            // in the complex bins; the real DC bin (half spectrum, bin 0:
            // re holds the real DC) is the exception -- all its energy is
            // in one real bin, so there is no factor 2. magnitudes
            // output skips the correction entirely.
            const bool amplitudes_output = (output != min::symbol("magnitudes"));
            const double denom = double(fftsize) * m_gain;
            const double scale_complex = amplitudes_output ? 2.0 / denom : 1.0;
            const double scale_real = amplitudes_output ? 1.0 / denom : 1.0;

            // per-frame scratch
            std::vector<double> phases(bins);

            for (long f = 0; f < frames; ++f) {
                max::uchar* row = in_data + static_cast<size_t>(f) * in_minfo.dimstride[0];
                max::uchar* orow = dataptr + static_cast<size_t>(f) * dest_minfo.dimstride[0];

                for (size_t k = 0; k < bins; ++k) {
                    max::uchar* ip = row + static_cast<size_t>(k) * in_minfo.dimstride[1];
                    double p0, p1;
                    if (is64) {
                        p0 = reinterpret_cast<const double*>(ip)[0];
                        p1 = reinterpret_cast<const double*>(ip)[1];
                    } else {
                        p0 = static_cast<double>(reinterpret_cast<const float*>(ip)[0]);
                        p1 = static_cast<double>(reinterpret_cast<const float*>(ip)[1]);
                    }

                    double mag;
                    if (input_polar) {
                        mag = p0;
                        phases[k] = p1;
                    } else if (k == 0 && !full_spectrum) {
                        // half spectrum + rect input: bin 0 packs the
                        // real DC in re (im holds the real Nyquist)
                        mag = std::fabs(p0);
                        phases[k] = (p0 >= 0.0) ? 0.0 : M_PI;
                    } else {
                        mag = std::sqrt(p0 * p0 + p1 * p1);
                        phases[k] = std::atan2(p1, p0);
                    }

                    const bool real_only = (k == 0 && !full_spectrum);
                    const double amp = real_only ? mag * scale_real
                                                 : mag * scale_complex;
                    // the minamp GATE always uses the CORRECTED
                    // amplitude (the true-amplitude scale: a
                    // full-scale sinusoid reads 1.0), regardless of
                    // the output mode -- in magnitudes mode `amp`
                    // is the raw magnitude (full-scale reads
                    // fftsize*cg/2, ~512 at 2048/hanning) and the
                    // db_to_lin threshold would be ~54 dB too low
                    // (the same raw-scale trap as spectral_peaks'
                    // @threshold, caught in the same sweep)
                    const double amp_gate = real_only
                        ? mag / denom
                        : mag * 2.0 / denom;

                    // reassigned frequency: the phase difference from
                    // the previous frame, gated by minamp (a quiet bin's
                    // phase difference is noise) and clamped to the
                    // validity corridor; bin centers on the first frame
                    // (the frame-0 fix-up below refines those)
                    double freq = mlmat::bin_frequency(static_cast<double>(k), sr, fftsize);
                    if (m_have_prev_frame && k < m_prev_phases.size()
                        && amp_gate >= minamp_lin) {
                        const double rf = mlmat::reassigned_frequency(
                            static_cast<long>(k), phases[k], m_prev_phases[k],
                            fftsize, overlap, sr);
                        if (rf >= 0.0) {
                            freq = rf;
                        }
                    }
                    freq = mlmat::clamp_reassigned(freq, static_cast<double>(k),
                                                   sr, fftsize, clamp_mode);

                    double* op = reinterpret_cast<double*>(orow + static_cast<size_t>(k) * dest_minfo.dimstride[1]);
                    op[0] = amp;
                    op[1] = freq;
                    op[2] = phases[k];
                }

                m_prev_phases = phases;
                m_have_prev_frame = true;
            }

            // frame 0 has no previous frame to difference against:
            // its frequencies were bin-center fallbacks. extrapolate
            // them backward from the trend of frames 1 and 2 (held at
            // frame 1's values when the trend is a transient)
            if (frames >= 2) {
                max::uchar* row1 = dataptr + static_cast<size_t>(1) * dest_minfo.dimstride[0];
                const bool have_f2 = (frames >= 3);
                max::uchar* row2 = have_f2
                    ? dataptr + static_cast<size_t>(2) * dest_minfo.dimstride[0]
                    : nullptr;
                for (size_t k = 0; k < bins; ++k) {
                    double* o1 = reinterpret_cast<double*>(row1 + static_cast<size_t>(k) * dest_minfo.dimstride[1]);
                    const double f1 = o1[1];
                    double f2 = 0.0;
                    if (have_f2) {
                        double* o2 = reinterpret_cast<double*>(row2 + static_cast<size_t>(k) * dest_minfo.dimstride[1]);
                        f2 = o2[1];
                    }
                    double* o0 = reinterpret_cast<double*>(dataptr + static_cast<size_t>(k) * dest_minfo.dimstride[1]);
                    const double f0 = mlmat::extrapolate_first_frame(f1, f2, have_f2, sr, fftsize);
                    o0[1] = mlmat::clamp_reassigned(f0, static_cast<double>(k), sr, fftsize, clamp_mode);
                }
            }
        }

    out:
        max::object_method(out_matrix, max::_jit_sym_lock, out_savelock);
        max::object_method(in_matrix, max::_jit_sym_lock, in_savelock);
        return err;
    }

    template<typename matrix_type>
    matrix_type calc_cell(matrix_type input, const c74::min::matrix_info& info, c74::min::matrix_coord& position) {
        matrix_type output;
        return output;
    }

    // coherent gain of the analysis window, cached per (fftsize, window)
    double m_gain = 1.0;
    int m_gain_fftsize = 0;
    string m_gain_window;

    // one-shot polar-input warning
    bool m_polar_warned = false;

    // phases from the previous frame (per-bin), used to compute
    // instantaneous frequency via phase difference. reset when the
    // overlap or samplerate changes.
    std::vector<double> m_prev_phases;
    bool m_have_prev_frame = false;
};

max::t_jit_err mlmat_spectral_reassign_matrix_calc(max::t_object* x, max::t_object* inputs, max::t_object* outputs) {
    max::t_jit_err err = max::JIT_ERR_NONE;
    if (!x || !inputs || !outputs)
        return max::JIT_ERR_INVALID_PTR;
    auto in_matrix = (max::t_object*)max::object_method(inputs, max::_jit_sym_getindex, 0);
    auto out_matrix = (max::t_object*)max::object_method(outputs, max::_jit_sym_getindex, 0);
    if (!in_matrix || !out_matrix)
        return max::JIT_ERR_INVALID_PTR;
    minwrap<mlmat_spectral_reassign>* job = (minwrap<mlmat_spectral_reassign>*)(x);
    err = job->m_min_object.matrix_calc(x, in_matrix, out_matrix);
    return err;
}

void mlmat_spectral_reassign_assist(void* x, void* b, long io, long index, char* s) {
    switch (io) {
        case 1:
            switch (index) {
                case 0:
                    snprintf(s, 64, "(matrix) spectral frames (2 planes)");
                    break;
                default:
                    break;
            }
            break;
        case 2:
            switch (index) {
                case 0:
                    snprintf(s, 64, "(matrix) amplitudes (plane 0), reassigned frequencies in Hz (plane 1), phases in radians (plane 2)");
                    break;
                default:
                    snprintf(s, 64, "dumpout");
                    break;
            }
    }
}

MIN_EXTERNAL(mlmat_spectral_reassign);
