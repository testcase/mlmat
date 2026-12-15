/// @file
/// @ingroup
/// @copyright Copyright 2026 Todd Ingalls. All rights reserved.
/// @license  Use of this source code is governed by the MIT License found in the License.md file.

#include "c74_min.h"
#include <cmath>
#include <algorithm>

#ifndef MIN_DISCUSSION
#define MIN_DISCUSSION static constexpr const char* class_discussion
#endif

#include "../shared/mlmat_oscbank_engine.hpp"

using namespace c74;
using namespace c74::min;

class mlmat_oscbank : public object<mlmat_oscbank>, public vector_operator<>
{
    bool m_ready = false;

public:

    // the instantiation argument, declared for the reference
    // page's ARGUMENTS section (passive documentation: the
    // constructor parses the box args itself via maxob_setup)
    argument<long> arg_count { this, "count",
        description {
            "Synthesize only the N columns with the highest mean amplitude (the count attribute; 0, the default, uses all columns). Set at instantiation: mlmat.oscbank~ 8 plays the 8 loudest columns."
        }
    };

    mlmat_oscbank()
    {
        m_ready = true;
    }

    MIN_DESCRIPTION    { "Real-time sinusoidal resynthesis from a matrix: a sine bank driven by a phasor~ position through the analysis frames." };
    MIN_TAGS        { "audio, analysis" };
    MIN_AUTHOR        { "Todd Ingalls" };
    MIN_RELATED        { "mc.mlmat.oscbank~, mlmat.spectral_reassign, mlmat.spectral_peaks, ioscbank~, oscbank~" };
    MIN_DISCUSSION  {"The left (signal) inlet receives a phasor~ position: 0 to 1 maps to analysis frames 0 to (frames-1). The signal's natural wrapping defines the scan's wrapping; a slow rate gives a time-stretched read, a negative rate plays backwards, and arbitrary jitter scrubs. Note that Max sums the channels of a multichannel cord connected to this inlet, so multichannel scan positions do not work here: use mc.mlmat.oscbank~ for multichannel scanning. The right (message) inlet receives the analysis matrix: 2-plane (amplitudes, frequencies) or 3-plane (with phases, which are ignored -- the oscillators free-run, since scrubbing makes analysis phases a discontinuity source rather than an anchor). <at>freqsmooth</at> smooths frequency transitions and <at>magsmooth</at> smooths amplitude transitions (both in samples, ioscbank~ convention), taming frame-to-frame quantization and scrub artifacts. <at>count</at> bounds the DSP cost by synthesizing only the N columns with the highest mean amplitude."};


    attribute<int, threadsafe::no, limit::clamp> freqsmooth { this, "freqsmooth", 0,
        description {
            "Number of samples across which frequency smoothing is done. The default is 0 (no smoothing). Higher values smooth frequency transitions, taming frame-to-frame quantization and scrub artifacts."
        },
        range {0, 1048576}
    };

    attribute<double> fadein { this, "fadein", 0.005,
        description {
            "Edge fade at the scan start, in position units (the 0-to-1 range): the gain ramps from silence at position 0 to full at fadein. The grain-envelope model -- scan-rate independent, so the fade covers the same frames regardless of how fast the drive moves. 0 disables. At a 1 Hz scan rate, 0.005 is about 5 ms."
        },
        range {0.0, 0.5}
    };
    attribute<double> fadeout { this, "fadeout", 0.005,
        description {
            "Edge fade at the scan end, in position units (the 0-to-1 range): the gain ramps from full at 1 minus fadeout to silence at position 1. 0 disables."
        },
        range {0.0, 0.5}
    };
    attribute<int, threadsafe::no, limit::clamp> magsmooth { this, "magsmooth", 0,
        description {
            "Number of samples across which magnitude (amplitude) smoothing is done. The default is 0 (no amplitude smoothing)."
        },
        range {0, 1048576}
    };

    attribute<int, threadsafe::no, limit::clamp> count { this, "count", 0,
        description {
            "Synthesize only the N columns with the highest mean amplitude (0 = all columns). Bounds the per-sample cost: each column costs one wavetable lookup per sample."
        },
        range {0, 1024},
        setter { MIN_FUNCTION {

            if (m_ready)
                m_engine.republish_count(static_cast<size_t>(static_cast<int>(args[0])));
            return {args};
        }}
    };

    attribute<double> gain { this, "gain", 1.0,
        description {
            "Output gain."
        }
    };

    inlet<>  m_signal_inlet  { this, "(signal) phasor position (0 to 1)", "signal" };
    inlet<>  m_matrix_inlet { this, "(matrix: amp and freq matrix) the analysis to scan" };
    outlet<> m_signal_outlet { this, "(signal) the resynthesized audio", "signal" };

    message<> jit_matrix { this, "jit_matrix",
        "Receive the analysis matrix to scan: 2-plane (amplitudes, frequencies) or 3-plane (with phases, which are ignored -- the oscillators free-run).",
        MIN_FUNCTION {
            if (!args.empty()) {
                const auto err = m_engine.matrix_input(static_cast<max::t_symbol*>(args[0]),
                                                       static_cast<size_t>(static_cast<int>(count)));
                if (!err.empty())
                    cerr << "mlmat.oscbank~: " << err.c_str() << endl;
            }
            return {};
        }
    };


    message<> copybuf { this, "copybuf",
        "Replace the oscillator's sine wavetable with the contents of the named buffer~ (the ioscbank~ convention).",
        MIN_FUNCTION {
            const auto err = m_engine.copybuf(args, min::object_base::maxobj());
            if (!err.empty())
                cerr << "mlmat.oscbank~: " << err.c_str() << endl;
            return {};
        }
    };


    void operator()(audio_bundle input, audio_bundle output)
    {
        const long vecsize = input.frame_count();
        const double sr = samplerate();

        if (output.channel_count() < 1)
            return;

        auto& S = m_engine.acquire();

        const double freq_coef = (freqsmooth > 1)
            ? std::exp(-double(mlmat::oscbank_engine::VECTOR_TARGET_BLOCK) / double(freqsmooth))
            : 0.0;
        const double amp_coef = (magsmooth > 0)
            ? std::exp(-double(mlmat::oscbank_engine::VECTOR_TARGET_BLOCK) / double(magsmooth))
            : 0.0;

        m_engine.run_bank(input.samples(0), output.samples(0), vecsize,
                          S, S.osc.data(), freq_coef, amp_coef, sr, gain,
                          static_cast<double>(fadein),
                          static_cast<double>(fadeout));
    }

private:
    // the shared sine-bank engine (wavetable, snapshots, intake, bank loop)
    mlmat::oscbank_engine m_engine;
};

MIN_EXTERNAL(mlmat_oscbank);
