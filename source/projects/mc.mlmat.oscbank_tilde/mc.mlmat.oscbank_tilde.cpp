/// @file
/// @ingroup
/// @copyright Copyright 2026 Todd Ingalls. All rights reserved.
/// @license  Use of this source code is governed by the MIT License found in the License.md file.

#include "c74_min.h"
#include <cmath>
#include <algorithm>
#include <vector>

#ifndef MIN_DISCUSSION
#define MIN_DISCUSSION static constexpr const char* class_discussion
#endif

#include "../shared/mlmat_oscbank_engine.hpp"

using namespace c74;
using namespace c74::min;

class mc_mlmat_oscbank : public object<mc_mlmat_oscbank>, public mc_operator<>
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

    mc_mlmat_oscbank()
    {
        m_ready = true;
    }

    MIN_DESCRIPTION    { "Sine-bank resynthesis driven by multichannel scan positions: each input channel is the position for one generator (matrix column), all generators summed into the single output." };
    MIN_TAGS        { "audio, analysis" };
    MIN_AUTHOR        { "Todd Ingalls" };
    MIN_RELATED        { "mlmat.oscbank~, mc.mlmat.matrixscan~, mlmat.spectral_reassign, mc.ioscbank~, oscbank~" };
    MIN_DISCUSSION  {"The left (signal) inlet receives scan positions as a multichannel signal: 0 to 1 maps to analysis frames 0 to (frames-1). Each input channel provides the position for one generator (matrix column): channel c drives the column c oscillator reading its own amplitude and frequency trajectories from the matrix at that position, and all generators are summed into the single output channel. The generator count equals the matrix's column count. With <at>replicate</at> set (the default), an input with fewer channels than generators is repeated cyclically to fill the remaining generators, so a single-channel input drives all generators at the same position (the common case: the full bank scans as one). With <at>replicate</at> off, only the generators with a corresponding input channel sound. The signal's natural wrapping defines each scan's wrapping; a slow rate gives a time-stretched read, a negative rate plays backwards, and arbitrary jitter scrubs. The right (message) inlet receives the analysis matrix: 2-plane (amplitudes, frequencies) or 3-plane (with phases, which are ignored -- the oscillators free-run, since scrubbing makes analysis phases a discontinuity source rather than an anchor). <at>freqsmooth</at> smooths frequency transitions and <at>magsmooth</at> smooths amplitude transitions (both in samples, ioscbank~ convention), taming frame-to-frame quantization and scrub artifacts. <at>count</at> bounds the DSP cost by synthesizing only the N columns with the highest mean amplitude. The summed output of many generators can exceed the plus minus one range: scale with <at>gain</at>."};

    attribute<int, threadsafe::no, limit::clamp> freqsmooth { this, "freqsmooth", 0,
        description {
            "Number of samples across which frequency smoothing is done. The default is 0 (no smoothing). Higher values smooth frequency transitions, taming frame-to-frame quantization and scrub artifacts."
        },
        range {0, 1048576}
    };

	attribute<double> fadein { this, "fadein", 0.005,
        description {
            "Edge fade at the scan start, in position units (the 0-to-1 range): the gain ramps from silence at position 0 to full at fadein. The grain-envelope model -- scan-rate independent. 0 disables. At a 1 Hz scan rate, 0.005 is about 5 ms."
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

    attribute<bool> replicate { this, "replicate", true,
        description {
            "If set (the default), input channels are repeated cyclically to fill all generators, so a single-channel input drives every generator at the same position. Generator k reads channel k modulo the input channel count. If 0, each generator uses its corresponding input channel; generators beyond the input channels are silent."
        }
    };

    attribute<double> gain { this, "gain", 1.0,
        description {
            "Output gain."
        }
    };


    inlet<>  m_signal_inlet  { this, "(signal) multichannel scan positions (0 to 1; one generator per channel, cyclically filled per @replicate)", "signal" };
    inlet<>  m_matrix_inlet { this, "(matrix: amp and freq matrix) the analysis to scan" };
    outlet<> m_signal_outlet { this, "(signal) the summed resynthesized audio", "signal" };


    message<> jit_matrix { this, "jit_matrix",
        "Receive the analysis matrix: 2-plane (amplitudes, frequencies) or 3-plane (with phases, which are ignored -- the oscillators free-run). Each matrix column becomes one generator.",
        MIN_FUNCTION {
            if (!args.empty()) {
                const auto err = m_engine.matrix_input(static_cast<max::t_symbol*>(args[0]),
                                                       static_cast<size_t>(static_cast<int>(count)));
                if (!err.empty())
                    cerr << "mc.mlmat.oscbank~: " << err.c_str() << endl;
            }
            return {};
        }
    };


    message<> copybuf { this, "copybuf",
        "Replace the oscillator bank's sine wavetable with the contents of the named buffer~ (the ioscbank~ convention).",
        MIN_FUNCTION {
            const auto err = m_engine.copybuf(args, min::object_base::maxobj());
            if (!err.empty())
                cerr << "mc.mlmat.oscbank~: " << err.c_str() << endl;
            return {};
        }
    };


    void operator()(audio_bundle input, audio_bundle output)
    {
        const long vecsize = input.frame_count();
        const long in_chans = input.channel_count();
        const double sr = samplerate();

        if (output.channel_count() < 1)
            return;
        sample* const out = output.samples(0);

        auto& S = m_engine.acquire();

        const double freq_coef = (freqsmooth > 1)
            ? std::exp(-double(mlmat::oscbank_engine::VECTOR_TARGET_BLOCK) / double(freqsmooth))
            : 0.0;
        const double amp_coef = (magsmooth > 0)
            ? std::exp(-double(mlmat::oscbank_engine::VECTOR_TARGET_BLOCK) / double(magsmooth))
            : 0.0;


        const long n_real = std::max(0L, in_chans - 1);
        const size_t columns = S.bank ? S.bank->columns : 0;
        const bool replicate_on = static_cast<bool>(replicate);

        const bool fast_path = (n_real <= 1) && replicate_on;

        if (fast_path) {
            m_engine.run_bank(input.samples(0), out, vecsize,
                              S, S.osc.data(), freq_coef, amp_coef, sr, gain,
                              static_cast<double>(fadein),
                              static_cast<double>(fadeout));
        } else if (replicate_on) {
            m_engine.run_generators<true>(input, n_real, out, vecsize,
                                          S, S.osc.data(), freq_coef, amp_coef, sr, gain,
                                          static_cast<double>(fadein),
                                          static_cast<double>(fadeout));
        } else {
            m_engine.run_generators<false>(input, n_real, out, vecsize,
                                           S, S.osc.data(), freq_coef, amp_coef, sr, gain,
                                           static_cast<double>(fadein),
                                           static_cast<double>(fadeout));
        }
    }

private:
	// the shared sine-bank engine (wavetable, snapshots, intake, bank loop)
    mlmat::oscbank_engine m_engine;
};

MIN_EXTERNAL(mc_mlmat_oscbank);
