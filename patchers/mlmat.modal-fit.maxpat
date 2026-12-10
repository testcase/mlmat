{
    "patcher": {
        "fileversion": 1,
        "appversion": {
            "major": 9,
            "minor": 2,
            "revision": 1,
            "architecture": "x64",
            "modernui": 1
        },
        "classnamespace": "box",
        "rect": [ 160.0, 379.0, 1509.0, 948.0 ],
        "bottomtoolbarpinned": 1,
        "description": "mlmat.modal_fit test",
        "digest": "Analysis to model: fit a recording's partials, play it back.",
        "boxes": [
            {
                "box": {
                    "id": "obj-lbl",
                    "linecount": 2,
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 40.0, 20.0, 900.0, 33.0 ],
                    "text": "mlmat.modal_fit -- a recording becomes a modal model. Load a single struck or plucked note into the buffer (the replace message opens a file dialog), bang to analyze, strike the model with the button. The cellblock shows the fit report: measured frequency, decay rate, peak amplitude, mode index, lifetime, fit points, frequency drift."
                }
            },
            {
                "box": {
                    "id": "obj-lb",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "patching_rect": [ 40.0, 385.0, 60.0, 22.0 ],
                    "text": "loadbang"
                }
            },
            {
                "box": {
                    "id": "obj-bang",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 40.0, 60.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-buf",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 2,
                    "outlettype": [ "float", "bang" ],
                    "patching_rect": [ 40.0, 95.0, 120.0, 22.0 ],
                    "text": "buffer~ fitbuf 10."
                }
            },
            {
                "box": {
                    "id": "obj-m-replace",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 170.0, 60.0, 70.0, 22.0 ],
                    "text": "replace"
                }
            },
            {
                "box": {
                    "id": "obj-stft",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 2,
                    "outlettype": [ "jit_matrix", "" ],
                    "patching_rect": [ 18.0, 134.0, 420.0, 22.0 ],
                    "text": "mlmat.buffer_stft fitbuf @fftsize 4096 @overlap 4"
                }
            },
            {
                "box": {
                    "id": "obj-peaks",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 2,
                    "outlettype": [ "jit_matrix", "" ],
                    "patching_rect": [ 40.0, 170.0, 445.0, 22.0 ],
                    "text": "mlmat.spectral_peaks @mode reassigned @track 1 @max_peaks 64 @spacing 3"
                }
            },
            {
                "box": {
                    "id": "obj-fit",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 4,
                    "outlettype": [ "jit_matrix", "jit_matrix", "jit_matrix", "" ],
                    "patching_rect": [ 40.0, 200.0, 500.0, 22.0 ],
                    "text": "mlmat.modal_fit @fftsize 4096 @overlap 4 @merge_hz 2 @max_modes 32"
                }
            },
            {
                "box": {
                    "id": "obj-modal",
                    "maxclass": "newobj",
                    "numinlets": 3,
                    "numoutlets": 2,
                    "outlettype": [ "signal", "anything" ],
                    "patching_rect": [ 40.0, 260.0, 300.0, 22.0 ],
                    "text": "mlmat.modal~ 1 @gain 10"
                }
            },
            {
                "box": {
                    "id": "obj-bstrike",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 560.0, 60.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-m-strike",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 590.0, 60.0, 90.0, 22.0 ],
                    "text": "strike 0.5 1"
                }
            },
            {
                "box": {
                    "cols": 64,
                    "fontface": 0,
                    "fontname": "Arial",
                    "fontsize": 12.0,
                    "id": "obj-cell",
                    "maxclass": "jit.cellblock",
                    "numinlets": 2,
                    "numoutlets": 4,
                    "outlettype": [ "list", "", "", "" ],
                    "patching_rect": [ 620.0, 160.0, 300.0, 140.0 ],
                    "rows": 1
                }
            },
            {
                "box": {
                    "id": "obj-gain",
                    "maxclass": "gain~",
                    "multichannelvariant": 0,
                    "numinlets": 1,
                    "numoutlets": 2,
                    "outlettype": [ "signal", "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 380.0, 250.0, 22.0, 140.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-dac",
                    "maxclass": "ezdac~",
                    "numinlets": 2,
                    "numoutlets": 0,
                    "patching_rect": [ 380.0, 410.0, 45.0, 45.0 ]
                }
            },
            {
                "box": {
                    "attr": "gain",
                    "id": "obj-gainui",
                    "maxclass": "attrui",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 620.0, 310.0, 150.0, 22.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-l-strike",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 560.0, 35.0, 200.0, 20.0 ],
                    "text": "strike the fitted model"
                }
            },
            {
                "box": {
                    "id": "obj-l-cell",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 620.0, 135.0, 300.0, 20.0 ],
                    "text": "the fit report (one row per partial track)"
                }
            },
            {
                "box": {
                    "attr": "gain",
                    "id": "obj-1",
                    "maxclass": "attrui",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 170.0, 452.0, 150.0, 22.0 ]
                }
            },
            {
                "box": {
                    "attr": "spacing",
                    "id": "obj-2",
                    "maxclass": "attrui",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 441.0, 140.0, 150.0, 22.0 ]
                }
            },
            {
                "box": {
                    "attr": "min_lifetime",
                    "id": "obj-3",
                    "maxclass": "attrui",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 923.0, 170.0, 150.0, 22.0 ]
                }
            },
            {
                "box": {
                    "attr": "hybrid",
                    "id": "obj-4",
                    "maxclass": "attrui",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 1076.0, 170.0, 150.0, 22.0 ]
                }
            }
        ],
        "lines": [
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-1", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-peaks", 0 ],
                    "source": [ "obj-2", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-fit", 0 ],
                    "source": [ "obj-3", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-fit", 0 ],
                    "source": [ "obj-4", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-stft", 0 ],
                    "source": [ "obj-bang", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-strike", 0 ],
                    "source": [ "obj-bstrike", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-cell", 0 ],
                    "source": [ "obj-fit", 2 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 2 ],
                    "source": [ "obj-fit", 1 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 1 ],
                    "source": [ "obj-fit", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-dac", 0 ],
                    "source": [ "obj-gain", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-gainui", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-stft", 0 ],
                    "source": [ "obj-lb", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-buf", 0 ],
                    "source": [ "obj-m-replace", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-m-strike", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-gain", 0 ],
                    "source": [ "obj-modal", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-fit", 0 ],
                    "source": [ "obj-peaks", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-peaks", 0 ],
                    "source": [ "obj-stft", 0 ]
                }
            }
        ],
        "autosave": 0
    }
}