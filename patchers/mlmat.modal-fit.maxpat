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
        "rect": [ 37.0, 92.0, 2113.0, 1314.0 ],
        "bottomtoolbarpinned": 1,
        "description": "mlmat.modal_fit test",
        "digest": "Analysis to model: fit a recording's partials, play it back.",
        "boxes": [
            {
                "box": {
                    "id": "obj-25",
                    "linecount": 7,
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 614.0, 436.0, 50.0, 102.0 ],
                    "text": "dictionary mlmat_modal_fit_state_b3a189410"
                }
            },
            {
                "box": {
                    "fontface": 0,
                    "fontname": "Arial",
                    "fontsize": 12.0,
                    "id": "obj-23",
                    "maxclass": "number~",
                    "mode": 2,
                    "numinlets": 2,
                    "numoutlets": 2,
                    "outlettype": [ "signal", "float" ],
                    "patching_rect": [ 60.0, 793.0, 56.0, 22.0 ],
                    "sig": 0.0
                }
            },
            {
                "box": {
                    "id": "obj-10",
                    "maxclass": "newobj",
                    "numinlets": 3,
                    "numoutlets": 5,
                    "outlettype": [ "signal", "signal", "signal", "signal", "list" ],
                    "patching_rect": [ 57.0, 732.0, 149.0, 22.0 ],
                    "saved_object_attributes": {
                        "notebase": 0,
                        "notelist": [ 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100 ],
                        "pitchdetection": 1,
                        "retune": 1,
                        "use_16bit": [ 0 ]
                    },
                    "text": "retune~ @pitchdetection 1"
                }
            },
            {
                "box": {
                    "id": "obj-21",
                    "maxclass": "dict.view",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 1131.0, 778.0, 357.0, 275.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-19",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 1284.0, 464.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "code": "{\n    \"structure\": [ \"string\" ],\n    \"length\": [ 0.5 ],\n    \"elements\": [ 32.0 ],\n    \"tension\": [ 26.248501792897958 ],\n    \"density\": [ 7850.0 ],\n    \"string_area\": [ 5e-08 ],\n    \"damping\": [ 0.27652739636826296 ],\n    \"dampalpha\": [ 0.0 ],\n    \"dampbeta\": [ 0.0 ],\n    \"f1\": [ 215.50193960773444 ],\n    \"score\": [ 0.0002436262210799616 ],\n    \"modes\": [ 10.0 ],\n    \"ranking\": {\n        \"bar\": [ 0.0027912941678922146 ],\n        \"beam\": [ 0.003149894637081259 ],\n        \"string\": [ 0.0002436262210799616 ],\n        \"rod\": [ 0.0002436262210799616 ],\n        \"tube\": [ 0.0002436262210799616 ],\n        \"tube (stopped)\": [ 0.002982305866015477 ]\n    }\n}",
                    "fontface": 0,
                    "fontname": "<Monospaced>",
                    "fontsize": 12.0,
                    "id": "obj-8",
                    "maxclass": "dict.codebox",
                    "numinlets": 2,
                    "numoutlets": 5,
                    "outlettype": [ "dictionary", "", "", "", "" ],
                    "patching_rect": [ 1170.0, 536.0, 340.0, 200.0 ],
                    "saved_object_attributes": {
                        "legacy": 0,
                        "parameter_enable": 0,
                        "parameter_mappable": 0
                    }
                }
            },
            {
                "box": {
                    "id": "obj-22",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 1055.0, 660.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-20",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 1071.0, 521.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-18",
                    "maxclass": "newobj",
                    "numinlets": 2,
                    "numoutlets": 5,
                    "outlettype": [ "dictionary", "", "", "", "" ],
                    "patching_rect": [ 1014.5, 582.0, 61.0, 22.0 ],
                    "saved_object_attributes": {
                        "legacy": 0,
                        "parameter_enable": 0,
                        "parameter_mappable": 0
                    },
                    "text": "dict fit2"
                }
            },
            {
                "box": {
                    "id": "obj-16",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 958.0, 335.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-17",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 182.0, 315.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-15",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 130.0, 346.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-14",
                    "maxclass": "dict.view",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 930.5, 758.0, 100.0, 100.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-12",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 916.0, 338.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-6",
                    "maxclass": "dict.view",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 433.0, 655.0, 357.0, 275.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-13",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 105.0, 425.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-11",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 234.0, 576.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-9",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 355.0, 581.0, 24.0, 24.0 ]
                }
            },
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
                    "patching_rect": [ 40.0, 260.0, 142.0, 22.0 ],
                    "text": "mlmat.modal~ 1 @gain 1"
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
                    "patching_rect": [ 669.0, 565.0, 300.0, 140.0 ],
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
                    "patching_rect": [ 695.0, 238.0, 150.0, 22.0 ]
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
                    "patching_rect": [ 695.0, 274.0, 150.0, 22.0 ]
                }
            },
            {
                "box": {
                    "attr": "structure",
                    "id": "obj-fitui",
                    "maxclass": "attrui",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 950.0, 60.0, 150.0, 22.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-df",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 950.0, 130.0, 70.0, 22.0 ],
                    "text": "dumpfit"
                }
            },
            {
                "box": {
                    "id": "obj-fitdict",
                    "maxclass": "newobj",
                    "numinlets": 2,
                    "numoutlets": 5,
                    "outlettype": [ "dictionary", "", "", "", "" ],
                    "patching_rect": [ 990.0, 305.0, 110.0, 22.0 ],
                    "saved_object_attributes": {
                        "legacy": 1,
                        "parameter_enable": 0,
                        "parameter_mappable": 0
                    },
                    "text": "dict fit.state"
                }
            },
            {
                "box": {
                    "id": "obj-pr-df",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 1070.0, 439.0, 110.0, 22.0 ],
                    "text": "print fit"
                }
            },
            {
                "box": {
                    "id": "obj-l-df",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 950.0, 35.0, 301.0, 20.0 ],
                    "text": "structure: partials / auto / bar / beam / string / rod / tube"
                }
            },
            {
                "box": {
                    "attr": "structure",
                    "id": "obj-5",
                    "maxclass": "attrui",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 395.0, 13.0, 150.0, 22.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-24",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 488.0, 170.0, 57.0, 22.0 ],
                    "text": "clearpins"
                }
            },
            {
                "box": {
                    "id": "obj-26",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 548.0, 170.0, 57.0, 22.0 ],
                    "text": "clearpins"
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
                    "destination": [ "obj-23", 0 ],
                    "source": [ "obj-10", 1 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-fit", 0 ],
                    "source": [ "obj-15", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-14", 0 ],
                    "order": 1,
                    "source": [ "obj-18", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-22", 0 ],
                    "order": 0,
                    "source": [ "obj-18", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-8", 0 ],
                    "source": [ "obj-19", 0 ]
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
                    "destination": [ "obj-18", 0 ],
                    "source": [ "obj-20", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-fit", 0 ],
                    "source": [ "obj-24", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-fit", 0 ],
                    "source": [ "obj-26", 0 ]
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
                    "destination": [ "obj-fit", 0 ],
                    "source": [ "obj-5", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-21", 0 ],
                    "order": 0,
                    "source": [ "obj-8", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-fit", 0 ],
                    "order": 1,
                    "source": [ "obj-8", 0 ]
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
                    "destination": [ "obj-fit", 0 ],
                    "source": [ "obj-df", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-11", 0 ],
                    "order": 0,
                    "source": [ "obj-fit", 1 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-13", 0 ],
                    "order": 1,
                    "source": [ "obj-fit", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-18", 0 ],
                    "order": 0,
                    "source": [ "obj-fit", 3 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-25", 1 ],
                    "order": 2,
                    "source": [ "obj-fit", 3 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-6", 0 ],
                    "order": 3,
                    "source": [ "obj-fit", 3 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-9", 0 ],
                    "order": 1,
                    "source": [ "obj-fit", 2 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-cell", 0 ],
                    "order": 0,
                    "source": [ "obj-fit", 2 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-fitdict", 0 ],
                    "order": 1,
                    "source": [ "obj-fit", 3 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 2 ],
                    "order": 1,
                    "source": [ "obj-fit", 1 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 1 ],
                    "order": 0,
                    "source": [ "obj-fit", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-16", 0 ],
                    "order": 1,
                    "source": [ "obj-fitdict", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-pr-df", 0 ],
                    "order": 0,
                    "source": [ "obj-fitdict", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-fit", 0 ],
                    "source": [ "obj-fitui", 0 ]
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
                    "destination": [ "obj-10", 0 ],
                    "order": 1,
                    "source": [ "obj-modal", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-gain", 0 ],
                    "order": 0,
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