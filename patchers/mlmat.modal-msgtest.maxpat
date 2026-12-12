{
    "patcher": {
        "fileversion": 1,
        "appversion": {
            "major": 9,
            "minor": 2,
            "revision": 2,
            "architecture": "x64",
            "modernui": 1
        },
        "classnamespace": "box",
        "rect": [ 198.0, 571.0, 1742.0, 720.0 ],
        "bottomtoolbarpinned": 1,
        "description": "mlmat.modal message level test",
        "digest": "Strike and pluck output level comparison across structures with correct per-structure parameters.",
        "boxes": [
            {
                "box": {
                    "fontsize": 30.0,
                    "format": 6,
                    "id": "obj-12",
                    "maxclass": "flonum",
                    "numinlets": 1,
                    "numoutlets": 2,
                    "outlettype": [ "", "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 513.0, 627.0, 273.0, 42.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-10",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 497.0, 593.0, 39.0, 22.0 ],
                    "text": "atodb"
                }
            },
            {
                "box": {
                    "format": 6,
                    "id": "obj-9",
                    "maxclass": "flonum",
                    "numinlets": 1,
                    "numoutlets": 2,
                    "outlettype": [ "", "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 424.0, 665.0, 148.0, 22.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-7",
                    "maxclass": "newobj",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "float" ],
                    "patching_rect": [ 460.0, 552.0, 88.0, 22.0 ],
                    "text": "peakamp~ 500"
                }
            },
            {
                "box": {
                    "id": "obj-6",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 573.0, 485.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-4",
                    "maxclass": "meter~",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "float" ],
                    "patching_rect": [ 824.0, 602.0, 306.0, 37.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-3",
                    "markers": [ -60, -48, -36, -24, -12, -6, 0, 6 ],
                    "markersused": 8,
                    "maxclass": "levelmeter~",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 628.0, 618.0, 128.0, 64.0 ]
                }
            },
            {
                "box": {
                    "format": 6,
                    "id": "obj-2",
                    "maxclass": "flonum",
                    "numinlets": 1,
                    "numoutlets": 2,
                    "outlettype": [ "", "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 296.0, 609.0, 148.0, 22.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-1",
                    "markers": [ -60, -48, -36, -24, -12, -6, 0, 6 ],
                    "markersused": 8,
                    "maxclass": "levelmeter~",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 296.0, 531.0, 128.0, 64.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-lbl",
                    "linecount": 2,
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 40.0, -42.0, 1200.0, 33.0 ],
                    "text": "Message level test: strike and pluck at amp 1, auto-normalized by the coupling sum. Bang one decompose at a time (each has its structure's correct parameters), then fire strike and pluck. The peak levels should be within ~10 dB of each other across structures."
                }
            },
            {
                "box": {
                    "id": "obj-lb",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "patching_rect": [ 40.0, 500.0, 60.0, 22.0 ],
                    "text": "loadbang"
                }
            },
            {
                "box": {
                    "id": "obj-bang-string",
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
                    "id": "obj-dec-string",
                    "linecount": 2,
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 3,
                    "outlettype": [ "jit_matrix", "jit_matrix", "" ],
                    "patching_rect": [ 70.0, 60.0, 560.0, 35.0 ],
                    "text": "mlmat.modal_decompose @structure string @length 0.65 @tension 300 @density 7850 @area 0.785 @count 24 @damping 0.05 @dampbeta 0.25"
                }
            },
            {
                "box": {
                    "id": "obj-l-string",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 40.0, 40.0, 120.0, 20.0 ],
                    "text": "STRING (f1~169)"
                }
            },
            {
                "box": {
                    "id": "obj-bang-bar",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 40.0, 100.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-dec-bar",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 3,
                    "outlettype": [ "jit_matrix", "jit_matrix", "" ],
                    "patching_rect": [ 70.0, 100.0, 560.0, 22.0 ],
                    "text": "mlmat.modal_decompose @structure bar @count 64 @youngs 200 @density 7850 @damping 0.15"
                }
            },
            {
                "box": {
                    "id": "obj-l-bar",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 40.0, 80.0, 120.0, 20.0 ],
                    "text": "BAR"
                }
            },
            {
                "box": {
                    "id": "obj-bang-plate",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 40.0, 140.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-dec-plate",
                    "linecount": 2,
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 3,
                    "outlettype": [ "jit_matrix", "jit_matrix", "" ],
                    "patching_rect": [ 70.0, 140.0, 560.0, 35.0 ],
                    "text": "mlmat.modal_decompose @structure plate @width 0.35 @height 0.25 @thickness 0.004 @nx 10 @ny 7 @count 24 @damping 3 @dampbeta 2"
                }
            },
            {
                "box": {
                    "id": "obj-l-plate",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 40.0, 120.0, 120.0, 20.0 ],
                    "text": "PLATE"
                }
            },
            {
                "box": {
                    "id": "obj-bang-tube",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 40.0, 180.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-dec-tube",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 3,
                    "outlettype": [ "jit_matrix", "jit_matrix", "" ],
                    "patching_rect": [ 70.0, 180.0, 657.0, 22.0 ],
                    "text": "mlmat.modal_decompose @structure tube @length 0.6 @radius 0.008 @sealed 1 @count 12 @damping 1 @dampbeta 1"
                }
            },
            {
                "box": {
                    "id": "obj-l-tube",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 40.0, 160.0, 120.0, 20.0 ],
                    "text": "TUBE (stopped)"
                }
            },
            {
                "box": {
                    "id": "obj-bang-membrane",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 40.0, 220.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-dec-membrane",
                    "linecount": 2,
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 3,
                    "outlettype": [ "jit_matrix", "jit_matrix", "" ],
                    "patching_rect": [ 70.0, 220.0, 560.0, 35.0 ],
                    "text": "mlmat.modal_decompose @structure membrane @width 0.5 @height 0.3 @nx 12 @ny 8 @tension 500 @density 0.2 @count 24 @damping 5 @dampbeta 2"
                }
            },
            {
                "box": {
                    "id": "obj-l-membrane",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 40.0, 200.0, 169.0, 20.0 ],
                    "text": "MEMBRANE (correct params)"
                }
            },
            {
                "box": {
                    "id": "obj-modal",
                    "maxclass": "newobj",
                    "numinlets": 3,
                    "numoutlets": 2,
                    "outlettype": [ "signal", "anything" ],
                    "patching_rect": [ 743.0, 542.0, 300.0, 22.0 ],
                    "text": "mlmat.modal~ 1 @gain 1"
                }
            },
            {
                "box": {
                    "id": "obj-l-strike",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 1313.0, 500.0, 240.0, 20.0 ],
                    "text": "STRIKE: amp 1 = ~0 dB (auto-normalized)"
                }
            },
            {
                "box": {
                    "format": 6,
                    "id": "obj-n-strike",
                    "maxclass": "flonum",
                    "numinlets": 1,
                    "numoutlets": 2,
                    "outlettype": [ "", "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 1283.0, 531.0, 80.0, 22.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-m-strike",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 1403.0, 525.0, 120.0, 22.0 ],
                    "text": "strike 0.5 $1"
                }
            },
            {
                "box": {
                    "id": "obj-b-strike",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 1533.0, 525.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-l-pluck",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 1313.0, 565.0, 240.0, 20.0 ],
                    "text": "PLUCK: amp 1 = ~0 dB (auto-normalized)"
                }
            },
            {
                "box": {
                    "format": 6,
                    "id": "obj-n-pluck",
                    "maxclass": "flonum",
                    "numinlets": 1,
                    "numoutlets": 2,
                    "outlettype": [ "", "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 1283.0, 596.0, 80.0, 22.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-m-pluck",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 1403.0, 590.0, 120.0, 22.0 ],
                    "text": "pluck 0.5 $1"
                }
            },
            {
                "box": {
                    "id": "obj-b-pluck",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 1533.0, 590.0, 24.0, 24.0 ]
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
                    "patching_rect": [ 1050.0, 60.0, 22.0, 140.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-dac",
                    "maxclass": "ezdac~",
                    "numinlets": 2,
                    "numoutlets": 0,
                    "patching_rect": [ 1200.0, 60.0, 45.0, 45.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-pr-pitch",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 660.0, 260.0, 90.0, 22.0 ],
                    "text": "print pitch"
                }
            }
        ],
        "lines": [
            {
                "patchline": {
                    "destination": [ "obj-2", 0 ],
                    "source": [ "obj-1", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-12", 0 ],
                    "source": [ "obj-10", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-10", 0 ],
                    "order": 0,
                    "source": [ "obj-7", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-9", 0 ],
                    "order": 1,
                    "source": [ "obj-7", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-pluck", 0 ],
                    "source": [ "obj-b-pluck", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-strike", 0 ],
                    "source": [ "obj-b-strike", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-dec-bar", 0 ],
                    "source": [ "obj-bang-bar", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-dec-membrane", 0 ],
                    "source": [ "obj-bang-membrane", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-dec-plate", 0 ],
                    "source": [ "obj-bang-plate", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-dec-string", 0 ],
                    "source": [ "obj-bang-string", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-dec-tube", 0 ],
                    "source": [ "obj-bang-tube", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 2 ],
                    "source": [ "obj-dec-bar", 1 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 1 ],
                    "source": [ "obj-dec-bar", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 2 ],
                    "source": [ "obj-dec-membrane", 1 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 1 ],
                    "source": [ "obj-dec-membrane", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 2 ],
                    "source": [ "obj-dec-plate", 1 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 1 ],
                    "source": [ "obj-dec-plate", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 2 ],
                    "source": [ "obj-dec-string", 1 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 1 ],
                    "source": [ "obj-dec-string", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-pr-pitch", 0 ],
                    "source": [ "obj-dec-string", 2 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 2 ],
                    "source": [ "obj-dec-tube", 1 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 1 ],
                    "source": [ "obj-dec-tube", 0 ]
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
                    "destination": [ "obj-dec-string", 0 ],
                    "source": [ "obj-lb", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-m-pluck", 0 ]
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
                    "destination": [ "obj-1", 0 ],
                    "order": 3,
                    "source": [ "obj-modal", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-4", 0 ],
                    "order": 1,
                    "source": [ "obj-modal", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-7", 0 ],
                    "order": 2,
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
                    "destination": [ "obj-m-pluck", 0 ],
                    "source": [ "obj-n-pluck", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-strike", 0 ],
                    "source": [ "obj-n-strike", 0 ]
                }
            }
        ],
        "autosave": 0
    }
}