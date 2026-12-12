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
        "rect": [ -33.0, 427.0, 1704.0, 852.0 ],
        "bottomtoolbarpinned": 1,
        "description": "mlmat.modal exciter level test",
        "digest": "Exciter output level comparison across structures at nominal parameters.",
        "boxes": [
            {
                "box": {
                    "id": "obj-32",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 830.0, 620.0, 47.0, 22.0 ],
                    "text": "pluck 1"
                }
            },
            {
                "box": {
                    "id": "obj-27",
                    "maxclass": "toggle",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "int" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 1333.9, 294.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-28",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 1333.9, 323.0, 83.0, 22.0 ],
                    "text": "ex 3 active $1"
                }
            },
            {
                "box": {
                    "id": "obj-23",
                    "maxclass": "toggle",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "int" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 1162.0, 294.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-26",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 1162.0, 323.0, 83.0, 22.0 ],
                    "text": "ex 1 active $1"
                }
            },
            {
                "box": {
                    "id": "obj-19",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 1320.9, 671.0, 79.0, 22.0 ],
                    "text": "ex 2 trigger 1"
                }
            },
            {
                "box": {
                    "id": "obj-24",
                    "maxclass": "toggle",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "int" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 1242.0, 289.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-20",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 1242.0, 318.0, 83.0, 22.0 ],
                    "text": "ex 2 active $1"
                }
            },
            {
                "box": {
                    "id": "obj-22",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 905.0, 218.0, 72.0, 22.0 ],
                    "text": "ex 1 foo bar"
                }
            },
            {
                "box": {
                    "id": "obj-21",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 1017.0, 213.0, 85.0, 22.0 ],
                    "text": "ex 1 type read"
                }
            },
            {
                "box": {
                    "id": "obj-16",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 1266.0, 526.0, 32.0, 22.0 ],
                    "text": "print"
                }
            },
            {
                "box": {
                    "id": "obj-14",
                    "maxclass": "dict.view",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 1307.0, 959.0, 100.0, 100.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-8",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 1087.0, 853.0, 85.0, 22.0 ],
                    "text": "ex 2 trigger 30"
                }
            },
            {
                "box": {
                    "id": "obj-4",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 991.0, 944.0, 87.0, 22.0 ],
                    "text": "ex 2 mass 100"
                }
            },
            {
                "box": {
                    "id": "obj-15",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 938.0, 889.0, 79.0, 22.0 ],
                    "text": "ex 2 trigger 1"
                }
            },
            {
                "box": {
                    "id": "obj-13",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 1390.0, 576.0, 88.0, 22.0 ],
                    "text": "ex 1 type reed,"
                }
            },
            {
                "box": {
                    "id": "obj-6",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 1042.0, 687.0, 150.0, 20.0 ],
                    "text": "MUTE"
                }
            },
            {
                "box": {
                    "id": "obj-5",
                    "maxclass": "meter~",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "float" ],
                    "patching_rect": [ 491.0, 737.0, 368.0, 80.0 ]
                }
            },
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
                    "patching_rect": [ 337.0, 441.0, 1300.0, 33.0 ],
                    "text": "Exciter level test: each exciter type at its NOMINAL parameters on each structure, all at @gain 1. Bang a decompose (loads the model), then click an exciter button and note the peak. The exciters are: bow (pos 0.13, speed 0.05, pressure 0.3), hammer (pos 0.3, mass 5g, stiff 50 N/mm), bounce (pos 0.95, mass 5g), reed (pos 0.95, stiff 8 kPa, pressure 3), jet (pos 0.5, speed 12, pressure 1)."
                }
            },
            {
                "box": {
                    "id": "obj-lb",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "patching_rect": [ 40.0, 700.0, 60.0, 22.0 ],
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
                    "patching_rect": [ 80.0, 37.0, 560.0, 35.0 ],
                    "text": "mlmat.modal_decompose @structure string @length 0.65 @tension 300 @density 7850 @area 0.785 @count 24 @damping 0.05 @dampbeta 0.25"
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
                    "patching_rect": [ 40.0, 90.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-dec-bar",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 3,
                    "outlettype": [ "jit_matrix", "jit_matrix", "" ],
                    "patching_rect": [ 70.0, 90.0, 560.0, 22.0 ],
                    "text": "mlmat.modal_decompose @structure bar @count 64 @youngs 200 @density 7850 @damping 0.15"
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
                    "patching_rect": [ 40.0, 120.0, 24.0, 24.0 ]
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
                    "patching_rect": [ 70.0, 120.0, 560.0, 35.0 ],
                    "text": "mlmat.modal_decompose @structure plate @width 0.35 @height 0.25 @thickness 0.004 @nx 10 @ny 7 @count 24 @damping 3 @dampbeta 2"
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
                    "patching_rect": [ 40.0, 150.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-dec-tube",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 3,
                    "outlettype": [ "jit_matrix", "jit_matrix", "" ],
                    "patching_rect": [ 70.0, 150.0, 657.0, 22.0 ],
                    "text": "mlmat.modal_decompose @structure tube @length 0.6 @radius 0.008 @sealed 1 @count 12 @damping 1 @dampbeta 1"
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
                    "patching_rect": [ 40.0, 180.0, 24.0, 24.0 ]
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
                    "patching_rect": [ 70.0, 180.0, 560.0, 35.0 ],
                    "text": "mlmat.modal_decompose @structure membrane @width 0.5 @height 0.3 @nx 12 @ny 8 @tension 500 @density 0.2 @count 24 @damping 5 @dampbeta 2"
                }
            },
            {
                "box": {
                    "id": "obj-modal",
                    "maxclass": "newobj",
                    "numinlets": 3,
                    "numoutlets": 2,
                    "outlettype": [ "signal", "anything" ],
                    "patching_rect": [ 997.0, 481.0, 299.0, 22.0 ],
                    "text": "mlmat.modal~ 1 @gain 1 @exciters bow hammer reed"
                }
            },
            {
                "box": {
                    "id": "obj-l-bow",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 1141.0, 712.0, 263.0, 20.0 ],
                    "text": "BOW (ex 1: pos 0.13, speed 0.05, pressure 0.3)"
                }
            },
            {
                "box": {
                    "id": "obj-m-bow-on",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 1141.0, 737.0, 292.0, 22.0 ],
                    "text": "ex 1 pos 0.13 0.5, ex 1 speed 0.05, ex 1 pressure 0.3"
                }
            },
            {
                "box": {
                    "id": "obj-l-hammer",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 1293.0, 621.0, 236.0, 20.0 ],
                    "text": "HAMMER (ex 2: pos 0.3, mass 5g, stiff 50)"
                }
            },
            {
                "box": {
                    "id": "obj-m-hammer-on",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 1317.5, 647.0, 233.0, 22.0 ],
                    "text": "ex 2 pos 0.3 0.5, ex 2 mass 5, ex 2 stiff 50"
                }
            },
            {
                "box": {
                    "id": "obj-l-reed",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 1495.0, 744.0, 227.0, 20.0 ],
                    "text": "REED (ex 3: pos 0.95, stiff 8, pressure 3)"
                }
            },
            {
                "box": {
                    "id": "obj-m-reed-on",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 1483.0, 766.0, 251.0, 22.0 ],
                    "text": "ex 3 pos 0.95 0.5, ex 3 stiff 8, ex 3 pressure 3"
                }
            },
            {
                "box": {
                    "id": "obj-l-strike",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 915.0, 759.2, 282.0, 20.0 ],
                    "text": "STRIKE reference (amp 1 = ~0 dB, for comparison)"
                }
            },
            {
                "box": {
                    "id": "obj-m-strike",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 821.0, 665.0, 47.0, 22.0 ],
                    "text": "strike 1"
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
                    "patching_rect": [ 1150.0, 60.0, 22.0, 140.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-dac",
                    "maxclass": "ezdac~",
                    "numinlets": 2,
                    "numoutlets": 0,
                    "patching_rect": [ 1300.0, 60.0, 45.0, 45.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-17",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 1640.0, 451.0, 55.0, 22.0 ],
                    "text": "dump $1"
                }
            },
            {
                "box": {
                    "id": "obj-18",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 1698.0, 451.0, 50.0, 22.0 ],
                    "text": "dict $1"
                }
            },
            {
                "box": {
                    "id": "obj-25",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 1751.0, 451.0, 74.0, 22.0 ],
                    "text": "dumpdict $1"
                }
            },
            {
                "box": {
                    "attr": "pluckpos",
                    "id": "obj-29",
                    "maxclass": "attrui",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 454.0, 385.0, 257.0, 22.0 ]
                }
            },
            {
                "box": {
                    "attr": "strikepos",
                    "id": "obj-30",
                    "maxclass": "attrui",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 454.0, 409.0, 257.0, 22.0 ]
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
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-13", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-15", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-17", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-18", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-19", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-20", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-21", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-22", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-26", 0 ],
                    "source": [ "obj-23", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-20", 0 ],
                    "source": [ "obj-24", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-25", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-26", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-28", 0 ],
                    "source": [ "obj-27", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-28", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-29", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-30", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-32", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-4", 0 ]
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
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-8", 0 ]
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
                    "source": [ "obj-m-bow-on", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-m-hammer-on", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-m-reed-on", 0 ]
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
                    "destination": [ "obj-16", 0 ],
                    "source": [ "obj-modal", 1 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-5", 0 ],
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
            }
        ],
        "autosave": 0
    }
}