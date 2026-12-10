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
        "rect": [ 318.0, 105.0, 1100.0, 800.0 ],
        "bottomtoolbarpinned": 1,
        "description": "mlmat.modal bow/disturb2 multi-input test",
        "digest": "A bowed string with a rattle, struck and blown.",
        "boxes": [
            {
                "box": {
                    "id": "obj-7",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 954.0, 261.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-2",
                    "maxclass": "newobj",
                    "numinlets": 2,
                    "numoutlets": 5,
                    "outlettype": [ "dictionary", "", "", "", "" ],
                    "patching_rect": [ 825.0, 284.0, 61.0, 22.0 ],
                    "saved_object_attributes": {
                        "legacy": 0,
                        "parameter_enable": 0,
                        "parameter_mappable": 0
                    },
                    "text": "dict"
                }
            },
            {
                "box": {
                    "id": "obj-5",
                    "maxclass": "newobj",
                    "numinlets": 2,
                    "numoutlets": 2,
                    "outlettype": [ "", "" ],
                    "patching_rect": [ 809.0, 224.0, 116.0, 22.0 ],
                    "text": "routepass dictionary"
                }
            },
            {
                "box": {
                    "id": "obj-3",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 454.0, 287.0, 292.0, 22.0 ],
                    "text": "dictionary mlmat_modal_state_968609150"
                }
            },
            {
                "box": {
                    "id": "obj-1",
                    "maxclass": "dict.view",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 784.0, 334.0, 341.0, 505.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-lbl",
                    "linecount": 2,
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 556.0, 29.0, 760.0, 33.0 ],
                    "text": "The rattle-bow (a berimbau) -- a bowed string with a two-sided barrier rattle at 0.7: bow pressure morphs clean tone into buzz. Mallet strikes tap input 1 (pos 0.9), a noise wash blows input 2 (pos 0.5, windowed 0.1); stereo bridge/nut pickups."
                }
            },
            {
                "box": {
                    "id": "obj-lb",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "patching_rect": [ 40.0, 40.0, 60.0, 22.0 ],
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
                    "id": "obj-dec",
                    "linecount": 2,
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 3,
                    "outlettype": [ "jit_matrix", "jit_matrix", "" ],
                    "patching_rect": [ 40.0, 100.0, 560.0, 35.0 ],
                    "text": "mlmat.modal_decompose @structure string @length 0.65 @tension 300 @density 7850 @area 0.785 @count 24 @damping 0.05 @dampbeta 0.25"
                }
            },
            {
                "box": {
                    "id": "obj-modal",
                    "maxclass": "newobj",
                    "numinlets": 4,
                    "numoutlets": 3,
                    "outlettype": [ "signal", "signal", "anything" ],
                    "patching_rect": [ 40.0, 160.0, 671.0, 22.0 ],
                    "text": "mlmat.modal~ 2 2 @gain 20000 @exciters \"bow disturb2\""
                }
            },
            {
                "box": {
                    "id": "obj-t-strike",
                    "maxclass": "toggle",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "int" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 40.0, 230.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-metro",
                    "maxclass": "newobj",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "patching_rect": [ 70.0, 230.0, 63.0, 22.0 ],
                    "text": "metro 500"
                }
            },
            {
                "box": {
                    "id": "obj-click",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "signal" ],
                    "patching_rect": [ 140.0, 230.0, 50.0, 22.0 ],
                    "text": "click~"
                }
            },
            {
                "box": {
                    "id": "obj-l-strike",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 40.0, 205.0, 223.0, 20.0 ],
                    "text": "input 1 (click): mallet strikes near the nut"
                }
            },
            {
                "box": {
                    "id": "obj-noise",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "signal" ],
                    "patching_rect": [ 240.0, 230.0, 50.0, 22.0 ],
                    "text": "noise~"
                }
            },
            {
                "box": {
                    "id": "obj-in2gain",
                    "maxclass": "gain~",
                    "multichannelvariant": 0,
                    "numinlets": 1,
                    "numoutlets": 2,
                    "outlettype": [ "signal", "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 300.0, 230.0, 22.0, 60.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-l-in2",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 240.0, 205.0, 331.0, 20.0 ],
                    "text": "input 2 (noise): a wind wash on the middle, through the fader"
                }
            },
            {
                "box": {
                    "id": "obj-state-ex",
                    "linecount": 2,
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 100.0, 40.0, 400.0, 35.0 ],
                    "text": "ex 1 pos 0.13, ex 1 width 0.03, ex 1 speed 0.1, ex 1 pressure 0.3, ex 2 pos 0.7, ex 2 dist 0.5, ex 2 stiff 50, ex 2 damp 2"
                }
            },
            {
                "box": {
                    "id": "obj-state-io",
                    "linecount": 2,
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 100.0, 62.0, 400.0, 35.0 ],
                    "text": "pickup 1 pos 0.05 0.5, pickup 2 pos 0.95 0.5, input 1 pos 0.9, input 1 width 0.02, input 2 pos 0.5, input 2 width 0.1"
                }
            },
            {
                "box": {
                    "id": "obj-gainl",
                    "maxclass": "gain~",
                    "multichannelvariant": 0,
                    "numinlets": 1,
                    "numoutlets": 2,
                    "outlettype": [ "signal", "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 300.0, 520.0, 22.0, 140.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-gainr",
                    "maxclass": "gain~",
                    "multichannelvariant": 0,
                    "numinlets": 1,
                    "numoutlets": 2,
                    "outlettype": [ "signal", "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 420.0, 520.0, 22.0, 140.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-dac",
                    "maxclass": "ezdac~",
                    "numinlets": 2,
                    "numoutlets": 0,
                    "patching_rect": [ 500.0, 620.0, 45.0, 45.0 ]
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
                    "patching_rect": [ 603.0, 130.0, 150.0, 22.0 ]
                }
            },
            {
                "box": {
                    "floatoutput": 1,
                    "id": "obj-s-bpress",
                    "maxclass": "slider",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 500.0, 470.0, 160.0, 24.0 ],
                    "size": 1.0
                }
            },
            {
                "box": {
                    "id": "obj-m-bpress",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 500.0, 500.0, 160.0, 22.0 ],
                    "text": "ex 1 pressure $1"
                }
            },
            {
                "box": {
                    "id": "obj-l-obj-s-bpress",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 500.0, 445.0, 160.0, 20.0 ],
                    "text": "bow pressure (N)"
                }
            },
            {
                "box": {
                    "floatoutput": 1,
                    "id": "obj-s-bspeed",
                    "maxclass": "slider",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 680.0, 470.0, 160.0, 24.0 ],
                    "size": 1.0
                }
            },
            {
                "box": {
                    "id": "obj-m-bspeed",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 680.0, 500.0, 160.0, 22.0 ],
                    "text": "ex 1 speed $1"
                }
            },
            {
                "box": {
                    "id": "obj-l-obj-s-bspeed",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 680.0, 445.0, 160.0, 20.0 ],
                    "text": "bow speed (m/s)"
                }
            },
            {
                "box": {
                    "floatoutput": 1,
                    "id": "obj-s-rdist",
                    "maxclass": "slider",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 860.0, 470.0, 160.0, 24.0 ],
                    "size": 2.0
                }
            },
            {
                "box": {
                    "id": "obj-m-rdist",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 860.0, 500.0, 160.0, 22.0 ],
                    "text": "ex 2 dist $1"
                }
            },
            {
                "box": {
                    "id": "obj-l-obj-s-rdist",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 860.0, 445.0, 160.0, 20.0 ],
                    "text": "rattle distance (mm)"
                }
            },
            {
                "box": {
                    "floatoutput": 1,
                    "id": "obj-s-rpos",
                    "maxclass": "slider",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 1040.0, 470.0, 160.0, 24.0 ],
                    "size": 1.0
                }
            },
            {
                "box": {
                    "id": "obj-m-rpos",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 1040.0, 500.0, 160.0, 22.0 ],
                    "text": "ex 2 pos $1"
                }
            },
            {
                "box": {
                    "id": "obj-l-obj-s-rpos",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 1040.0, 445.0, 160.0, 20.0 ],
                    "text": "rattle position"
                }
            },
            {
                "box": {
                    "floatoutput": 1,
                    "id": "obj-s-in1g",
                    "maxclass": "slider",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 40.0, 335.0, 120.0, 24.0 ],
                    "size": 5.0
                }
            },
            {
                "box": {
                    "id": "obj-s-in1g-m",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 40.0, 365.0, 120.0, 22.0 ],
                    "text": "input 1 gain $1"
                }
            },
            {
                "box": {
                    "id": "obj-s-in1g-l",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 40.0, 310.0, 149.0, 20.0 ],
                    "text": "input 1 gain (the click trim)"
                }
            },
            {
                "box": {
                    "floatoutput": 1,
                    "id": "obj-s-in2g",
                    "maxclass": "slider",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 240.0, 335.0, 120.0, 24.0 ],
                    "size": 5.0
                }
            },
            {
                "box": {
                    "id": "obj-s-in2g-m",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 240.0, 365.0, 120.0, 22.0 ],
                    "text": "input 2 gain $1"
                }
            },
            {
                "box": {
                    "id": "obj-s-in2g-l",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 240.0, 310.0, 154.0, 20.0 ],
                    "text": "input 2 gain (the noise trim)"
                }
            },
            {
                "box": {
                    "id": "obj-l-dd",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 40.0, 545.0, 321.0, 20.0 ],
                    "text": "the state as ONE dictionary: dumpdict, then recall by name"
                }
            },
            {
                "box": {
                    "id": "obj-b-dd",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 40.0, 570.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-m-dd",
                    "linecount": 7,
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 79.5, 644.0, 45.0, 102.0 ],
                    "text": "dictionary mlmat_modal_state_968609150"
                }
            },
            {
                "box": {
                    "id": "obj-dd",
                    "maxclass": "newobj",
                    "numinlets": 2,
                    "numoutlets": 5,
                    "outlettype": [ "dictionary", "", "", "", "" ],
                    "patching_rect": [ 140.0, 570.0, 90.0, 22.0 ],
                    "saved_object_attributes": {
                        "legacy": 1,
                        "parameter_enable": 0,
                        "parameter_mappable": 0
                    },
                    "text": "dict rb.state"
                }
            },
            {
                "box": {
                    "id": "obj-pr-dd",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 240.0, 570.0, 90.0, 22.0 ],
                    "text": "print rb.state"
                }
            },
            {
                "box": {
                    "id": "obj-m-recall",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 350.0, 570.0, 110.0, 22.0 ],
                    "text": "dict rb.state"
                }
            },
            {
                "box": {
                    "id": "obj-l-recall",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 350.0, 545.0, 160.0, 20.0 ],
                    "text": "recall: apply the named dict"
                }
            },
            {
                "box": {
                    "id": "obj-4",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 756.0, 130.0, 57.0, 22.0 ],
                    "text": "dumpdict"
                }
            }
        ],
        "lines": [
            {
                "patchline": {
                    "destination": [ "obj-1", 0 ],
                    "order": 0,
                    "source": [ "obj-2", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "order": 1,
                    "source": [ "obj-2", 0 ]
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
                    "destination": [ "obj-2", 0 ],
                    "source": [ "obj-5", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-2", 0 ],
                    "source": [ "obj-7", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-dd", 0 ],
                    "source": [ "obj-b-dd", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-dec", 0 ],
                    "source": [ "obj-bang", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-click", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-pr-dd", 0 ],
                    "source": [ "obj-dd", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 3 ],
                    "source": [ "obj-dec", 1 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 2 ],
                    "source": [ "obj-dec", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-dac", 0 ],
                    "source": [ "obj-gainl", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-dac", 1 ],
                    "source": [ "obj-gainr", 0 ]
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
                    "destination": [ "obj-modal", 1 ],
                    "source": [ "obj-in2gain", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-dec", 0 ],
                    "order": 2,
                    "source": [ "obj-lb", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-state-ex", 0 ],
                    "order": 1,
                    "source": [ "obj-lb", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-state-io", 0 ],
                    "order": 0,
                    "source": [ "obj-lb", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-m-bpress", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-m-bspeed", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-m-dd", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-m-rdist", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-m-recall", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-m-rpos", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-click", 0 ],
                    "source": [ "obj-metro", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-3", 1 ],
                    "order": 1,
                    "source": [ "obj-modal", 2 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-5", 0 ],
                    "order": 0,
                    "source": [ "obj-modal", 2 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-gainl", 0 ],
                    "source": [ "obj-modal", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-gainr", 0 ],
                    "source": [ "obj-modal", 1 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-dd", 1 ],
                    "order": 2,
                    "source": [ "obj-modal", 2 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-in2gain", 0 ],
                    "source": [ "obj-noise", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-bpress", 0 ],
                    "source": [ "obj-s-bpress", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-bspeed", 0 ],
                    "source": [ "obj-s-bspeed", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-s-in1g-m", 0 ],
                    "source": [ "obj-s-in1g", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-s-in1g-m", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-s-in2g-m", 0 ],
                    "source": [ "obj-s-in2g", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-s-in2g-m", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-rdist", 0 ],
                    "source": [ "obj-s-rdist", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-rpos", 0 ],
                    "source": [ "obj-s-rpos", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-state-ex", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-state-io", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-metro", 0 ],
                    "source": [ "obj-t-strike", 0 ]
                }
            }
        ],
        "autosave": 0
    }
}