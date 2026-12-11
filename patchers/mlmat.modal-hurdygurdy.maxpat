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
        "rect": [ 514.0, 586.0, 1150.0, 820.0 ],
        "bottomtoolbarpinned": 1,
        "description": "mlmat.modal hurdy-gurdy test",
        "digest": "A bowed string with a rattling coin: two contact objects at once.",
        "boxes": [
            {
                "box": {
                    "id": "obj-1",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 328.0, 343.0, 83.0, 22.0 ],
                    "text": "ex 2 mass 0.1"
                }
            },
            {
                "box": {
                    "floatoutput": 1,
                    "id": "obj-s-ex1speed",
                    "maxclass": "slider",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 528.0, 160.0, 160.0, 24.0 ],
                    "size": 1.0
                }
            },
            {
                "box": {
                    "id": "obj-m-ex1speed",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 528.0, 190.0, 160.0, 22.0 ],
                    "text": "ex 1 speed $1"
                }
            },
            {
                "box": {
                    "id": "obj-l-speed",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 528.0, 140.0, 160.0, 20.0 ],
                    "text": "bow speed (m/s)"
                }
            },
            {
                "box": {
                    "floatoutput": 1,
                    "id": "obj-s-ex1pressure",
                    "maxclass": "slider",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 728.0, 160.0, 160.0, 24.0 ],
                    "size": 1.0
                }
            },
            {
                "box": {
                    "id": "obj-m-ex1pressure",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 728.0, 190.0, 160.0, 22.0 ],
                    "text": "ex 1 pressure $1"
                }
            },
            {
                "box": {
                    "id": "obj-l-press",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 728.0, 140.0, 160.0, 20.0 ],
                    "text": "bow pressure (N)"
                }
            },
            {
                "box": {
                    "floatoutput": 1,
                    "id": "obj-s-ex1pos",
                    "maxclass": "slider",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 928.0, 160.0, 160.0, 24.0 ],
                    "size": 1.0
                }
            },
            {
                "box": {
                    "id": "obj-m-ex1pos",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 928.0, 190.0, 160.0, 22.0 ],
                    "text": "ex 1 pos $1"
                }
            },
            {
                "box": {
                    "id": "obj-l-pos4",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 928.0, 140.0, 160.0, 20.0 ],
                    "text": "bow position"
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
                    "text": "mlmat.modal_decompose @structure string @length 0.65 @tension 300 @density 7850 @area 0.785 @count 24 @damping 0.1 @dampbeta 0.15"
                }
            },
            {
                "box": {
                    "id": "obj-modal",
                    "maxclass": "newobj",
                    "numinlets": 3,
                    "numoutlets": 3,
                    "outlettype": [ "signal", "signal", "anything" ],
                    "patching_rect": [ 40.0, 160.0, 267.0, 22.0 ],
                    "text": "mlmat.modal~ 2 @gain 1 @exciters bow bounce"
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
                    "patching_rect": [ 320.0, 520.0, 22.0, 140.0 ]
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
                    "patching_rect": [ 440.0, 520.0, 22.0, 140.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-dac",
                    "maxclass": "ezdac~",
                    "numinlets": 2,
                    "numoutlets": 0,
                    "patching_rect": [ 540.0, 620.0, 45.0, 45.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-coin-on",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 40.0, 250.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-m-on",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 76.0, 250.0, 190.0, 22.0 ],
                    "text": "ex 2 type bounce"
                }
            },
            {
                "box": {
                    "id": "obj-coin-off",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 40.0, 285.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-m-off",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 76.0, 285.0, 190.0, 22.0 ],
                    "text": "ex 2 type off"
                }
            },
            {
                "box": {
                    "floatoutput": 1,
                    "id": "obj-s-pos",
                    "maxclass": "slider",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 320.0, 250.0, 140.0, 24.0 ],
                    "size": 1.0
                }
            },
            {
                "box": {
                    "id": "obj-m-pos",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 320.0, 280.0, 140.0, 22.0 ],
                    "text": "ex 2 pos $1 0.5"
                }
            },
            {
                "box": {
                    "id": "obj-m-mass",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 320.0, 315.0, 140.0, 22.0 ],
                    "text": "ex 2 mass 2"
                }
            },
            {
                "box": {
                    "id": "obj-l-coin",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 40.0, 232.0, 260.0, 20.0 ],
                    "text": "the coin on the string (rattle)"
                }
            },
            {
                "box": {
                    "id": "obj-l-pos",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 320.0, 232.0, 140.0, 20.0 ],
                    "text": "coin position"
                }
            },
            {
                "box": {
                    "id": "obj-lbl",
                    "linecount": 3,
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 40.0, 20.0, 800.0, 47.0 ],
                    "text": "The hurdy-gurdy: a bowed string with a coin rattling on it near the nut -- TWO contact objects at once (slot 1 the bow at 0.3, slot 2 a bouncing coin, placed by the ex message). Pickup 1 listens at the bridge, pickup 2 right over the rattle at 0.92. Click the top button to drop the coin on the singing string; move it while it rattles."
                }
            },
            {
                "box": {
                    "id": "obj-exmigrate-lb",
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
                    "id": "obj-exmigrate-state",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 100.0, 40.0, 497.0, 22.0 ],
                    "text": "ex 1 speed 0.05, ex 1 pressure 0.3, ex 1 pos 0.3, ex 2 pos 0.92, ex 2 mass 2, ex 2 stiff 1000"
                }
            },
            {
                "box": {
                    "id": "obj-pickmigrate-state",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 520.0, 20.0, 400.0, 22.0 ],
                    "text": "pickup 1 pos 0.05 0.5, pickup 2 pos 0.92 0.5"
                }
            },
            {
                "box": {
                    "id": "obj-2",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 553.0, 343.0, 77.0, 22.0 ],
                    "text": "strike 0.5 0.8"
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
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-2", 0 ]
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
                    "destination": [ "obj-m-off", 0 ],
                    "source": [ "obj-coin-off", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-on", 0 ],
                    "source": [ "obj-coin-on", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 2 ],
                    "source": [ "obj-dec", 1 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 1 ],
                    "source": [ "obj-dec", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-exmigrate-state", 0 ],
                    "order": 1,
                    "source": [ "obj-exmigrate-lb", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-pickmigrate-state", 0 ],
                    "order": 0,
                    "source": [ "obj-exmigrate-lb", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-exmigrate-state", 0 ]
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
                    "source": [ "obj-m-ex1pos", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-m-ex1pressure", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-m-ex1speed", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-m-mass", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-m-off", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-m-on", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-m-pos", 0 ]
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
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-pickmigrate-state", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-ex1pos", 0 ],
                    "source": [ "obj-s-ex1pos", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-ex1pressure", 0 ],
                    "source": [ "obj-s-ex1pressure", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-ex1speed", 0 ],
                    "source": [ "obj-s-ex1speed", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-pos", 0 ],
                    "source": [ "obj-s-pos", 0 ]
                }
            }
        ],
        "autosave": 0
    }
}