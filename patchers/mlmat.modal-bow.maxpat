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
        "rect": [ 453.0, 537.0, 1306.0, 800.0 ],
        "bottomtoolbarpinned": 1,
        "description": "mlmat.modal bow test",
        "digest": "A bowed string in stereo.",
        "boxes": [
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
                    "numinlets": 3,
                    "numoutlets": 3,
                    "outlettype": [ "signal", "signal", "anything" ],
                    "patching_rect": [ 151.0, 445.0, 225.0, 22.0 ],
                    "text": "mlmat.modal~ 2 @gain 1 @exciters bow"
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
                    "id": "obj-lbl",
                    "linecount": 2,
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 40.0, 20.0, 703.0, 33.0 ],
                    "text": "The bowed string -- Helmholtz stick-slip, the first self-oscillating sound in the package. Two bridge-side pickups in stereo. Pressure too low and it never sticks; too high and it drags the string along without slipping; speed sets the brightness and attack."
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
                    "floatoutput": 1,
                    "id": "obj-s-ex1speed",
                    "maxclass": "slider",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 300.0, 230.0, 160.0, 24.0 ],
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
                    "patching_rect": [ 300.0, 260.0, 160.0, 22.0 ],
                    "text": "ex 1 speed $1"
                }
            },
            {
                "box": {
                    "id": "obj-l-speed",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 300.0, 210.0, 160.0, 20.0 ],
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
                    "patching_rect": [ 500.0, 230.0, 160.0, 24.0 ],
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
                    "patching_rect": [ 500.0, 260.0, 160.0, 22.0 ],
                    "text": "ex 1 pressure $1"
                }
            },
            {
                "box": {
                    "id": "obj-l-press",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 500.0, 210.0, 160.0, 20.0 ],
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
                    "patching_rect": [ 700.0, 230.0, 160.0, 24.0 ],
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
                    "patching_rect": [ 700.0, 260.0, 160.0, 22.0 ],
                    "text": "ex 1 pos $1"
                }
            },
            {
                "box": {
                    "id": "obj-l-pos4",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 700.0, 210.0, 160.0, 20.0 ],
                    "text": "bow position"
                }
            },
            {
                "box": {
                    "attr": "gain",
                    "id": "obj-4",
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
                    "patching_rect": [ 100.0, 40.0, 400.0, 22.0 ],
                    "text": "ex 1 speed 0.05, ex 1 pressure 0.3, ex 1 pos 0.3"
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
                    "text": "pickup 1 pos 0.05 0.5, pickup 2 pos 0.95 0.5"
                }
            },
            {
                "box": {
                    "attr": "mass",
                    "id": "obj-1",
                    "maxclass": "attrui",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 859.0, 166.0, 150.0, 22.0 ]
                }
            },
            {
                "box": {
                    "attr": "masswidth",
                    "id": "obj-2",
                    "maxclass": "attrui",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 863.0, 217.0, 150.0, 22.0 ]
                }
            },
            {
                "box": {
                    "attr": "masspos",
                    "id": "obj-3",
                    "maxclass": "attrui",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 1016.0, 217.0, 230.0, 22.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-5",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 35.0, 217.0, 51.0, 22.0 ],
                    "text": "input $1"
                }
            },
            {
                "box": {
                    "attr": "touchpos",
                    "id": "obj-6",
                    "maxclass": "attrui",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 747.0, 417.0, 337.0, 22.0 ]
                }
            },
            {
                "box": {
                    "attr": "touchwidth",
                    "id": "obj-7",
                    "maxclass": "attrui",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 740.0, 378.0, 150.0, 22.0 ]
                }
            },
            {
                "box": {
                    "attr": "touchdepth",
                    "id": "obj-8",
                    "maxclass": "attrui",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 751.0, 454.0, 150.0, 22.0 ]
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
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-3", 0 ]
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
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-5", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-6", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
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
                    "destination": [ "obj-dec", 0 ],
                    "source": [ "obj-bang", 0 ]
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
            }
        ],
        "autosave": 0
    }
}