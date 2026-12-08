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
        "rect": [ 100.0, 100.0, 1100.0, 800.0 ],
        "bottomtoolbarpinned": 1,
        "description": "mlmat.modal bounce test",
        "digest": "A mass resting on a ringing string: the rattle.",
        "boxes": [
            {
                "box": {
                    "id": "obj-5",
                    "maxclass": "toggle",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "int" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 121.0, 423.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-3",
                    "maxclass": "newobj",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "patching_rect": [ 76.0, 382.0, 63.0, 22.0 ],
                    "text": "metro 500"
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
                    "text": "mlmat.modal_decompose @structure string @length 0.65 @tension 300 @density 7850 @area 0.785 @inertia 0.049 @count 24 @damping 0.2 @dampbeta 0.3"
                }
            },
            {
                "box": {
                    "id": "obj-modal",
                    "maxclass": "newobj",
                    "numinlets": 3,
                    "numoutlets": 2,
                    "outlettype": [ "signal", "signal" ],
                    "patching_rect": [ 40.0, 160.0, 658.0, 22.0 ],
                    "text": "mlmat.modal~ @pickpos 0.05 @gain 200 @ex1type bounce @ex1mass 2 @ex1stiff 1000 @ex1damp 0.05 @ex1pos 0.95"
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
                    "patching_rect": [ 40.0, 20.0, 996.0, 33.0 ],
                    "text": "A coin resting on a ringing wire -- the sitar jawari rattle. The bounce object sits on the string near the bridge (where the string's swing is small, like a real jawari); a pluck throws the string up through it and the contact combs the ring into a rattle. The bounce spacing is free flight under gravity -- pluck harder for slower, wilder bounces. Pluck amplitudes are physical (meters)."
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
                    "patching_rect": [ 300.0, 520.0, 22.0, 140.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-eb0",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 40.0, 230.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-em0",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 76.0, 230.0, 150.0, 22.0 ],
                    "text": "pluck 0.66 0.003"
                }
            },
            {
                "box": {
                    "id": "obj-eb1",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 40.0, 264.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-em1",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 76.0, 264.0, 150.0, 22.0 ],
                    "text": "pluck 0.66 0.01"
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
                    "patching_rect": [ 300.0, 230.0, 160.0, 24.0 ],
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
                    "patching_rect": [ 300.0, 260.0, 160.0, 22.0 ],
                    "text": "ex1pos $1"
                }
            },
            {
                "box": {
                    "id": "obj-l-pos",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 300.0, 210.0, 160.0, 20.0 ],
                    "text": "contact position"
                }
            },
            {
                "box": {
                    "id": "obj-pm-ex1mass0",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 500.0, 230.0, 130.0, 22.0 ],
                    "text": "ex1mass 1"
                }
            },
            {
                "box": {
                    "id": "obj-pm-ex1mass1",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 500.0, 260.0, 130.0, 22.0 ],
                    "text": "ex1mass 5"
                }
            },
            {
                "box": {
                    "id": "obj-pm-ex1mass2",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 500.0, 290.0, 130.0, 22.0 ],
                    "text": "ex1mass 20"
                }
            },
            {
                "box": {
                    "id": "obj-l-mass",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 500.0, 212.0, 130.0, 20.0 ],
                    "text": "coin mass (kg)"
                }
            }
        ],
        "lines": [
            {
                "patchline": {
                    "destination": [ "obj-eb0", 0 ],
                    "source": [ "obj-3", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-3", 0 ],
                    "source": [ "obj-5", 0 ]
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
                    "destination": [ "obj-em0", 0 ],
                    "source": [ "obj-eb0", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-em1", 0 ],
                    "source": [ "obj-eb1", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-em0", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-em1", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-dac", 1 ],
                    "order": 0,
                    "source": [ "obj-gain", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-dac", 0 ],
                    "order": 1,
                    "source": [ "obj-gain", 0 ]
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
                    "destination": [ "obj-gain", 0 ],
                    "source": [ "obj-modal", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-pm-ex1mass0", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-pm-ex1mass1", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-pm-ex1mass2", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-ex1pos", 0 ],
                    "source": [ "obj-s-ex1pos", 0 ]
                }
            }
        ],
        "autosave": 0
    }
}