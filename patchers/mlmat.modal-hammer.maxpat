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
        "rect": [ 186.0, 606.0, 1100.0, 800.0 ],
        "bottomtoolbarpinned": 1,
        "description": "mlmat.modal hammer test",
        "digest": "A felt hammer striking a bar.",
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
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 3,
                    "outlettype": [ "jit_matrix", "jit_matrix", "" ],
                    "patching_rect": [ 40.0, 100.0, 750.0, 22.0 ],
                    "text": "mlmat.modal_decompose @structure bar @length 0.4 @youngs 200 @density 7850 @area 200 @inertia 600 @count 16 @damping 1.2"
                }
            },
            {
                "box": {
                    "id": "obj-modal",
                    "maxclass": "newobj",
                    "numinlets": 3,
                    "numoutlets": 2,
                    "outlettype": [ "signal", "anything" ],
                    "patching_rect": [ 40.0, 160.0, 198.0, 22.0 ],
                    "text": "mlmat.modal~ 1 @exciters hammer"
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
                    "patching_rect": [ 40.0, 20.0, 700.0, 33.0 ],
                    "text": "A felt hammer on a free-free steel bar (marimba-ish). The strike message fires the hammer; its amplitude is the impact velocity in m/s. ex1stiff is the felt hardness, ex1damp its losses."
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
                    "text": "strike 0.5 0.8"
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
                    "text": "strike 0.5 2.5"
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
                    "text": "ex 1 pos $1"
                }
            },
            {
                "box": {
                    "id": "obj-l-pos2",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 300.0, 210.0, 160.0, 20.0 ],
                    "text": "strike position"
                }
            },
            {
                "box": {
                    "id": "obj-pm-ex1stiff0",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 500.0, 230.0, 130.0, 22.0 ],
                    "text": "ex 1 stiff 10"
                }
            },
            {
                "box": {
                    "id": "obj-pm-ex1stiff1",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 500.0, 260.0, 130.0, 22.0 ],
                    "text": "ex 1 stiff 50"
                }
            },
            {
                "box": {
                    "id": "obj-pm-ex1stiff2",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 500.0, 290.0, 130.0, 22.0 ],
                    "text": "ex 1 stiff 500"
                }
            },
            {
                "box": {
                    "id": "obj-l-stiff",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 500.0, 212.0, 130.0, 20.0 ],
                    "text": "felt hardness (N/m)"
                }
            },
            {
                "box": {
                    "attr": "gain",
                    "id": "obj-3",
                    "maxclass": "attrui",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 590.0, 401.0, 150.0, 22.0 ]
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
                    "text": "ex 1 mass 20, ex 1 stiff 50, ex 1 damp 1., ex 1 pos 0.5, ex 1 stroke 5"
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
                    "text": "pickup 1 pos 0.2 0.5"
                }
            }
        ],
        "lines": [
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-3", 0 ]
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
                    "source": [ "obj-pickmigrate-state", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-pm-ex1stiff0", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-pm-ex1stiff1", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-pm-ex1stiff2", 0 ]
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