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
        "rect": [ 100.0, 100.0, 640.0, 380.0 ],
        "bottomtoolbarpinned": 1,
        "description": "mlmat.modal matrix inspection",
        "digest": "Inspect the mode-shape and parameter matrices directly.",
        "boxes": [
            {
                "box": {
                    "cols": 16,
                    "fontface": 0,
                    "fontname": "Arial",
                    "fontsize": 12.0,
                    "id": "obj-2",
                    "maxclass": "jit.cellblock",
                    "numinlets": 2,
                    "numoutlets": 4,
                    "outlettype": [ "list", "", "", "" ],
                    "patching_rect": [ 326.0, 249.0, 200.0, 200.0 ],
                    "rows": 128
                }
            },
            {
                "box": {
                    "id": "obj-dec",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 2,
                    "outlettype": [ "", "" ],
                    "patching_rect": [ 40.0, 80.0, 266.0, 22.0 ],
                    "text": "mlmat.modal_decompose @structure bar @count 16"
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
                    "patching_rect": [ 40.0, 45.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "depthbuffer": 1,
                    "doublebuffer": 1,
                    "fsaa": 0,
                    "id": "obj-pw",
                    "maxclass": "jit.pwindow",
                    "name": "modalshapes",
                    "numinlets": 1,
                    "numoutlets": 2,
                    "outlettype": [ "jit_matrix", "" ],
                    "patching_rect": [ 183.0, 203.0, 80.0, 60.0 ],
                    "pwinoutlettype": 0,
                    "stereo": 0,
                    "sync": 1
                }
            },
            {
                "box": {
                    "id": "obj-iter",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 3,
                    "outlettype": [ "", "", "" ],
                    "patching_rect": [ 40.0, 260.0, 55.0, 22.0 ],
                    "text": "jit.iter"
                }
            },
            {
                "box": {
                    "id": "obj-print",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 40.0, 290.0, 71.0, 22.0 ],
                    "text": "print modes"
                }
            },
            {
                "box": {
                    "id": "obj-note",
                    "linecount": 3,
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 300.0, 80.0, 265.0, 47.0 ],
                    "text": "outlet 1 (shapes) -> pwindow: rows = position,\ncolumns = modes. outlet 2 (params) -> iter/print:\n(freq Hz, decay 1/s) pairs per mode"
                }
            },
            {
                "box": {
                    "id": "obj-note2",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 300.0, 180.0, 296.0, 20.0 ],
                    "text": "watch the first few mode shapes: 1 hump, 2 humps, ..."
                }
            }
        ],
        "lines": [
            {
                "patchline": {
                    "destination": [ "obj-dec", 0 ],
                    "source": [ "obj-bang", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-2", 0 ],
                    "order": 0,
                    "source": [ "obj-dec", 1 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-iter", 0 ],
                    "source": [ "obj-dec", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-pw", 0 ],
                    "order": 1,
                    "source": [ "obj-dec", 1 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-print", 0 ],
                    "source": [ "obj-iter", 0 ]
                }
            }
        ],
        "autosave": 0
    }
}