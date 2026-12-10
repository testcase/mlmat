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
  "rect": [
   100.0,
   100.0,
   1120.0,
   780.0
  ],
  "bottomtoolbarpinned": 1,
  "description": "mlmat modal per-mode edit",
  "digest": "Per-mode frequency scaling with jit.op -- the string as a bar, the chromatic stretch.",
  "autosave": 0,
  "boxes": [
   {
    "box": {
     "id": "obj-lb",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      40.0,
      60.0,
      60.0,
      22.0
     ],
     "outlettype": [
      "bang"
     ],
     "text": "loadbang"
    }
   },
   {
    "box": {
     "id": "obj-dec",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 3,
     "patching_rect": [
      40.0,
      100.0,
      560.0,
      22.0
     ],
     "outlettype": [
      "jit_matrix",
      "jit_matrix",
      ""
     ],
     "text": "mlmat.modal_decompose @structure string @count 12 @shapepositions 128 @length 0.65 @tension 300 @density 7850 @area 0.785 @damping 0.5"
    }
   },
   {
    "box": {
     "id": "obj-lbl",
     "maxclass": "comment",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      40.0,
      20.0,
      720.0,
      44.0
     ],
     "linecount": 2,
     "text": "The matrix playground, part 2 -- PER-MODE EDIT. jit.op multiplies plane 0 (frequency) of the parameter matrix by a per-mode scaling vector: individual modes transpose, the rest stay put -- inharmonic detune, stretched octaves, bar-ification. Preset buttons feed 12-value lists through jit.fill into the op's matrix (a multislider or jit.gen drives it the same way). The same pattern on plane 1 = T60-vs-frequency curves ('material hardness'); on plane 2 = per-mode masses."
    }
   },
   {
    "box": {
     "id": "obj-ad-p",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 2,
     "patching_rect": [
      40.0,
      150.0,
      150.0,
      22.0
     ],
     "varname": "paramsA",
     "outlettype": [
      "jit_matrix",
      ""
     ],
     "text": "jit.matrix 4 float32 12 1"
    }
   },
   {
    "box": {
     "id": "obj-mult",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 2,
     "patching_rect": [
      40.0,
      180.0,
      150.0,
      22.0
     ],
     "varname": "multmatrix",
     "outlettype": [
      "jit_matrix",
      ""
     ],
     "text": "jit.matrix 4 float32 12 1"
    }
   },
   {
    "box": {
     "id": "obj-op",
     "maxclass": "newobj",
     "numinlets": 2,
     "numoutlets": 2,
     "patching_rect": [
      40.0,
      230.0,
      150.0,
      22.0
     ],
     "outlettype": [
      "jit_matrix",
      ""
     ],
     "text": "jit.op @op mul"
    }
   },
   {
    "box": {
     "id": "obj-fill0",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      40.0,
      300.0,
      140.0,
      22.0
     ],
     "text": "jit.fill multmatrix 0"
    }
   },
   {
    "box": {
     "id": "obj-fill-init1",
     "maxclass": "message",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      200.0,
      300.0,
      250.0,
      22.0
     ],
     "text": "1 1 1 1 1 1 1 1 1 1 1 1"
    }
   },
   {
    "box": {
     "id": "obj-fill1",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      200.0,
      330.0,
      140.0,
      22.0
     ],
     "text": "jit.fill multmatrix 1"
    }
   },
   {
    "box": {
     "id": "obj-fill2",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      200.0,
      355.0,
      140.0,
      22.0
     ],
     "text": "jit.fill multmatrix 2"
    }
   },
   {
    "box": {
     "id": "obj-fill3",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      200.0,
      380.0,
      140.0,
      22.0
     ],
     "text": "jit.fill multmatrix 3"
    }
   },
   {
    "box": {
     "id": "obj-m-norm",
     "maxclass": "message",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      40.0,
      330.0,
      250.0,
      22.0
     ],
     "text": "1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1."
    }
   },
   {
    "box": {
     "id": "obj-m-chime",
     "maxclass": "message",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      40.0,
      355.0,
      250.0,
      22.0
     ],
     "text": "1. 1.059 1.122 1.189 1.26 1.335 1.414 1.498 1.587 1.682 1.782 1.888"
    }
   },
   {
    "box": {
     "id": "obj-m-bar",
     "maxclass": "message",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      40.0,
      380.0,
      250.0,
      22.0
     ],
     "text": "1. 2.83 5.41 8.98 13.5 19.1 25.7 33.3 41.9 51.5 62.1 73.6"
    }
   },
   {
    "box": {
     "id": "obj-l-tunes",
     "maxclass": "comment",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      40.0,
      404.0,
      250.0,
      44.0
     ],
     "linecount": 2,
     "text": "presets: normal / chromatic stretch (equal-tempered up from f1) / the bar's partial ratios -- a string turning into a marimba bar"
    }
   },
   {
    "box": {
     "id": "obj-modal",
     "maxclass": "newobj",
     "numinlets": 3,
     "numoutlets": 2,
     "patching_rect": [
      640.0,
      230.0,
      420.0,
      22.0
     ],
     "outlettype": [
      "signal",
      "signal"
     ],
     "text": "mlmat.modal~ 2 @gain 0.5 @strikepos 0.5"
    }
   },
   {
    "box": {
     "id": "obj-b-pluck",
     "maxclass": "button",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      640.0,
      60.0,
      24.0,
      24.0
     ],
     "outlettype": [
      "bang"
     ]
    }
   },
   {
    "box": {
     "id": "obj-m-pluck",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "patching_rect": [
      640.0,
      90.0,
      130.0,
      22.0
     ],
     "outlettype": [
      ""
     ],
     "text": "pluck 0.3 1"
    }
   },
   {
    "box": {
     "id": "obj-gainl",
     "maxclass": "gain~",
     "numinlets": 1,
     "numoutlets": 2,
     "patching_rect": [
      640.0,
      270.0,
      22.0,
      140.0
     ],
     "outlettype": [
      "signal",
      ""
     ],
     "multichannelvariant": 0,
     "parameter_enable": 0
    }
   },
   {
    "box": {
     "id": "obj-gainr",
     "maxclass": "gain~",
     "numinlets": 1,
     "numoutlets": 2,
     "patching_rect": [
      760.0,
      270.0,
      22.0,
      140.0
     ],
     "outlettype": [
      "signal",
      ""
     ],
     "multichannelvariant": 0,
     "parameter_enable": 0
    }
   },
   {
    "box": {
     "id": "obj-dac",
     "maxclass": "ezdac~",
     "numinlets": 2,
     "numoutlets": 0,
     "patching_rect": [
      860.0,
      430.0,
      45.0,
      45.0
     ]
    }
   },
   {
    "box": {
     "id": "obj-m-name",
     "maxclass": "message",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      200.0,
      404.0,
      120.0,
      22.0
     ],
     "text": "multmatrix"
    }
   },
   {
    "box": {
     "id": "obj-t-norm",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 2,
     "patching_rect": [
      100.0,
      330,
      50.0,
      22.0
     ],
     "outlettype": [
      "list",
      "bang"
     ],
     "text": "t l b"
    }
   },
   {
    "box": {
     "id": "obj-t-chime",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 2,
     "patching_rect": [
      100.0,
      355,
      50.0,
      22.0
     ],
     "outlettype": [
      "list",
      "bang"
     ],
     "text": "t l b"
    }
   },
   {
    "box": {
     "id": "obj-t-bar",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 2,
     "patching_rect": [
      100.0,
      380,
      50.0,
      22.0
     ],
     "outlettype": [
      "list",
      "bang"
     ],
     "text": "t l b"
    }
   },
   {
    "box": {
     "id": "obj-t-load",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 3,
     "patching_rect": [
      40.0,
      82.0,
      60.0,
      22.0
     ],
     "outlettype": [
      "bang",
      "bang",
      "bang"
     ],
     "text": "t b b b"
    }
   },
   {
    "box": {
     "id": "obj-pickmigrate-state",
     "maxclass": "message",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      520.0,
      20.0,
      400.0,
      22.0
     ],
     "outlettype": [
      ""
     ],
     "text": "pickup 1 pos 0.25 0.5, pickup 2 pos 0.75 0.5"
    }
   }
  ],
  "lines": [
   {
    "patchline": {
     "destination": [
      "obj-ad-p",
      0
     ],
     "source": [
      "obj-dec",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-modal",
      2
     ],
     "source": [
      "obj-dec",
      1
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-op",
      0
     ],
     "source": [
      "obj-ad-p",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-modal",
      1
     ],
     "source": [
      "obj-op",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-mult",
      0
     ],
     "source": [
      "obj-fill0",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-fill1",
      0
     ],
     "source": [
      "obj-fill-init1",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-fill2",
      0
     ],
     "source": [
      "obj-fill-init1",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-fill3",
      0
     ],
     "source": [
      "obj-fill-init1",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-m-pluck",
      0
     ],
     "source": [
      "obj-b-pluck",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-modal",
      0
     ],
     "source": [
      "obj-m-pluck",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-gainl",
      0
     ],
     "source": [
      "obj-modal",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-gainr",
      0
     ],
     "source": [
      "obj-modal",
      1
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-dac",
      0
     ],
     "source": [
      "obj-gainl",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-dac",
      1
     ],
     "source": [
      "obj-gainr",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-t-norm",
      0
     ],
     "source": [
      "obj-m-norm",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-fill0",
      0
     ],
     "source": [
      "obj-t-norm",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-m-name",
      0
     ],
     "source": [
      "obj-t-norm",
      1
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-t-chime",
      0
     ],
     "source": [
      "obj-m-chime",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-fill0",
      0
     ],
     "source": [
      "obj-t-chime",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-m-name",
      0
     ],
     "source": [
      "obj-t-chime",
      1
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-t-bar",
      0
     ],
     "source": [
      "obj-m-bar",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-fill0",
      0
     ],
     "source": [
      "obj-t-bar",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-m-name",
      0
     ],
     "source": [
      "obj-t-bar",
      1
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-op",
      1
     ],
     "source": [
      "obj-m-name",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-t-load",
      0
     ],
     "source": [
      "obj-lb",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-dec",
      0
     ],
     "source": [
      "obj-t-load",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-fill-init1",
      0
     ],
     "source": [
      "obj-t-load",
      1
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-m-name",
      0
     ],
     "source": [
      "obj-t-load",
      2
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-pickmigrate-state",
      0
     ],
     "source": [
      "obj-lb",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-modal",
      0
     ],
     "source": [
      "obj-pickmigrate-state",
      0
     ]
    }
   }
  ]
 }
}