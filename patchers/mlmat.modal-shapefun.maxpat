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
   780.0,
   381.0,
   1120.0,
   780.0
  ],
  "bottomtoolbarpinned": 1,
  "description": "mlmat modal shape scramble",
  "digest": "The shapes matrix as spatial data -- jit.noise dissolving the geometry.",
  "boxes": [
   {
    "box": {
     "id": "obj-2",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 3,
     "outlettype": [
      "bang",
      "bang",
      "float"
     ],
     "patching_rect": [
      256.5,
      348.0,
      40.0,
      22.0
     ],
     "text": "t b b f"
    }
   },
   {
    "box": {
     "id": "obj-lb",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "bang"
     ],
     "patching_rect": [
      40.0,
      60.0,
      60.0,
      22.0
     ],
     "text": "loadbang"
    }
   },
   {
    "box": {
     "id": "obj-dec",
     "linecount": 2,
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 3,
     "outlettype": [
      "jit_matrix",
      "jit_matrix",
      ""
     ],
     "patching_rect": [
      40.0,
      100.0,
      560.0,
      35.0
     ],
     "text": "mlmat.modal_decompose @structure string @count 12 @shapepositions 128 @length 0.65 @tension 300 @density 7850 @area 0.785 @damping 0.5"
    }
   },
   {
    "box": {
     "id": "obj-lbl",
     "linecount": 2,
     "maxclass": "comment",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      40.0,
      20.0,
      1154.0,
      33.0
     ],
     "text": "The matrix playground, part 3 -- SHAPE SCRAMBLE. The shapes matrix is spatial data: jit.xfade blends the solved geometry with jit.noise, and the instrument's geometry dissolves into noise -- strike positions become meaningless, the modes stay tuned but speak from everywhere and nowhere. The metro re-rolls the noise for live scrambling. jit.fft, jit.convolve or jit.gen on the same matrix are the deeper versions of this idea."
    }
   },
   {
    "box": {
     "id": "obj-ad-s",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 2,
     "outlettype": [
      "jit_matrix",
      ""
     ],
     "patching_rect": [
      175.0,
      417.0,
      150.0,
      22.0
     ],
     "text": "jit.matrix 1 float32 12 128",
     "varname": "shapesA"
    }
   },
   {
    "box": {
     "id": "obj-noise",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 2,
     "outlettype": [
      "jit_matrix",
      ""
     ],
     "patching_rect": [
      472.0,
      398.0,
      150.0,
      22.0
     ],
     "text": "jit.noise @dim 12 128"
    }
   },
   {
    "box": {
     "id": "obj-ad-n",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 2,
     "outlettype": [
      "jit_matrix",
      ""
     ],
     "patching_rect": [
      454.0,
      441.0,
      150.0,
      22.0
     ],
     "text": "jit.matrix 1 float32 12 128",
     "varname": "noiseA"
    }
   },
   {
    "box": {
     "id": "obj-xf",
     "maxclass": "newobj",
     "numinlets": 2,
     "numoutlets": 2,
     "outlettype": [
      "jit_matrix",
      ""
     ],
     "patching_rect": [
      283.0,
      507.0,
      100.0,
      22.0
     ],
     "text": "jit.xfade"
    }
   },
   {
    "box": {
     "id": "obj-modal",
     "maxclass": "newobj",
     "numinlets": 3,
     "numoutlets": 2,
     "outlettype": [
      "signal",
      "signal"
     ],
     "patching_rect": [
      40.0,
      260.0,
      560.0,
      22.0
     ],
     "text": "mlmat.modal~ 2 @gain 0.5 @strikepos 0.5"
    }
   },
   {
    "box": {
     "floatoutput": 1,
     "id": "obj-s-blend",
     "maxclass": "slider",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "parameter_enable": 0,
     "patching_rect": [
      288.0,
      283.0,
      160.0,
      24.0
     ],
     "size": 1.0
    }
   },
   {
    "box": {
     "id": "obj-l-blend",
     "linecount": 2,
     "maxclass": "comment",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      288.0,
      309.0,
      160.0,
      33.0
     ],
     "text": "scramble (0 = the solved string, 1 = pure noise)"
    }
   },
   {
    "box": {
     "id": "obj-m-init",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      820.0,
      60.0,
      90.0,
      22.0
     ],
     "text": "0."
    }
   },
   {
    "box": {
     "id": "obj-m-mset",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      820.0,
      86.0,
      90.0,
      22.0
     ],
     "text": "set $1"
    }
   },
   {
    "box": {
     "id": "obj-t-metro",
     "maxclass": "toggle",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "int"
     ],
     "parameter_enable": 0,
     "patching_rect": [
      640.0,
      130.0,
      24.0,
      24.0
     ]
    }
   },
   {
    "box": {
     "id": "obj-metro",
     "maxclass": "newobj",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      "bang"
     ],
     "patching_rect": [
      670.0,
      130.0,
      90.0,
      22.0
     ],
     "text": "metro 500"
    }
   },
   {
    "box": {
     "id": "obj-l-metro",
     "linecount": 2,
     "maxclass": "comment",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      640.0,
      158.0,
      112.0,
      33.0
     ],
     "text": "re-roll the noise live"
    }
   },
   {
    "box": {
     "id": "obj-b-pluck",
     "maxclass": "button",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "bang"
     ],
     "parameter_enable": 0,
     "patching_rect": [
      640.0,
      200.0,
      24.0,
      24.0
     ]
    }
   },
   {
    "box": {
     "id": "obj-m-pluck",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      670.0,
      200.0,
      130.0,
      22.0
     ],
     "text": "pluck 0.3 1"
    }
   },
   {
    "box": {
     "id": "obj-gainl",
     "maxclass": "gain~",
     "multichannelvariant": 0,
     "numinlets": 1,
     "numoutlets": 2,
     "outlettype": [
      "signal",
      ""
     ],
     "parameter_enable": 0,
     "patching_rect": [
      640.0,
      250.0,
      22.0,
      140.0
     ]
    }
   },
   {
    "box": {
     "id": "obj-gainr",
     "maxclass": "gain~",
     "multichannelvariant": 0,
     "numinlets": 1,
     "numoutlets": 2,
     "outlettype": [
      "signal",
      ""
     ],
     "parameter_enable": 0,
     "patching_rect": [
      760.0,
      250.0,
      22.0,
      140.0
     ]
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
      410.0,
      45.0,
      45.0
     ]
    }
   },
   {
    "box": {
     "attr": "xfade",
     "id": "obj-1",
     "maxclass": "attrui",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "parameter_enable": 0,
     "patching_rect": [
      263.0,
      450.0,
      150.0,
      22.0
     ]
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
      "obj-xf",
      0
     ],
     "source": [
      "obj-1",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-1",
      0
     ],
     "source": [
      "obj-2",
      2
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-ad-n",
      0
     ],
     "source": [
      "obj-2",
      1
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-ad-s",
      0
     ],
     "source": [
      "obj-2",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-xf",
      1
     ],
     "source": [
      "obj-ad-n",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-xf",
      0
     ],
     "source": [
      "obj-ad-s",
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
      "obj-ad-s",
      0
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
      "obj-modal",
      1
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
      "obj-dec",
      0
     ],
     "order": 1,
     "source": [
      "obj-lb",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-noise",
      0
     ],
     "order": 0,
     "source": [
      "obj-lb",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-m-mset",
      0
     ],
     "source": [
      "obj-m-init",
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
      "obj-b-pluck",
      0
     ],
     "source": [
      "obj-metro",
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
      "obj-ad-n",
      0
     ],
     "source": [
      "obj-noise",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-2",
      0
     ],
     "source": [
      "obj-s-blend",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-metro",
      0
     ],
     "source": [
      "obj-t-metro",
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
      "obj-xf",
      0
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
  ],
  "autosave": 0
 }
}