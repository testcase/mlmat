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
   44.0,
   277.0,
   1404.0,
   881.0
  ],
  "bottomtoolbarpinned": 1,
  "description": "mlmat modal morph",
  "digest": "A bar dissolving into a string -- jit.xfade between two solved structures.",
  "boxes": [
   {
    "box": {
     "id": "obj-15",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 2,
     "outlettype": [
      "jit_matrix",
      ""
     ],
     "patching_rect": [
      894.0,
      248.0,
      53.0,
      22.0
     ],
     "text": "jit.matrix"
    }
   },
   {
    "box": {
     "id": "obj-14",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 2,
     "outlettype": [
      "jit_matrix",
      ""
     ],
     "patching_rect": [
      411.0,
      258.5,
      53.0,
      22.0
     ],
     "text": "jit.matrix"
    }
   },
   {
    "box": {
     "depthbuffer": 1,
     "doublebuffer": 1,
     "fsaa": 0,
     "id": "obj-11",
     "maxclass": "jit.pwindow",
     "numinlets": 1,
     "numoutlets": 2,
     "outlettype": [
      "jit_matrix",
      ""
     ],
     "patching_rect": [
      1090.0,
      470.0,
      80.0,
      60.0
     ],
     "pwinoutlettype": 0,
     "stereo": 0,
     "sync": 1
    }
   },
   {
    "box": {
     "depthbuffer": 1,
     "doublebuffer": 1,
     "fsaa": 0,
     "id": "obj-10",
     "maxclass": "jit.pwindow",
     "numinlets": 1,
     "numoutlets": 2,
     "outlettype": [
      "jit_matrix",
      ""
     ],
     "patching_rect": [
      570.0,
      465.0,
      80.0,
      60.0
     ],
     "pwinoutlettype": 0,
     "stereo": 0,
     "sync": 1
    }
   },
   {
    "box": {
     "id": "obj-9",
     "maxclass": "newobj",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      "float"
     ],
     "patching_rect": [
      365.25,
      178.0,
      29.5,
      22.0
     ],
     "text": "!- 1."
    }
   },
   {
    "box": {
     "id": "obj-8",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 2,
     "outlettype": [
      "bang",
      "float"
     ],
     "patching_rect": [
      440.0,
      209.0,
      29.5,
      22.0
     ],
     "text": "t b f"
    }
   },
   {
    "box": {
     "id": "obj-4",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 2,
     "outlettype": [
      "bang",
      "float"
     ],
     "patching_rect": [
      954.0,
      209.0,
      29.5,
      22.0
     ],
     "text": "t b f"
    }
   },
   {
    "box": {
     "fontface": 0,
     "fontname": "Arial",
     "fontsize": 12.0,
     "id": "obj-1",
     "maxclass": "jit.fpsgui",
     "mode": 2,
     "numinlets": 1,
     "numoutlets": 2,
     "outlettype": [
      "",
      ""
     ],
     "patching_rect": [
      692.0,
      252.0,
      80.0,
      35.0
     ]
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
     "id": "obj-fan",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 2,
     "outlettype": [
      "bang",
      "bang"
     ],
     "patching_rect": [
      40.0,
      90.0,
      50.0,
      22.0
     ],
     "text": "t b b"
    }
   },
   {
    "box": {
     "id": "obj-dec1",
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
      130.0,
      572.0,
      22.0
     ],
     "text": "mlmat.modal_decompose @structure bar @count 12 @shapepositions 128 @damping 0.5 @elements 24"
    }
   },
   {
    "box": {
     "id": "obj-dec2",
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
      640.0,
      130.0,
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
      1035.0,
      33.0
     ],
     "text": "The matrix playground, part 1 -- MORPH. Two solved structures (a marimba bar and a wire string), crossfaded matrix by matrix: jit.xfade blends the parameter matrices (freq/decay/mass planes) AND the shape matrices, and mlmat.modal~ carries its ringing state across the blend -- a struck bar dissolving into a plucked string, mode by mode. Strike or pluck, then drag the morph slider."
    }
   },
   {
    "box": {
     "id": "obj-ad-p1",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 2,
     "outlettype": [
      "jit_matrix",
      ""
     ],
     "patching_rect": [
      847.0,
      475.0,
      150.0,
      22.0
     ],
     "text": "jit.matrix 4 float32 12 1",
     "varname": "params1a"
    }
   },
   {
    "box": {
     "id": "obj-ad-s1",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 2,
     "outlettype": [
      "jit_matrix",
      ""
     ],
     "patching_rect": [
      936.0,
      465.0,
      150.0,
      22.0
     ],
     "text": "jit.matrix 1 float32 12 128",
     "varname": "shapes1a"
    }
   },
   {
    "box": {
     "id": "obj-ad-p2",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 2,
     "outlettype": [
      "jit_matrix",
      ""
     ],
     "patching_rect": [
      811.0,
      364.5,
      150.0,
      22.0
     ],
     "text": "jit.matrix 4 float32 12 1",
     "varname": "params2a"
    }
   },
   {
    "box": {
     "id": "obj-ad-s2",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 2,
     "outlettype": [
      "jit_matrix",
      ""
     ],
     "patching_rect": [
      980.0,
      417.0,
      150.0,
      22.0
     ],
     "text": "jit.matrix 1 float32 12 128",
     "varname": "shapes2a"
    }
   },
   {
    "box": {
     "id": "obj-xf-p",
     "maxclass": "newobj",
     "numinlets": 2,
     "numoutlets": 2,
     "outlettype": [
      "jit_matrix",
      ""
     ],
     "patching_rect": [
      530.0,
      296.0,
      100.0,
      22.0
     ],
     "text": "jit.xfade"
    }
   },
   {
    "box": {
     "id": "obj-xf-s",
     "maxclass": "newobj",
     "numinlets": 2,
     "numoutlets": 2,
     "outlettype": [
      "jit_matrix",
      ""
     ],
     "patching_rect": [
      1020.0,
      287.0,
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
      259.5,
      336.0,
      560.0,
      22.0
     ],
     "text": "mlmat.modal~ 2 @gain 0.5 @strikepos 0.5"
    }
   },
   {
    "box": {
     "floatoutput": 1,
     "id": "obj-s-morph",
     "maxclass": "slider",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "parameter_enable": 0,
     "patching_rect": [
      300.0,
      370.0,
      160.0,
      24.0
     ],
     "size": 1.0
    }
   },
   {
    "box": {
     "id": "obj-l-morph",
     "linecount": 2,
     "maxclass": "comment",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      300.0,
      396.0,
      160.0,
      33.0
     ],
     "text": "morph (0 = the bar, 1 = the string)"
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
      40.0,
      250.0,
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
      40.0,
      280.0,
      130.0,
      22.0
     ],
     "text": "pluck 0.3 1"
    }
   },
   {
    "box": {
     "id": "obj-b-strike",
     "maxclass": "button",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "bang"
     ],
     "parameter_enable": 0,
     "patching_rect": [
      190.0,
      250.0,
      24.0,
      24.0
     ]
    }
   },
   {
    "box": {
     "id": "obj-m-strike",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      190.0,
      280.0,
      130.0,
      22.0
     ],
     "text": "strike 0.3 1"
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
      300.0,
      430.0,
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
      420.0,
      430.0,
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
      500.0,
      590.0,
      45.0,
      45.0
     ]
    }
   },
   {
    "box": {
     "attr": "xfade",
     "id": "obj-2",
     "maxclass": "attrui",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "parameter_enable": 0,
     "patching_rect": [
      1020.0,
      257.0,
      150.0,
      22.0
     ]
    }
   },
   {
    "box": {
     "attr": "xfade",
     "id": "obj-3",
     "maxclass": "attrui",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "parameter_enable": 0,
     "patching_rect": [
      541.0,
      209.0,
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
      "obj-xf-p",
      0
     ],
     "source": [
      "obj-14",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-xf-s",
      0
     ],
     "source": [
      "obj-15",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-xf-s",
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
      "obj-xf-p",
      0
     ],
     "source": [
      "obj-3",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-15",
      0
     ],
     "source": [
      "obj-4",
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
      "obj-4",
      1
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-14",
      0
     ],
     "source": [
      "obj-8",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-3",
      0
     ],
     "source": [
      "obj-8",
      1
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-8",
      0
     ],
     "source": [
      "obj-9",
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
      "obj-m-strike",
      0
     ],
     "source": [
      "obj-b-strike",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-14",
      0
     ],
     "source": [
      "obj-dec1",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-15",
      0
     ],
     "source": [
      "obj-dec1",
      1
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-1",
      0
     ],
     "order": 0,
     "source": [
      "obj-dec2",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-xf-p",
      1
     ],
     "order": 1,
     "source": [
      "obj-dec2",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-xf-s",
      1
     ],
     "source": [
      "obj-dec2",
      1
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-dec1",
      0
     ],
     "source": [
      "obj-fan",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-dec2",
      0
     ],
     "source": [
      "obj-fan",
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
      "obj-fan",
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
      "obj-m-pluck",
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
      "obj-m-strike",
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
      "obj-4",
      0
     ],
     "order": 1,
     "source": [
      "obj-s-morph",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-9",
      0
     ],
     "order": 2,
     "source": [
      "obj-s-morph",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-xf-s",
      0
     ],
     "order": 0,
     "source": [
      "obj-s-morph",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-10",
      0
     ],
     "order": 0,
     "source": [
      "obj-xf-p",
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
     "order": 1,
     "source": [
      "obj-xf-p",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-11",
      0
     ],
     "order": 0,
     "source": [
      "obj-xf-s",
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
     "order": 1,
     "source": [
      "obj-xf-s",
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