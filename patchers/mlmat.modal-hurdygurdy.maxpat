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
   1150.0,
   820.0
  ],
  "bottomtoolbarpinned": 1,
  "description": "mlmat.modal hurdy-gurdy test",
  "digest": "A bowed string with a rattling coin: two contact objects at once.",
  "autosave": 0,
  "boxes": [
   {
    "box": {
     "maxclass": "button",
     "id": "obj-bang",
     "patching_rect": [
      40,
      60,
      24,
      24
     ],
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "bang"
     ],
     "parameter_enable": 0
    }
   },
   {
    "box": {
     "maxclass": "newobj",
     "id": "obj-dec",
     "patching_rect": [
      40,
      100,
      560,
      22
     ],
     "text": "mlmat.modal_decompose @structure string @length 0.65 @tension 300 @density 7850 @area 0.785 @count 24 @damping 0.1 @dampbeta 0.15",
     "numinlets": 1,
     "numoutlets": 3,
     "outlettype": [
      "jit_matrix",
      "jit_matrix",
      ""
     ]
    }
   },
   {
    "box": {
     "maxclass": "newobj",
     "id": "obj-modal",
     "patching_rect": [
      40,
      160,
      560,
      22
     ],
     "text": "mlmat.modal~ 2 @pickpos 0.05 @pickpos2 0.92 @gain 10000 @ex1type bow @ex1speed 0.05 @ex1pressure 0.3 @ex1pos 0.3 @ex2type bounce @ex2pos 0.92 @ex2mass 2 @ex2stiff 1000",
     "numinlets": 3,
     "numoutlets": 2,
     "outlettype": [
      "signal",
      "signal"
     ]
    }
   },
   {
    "box": {
     "maxclass": "newobj",
     "id": "obj-gainl",
     "patching_rect": [
      320,
      520,
      70,
      22
     ],
     "text": "gain~",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "signal"
     ]
    }
   },
   {
    "box": {
     "maxclass": "newobj",
     "id": "obj-gainr",
     "patching_rect": [
      440,
      520,
      70,
      22
     ],
     "text": "gain~",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "signal"
     ]
    }
   },
   {
    "box": {
     "maxclass": "newobj",
     "id": "obj-dac",
     "patching_rect": [
      540,
      620,
      60,
      22
     ],
     "text": "ezdac~",
     "numinlets": 2,
     "numoutlets": 0,
     "outlettype": []
    }
   },
   {
    "box": {
     "maxclass": "button",
     "id": "obj-coin-on",
     "patching_rect": [
      40,
      250,
      24,
      24
     ],
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "bang"
     ],
     "parameter_enable": 0
    }
   },
   {
    "box": {
     "maxclass": "message",
     "id": "obj-m-on",
     "patching_rect": [
      76,
      250,
      190,
      22
     ],
     "text": "ex 2 type bounce",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ]
    }
   },
   {
    "box": {
     "maxclass": "button",
     "id": "obj-coin-off",
     "patching_rect": [
      40,
      285,
      24,
      24
     ],
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "bang"
     ],
     "parameter_enable": 0
    }
   },
   {
    "box": {
     "maxclass": "message",
     "id": "obj-m-off",
     "patching_rect": [
      76,
      285,
      190,
      22
     ],
     "text": "ex 2 type off",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ]
    }
   },
   {
    "box": {
     "maxclass": "slider",
     "id": "obj-s-pos",
     "patching_rect": [
      320,
      250,
      140,
      24
     ],
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "float"
     ],
     "floatoutput": 1,
     "size": 1.0
    }
   },
   {
    "box": {
     "maxclass": "message",
     "id": "obj-m-pos",
     "patching_rect": [
      320,
      280,
      140,
      22
     ],
     "text": "ex 2 pos $1 0.5",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ]
    }
   },
   {
    "box": {
     "maxclass": "message",
     "id": "obj-m-mass",
     "patching_rect": [
      320,
      315,
      140,
      22
     ],
     "text": "ex 2 mass 2",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ]
    }
   },
   {
    "box": {
     "maxclass": "comment",
     "id": "obj-l-coin",
     "patching_rect": [
      40,
      232,
      260,
      15
     ],
     "text": "the coin on the string (rattle)",
     "numinlets": 1,
     "numoutlets": 0
    }
   },
   {
    "box": {
     "maxclass": "comment",
     "id": "obj-l-pos",
     "patching_rect": [
      320,
      232,
      140,
      15
     ],
     "text": "coin position",
     "numinlets": 1,
     "numoutlets": 0
    }
   },
   {
    "box": {
     "maxclass": "comment",
     "id": "obj-lbl",
     "patching_rect": [
      40,
      20,
      800,
      60
     ],
     "text": "The hurdy-gurdy: a bowed string with a coin rattling on it near the nut -- TWO contact objects at once (slot 1 the bow at 0.3, slot 2 a bouncing coin, placed by the ex message). Pickup 1 listens at the bridge, pickup 2 right over the rattle at 0.92. Click the top button to drop the coin on the singing string; move it while it rattles.",
     "numinlets": 1,
     "numoutlets": 0
    }
   }
  ],
  "lines": [
   {
    "patchline": {
     "source": [
      "obj-bang",
      0
     ],
     "destination": [
      "obj-dec",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-dec",
      1
     ],
     "destination": [
      "obj-modal",
      2
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-dec",
      0
     ],
     "destination": [
      "obj-modal",
      1
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-modal",
      0
     ],
     "destination": [
      "obj-gainl",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-modal",
      1
     ],
     "destination": [
      "obj-gainr",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-gainl",
      0
     ],
     "destination": [
      "obj-dac",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-gainr",
      0
     ],
     "destination": [
      "obj-dac",
      1
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-coin-on",
      0
     ],
     "destination": [
      "obj-m-on",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-m-on",
      0
     ],
     "destination": [
      "obj-modal",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-coin-off",
      0
     ],
     "destination": [
      "obj-m-off",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-m-off",
      0
     ],
     "destination": [
      "obj-modal",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-s-pos",
      0
     ],
     "destination": [
      "obj-m-pos",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-m-pos",
      0
     ],
     "destination": [
      "obj-modal",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-m-mass",
      0
     ],
     "destination": [
      "obj-modal",
      0
     ]
    }
   }
  ]
 }
}